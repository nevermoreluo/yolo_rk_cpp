#include "image.hpp"
#include "yolo_rknn.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void PrintUsage(const char* prog) {
  std::printf(
      "Usage:\n"
      "  %s --model <model.rknn> [options] <image-or-directory>...\n\n"
      "Options:\n"
      "  --model PATH       RKNN model file (required)\n"
      "  --task TASK        Task type: pose|seg|detect|obb (inferred from filename if omitted)\n"
      "  --labels PATH      Label list (default: config/coco_labels.txt; config/dota_labels.txt for obb)\n"
      "  --out DIR          Output directory for annotated JPGs (default: output)\n"
      "  --conf F           Score threshold (default: 0.25)\n"
      "  --iou F            NMS IoU threshold (default: 0.45)\n"
      "  --max-det N        Maximum detections per image (default: 100)\n"
      "  --bench N          Run N benchmark iterations on the first image\n"
      "  --json PATH        Write predictions (JSON Lines) for COCO evaluation\n"
      "  --timings PATH     Write per-image timing breakdown (JSON Lines):\n"
      "                     read/preprocess/npu/output/postprocess/infer/draw/total\n"
      "  --no-draw          Skip drawing/saving annotated JPGs\n"
      "  -h, --help         Show this help\n",
      prog);
}

std::string Lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

bool HasImageExt(const fs::path& p) {
  const std::string ext = Lower(p.extension().string());
  return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

std::string ResolveLabelsPath(const std::string& requested, const std::string& argv0) {
  if (fs::exists(requested)) return requested;
  const fs::path p(requested);
  if (p.is_relative()) {
    const fs::path alt1 = fs::path("..") / p;
    if (fs::exists(alt1)) return alt1.string();
    std::error_code ec;
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
      const fs::path alt2 = exe.parent_path() / ".." / p;
      if (fs::exists(alt2)) return alt2.string();
    }
  }
  (void)argv0;
  return requested;
}

void PrintDetection(const Detection& d, const YoloRKNN& model) {
  std::printf("    %-12s score=%.3f box=[%.1f, %.1f, %.1f, %.1f]", model.Label(d.box.class_id).c_str(),
              d.box.score, d.box.x1, d.box.y1, d.box.x2, d.box.y2);
  if (d.has_pose) {
    int visible = 0;
    for (const auto& kp : d.kpts) {
      if (kp.score >= 0.30f) ++visible;
    }
    std::printf(" kp=%d/%d", visible, kNumKeypoints);
  }
  if (d.has_mask) {
    size_t px = 0;
    for (uint8_t v : d.mask) px += (v != 0);
    std::printf(" mask_px=%zu", px);
  }
  if (d.has_obb) {
    std::printf(" obb=[%.1f, %.1f, %.1f, %.1f, %.1fdeg]", d.obb_cx, d.obb_cy, d.obb_w,
                d.obb_h, d.obb_angle * 180.0f / static_cast<float>(M_PI));
  }
  std::printf("\n");
}

std::string EscapeJson(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out;
}

// COCO compressed RLE: column-major order (x outer, y inner), counts start with
// the number of leading background pixels. Counts are encoded with the same
// variable-length scheme as pycocotools maskApi.rleToString.
std::string RleEncodeMask(const std::vector<uint8_t>& mask, int w, int h) {
  std::vector<int> counts;
  counts.reserve(1024);
  int cur = 0;
  int run = 0;
  auto emit = [&](int v) {
    (void)v;
    counts.push_back(run);
  };
  for (int x = 0; x < w; ++x) {
    for (int y = 0; y < h; ++y) {
      const int v = (mask[static_cast<size_t>(y) * w + x] != 0) ? 1 : 0;
      if (v == cur) {
        ++run;
      } else {
        emit(cur);
        cur = v;
        run = 1;
      }
    }
  }
  emit(cur);

  std::string out;
  out.reserve(counts.size() * 2);
  for (size_t i = 0; i < counts.size(); ++i) {
    long x = counts[i];
    if (i > 2) x -= counts[i - 2];
    while (true) {
      char c = static_cast<char>(x & 0x1f);
      x >>= 5;
      const bool more = (c & 0x10) ? (x != -1) : (x != 0);
      if (more) c |= 0x20;
      out.push_back(static_cast<char>(c + 48));
      if (!more) break;
    }
  }
  return out;
}

// One image decoded and letterboxed, produced on a worker thread so that
// reading + preprocessing of frame N+1 overlaps NPU inference of frame N.
struct LoadedFrame {
  Image img;
  std::string path;
  PreparedInput prep;
  double read_ms = 0.0;
  bool ok = false;
  std::string err;
};

int ImageIdFromPath(const std::string& path) {
  const std::string stem = fs::path(path).stem().string();
  try {
    size_t pos = 0;
    const int id = std::stoi(stem, &pos);
    if (pos == stem.size()) return id;
  } catch (...) {
  }
  return 0;
}

// Ultralytics COCO models emit contiguous class indices 0..79, while COCO
// category ids have gaps; JSON results must use the official COCO ids.
int CocoCategoryId(int class_id) {
  static const int kCocoIds[kNumCocoClasses] = {
      1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17,
      18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
      37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
      54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
      74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};
  if (class_id < 0 || class_id >= kNumCocoClasses) return class_id + 1;
  return kCocoIds[class_id];
}

void WritePredictionJson(std::ostream& os, const Detection& d, const YoloRKNN& model,
                         const std::string& file_name, int image_id, int img_w, int img_h) {
  const Box& b = d.box;
  // OBB (DOTA) classes are already 0-based dataset ids; COCO needs the id remap.
  const int category_id = d.has_obb ? d.box.class_id : CocoCategoryId(d.box.class_id);
  os << "{\"image_id\":" << image_id << ",\"file_name\":\"" << EscapeJson(file_name)
     << "\",\"category_id\":" << category_id << std::fixed
     << ",\"score\":" << std::setprecision(5) << b.score << ",\"bbox\":["
     << std::setprecision(2) << b.x1 << ',' << b.y1 << ',' << (b.x2 - b.x1) << ','
     << (b.y2 - b.y1) << ']';
  if (d.has_obb) {
    const float c = std::cos(d.obb_angle), s = std::sin(d.obb_angle);
    const float hw = d.obb_w * 0.5f, hh = d.obb_h * 0.5f;
    const float v1x = hw * c, v1y = hw * s, v2x = -hh * s, v2y = hh * c;
    const float rx = d.obb_cx + v1x, ry = d.obb_cy + v1y;
    const float lx = d.obb_cx - v1x, ly = d.obb_cy - v1y;
    const float px[4] = {rx + v2x, rx - v2x, lx - v2x, lx + v2x};
    const float py[4] = {ry + v2y, ry - v2y, ly - v2y, ly + v2y};
    os << ",\"obb\":[" << std::setprecision(2) << d.obb_cx << ',' << d.obb_cy << ','
       << d.obb_w << ',' << d.obb_h << ',' << std::setprecision(5) << d.obb_angle << ']';
    os << ",\"polygon\":[";
    for (int i = 0; i < 4; ++i) {
      if (i) os << ',';
      os << '[' << std::setprecision(2) << px[i] << ',' << py[i] << ']';
    }
    os << ']';
  }
  if (d.has_pose) {
    os << ",\"keypoints\":[";
    for (int i = 0; i < kNumKeypoints; ++i) {
      if (i) os << ',';
      const Keypoint& kp = d.kpts[i];
      const int v = kp.score >= 0.25f ? 2 : 0;
      os << std::fixed << std::setprecision(2) << kp.x << ',' << kp.y << ',' << v;
    }
    os << ']';
  }
  if (d.has_mask && static_cast<int>(d.mask.size()) == img_w * img_h) {
    os << ",\"segmentation\":{\"size\":[" << img_h << ',' << img_w << "],\"counts\":\""
       << EscapeJson(RleEncodeMask(d.mask, img_w, img_h)) << "\"}";
  }
  os << "}\n";
  (void)model;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string task;
  std::string labels_path = "config/coco_labels.txt";
  bool labels_set = false;
  std::string out_dir = "output";
  float conf = 0.25f;
  float iou = 0.45f;
  int max_det = 100;
  int bench = 0;
  std::string json_path;
  std::string timings_path;
  bool no_draw = false;
  std::vector<std::string> input_args;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const std::string& name) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", name.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--model") {
      model_path = need_value(arg);
    } else if (arg == "--task") {
      task = Lower(need_value(arg));
    } else if (arg == "--labels") {
      labels_path = need_value(arg);
      labels_set = true;
    } else if (arg == "--out") {
      out_dir = need_value(arg);
    } else if (arg == "--conf") {
      conf = std::stof(need_value(arg));
    } else if (arg == "--iou") {
      iou = std::stof(need_value(arg));
    } else if (arg == "--max-det") {
      max_det = std::stoi(need_value(arg));
    } else if (arg == "--bench") {
      bench = std::stoi(need_value(arg));
    } else if (arg == "--json") {
      json_path = need_value(arg);
    } else if (arg == "--timings") {
      timings_path = need_value(arg);
    } else if (arg == "--no-draw") {
      no_draw = true;
    } else if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return 0;
    } else if (!arg.empty() && arg[0] == '-') {
      std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
      PrintUsage(argv[0]);
      return 2;
    } else {
      input_args.push_back(arg);
    }
  }

  if (model_path.empty() || input_args.empty()) {
    PrintUsage(argv[0]);
    return 2;
  }

  const std::string model_stem = fs::path(model_path).stem().string();
  if (task.empty()) {
    const std::string lower_stem = Lower(model_stem);
    if (lower_stem.find("pose") != std::string::npos) {
      task = "pose";
    } else if (lower_stem.find("seg") != std::string::npos) {
      task = "seg";
    } else if (lower_stem.find("obb") != std::string::npos) {
      task = "obb";
    } else {
      task = "detect";
    }
  }
  if (task != "pose" && task != "seg" && task != "detect" && task != "obb") {
    std::fprintf(stderr, "unsupported task '%s' (expected pose, seg, detect or obb)\n",
                 task.c_str());
    return 2;
  }
  if (task == "obb" && !labels_set) labels_path = "config/dota_labels.txt";

  labels_path = ResolveLabelsPath(labels_path, argv[0]);
  std::vector<std::string> labels = YoloRKNN::LoadLabels(labels_path);
  if (labels.empty()) {
    std::fprintf(stderr, "warning: label file '%s' not found or empty; using class ids\n",
                 labels_path.c_str());
  }

  std::vector<std::string> image_paths;
  for (const auto& in : input_args) {
    std::error_code ec;
    const fs::path p(in);
    if (fs::is_directory(p, ec)) {
      std::vector<fs::path> found;
  for (const auto& entry : fs::directory_iterator(p, ec)) {
        if (entry.is_regular_file() && HasImageExt(entry.path())) found.push_back(entry.path());
      }
      std::sort(found.begin(), found.end());
      for (const auto& f : found) image_paths.push_back(f.string());
    } else if (fs::is_regular_file(p, ec)) {
      image_paths.push_back(in);
    } else {
      std::fprintf(stderr, "input not found: %s\n", in.c_str());
      return 2;
    }
  }
  if (image_paths.empty()) {
    std::fprintf(stderr, "no input images found\n");
    return 2;
  }

  std::error_code ec;
  fs::create_directories(out_dir, ec);

  std::ofstream json_os;
  if (!json_path.empty()) {
    json_os.open(json_path, std::ios::out | std::ios::trunc);
    if (!json_os) {
      std::fprintf(stderr, "cannot open json output: %s\n", json_path.c_str());
      return 2;
    }
  }
  std::ofstream timings_os;
  if (!timings_path.empty()) {
    timings_os.open(timings_path, std::ios::out | std::ios::trunc);
    if (!timings_os) {
      std::fprintf(stderr, "cannot open timings output: %s\n", timings_path.c_str());
      return 2;
    }
  }
  const bool quiet = !json_path.empty();

  auto model = CreateYoloModel(task, labels);
  if (!model) {
    std::fprintf(stderr, "failed to create model for task '%s'\n", task.c_str());
    return 1;
  }
  model->SetConfThreshold(conf);
  model->SetIouThreshold(iou);
  model->SetMaxDetections(max_det);

  std::string err;
  if (!model->Init(model_path, &err)) {
    std::fprintf(stderr, "model init failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("Model: %s | task=%s | input=%dx%d | outputs=%d | labels=%zu\n", model_stem.c_str(),
              task.c_str(), model->InputWidth(), model->InputHeight(), model->NumOutputs(),
              labels.size());

  // Optional benchmark on the first image.
  if (bench > 0) {
    using Clock = std::chrono::steady_clock;
    Image bench_img;
    const auto load_t0 = Clock::now();
    if (!LoadImage(image_paths[0], bench_img, &err)) {
      std::fprintf(stderr, "benchmark load failed: %s\n", err.c_str());
      return 1;
    }
    const double read_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - load_t0).count();
    std::vector<Detection> dets;
    double sum_total = 0.0, sum_pre = 0.0, sum_npu = 0.0, sum_out = 0.0, sum_post = 0.0;
    double mn = 1e9, mx = 0.0;
    for (int i = 0; i < bench; ++i) {
      if (!model->Infer(bench_img, dets, &err)) {
        std::fprintf(stderr, "benchmark infer failed: %s\n", err.c_str());
        return 1;
      }
      const TimingBreakdown& tm = model->LastTimings();
      const double ms = model->LastInferMs();
      sum_total += ms;
      sum_pre += tm.preprocess_ms;
      sum_npu += tm.npu_ms;
      sum_out += tm.output_ms;
      sum_post += tm.postprocess_ms;
      mn = std::min(mn, ms);
      mx = std::max(mx, ms);
    }
    std::printf(
        "Benchmark: %d runs on %s | avg=%.2f ms | min=%.2f ms | max=%.2f ms\n"
        "  Breakdown avg: preprocess=%.2f ms | npu=%.2f ms | output=%.2f ms | "
        "postprocess=%.2f ms | read_once=%.2f ms\n",
        bench, image_paths[0].c_str(), sum_total / bench, mn, mx, sum_pre / bench,
        sum_npu / bench, sum_out / bench, sum_post / bench, read_ms);
  }

  int failures = 0;
  using Clock = std::chrono::steady_clock;

  auto load_and_prep = [&](const std::string& path) -> LoadedFrame {
    LoadedFrame f;
    f.path = path;
    const auto t0 = Clock::now();
    if (!LoadImage(path, f.img, &f.err)) return f;
    f.read_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    // Preprocess is context-free (no rknn state), safe to run off the main thread.
    if (!model->Preprocess(f.img, f.prep, &f.err)) return f;
    f.ok = true;
    return f;
  };

  LoadedFrame cur = load_and_prep(image_paths[0]);
  for (size_t idx = 0; idx < image_paths.size(); ++idx) {
    const std::string& image_path = image_paths[idx];
    // Overlap read+letterbox of the next image with the current NPU inference.
    std::future<LoadedFrame> next;
    if (idx + 1 < image_paths.size()) {
      next = std::async(std::launch::async, load_and_prep, image_paths[idx + 1]);
    }
    if (!cur.ok) {
      std::fprintf(stderr, "[ERROR] %s\n", cur.err.c_str());
      ++failures;
      if (next.valid()) cur = next.get();
      continue;
    }
    std::vector<Detection> dets;
    if (!model->InferPrepared(cur.prep, cur.img, dets, &err)) {
      std::fprintf(stderr, "[ERROR] %s: %s\n", image_path.c_str(), err.c_str());
      ++failures;
      if (next.valid()) cur = next.get();
      continue;
    }
    const double read_ms = cur.read_ms;
    const Image& img = cur.img;
    const TimingBreakdown tm = model->LastTimings();
    double draw_ms = 0.0;

    char title[160];
    if (!no_draw) {
      const auto draw_t0 = Clock::now();
      std::snprintf(title, sizeof(title), "%s | %s | %.1f ms | %zu det", model_stem.c_str(),
                    task.c_str(), model->LastInferMs(), dets.size());
      Image annotated;
      model->Draw(img, dets, annotated, title);

      const fs::path out_path =
          fs::path(out_dir) / (model_stem + "_" + fs::path(image_path).stem().string() + ".jpg");
      if (!SaveImageJpg(out_path.string(), annotated, 92, &err)) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        ++failures;
        if (next.valid()) cur = next.get();
        continue;
      }
      draw_ms = std::chrono::duration<double, std::milli>(Clock::now() - draw_t0).count();
      if (!quiet) {
        std::printf("[%s] %s -> %s | detections=%zu | %.1f ms (read=%.1f pre=%.1f npu=%.1f "
                    "out=%.1f post=%.1f draw=%.1f)\n",
                    model_stem.c_str(), image_path.c_str(), out_path.string().c_str(),
                    dets.size(), model->LastInferMs(), read_ms, tm.preprocess_ms, tm.npu_ms,
                    tm.output_ms, tm.postprocess_ms, draw_ms);
      }
    } else if (!quiet) {
      std::printf("[%s] %s | detections=%zu | %.1f ms (read=%.1f pre=%.1f npu=%.1f out=%.1f "
                  "post=%.1f)\n",
                  model_stem.c_str(), image_path.c_str(), dets.size(), model->LastInferMs(),
                  read_ms, tm.preprocess_ms, tm.npu_ms, tm.output_ms, tm.postprocess_ms);
    }

    const std::string file_name = fs::path(image_path).filename().string();
    const int image_id = ImageIdFromPath(image_path);
    if (json_os.is_open()) {
      for (const auto& d : dets) {
        WritePredictionJson(json_os, d, *model, file_name, image_id, img.width, img.height);
      }
    }
    if (timings_os.is_open()) {
      const double total_ms = read_ms + tm.total_ms + draw_ms;
      timings_os << "{\"file_name\":\"" << EscapeJson(file_name) << "\",\"file\":\""
                 << EscapeJson(image_path) << "\",\"read_ms\":" << std::fixed
                 << std::setprecision(3) << read_ms
                 << ",\"preprocess_ms\":" << tm.preprocess_ms
                 << ",\"npu_ms\":" << tm.npu_ms
                 << ",\"output_ms\":" << tm.output_ms
                 << ",\"postprocess_ms\":" << tm.postprocess_ms
                 << ",\"infer_ms\":" << tm.total_ms
                 << ",\"draw_ms\":" << draw_ms
                 << ",\"total_ms\":" << total_ms
                 << ",\"detections\":" << dets.size() << "}\n";
    }
    if (!quiet) {
      for (size_t i = 0; i < dets.size(); ++i) PrintDetection(dets[i], *model);
    }
    if (next.valid()) cur = next.get();
  }

  return failures == 0 ? 0 : 1;
}

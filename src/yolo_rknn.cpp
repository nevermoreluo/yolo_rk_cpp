#include "yolo_rknn.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

std::unique_ptr<YoloRKNN> CreatePoseYolo(std::vector<std::string> labels);
std::unique_ptr<YoloRKNN> CreateSegYolo(std::vector<std::string> labels);

namespace {

inline int ClampI(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline float ClampF(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline uint8_t ToU8(float v) {
  v = ClampF(v, 0.0f, 255.0f);
  return static_cast<uint8_t>(std::lround(v));
}

}  // namespace

YoloRKNN::~YoloRKNN() { Release(); }

void YoloRKNN::Release() {
  if (ctx_ != 0) {
    rknn_destroy(ctx_);
    ctx_ = 0;
  }
  initialized_ = false;
}

std::vector<std::string> YoloRKNN::LoadLabels(const std::string& path) {
  std::vector<std::string> labels;
  std::ifstream ifs(path);
  std::string line;
  while (std::getline(ifs, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
      line.pop_back();
    }
    if (!line.empty()) labels.push_back(line);
  }
  return labels;
}

const std::string& YoloRKNN::Label(int id) const {
  static const std::string kUnknown = "unknown";
  if (id >= 0 && id < static_cast<int>(labels_.size())) return labels_[id];
  return kUnknown;
}

bool YoloRKNN::Init(const std::string& model_path, std::string* err) {
  Release();
  if (labels_.empty()) labels_.push_back("person");

  int ret = rknn_init(&ctx_, const_cast<char*>(model_path.c_str()), 0, 0, nullptr);
  if (ret != RKNN_SUCC) {
    if (err) {
      *err = "rknn_init failed for '" + model_path + "' ret=" + std::to_string(ret);
    }
    ctx_ = 0;
    return false;
  }

  rknn_input_output_num io_num{};
  ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN_SUCC) {
    if (err) *err = "rknn_query IN_OUT_NUM failed ret=" + std::to_string(ret);
    Release();
    return false;
  }
  if (io_num.n_input != 1 || io_num.n_output == 0) {
    if (err) {
      *err = "unsupported model I/O count: inputs=" + std::to_string(io_num.n_input) +
             " outputs=" + std::to_string(io_num.n_output);
    }
    Release();
    return false;
  }
  n_outputs_ = static_cast<int>(io_num.n_output);

  // Determine the square model input size from the input element count.
  rknn_tensor_attr in_attr{};
  in_attr.index = 0;
  ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
  if (ret != RKNN_SUCC) {
    if (err) *err = "rknn_query INPUT_ATTR failed ret=" + std::to_string(ret);
    Release();
    return false;
  }
  if (in_attr.n_elems > 0 && in_attr.n_elems % 3 == 0) {
    const int side = static_cast<int>(std::lround(std::sqrt(in_attr.n_elems / 3.0)));
    if (side > 0) {
      input_w_ = side;
      input_h_ = side;
    }
  }
  output_elems_.clear();
  output_dims_.clear();
  for (int i = 0; i < n_outputs_; ++i) {
    rknn_tensor_attr out_attr{};
    out_attr.index = static_cast<uint32_t>(i);
    ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
    if (ret != RKNN_SUCC) {
      if (err) {
        *err = "rknn_query OUTPUT_ATTR failed for output " + std::to_string(i) +
               " ret=" + std::to_string(ret);
      }
      Release();
      return false;
    }
    output_elems_.push_back(out_attr.n_elems);
    std::vector<int> dims;
    for (uint32_t d = 0; d < out_attr.n_dims; ++d) dims.push_back(static_cast<int>(out_attr.dims[d]));
    output_dims_.push_back(std::move(dims));
  }

  initialized_ = true;
  return true;
}

void YoloRKNN::LetterBox(const Image& src, int in_w, int in_h, std::vector<uint8_t>& dst,
                         PreprocInfo& pp) {
  dst.assign(static_cast<size_t>(in_w) * in_h * 3, 114);
  const float scale = std::min(static_cast<float>(in_w) / src.width,
                               static_cast<float>(in_h) / src.height);
  int new_w = std::max(1, static_cast<int>(std::lround(src.width * scale)));
  int new_h = std::max(1, static_cast<int>(std::lround(src.height * scale)));
  new_w = std::min(new_w, in_w);
  new_h = std::min(new_h, in_h);
  const int pad_l = (in_w - new_w) / 2;
  const int pad_t = (in_h - new_h) / 2;

  pp.input_w = in_w;
  pp.input_h = in_h;
  pp.pad_x = pad_l;
  pp.pad_y = pad_t;
  pp.gain_x = static_cast<float>(new_w) / src.width;
  pp.gain_y = static_cast<float>(new_h) / src.height;

  // Bilinear resize of the RGB image into the letterbox canvas.
  for (int y = 0; y < new_h; ++y) {
    const float sy = (y + 0.5f) * src.height / new_h - 0.5f;
    const int y0 = ClampI(static_cast<int>(std::floor(sy)), 0, src.height - 1);
    const int y1 = ClampI(y0 + 1, 0, src.height - 1);
    const float fy = ClampF(sy - y0, 0.0f, 1.0f);
    for (int x = 0; x < new_w; ++x) {
      const float sx = (x + 0.5f) * src.width / new_w - 0.5f;
      const int x0 = ClampI(static_cast<int>(std::floor(sx)), 0, src.width - 1);
      const int x1 = ClampI(x0 + 1, 0, src.width - 1);
      const float fx = ClampF(sx - x0, 0.0f, 1.0f);
      const uint8_t* p00 = src.Pixel(x0, y0);
      const uint8_t* p10 = src.Pixel(x1, y0);
      const uint8_t* p01 = src.Pixel(x0, y1);
      const uint8_t* p11 = src.Pixel(x1, y1);
      uint8_t* out = &dst[(static_cast<size_t>(pad_t + y) * in_w + (pad_l + x)) * 3];
      for (int c = 0; c < 3; ++c) {
        const float top = p00[c] * (1.0f - fx) + p10[c] * fx;
        const float bot = p01[c] * (1.0f - fx) + p11[c] * fx;
        out[c] = ToU8(top * (1.0f - fy) + bot * fy);
      }
    }
  }
}

Box YoloRKNN::MapBox(float x1, float y1, float x2, float y2, const PreprocInfo& pp,
                     const Image& orig) {
  Box b;
  b.x1 = ClampF((x1 - pp.pad_x) / pp.gain_x, 0.0f, static_cast<float>(orig.width - 1));
  b.y1 = ClampF((y1 - pp.pad_y) / pp.gain_y, 0.0f, static_cast<float>(orig.height - 1));
  b.x2 = ClampF((x2 - pp.pad_x) / pp.gain_x, 0.0f, static_cast<float>(orig.width - 1));
  b.y2 = ClampF((y2 - pp.pad_y) / pp.gain_y, 0.0f, static_cast<float>(orig.height - 1));
  if (b.x2 < b.x1) std::swap(b.x1, b.x2);
  if (b.y2 < b.y1) std::swap(b.y1, b.y2);
  return b;
}

void YoloRKNN::MapPoint(float& x, float& y, const PreprocInfo& pp, const Image& orig) {
  x = ClampF((x - pp.pad_x) / pp.gain_x, 0.0f, static_cast<float>(orig.width - 1));
  y = ClampF((y - pp.pad_y) / pp.gain_y, 0.0f, static_cast<float>(orig.height - 1));
}

float YoloRKNN::IoU(const Box& a, const Box& b) {
  const float ix1 = std::max(a.x1, b.x1);
  const float iy1 = std::max(a.y1, b.y1);
  const float ix2 = std::min(a.x2, b.x2);
  const float iy2 = std::min(a.y2, b.y2);
  const float iw = std::max(0.0f, ix2 - ix1);
  const float ih = std::max(0.0f, iy2 - iy1);
  const float inter = iw * ih;
  const float area_a = std::max(0.0f, a.width()) * std::max(0.0f, a.height());
  const float area_b = std::max(0.0f, b.width()) * std::max(0.0f, b.height());
  const float uni = area_a + area_b - inter;
  return uni > 1e-6f ? inter / uni : 0.0f;
}

void YoloRKNN::NMS(std::vector<Detection>& dets, float iou_thresh, int max_det) {
  std::stable_sort(dets.begin(), dets.end(),
                   [](const Detection& a, const Detection& b) { return a.box.score > b.box.score; });
  std::vector<bool> removed(dets.size(), false);
  std::vector<Detection> kept;
  kept.reserve(std::min(static_cast<int>(dets.size()), max_det));
  for (size_t i = 0; i < dets.size(); ++i) {
    if (removed[i]) continue;
    if (static_cast<int>(kept.size()) >= max_det) break;
    kept.push_back(dets[i]);
    for (size_t j = i + 1; j < dets.size(); ++j) {
      if (removed[j] || dets[j].box.class_id != dets[i].box.class_id) continue;
      if (IoU(dets[i].box, dets[j].box) > iou_thresh) removed[j] = true;
    }
  }
  dets = std::move(kept);
}

bool YoloRKNN::Infer(const Image& img, std::vector<Detection>& dets, std::string* err) {
  dets.clear();
  last_timings_ = TimingBreakdown{};
  if (!initialized_) {
    if (err) *err = "model not initialized";
    return false;
  }
  if (img.Empty()) {
    if (err) *err = "empty input image";
    return false;
  }
  using Clock = std::chrono::steady_clock;
  auto MsSince = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };

  const auto t0 = Clock::now();
  std::vector<uint8_t> input_buf;
  PreprocInfo pp;
  LetterBox(img, input_w_, input_h_, input_buf, pp);

  rknn_input inputs[1];
  std::memset(inputs, 0, sizeof(inputs));
  inputs[0].index = 0;
  inputs[0].buf = input_buf.data();
  inputs[0].size = static_cast<uint32_t>(input_buf.size());
  inputs[0].type = RKNN_TENSOR_UINT8;
  inputs[0].fmt = RKNN_TENSOR_NHWC;
  inputs[0].pass_through = 0;
  int ret = rknn_inputs_set(ctx_, 1, inputs);
  if (ret != RKNN_SUCC) {
    if (err) *err = "rknn_inputs_set failed ret=" + std::to_string(ret);
    return false;
  }
  const auto t_pre = Clock::now();

  ret = rknn_run(ctx_, nullptr);
  if (ret != RKNN_SUCC) {
    if (err) *err = "rknn_run failed ret=" + std::to_string(ret);
    return false;
  }
  const auto t_npu = Clock::now();

  std::vector<rknn_output> outputs(n_outputs_);
  std::memset(outputs.data(), 0, sizeof(rknn_output) * n_outputs_);
  for (int i = 0; i < n_outputs_; ++i) {
    outputs[i].index = static_cast<uint32_t>(i);
    outputs[i].want_float = 1;
    outputs[i].is_prealloc = 0;
  }
  ret = rknn_outputs_get(ctx_, n_outputs_, outputs.data(), nullptr);
  if (ret != RKNN_SUCC) {
    if (err) *err = "rknn_outputs_get failed ret=" + std::to_string(ret);
    return false;
  }
  std::vector<Tensor> tensors(n_outputs_);
  for (int i = 0; i < n_outputs_; ++i) {
    const size_t count = output_elems_[i];
    tensors[i].data.resize(count);
    if (i < static_cast<int>(output_dims_.size())) tensors[i].dims = output_dims_[i];
    if (count > 0 && outputs[i].buf != nullptr) {
      std::memcpy(tensors[i].data.data(), outputs[i].buf, count * sizeof(float));
    }
  }
  rknn_outputs_release(ctx_, n_outputs_, outputs.data());
  const auto t_out = Clock::now();

  if (!Decode(tensors, pp, img, dets, err)) return false;
  const auto t_end = Clock::now();

  last_timings_.preprocess_ms = MsSince(t0, t_pre);
  last_timings_.npu_ms = MsSince(t_pre, t_npu);
  last_timings_.output_ms = MsSince(t_npu, t_out);
  last_timings_.postprocess_ms = MsSince(t_out, t_end);
  last_timings_.total_ms = MsSince(t0, t_end);
  last_infer_ms_ = last_timings_.total_ms;
  return true;
}

std::string YoloRKNN::DetectionLabel(const Detection& d) const {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%s %.2f", Label(d.box.class_id).c_str(), d.box.score);
  return std::string(buf);
}

void YoloRKNN::Draw(const Image& img, const std::vector<Detection>& dets, Image& out,
                    const std::string& title) const {
  out = img;
  DrawExtra(img, dets, out);

  for (const auto& d : dets) {
    const Color color = ClassColor(d.box.class_id);
    const int x0 = static_cast<int>(std::lround(d.box.x1));
    const int y0 = static_cast<int>(std::lround(d.box.y1));
    const int x1 = static_cast<int>(std::lround(d.box.x2));
    const int y1 = static_cast<int>(std::lround(d.box.y2));
    DrawRect(out, x0, y0, x1, y1, color, 2);
    const std::string text = DetectionLabel(d);
    const int th = TextHeight(2);
    DrawLabel(out, x0, std::max(0, y0 - th - 2), text, Color{255, 255, 255}, color, 2, 0.78f);
  }

  if (!title.empty()) {
    DrawLabel(out, 8, 8, title, Color{255, 255, 255}, Color{15, 15, 15}, 2, 0.72f);
  }
}

std::unique_ptr<YoloRKNN> CreateYoloModel(const std::string& task,
                                          std::vector<std::string> labels) {
  if (task == "pose") return CreatePoseYolo(std::move(labels));
  if (task == "seg") return CreateSegYolo(std::move(labels));
  return nullptr;
}

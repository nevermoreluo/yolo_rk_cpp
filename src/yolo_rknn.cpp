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
std::unique_ptr<YoloRKNN> CreateDetectYolo(std::vector<std::string> labels);
std::unique_ptr<YoloRKNN> CreateObbYolo(std::vector<std::string> labels);

namespace {

inline int ClampI(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline float ClampF(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

using Clock = std::chrono::steady_clock;
inline double MsSince(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

inline void FillRow114(uint8_t* row, int pixels) {
  std::memset(row, 114, static_cast<size_t>(pixels) * 3);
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
  output_dims_.clear();
  output_bufs_.clear();
  output_zps_.clear();
  output_scales_.clear();
  output_req_.clear();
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
    if (out_attr.type != RKNN_TENSOR_INT8 ||
        out_attr.qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) {
      if (err) {
        *err = "output " + std::to_string(i) +
               " is not affine INT8 (type=" + std::to_string(out_attr.type) +
               " qnt=" + std::to_string(out_attr.qnt_type) + "); INT8 model required";
      }
      Release();
      return false;
    }
    std::vector<int> dims;
    for (uint32_t d = 0; d < out_attr.n_dims; ++d) dims.push_back(static_cast<int>(out_attr.dims[d]));
    output_dims_.push_back(std::move(dims));
    output_zps_.push_back(out_attr.zp);
    output_scales_.push_back(out_attr.scale);
    output_bufs_.emplace_back(out_attr.n_elems);

    rknn_output req{};
    req.want_float = 0;
    req.is_prealloc = 1;
    req.index = static_cast<uint32_t>(i);
    req.buf = output_bufs_.back().data();
    req.size = out_attr.n_elems;
    output_req_.push_back(req);
  }

  initialized_ = true;
  return true;
}

// Fixed-point bilinear (8-bit weights) letterbox. Only the padding bands are
// filled with 114; column source indices/weights are precomputed once per row
// set, and row pointers are hoisted out of the inner loop.
void YoloRKNN::LetterBox(const Image& src, int in_w, int in_h, std::vector<uint8_t>& dst,
                         PreprocInfo& pp) {
  dst.resize(static_cast<size_t>(in_w) * in_h * 3);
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

  // Fill padding only: top/bottom bands plus left/right strips.
  for (int y = 0; y < pad_t; ++y) {
    FillRow114(&dst[static_cast<size_t>(y) * in_w * 3], in_w);
  }
  for (int y = pad_t + new_h; y < in_h; ++y) {
    FillRow114(&dst[static_cast<size_t>(y) * in_w * 3], in_w);
  }
  if (pad_l > 0 || in_w - pad_l - new_w > 0) {
    for (int y = pad_t; y < pad_t + new_h; ++y) {
      uint8_t* row = &dst[(static_cast<size_t>(y) * in_w) * 3];
      FillRow114(row, pad_l);
      FillRow114(row + static_cast<size_t>(pad_l + new_w) * 3, in_w - pad_l - new_w);
    }
  }

  // Column mapping (shared by all rows): src x indices and fixed-point fx.
  std::vector<int> col_x0(new_w), col_x1(new_w);
  std::vector<int> col_fx(new_w);
  for (int x = 0; x < new_w; ++x) {
    const float sx = (x + 0.5f) * src.width / new_w - 0.5f;
    const int x0 = ClampI(static_cast<int>(std::floor(sx)), 0, src.width - 1);
    col_x0[x] = x0;
    col_x1[x] = ClampI(x0 + 1, 0, src.width - 1);
    col_fx[x] = ClampI(static_cast<int>(std::lround((sx - x0) * 256.0f)), 0, 256);
  }

  for (int y = 0; y < new_h; ++y) {
    const float sy = (y + 0.5f) * src.height / new_h - 0.5f;
    const int y0 = ClampI(static_cast<int>(std::floor(sy)), 0, src.height - 1);
    const int y1 = ClampI(y0 + 1, 0, src.height - 1);
    const int fy = ClampI(static_cast<int>(std::lround((sy - y0) * 256.0f)), 0, 256);
    const int wfy = 256 - fy;
    const uint8_t* row0 = &src.data[static_cast<size_t>(y0) * src.width * 3];
    const uint8_t* row1 = &src.data[static_cast<size_t>(y1) * src.width * 3];
    uint8_t* out = &dst[(static_cast<size_t>(pad_t + y) * in_w + pad_l) * 3];
    for (int x = 0; x < new_w; ++x) {
      const int fx = col_fx[x];
      const int wfx = 256 - fx;
      const uint8_t* p00 = row0 + static_cast<size_t>(col_x0[x]) * 3;
      const uint8_t* p10 = row0 + static_cast<size_t>(col_x1[x]) * 3;
      const uint8_t* p01 = row1 + static_cast<size_t>(col_x0[x]) * 3;
      const uint8_t* p11 = row1 + static_cast<size_t>(col_x1[x]) * 3;
      const int b0 = p00[0] * wfx + p10[0] * fx;
      const int b1 = p01[0] * wfx + p11[0] * fx;
      const int g0 = p00[1] * wfx + p10[1] * fx;
      const int g1 = p01[1] * wfx + p11[1] * fx;
      const int r0 = p00[2] * wfx + p10[2] * fx;
      const int r1 = p01[2] * wfx + p11[2] * fx;
      out[0] = static_cast<uint8_t>((b0 * wfy + b1 * fy + 32768) >> 16);
      out[1] = static_cast<uint8_t>((g0 * wfy + g1 * fy + 32768) >> 16);
      out[2] = static_cast<uint8_t>((r0 * wfy + r1 * fy + 32768) >> 16);
      out += 3;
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

struct RPoint {
  float x;
  float y;
};

std::array<RPoint, 4> ObbCorners(const Detection& d) {
  const float c = std::cos(d.obb_angle);
  const float s = std::sin(d.obb_angle);
  const float hw = d.obb_w * 0.5f;
  const float hh = d.obb_h * 0.5f;
  const float v1x = hw * c, v1y = hw * s;
  const float v2x = -hh * s, v2y = hh * c;
  const float rx = d.obb_cx + v1x, ry = d.obb_cy + v1y;
  const float lx = d.obb_cx - v1x, ly = d.obb_cy - v1y;
  return {{{rx + v2x, ry + v2y}, {rx - v2x, ry - v2y},
           {lx - v2x, ly - v2y}, {lx + v2x, ly + v2y}}};
}

std::vector<RPoint> ClipPolygon(const std::vector<RPoint>& subject,
                                const std::array<RPoint, 4>& clip) {
  double area = 0.0;
  for (int i = 0; i < 4; ++i) {
    const RPoint& a = clip[i];
    const RPoint& b = clip[(i + 1) % 4];
    area += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  const float orient = area >= 0.0 ? 1.0f : -1.0f;
  auto cross_edge = [](const RPoint& a, const RPoint& b, const RPoint& p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
  };
  auto intersect = [&cross_edge](const RPoint& p, const RPoint& q,
                                 const RPoint& a, const RPoint& b) {
    const float fp = cross_edge(a, b, p);
    const float fq = cross_edge(a, b, q);
    const float denom = fp - fq;
    const float t = std::fabs(denom) > 1e-9f ? fp / denom : 0.0f;
    return RPoint{p.x + t * (q.x - p.x), p.y + t * (q.y - p.y)};
  };
  std::vector<RPoint> out = subject;
  for (int i = 0; i < 4 && !out.empty(); ++i) {
    const RPoint& a = clip[i];
    const RPoint& b = clip[(i + 1) % 4];
    std::vector<RPoint> input = std::move(out);
    out.clear();
    for (size_t k = 0; k < input.size(); ++k) {
      const RPoint& cur = input[k];
      const RPoint& prev = input[(k + input.size() - 1) % input.size()];
      const bool cur_in = orient * cross_edge(a, b, cur) >= 0.0f;
      const bool prev_in = orient * cross_edge(a, b, prev) >= 0.0f;
      if (cur_in) {
        if (!prev_in) out.push_back(intersect(prev, cur, a, b));
        out.push_back(cur);
      } else if (prev_in) {
        out.push_back(intersect(prev, cur, a, b));
      }
    }
  }
  return out;
}

float PolygonArea(const std::vector<RPoint>& poly) {
  double area = 0.0;
  for (size_t i = 0; i < poly.size(); ++i) {
    const RPoint& a = poly[i];
    const RPoint& b = poly[(i + 1) % poly.size()];
    area += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  return static_cast<float>(std::fabs(area) * 0.5);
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

float YoloRKNN::RotatedIoU(const Detection& a, const Detection& b) {
  const auto ca = ObbCorners(a);
  const auto cb = ObbCorners(b);
  const std::vector<RPoint> subject(ca.begin(), ca.end());
  const std::vector<RPoint> inter_poly = ClipPolygon(subject, cb);
  const float inter = PolygonArea(inter_poly);
  const float area_a = std::fabs(a.obb_w * a.obb_h);
  const float area_b = std::fabs(b.obb_w * b.obb_h);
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
      const float iou = (dets[i].has_obb && dets[j].has_obb)
                            ? RotatedIoU(dets[i], dets[j])
                            : IoU(dets[i].box, dets[j].box);
      if (iou > iou_thresh) removed[j] = true;
    }
  }
  dets = std::move(kept);
}

bool YoloRKNN::Preprocess(const Image& img, PreparedInput& out, std::string* err) {
  if (!initialized_) {
    if (err) *err = "model not initialized";
    return false;
  }
  if (img.Empty()) {
    if (err) *err = "empty input image";
    return false;
  }
  const auto t0 = Clock::now();
  LetterBox(img, input_w_, input_h_, out.buf, out.pp);
  out.letterbox_ms = MsSince(t0, Clock::now());
  return true;
}

bool YoloRKNN::InferPrepared(const PreparedInput& prep, const Image& orig,
                             std::vector<Detection>& dets, std::string* err) {
  dets.clear();
  last_timings_ = TimingBreakdown{};
  if (!initialized_) {
    if (err) *err = "model not initialized";
    return false;
  }

  const auto t0 = Clock::now();
  rknn_input inputs[1];
  std::memset(inputs, 0, sizeof(inputs));
  inputs[0].index = 0;
  inputs[0].buf = const_cast<uint8_t*>(prep.buf.data());
  inputs[0].size = static_cast<uint32_t>(prep.buf.size());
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

  ret = rknn_outputs_get(ctx_, n_outputs_, output_req_.data(), nullptr);
  if (ret != RKNN_SUCC) {
    if (err) *err = "rknn_outputs_get failed ret=" + std::to_string(ret);
    return false;
  }
  rknn_outputs_release(ctx_, n_outputs_, output_req_.data());
  const auto t_out = Clock::now();

  std::vector<TensorView> tensors(n_outputs_);
  for (int i = 0; i < n_outputs_; ++i) {
    tensors[i].data = output_bufs_[i].data();
    tensors[i].size = output_bufs_[i].size();
    tensors[i].dims = output_dims_[i];
    tensors[i].zp = output_zps_[i];
    tensors[i].scale = output_scales_[i];
  }

  if (!Decode(tensors, prep.pp, orig, dets, err)) return false;
  const auto t_end = Clock::now();

  last_timings_.preprocess_ms = prep.letterbox_ms + MsSince(t0, t_pre);
  last_timings_.npu_ms = MsSince(t_pre, t_npu);
  last_timings_.output_ms = MsSince(t_npu, t_out);
  last_timings_.postprocess_ms = MsSince(t_out, t_end);
  last_timings_.total_ms = last_timings_.preprocess_ms + last_timings_.npu_ms +
                           last_timings_.output_ms + last_timings_.postprocess_ms;
  last_infer_ms_ = last_timings_.total_ms;
  return true;
}

bool YoloRKNN::Infer(const Image& img, std::vector<Detection>& dets, std::string* err) {
  PreparedInput prep;
  if (!Preprocess(img, prep, err)) return false;
  return InferPrepared(prep, img, dets, err);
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
    if (d.has_obb) {
      DrawRotatedBox(out, d.obb_cx, d.obb_cy, d.obb_w, d.obb_h, d.obb_angle, color, 2);
    } else {
      DrawRect(out, x0, y0, x1, y1, color, 2);
    }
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
  if (task == "detect") return CreateDetectYolo(std::move(labels));
  if (task == "obb") return CreateObbYolo(std::move(labels));
  return nullptr;
}

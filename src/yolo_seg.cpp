#include "yolo_rknn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

inline int ClampI(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Bilinear sample of a 160x160 prototype mask at pixel-index coordinates.
float SampleProtoMask(const uint8_t* mask, int w, int h, float x, float y) {
  const int x0 = ClampI(static_cast<int>(std::floor(x)), 0, w - 1);
  const int y0 = ClampI(static_cast<int>(std::floor(y)), 0, h - 1);
  const int x1 = ClampI(x0 + 1, 0, w - 1);
  const int y1 = ClampI(y0 + 1, 0, h - 1);
  const float fx = std::max(0.0f, std::min(1.0f, x - x0));
  const float fy = std::max(0.0f, std::min(1.0f, y - y0));
  const float top = mask[y0 * w + x0] * (1.0f - fx) + mask[y0 * w + x1] * fx;
  const float bot = mask[y1 * w + x0] * (1.0f - fx) + mask[y1 * w + x1] * fx;
  return top * (1.0f - fy) + bot * fy;
}

inline float Sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.0f + e);
}

// Distribution-Focal-Loss box head: weighted sum of 16 bins for one side.
inline float DflSide(const float* data, int side, int hw, int p) {
  float mx = -1e30f;
  for (int k = 0; k < 16; ++k) {
    const float v = data[(side * 16 + k) * hw + p];
    if (v > mx) mx = v;
  }
  float sum = 0.0f;
  float acc = 0.0f;
  for (int k = 0; k < 16; ++k) {
    const float e = std::exp(data[(side * 16 + k) * hw + p] - mx);
    sum += e;
    acc += e * k;
  }
  return acc / sum;
}

}  // namespace

// Official Ultralytics RKNN export (head-cut) for segmentation:
//   10 outputs = 3 scales (stride 8/16/32) x (box, class, mask coefficients)
//   + 1 proto output [1,32,160,160].
//   v8/v11: box 64 channels (DFL 16 bins); yolo26: box 4 direct ltrb.
// Outputs are NCHW float tensors; boxes, scores, coefficients and masks are
// decoded on host, then NMS and mask rasterization are applied.
class SegYolo : public YoloRKNN {
 public:
  explicit SegYolo(std::vector<std::string> labels) { labels_ = std::move(labels); }

 protected:
  bool Decode(const std::vector<Tensor>& outs, const PreprocInfo& pp, const Image& orig,
              std::vector<Detection>& dets, std::string* err) override {
    if (outs.size() != 10) {
      if (err) {
        *err = "official RKNN seg model requires 10 head outputs, got " +
               std::to_string(outs.size()) +
               " (export with Ultralytics format=rknn, do not use legacy dense models)";
      }
      return false;
    }
    constexpr int kProtoPlanes = kNumMaskCoeffs * kProtoSize * kProtoSize;
    std::vector<Detection> cand;
    const Tensor* box_t[3] = {nullptr, nullptr, nullptr};
    const Tensor* cls_t[3] = {nullptr, nullptr, nullptr};
    const Tensor* coef_t[3] = {nullptr, nullptr, nullptr};
    const Tensor* proto_t = nullptr;
    int is_dfl = -1;
    for (const auto& t : outs) {
      if (t.dims.size() != 4) continue;
      const int c = t.dims[1], h = t.dims[2], w = t.dims[3];
      if (c == kNumMaskCoeffs && h == kProtoSize && w == kProtoSize) {
        proto_t = &t;
        continue;
      }
      if (h != w) continue;
      const int si = (h == 80) ? 0 : (h == 40) ? 1 : (h == 20) ? 2 : -1;
      if (si < 0) continue;
      if (c == 4 || c == 64) {
        box_t[si] = &t;
        const int f = (c == 64) ? 1 : 0;
        if (is_dfl < 0) is_dfl = f;
        else if (is_dfl != f) is_dfl = -2;
      } else if (c == kNumCocoClasses) {
        cls_t[si] = &t;
      } else if (c == kNumMaskCoeffs) {
        coef_t[si] = &t;
      }
    }
    if (!proto_t || is_dfl < 0 || !box_t[0] || !box_t[1] || !box_t[2] || !cls_t[0] ||
        !cls_t[1] || !cls_t[2] || !coef_t[0] || !coef_t[1] || !coef_t[2]) {
      if (err) *err = "official seg model: could not map 10 head outputs";
      return false;
    }
    const bool dfl = (is_dfl == 1);
    const int box_ch = dfl ? 64 : 4;
    cand.reserve(256);
    for (int s = 0; s < 3; ++s) {
      const int H = box_t[s]->dims[2];
      const int W = box_t[s]->dims[3];
      const int hw = H * W;
      if (box_t[s]->data.size() < static_cast<size_t>(box_ch) * hw ||
          cls_t[s]->data.size() < static_cast<size_t>(kNumCocoClasses) * hw ||
          coef_t[s]->data.size() < static_cast<size_t>(kNumMaskCoeffs) * hw) {
        if (err) *err = "official seg model: head output size mismatch";
        return false;
      }
      const float stride = static_cast<float>(pp.input_w) / W;
      const float* bd = box_t[s]->data.data();
      const float* cd = cls_t[s]->data.data();
      const float* md = coef_t[s]->data.data();
      for (int p = 0; p < hw; ++p) {
        float best_logit = -1e30f;
        int best_cls = 0;
        for (int c = 0; c < kNumCocoClasses; ++c) {
          const float v = cd[c * hw + p];
          if (v > best_logit) {
            best_logit = v;
            best_cls = c;
          }
        }
        const float score = Sigmoid(best_logit);
        if (!(score >= conf_thresh_)) continue;
        float l, t, r, b;
        if (dfl) {
          l = DflSide(bd, 0, hw, p);
          t = DflSide(bd, 1, hw, p);
          r = DflSide(bd, 2, hw, p);
          b = DflSide(bd, 3, hw, p);
        } else {
          l = bd[0 * hw + p];
          t = bd[1 * hw + p];
          r = bd[2 * hw + p];
          b = bd[3 * hw + p];
        }
        const float gx = static_cast<float>(p % W) + 0.5f;
        const float gy = static_cast<float>(p / W) + 0.5f;
        Detection d;
        d.box = MapBox((gx - l) * stride, (gy - t) * stride, (gx + r) * stride,
                       (gy + b) * stride, pp, orig);
        d.box.score = score;
        d.box.class_id = best_cls;
        for (int c = 0; c < kNumMaskCoeffs; ++c) {
          d.mask_coeff[c] = md[c * hw + p];
        }
        cand.push_back(std::move(d));
      }
    }

    const std::vector<float>& proto = proto_t->data;
    if (proto.size() != static_cast<size_t>(kProtoPlanes)) {
      if (err) {
        *err = "unexpected proto output size " + std::to_string(proto.size()) +
               " (expected " + std::to_string(kProtoPlanes) + ")";
      }
      return false;
    }

    NMS(cand, iou_thresh_, max_det_);

    // Compute masks only for kept detections; proto planes are [32,160,160].
    const float* proto_ptr = proto.data();
    const int orig_w = orig.width;
    const int orig_h = orig.height;
    std::vector<uint8_t> proto_mask(static_cast<size_t>(kProtoSize) * kProtoSize);
    for (auto& d : cand) {
      // Logit = dot(coeff, proto) at each of the 160x160 proto cells.
      for (int p = 0; p < kProtoSize * kProtoSize; ++p) {
        float v = 0.0f;
        for (int c = 0; c < kNumMaskCoeffs; ++c) {
          v += d.mask_coeff[c] * proto_ptr[c * kProtoSize * kProtoSize + p];
        }
        // sigmoid(v) >= 0.5  <=>  v >= 0
        proto_mask[p] = (v >= 0.0f) ? 255 : 0;
      }

      d.mask.assign(static_cast<size_t>(orig_w) * orig_h, 0);
      const int bx0 = ClampI(static_cast<int>(std::floor(d.box.x1)), 0, orig_w - 1);
      const int by0 = ClampI(static_cast<int>(std::floor(d.box.y1)), 0, orig_h - 1);
      const int bx1 = ClampI(static_cast<int>(std::ceil(d.box.x2)), 0, orig_w - 1);
      const int by1 = ClampI(static_cast<int>(std::ceil(d.box.y2)), 0, orig_h - 1);
      for (int y = by0; y <= by1; ++y) {
        const float ly = (y + 0.5f) * pp.gain_y + pp.pad_y;
        const float py = ly / pp.input_h * kProtoSize - 0.5f;
        for (int x = bx0; x <= bx1; ++x) {
          const float lx = (x + 0.5f) * pp.gain_x + pp.pad_x;
          const float px = lx / pp.input_w * kProtoSize - 0.5f;
          const float v = SampleProtoMask(proto_mask.data(), kProtoSize, kProtoSize, px, py);
          if (v >= 127.5f) d.mask[static_cast<size_t>(y) * orig_w + x] = 255;
        }
      }
      d.has_mask = true;
    }

    dets = std::move(cand);
    return true;
  }

  void DrawExtra(const Image& img, const std::vector<Detection>& dets, Image& out) const override {
    (void)img;
    for (const auto& d : dets) {
      if (!d.has_mask || d.mask.size() != out.data.size() / 3) continue;
      const Color color = ClassColor(d.box.class_id);
      const int x0 = ClampI(static_cast<int>(std::floor(d.box.x1)), 0, out.width - 1);
      const int y0 = ClampI(static_cast<int>(std::floor(d.box.y1)), 0, out.height - 1);
      const int x1 = ClampI(static_cast<int>(std::ceil(d.box.x2)), 0, out.width - 1);
      const int y1 = ClampI(static_cast<int>(std::ceil(d.box.y2)), 0, out.height - 1);
      constexpr float kMaskAlpha = 0.45f;
      for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
          if (d.mask[static_cast<size_t>(y) * out.width + x] == 0) continue;
          uint8_t* p = out.Pixel(x, y);
          p[0] = static_cast<uint8_t>(std::lround(p[0] * (1 - kMaskAlpha) + color.r * kMaskAlpha));
          p[1] = static_cast<uint8_t>(std::lround(p[1] * (1 - kMaskAlpha) + color.g * kMaskAlpha));
          p[2] = static_cast<uint8_t>(std::lround(p[2] * (1 - kMaskAlpha) + color.b * kMaskAlpha));
        }
      }
    }
  }
};

std::unique_ptr<YoloRKNN> CreateSegYolo(std::vector<std::string> labels) {
  return std::unique_ptr<YoloRKNN>(new SegYolo(std::move(labels)));
}

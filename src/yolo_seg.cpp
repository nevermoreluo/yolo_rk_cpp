#include "yolo_rknn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

inline int ClampI(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Bilinear sample of a cropped proto mask at proto-index coordinates.
// (x, y) are absolute proto coordinates; the region starts at (rx, ry).
inline float SampleRegionMask(const uint8_t* mask, int rw, int rh, int rx, int ry,
                              float x, float y) {
  const float lx = x - rx;
  const float ly = y - ry;
  const int x0 = ClampI(static_cast<int>(std::floor(lx)), 0, rw - 1);
  const int y0 = ClampI(static_cast<int>(std::floor(ly)), 0, rh - 1);
  const int x1 = ClampI(x0 + 1, 0, rw - 1);
  const int y1 = ClampI(y0 + 1, 0, rh - 1);
  const float fx = std::max(0.0f, std::min(1.0f, lx - x0));
  const float fy = std::max(0.0f, std::min(1.0f, ly - y0));
  const float top = mask[y0 * rw + x0] * (1.0f - fx) + mask[y0 * rw + x1] * fx;
  const float bot = mask[y1 * rw + x0] * (1.0f - fx) + mask[y1 * rw + x1] * fx;
  return top * (1.0f - fy) + bot * fy;
}

inline float Sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.0f + e);
}

inline float Dequant(int8_t v, int32_t zp, float scale) {
  return (static_cast<int32_t>(v) - zp) * scale;
}

// Distribution-Focal-Loss box head: weighted sum of 16 bins for one side,
// dequantizing INT8 logits on the fly.
inline float DflSide(const int8_t* data, int32_t zp, float scale, int side, int hw, int p) {
  float mx = -1e30f;
  for (int k = 0; k < 16; ++k) {
    const float v = Dequant(data[(side * 16 + k) * hw + p], zp, scale);
    if (v > mx) mx = v;
  }
  float sum = 0.0f;
  float acc = 0.0f;
  for (int k = 0; k < 16; ++k) {
    const float e = std::exp(Dequant(data[(side * 16 + k) * hw + p], zp, scale) - mx);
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
// Outputs are native INT8 NCHW tensors. Class max is found with integer
// compares (dequant is monotonic), so box/coeff channels are only dequantized
// for surviving anchors. Masks are rasterized only inside each box's proto
// region instead of the full 160x160 proto, and the dot product reads the
// INT8 proto directly.
class SegYolo : public YoloRKNN {
 public:
  explicit SegYolo(std::vector<std::string> labels) { labels_ = std::move(labels); }

 protected:
  bool Decode(const std::vector<TensorView>& outs, const PreprocInfo& pp, const Image& orig,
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
    const TensorView* box_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* cls_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* coef_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* proto_t = nullptr;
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
    // sigmoid(x) >= conf  <=>  x >= log(conf / (1 - conf))
    const float logit_thr = std::log(conf_thresh_ / (1.0f - conf_thresh_));
    cand.reserve(256);

    std::vector<int8_t> best_v;     // best int8 logit per anchor
    std::vector<uint8_t> best_c;    // its class
    for (int s = 0; s < 3; ++s) {
      const int H = box_t[s]->dims[2];
      const int W = box_t[s]->dims[3];
      const int hw = H * W;
      if (box_t[s]->size < static_cast<size_t>(box_ch) * hw ||
          cls_t[s]->size < static_cast<size_t>(kNumCocoClasses) * hw ||
          coef_t[s]->size < static_cast<size_t>(kNumMaskCoeffs) * hw) {
        if (err) *err = "official seg model: head output size mismatch";
        return false;
      }
      const float stride = static_cast<float>(pp.input_w) / W;
      const int8_t* bd = box_t[s]->data;
      const int8_t* cd = cls_t[s]->data;
      const int8_t* md = coef_t[s]->data;
      const int32_t bzp = box_t[s]->zp, czp = cls_t[s]->zp, mzp = coef_t[s]->zp;
      const float bsc = box_t[s]->scale, csc = cls_t[s]->scale, msc = coef_t[s]->scale;

      // Per-anchor class max with integer compares (dequant is monotonic).
      best_v.assign(hw, -128);
      best_c.assign(hw, 0);
      for (int c = 0; c < kNumCocoClasses; ++c) {
        const int8_t* row = cd + static_cast<size_t>(c) * hw;
        for (int p = 0; p < hw; ++p) {
          if (row[p] > best_v[p]) {
            best_v[p] = row[p];
            best_c[p] = static_cast<uint8_t>(c);
          }
        }
      }
      for (int p = 0; p < hw; ++p) {
        const float logit = Dequant(best_v[p], czp, csc);
        if (!(logit >= logit_thr)) continue;
        const float score = Sigmoid(logit);
        float l, t, r, b;
        if (dfl) {
          l = DflSide(bd, bzp, bsc, 0, hw, p);
          t = DflSide(bd, bzp, bsc, 1, hw, p);
          r = DflSide(bd, bzp, bsc, 2, hw, p);
          b = DflSide(bd, bzp, bsc, 3, hw, p);
        } else {
          l = Dequant(bd[0 * hw + p], bzp, bsc);
          t = Dequant(bd[1 * hw + p], bzp, bsc);
          r = Dequant(bd[2 * hw + p], bzp, bsc);
          b = Dequant(bd[3 * hw + p], bzp, bsc);
        }
        const float gx = static_cast<float>(p % W) + 0.5f;
        const float gy = static_cast<float>(p / W) + 0.5f;
        Detection d;
        d.box = MapBox((gx - l) * stride, (gy - t) * stride, (gx + r) * stride,
                       (gy + b) * stride, pp, orig);
        d.box.score = score;
        d.box.class_id = best_c[p];
        for (int c = 0; c < kNumMaskCoeffs; ++c) {
          d.mask_coeff[c] = Dequant(md[c * hw + p], mzp, msc);
        }
        cand.push_back(std::move(d));
      }
    }

    if (proto_t->size != static_cast<size_t>(kProtoPlanes)) {
      if (err) {
        *err = "unexpected proto output size " + std::to_string(proto_t->size) +
               " (expected " + std::to_string(kProtoPlanes) + ")";
      }
      return false;
    }

    NMS(cand, iou_thresh_, max_det_);

    // Rasterize masks only for kept detections, restricted to the proto
    // region overlapping each box. The dot product reads the INT8 proto
    // directly: v = scale * (dot - zp * sum(coeff)), so v >= 0 compares the
    // accumulated dot against zp * sum(coeff) without dequantizing the proto.
    const int8_t* proto = proto_t->data;
    const int32_t proto_zp = proto_t->zp;
    const int orig_w = orig.width;
    const int orig_h = orig.height;
    constexpr int kPlane = kProtoSize * kProtoSize;
    for (auto& d : cand) {
      // Box in letterboxed input coordinates -> proto cell range (+1 margin).
      const float lx1 = d.box.x1 * pp.gain_x + pp.pad_x;
      const float ly1 = d.box.y1 * pp.gain_y + pp.pad_y;
      const float lx2 = d.box.x2 * pp.gain_x + pp.pad_x;
      const float ly2 = d.box.y2 * pp.gain_y + pp.pad_y;
      const float to_proto_x = static_cast<float>(kProtoSize) / pp.input_w;
      const float to_proto_y = static_cast<float>(kProtoSize) / pp.input_h;
      const int rx = ClampI(static_cast<int>(std::floor(lx1 * to_proto_x - 0.5f)) - 1,
                            0, kProtoSize - 1);
      const int ry = ClampI(static_cast<int>(std::floor(ly1 * to_proto_y - 0.5f)) - 1,
                            0, kProtoSize - 1);
      const int rx1 = ClampI(static_cast<int>(std::ceil(lx2 * to_proto_x - 0.5f)) + 1,
                             0, kProtoSize - 1);
      const int ry1 = ClampI(static_cast<int>(std::ceil(ly2 * to_proto_y - 0.5f)) + 1,
                             0, kProtoSize - 1);
      const int rw = rx1 - rx + 1;
      const int rh = ry1 - ry + 1;

      float sum_coeff = 0.0f;
      for (int c = 0; c < kNumMaskCoeffs; ++c) sum_coeff += d.mask_coeff[c];
      const float rhs = static_cast<float>(proto_zp) * sum_coeff;

      dot_buf_.assign(static_cast<size_t>(rw) * rh, 0.0f);
      for (int c = 0; c < kNumMaskCoeffs; ++c) {
        const float coeff = d.mask_coeff[c];
        const int8_t* plane = proto + static_cast<size_t>(c) * kPlane;
        for (int y = 0; y < rh; ++y) {
          const int8_t* prow = plane + static_cast<size_t>(ry + y) * kProtoSize + rx;
          float* orow = dot_buf_.data() + static_cast<size_t>(y) * rw;
          for (int x = 0; x < rw; ++x) {
            orow[x] += coeff * static_cast<float>(prow[x]);
          }
        }
      }

      region_buf_.resize(static_cast<size_t>(rw) * rh);
      for (size_t i = 0; i < dot_buf_.size(); ++i) {
        region_buf_[i] = (dot_buf_[i] >= rhs) ? 255 : 0;
      }

      d.mask.assign(static_cast<size_t>(orig_w) * orig_h, 0);
      const int bx0 = ClampI(static_cast<int>(std::floor(d.box.x1)), 0, orig_w - 1);
      const int by0 = ClampI(static_cast<int>(std::floor(d.box.y1)), 0, orig_h - 1);
      const int bx1 = ClampI(static_cast<int>(std::ceil(d.box.x2)), 0, orig_w - 1);
      const int by1 = ClampI(static_cast<int>(std::ceil(d.box.y2)), 0, orig_h - 1);
      for (int y = by0; y <= by1; ++y) {
        const float ly = (y + 0.5f) * pp.gain_y + pp.pad_y;
        const float py = ly * to_proto_y - 0.5f;
        for (int x = bx0; x <= bx1; ++x) {
          const float lx = (x + 0.5f) * pp.gain_x + pp.pad_x;
          const float px = lx * to_proto_x - 0.5f;
          const float v = SampleRegionMask(region_buf_.data(), rw, rh, rx, ry, px, py);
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

 private:
  std::vector<float> dot_buf_;      // scratch: proto dot region
  std::vector<uint8_t> region_buf_; // scratch: thresholded region mask
};

std::unique_ptr<YoloRKNN> CreateSegYolo(std::vector<std::string> labels) {
  return std::unique_ptr<YoloRKNN>(new SegYolo(std::move(labels)));
}

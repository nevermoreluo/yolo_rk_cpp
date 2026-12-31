#include "yolo_rknn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

inline float Sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.0f + e);
}

inline float Dequant(int8_t v, int32_t zp, float scale) {
  return (static_cast<int32_t>(v) - zp) * scale;
}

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

inline int ClampI(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

}  // namespace

// Official Ultralytics RKNN export (head-cut) for oriented object detection:
//   9 outputs = 3 scales (stride 8/16/32) x (box, class, angle).
//   v8/v11: box 64 channels (DFL 16 bins), angle logits (sigmoid squash).
//   yolo26: box 4 direct ltrb channels, angle already in radians.
// Angle/box decode follows Ultralytics dist2rbox + xywhr2xyxyxyxy; NMS uses
// rotated polygon IoU from the base class.
class ObbYolo : public YoloRKNN {
 public:
  explicit ObbYolo(std::vector<std::string> labels) { labels_ = std::move(labels); }

 protected:
  bool Decode(const std::vector<TensorView>& outs, const PreprocInfo& pp, const Image& orig,
              std::vector<Detection>& dets, std::string* err) override {
    if (outs.size() != 9) {
      if (err) {
        *err = "official RKNN obb model requires 9 head outputs, got " +
               std::to_string(outs.size()) +
               " (export with Ultralytics format=rknn, do not use legacy dense models)";
      }
      return false;
    }
    const TensorView* box_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* cls_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* ang_t[3] = {nullptr, nullptr, nullptr};
    int is_dfl = -1;
    for (const auto& t : outs) {
      if (t.dims.size() != 4) continue;
      const int c = t.dims[1], h = t.dims[2], w = t.dims[3];
      if (h != w) continue;
      const int si = (h == 80) ? 0 : (h == 40) ? 1 : (h == 20) ? 2 : -1;
      if (si < 0) continue;
      if (c == 4 || c == 64) {
        box_t[si] = &t;
        const int f = (c == 64) ? 1 : 0;
        if (is_dfl < 0) is_dfl = f;
        else if (is_dfl != f) is_dfl = -2;
      } else if (c == kNumObbClasses) {
        cls_t[si] = &t;
      } else if (c == 1) {
        ang_t[si] = &t;
      }
    }
    if (is_dfl < 0 || !box_t[0] || !box_t[1] || !box_t[2] || !cls_t[0] || !cls_t[1] ||
        !cls_t[2] || !ang_t[0] || !ang_t[1] || !ang_t[2]) {
      if (err) *err = "official obb model: could not map 9 head outputs";
      return false;
    }
    const bool dfl = (is_dfl == 1);
    const int box_ch = dfl ? 64 : 4;
    const int num_classes = std::max(1, static_cast<int>(labels_.size()));
    const float logit_thr = std::log(conf_thresh_ / (1.0f - conf_thresh_));
    std::vector<Detection> cand;
    cand.reserve(256);
    std::vector<int8_t> best_v;
    std::vector<uint8_t> best_c;
    for (int s = 0; s < 3; ++s) {
      const int H = box_t[s]->dims[2];
      const int W = box_t[s]->dims[3];
      const int hw = H * W;
      if (box_t[s]->size < static_cast<size_t>(box_ch) * hw ||
          cls_t[s]->size < static_cast<size_t>(kNumObbClasses) * hw ||
          ang_t[s]->size < static_cast<size_t>(hw)) {
        if (err) *err = "official obb model: head output size mismatch";
        return false;
      }
      const float stride = static_cast<float>(pp.input_w) / W;
      const int8_t* bd = box_t[s]->data;
      const int8_t* cd = cls_t[s]->data;
      const int8_t* ad = ang_t[s]->data;
      const int32_t bzp = box_t[s]->zp, czp = cls_t[s]->zp, azp = ang_t[s]->zp;
      const float bsc = box_t[s]->scale, csc = cls_t[s]->scale, asc = ang_t[s]->scale;
      best_v.assign(hw, -128);
      best_c.assign(hw, 0);
      for (int c = 0; c < kNumObbClasses; ++c) {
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
        (void)num_classes;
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
        const float raw_angle = Dequant(ad[p], azp, asc);
        // Ultralytics OBB head: v8/v11 squash angle with (sigmoid(a)-0.25)*pi;
        // yolo26 OBB (OBB26) outputs the angle directly in radians.
        const float angle = dfl ? (Sigmoid(raw_angle) - 0.25f) * static_cast<float>(M_PI)
                                : raw_angle;
        const float gx = static_cast<float>(p % W) + 0.5f;
        const float gy = static_cast<float>(p / W) + 0.5f;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float xf = (r - l) * 0.5f;
        const float yf = (b - t) * 0.5f;
        const float cx_l = (xf * c - yf * s + gx) * stride;
        const float cy_l = (xf * s + yf * c + gy) * stride;
        const float w_l = (l + r) * stride;
        const float h_l = (t + b) * stride;
        Detection d;
        d.box.score = score;
        d.box.class_id = best_c[p];
        d.has_obb = true;
        d.obb_cx = (cx_l - pp.pad_x) / pp.gain_x;
        d.obb_cy = (cy_l - pp.pad_y) / pp.gain_y;
        d.obb_w = w_l / pp.gain_x;
        d.obb_h = h_l / pp.gain_y;
        d.obb_angle = angle;
        const float hw = d.obb_w * 0.5f, hh = d.obb_h * 0.5f;
        const float v1x = hw * c, v1y = hw * s;
        const float v2x = -hh * s, v2y = hh * c;
        float min_x = 1e30f, min_y = 1e30f, max_x = -1e30f, max_y = -1e30f;
        const float xs[4] = {d.obb_cx + v1x + v2x, d.obb_cx + v1x - v2x,
                             d.obb_cx - v1x - v2x, d.obb_cx - v1x + v2x};
        const float ys[4] = {d.obb_cy + v1y + v2y, d.obb_cy + v1y - v2y,
                             d.obb_cy - v1y - v2y, d.obb_cy - v1y + v2y};
        for (int i = 0; i < 4; ++i) {
          min_x = std::min(min_x, xs[i]);
          max_x = std::max(max_x, xs[i]);
          min_y = std::min(min_y, ys[i]);
          max_y = std::max(max_y, ys[i]);
        }
        d.box.x1 = std::max(0.0f, std::min(static_cast<float>(orig.width - 1), min_x));
        d.box.y1 = std::max(0.0f, std::min(static_cast<float>(orig.height - 1), min_y));
        d.box.x2 = std::max(0.0f, std::min(static_cast<float>(orig.width - 1), max_x));
        d.box.y2 = std::max(0.0f, std::min(static_cast<float>(orig.height - 1), max_y));
        cand.push_back(std::move(d));
      }
    }
    NMS(cand, iou_thresh_, max_det_);
    dets = std::move(cand);
    return true;
  }

  std::string DetectionLabel(const Detection& d) const override {
    char buf[96];
    const float deg = d.obb_angle * 180.0f / static_cast<float>(M_PI);
    std::snprintf(buf, sizeof(buf), "%s %.2f %.0fdeg", Label(d.box.class_id).c_str(),
                  d.box.score, deg);
    return std::string(buf);
  }
};

std::unique_ptr<YoloRKNN> CreateObbYolo(std::vector<std::string> labels) {
  return std::make_unique<ObbYolo>(std::move(labels));
}

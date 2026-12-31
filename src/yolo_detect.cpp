#include "yolo_rknn.hpp"

#include <algorithm>
#include <cmath>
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

// Official Ultralytics RKNN export (head-cut) for object detection:
//   6 outputs = 3 scales (stride 8/16/32) x (box, class).
//   v8/v11: box 64 channels (DFL 16 bins); yolo26: box 4 direct ltrb.
// Outputs are native INT8 NCHW tensors; class max uses integer compares so
// boxes are only dequantized for anchors above the confidence threshold.
class DetectYolo : public YoloRKNN {
 public:
  explicit DetectYolo(std::vector<std::string> labels) { labels_ = std::move(labels); }

 protected:
  bool Decode(const std::vector<TensorView>& outs, const PreprocInfo& pp, const Image& orig,
              std::vector<Detection>& dets, std::string* err) override {
    if (outs.size() != 6) {
      if (err) {
        *err = "official RKNN detect model requires 6 head outputs, got " +
               std::to_string(outs.size()) +
               " (export with Ultralytics format=rknn, do not use legacy dense models)";
      }
      return false;
    }
    const TensorView* box_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* cls_t[3] = {nullptr, nullptr, nullptr};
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
      } else if (c == kNumCocoClasses) {
        cls_t[si] = &t;
      }
    }
    if (is_dfl < 0 || !box_t[0] || !box_t[1] || !box_t[2] || !cls_t[0] || !cls_t[1] ||
        !cls_t[2]) {
      if (err) *err = "official detect model: could not map 6 head outputs";
      return false;
    }
    const bool dfl = (is_dfl == 1);
    const int box_ch = dfl ? 64 : 4;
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
          cls_t[s]->size < static_cast<size_t>(kNumCocoClasses) * hw) {
        if (err) *err = "official detect model: head output size mismatch";
        return false;
      }
      const float stride = static_cast<float>(pp.input_w) / W;
      const int8_t* bd = box_t[s]->data;
      const int8_t* cd = cls_t[s]->data;
      const int32_t bzp = box_t[s]->zp, czp = cls_t[s]->zp;
      const float bsc = box_t[s]->scale, csc = cls_t[s]->scale;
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
        cand.push_back(std::move(d));
      }
    }
    NMS(cand, iou_thresh_, max_det_);
    dets = std::move(cand);
    return true;
  }
};

std::unique_ptr<YoloRKNN> CreateDetectYolo(std::vector<std::string> labels) {
  return std::make_unique<DetectYolo>(std::move(labels));
}

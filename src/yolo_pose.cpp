#include "yolo_rknn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int kPoseSkeleton[][2] = {
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12}, {5, 11}, {6, 12},
    {5, 6},   {5, 7},   {6, 8},   {7, 9},   {8, 10}, {1, 2},  {0, 1},
    {0, 2},   {1, 3},   {2, 4},   {3, 5},   {4, 6},
};

constexpr float kKeypointDrawConf = 0.30f;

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

// Official Ultralytics RKNN export (head-cut) for pose:
//   9 outputs = 3 scales (stride 8/16/32) x (box, class, keypoint).
//   v8/v11: box 64 channels (DFL 16 bins), class 1, keypoint 51.
//   yolo26: box 4 direct ltrb channels, class 1, keypoint 51.
// All outputs are native INT8 NCHW tensors; the class channel is thresholded
// on int8 logits first so box/keypoint channels are only dequantized for
// surviving anchors. Boxes and keypoints are mapped back to the original
// image here, then NMS is applied.
class PoseYolo : public YoloRKNN {
 public:
  explicit PoseYolo(std::vector<std::string> labels) { labels_ = std::move(labels); }

 protected:
  bool Decode(const std::vector<TensorView>& outs, const PreprocInfo& pp, const Image& orig,
              std::vector<Detection>& dets, std::string* err) override {
    if (outs.size() != 9) {
      if (err) {
        *err = "official RKNN pose model requires 9 head outputs, got " +
               std::to_string(outs.size()) +
               " (export with Ultralytics format=rknn, do not use legacy dense models)";
      }
      return false;
    }
    const TensorView* box_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* cls_t[3] = {nullptr, nullptr, nullptr};
    const TensorView* kpt_t[3] = {nullptr, nullptr, nullptr};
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
      } else if (c == 1) {
        cls_t[si] = &t;
      } else if (c == 51) {
        kpt_t[si] = &t;
      }
    }
    if (is_dfl < 0 || !box_t[0] || !box_t[1] || !box_t[2] || !cls_t[0] || !cls_t[1] ||
        !cls_t[2] || !kpt_t[0] || !kpt_t[1] || !kpt_t[2]) {
      if (err) *err = "official pose model: could not map 9 head outputs";
      return false;
    }
    const bool dfl = (is_dfl == 1);
    const int box_ch = dfl ? 64 : 4;
    // sigmoid(x) >= conf  <=>  x >= log(conf / (1 - conf))
    const float logit_thr =
        std::log(conf_thresh_ / (1.0f - conf_thresh_));
    std::vector<Detection> cand;
    cand.reserve(256);
    for (int s = 0; s < 3; ++s) {
      const int H = box_t[s]->dims[2];
      const int W = box_t[s]->dims[3];
      const int hw = H * W;
      if (box_t[s]->size < static_cast<size_t>(box_ch) * hw ||
          cls_t[s]->size < static_cast<size_t>(hw) ||
          kpt_t[s]->size < static_cast<size_t>(51) * hw) {
        if (err) *err = "official pose model: head output size mismatch";
        return false;
      }
      const float stride = static_cast<float>(pp.input_w) / W;
      const int8_t* bd = box_t[s]->data;
      const int8_t* cd = cls_t[s]->data;
      const int8_t* kd = kpt_t[s]->data;
      const int32_t bzp = box_t[s]->zp, czp = cls_t[s]->zp, kzp = kpt_t[s]->zp;
      const float bsc = box_t[s]->scale, csc = cls_t[s]->scale, ksc = kpt_t[s]->scale;
      for (int p = 0; p < hw; ++p) {
        const float logit = Dequant(cd[p], czp, csc);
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
        d.box.class_id = 0;
        d.has_pose = true;
        for (int k = 0; k < kNumKeypoints; ++k) {
          const float raw_x = Dequant(kd[(3 * k + 0) * hw + p], kzp, ksc);
          const float raw_y = Dequant(kd[(3 * k + 1) * hw + p], kzp, ksc);
          const float raw_c = Dequant(kd[(3 * k + 2) * hw + p], kzp, ksc);
          float kx, ky;
          if (dfl) {
            kx = (raw_x * 2.0f + (gx - 0.5f)) * stride;
            ky = (raw_y * 2.0f + (gy - 0.5f)) * stride;
          } else {
            kx = (raw_x + gx) * stride;
            ky = (raw_y + gy) * stride;
          }
          float mx = kx, my = ky;
          MapPoint(mx, my, pp, orig);
          d.kpts[k] = Keypoint{mx, my, Sigmoid(raw_c)};
        }
        cand.push_back(std::move(d));
      }
    }
    NMS(cand, iou_thresh_, max_det_);
    dets = std::move(cand);
    return true;
  }

  void DrawExtra(const Image& img, const std::vector<Detection>& dets, Image& out) const override {
    (void)img;
    for (const auto& d : dets) {
      if (!d.has_pose) continue;
      const Color kp_color = ClassColor(d.box.class_id);
      // Limbs first, then keypoint joints on top.
      for (const auto& edge : kPoseSkeleton) {
        const Keypoint& a = d.kpts[edge[0]];
        const Keypoint& b = d.kpts[edge[1]];
        if (a.score < kKeypointDrawConf || b.score < kKeypointDrawConf) continue;
        const Color limb_color = ClassColor(edge[0] + 3);
        DrawLine(out, static_cast<int>(std::lround(a.x)), static_cast<int>(std::lround(a.y)),
                 static_cast<int>(std::lround(b.x)), static_cast<int>(std::lround(b.y)),
                 limb_color, 2);
      }
      for (const auto& kp : d.kpts) {
        if (kp.score < kKeypointDrawConf) continue;
        FillCircle(out, static_cast<int>(std::lround(kp.x)),
                   static_cast<int>(std::lround(kp.y)), 4, kp_color);
      }
    }
  }

  std::string DetectionLabel(const Detection& d) const override {
    int visible = 0;
    for (const auto& kp : d.kpts) {
      if (kp.score >= kKeypointDrawConf) ++visible;
    }
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s %.2f kp:%d", Label(d.box.class_id).c_str(),
                  d.box.score, visible);
    return std::string(buf);
  }
};

std::unique_ptr<YoloRKNN> CreatePoseYolo(std::vector<std::string> labels) {
  return std::unique_ptr<YoloRKNN>(new PoseYolo(std::move(labels)));
}

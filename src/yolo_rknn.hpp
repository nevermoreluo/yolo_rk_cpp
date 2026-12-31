#pragma once

#include "draw.hpp"
#include "image.hpp"
#include "rknn_api.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

constexpr int kNumKeypoints = 17;
constexpr int kNumMaskCoeffs = 32;
constexpr int kProtoSize = 160;
constexpr int kNumCocoClasses = 80;
constexpr int kNumObbClasses = 15;

struct Box {
  float x1 = 0;
  float y1 = 0;
  float x2 = 0;
  float y2 = 0;
  float score = 0;
  int class_id = 0;
  float width() const { return x2 - x1; }
  float height() const { return y2 - y1; }
};

struct Keypoint {
  float x = 0;
  float y = 0;
  float score = 0;
};

struct Detection {
  Box box;
  bool has_pose = false;
  std::array<Keypoint, kNumKeypoints> kpts{};
  bool has_mask = false;
  std::vector<uint8_t> mask;  // original image size, 0 or 255
  std::array<float, kNumMaskCoeffs> mask_coeff{};
  bool has_obb = false;
  float obb_cx = 0;     // rotated box center/size in original image pixels
  float obb_cy = 0;
  float obb_w = 0;
  float obb_h = 0;
  float obb_angle = 0;  // radians, Ultralytics xywhr convention
};

struct PreprocInfo {
  int input_w = 640;
  int input_h = 640;
  int pad_x = 0;
  int pad_y = 0;
  float gain_x = 1.0f;
  float gain_y = 1.0f;
};

// Non-owning view of one native INT8 output tensor (affine asymmetric
// quantization: float = (data[i] - zp) * scale). Buffers are pre-allocated in
// Init() and reused across frames, so views stay valid until the next Infer().
struct TensorView {
  const int8_t* data = nullptr;
  size_t size = 0;
  std::vector<int> dims;
  int32_t zp = 0;
  float scale = 1.0f;

  float At(size_t i) const { return (static_cast<int32_t>(data[i]) - zp) * scale; }
};

// Letterboxed input ready for rknn_inputs_set; produced by Preprocess() and
// consumed by InferPrepared() so the two can run on different threads.
struct PreparedInput {
  std::vector<uint8_t> buf;  // input_w * input_h * 3, NHWC RGB uint8
  PreprocInfo pp;
  double letterbox_ms = 0.0;
};

// Timing breakdown of one YoloRKNN::Infer() call (milliseconds).
// Image file reading and annotated image drawing are measured by main.cpp.
struct TimingBreakdown {
  double preprocess_ms = 0.0;   // letterbox resize/pad + rknn_inputs_set
  double npu_ms = 0.0;          // rknn_run (NPU execution only)
  double output_ms = 0.0;       // rknn_outputs_get into preallocated INT8 buffers
  double postprocess_ms = 0.0;  // Decode(): box/keypoint/mask + NMS
  double total_ms = 0.0;        // preprocess + npu + output + postprocess
};

// Base class for all RKNN YOLO models. It owns:
//   - RKNN runtime lifecycle (Init/Infer)
//   - letterbox preprocessing and coordinate mapping back to the original image
//   - output extraction into preallocated native INT8 buffers
//   - shared NMS and box/label drawing
// Subclasses only implement Decode() for their output layout and DrawExtra()
// for task-specific overlays (pose skeleton or segmentation mask).
class YoloRKNN {
 public:
  YoloRKNN() = default;
  virtual ~YoloRKNN();

  YoloRKNN(const YoloRKNN&) = delete;
  YoloRKNN& operator=(const YoloRKNN&) = delete;

  bool Init(const std::string& model_path, std::string* err = nullptr);

  // Split pipeline stages: Preprocess() is CPU-only and context-free, so the
  // caller may run it for frame N+1 while InferPrepared() drives the NPU for
  // frame N. Infer() is the serial convenience wrapper.
  bool Preprocess(const Image& img, PreparedInput& out, std::string* err = nullptr);
  bool InferPrepared(const PreparedInput& prep, const Image& orig,
                     std::vector<Detection>& dets, std::string* err = nullptr);
  bool Infer(const Image& img, std::vector<Detection>& dets, std::string* err = nullptr);

  void Draw(const Image& img, const std::vector<Detection>& dets, Image& out,
            const std::string& title = "") const;

  void SetConfThreshold(float v) { conf_thresh_ = v; }
  void SetIouThreshold(float v) { iou_thresh_ = v; }
  void SetMaxDetections(int n) { max_det_ = n; }
  void SetLabels(std::vector<std::string> labels) { labels_ = std::move(labels); }

  double LastInferMs() const { return last_infer_ms_; }
  const TimingBreakdown& LastTimings() const { return last_timings_; }
  int NumOutputs() const { return n_outputs_; }
  int InputWidth() const { return input_w_; }
  int InputHeight() const { return input_h_; }
  const std::string& Label(int id) const;

  static std::vector<std::string> LoadLabels(const std::string& path);

 protected:
  virtual bool Decode(const std::vector<TensorView>& outs, const PreprocInfo& pp,
                      const Image& orig, std::vector<Detection>& dets,
                      std::string* err) = 0;
  virtual void DrawExtra(const Image& img, const std::vector<Detection>& dets,
                         Image& out) const {}
  virtual std::string DetectionLabel(const Detection& d) const;

  // Shared utilities for subclasses.
  static void LetterBox(const Image& src, int in_w, int in_h, std::vector<uint8_t>& dst,
                        PreprocInfo& pp);
  static float IoU(const Box& a, const Box& b);
  static float RotatedIoU(const Detection& a, const Detection& b);
  static void NMS(std::vector<Detection>& dets, float iou_thresh, int max_det);
  static Box MapBox(float x1, float y1, float x2, float y2, const PreprocInfo& pp,
                    const Image& orig);
  static void MapPoint(float& x, float& y, const PreprocInfo& pp, const Image& orig);
  void Release();

  rknn_context ctx_ = 0;
  bool initialized_ = false;
  int input_w_ = 640;
  int input_h_ = 640;
  int n_outputs_ = 0;
  std::vector<std::vector<int>> output_dims_;
  std::vector<std::vector<int8_t>> output_bufs_;  // preallocated INT8, reused
  std::vector<int32_t> output_zps_;
  std::vector<float> output_scales_;
  std::vector<rknn_output> output_req_;  // pre-built is_prealloc request
  float conf_thresh_ = 0.25f;
  float iou_thresh_ = 0.45f;
  int max_det_ = 100;
  std::vector<std::string> labels_;
  double last_infer_ms_ = 0.0;
  TimingBreakdown last_timings_;
};

// DetectYolo / ObbYolo / PoseYolo / SegYolo are created by task name
// ("detect" / "obb" / "pose" / "seg").
std::unique_ptr<YoloRKNN> CreateYoloModel(const std::string& task,
                                       std::vector<std::string> labels = {});

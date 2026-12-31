#!/usr/bin/env python3
"""Rescale YOLO output columns inside the ONNX graph before RKNN INT8 conversion.

RKNN assigns one affine quantization scale per output tensor. Ultralytics
exports concatenate box coordinates (0..640) with scores (0..1), keypoint
confidences (0..1), class ids (0..79) and mask coefficients (~-3..3) into one
output, so INT8 rounds all small values to 0 (and breaks YOLO26 end-to-end
indexing). Splitting the graph output with Slice/Mul nodes after the final
Concat was also unreliable on RKNN (zeroed outputs / GatherElements out of
range).

Instead, this script inserts Mul nodes on the inputs of the final Concat that
produces output0, leaving output0 itself as the original graph output:

  pose: score *= 640, keypoint confidence *= 640
  seg:  scores *= 640, class_id *= 8, mask coeffs *= 100

All values then fit approximately the box coordinate range (0..640 or
-300..300), so the single per-tensor INT8 scale preserves useful precision.
C++ decoders divide the corresponding fields by the same factors. Output
shapes and layouts stay identical to the original Ultralytics ONNX exports.
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

POSE_SCORE_SCALE = 640.0
SEG_SCORE_SCALE = 640.0
SEG_CLASS_SCALE = 8.0
SEG_COEFF_SCALE = 100.0


class Inserter:
    def __init__(self, graph):
        self.graph = graph
        self.count = 0

    def const(self, base, array):
        self.count += 1
        name = f"{base}_{self.count}"
        self.graph.initializer.append(
            numpy_helper.from_array(np.asarray(array), name=name))
        return name

    def rewire(self, tensor, scale_arr, tag, dtype=np.float32):
        # Insert Mul immediately after the producer of tensor and redirect all
        # downstream uses to the scaled tensor. Placing rescale ops on
        # internal dense tensors (before Unsqueeze/Reshape around the final
        # Concat) avoids RKNN's bypass_two_reshape optimizer silently dropping
        # the Mul for YOLO26 score/class outputs.
        self.count += 1
        producer = None
        for n in self.graph.node:
            if tensor in n.output:
                producer = n
                break
        if producer is None:
            raise RuntimeError(f"producer of {tensor} not found")
        w = self.const(f"{tag}_scale", np.asarray(scale_arr, dtype=dtype))
        out = f"{tag}_scaled_{self.count}"
        node = helper.make_node("Mul", inputs=[tensor, w], outputs=[out],
                                name=f"{tag}_rescale_{self.count}")
        idx = list(self.graph.node).index(producer)
        self.graph.node.insert(idx + 1, node)
        for n in self.graph.node:
            if n.name == node.name:
                continue
            for i, inp in enumerate(n.input):
                if inp == tensor:
                    n.input[i] = out
        for o in self.graph.output:
            if o.name == tensor:
                raise RuntimeError("refusing to rewire graph output directly")

    def add_rescale_node(self, src_tensor, scale_arr, tag, dtype=np.float32):
        self.count += 1
        w = self.const(f"{tag}_scale", np.asarray(scale_arr, dtype=dtype))
        out = f"{tag}_scaled_{self.count}"
        node = helper.make_node("Mul", inputs=[src_tensor, w], outputs=[out],
                                name=f"{tag}_rescale_{self.count}")
        return node, out

    def mul_before(self, concat, pos, scale_vec, shape, tag):
        # Materialize the full broadcast shape. RKNN 2.3.2 mishandles
        # broadcast Mul nodes with small constants (e.g. [1,1,1] ->
        # [1,1000,1]): the op can be dropped (score stays 0) or even hang
        # the NPU task at the following Concat. An explicit elementwise
        # constant removes broadcasting from the graph entirely.
        self.count += 1
        src = concat.input[pos]
        out = f"{tag}_scaled_{self.count}"
        arr = np.broadcast_to(np.asarray(scale_vec, dtype=np.float32), shape).copy()
        w = self.const(f"{tag}_scale", arr)
        node = helper.make_node("Mul", inputs=[src, w], outputs=[out],
                                name=f"{tag}_rescale_{self.count}")
        # Insert immediately before the final Concat.
        idx = list(self.graph.node).index(concat)
        self.graph.node.insert(idx, node)
        concat.input[pos] = out


def find_output0_producer(graph):
    for n in graph.node:
        if "output0" in n.output:
            return n
    raise RuntimeError("node producing output0 not found")


def rescale_model(src_path, dst_path, kind):
    model = onnx.load(src_path)
    graph = model.graph
    ins = Inserter(graph)
    concat = find_output0_producer(graph)
    if concat.op_type != "Concat":
        raise RuntimeError(f"{kind}: expected final Concat, got {concat.op_type}")

    if kind in ("v8_pose", "v11_pose"):
        # Final Concat_5: boxes, score, Reshape(Concat_4(xy, kpt_conf)).
        # Scale score (after Sigmoid) and kpt_conf (after Sigmoid_1, before
        # Concat_4) so no Mul is attached to the 3-channel reshaped tensor.
        score_t = concat.input[1]
        ins.rewire(score_t, np.full((1, 1, 8400), POSE_SCORE_SCALE, np.float32),
                   "score")
        kpts_t = concat.input[2]
        reshape = next(n for n in graph.node if kpts_t in n.output)
        concat4_t = reshape.input[0]
        concat4 = next(n for n in graph.node if concat4_t in n.output)
        conf_t = concat4.input[1]
        ins.rewire(conf_t, np.full((1, 17, 1, 8400), POSE_SCORE_SCALE, np.float32),
                   "kpt_conf")
    elif kind == "v26_pose":
        # Score: scale TopK scores BEFORE Unsqueeze_1, otherwise RKNN's
        # bypass_two_reshape removes the Mul and scores stay 0.
        score_unsq_t = concat.input[1]
        unsq = next(n for n in graph.node if score_unsq_t in n.output)
        topk_scores = unsq.input[0]
        ins.rewire(topk_scores, np.full((1, 1000), POSE_SCORE_SCALE, np.float32),
                   "score")
        # Keypoints: scale confidence columns after GatherElements_3.
        kpts_t = concat.input[3]
        kpt_vec = np.ones(51, dtype=np.float32)
        kpt_vec[2::3] = POSE_SCORE_SCALE
        kpt_arr = np.broadcast_to(kpt_vec.reshape(1, 1, 51), (1, 1000, 51)).copy()
        ins.rewire(kpts_t, kpt_arr, "kpts")
    elif kind in ("v8_seg", "v11_seg"):
        # [1,4,8400] boxes, [1,80,8400] scores, [1,32,8400] coeffs
        ins.mul_before(concat, 1, np.full((1, 80, 1), SEG_SCORE_SCALE, np.float32),
                       (1, 80, 8400), "scores")
        ins.mul_before(concat, 2, np.full((1, 32, 1), SEG_COEFF_SCALE, np.float32),
                       (1, 32, 8400), "coeffs")
    elif kind == "v26_seg":
        # Score: scale TopK scores before Unsqueeze_1.
        score_unsq_t = concat.input[1]
        unsq = next(n for n in graph.node if score_unsq_t in n.output)
        topk_scores = unsq.input[0]
        ins.rewire(topk_scores, np.full((1, 1000), SEG_SCORE_SCALE, np.float32),
                   "score")
        # Class: Mod_output (int64) -> Mul(8, int64) -> Unsqueeze_2
        # -> Cast(float) -> Concat_5. Keep int64 so the existing Cast and
        # Unsqueeze_2 types (and exported value_info) stay valid; scaling
        # before Unsqueeze_2 prevents RKNN's reshape bypass from dropping it.
        cast_t = concat.input[2]
        cast_node = next(n for n in graph.node if cast_t in n.output)
        unsq2_t = cast_node.input[0]
        unsq2 = next(n for n in graph.node if unsq2_t in n.output)
        mod_t = unsq2.input[0]
        ins.rewire(mod_t, np.full((1, 1000), SEG_CLASS_SCALE, np.int64),
                   "class", dtype=np.int64)
        # Coeffs: scale GatherElements_3 output before final Concat.
        coeff_t = concat.input[3]
        ins.rewire(coeff_t, np.full((1, 1000, 32), SEG_COEFF_SCALE, np.float32),
                   "coeffs")
    else:
        raise ValueError(f"unknown kind {kind}")

    onnx.checker.check_model(model)
    onnx.save(model, dst_path)
    print(f"{os.path.basename(src_path)} ({kind}) -> {dst_path}: inserted "
          f"{ins.count // 2} rescale ops, outputs={[o.name for o in graph.output]}")


def infer_kind(name):
    return {
        "yolov8n-pose": "v8_pose",
        "yolo11n-pose": "v11_pose",
        "yolo26n-pose": "v26_pose",
        "yolov8n-seg": "v8_seg",
        "yolo11n-seg": "v11_seg",
        "yolo26n-seg": "v26_seg",
    }[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models_onnx")
    ap.add_argument("--dst", default="models_onnx_scaled")
    ap.add_argument("models", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    names = args.models or [
        "yolov8n-pose", "yolo11n-pose", "yolo26n-pose",
        "yolov8n-seg", "yolo11n-seg", "yolo26n-seg",
    ]
    for name in names:
        rescale_model(os.path.join(args.src, name + ".onnx"),
                      os.path.join(args.dst, name + ".onnx"), infer_kind(name))


if __name__ == "__main__":
    main()

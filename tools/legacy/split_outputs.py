#!/usr/bin/env python3
"""Split mixed-scale YOLO ONNX outputs into per-scale outputs before RKNN INT8 conversion.

RKNN quantizes each graph output tensor with a single affine scale. A raw YOLO
output like [1, 56, 8400] mixes box/keypoint coordinates (0..640) with sigmoid
scores/confidences (0..1); one scale then rounds all scores to 0. This script
adds Slice/Reshape nodes after the original output so each output has a
suitable range:

  v8/v11 pose [1,56,8400] -> boxes [1,4,8400], score [1,1,8400],
                             kpt_xy [1,17,2,8400], kpt_conf [1,17,1,8400]
  v26 pose    [1,1000,57] -> boxes [1,1000,4], score [1,1000,1],
                             kpt_xy [1,1000,17,2], kpt_conf [1,1000,17,1]
  v8/v11 seg  [1,116,8400] + proto -> boxes [1,4,8400], scores [1,80,8400],
                                      coeffs [1,32,8400], proto [1,32,160,160]
  v26 seg     [1,1000,38] + proto  -> boxes [1,1000,4], scores [1,1000,1],
                                      classes [1,1000,1], coeffs [1,1000,32],
                                      proto [1,32,160,160]
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class GraphBuilder:
    def __init__(self, model):
        self.model = model
        self.graph = model.graph
        self.counter = 0

    def _unique(self, base):
        self.counter += 1
        return f"{base}_{self.counter}"

    def const(self, name, values, dtype=np.int64):
        init = numpy_helper.from_array(np.array(values, dtype=dtype), name=name)
        self.graph.initializer.append(init)
        return name

    def slice_axis(self, source, out_name, axis, start, end):
        starts = self.const(self._unique("starts"), [start])
        ends = self.const(self._unique("ends"), [end])
        axes = self.const(self._unique("axes"), [axis])
        node = helper.make_node(
            "Slice", inputs=[source, starts, ends, axes], outputs=[out_name],
            name=self._unique("Slice_" + out_name))
        self.graph.node.append(node)
        return out_name

    def reshape(self, source, out_name, shape):
        shape_name = self.const(self._unique("shape"), shape)
        node = helper.make_node(
            "Reshape", inputs=[source, shape_name], outputs=[out_name],
            name=self._unique("Reshape_" + out_name))
        self.graph.node.append(node)
        return out_name

    def identity(self, source, out_name):
        node = helper.make_node(
            "Identity", inputs=[source], outputs=[out_name],
            name=self._unique("Identity_" + out_name))
        self.graph.node.append(node)
        return out_name


def value_info(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def split_model(model_path, out_path, kind):
    model = onnx.load(model_path)
    graph = model.graph
    b = GraphBuilder(model)
    orig_outputs = [o.name for o in graph.output]
    src = orig_outputs[0]
    new_outputs = []

    if kind in ("v8_pose", "v11_pose"):
        boxes = b.slice_axis(src, "boxes", axis=1, start=0, end=4)
        score = b.slice_axis(src, "score", axis=1, start=4, end=5)
        kpts = b.slice_axis(src, "kpts_raw", axis=1, start=5, end=56)
        kpts = b.reshape(kpts, "kpts_4d", [1, 17, 3, 8400])
        kpt_xy = b.slice_axis(kpts, "kpt_xy", axis=2, start=0, end=2)
        kpt_conf = b.slice_axis(kpts, "kpt_conf", axis=2, start=2, end=3)
        new_outputs = [
            value_info("boxes", [1, 4, 8400]),
            value_info("score", [1, 1, 8400]),
            value_info("kpt_xy", [1, 17, 2, 8400]),
            value_info("kpt_conf", [1, 17, 1, 8400]),
        ]
    elif kind == "v26_pose":
        boxes = b.slice_axis(src, "boxes", axis=2, start=0, end=4)
        score = b.slice_axis(src, "score", axis=2, start=4, end=5)
        kpts = b.slice_axis(src, "kpts_raw", axis=2, start=6, end=57)
        kpts = b.reshape(kpts, "kpts_4d", [1, 1000, 17, 3])
        kpt_xy = b.slice_axis(kpts, "kpt_xy", axis=3, start=0, end=2)
        kpt_conf = b.slice_axis(kpts, "kpt_conf", axis=3, start=2, end=3)
        new_outputs = [
            value_info("boxes", [1, 1000, 4]),
            value_info("score", [1, 1000, 1]),
            value_info("kpt_xy", [1, 1000, 17, 2]),
            value_info("kpt_conf", [1, 1000, 17, 1]),
        ]
    elif kind in ("v8_seg", "v11_seg"):
        boxes = b.slice_axis(src, "boxes", axis=1, start=0, end=4)
        scores = b.slice_axis(src, "scores", axis=1, start=4, end=84)
        coeffs = b.slice_axis(src, "coeffs", axis=1, start=84, end=116)
        proto = b.identity(orig_outputs[1], "proto")
        new_outputs = [
            value_info("boxes", [1, 4, 8400]),
            value_info("scores", [1, 80, 8400]),
            value_info("coeffs", [1, 32, 8400]),
            value_info("proto", [1, 32, 160, 160]),
        ]
    elif kind == "v26_seg":
        boxes = b.slice_axis(src, "boxes", axis=2, start=0, end=4)
        scores = b.slice_axis(src, "scores", axis=2, start=4, end=5)
        classes = b.slice_axis(src, "classes", axis=2, start=5, end=6)
        coeffs = b.slice_axis(src, "coeffs", axis=2, start=6, end=38)
        proto = b.identity(orig_outputs[1], "proto")
        new_outputs = [
            value_info("boxes", [1, 1000, 4]),
            value_info("scores", [1, 1000, 1]),
            value_info("classes", [1, 1000, 1]),
            value_info("coeffs", [1, 1000, 32]),
            value_info("proto", [1, 32, 160, 160]),
        ]
    else:
        raise ValueError(f"unknown kind: {kind}")

    del graph.output[:]
    graph.output.extend(new_outputs)
    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    print(f"{os.path.basename(model_path)} ({kind}) -> {out_path}: "
          f"{[o.name for o in graph.output]}")


def infer_kind(name):
    if name in ("yolov8n-pose",):
        return "v8_pose"
    if name in ("yolo11n-pose",):
        return "v11_pose"
    if name in ("yolov8n-seg",):
        return "v8_seg"
    if name in ("yolo11n-seg",):
        return "v11_seg"
    if name == "yolo26n-pose":
        return "v26_pose"
    if name == "yolo26n-seg":
        return "v26_seg"
    raise ValueError(f"cannot infer model kind for {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="models_onnx")
    parser.add_argument("--dst", default="models_onnx_split")
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    names = args.models or [
        "yolov8n-pose", "yolo11n-pose", "yolo26n-pose",
        "yolov8n-seg", "yolo11n-seg", "yolo26n-seg",
    ]
    for name in names:
        split_model(os.path.join(args.src, name + ".onnx"),
                    os.path.join(args.dst, name + ".onnx"), infer_kind(name))


if __name__ == "__main__":
    main()

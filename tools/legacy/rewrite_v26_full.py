#!/usr/bin/env python3
"""Rewrite YOLO26 ONNX models to output full dense predictions (no in-graph
TopK / GatherElements selection).

RKNN 2.3.2 mis-handles the YOLO26 end-to-end head (TopK + GatherElements with
int64 indices): pose returns wrong boxes and all-zero scores, seg logs
"GatherElements op: Out of range value in index tensor".

For RK3588 we instead expose the same dense layouts used by YOLOv8/YOLOv11:

  yolo26n-pose: output0 [1,56,8400]  box(4), score(1), kpts(51)
  yolo26n-seg : output0 [1,116,8400] box(4), scores(80), coeffs(32)
                output1 [1,32,160,160] proto

Small output columns are scaled by fixed factors inside the graph so RKNN's
single per-output INT8 affine scale preserves precision:
  pose score *= 640, keypoint confidence *= 640
  seg scores *= 640, mask coeffs *= 100
C++ divides them back by the same constants.
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

POSE_SCORE_SCALE = 640.0
SEG_SCORE_SCALE = 640.0
SEG_COEFF_SCALE = 100.0


class Rewriter:
    def __init__(self, graph):
        self.graph = graph
        self.count = 0

    def const(self, base, array):
        self.count += 1
        name = f"{base}_{self.count}"
        self.graph.initializer.append(
            numpy_helper.from_array(np.asarray(array), name=name))
        return name

    def mul(self, src, scale_arr, tag):
        """Insert a full-shape (non-broadcast) Mul right after src producer."""
        self.count += 1
        producer = next((n for n in self.graph.node if src in n.output), None)
        if producer is None:
            raise RuntimeError(f"producer of {src} not found")
        w = self.const(f"{tag}_scale", np.asarray(scale_arr, np.float32))
        out = f"{tag}_scaled_{self.count}"
        node = helper.make_node("Mul", inputs=[src, w], outputs=[out],
                                name=f"{tag}_rescale_{self.count}")
        idx = list(self.graph.node).index(producer)
        self.graph.node.insert(idx + 1, node)
        for n in self.graph.node:
            if n.name == node.name:
                continue
            for i, inp in enumerate(n.input):
                if inp == src:
                    n.input[i] = out
        return out


def prune_to_outputs(graph, output_tensors):
    """Keep only nodes/initializers needed for output_tensors and produce
    graph outputs with the exact names in output_tensors."""
    needed = set(output_tensors)
    needed_nodes = []
    for node in reversed(graph.node):
        if any(out in needed for out in node.output):
            needed_nodes.append(node)
            for inp in node.input:
                if inp:
                    needed.add(inp)
    needed_nodes.reverse()
    del graph.node[:]
    graph.node.extend(needed_nodes)
    inits = [i for i in graph.initializer if i.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(inits)

    # Drop stale value_info for tensors that no longer exist.
    keep_vi = [vi for vi in graph.value_info if vi.name in needed]
    del graph.value_info[:]
    graph.value_info.extend(keep_vi)
    return needed


def rename_tensor(graph, old, new):
    for n in graph.node:
        for i, o in enumerate(n.output):
            if o == old:
                n.output[i] = new
        for i, inp in enumerate(n.input):
            if inp == old:
                n.input[i] = new
    for vi in graph.value_info:
        if vi.name == old:
            vi.name = new


def make_output(name, dims):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)


def rewrite_pose(src, dst):
    model = onnx.load(src)
    g = model.graph
    rw = Rewriter(g)
    # Score and keypoint confidence are both sigmoid outputs in [0,1].
    rw.mul("/model.23/Sigmoid_output_0", np.full((1, 1, 8400), POSE_SCORE_SCALE),
           "score")
    rw.mul("/model.23/Sigmoid_1_output_0",
           np.full((1, 17, 1, 8400), POSE_SCORE_SCALE), "kpt_conf")

    target = "/model.23/Concat_5_output_0"
    prune_to_outputs(g, [target])
    rename_tensor(g, target, "output0")

    # Replace graph outputs with a single dense [1,56,8400] tensor.
    del g.output[:]
    g.output.append(make_output("output0", [1, 56, 8400]))
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"{src} -> {dst}: pose dense output0 [1,56,8400], nodes={len(g.node)}")


def rewrite_seg(src, dst):
    model = onnx.load(src)
    g = model.graph
    rw = Rewriter(g)
    concat = next(n for n in g.node if "/model.23/Concat_4_output_0" in n.output)
    # Full-shape constants avoid RKNN broadcast-Mul issues.
    scores = rw.mul(concat.input[1],
                    np.full((1, 80, 8400), SEG_SCORE_SCALE), "scores")
    concat.input[1] = scores
    coeffs = rw.mul(concat.input[2],
                    np.full((1, 32, 8400), SEG_COEFF_SCALE), "coeffs")
    concat.input[2] = coeffs

    target = "/model.23/Concat_4_output_0"
    prune_to_outputs(g, [target, "output1"])
    rename_tensor(g, target, "output0")

    del g.output[:]
    g.output.append(make_output("output0", [1, 116, 8400]))
    g.output.append(make_output("output1", [1, 32, 160, 160]))
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"{src} -> {dst}: seg dense output0 [1,116,8400] + proto, nodes={len(g.node)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models_onnx")
    ap.add_argument("--dst", default="models_onnx_v26full")
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    rewrite_pose(os.path.join(args.src, "yolo26n-pose.onnx"),
                 os.path.join(args.dst, "yolo26n-pose.onnx"))
    rewrite_seg(os.path.join(args.src, "yolo26n-seg.onnx"),
                os.path.join(args.dst, "yolo26n-seg.onnx"))


if __name__ == "__main__":
    main()

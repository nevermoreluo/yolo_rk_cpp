#!/usr/bin/env python3
"""Convert split-output Ultralytics ONNX models to RK3588 RKNN (INT8)."""
import argparse
import os
import sys
import time

from rknn.api import RKNN

MODELS = [
    "yolov8n-pose", "yolo11n-pose", "yolo26n-pose",
    "yolov8n-seg", "yolo11n-seg", "yolo26n-seg",
]


def convert(name, src_dir, out_dir, dataset):
    onnx_path = os.path.join(src_dir, name + ".onnx")
    rknn_path = os.path.join(out_dir, name + ".rknn")
    t0 = time.time()
    rknn = RKNN(verbose=False)
    try:
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform="rk3588",
        )
        if ret != 0:
            raise RuntimeError(f"config failed: {ret}")
        ret = rknn.load_onnx(model=onnx_path)
        if ret != 0:
            raise RuntimeError(f"load_onnx failed: {ret}")
        ret = rknn.build(do_quantization=True, dataset=dataset)
        if ret != 0:
            raise RuntimeError(f"build failed: {ret}")
        ret = rknn.export_rknn(rknn_path)
        if ret != 0:
            raise RuntimeError(f"export_rknn failed: {ret}")
    finally:
        rknn.release()
    print(f"OK {name} ({os.path.getsize(rknn_path)} bytes, {time.time()-t0:.1f}s)",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models_onnx_split")
    ap.add_argument("--dst", default="models")
    ap.add_argument("--dataset", default="datasets/coco20.txt")
    ap.add_argument("models", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    for name in (args.models or MODELS):
        convert(name, args.src, args.dst, args.dataset)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAILED: {exc}", flush=True)
        sys.exit(1)

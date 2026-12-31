#!/usr/bin/env python3
"""Evaluate benchmark JSONL predictions with pycocotools.

Expected layout (see README "基准测试" section):
    <root>/<kind>/<model>-<task>.jsonl
    <root>/<kind>/<model>-<task>_timings.jsonl

where <kind> is usually "official", <model> is one of
yolov8n/yolo11n/yolo26n, and <task> is pose or seg.

Requires: pycocotools, numpy.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS = ("yolov8n", "yolo11n", "yolo26n")
TASKS = ("pose", "seg", "detect")


def load_preds(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def coco_eval(gt_json, anns, iou_type, cat_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(gt_json))
        if not anns:
            return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
        res = coco.loadRes(anns)
        ev = COCOeval(coco, res, iou_type)
        if cat_ids is not None:
            ev.params.catIds = cat_ids
        ev.evaluate()
        ev.accumulate()
        with contextlib.redirect_stdout(io.StringIO()):
            ev.summarize()
        return {
            "AP": float(ev.stats[0]),
            "AP50": float(ev.stats[1]),
            "AP75": float(ev.stats[2]),
        }


def timing_stats(path):
    vals = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                vals.append(json.loads(line)["infer_ms"])
    a = np.array(vals, dtype=float)
    return {
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
        "fps": float(1000.0 / a.mean()),
        "n": len(vals),
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT / "bench_results",
                   help="root directory containing <kind>/<model>-<task>.jsonl")
    p.add_argument("--inst", type=Path,
                   default=PROJECT_ROOT / "datasets" / "coco" / "instances_val2017_subset.json",
                   help="COCO instances annotation JSON for the evaluated subset")
    p.add_argument("--kpt", type=Path,
                   default=PROJECT_ROOT / "datasets" / "coco" / "person_keypoints_val2017_subset.json",
                   help="COCO person_keypoints annotation JSON for the evaluated subset")
    p.add_argument("--kinds", nargs="+", default=["official"],
                   help="prediction subdirectories to evaluate")
    p.add_argument("--out", type=Path, default=None,
                   help="output metrics JSON (default: <root>/metrics.json)")
    return p.parse_args()


def main():
    args = parse_args()
    out_path = args.out or (args.root / "metrics.json")
    out = {}
    for kind in args.kinds:
        out[kind] = {}
        for model in MODELS:
            for task in TASKS:
                key = f"{model}-{task}"
                base = args.root / kind / key
                pred_file = Path(str(base) + ".jsonl")
                timing_file = Path(str(base) + "_timings.jsonl")
                if not pred_file.is_file() or not timing_file.is_file():
                    print(f"[skip] {kind}/{key}: missing prediction/timing JSONL", flush=True)
                    continue
                preds = load_preds(pred_file)
                tm = timing_stats(timing_file)
                if task == "pose":
                    kp = coco_eval(args.kpt, preds, "keypoints", cat_ids=[1])
                    bb = coco_eval(args.inst, preds, "bbox", cat_ids=[1])
                    rec = {
                        "timing": tm,
                        "keypoint_AP": kp["AP"],
                        "keypoint_AP50": kp["AP50"],
                        "keypoint_AP75": kp["AP75"],
                        "bbox_AP": bb["AP"],
                        "bbox_AP50": bb["AP50"],
                        "bbox_AP75": bb["AP75"],
                        "num_preds": len(preds),
                    }
                elif task == "seg":
                    bb = coco_eval(args.inst, preds, "bbox")
                    sg = coco_eval(args.inst, preds, "segm")
                    rec = {
                        "timing": tm,
                        "bbox_AP": bb["AP"],
                        "bbox_AP50": bb["AP50"],
                        "bbox_AP75": bb["AP75"],
                        "mask_AP": sg["AP"],
                        "mask_AP50": sg["AP50"],
                        "mask_AP75": sg["AP75"],
                        "num_preds": len(preds),
                    }
                else:  # detect
                    bb = coco_eval(args.inst, preds, "bbox")
                    rec = {
                        "timing": tm,
                        "bbox_AP": bb["AP"],
                        "bbox_AP50": bb["AP50"],
                        "bbox_AP75": bb["AP75"],
                        "num_preds": len(preds),
                    }
                out[kind][key] = rec
                print(kind, key, json.dumps(rec, ensure_ascii=False), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate OBB predictions on the DOTA8 mini-set (8 images, DOTA 15 classes).

Predictions are the JSONL files emitted by yolo_rk_cpp (field polygon/obb/
category_id/score). Ground truth labels are DOTA normalized 4-point polygons:
    class x1 y1 x2 y2 x3 y3 x4 y4
AP is computed with greedy matching at IoU thresholds 0.50..0.95 (step .05)
and 101-point interpolation. Classes without GT are skipped in the mean.
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS = ("yolov8n-obb", "yolo11n-obb", "yolo26n-obb")


def poly_area(poly):
    s = 0.0
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        s += a[0] * b[1] - b[0] * a[1]
    return abs(s) * 0.5


def clip_polygon(subject, clip):
    if not subject or not clip:
        return []
    area = 0.0
    for i, a in enumerate(clip):
        b = clip[(i + 1) % len(clip)]
        area += a[0] * b[1] - b[0] * a[1]
    orient = 1.0 if area >= 0 else -1.0

    def cross(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    out = list(subject)
    for i in range(len(clip)):
        if not out:
            break
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        for k, cur in enumerate(inp):
            prev = inp[k - 1]
            cur_in = orient * cross(a, b, cur) >= 0
            prev_in = orient * cross(a, b, prev) >= 0
            if cur_in:
                if not prev_in:
                    fp = cross(a, b, prev)
                    fq = cross(a, b, cur)
                    t = fp / (fp - fq) if abs(fp - fq) > 1e-12 else 0.0
                    out.append((prev[0] + t * (cur[0] - prev[0]),
                                prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif prev_in:
                fp = cross(a, b, prev)
                fq = cross(a, b, cur)
                t = fp / (fp - fq) if abs(fp - fq) > 1e-12 else 0.0
                out.append((prev[0] + t * (cur[0] - prev[0]),
                            prev[1] + t * (cur[1] - prev[1])))
    return out


def poly_iou(a, b):
    inter = abs(poly_area(clip_polygon(a, b)))
    union = poly_area(a) + poly_area(b) - inter
    return inter / union if union > 1e-9 else 0.0


def load_gt(dota_root):
    gts = {}  # image file name -> list of (class_id, polygon)
    sizes = {}
    for split in ("train", "val"):
        for lp in sorted((dota_root / "labels" / split).glob("*.txt")):
            img = dota_root / "images" / split / (lp.stem + ".jpg")
            if not img.exists():
                img = dota_root / "images" / split / (lp.stem + ".png")
            if not img.exists():
                continue
            with Image.open(img) as im:
                w, h = im.size
            sizes[lp.stem] = (w, h)
            items = []
            for line in lp.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) < 9:
                    continue
                cls = int(float(p[0]))
                vals = [float(v) for v in p[1:9]]
                poly = [(vals[2 * i] * w, vals[2 * i + 1] * h) for i in range(4)]
                items.append((cls, poly))
            gts[lp.stem + ".jpg"] = items
    return gts, sizes


def load_preds(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def ap_for_class(preds, gts_by_img, cls, thr):
    """preds: list of (score, file_name, polygon); gts_by_img: file -> [(cls, poly, used)]"""
    n_gt = sum(1 for f, items in gts_by_img.items() for c, _, _ in items if c == cls)
    if n_gt == 0:
        return None
    for items in gts_by_img.values():
        for it in items:
            it[2] = False
    ps = sorted([p for p in preds if p[3] == cls], key=lambda x: -x[0])
    tp = []
    fp = []
    for score, fname, poly, _ in ps:
        items = gts_by_img.get(fname, [])
        best_iou, best_j = 0.0, -1
        for j, (c, gpoly, used) in enumerate(items):
            if c != cls or used:
                continue
            iou = poly_iou(poly, gpoly)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= thr:
            items[best_j][2] = True
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    if not ps:
        return 0.0
    cum_tp, cum_fp = [], []
    a, b = 0, 0
    for t, f in zip(tp, fp):
        a += t
        b += f
        cum_tp.append(a)
        cum_fp.append(b)
    rec = [t / n_gt for t in cum_tp]
    prec = [t / (t + f) if t + f > 0 else 0.0 for t, f in zip(cum_tp, cum_fp)]
    # 101-point interpolation (COCO-style)
    mrec = [0.0] + rec + [1.0]
    mpre = [0.0] + prec + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]
    total = 0.0
    for k in range(101):
        x = k / 100.0
        idx = 0
        while idx < len(mrec) and mrec[idx] < x:
            idx += 1
        total += mpre[idx] if idx < len(mpre) else 0.0
    return total / 101.0


def mean_ap(preds, gts_by_img, thresholds):
    per_cls = {}
    classes = sorted({c for items in gts_by_img.values() for c, _, _ in items})
    for cls in classes:
        aps = []
        for thr in thresholds:
            a = ap_for_class(preds, gts_by_img, cls, thr)
            if a is not None:
                aps.append(a)
        per_cls[cls] = sum(aps) / len(aps) if aps else 0.0
    vals = list(per_cls.values())
    return (sum(vals) / len(vals) if vals else 0.0), per_cls


def timing_stats(path):
    vals = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                vals.append(json.loads(line)["infer_ms"])
    vals.sort()
    n = len(vals)
    mean = sum(vals) / n
    p95 = vals[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    return {"mean_ms": mean, "median_ms": med, "p95_ms": p95,
            "min_ms": vals[0], "max_ms": vals[-1], "fps": 1000.0 / mean, "n": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT / "bench_results" / "obb")
    ap.add_argument("--dota", type=Path, default=PROJECT_ROOT / "datasets" / "dota8")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "bench_results" / "obb" / "metrics.json")
    args = ap.parse_args()
    gts, _ = load_gt(args.dota)
    # convert gts to mutable list [cls, poly, used]
    gts_mut = {f: [[c, p, False] for c, p in items] for f, items in gts.items()}
    thresholds = [0.5 + 0.05 * i for i in range(10)]
    out = {"official": {}}
    for model in MODELS:
        pred_file = args.root / f"{model}.jsonl"
        timing_file = args.root / f"{model}_timings.jsonl"
        if not pred_file.is_file():
            print("skip missing", pred_file)
            continue
        rows = load_preds(pred_file)
        preds = []
        for r in rows:
            poly = r.get("polygon")
            if not poly:
                cx, cy, w, h, ang = r["obb"]
                c, s = math.cos(ang), math.sin(ang)
                hw, hh = w / 2, h / 2
                v1 = (hw * c, hw * s)
                v2 = (-hh * s, hh * c)
                rx, ry = cx + v1[0], cy + v1[1]
                lx, ly = cx - v1[0], cy - v1[1]
                poly = [[rx + v2[0], ry + v2[1]], [rx - v2[0], ry - v2[1]],
                        [lx - v2[0], ly - v2[1]], [lx + v2[0], ly + v2[1]]]
            preds.append((r["score"], r.get("file_name", ""), [tuple(p) for p in poly],
                          int(r["category_id"])))
        ap50, _ = mean_ap(preds, gts_mut, [0.5])
        ap75, _ = mean_ap(preds, gts_mut, [0.75])
        ap_all, per_cls = mean_ap(preds, gts_mut, thresholds)
        rec = {
            "timing": timing_stats(timing_file) if timing_file.is_file() else None,
            "obb_AP": ap_all,
            "obb_AP50": ap50,
            "obb_AP75": ap75,
            "num_preds": len(rows),
            "num_gt": sum(len(v) for v in gts.values()),
            "num_images": len(gts),
        }
        out["official"][model] = rec
        print("official", model, json.dumps(rec, ensure_ascii=False))
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

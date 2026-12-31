#!/usr/bin/env python3
"""Generate benchmark comparison charts (PNG via Pillow) for RK3588 models."""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "bench_results")
METRICS = json.load(open(os.path.join(RES, "metrics.json")))
FIXED = json.load(open(os.path.join(RES, "fixed_bench.json")))

MODELS = ["yolov8n", "yolo11n", "yolo26n"]
TASKS = ["pose", "seg"]
GROUPS = [f"{m}-{t}" for t in TASKS for m in MODELS]
CUR = (68, 114, 196)
OFF = (237, 125, 49)
DARK = (40, 40, 40)
GRAY = (120, 120, 120)
GRID = (225, 225, 225)

def font(size, bold=False):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def text_w(d, s, f):
    b = d.textbbox((0, 0), s, font=f)
    return b[2] - b[0]

def panel(d, box, title, groups, cur_vals, off_vals, ymax, fmt="{:.2f}", ylabel="", ticks=5):
    x0, y0, x1, y1 = box
    d.rectangle(box, outline=(210, 210, 210), width=2)
    f_title = font(24, True); f_lab = font(20); f_tick = font(18); f_val = font(13, True)
    d.text((x0 + 22, y0 + 14), title, fill=DARK, font=f_title)
    # plot area
    px0, py0, px1, py1 = x0 + 75, y0 + 90, x1 - 25, y1 - 80
    # grid + y ticks
    for i in range(ticks + 1):
        v = ymax * i / ticks
        y = py1 - (py1 - py0) * i / ticks
        d.line([(px0, y), (px1, y)], fill=GRID, width=1)
        s = fmt.format(v) if ymax > 1.5 else f"{v:.1f}"
        d.text((px0 - 10 - text_w(d, s, f_tick), y - 10), s, fill=GRAY, font=f_tick)
    if ylabel:
        d.text((px0, y0 + 55), ylabel, fill=GRAY, font=f_tick)
    n = len(groups)
    gw = (px1 - px0) / n
    bw = min(46, gw * 0.30)
    for i, g in enumerate(groups):
        cx = px0 + gw * (i + 0.5)
        for vals, color, off in ((cur_vals, CUR, -bw * 0.55), (off_vals, OFF, bw * 0.55)):
            v = vals[i]
            h = (py1 - py0) * (v / ymax)
            bx0 = cx + off - bw / 2; bx1 = cx + off + bw / 2
            d.rectangle([bx0, py1 - h, bx1, py1], fill=color)
            s = fmt.format(v)
            d.text((cx + off - text_w(d, s, f_val) / 2, py1 - h - 24), s, fill=DARK, font=f_val)
        # group label, split on '-'
        parts = g.split("-")
        lines = [parts[0], parts[1]] if len(parts) == 2 else [g]
        for j, line in enumerate(lines):
            f = f_lab if j == 0 else f_tick
            col = DARK if j == 0 else GRAY
            d.text((cx - text_w(d, line, f) / 2, py1 + 8 + j * 24), line, fill=col, font=f)
    # baseline
    d.line([(px0, py1), (px1, py1)], fill=(80, 80, 80), width=2)

def legend(img, items, xy):
    d = ImageDraw.Draw(img)
    f = font(22)
    x, y = xy
    for label, color in items:
        d.rectangle([x, y, x + 28, y + 22], fill=color)
        d.text((x + 38, y - 2), label, fill=DARK, font=f)
        x += 48 + text_w(d, label, f) + 30

def save(img, name):
    path = os.path.join(RES, name)
    img.save(path)
    print("wrote", path, img.size)

def latency_chart():
    W, H = 1900, 1040
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 22), "RK3588 inference latency: current scheme vs official RKNN scheme", fill=DARK, font=font(34, True))
    d.text((40, 68), "Lower is better. Current = single dense-output RKNN with in-graph output rescaling; Official = Ultralytics head-cut multi-output RKNN + host decode", fill=GRAY, font=font(20))
    legend(img, [("Current (single dense output)", CUR), ("Official (Ultralytics RKNN head-cut)", OFF)], (40, 106))
    fixed_cur = [FIXED["current"][g]["avg_ms"] for g in GROUPS]
    fixed_off = [FIXED["official"][g]["avg_ms"] for g in GROUPS]
    eval_cur = [METRICS["current"][g]["timing"]["mean_ms"] for g in GROUPS]
    eval_off = [METRICS["official"][g]["timing"]["mean_ms"] for g in GROUPS]
    panel(d, (30, 160, 930, 990), "Deployment latency (bus.jpg, 100 runs, conf=.25)",
          GROUPS, fixed_cur, fixed_off, 160.0, fmt="{:.2f}", ylabel="average ms / inference", ticks=4)
    panel(d, (970, 160, 1870, 990), "COCO eval-mode latency (300 imgs, conf=.001)",
          GROUPS, eval_cur, eval_off, 400.0, fmt="{:.2f}", ylabel="average ms / image", ticks=4)
    save(img, "latency_comparison.png")

def acc_chart(name, kind, title, subtitle):
    W, H = 1900, 1160
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 22), title, fill=DARK, font=font(34, True))
    d.text((40, 68), subtitle, fill=GRAY, font=font(20))
    legend(img, [("Current (single dense output)", CUR), ("Official (Ultralytics RKNN head-cut)", OFF)], (40, 106))
    if kind == "pose":
        panels = [
            ("Keypoint AP (AP@[.50:.95])", "keypoint_AP"),
            ("Keypoint AP@50", "keypoint_AP50"),
            ("Person BBox AP (AP@[.50:.95])", "bbox_AP"),
            ("Person BBox AP@50", "bbox_AP50"),
        ]
    else:
        panels = [
            ("Mask AP (AP@[.50:.95])", "mask_AP"),
            ("Mask AP@50", "mask_AP50"),
            ("BBox AP (AP@[.50:.95])", "bbox_AP"),
            ("BBox AP@50", "bbox_AP50"),
        ]
    boxes = [(30, 160, 930, 650), (970, 160, 1870, 650), (30, 670, 930, 1130), (970, 670, 1870, 1130)]
    for (ptitle, key), box in zip(panels, boxes):
        cv = [METRICS["current"][f"{m}-{kind}"][key] for m in MODELS]
        ov = [METRICS["official"][f"{m}-{kind}"][key] for m in MODELS]
        panel(d, box, ptitle, MODELS, cv, ov, 1.0, fmt="{:.3f}", ticks=5)
    save(img, name)

if __name__ == "__main__":
    latency_chart()
    acc_chart("accuracy_pose.png", "pose", "Pose accuracy: current vs official scheme (COCO val2017 300-image subset)",
              "pycocotools COCOeval; keypoint AP on person_keypoints; person bbox AP. Higher is better.")
    acc_chart("accuracy_seg.png", "seg", "Segmentation accuracy: current vs official scheme (COCO val2017 300-image subset)",
              "pycocotools COCOeval; 80 COCO classes; mask AP and bbox AP. Higher is better.")

#!/usr/bin/env python3
"""Generate benchmark charts (PNG via Pillow) for the official RKNN scheme."""
import json, os
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "bench_results")
METRICS = json.load(open(os.path.join(RES, "metrics.json")))
FIXED = json.load(open(os.path.join(RES, "fixed_bench.json")))

MODELS = ["yolov8n", "yolo11n", "yolo26n"]
TASKS = ["pose", "seg"]
GROUPS = [f"{m}-{t}" for t in TASKS for m in MODELS]
OFF = (237, 125, 49)
DARK = (40, 40, 40)
GRAY = (120, 120, 120)
GRID = (225, 225, 225)
LEGEND = "Official RKNN scheme (Ultralytics head-cut export + C++ decode)"


def font(size, bold=False):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def text_w(d, s, f):
    b = d.textbbox((0, 0), s, font=f)
    return b[2] - b[0]


def panel(d, box, title, groups, vals, ymax, fmt="{:.2f}", ylabel="", ticks=5):
    x0, y0, x1, y1 = box
    d.rectangle(box, outline=(210, 210, 210), width=2)
    f_title = font(24, True)
    f_lab = font(20)
    f_tick = font(18)
    f_val = font(15, True)
    d.text((x0 + 22, y0 + 14), title, fill=DARK, font=f_title)
    px0, py0, px1, py1 = x0 + 80, y0 + 90, x1 - 25, y1 - 80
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
    bw = min(64, gw * 0.45)
    for i, g in enumerate(groups):
        cx = px0 + gw * (i + 0.5)
        v = vals[i]
        h = (py1 - py0) * (v / ymax)
        d.rectangle([cx - bw / 2, py1 - h, cx + bw / 2, py1], fill=OFF)
        s = fmt.format(v)
        d.text((cx - text_w(d, s, f_val) / 2, py1 - h - 26), s, fill=DARK, font=f_val)
        parts = g.split("-")
        lines = [parts[0], parts[1]] if len(parts) == 2 else [g]
        for j, line in enumerate(lines):
            f = f_lab if j == 0 else f_tick
            col = DARK if j == 0 else GRAY
            d.text((cx - text_w(d, line, f) / 2, py1 + 8 + j * 24), line, fill=col, font=f)
    d.line([(px0, py1), (px1, py1)], fill=(80, 80, 80), width=2)


def legend(img, label, xy):
    d = ImageDraw.Draw(img)
    f = font(22)
    x, y = xy
    d.rectangle([x, y, x + 28, y + 22], fill=OFF)
    d.text((x + 38, y - 2), label, fill=DARK, font=f)


def save(img, name):
    path = os.path.join(RES, name)
    img.save(path)
    print("wrote", path, img.size)


def latency_chart():
    W, H = 1900, 1040
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 22), "RK3588 inference latency - official RKNN scheme", fill=DARK, font=font(34, True))
    d.text((40, 68), "Lower is better. Ultralytics head-cut multi-output RKNN export + C++ host decode; INT8 quantized.", fill=GRAY, font=font(20))
    legend(img, LEGEND, (40, 106))
    fixed_off = [FIXED["official"][g]["avg_ms"] for g in GROUPS]
    eval_off = [METRICS["official"][g]["timing"]["mean_ms"] for g in GROUPS]
    panel(d, (30, 160, 930, 990), "Deployment latency (bus.jpg, 100 runs, conf=.25)",
          GROUPS, fixed_off, 160.0, fmt="{:.2f}", ylabel="average ms / inference", ticks=4)
    panel(d, (970, 160, 1870, 990), "COCO eval-mode latency (300 imgs, conf=.001)",
          GROUPS, eval_off, 400.0, fmt="{:.2f}", ylabel="average ms / image", ticks=4)
    save(img, "latency_comparison.png")


def acc_chart(name, kind, title, subtitle):
    W, H = 1900, 1160
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 22), title, fill=DARK, font=font(34, True))
    d.text((40, 68), subtitle, fill=GRAY, font=font(20))
    legend(img, LEGEND, (40, 106))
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
        ov = [METRICS["official"][f"{m}-{kind}"][key] for m in MODELS]
        panel(d, box, ptitle, MODELS, ov, 1.0, fmt="{:.3f}", ticks=5)
    save(img, name)


def detect_obb_charts():
    groups = [f"{m}-detect" for m in MODELS] + [f"{m}-obb" for m in MODELS]
    # ---- latency ----
    W, H = 1900, 1040
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 22), "RK3588 detect & OBB latency - official RKNN scheme", fill=DARK, font=font(34, True))
    d.text((40, 68), "Lower is better. Both latency columns measured on 300-image COCO subset; OBB accuracy uses DOTA8 8-image set; INT8 quantized.", fill=GRAY, font=font(20))
    legend(img, LEGEND, (40, 106))
    fixed_off = [FIXED["official"][g]["avg_ms"] for g in groups]
    eval_off = [METRICS["official"][g]["timing"]["mean_ms"] for g in groups]
    panel(d, (30, 160, 930, 990), "Deployment latency (bus.jpg, 100 runs, conf=.25)",
          groups, fixed_off, 100.0, fmt="{:.2f}", ylabel="average ms / inference", ticks=4)
    panel(d, (970, 160, 1870, 990), "Eval-mode latency (detect: 300 COCO imgs; obb: 300 imgs)",
          groups, eval_off, 100.0, fmt="{:.2f}", ylabel="average ms / image", ticks=4)
    save(img, "detect_obb_latency.png")
    # ---- accuracy ----
    W, H = 1900, 1160
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 22), "Detect & OBB accuracy - official RKNN scheme", fill=DARK, font=font(34, True))
    d.text((40, 68), "Detect: COCO val2017 300-image subset (pycocotools). OBB: DOTA8 8-image mini-set (polygon IoU, 101-point AP).", fill=GRAY, font=font(20))
    legend(img, LEGEND, (40, 106))
    panels = [
        ("Detect BBox AP (AP@[.50:.95])", "detect", "bbox_AP"),
        ("Detect BBox AP@50", "detect", "bbox_AP50"),
        ("OBB AP (DOTA8, AP@[.50:.95])", "obb", "obb_AP"),
        ("OBB AP@50 (DOTA8)", "obb", "obb_AP50"),
    ]
    boxes = [(30, 160, 930, 650), (970, 160, 1870, 650), (30, 670, 930, 1130), (970, 670, 1870, 1130)]
    for (ptitle, kind, key), box in zip(panels, boxes):
        ov = [METRICS["official"][f"{m}-{kind}"][key] for m in MODELS]
        panel(d, box, ptitle, MODELS, ov, 1.0, fmt="{:.3f}", ticks=5)
    save(img, "detect_obb_accuracy.png")


if __name__ == "__main__":
    latency_chart()
    acc_chart("accuracy_pose.png", "pose",
              "Pose accuracy - official RKNN scheme (COCO val2017 300-image subset)",
              "pycocotools COCOeval; keypoint AP on person_keypoints; person bbox AP. Higher is better.")
    acc_chart("accuracy_seg.png", "seg",
              "Segmentation accuracy - official RKNN scheme (COCO val2017 300-image subset)",
              "pycocotools COCOeval; 80 COCO classes; mask AP and bbox AP. Higher is better.")
    detect_obb_charts()

#!/usr/bin/env python3
"""Generate timing breakdown chart (PNG via Pillow) from bench_results/timing_breakdown.json and timing_draw.json."""
import json, os
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "bench_results")
T = json.load(open(os.path.join(RES, "timing_breakdown.json"), encoding="utf-8"))
D = json.load(open(os.path.join(RES, "timing_draw.json"), encoding="utf-8"))
MODELS = ["yolov8n-pose", "yolo11n-pose", "yolo26n-pose", "yolov8n-seg", "yolo11n-seg", "yolo26n-seg",
          "yolov8n-detect", "yolo11n-detect", "yolo26n-detect", "yolov8n-obb", "yolo11n-obb", "yolo26n-obb"]
PHASES = [("read", "Image read (stb_image)", (31, 119, 180)),
          ("preprocess", "Preprocess (letterbox + input)", (255, 127, 14)),
          ("npu", "NPU rknn_run", (44, 160, 44)),
          ("output_get", "Output get + cast", (214, 39, 40)),
          ("postprocess", "Postprocess (decode/NMS/mask)", (148, 103, 189))]
W, H = 2000, 1660
img = Image.new("RGB", (W, H), (255, 255, 255))
d = ImageDraw.Draw(img)
DARK = (35, 35, 35); GRAY = (110, 110, 110); GRID = (225, 225, 225)

def font(size, bold=False):
    paths = []
    if os.name == "nt":
        paths += ["C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
                  "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"]
    paths += ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def tw(s, f):
    b = d.textbbox((0, 0), s, font=f); return b[2] - b[0]

f_title = font(34, True); f_sub = font(21); f_lab = font(22, True); f_small = font(18); f_legend = font(20); f_tick = font(18); f_val = font(17, True)

d.text((70, 32), "RK3588 Official RKNN Pipeline Timing Breakdown", fill=DARK, font=f_title)
d.text((70, 78), "COCO val2017 300-image subset, per-image mean (ms), conf=0.25, iou=0.45, --no-draw for top panel", fill=GRAY, font=f_sub)

# Legend
lx = 70; ly = 118
for key, label, col in PHASES:
    d.rectangle([lx, ly, lx + 26, ly + 22], fill=col)
    d.text((lx + 34, ly - 2), label, fill=DARK, font=f_legend)
    lx += 34 + tw(label, f_legend) + 34

# Top panel stacked bars
px0, px1 = 330, 1700
py0, py1 = 190, 1010
xmax = 120.0
for i in range(7):
    v = xmax * i / 6
    x = px0 + (px1 - px0) * i / 6
    d.line([(x, py0), (x, py1)], fill=GRID, width=1)
    s = f"{v:.0f}"
    d.text((x - tw(s, f_tick) / 2, py1 + 6), s, fill=GRAY, font=f_tick)
d.text(((px0 + px1) / 2 - 90, py1 + 30), "Time per image (ms)", fill=GRAY, font=f_sub)
row_h = (py1 - py0) / len(MODELS)
for i, m in enumerate(MODELS):
    r = T[m]; cy = py0 + row_h * (i + 0.5); bh = 48
    d.text((px0 - 16 - tw(m, f_lab), cy - 14), m, fill=DARK, font=f_lab)
    x = px0; tot = 0.0
    for key, label, col in PHASES:
        v = r[key]["mean"]; tot += v
        x2 = px0 + (px1 - px0) * min(tot, xmax) / xmax
        d.rectangle([x, cy - bh / 2, x2, cy + bh / 2], fill=col, outline=(255, 255, 255))
        if v >= 4.0:
            s = f"{v:.1f}"
            d.text(((x + x2) / 2 - tw(s, f_val) / 2, cy - 10), s, fill=(255, 255, 255), font=f_val)
        x = x2
    s = f"total {tot:.1f} ms"
    d.text((px1 + 14, cy - 12), s, fill=DARK, font=f_lab)

# Bottom panel: draw & save
by0, by1 = 1150, 1560
d.text((70, by0 - 48), "Annotation drawing + JPEG save cost (separate 300-image pass with output enabled)", fill=DARK, font=f_lab)
bx0, bx1 = 330, 1700
draw_max = 40.0
for i in range(5):
    v = draw_max * i / 4
    x = bx0 + (bx1 - bx0) * i / 4
    d.line([(x, by0), (x, by1)], fill=GRID, width=1)
    s = f"{v:.0f}"
    d.text((x - tw(s, f_tick) / 2, by1 + 6), s, fill=GRAY, font=f_tick)
d.text(((bx0 + bx1) / 2 - 90, by1 + 30), "Time per image (ms)", fill=GRAY, font=f_sub)
dcol = (23, 190, 207)
for i, m in enumerate(MODELS):
    cy = by0 + (by1 - by0) * (i + 0.5) / len(MODELS)
    d.text((bx0 - 16 - tw(m, f_lab), cy - 12), m, fill=DARK, font=f_lab)
    if m not in D:
        d.text((bx0 + 8, cy - 11), "n/a (draw pass not collected for detect/OBB)", fill=GRAY, font=f_val)
        continue
    v = D[m]["draw_mean"]
    x2 = bx0 + (bx1 - bx0) * v / draw_max
    d.rectangle([bx0, cy - 14, x2, cy + 14], fill=dcol)
    s = f"{v:.1f} ms"
    d.text((x2 + 8, cy - 11), s, fill=DARK, font=f_val)

out = os.path.join(RES, "timing_breakdown.png")
img.save(out)
print("saved", out)

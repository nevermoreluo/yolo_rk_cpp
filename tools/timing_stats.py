#!/usr/bin/env python3
"""Aggregate per-image C++ timing JSONL (image read / preprocess / NPU / output / postprocess / draw).

Usage:
    python3 tools/timing_stats.py --dir bench_results/timing
"""
import argparse, json, statistics as st
from pathlib import Path

MODELS = ["yolov8n-pose", "yolo11n-pose", "yolo26n-pose", "yolov8n-seg", "yolo11n-seg", "yolo26n-seg",
          "yolov8n-detect", "yolo11n-detect", "yolo26n-detect", "yolov8n-obb", "yolo11n-obb", "yolo26n-obb"]
FIELDS = ["read_ms", "preprocess_ms", "npu_ms", "output_ms", "postprocess_ms", "infer_ms", "draw_ms", "total_ms"]
KEYS = {"read_ms": "read", "preprocess_ms": "preprocess", "npu_ms": "npu", "output_ms": "output_get",
        "postprocess_ms": "postprocess", "infer_ms": "infer", "draw_ms": "draw", "total_ms": "total"}

def pct(xs, p):
    if not xs: return 0.0
    xs = sorted(xs); k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", default=None, help="timing JSONL directory (repeatable; default: timing_opt then timing)")
    ap.add_argument("--out-json", default="bench_results/timing_breakdown.json")
    ap.add_argument("--out-csv", default="bench_results/timing_breakdown.csv")
    ap.add_argument("--out-md", default="bench_results/timing_breakdown_table.md")
    a = ap.parse_args()
    dirs = [Path(d) for d in (a.dir or ["bench_results/timing_opt", "bench_results/timing"])]
    res = {}
    for m in MODELS:
        p = next((d / f"{m}_timings.jsonl" for d in dirs if (d / f"{m}_timings.jsonl").is_file()), None)
        if p is None:
            print(f"skip {m}: timing JSONL not found in {dirs}")
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        r = {"n": len(rows)}
        for f in FIELDS:
            xs = [float(x[f]) for x in rows]
            r[KEYS[f]] = {"mean": round(st.mean(xs), 3), "median": round(st.median(xs), 3),
                          "p95": round(pct(xs, 95), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}
        res[m] = r
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["model,phase,mean_ms,median_ms,p95_ms,min_ms,max_ms"]
    for m in MODELS:
        for f in FIELDS:
            k = KEYS[f]; d = res[m][k]
            lines.append(f"{m},{k},{d['mean']},{d['median']},{d['p95']},{d['min']},{d['max']}")
    Path(a.out_csv).write_text("\n".join(lines) + "\n", encoding="utf-8")
    md = ["| 模型 | N | 图片读取 read | 预处理 preprocess | NPU (rknn_run) | 输出取回 output | 后处理 decode/NMS | 推理合计 infer | 绘制/保存 draw | 端到端 total |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        r = res[m]
        md.append("| `%s` | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |" % (
            m, r["n"], r["read"]["mean"], r["preprocess"]["mean"], r["npu"]["mean"],
            r["output_get"]["mean"], r["postprocess"]["mean"], r["infer"]["mean"],
            r["draw"]["mean"], r["total"]["mean"]))
    md.append("")
    md.append("| 模型 | NPU 占端到端 | NPU 占推理 | 后处理占端到端 | 输出取回占端到端 | 图片读取占端到端 | 预处理占端到端 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in MODELS:
        r = res[m]; tot = r["total"]["mean"]; inf = r["infer"]["mean"]
        md.append("| `%s` | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% |" % (
            m, 100*r["npu"]["mean"]/tot, 100*r["npu"]["mean"]/inf,
            100*r["postprocess"]["mean"]/tot, 100*r["output_get"]["mean"]/tot,
            100*r["read"]["mean"]/tot, 100*r["preprocess"]["mean"]/tot))
    Path(a.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
if __name__ == "__main__":
    main()

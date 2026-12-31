# RK3588 官方 RKNN 方案耗时拆分

测试平台：RK3588 开发板（RKNPU 驱动 0.9.8，librknnrt 2.3.2）  
测试集：COCO val2017 随机 300 张子集（`seed=42`，不随仓库提交）  
测试条件：官方 RKNN 导出模型（`models/*.rknn`），默认部署阈值 `conf=0.25, iou=0.45, max_det=100`，`--no-draw` 关闭标注绘制，以隔离推理链路。  
单位：ms/图（300 张平均）；汇总数据在 `bench_results/timing_breakdown.json`、`bench_results/timing_draw.json`、`bench_results/timing_breakdown_table.md`（逐图原始 JSONL 体积较大，未提交，可用 `tools/timing_stats.py` 重新汇总）。

## 1. 各阶段定义（`--timings` JSONL 字段）

| 字段 | 阶段 | 代码范围 |
|---|---|---|
| `read_ms` | 图片读取 | `LoadImage()`：从磁盘读取 JPEG 并用 stb_image 解码为 RGB 像素 |
| `preprocess_ms` | 预处理 | `LetterBox()` 缩放到 640×640 并 padding + `rknn_inputs_set()` 拷贝 uint8 NHWC 输入 |
| `npu_ms` | **NPU 处理耗时** | 严格对应 `rknn_run()` 调用（NPU 实际推理） |
| `output_ms` | 输出取回与类型转换 | `rknn_outputs_get(want_float=1)`（librknnrt INT8→float 反量化）+ 拷贝到 CPU 张量 + `rknn_outputs_release()` |
| `postprocess_ms` | **后处理** | `Decode()`：置信度过滤、DFL/box 解码、关键点解码、NMS，seg 还包括 proto 点积+sigmoid、mask 上采样与裁剪 |
| `infer_ms` | 推理合计 | `preprocess_ms + npu_ms + output_ms + postprocess_ms` |
| `draw_ms` | 标注绘制与保存 | `Draw()`（画框/骨架/mask）+ `SaveImageJpg()`；`--no-draw` 时为 0 |
| `total_ms` | 端到端 | `read_ms + infer_ms + draw_ms` |

说明：`--bench N` 重复推理时只读一次图片，因此其 `read_once` 单独列出，不计入循环 avg。`--bench 100` 的 `Breakdown avg` 与 300 图统计来自不同运行，受 CPU/NPU 频率和缓存状态影响有少量波动，趋势一致。

## 2. 300 图平均耗时拆分（`--no-draw`）

| 模型 | 图片读取 read | 预处理 preprocess | **NPU `rknn_run`** | 输出取回 output | **后处理 decode/NMS/mask** | 推理合计 infer | 绘制/保存 draw | 端到端 total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n-pose` | 12.97 | 13.49 | **29.33** | 8.70 | **0.51** | 52.02 | 0.00 | 64.99 |
| `yolo11n-pose` | 14.04 | 13.35 | **34.74** | 9.57 | **0.56** | 58.23 | 0.00 | 72.27 |
| `yolo26n-pose` | 19.26 | 14.39 | **40.94** | 5.66 | **0.54** | 61.53 | 0.00 | 80.79 |
| `yolov8n-seg` | 10.67 | 11.26 | **31.99** | 16.85 | **20.39** | 80.48 | 0.00 | 91.15 |
| `yolo11n-seg` | 11.06 | 11.89 | **47.08** | 22.57 | **21.01** | 102.55 | 0.00 | 113.61 |
| `yolo26n-seg` | 11.33 | 12.08 | **46.34** | 19.59 | **21.79** | 99.80 | 0.00 | 111.13 |

占比（相对端到端 total / 相对推理 infer）：

| 模型 | NPU 占端到端 | NPU 占推理 | 后处理占端到端 | 输出取回占端到端 | 图片读取占端到端 | 预处理占端到端 |
|---|---:|---:|---:|---:|---:|---:|
| `yolov8n-pose` | 45.1% | 56.4% | 0.8% | 13.4% | 20.0% | 20.8% |
| `yolo11n-pose` | 48.1% | 59.7% | 0.8% | 13.2% | 19.4% | 18.5% |
| `yolo26n-pose` | 50.7% | 66.5% | 0.7% | 7.0% | 23.8% | 17.8% |
| `yolov8n-seg` | 35.1% | 39.7% | 22.4% | 18.5% | 11.7% | 12.4% |
| `yolo11n-seg` | 41.4% | 45.9% | 18.5% | 19.9% | 9.7% | 10.5% |
| `yolo26n-seg` | 41.7% | 46.4% | 19.6% | 17.6% | 10.2% | 10.9% |

中位数 / P95 等完整分位数见 `bench_results/timing_breakdown.json` 与 `bench_results/timing_breakdown.csv`。

## 3. 标注绘制与保存耗时（另一次 300 图开启输出）

`--no-draw` 关闭绘制时 `draw_ms=0`。为了确认标注输出成本，另用相同的 300 图、开启 `--out` 完整绘制并保存 JPEG 测了一轮：

| 模型 | draw 均值 | draw 中位数 | draw P95 | 该轮端到端 total 均值 |
|---|---:|---:|---:|---:|
| `yolov8n-pose` | 27.5 | 28.2 | 38.4 | 84.8 |
| `yolo11n-pose` | 27.9 | 28.4 | 39.0 | 95.5 |
| `yolo26n-pose` | 24.1 | 23.5 | 38.6 | 80.0 |
| `yolov8n-seg` | 23.4 | 23.9 | 32.3 | 105.6 |
| `yolo11n-seg` | 25.7 | 26.2 | 35.1 | 132.6 |
| `yolo26n-seg` | 26.4 | 26.8 | 35.7 | 129.8 |

绘制+保存一张标注图约需 23–28 ms，主要花在画框/骨架/mask 叠加和 JPEG 编码；实际部署若只需检测结果（不落盘图片），可完全省去。该轮推理部分比无绘制那轮略快（约 5–10%），属于两次运行的频率/缓存波动；阶段占比仍以第 2 节同一轮 300 图数据为准。

## 4. 单图重复推理交叉验证（`--bench 100`，bus.jpg）

| 模型 | avg | min | max | preprocess | **NPU** | output | **postprocess** | read_once |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n-pose` | 59.43 | 54.65 | 62.29 | 20.43 | 29.29 | 9.01 | 0.70 | 16.07 |
| `yolo11n-pose` | 68.29 | 55.89 | 72.34 | 22.86 | 35.10 | 9.52 | 0.80 | 13.82 |
| `yolo26n-pose` | 78.71 | 67.83 | 84.03 | 30.90 | 41.44 | 5.73 | 0.63 | 16.39 |
| `yolov8n-seg` | 88.91 | 86.13 | 91.81 | 17.43 | 33.32 | 18.29 | 19.86 | 13.45 |
| `yolo11n-seg` | 112.45 | 108.09 | 118.60 | 17.88 | 47.40 | 22.67 | 24.51 | 16.35 |
| `yolo26n-seg` | 110.16 | 99.06 | 114.11 | 18.04 | 46.28 | 18.34 | 27.50 | 13.99 |

## 5. 结论

1. **NPU 处理耗时**就是 `rknn_run()` 的 `npu_ms`：pose 约 29–41 ms，seg 约 32–47 ms，占端到端约 35–51%，占推理链路（不含读图/绘制）约 40–67%。
2. **后处理耗时**是 `postprocess_ms`（decode/NMS/mask）：pose 几乎可忽略（约 0.5 ms，<1%）；seg 约 20–22 ms，占端到端约 18–22%，是 seg 链路主要 CPU 成本。
3. **图片读取耗时**是 `read_ms`（仅 stb_image 解码 JPEG）：约 10.7–19.3 ms，占端到端约 10–24%；另有 letterbox+`rknn_inputs_set` 预处理约 11.3–14.4 ms，两者合计图片侧 CPU 开销约 22–34 ms。
4. **输出取回** `output_ms`（`rknn_outputs_get` 反量化+拷贝+release）不可忽略：pose 约 5.7–9.6 ms，seg 约 16.9–22.6 ms（seg 10 个输出张量、含 `[1,32,160,160]` proto），属于 NPU 运行时接口开销；若统计“非 NPU 总开销”，应把 `preprocess + output + postprocess + read` 一起考虑。
5. 绘制+保存标注图额外约 23–28 ms/张；不需要输出标注图时使用 `--no-draw` 可省去。

对比图：`bench_results/timing_breakdown.png`。

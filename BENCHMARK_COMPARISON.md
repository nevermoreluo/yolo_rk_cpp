# RK3588 官方 RKNN 方案 Benchmark（Pose / Seg / Detect / OBB）

本文档只统计 **Ultralytics 官方 RKNN 导出方案**（head-cut 多输出 + C++ 统一解码）在 RK3588 上的延迟与精度数据，覆盖 Pose / Seg / Detect / OBB 共 12 个模型。旧的自写单稠密输出方案已经废弃，不再参与构建，也不在本报告中列出数据。

## 1. 测试环境与口径

| 项目 | 配置 |
|---|---|
| 硬件 | RK3588 |
| 板端运行库 | RKNPU 驱动 `0.9.8`，`librknnrt.so` `2.3.2` |
| 模型导出 | Ultralytics `8.4.266` / rknn-toolkit2 `2.3.2`，`imgsz=640`，INT8 量化 |
| C++ 编译 | aarch64 `g++ 11.4`，`-O3 -mcpu=cortex-a76`，C++17 |
| 输入 | 640×640 RGB uint8 NHWC，定点化 LetterBox |
| 模型集合 | Pose：`yolov8n-pose`、`yolo11n-pose`、`yolo26n-pose`；Seg：`yolov8n-seg`、`yolo11n-seg`、`yolo26n-seg`；Detect：`yolov8n`、`yolo11n`、`yolo26n`；OBB：`yolov8n-obb`、`yolo11n-obb`、`yolo26n-obb` |

官方导出输出结构：

- **Pose**：9 个输出，stride 8/16/32 各 3 个（box、cls、kpt）；
  - `yolov8n-pose` / `yolo11n-pose`：box 为 64 通道 DFL，kpt 51 通道；
  - `yolo26n-pose`：box 为 4 通道，cls 1 通道，kpt 51 通道。
- **Seg**：10 个输出，stride 8/16/32 各 3 个（box、cls、coeff 32 通道）+ proto `[1,32,160,160]`；
  - `yolov8n-seg` / `yolo11n-seg`：box 为 64 通道 DFL；
  - `yolo26n-seg`：box 为 4 通道。
- **Detect**：6 个输出，stride 8/16/32 各 2 个（box、cls 80 通道）；
  - `yolov8n` / `yolo11n`：box 为 64 通道 DFL；
  - `yolo26n`：box 为 4 通道。
- **OBB**：9 个输出，stride 8/16/32 各 3 个（box、cls 15 通道、angle 1 通道）；
  - `yolov8n-obb` / `yolo11n-obb`：box 为 64 通道 DFL，angle 经 `(sigmoid-0.25)*pi` 变换；
  - `yolo26n-obb`：box 为 4 通道，angle 为网络原始输出（无 squash）。

指标口径：

- **部署延迟**（`fixed_bench.json`）：在单张 640×640 `bus.jpg` 上以默认阈值（`conf=0.25`、`iou=0.45`、`max-det=100`）连续推理 100 次，取平均值（不含读图与绘制保存）。
- **评测模式耗时**（`metrics.json`）：COCO val2017 随机 300 张子集，`--no-draw`，`conf=0.001`、`iou=0.7`、`max-det=300`，每图端到端耗时；该阈值保留大量候选框，且 Seg 需计算 mask，因此显著高于部署延迟，仅用于评测复现与横向参考。当前优化版的逐阶段耗时见 [`TIMING_BREAKDOWN.md`](TIMING_BREAKDOWN.md)。
- **精度**：COCO val2017 随机 300 张子集（seed 42），`pycocotools` COCOeval，预测阈值 `conf=0.001`、`iou=0.7`、`max-det=300`；
  - Pose：`keypoint_AP` 使用 `person_keypoints_val2017_subset.json`，`bbox_AP` 在 person 类别上按 bbox 评测；
  - Seg / Detect：`mask_AP` 与 `bbox_AP` 按 COCO 80 类评测（Detect 只评 `bbox_AP`）；
  - OBB：DOTA8 mini-set（8 张 1024×1024 图、133 个实例、15 类），轮廓多边形 IoU 贪心匹配 + 101 点插值 AP；`obb_AP` 为 IoU 0.50:0.95 平均，`obb_AP50` 为 IoU=0.50。该子集很小，精度仅用于方案可行性对比，不代表 DOTA 全集性能；
  - OBB 的延迟仍在 COCO 300 图子集上测量（`--no-draw`，`conf=0.001`、`iou=0.7`、`max-det=300`），与 Detect 口径一致。

## 2. 部署延迟（单图 `bus.jpg`，100 次平均）

| 模型 | 任务 | 平均 (ms) | 最小 (ms) | 最大 (ms) |
|---|---|---:|---:|---:|
| `yolov8n-pose` | pose | **60.18** | 57.46 | 66.08 |
| `yolo11n-pose` | pose | 68.60 | 63.84 | 71.78 |
| `yolo26n-pose` | pose | 78.55 | 64.53 | 85.69 |
| `yolov8n-seg` | seg | **88.24** | 82.54 | 92.44 |
| `yolo11n-seg` | seg | 111.35 | 106.16 | 119.73 |
| `yolo26n-seg` | seg | 109.21 | 102.55 | 114.03 |
| `yolov8n` | detect | **42.26** | 34.64 | 43.76 |
| `yolo11n` | detect | 50.86 | 42.48 | 52.73 |
| `yolo26n` | detect | 56.49 | 48.19 | 57.85 |
| `yolov8n-obb` | obb | **40.18** | 31.41 | 42.31 |
| `yolo11n-obb` | obb | 48.75 | 43.45 | 54.05 |
| `yolo26n-obb` | obb | 48.02 | 42.19 | 80.48 |

> 该组数据采集自官方方案基准版本；后续板端优化（INT8 预分配输出、定点化 LetterBox、按框区域 INT8 mask 点积、流水线读图等）进一步降低了推理耗时，最新分阶段数据见 `TIMING_BREAKDOWN.md`，精度不受影响。

## 3. 300 图评测模式耗时

| 模型 | 任务 | 平均 (ms) | 中位数 (ms) | P95 (ms) | 最小 (ms) | 最大 (ms) | 预测框数 |
|---|---|---:|---:|---:|---:|---:|---:|
| `yolov8n-pose` | pose | **52.80** | 52.65 | 56.31 | 44.93 | 62.43 | 10095 |
| `yolo11n-pose` | pose | 59.59 | 59.20 | 64.18 | 51.74 | 67.28 | 8967 |
| `yolo26n-pose` | pose | 61.50 | 61.08 | 65.96 | 55.99 | 70.85 | 12418 |
| `yolov8n-seg` | seg | 375.67 | 308.30 | 780.89 | 62.55 | 839.46 | 39686 |
| `yolo11n-seg` | seg | 370.13 | 294.72 | 803.00 | 74.73 | 855.62 | 36671 |
| `yolo26n-seg` | seg | **342.84** | 267.06 | 795.43 | 67.84 | 873.00 | 33571 |
| `yolov8n` | detect | **42.26** | 40.55 | 53.77 | 34.63 | 82.90 | 38996 |
| `yolo11n` | detect | 49.66 | 47.60 | 62.95 | 40.96 | 98.61 | 37405 |
| `yolo26n` | detect | 50.14 | 48.97 | 58.03 | 44.97 | 97.57 | 32452 |
| `yolov8n-obb` | obb | **44.04** | 39.46 | 70.31 | 30.52 | 131.53 | 818 |
| `yolo11n-obb` | obb | 51.59 | 47.68 | 75.04 | 39.15 | 129.99 | 706 |
| `yolo26n-obb` | obb | 55.63 | 54.09 | 65.65 | 39.70 | 145.18 | 609 |

## 4. COCO 精度

### 4.1 Pose（person）

| 模型 | Keypoint AP | Keypoint AP50 | Keypoint AP75 | Person BBox AP | BBox AP50 | BBox AP75 |
|---|---:|---:|---:|---:|---:|---:|
| `yolov8n-pose` | 0.4676 | 0.7842 | 0.4671 | **0.4361** | **0.6002** | **0.4828** |
| `yolo11n-pose` | 0.4596 | 0.8220 | 0.4706 | 0.4252 | 0.5795 | 0.4613 |
| `yolo26n-pose` | **0.5564** | **0.8522** | **0.6016** | 0.4151 | 0.5937 | 0.4524 |

### 4.2 Seg（80 类 COCO）

| 模型 | Mask AP | Mask AP50 | Mask AP75 | BBox AP | BBox AP50 | BBox AP75 |
|---|---:|---:|---:|---:|---:|---:|
| `yolov8n-seg` | 0.3371 | 0.5412 | 0.3615 | 0.4195 | 0.5820 | 0.4583 |
| `yolo11n-seg` | 0.3464 | 0.5470 | 0.3538 | 0.4331 | 0.5880 | 0.4633 |
| `yolo26n-seg` | **0.3720** | **0.5814** | **0.3993** | **0.4497** | **0.6128** | **0.4827** |

### 4.3 Detect（COCO 80 类）

| 模型 | BBox AP | BBox AP50 | BBox AP75 | 预测框数（300 图） |
|---|---:|---:|---:|---:|
| `yolov8n` | 0.4196 | 0.5753 | 0.4642 | 38996 |
| `yolo11n` | 0.4392 | 0.5977 | 0.4717 | 37405 |
| `yolo26n` | **0.4541** | **0.6147** | **0.4946** | 32452 |

### 4.4 OBB（DOTA8 mini-set，15 类）

| 模型 | OBB AP | OBB AP50 | OBB AP75 | 预测框数（8 图） | 速度（300 图平均 ms） |
|---|---:|---:|---:|---:|---:|
| `yolov8n-obb` | 0.6066 | 0.9373 | 0.6239 | 818 | **44.04** |
| `yolo11n-obb` | 0.6012 | 0.9565 | 0.6002 | 706 | 51.59 |
| `yolo26n-obb` | **0.6831** | **0.9641** | **0.7888** | 609 | 55.63 |

## 5. 官方方案内横向分析

### Pose

- **最快**：`yolov8n-pose`，单图部署平均 60.18 ms，300 图评测模式 52.80 ms。
- **精度最高**：`yolo26n-pose`，Keypoint AP 0.5564、AP50 0.8522、AP75 0.6016，均为三者最高；代价是部署平均耗时 78.55 ms（比 v8n 慢约 30%）。
- **平衡选择**：`yolo11n-pose`，Keypoint AP50 0.8220 略低于 v26n，但明显高于 v8n；部署平均 68.60 ms。
- **Person BBox**：`yolov8n-pose` 最高（AP 0.4361），`yolo26n-pose` 最低（0.4151），但两者差距约 0.021；若下游只用关键点，v26n 优势明显。

### Seg

- **精度最高**：`yolo26n-seg`，Mask AP 0.3720、BBox AP 0.4497，均为三者最高，同时 300 图评测模式平均耗时最低（342.84 ms，因低阈值下预测框最多数最少的候选保留反而较轻）。部署延迟 109.21 ms，与 `yolo11n-seg`（111.35 ms）接近。
- **部署最快**：`yolov8n-seg`，单图部署平均 88.24 ms，但 Mask AP 0.3371 为三者最低。
- **平衡选择**：`yolo11n-seg`，部署延迟略高于 v26n（111.35 ms），Mask AP 0.3464 低于 v26n（0.3720），本组数据中 v26n 在精度和平均耗时上均占优（中位数 267.06 ms vs 294.72 ms）。
- Seg 在评测模式下耗时远高于 Pose，主要因为 `conf=0.001` 保留大量候选框并进行 mask 计算；实际部署阈值（`conf=0.25`）下延迟见第 2 节；官方方案已通过只对候选框区域进行 INT8 proto 点积等优化压低 mask 后处理耗时（最新分阶段数据见 `TIMING_BREAKDOWN.md`）。

### Detect

- **精度最高**：`yolo26n`，BBox AP 0.4541 / AP50 0.6147 均为三者最高，同时评测模式耗时 50.14 ms 与 `yolo11n`（49.66 ms）接近；部署延迟 56.49 ms，比 `yolov8n` 慢约 14 ms。
- **部署最快**：`yolov8n`，单图部署 42.26 ms、300 图评测模式 42.26 ms；BBox AP 0.4196，适合对延迟敏感的场景。
- **均衡选择**：`yolo11n`，AP 0.4392、AP50 0.5977，部署 50.86 ms，介于 v8n 与 v26n 之间。
- Detect 的后处理约 5–7.5 ms/图（低阈值下大量候选参与 NMS），NPU 耗时约 27.7 / 34.8 / 37.9 ms（v8n / v11n / v26n）。

### OBB

- **精度最高**：`yolo26n-obb`，OBB AP 0.6831、AP50 0.9641、AP75 0.7888 均为三者最高；但 300 图评测模式耗时 55.63 ms 最高，部署延迟 48.02 ms 也高于 `yolov8n-obb`（40.18 ms）。
- **部署最快且精度接近**：`yolov8n-obb`，AP 0.6066、AP50 0.9373，单图部署和评测模式平均延迟均最低；适合实时性优先的应用。
- **均衡选择**：`yolo11n-obb`，AP50（0.9565）高于 v8n，但 AP/AP75 略低，延迟居中。
- OBB 角度处理差异：v8/v11 OBB 在 head 内做 `(sigmoid(angle)-0.25)*pi`，v26 OBB 直接输出 angle；C++ 端按模型版本区分，统一用 `xywhr` 解码、旋转多边形 IoU NMS 与旋转框绘制。DOTA8 仅 8 张图，AP 数值波动较大，建议以实际业务数据复测。

## 6. 图表与数据文件

以下文件位于 `bench_results/`，均由官方方案数据生成：

| 文件 | 内容 |
|---|---|
| `latency_comparison.png` | 部署延迟 + 300 图评测模式延迟柱状图（6 个官方模型） |
| `accuracy_pose.png` | Pose Keypoint AP / AP50 / Person BBox AP / AP50 |
| `accuracy_seg.png` | Seg Mask AP / AP50 / BBox AP / AP50 |
| `detect_obb_latency.png` | Detect / OBB 部署延迟与 300 图评测模式延迟柱状图（6 个模型） |
| `detect_obb_accuracy.png` | Detect BBox AP / AP50 与 OBB AP / AP50（DOTA8） |
| `metrics.json` | Pose/Seg/Detect 的 COCO 精度与评测模式耗时，OBB 的 DOTA8 精度（`official` 组，官方方案） |
| `fixed_bench.json` | 单图 100 次部署延迟（`official` 组，官方方案） |
| `comparison.csv` | 官方方案汇总表（12 个模型，含 OBB 列） |

> 说明：以上数据文件与图表均已只保留官方方案数据，可直接用 `tools/make_charts.py` 重新生成图表。

## 7. 复现方法

1. 按根目录 [`README.md`](README.md) 使用 Ultralytics 官方导出流程生成 6 个 RKNN 模型。

2. 单图部署延迟：

```bash
./build/yolo_rk_cpp --model models/yolov8n-pose.rknn --task pose \
  --labels config/coco_labels.txt --no-draw --bench 100 images/bus.jpg
```

对 6 个模型各执行一次，记录终端 `avg / min / max`。

3. 300 图评测数据（精度 + 评测模式耗时）：按 `README.md` 的「复现评测」步骤，在 6 个模型上分别以 `conf=0.001`、`iou=0.7`、`max-det=300`、`--no-draw` 生成 COCO JSONL 与 timings，然后执行：

```bash
python3 tools/eval_bench.py \
  --root bench_results --kinds official \
  --inst datasets/coco/instances_val2017_subset.json \
  --kpt datasets/coco/person_keypoints_val2017_subset.json
```

4. OBB 评测（DOTA8 8 张图）：
```bash
python3 tools/eval_obb.py --dota datasets/dota8 \
  --root bench_results/obb --out bench_results/obb/metrics.json
```
将 `bench_results/obb/metrics.json` 中的 `official` 条目合并进 `bench_results/metrics.json`，并重新运行 `tools/eval_bench.py` 生成 Detect 指标。

5. 重新生成官方方案图表：

```bash
python3 tools/make_charts.py
```

## 8. 结论

- **Pose 首选精度**：`yolo26n-pose`（Keypoint AP 0.5564）；**Pose 首选速度**：`yolov8n-pose`（60.18 ms / 图）；**均衡选择**：`yolo11n-pose`。
- **Seg 综合推荐**：`yolo26n-seg`（Mask AP 0.3720、BBox AP 0.4497，均为最高；评测模式平均耗时最低；单图部署 109.21 ms 与最快的 `yolov8n-seg` 相差约 21 ms）。
- **Detect 推荐**：`yolo26n` 精度最高（BBox AP 0.4541），`yolov8n` 速度最快（42.26 ms / 图）。
- **OBB 推荐**：综合精度选 `yolo26n-obb`（AP 0.6831 / AP50 0.9641），实时性优先选 `yolov8n-obb`（40.18 ms / 图）。
- 官方 RKNN head-cut 多输出方案在 12 个模型上均可通过统一 C++ 基类解码（`PoseYolo` / `SegYolo` / `DetectYolo` / `ObbYolo`），无需为每个模型单独修改 ONNX 图。

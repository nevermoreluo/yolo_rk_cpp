# RK3588 六模型 Benchmark：当前方案 vs 官方 RKNN 方案

测试设备：RK3588 开发板（RKNPU 驱动 0.9.8，librknnrt 2.3.2）。  
编译设备：aarch64 Linux 主机（Ubuntu 22.04，g++ 11.4，交叉/本机编译均可，见 README）。  
测试时间：2026-12-31。

## 1. 对比方案

| 项目 | 当前方案 | 官方方案（Ultralytics RKNN 导出） |
|---|---|---|
| 模型来源 | 自写 `tools/legacy/rescale_outputs.py` / `tools/legacy/rewrite_v26_full.py` + `tools/legacy/convert_rknn.py` | `YOLO(pt).export(format='rknn', quantize=8, name='rk3588', imgsz=640, data=datasets/rknn_cal.yaml)`（Ultralytics 8.4.266） |
| RKNN 图输出 | 单个稠密输出 `output0`（pose `[1,56,8400]`；seg `[1,116,8400]` + `output1` proto `[1,32,160,160]`）；YOLO26 由原 end2end 图剪掉 TopK/GatherElements 改写为稠密头 | 在 head 卷积处切图，输出 9 个（pose）或 10 个（seg）分尺度小张量：box/class/keypoint 分别按 stride 8/16/32 输出，seg 额外输出 proto；v8/v11 保留 DFL 64 通道 |
| 量化与缩放 | 纯 INT8，输出张量整体共用一套 affine scale；在 ONNX 图内对 score/keypoint-conf/mask-coeff 乘固定系数（640/640/100），避免 INT8 下小数值被量化为 0 | RKNN 对每个 head 输出张量独立量化（各自 scale/zp），host 侧做 DFL/box/keypoint 解码、sigmoid、NMS、mask 合成 |
| C++ 后处理 | `PoseYolo` / `SegYolo` 统一继承 `YoloRKNN`，解析稠密输出；v26 的 `xyxy` 与 v8/v11 `cxcywh` 在 decode 中区分 | 同一套 `YoloRKNN` 继承体系内实现官方 9/10 输出解码（当前程序仅保留此方案） |
| 模型文件位置 | 历史：旧 `models/`（本地归档 `models_current/*.rknn`，不提交） | `models/*.rknn`（6 个官方模型，不随仓库提交） |

说明：Ultralytics 8.4.266 导出 seg 模型时，在写出 `.rknn` 之后的 head/tail 提取阶段会打印 `KeyError: 'output1'`；生成的 `.rknn` 文件本身可用，已在板端逐一推理验证。官方导出过程自动进入 RKNN 的多输出/混合量化导出路径，精度明显优于当前单稠密输出方案。

## 2. 测试数据与指标口径

- **准确率**：COCO val2017 随机 300 张子集（seed=42），标注来自 `instances_val2017.json`、`person_keypoints_val2017.json`；用 `pycocotools.COCOeval` 评测。
  - pose：keypoint AP / AP50 / AP75（`catIds=[1]`），person bbox AP / AP50 / AP75。
  - seg：所有 80 类 bbox AP / AP50 / AP75 与 mask AP / AP50 / AP75。
  - 评测使用 `--conf 0.001 --iou 0.7 --max-det 300` 的 JSONL 预测，并在部署时修复了 COCO category id 非连续映射（`CocoCategoryId`）；结果指标文件 `bench_results/metrics.json`。
- **部署耗时（主指标）**：单张 `bus.jpg`（640x640）默认阈值 `conf=0.25, iou=0.45, max_det=100` 连续推理 100 次（`--bench 100`），取平均 ms，含预处理/NPU/后处理/绘制前全部逻辑（`--no-draw` 仅省略画图）。结果 `bench_results/fixed_bench.json`。
- **评测模式耗时（参考）**：300 张图在 `conf=0.001, max_det=300` 下的平均每图耗时；该模式会保留大量低分目标并计算大量 mask，数值受候选数量影响，不代表实际部署帧率。

## 3. 耗时对比

### 3.1 部署耗时（bus.jpg，100 次平均，ms，越低越好）

| 任务 | 模型 | 当前方案 | 官方方案 | 官方加速比 |
|---|---:|---:|---:|---:|
| pose | yolov8n | 82.36 | 60.18 | 1.37x（-26.9%） |
| pose | yolo11n | 90.85 | 68.60 | 1.32x（-24.5%） |
| pose | yolo26n | 89.57 | 78.55 | 1.14x（-12.3%） |
| seg | yolov8n | 103.31 | 88.24 | 1.17x（-14.6%） |
| seg | yolo11n | 115.65 | 111.35 | 1.04x（-3.7%） |
| seg | yolo26n | 113.13 | 109.21 | 1.04x（-3.5%） |

- pose 平均：当前 87.59 ms → 官方 69.11 ms（官方快 1.27x，耗时降低约 21%）。
- seg 平均：当前 110.70 ms → 官方 102.93 ms（官方快 1.08x，耗时降低约 7%）。
- 官方方案在所有 6 个模型上均更快；pose 差距最大，因为当前方案需要大输出张量搬运及图内缩放，官方直接输出小尺寸 head 张量并在 host 解码。

### 3.2 300 图评测模式平均耗时（conf=0.001，max_det=300，ms/图，仅参考）

| 任务 | 模型 | 当前方案 | 官方方案 | 300 图预测框数（当前/官方） |
|---|---:|---:|---:|---:|
| pose | yolov8n | 63.42 | 52.80 | 8897 / 10095 |
| pose | yolo11n | 71.03 | 59.59 | 7234 / 8967 |
| pose | yolo26n | 72.95 | 61.50 | 3137 / 12418 |
| seg | yolov8n | 354.75 | 375.67 | 36483 / 39686 |
| seg | yolo11n | 346.82 | 370.13 | 33752 / 36671 |
| seg | yolo26n | 164.13 | 342.84 | 9542 / 33571 |

seg 在该模式下每个保留框都要计算 32x160x160 mask 叠加，官方方案在低阈值下保留更多候选（尤其 yolo26n-seg：33571 vs 9542），因此总时间反而更长；这属于评测阈值导致的 mask 数量差异，不能作为部署延迟结论。部署延迟请以 3.1 为准。

## 4. 准确率对比

### 4.1 Pose（COCO val2017 300 子集，person）

| 模型 | 方案 | Keypoint AP | Keypoint AP50 | Person BBox AP | Person BBox AP50 |
|---|---:|---:|---:|---:|---:|
| yolov8n | 当前 | 0.2242 | 0.5790 | 0.3106 | 0.5105 |
| yolov8n | 官方 | **0.4676** | **0.7842** | **0.4361** | **0.6002** |
| yolo11n | 当前 | 0.2184 | 0.5909 | 0.3135 | 0.5011 |
| yolo11n | 官方 | **0.4596** | **0.8220** | **0.4252** | **0.5795** |
| yolo26n | 当前 | 0.2606 | 0.6304 | 0.3041 | 0.5678 |
| yolo26n | 官方 | **0.5564** | **0.8522** | **0.4151** | **0.5937** |

### 4.2 Segmentation（COCO val2017 300 子集，80 类）

| 模型 | 方案 | Mask AP | Mask AP50 | BBox AP | BBox AP50 |
|---|---:|---:|---:|---:|---:|
| yolov8n | 当前 | 0.2966 | 0.4748 | 0.3111 | 0.4966 |
| yolov8n | 官方 | **0.3371** | **0.5412** | **0.4195** | **0.5820** |
| yolo11n | 当前 | 0.3077 | 0.4858 | 0.3215 | 0.5086 |
| yolo11n | 官方 | **0.3464** | **0.5470** | **0.4331** | **0.5880** |
| yolo26n | 当前 | 0.3352 | 0.5437 | 0.3315 | 0.5420 |
| yolo26n | 官方 | **0.3720** | **0.5814** | **0.4497** | **0.6128** |

### 4.3 准确率结论

- **pose**：官方方案优势巨大，keypoint AP 约为当前方案的 2.1 倍（+0.24~+0.30），person bbox AP +0.11~+0.13。当前方案将 `[1,56,8400]` 整个张量共用一套 INT8 scale，坐标范围 0~640 时量化步长约 3.2~4 px，关键点坐标与置信度都被同一 scale 粗量化；官方将 box/class/keypoint 按尺度拆成独立输出张量，各自有独立 scale，且 v8/v11 DFL 在 host 浮点解码，因此定位和关键点精度高得多。
- **seg**：官方 mask AP +0.037~+0.041，bbox AP +0.108~+0.118，AP50 也全面提升。mask AP 差距相对较小是因为 proto 分支本来就是独立输出；bbox 仍受单输出粗量化影响。
- **速度**：官方方案 6/6 模型均快于当前方案（pose 平均 1.27x，seg 平均 1.08x）。

## 5. 对比图

- `bench_results/latency_comparison.png`：部署耗时 + 评测模式耗时双面板柱状图（当前 vs 官方，6 个模型）。
- `bench_results/accuracy_pose.png`：pose 准确率 4 面板（Keypoint AP/AP50、Person BBox AP/AP50）。
- `bench_results/accuracy_seg.png`：seg 准确率 4 面板（Mask AP/AP50、BBox AP/AP50）。

## 6. 复现文件

- 评测与绘图脚本：`tools/eval_bench.py`、`tools/make_charts.py`
- 指标与耗时数据：`bench_results/metrics.json`、`bench_results/fixed_bench.json`、`bench_results/comparison.csv`
- 原始 300 图预测与逐图耗时（`bench_results/{current,official}/`）体积较大且包含评测数据，未随仓库提交；按 README 的 COCO 子集评测流程运行即可重新生成同名文件
- 测试集：COCO val2017 随机 300 张子集（seed=42）及对应 instances / person_keypoints 标注（不随仓库提交）
- 官方模型：`models/*.rknn`（6 个 Ultralytics 官方 RKNN 导出模型，不随仓库提交）
- 旧自写稠密方案模型：`models_current/*.rknn`（仅本地历史存档，不提交，当前程序不再支持）
- 可执行文件：`build/yolo_rk_cpp`（由 `make` 生成；支持 `--json` 与 `--timings`）
- 注：本报告记录的是整理前的历史对比；整理后的官方方案耗时拆分见 `TIMING_BREAKDOWN.md`

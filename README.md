# RK3588 YOLO RKNN C++ 推理工程

面向 **RK3588 NPU** 的纯 C++ YOLO 推理与可视化工程：使用 Ultralytics 官方 RKNN 导出方案，统一运行 **YOLOv8 / YOLO11 / YOLO26** 的 **Pose（人体姿态估计）** 与 **Seg（实例分割）** 共 6 个模型，输出带框/关键点/掩码标注的图片，并支持 COCO 格式预测 JSONL 与逐阶段耗时统计。

> 目标：在不依赖 Python/OpenCV 的板端 C++ 环境中，以统一、可维护的继承架构部署官方 RKNN 模型，并给出可复现的精度与耗时评测。

## 项目目的

1. 在 RK3588 上通过 NPU（RKNPU2 / `librknnrt`）直接加载并运行官方导出的 RKNN 模型。
2. 用同一套基类逻辑支持 6 个模型（3 个姿态模型 + 3 个分割模型），子类只实现各自的任务解码与绘制。
3. 支持图片批处理、标注结果输出、COCO 评测 JSONL、逐图/分阶段耗时拆分，便于部署验证与性能分析。
4. 提供 Accuracy / Latency 基准报告和复现脚本，便于选择官方 RKNN 模型与部署验证。

## 支持模型

所有模型均为 **Ultralytics 官方 RKNN 导出格式**，输入统一为 `640×640` RGB uint8 NHWC，RK3588 纯 INT8 量化；C++ 端完成 DFL/box/keypoint/sigmoid 解码、NMS、坐标映射与 mask 生成。

| 模型（文件名） | 任务 | 导出输出结构 |
|---|---|---|
| `yolov8n-pose` / `yolo11n-pose` | Pose，17 关键点 | 9 个输出：stride 8/16/32 × (box DFL 64ch, cls 1ch, kpt 51ch) |
| `yolo26n-pose` | Pose，17 关键点 | 9 个输出：stride 8/16/32 × (box 4ch, cls 1ch, kpt 51ch) |
| `yolov8n-seg` / `yolo11n-seg` | Seg，80 类 + mask | 10 个输出：stride 8/16/32 × (box DFL 64ch, cls 80ch, coeff 32ch) + proto `[1,32,160,160]` |
| `yolo26n-seg` | Seg，80 类 + mask | 10 个输出：stride 8/16/32 × (box 4ch, cls 80ch, coeff 32ch) + proto `[1,32,160,160]` |

## 已验证环境

| 环节 | 环境 |
|---|---|
| 目标硬件 | RK3588 / RK3588S，aarch64 Linux |
| 板端 NPU 环境 | RKNPU 内核驱动 `0.9.8`，`librknnrt.so` `2.3.2`（RKNPU2 2.3.2） |
| 板端系统 | Ubuntu 22.04 / Debian 系 aarch64；运行不依赖 Python、OpenCV、Docker |
| 编译环境 | aarch64 Linux，`g++ 11.4`，C++17，GNU Make；仅链接 `pthread` / `dl` |
| 模型导出 | Python 3.10，Ultralytics `8.4.266`，PyTorch `2.2.2`（CPU），rknn-toolkit2 `2.3.2`，onnx `1.16.1` |
| 评测/绘图脚本 | Python 3，numpy，pycocotools，Pillow |

编译不强制依赖 CMake，也不要求 Docker；只要本机/容器内具备 aarch64 `g++`、RKNPU2 头文件与 `librknnrt.so`，直接执行 `make` 即可。

## 仓库内容与不包含的内容

仓库只提交源码、配置、公开的 stb 头文件、公开报告和图表。以下内容因体积、隐私或第三方许可原因**不随仓库提交**（已写入 `.gitignore`）：

- RKNN / ONNX / PyTorch 模型权重（`models/`、`models_*/`、`*.rknn`、`*.onnx`、`*.pt`）
- 测试图片、COCO 数据集与标注（`images/`、`datasets/`、`coco_subset/`）
- 编译产物与实测输出（`build/`、`bin/`、`output/`）
- 300 张评测的逐图原始预测/耗时（`bench_results/official/`、`bench_results/official_opt/`、`bench_results/timing/`、`bench_results/timing_opt/`）
- Rockchip RKNPU2 专有文件（`3rdparty/rknn_api.h`、`3rdparty/rknn_lib/`）

**重要**：Rockchip RKNPU2 的头文件与运行库受 Rockchip 许可约束，不能公开分发。请从官方 SDK 自行获取，详见 [`3rdparty/README.md`](3rdparty/README.md)。

## 目录结构

```text
.
├── src/
│   ├── yolo_rknn.hpp/.cpp    基类 YoloRKNN：RKNN 初始化/推理、letterbox、NMS、坐标映射、分阶段计时
│   ├── yolo_pose.cpp         PoseYolo：继承 YoloRKNN，解码 9 输出 pose 模型并绘制骨架
│   ├── yolo_seg.cpp          SegYolo：继承 YoloRKNN，解码 10 输出 seg 模型并绘制 mask
│   ├── main.cpp              CLI：单图/目录批处理、JSONL、timings、--bench
│   ├── image.cpp/.hpp        stb_image 图像读取与 JPEG 保存
│   └── draw.cpp/.hpp         框、关键点骨架、mask 叠加绘制
├── config/
│   ├── coco_labels.txt       COCO 80 类标签
│   └── rknn_cal.yaml.example Ultralytics RKNN 量化校准配置示例
├── 3rdparty/                 公开的 stb 头文件与第三方依赖说明（RKNPU2 文件需自备）
├── tools/
│   ├── eval_bench.py         预测 JSONL -> COCO AP 评测
│   ├── timing_stats.py       逐图 timing JSONL -> 分阶段统计表
│   ├── make_timing_chart.py  生成耗时拆分图
│   ├── make_charts.py        生成官方方案 benchmark 图表
│   └── legacy/               旧自写稠密输出方案的转换脚本（仅历史参考，当前不支持）
├── bench_results/            评测指标、汇总 JSON/CSV、图表和报告
├── README.md                 本文件
├── TIMING_BREAKDOWN.md       官方方案逐阶段耗时报告
├── BENCHMARK_COMPARISON.md   官方 RKNN 方案 benchmark 报告（延迟与精度）
├── Makefile
├── run_all.sh                一次运行全部 6 个模型
├── LICENSE                   MIT（仅项目自有代码）
└── .gitignore / .gitattributes
```

运行时需要的 `models/`、`images/`、`output/` 等目录由使用者按下面步骤自行准备。

## 统一架构

```text
YoloRKNN（基类）
├── Init() / Release()：加载 RKNN、查询输入输出属性与量化参数（zp/scale），
│     预分配全部输出的原生 INT8 持久缓冲（is_prealloc）
├── Preprocess()：定点化 LetterBox（8-bit 双线性 + 列映射表，只填 padding）
├── InferPrepared()：计时并串联
│     rknn_inputs_set -> rknn_run（NPU）
│     -> rknn_outputs_get（原生 INT8，want_float=0）-> Decode()（子类）
│     -> NMS / 坐标反变换（基类）
├── Infer()：Preprocess + InferPrepared 的串行封装
├── Draw() / 通用绘制、坐标映射、TimingBreakdown
└── 纯虚接口 Decode() / DrawExtra()
        ├── PoseYolo：官方 9 输出解码（INT8 logit 预筛 -> DFL box / 关键点 / cls）
        └── SegYolo ：官方 10 输出解码（INT8 预筛 -> DFL box / cls / coeff，
                       mask 仅在 box 裁剪区域内做 INT8 proto 点积）
```

批处理时主循环将下一帧的读图 + `Preprocess()` 放到 `std::async` 工作线程，与当前帧 NPU 推理重叠（流水线），墙钟比阶段和低约 23–31%。

`YoloRKNN` 记录 `TimingBreakdown`：

| 字段 | 含义 | 代码位置 |
|---|---|---|
| `read_ms` | 图片读取/解码 | `LoadImage()`（由 `main` 计时） |
| `preprocess_ms` | 定点化 letterbox、`rknn_inputs_set` | `Preprocess()` + `InferPrepared()` 前段 |
| `npu_ms` | **NPU 推理耗时** | `rknn_run()` |
| `output_ms` | 输出取回到预分配 INT8 缓冲、释放 | `rknn_outputs_get()` + `rknn_outputs_release()` |
| `postprocess_ms` | **后处理耗时**：INT8 预筛、decode、NMS、mask 合成 | `Decode()` + 后处理 |
| `draw_ms` | 标注绘制与 JPEG 编码保存 | `Draw()` + `SaveImageJpg()`（`--no-draw` 为 0） |
| `infer_ms` | `preprocess + npu + output + postprocess` | — |
| `total_ms` | `read + infer + draw`（阶段和；流水线墙钟更低） | — |

## 快速开始

### 1. 准备 RKNPU2 SDK

将 RKNPU2 SDK 中的两个专有文件放到：

```text
3rdparty/rknn_api.h
3rdparty/rknn_lib/librknnrt.so
```

或在编译时指定路径：

```bash
make \
  RKNN_INCLUDE_DIR=/path/to/rknpu2/include \
  RKNN_LIB_DIR=/path/to/rknpu2/lib/Linux/aarch64
```

板端运行时，`librknnrt.so` 需在系统动态库搜索路径中（例如 `/usr/lib`），且版本与 NPU 驱动匹配。

### 2. 准备模型与图片

用下文「官方 RKNN 模型导出」流程生成 6 个模型，按以下文件名放入 `models/`：

```text
models/yolov8n-pose.rknn   models/yolov8n-seg.rknn
models/yolo11n-pose.rknn   models/yolo11n-seg.rknn
models/yolo26n-pose.rknn   models/yolo26n-seg.rknn
```

准备一张或多张测试图片（JPEG/PNG 等常见格式）放入 `images/`，例如 `images/sample.jpg`。标签文件 `config/coco_labels.txt` 已随仓库提供。

### 3. 编译

```bash
make -j$(nproc)
# 产物: build/yolo_rk_cpp
```

`Makefile` 默认使用 `3rdparty` 下的头文件和 `3rdparty/rknn_lib` 下的 `librknnrt.so`；通过 `RKNN_INCLUDE_DIR` / `RKNN_LIB_DIR` 可覆盖。默认编译参数为 `-O3 -mcpu=cortex-a76 -std=c++17`（覆盖 `CXXFLAGS` 时需自行保留这些参数）。修改头文件后增量编译依赖已通过 `-MMD -MP` 自动跟踪。

### 4. 运行

```bash
# 单张图片（终端打印检测结果与耗时拆分，输出标注图到 output/）
./build/yolo_rk_cpp --model models/yolov8n-pose.rknn --task pose \
  --labels config/coco_labels.txt --out output images/sample.jpg

# 一次跑完全部 6 个模型
./run_all.sh images

# 对目录批处理并写出逐图 timing JSONL（不保存标注图）
./build/yolo_rk_cpp --model models/yolo11n-seg.rknn --task seg \
  --labels config/coco_labels.txt --no-draw \
  --timings /tmp/timing.jsonl images
```

输出标注图文件名为 `output/<模型名>_<输入图片名>.jpg`。`--task` 可省略，程序会从模型文件名中的 `pose` / `seg` 自动推断。

### 命令行参数

```text
--model PATH        RKNN 模型文件（必填）
--task pose|seg     任务类型；省略时按模型文件名推断
--labels PATH       COCO 80 类标签（默认 config/coco_labels.txt）
--out DIR           标注图片输出目录（默认 output）
--conf F            置信度阈值（默认 0.25）
--iou F             NMS IoU 阈值（默认 0.45）
--max-det N         每图最大检测数（默认 100）
--bench N           对第一张图重复推理 N 次并打印分阶段均值
--json PATH         写出 COCO 评测格式预测 JSONL
--timings PATH      写出逐图耗时拆分 JSONL
--no-draw           跳过绘制/保存标注 JPG（计时用）
-h, --help          显示帮助
```

`--bench N` 会打印 `Breakdown avg: preprocess=... npu=... output=... postprocess=... read_once=...`；`--timings` 每行字段为：

```text
read_ms, preprocess_ms, npu_ms, output_ms, postprocess_ms, infer_ms, draw_ms, total_ms, detections
```

## 官方 RKNN 模型导出

> 说明：早期曾使用自写「单稠密输出 + ONNX 图内缩放」方案，已废弃；当前代码只支持 Ultralytics 官方 RKNN 导出方案。旧脚本仅作为历史归档放在 `tools/legacy/`，不参与构建。

### 1. 准备校准数据集

在 `datasets/images/` 放入 20～100 张有代表性的 JPEG/PNG 图片（建议来自 COCO，与目标任务一致），并基于 `config/rknn_cal.yaml.example` 创建 `datasets/rknn_cal.yaml`，确保：

- `path` 指向数据集根目录；
- `train` / `val` 指向其中的图片子目录；
- `names` 包含 80 个 COCO 类别名；
- pose 模型需要 `kpt_shape: [17, 3]`（seg 模型可去掉）。

### 2. 安装导出环境

建议使用独立 Python 环境，版本组合：

```text
ultralytics==8.4.266    torch==2.2.2 (CPU)    rknn-toolkit2==2.3.2    onnx==1.16.1
```

并准备 `rknn-toolkit2` 提供的 RKNN 转换后端（与 `librknnrt` 版本匹配）。

### 3. 导出 6 个模型

```python
from ultralytics import YOLO

for name in [
    "yolov8n-pose", "yolo11n-pose", "yolo26n-pose",
    "yolov8n-seg",  "yolo11n-seg",  "yolo26n-seg",
]:
    YOLO(f"{name}.pt").export(
        format="rknn",
        quantize=8,          # Ultralytics 8.4.266 的 INT8 量化参数
        name="rk3588",       # RKNN target platform
        imgsz=640,
        data="datasets/rknn_cal.yaml",
    )
```

说明：

- 导出会在 head 卷积处切图，生成 9 个（pose）或 10 个（seg）分尺度输出张量，RKNN 为每个张量独立量化；C++ 端按固定输出顺序解码。
- Ultralytics `8.4.266` 导出 seg 模型时，在写出 `.rknn` 后的 head/tail 提取阶段可能打印 `KeyError: 'output1'`；生成的 `.rknn` 文件本身有效，已逐模型在板端验证，按 `<模型名>.rknn` 重命名放入 `models/` 即可。
- 不同版本 Ultralytics 的导出结构和参数名可能变化；如输出数量/顺序变化，需要相应调整 `src/yolo_pose.cpp` / `src/yolo_seg.cpp` 中的解码逻辑。
- 导出得到的 `models/` 与 `datasets/` 已在 `.gitignore` 中忽略，不会进入公开仓库。

## 精度与耗时评测

### 耗时拆分

完整报告见 [`TIMING_BREAKDOWN.md`](TIMING_BREAKDOWN.md) 和 `bench_results/timing_breakdown.png`。300 张 COCO 子集、`--no-draw` 的平均每图耗时（RK3588，单位 ms）：

| 模型 | read | preprocess | **NPU `rknn_run`** | output | **postprocess** | infer | total（阶段和） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n-pose` | 11.56 | 5.36 | 29.31 | 2.19 | 0.25 | 37.12 | 48.68 |
| `yolo11n-pose` | 10.94 | 5.29 | 31.54 | 2.28 | 0.26 | 39.37 | 50.31 |
| `yolo26n-pose` | 10.89 | 5.30 | 39.52 | 1.64 | 0.20 | 46.65 | 57.54 |
| `yolov8n-seg` | 13.54 | 5.69 | 31.97 | 4.04 | 13.19 | 54.89 | 68.43 |
| `yolo11n-seg` | 12.75 | 5.61 | 46.28 | 4.23 | 12.81 | 68.92 | 81.67 |
| `yolo26n-seg` | 11.97 | 5.49 | 45.53 | 3.58 | 12.78 | 67.37 | 79.34 |

- **NPU 处理耗时**：`npu_ms`（`rknn_run()`），pose 约 29–40 ms，seg 约 32–46 ms，占推理链路 58–85%，已是绝对瓶颈。
- **预处理**：定点化 letterbox 后约 5.3–5.7 ms；**图片读取**（stb_image JPEG 解码）约 11–13.5 ms，批处理时由流水线与 NPU 推理重叠（墙钟/图比阶段和低约 23–31%，如 `yolov8n-pose` 实测约 33 ms/图）。
- **输出取回**：INT8 预分配取回后 pose 约 1.6–2.3 ms，seg 约 3.6–4.2 ms。
- **后处理**：pose 约 0.2–0.3 ms；seg 约 12.8–13.2 ms（mask 仅按 box 区域做 INT8 proto 点积）。
- **绘制保存**：`draw_ms` 约 23–28 ms/张，`--no-draw` 时为 0。
- 与初版（浮点输出 + 全图 proto 点积 + 标量 letterbox + 串行）相比，infer 降幅 24–33%，精度 AP 差异在 ±0.003 以内；逐项优化说明与基线对照见 [`TIMING_BREAKDOWN.md`](TIMING_BREAKDOWN.md)。

### 官方方案 Benchmark

[`BENCHMARK_COMPARISON.md`](BENCHMARK_COMPARISON.md) 记录了 Ultralytics 官方 RKNN 方案在 COCO val2017 300 张子集上的延迟与精度数据，图表位于 `bench_results/`：

- `latency_comparison.png`：部署延迟与评测模式耗时；
- `accuracy_pose.png`：pose Keypoint AP/AP50、Person BBox AP/AP50；
- `accuracy_seg.png`：seg Mask AP/AP50、BBox AP/AP50；
- `metrics.json` / `fixed_bench.json` / `comparison.csv`：对应官方方案数值数据。

核心结果（官方方案）：pose keypoint AP 为 0.468 / 0.460 / 0.556（YOLOv8n / YOLO11n / YOLO26n），seg mask AP 为 0.337 / 0.346 / 0.372；单图部署平均延迟 pose 60.18 / 68.60 / 78.55 ms、seg 88.24 / 111.35 / 109.21 ms。当前仓库只保留官方方案代码与数据，旧模型与改图脚本不再参与构建。

### 复现评测

1. 准备 COCO val2017 随机 300 张子集约 300 张图片及对应 `instances_val2017_subset.json`、`person_keypoints_val2017_subset.json` 标注。
2. 使用评测阈值生成预测与耗时：

```bash
mkdir -p bench_results/official
./build/yolo_rk_cpp --model models/yolov8n-pose.rknn --task pose \
  --labels config/coco_labels.txt --conf 0.001 --iou 0.7 --max-det 300 \
  --no-draw \
  --json bench_results/official/yolov8n-pose.jsonl \
  --timings bench_results/official/yolov8n-pose_timings.jsonl \
  datasets/coco/val_subset
```

3. 运行 COCO 评测（`--inst` / `--kpt` 指向你的标注文件）：

```bash
python3 tools/eval_bench.py \
  --root bench_results --kinds official \
  --inst datasets/coco/instances_val2017_subset.json \
  --kpt datasets/coco/person_keypoints_val2017_subset.json
```

4. 耗时统计与图表：

```bash
# 逐图 timing JSONL 汇总（默认读取 bench_results/timing/<模型>_timings.jsonl）
python3 tools/timing_stats.py --dir bench_results/timing

# 生成耗时拆分图和官方方案 benchmark 图表
python3 tools/make_timing_chart.py
python3 tools/make_charts.py
```

`tools/make_charts.py` 只读取 `bench_results/metrics.json` 与 `fixed_bench.json` 中的官方方案数据即可重新生成图表，不需要旧方案模型或预测结果。

## 已知限制

- 单进程一次加载一个模型、固定 `640×640` 输入，不支持动态 batch/输入尺寸。
- 只读取本地图片文件（单图或目录），暂不支持视频流/摄像头实时推理；可在此基础上扩展帧循环。
- 仅支持 Ultralytics 官方 RKNN 导出的 9/10 输出格式；旧单稠密输出模型不兼容。
- 模型导出对环境版本敏感（Ultralytics / RKNN Toolkit2 / RKNPU runtime 需匹配），导出后的 `.rknn` 需要在实际板端验证。
- COCO 标注、测试图片与模型权重不随仓库分发；评测结果对应特定 300 张子集。

## 许可与第三方

- 本项目自有源码采用 [MIT License](LICENSE)。
- `3rdparty/stb_*.h` 来自 stb，Public Domain / MIT 双许可，可随项目分发。
- **Rockchip RKNPU2 SDK（`rknn_api.h`、`librknnrt.so`）归 Rockchip 所有，受其许可限制，未包含在仓库中**；使用前请遵守 Rockchip 的 SDK 许可协议。
- Ultralytics 代码、模型权重及相关数据集遵循其各自的上游许可（Ultralytics 默认 AGPL-3.0 或商业许可，COCO 内容遵循其原始许可）；若将本项目用于分发或商业用途，请自行确认并遵守相应许可。

## 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics) 提供 YOLO 模型与 RKNN 导出流程
- [Rockchip RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) 提供 RK3588 部署参考
- [stb](https://github.com/nothings/stb) 提供单头文件图像读写/绘制工具
- RKNN 社区关于 YOLO26 RKNN 导出的讨论与问题定位（参见 `BENCHMARK_COMPARISON.md` 中的方案说明）

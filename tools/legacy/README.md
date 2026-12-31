# 历史归档：旧自写稠密输出方案

这里的脚本属于早期自写稠密输出方案（在 ONNX 图内把身份/分数/关键点/掩码系数乘以系数再进行 RKNN INT8 量化，C++ 端解析单个稠密输出），已不再被当前程序支持，仅作为历史对比参考保留。

当前项目只使用 Ultralytics 官方 RKNN 导出方案（head 切分、9/10 个分尺度输出张量），导出与运行说明见仓库根目录的 `README.md`。

- `convert_rknn.py`：旧方案 RKNN 转换脚本（split 输出/自写模型）
- `split_outputs.py`：将单输出 ONNX 按尺度拆分
- `rescale_outputs.py`：在 ONNX 图内对 score/关键点/mask 系数做缩放
- `rewrite_v26_full.py`：绕过 YOLO26 end2end 的 TopK/GatherElements，改写为稠密检测头

这些脚本中的默认路径均为旧实验目录，运行前需按实际环境修改。

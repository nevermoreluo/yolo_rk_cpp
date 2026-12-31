# 第三方依赖说明

本目录只包含可在公开仓库中分发的第三方源码：

- `stb_image.h`、`stb_image_write.h`、`stb_easy_font.h`
  - 来自 [stb](https://github.com/nothings/stb)，Public Domain / MIT 双许可，可随项目一起分发。
  - 仅用于图片读写和简单的文字/框/骨架绘制，运行时不需要 OpenCV。

## 不在仓库中的 Rockchip 专有文件

编译和运行 RK3588 NPU 推理还需要 Rockchip RKNPU2 SDK 中的以下文件。它们受 Rockchip 许可约束，**不能提交到公开仓库**，请自行从官方 SDK 获取并放到本地：

```text
3rdparty/rknn_api.h
3rdparty/rknn_lib/librknnrt.so
```

也可以在编译时通过变量指定它们的位置（无需复制到本目录）：

```bash
make \
  RKNN_INCLUDE_DIR=/path/to/rknpu2/include \
  RKNN_LIB_DIR=/path/to/rknpu2/lib/Linux/aarch64
```

RK3588 开发板上需要安装匹配版本的 `librknnrt.so` 以及 NPU 内核驱动（本项目在 RKNPU 驱动 0.9.8 + librknnrt 2.3.2 上验证）。

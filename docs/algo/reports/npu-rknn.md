# RK3588 NPU（RKNN）推理接入与板端验证

> 更新：2026-12-18 ｜ 目标：把 BF2-F491 RPN 从 CPU（tract/ONNX）切到 RK3588 NPU（RKNN）执行。
> 适用范围：RK3588（Rockchip）；QCS8550 路线见 [host/deploy/NPU-QCS8550.md](../../../host/deploy/NPU-QCS8550.md)。
> 代码：`host/crates/infer/src/rknn.rs`（feature `rknn`）、`scripts/export_rknn.py`、`scripts/verify_rknn.py`；
> 配置：`configs/experiments/bf2-f491-rknn.yaml`（FP16 推荐）、`configs/experiments/bf2-f491-rknn-int8.yaml`（INT8 对照）。

## 1. 架构

```
训练/导出（PC）:         best.pt → rpn-static.onnx
转换（x86 Linux/板端）:  rpn-static.onnx + 50 张训练图 → rknn-toolkit2 2.3.2 → rpn-fp16.rknn / rpn-int8.rknn
板端运行（aarch64）:     glue-cli/glue-agent --features rknn → librknnrt.so 2.3.2 → NPU
                          预处理/anchors/解码/NMS 与 ONNX 路径共用
```

- `rknn-toolkit2 2.3.2` 可在 x86_64 Linux 上转换；TL3588-EVM 资料包 `Demo.zip` 内也提供 aarch64 wheel，已实测可在板端 Python 3.10 venv 直接转换（本机 `librknnrt.so` 与 toolkit 版本均为 2.3.2）。
- Rust 侧通过 `libloading` 动态加载 `librknnrt.so`，实现 `ObjectDetector`，配置 `locate.type=rknn`。
- RKNN 推理要求 `UINT8/NHWC` 原始像素输入（`mean=0, std=255` 由运行时归一化），Rust 端已按此实现，并增加了 `rknn_input` / `rknn_output` C ABI 布局回归测试。
- 缺库、模型缺失或输出形状不符时返回错误，由 pipeline 记录 `notes`，不静默降级。

## 2. 转换与验证步骤

板端完整部署过程见 [docs/project/bf2-f491-rk3588-deploy.md](../../project/bf2-f491-rk3588-deploy.md)，核心命令如下：

```bash
# 推荐：FP16，验证集精度与 CPU/ONNX 对齐
/opt/glue/venv-rknn/bin/python scripts/export_rknn.py \
  --onnx outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx \
  --out outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn \
  --dataset calib_src --calib-count 50 --no-quant

# 对照：INT8，速度更快但精度下降
/opt/glue/venv-rknn/bin/python scripts/export_rknn.py \
  --onnx outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx \
  --out outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-int8.rknn \
  --dataset calib_src --calib-count 50
```

板端运行与评估：

```bash
export GLUE_RKNN_LIB=/usr/lib/librknnrt.so
cd /opt/glue

# RKNN vs ONNX 对拍
/opt/glue/venv-rknn/bin/python scripts/verify_rknn.py \
  --rknn outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn \
  --onnx outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx \
  --anchors outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/anchors.json \
  --samples board_val/images --limit 10 --score-thr 0.5

# 25 张验证集精度/耗时
./host/target/release/glue-cli eval-rpn \
  --config configs/experiments/bf2-f491-rknn.yaml \
  --manifest board_val/manifest.csv --split board_val/val.txt \
  --image-root board_val/images --labels board_val/labels --iters 10

# 完整链路测速（250 帧）
./host/target/release/glue-cli bench \
  --config configs/experiments/bf2-f491-rknn.yaml \
  --input board_val/images --iters 10
```

## 3. 当前实测状态（TL3588-EVM，2026-12-18）

测试数据：BF2-F491 真实标注；INT8 校准只从 74 张训练图取 50 张，25 张验证图只用于评估，未用测试集调参。

| 项 | 结果 |
| --- | --- |
| 转换 | 板端 aarch64 `rknn-toolkit2 2.3.2` 转换成功；FP16 模型约 2.01 MB，INT8 约 1.06 MB |
| 板端构建 | `glue-cli` / `glue-agent --features rknn` 原生编译通过；Rust 1.100.1；`rknn_ffi_layout_matches_c_header` 测试通过 |
| RKNN 对拍（FP16） | 10 张验证图 top-IoU `0.9962~0.9991`，最差 reg 误差 `0.03734 < 0.05`，PASS |
| RKNN 对拍（INT8） | 最差 reg 误差 `0.65907`，FAIL；不推荐部署 |
| FP16 验证集精度 | Top-1 IoU `0.8625`，Top-1 命中率 `96%`（与板端 CPU/ONNX 基线一致） |
| INT8 验证集精度 | Top-1 IoU `0.7906`，Top-1 命中率 `88%` |
| FP16 板端延迟 | locate p50 `6.55 ms` / p95 `6.69 ms`；完整链路 p50 `26.00 ms` / p95 `33.39 ms` / `37.5 fps` |
| INT8 板端延迟 | locate p50 `3.50 ms`；完整链路 p50 `23.67 ms` / `41.7 fps` |
| 板端 CPU 基线 | 完整链路 p50 `96.06 ms` / `10.3 fps` |
| 相机链路 | 尚未验证：`lsusb` 未发现海康相机，`/opt/MVS` 未安装 |

其他量化尝试：`quantized_dtype=w8a16` 在 RK3588 上被 `rknn-toolkit2` 明确拒绝（不支持）；`mmse` 量化在板端单核耗时过长，未纳入最终结果。INT8 只比 FP16 快约 `2.3 ms`/帧，但验证集精度下降明显，因此默认使用 FP16。

产物位于 gitignore 的 `outputs/`（不入库）：

```text
outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn
outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-int8.rknn
outputs/bf2_f491_rpn_320_w32_e120_seed0/board_eval_rpn_*.json
outputs/bf2_f491_rpn_320_w32_e120_seed0/board_bench_rpn_*.txt
outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn_fp16_val_preview.png
```

## 4. 风险与排查

1. **输入 dtype/layout**：FP16 与 INT8 模型运行时只接受 `UINT8/NHWC` 原始像素缓冲；传 `float32` 大缓冲时 `librknnrt.so` 可能打印错误但返回码仍为 0，并沿用旧输入，必须同时检查输入属性和输出变化。
2. **量化精度**：INT8 日志对第一层卷积有离群值告警，实际验证 reg 误差超阈值；当前用 FP16 规避，若后续必须使用 INT8，应尝试混合量化/调整校准集并重新验证。
3. **运行库版本**：`librknnrt.so` 与 toolkit 版本必须匹配，否则 `rknn_init` 失败。
4. **动态尺寸**：RKNN 需要静态输入；RPN 导出使用 `rpn-static.onnx`（`[1,1,320,320]`）。
5. **校准集分布**：当前校准使用 BF2-F491 现场真实图的训练子集；换型或光照变化后需重新校准和复测。

## 5. 下一步

1. 在 TL3588-EVM 接入海康相机（`CON14 USB3.1 HOST`），安装 MVS Linux aarch64 SDK，验证 `scripts/camera_mvs.py` 与 `glue-agent --camera`；
2. 从相机标定图得到 `mm_per_px` 或逐位置映射，补齐 `width_mm` 真实宽度验证（当前未标定时 `width_mm=null`）；
3. 接入相机后做 10 分钟以上连续运行和温度/帧率稳定性测试；
4. 将反光检测 YOLO 模型导出并验证 RKNN，再决定是否需要进一步混合量化。

# BF2-F491 RK3588 部署与验证清单

> 目标：在无网线、仅有 WiFi/局域网的条件下，把 BF2-F491 RPN 模型部署到 TL3588-EVM（Ubuntu 22.04）并完成板端验证。
>
> 当前状态（2026-12-19，TL3588-EVM）：
> - 已通过 SSH 连接 `root@10.146.247.189`，板端为 `Linux 6.1.141-rt36 aarch64`，8 CPU / 3.8GB RAM；
> - 已在板端原生编译 `glue-cli` / `glue-agent`（Rust 1.100.1，`--features rknn`）；
> - 已使用资料包 `Demo.zip` 内的 `rknn-toolkit2 2.3.2` aarch64 wheel 在板端完成 `.rknn` 转换；
> - 推荐模型为 FP16：验证集 Top-1 IoU `0.8625`、命中率 `96%`，locate p50 `6.55 ms`；
> - INT8 仅用于速度对照：locate p50 `3.50 ms`，但 Top-1 IoU 降至 `0.7906`、命中率 `88%`；
> - 海康 `MV-CB016-10UM-S` 与 MVS 5.1.1 已接入；GUI 已完成真实相机实时预览、按需单帧 FP16 RKNN 检测、结果入库和 ROI 叠加联调。

## 1. 文件与产物

| 文件/目录 | 用途 |
|---|---|
| `outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx` | RKNN 转换用静态输入模型，输入 `[1,1,320,320]` |
| `outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/anchors.json` | 9 个 K-means anchor，必须与模型和配置一致 |
| `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn` | **推荐部署模型**（FP16，约 2.01 MB） |
| `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-int8.rknn` | INT8 对照模型（约 1.06 MB，精度有损失） |
| `configs/experiments/bf2-f491-rknn.yaml` | 推荐 RK3588 NPU 配置（FP16） |
| `configs/experiments/bf2-f491-rknn-camera.yaml` | 板端真实相机 + FP16 RKNN 联调配置 |
| `configs/experiments/bf2-f491-rknn-int8.yaml` | INT8 速度对照配置 |
| `outputs/bf2_f491_train_calib_flat/` | 74 张训练集原图，INT8 量化时取前 50 张做校准 |
| `outputs/bf2_f491_rpn_320_w32_e120_seed0/board_eval_rpn_*.json` | 板端精度/耗时 JSON |
| `outputs/bf2_f491_rpn_320_w32_e120_seed0/board_bench_rpn_*.txt` | 板端完整链路 benchmark 文本 |
| `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn_fp16_val_preview.png` | 板端 FP16 ROI 与真值框对比预览 |

验证集（25 张）不参与量化校准；验证集只用于检查定位精度、Top-1 命中率和延迟。

## 2. 板端连接（无网线，WiFi/局域网）

当前已配置的网络：

```text
PC   WLAN: 10.146.247.77/24
板卡 WLAN: 10.146.247.189/24
```

PC 上直接免密登录：

```powershell
ssh root@10.146.247.189
```

如果更换热点或板卡 IP，可用串口或板载桌面重新连接 WiFi：

1. WiFi 天线接评估板 `WiFi(CON18)`；板载模块资料标为 BL-R8188EU2，优先连接 2.4GHz SSID。
2. 12V 电源接 `CON2`（DC-005，5.5×2.1mm）或 `CON1`（12V 3pin 绿色端子），打开 `SW1`。
3. 调试串口为 `CON6 USB TO UART2`，参数 `115200 8N1`、无校验、无流控；系统启动后默认登录 `root`。
4. 在板端执行：

```bash
ip link
bash connect-wifi.sh "你的2.4GHz WiFi名称" "WiFi密码"
ip addr show wlan0
```

PC 与板卡处于同一局域网后即可 `ssh root@<板卡IP>` / `scp`。

## 3. RKNN 模型转换

### 3.1 板端直接转换（TL3588-EVM 资料包路径，已验证）

TL3588-EVM 资料包的 `4-软件资料/Demo.zip` 内包含
`platform-demos/yolov5_object_detect/tool/rknn-toolkit2/rknn-toolkit2/packages/arm64/`
下的 `rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_aarch64...whl`，可在板端 Python 3.10 环境转换。

板端环境准备（一次性）：

```bash
apt-get update
apt-get install -y python3.10-venv
python3 -m venv /opt/glue/venv-rknn
source /opt/glue/venv-rknn/bin/activate
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
pip install "protobuf==3.20.3" "psutil>=5.9.0" "ruamel.yaml>=0.17.21" \
  "scipy>=1.9.3" "tqdm>=4.64.1" "opencv-python==4.10.0.84" \
  "fast-histogram>=0.11" "numpy<=1.26.4" "onnx==1.16.1" \
  "onnxoptimizer==0.3.8" "onnxruntime>=1.16.0" "torch==2.2.0"
pip install --no-deps /root/rknn-toolkit2/rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
```

板端 `onnxoptimizer 0.3.8` 在 PyPI 没有现成 aarch64 wheel，需要本机编译一次；板端编译约需数分钟。

生成推荐 FP16 模型（验证集精度与 CPU/ONNX 对齐）：

```bash
cd /opt/glue
/opt/glue/venv-rknn/bin/python scripts/export_rknn.py \
  --onnx outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx \
  --out outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn \
  --dataset calib_src \
  --calib-count 50 \
  --no-quant
```

生成 INT8 对照模型（更快但精度下降）：

```bash
/opt/glue/venv-rknn/bin/python scripts/export_rknn.py \
  --onnx outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx \
  --out outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-int8.rknn \
  --dataset calib_src \
  --calib-count 50
```

### 3.2 x86_64 Linux 转换（可选）

任意可运行 RKNN-Toolkit2 2.3.2 的 x86_64 Linux 也可执行同一脚本；版本应尽量与板端 `librknnrt.so 2.3.2` 一致：

```bash
pip install rknn-toolkit2==2.3.2
python3 scripts/export_rknn.py \
  --onnx outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx \
  --out outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn \
  --dataset outputs/bf2_f491_train_calib_flat \
  --calib-count 50 \
  --no-quant
```

转换前会检查 ONNX 输入必须是静态 `[1,1,320,320]`；校准图由脚本自动生成在 `.rknn` 同级的 `calib/` 目录。当前 INT8 量化日志对第一层卷积有离群值告警，板端验证也确认 INT8 reg 误差超标，因此默认使用 FP16。

## 4. 板端 Rust 构建

### 4.1 板端原生构建（已验证）

板端已通过 rustup 安装 Rust 1.100.1，并配置 rsproxy crates 镜像。增量构建：

```bash
source /root/.cargo/env
cd /opt/glue/host
export CARGO_BUILD_JOBS=4
export CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release -p glue-cli --features rknn
cargo build --release -p glue-agent --features rknn
```

产物：

```text
/opt/glue/host/target/release/glue-cli
/opt/glue/host/target/release/glue-agent
```

### 4.2 x86_64 主机交叉编译（可选）

资料包提供 `gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu.tar.gz` 和
`rk3588-ubuntu22.04-sysroot-v1.0.tar.gz`，也可使用 `host/scripts/build-rk3588.sh` 交叉编译：

```bash
export PATH=/path/to/gcc-arm-10.3/bin:$PATH
LINKER=aarch64-none-linux-gnu-gcc bash host/scripts/build-rk3588.sh
```

## 5. 板端验证与运行

板端目录 `/opt/glue` 已包含：

```text
/opt/glue/
├─ host/                          # Rust 源码
├─ board_val/images/              # 25 张验证集原图
├─ board_val/labels/              # 25 个 ROI JSON
├─ board_val/manifest.csv
├─ board_val/val.txt
├─ calib_src/                     # 74 张训练集原图（取 50 张做 INT8 校准）
├─ configs/experiments/bf2-f491-rknn.yaml
├─ configs/experiments/bf2-f491-rknn-int8.yaml
├─ outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/
└─ outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/
```

每次运行前设置 RKNN 运行库路径：

```bash
export GLUE_RKNN_LIB=/usr/lib/librknnrt.so
cd /opt/glue
```

### 5.1 RKNN 与 ONNX 对拍

```bash
/opt/glue/venv-rknn/bin/python scripts/verify_rknn.py \
  --rknn outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn \
  --onnx outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx \
  --anchors outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/anchors.json \
  --samples board_val/images \
  --limit 10 \
  --score-thr 0.5
```

FP16 实测：10 张验证图 top-IoU `0.9962~0.9991`，最差 reg 误差 `0.03734 < 0.05`，通过。
INT8 实测：最差 reg 误差 `0.65907`，未通过。

### 5.2 验证集评估与完整链路测速

```bash
./host/target/release/glue-cli eval-rpn \
  --config configs/experiments/bf2-f491-rknn.yaml \
  --manifest board_val/manifest.csv \
  --split board_val/val.txt \
  --image-root board_val/images \
  --labels board_val/labels \
  --iters 10 \
  --out outputs/board_eval_rpn_rknn_fp16.json

./host/target/release/glue-cli bench \
  --config configs/experiments/bf2-f491-rknn.yaml \
  --input board_val/images \
  --iters 10
```

单图检测：

```bash
./host/target/release/glue-cli inspect \
  --config configs/experiments/bf2-f491-rknn.yaml \
  --input board_val/images/bf2f491_12636_ok_cam2_071658_i21.jpg \
  --out outputs/board_inspect_rknn_fp16.json
```

未标定时 `width_mm` 为 `null`，只输出像素宽度；接入相机后可用 `--mm-per-px` 或配置文件标定值换算毫米。

### 5.3 相机接入（已打通）

板端已安装 MVS 5.1.1，`lsusb` 可发现海康 `MV-CB016-10UM-S`（USB ID `2bdf:0001`），
GUI 已验证实时预览与按需单帧 RKNN 检测：预览阶段不执行推理，按「检测当前」或空格后
对下一帧推理一次，并显示 ROI、像素宽度、判定与耗时。

当前真实相机配置未启用标准胶路 `route_inspection`，因此真实图片只输出 RPN RoI
和旧量测/判定结果，不输出理论卡尺；BF2-F491 RPN 本身也不输出像素级掩膜。

1. 相机接评估板 `CON14 USB3.1 HOST`，不要接 `CON12 USB3.1 OTG`；
2. 启动脚本使用 `/opt/glue/configs/experiments/bf2-f491-rknn-camera.yaml`；
3. 先运行 `python3 scripts/camera_mvs.py --device 0 --fps 10 --exposure-us 90000 --gain-db 0 --stats` 验证采图；
4. GUI 使用 `/opt/glue/run-glue-app.sh` 启动；命令行连续检测仍可用 `glue-agent --camera`。

## 6. 板端实测结果（2026-12-18）

测试条件：TL3588-EVM，Rust release 构建，25 张 BF2-F491 验证集，`eval-rpn --iters 10`；完整链路 `bench --iters 10` 共 250 帧。数值来自板端输出，未做长时间热稳定测试。

| 方案 | 模型 | 验证集 Top-1 IoU | Top-1 命中率 | locate p50 / p95 | 完整链路 p50 / p95 / 吞吐 |
|---|---|---:|---:|---:|---:|
| PC ONNX Runtime（Python 基线） | `rpn-static.onnx` | 0.8626 | 96% | 2.05 / 2.48 ms | — |
| 板端 CPU（tract） | `rpn-static.onnx` | 0.8625 | 96% | 76.47 / 76.53 ms | 96.06 / 103.69 ms，10.3 fps |
| 板端 RKNN INT8（对照） | `rpn-int8.rknn` | 0.7906 | 88% | 3.50 / 3.63 ms | 23.67 / 30.04 ms，41.7 fps |
| **板端 RKNN FP16（推荐）** | `rpn-fp16.rknn` | **0.8625** | **96%** | **6.55 / 6.69 ms** | **26.00 / 33.39 ms，37.5 fps** |

结论：FP16 相比板端 CPU 将 locate 延迟从 `76.47 ms` 降到 `6.55 ms`（约 11.7 倍），完整链路从 `10.3 fps` 提升到 `37.5 fps`，验证集精度与 CPU/ONNX 保持一致。INT8 只快约 `2.3 ms`/帧，但精度损失明显，不作为默认方案。

## 7. 硬件接入注意事项

- 资料包中的 `CAMERA1/CAMERA2` 是 30pin、4-lane MIPI DCPHY，适合 TL13850/TL13855；
- `CAMERA3-CAMERA6` 是 15pin、2-lane MIPI DPHY，适合 Camera Module V2；OV9281 演示镜像使用 camera3；
- 当前海康 USB3 相机接 `CON14 USB3.1 HOST`，不要接 `CON12 USB3.1 OTG`；
- 插拔 MIPI FFC、Micro SD 和相机前先断电；
- 评估板必须使用 **12V DC**，不要把 24V 直接接上；最终 24V 系统需要隔离降压到 12V；
- 调试串口使用 `CON6 USB TO UART2`，不要直接向核心板 1.8V UART 引脚灌入 5V。

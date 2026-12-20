# 当前进度

> 日期：2026-12-19
> 主线：胶条分割模型 + 旋转扫描矩形 + 边缘中点曲线
> 当前分支新增：脱离 VM 的总体标准胶路 + 动态理论卡尺 + 边缘对原型

## 0. 2026-12-19 BF2-F491 无模板掩膜识别与模型归档

### 0.0 后台数据预设快速切换

- 后台参数页顶部新增“一键切换到 BF2”和“一键切换到自生成样本”；
- BF2 预设加载仓库内 123 张实拍 JPG 和 BF2 `mask.onnx`，继续使用 RPN RoI；
- 新生成三条总体路线共 360 张带掩膜局部图，每张路线 120 张、每张路线正常
  48 张、断胶/过宽/过窄/弯曲各 18 张；80/20 分层划分得到 288 张训练池与
  72 张冻结测试集，训练池内固定 29 张验证集。验证集只用于早停与阈值选择；
- 使用 MobileNetV3-Small U-Net、512×512 原尺度正负图块训练，导出 route
  `mask.onnx`；自生成样本预设同时切换 360 张输入图和 route 模型，并按模型
  元数据使用步距 384 的整图滑窗，不错误复用 BF2 RPN；
- 合成测试集 72 张 Dice `0.9995`、IoU `0.9990`；仅证明合成生成器、训练和
  推理闭环自洽，明确 `acceptance_eligible=false`；
- 输入目录从 BF2/自生成预设切换后会在重启时恢复上次选择；仅当没有有效恢复
  路径时才回落到默认 BF2 目录；

### 0.0.1 生成测试集预设与模型掩膜总体胶路检测

- 后台参数页新增“一键切换到生成测试集”，默认加载
  `outputs/synthetic/glue-route-sample-sets-v2/route-set-01/occasional`
  的 21 张 `frames` 原图，并自动选择
  `route-set-01/template/route_reference.png` 和 route `mask.onnx`；
- 工作台检测请求现在实际携带已选 `TemplatePath`；无模板时仍调用
  `inspect_bf2_mask_frame.py` 只显示像素识别结果，有模板时调用
  `inspect_route_frame.py` 执行理论卡尺、受限位姿、边缘对和缺陷判定；
- `inspect_route_frame.py` 已移除 `masks/glue` 标注图读取。route `mask.onnx`
  的整图滑窗概率图按模型推荐阈值 0.70 二值化后直接送入检测器；
  `labels` 仅提供 `nominal_camera_transform` 和 `s_view_center` 等卡尺初始
  布置元数据，不使用 `expected_result` 生成判定；
- 结果显式记录
  `segmentation_source=route_mask_unet_tiled512_onnx`、
  `mask_generation=model_probability_threshold` 和
  `route_placement_source=labels.nominal_camera_transform`，不再出现
  `dataset_truth_mask`；
- 本机实测 occasional 21 张：正常 15、断胶 2、弯曲 2、过窄 1、过宽 1，
  模型掩膜主类别 21/21 匹配；仍为合成数据链路验证，
  `acceptance_eligible=false`，不能代替真实相机或产线验收。

### 0.0.2 模型权重入库

- 按用户明确要求，将 BF2 掩膜 `mask.onnx`、route 掩膜 `mask.onnx` 与
  `best.pt`、RPN 的动态/静态 ONNX 和 FP16/INT8 RKNN 共 7 个模型文件直接
  纳入 Git；总大小约 42 MB，单文件均低于 GitHub 100 MB 限制；
- 权重保持 `outputs/models/` 原相对路径不变，克隆仓库后前端配置和预设路径
  可直接加载；其余 `outputs/` 生成结果继续忽略；
- 模型 manifest 增补 `tracked_in_git=true`，原有字节数和 SHA-256 追溯信息
  保持不变。合成 route 模型仍不能作为真实产线验收模型。

### 0.1 当前前端接入

- 工作台默认模型改为
  `outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx`，
  RPN 路径拆到 `rpn_locator.model_path`；
- 默认输入改为 BF2-F491 真实数据目录下 123 张原始 JPG；界面移除模板选择，
  启动恢复和检测请求均不再携带总体模板；
- 推理按训练口径执行：RPN RoI → 25% 扩展裁剪 → 512×512 →
  `mask.onnx` → 原图坐标概率还原 → `0.65` 二值化，多个 RoI 取逐像素最大；
- 原图、BF2 识别叠加图和二值胶条掩膜三图进入现有前端；识别链路固定
  `UNKNOWN / MASK_SEGMENTATION_ONLY`，无 RoI 时 `NO_ROI`，不伪造 OK/NG；
- 工控机相机 MVS 内存帧复用同一入口，由标准输入传入像素；模板和路线功能
  的旧脚本保留用于离线对照；
- 2026-12-19 验证：Python 78 项测试通过；WPF Release 0 警告、0 错误且冒烟
  通过；BF2 单张实图跑通并输出原图尺寸二值掩膜。单图前景比例和耗时仅为
  本机运行观测，不是冻结测试集或产线指标。

### 0.2 胶条像素分割模型

- 将用户新训练的 `mask.onnx` 和导出元数据 `mask-model.json` 剪切到 Git
  忽略的 `outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/`，
  规范名称、字节数、SHA-256、输入输出和推荐阈值写入
  `deployment/models/mask/.../manifest.json` 与说明文档；
- ONNX Runtime 实际加载和零输入前向确认输入为
  `image [1,1,512,512] float32`，输出为
  `mask_probability [1,1,512,512] float32`；推荐二值化阈值为 `0.65`；
  这只是一次模型可加载性检查，不是精度或产线验收；
- 模型职责是 BF2 胶条像素分割；现已接入当前前端无模板识别测试链路；
- 源目录只移除本次指定的 `onnx/mask.onnx` 和 `onnx/mask-model.json`；
  同一次训练目录中的 `best.pt`、指标和叠加图未移动或删除。

### 0.3 RPN 权重取回与前端接入

- 从用户提供的迁移文件取回 BF2-F491 RPN 的动态 ONNX、静态 ONNX、FP16 RKNN
  和 INT8 RKNN；四个文件大小与 SHA-256 记录到
  `deployment/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/manifest.json`，
  二进制放在 Git 忽略的 `outputs/models/rpn/.../`；
- Windows 识别前端默认模型改为 `onnx/rpn.onnx`，加载 `[N,1,320,320]` 输入、
  3600 个 anchor、Sigmoid 解码与 CIoU-NMS；RKNN 只保留给 RK3588 板端，
  Windows 后台页会明确拒绝；
- 文件夹样本检测在原有边缘对链路前执行 RPN，把 RoI 框叠加到处理图，并把
  `rpn_locator`、最高置信度、耗时和 `rpn_onnx_loaded` 写入结果；
- 相机内存帧由 WPF 通过标准输入送入 Python，不在检测前写输入图片。当前没有
  可用于实拍帧的胶条像素分割模型，因此 RPN 定位成功时固定返回
  `UNKNOWN / RPN_ROI_ONLY`，只显示 RoI，不伪造 OK/NG；
- 本机对同一张 BF2-F491 实拍图分别运行动态与静态 ONNX，输出同一 RoI，置信度
  约 `0.9084`，CPU 定位耗时约 3～4 ms；该结果仅用于解码与模型路径自洽冒烟，
  不是精度或产线节拍验收；
- 后台参数页新增 RPN 置信度阈值、最小 RoI 边长、NMS 前候选数、最终 RoI 数和
  CIoU-NMS 阈值；本轮收到的文件不包含 `best.pt`；
- 核心边界不变：RPN 输出的是定位框，不是像素掩膜。完整 OK/NG 相机检测仍需
  取得能输出胶条掩膜并在当前前端可加载的模型。

## 1. 2026-12-20 相机电脑控制与工控机触发模式

- 新增 [相机电脑控制与工控机触发方案](camera-control-modes-plan.md)，冻结两种
  互斥输入模式和内存边界；
- WPF 左侧控制台新增“相机控制”页：
  - 电脑控制支持软件触发一帧和 `TriggerMode=Off` 连续取景；
  - 连续取景只刷新原图，不调用检测后端、不累计结果墙/成功率和缺陷统计；
  - 工控机控制固定使用 `Line2 + RisingEdge`，接收线程持续等待，每个上升沿
    产生一帧，并支持手动停止接收；
  - 新增 GPIO1/Line2 数字状态监测：同一个 MVS 进程轮询 `LineStatus`，在
    主界面左下原空图位绘制最近 10 秒 HIGH/LOW 阶梯波形、上升沿/变化次数和
    最后变化时间；该监测可与工控机 `RisingEdge` 外部触发接收同时运行，界面
    明确标注其为相机数字状态，不是 ADC 实测电压；
- 新增 `scripts/camera_mvs_bridge.py`，通过已安装 MVS SDK 枚举和采集 USB3
  Vision 相机，以 `GLUE` 二进制协议输出 Mono8 帧；
- 工控机模式固定配置
  `FrameBurstStart + On + Line2 + RisingEdge + AcquisitionBurstFrameCount=1 +
  TriggerCacheEnable=False`，程序自身不发送软件触发；
- 实物复核发现 `Line2` 已处于 `Input` 时重复写 `LineMode=Input` 会返回
  `MV_E_GC_ACCESS (0x80000106)`；采集桥改为先读取符号值，仅在不是
  `Input` 时写入，并实测已能进入等待外部触发状态；
- 工控机收到的帧直接从内存进入容量为 2 的检测队列，并调用
  `IInspectionBackend.InspectAsync(CameraImage=...)`；队列满时记录丢弃数量；
- 当前 Python 后端仍只支持生成数据集真值掩膜，因此工控机帧会明确显示
  `UNKNOWN / 当前后端不可用`，不会伪造 OK/NG；真实相机分割模型仍属于 R-07；
- Release 构建 0 警告、0 错误，WPF 冒烟、相机控制页窗口截图、GLUE 帧解析、
  参数构造和三种触发配置测试通过；
- 本机软件 SDK 自动定位到
  `D:\VM\MVS\Development\Samples\Python\MvImport`；真实相机复测时发现
  `LineMode` 和 `TriggerDelay` 已满足目标值时重复写入会被固件返回
  `MV_E_GC_ACCESS (0x80000106)`，采集桥现改为先读取、仅在值不符时写入；
- 真实相机已识别到 1 台 `MV-CB016-10UM-S`；现场发现 `LevelHigh` 会把持续
  存在的输入状态当作触发条件，无法实现“一脉冲一帧”，因此前端重新固定为
  `RisingEdge`；真实相机在输入静止时持续等待且没有输出帧。真实 PNP 脉冲的
  上升沿次数、毛刺和单沿单帧仍需现场验收。

### 1.1 工件级连续执行与人工确认

- 本地样本连续执行改为始终从文件夹第 1 张开始，按文件名读到末张后停止，
  删除帧间等待；只有完整跑完后才进入等待人工判断，中途停止不算工件完成；
- 输入控制区把最近一次有效的总体模板和样本文件夹保存到当前用户的
  `%LOCALAPPDATA%\GlueInspect\viewer-input-selections.json`，下次启动自动
  恢复；失效路径不会继续用于检测，并会给出明确状态；
- 新增“人工确认结果”区：
  - “确认通过”清空当前 OK/NG 结果墙、成功率、缺陷统计和本地 NG 历史；
  - “确认不通过”保留矩阵和历史，并调用
    `IIndustrialPcSignalSender.SendWorkpieceFailedAsync`；
  - 工控机发送方式未确定，当前 `ReservedIndustrialPcSignalSender` 明确标记
    `IsConfigured=false`，界面显示接口已调用但未配置实际通道；
- 原“清除历史”按钮改为“清除矩阵与历史”，一次同时清空当前轮次统计和
  `D:\GlueVM\history` 中的 NG 记录；
- WPF 冒烟新增验证：选中第二张后仍从第一张连续执行、顺序覆盖全部图片、
  完整结束后进入确认、通过触发清理、不通过触发接口且不清理。

### 1.2 独立后台参数页

- 主工作台顶部增加“后台参数”按钮，点击后整页切换到独立后台页面；前台检测
  页面不嵌入模型或阈值编辑控件；
- 后台页集中管理分割模型路径和 `route_inspection` 四组参数：卡尺与边缘对
  搜索、受限刚体位姿修正、边缘对候选代价、缺陷判定与 NG 阈值；
- 公开卡尺布置步距、正式/粗搜索卡尺长度系数、候选宽度范围、法向采样步距、
  平移/旋转修正范围、内点门槛，以及过窄、过宽、位置偏移和阶跃 NG 阈值；
- 参数定义与默认值由 `scripts/backend_settings.py --schema` 从
  `configs/default.yaml` 读取，WPF 不复制业务阈值；
- 模型路径默认指向仓库内 BF2-F491 V2 正式模型（后续由 R-14 切换为 RPN
  ONNX）；已保存的非空路径优先恢复，
  未修改模型路径而保存其他参数时继续保留上次使用的模型；
- 修改结果原子保存到当前用户的
  `%LOCALAPPDATA%\GlueInspect\backend-settings.json`，随后每次 Python 检测
  请求通过 `--settings-json` 传入；Python 再次校验范围并合并到实际量测配置；
- 模型路径字段会持久化和传递，但当前数据集真值掩膜后端不加载模型，结果显式
  标记 `dataset_truth_mask_used_model_not_loaded`，不伪造模型推理已经完成；
- Python 参数定义、覆盖合并、越界拒绝和 CLI 应用测试通过；WPF 冒烟验证入口
  切页、保存、重启恢复、无效模型路径拒绝；Release 构建 0 警告、0 错误，
  主页面和后台页面窗口截图通过。

## 2. 2026-12-20 三套三档样本与本地模板选择

- 新增 `route_sample_sets` 编排配置与生成入口，生成三套不同总体路线：
  单波平稳、双波反向漂移和多波上升；
- 每套工程都包含一条独立总体模板、同一 `route_id` 的
  `clean/occasional/severe` 三个自包含数据集；
- 每档 21 张，局部拍摄中心均匀覆盖约 10%～90% 的总体弧长位置：

```text
clean:      21 张正常（0 缺陷）
occasional: 21 张（6 缺陷 + 15 正常）
severe:     21 张（15 缺陷 + 6 正常）
```

- 三套共 189 张局部图；断胶、过宽、过窄和较缓局部弯曲交错分布；
- 全部 189 张以真值掩膜执行自研边缘对主判定，主类别 189/189 匹配：
  正常 OK，断胶 BROKEN，过宽 TOO_WIDE，过窄 TOO_NARROW，弯曲 BENT；
- 上述结果是合成数据上的算法/样本自洽验证，`acceptance_eligible=false`；
  没有运行脱离 VM 的现有分割模型，也没有真实产线指标；
- 工作台新增“选择总体模板”和“选择样本文件夹”两个独立入口；模板路径传给
  Python 后端，并由 `route_id` 校验拒绝跨工程混用；
- 默认工作台切换为本地模板/文件夹/自研后端模式，启动时不再监听
  `127.0.0.1:5001`；旧内存帧接收和 TCP 源码仅作为兼容代码保留；
- Python 60 项测试通过；WPF Release 0 警告、0 错误，冒烟测试和窗口截图通过。

## 3. 2026-12-19 自研总体胶路边缘对原型

- 从 `main` 新建并推送 `feat/route-edge-pair-inspection`；
- 新增 `glue-route-local-v1` 合成数据生成器：默认一条 3600 x 1800 总体标准
  胶路和 30 张 1440 x 1080 局部拍摄图；
- 五类场景为正常、断胶、过宽、过窄和局部弯曲，各 6 张；同时输出 Mono8
  图像、真值胶条掩膜、理论路线、相机变换、缺陷区间、叠加图和规范标签；
- 新增理论胶路、卡尺、亚像素剖面边缘对、连续性约束和逐卡尺结果；
- 实现受限二维刚体残余位姿修正，允许小范围平移和旋转，不允许尺度或非刚性
  变形；局部弯曲作为离群点保留，不用其拉走标准卡尺；
- 新增 `GlueSegmenter` 接口的单帧 `RouteInspector` 和结果可视化；
- WPF 工作台增加左侧输入控制台：可打开文件夹并列出缩略图、单击送入自研
  Python 后端、启动/停止连续输入；当前后端仅支持生成数据集的同 ID 真值掩膜；
- 本地控制帧把原图、检测叠加图和由理论路线/当前拍摄段/缺陷区间生成的总体
  胶路质量图一起提交前端，NG 历史可保存第三张总图；纯 GIFR v1 VM 帧仍明确
  显示没有总体图；
- 检测叠加图改为直接显示送入边缘对检测器的后处理二值掩膜，背景为 `0`、
  胶条为 `255`，卡尺和量测证据叠加在其上；
- 已定义 `IInspectionBackend` 和 `ICameraImageSource`，相机 SDK 未配置时显式
  拒绝采集，不显示虚假在线状态；
- 默认 30 张合成图使用真值掩膜运行，主判定 30/30 匹配：

```text
normal: 6/6 OK
break:  6/6 BROKEN
wide:   6/6 TOO_WIDE
narrow: 6/6 TOO_NARROW
bend:   6/6 BENT
```

- 当前位姿基准来自胶条掩膜自身，只能声明受限配准后的局部形状残差；
  `absolute_route_deviation_px` 明确为空，不得把它写成绝对轨迹偏差；
- 以上为真值掩膜合成验证，`acceptance_eligible=false`。尚未运行脱离 VM 的
  现有分割模型，也没有真实相机、毫米标定或产线指标。

方案与实现分别见：

- [总体方案](route-edge-pair-inspection-plan.md)
- [实现与使用](route-edge-pair-inspection.md)

## 4. 2026-12-14 前端生产界面布局原型

- 按老师指导工作单重排 VM 结果查看器：左侧为两行两列，左上原图、右上处理
  图、左下暂时空置、右下总体胶路图槽位；
- 右上增加本轮 OK/NG 结果墙，绿色 OK、红色 NG，按行从左到右排列并自动换行；
- 右下增加单帧成功率、OK/NG/未知累计、缺陷类型次数、当前缺陷和现有 NG 历史
  缺陷列表；
- `UNKNOWN` 计入成功率分母且显示为未知，未被静默丢弃；缺少缺陷类型明细时
  单列“类型未提供”；
- 结果墙与统计从查看器本次启动起累计，尚未按工件轮次清零；
- 当前 GIFR v1 不包含总体胶路图，右下槽位明确显示等待数据源，不使用原图或
  处理图代替；
- 前端 Release 构建为 0 警告、0 错误；冒烟测试新增统计逻辑，并实际启动 WPF
  窗口生成截图，覆盖运行期绑定和布局；
- 上述验证只证明界面原型与源码链路，不代表真实 VM 连续运行、工控机轮次
  联调或产线验收完成。

## 5. 2026-12-14 相机文档与触发基线

- 将相机 `MV-CB016-10UM/UC` 和镜头 `MVL-HF0628-05S` 原始 PDF 按用途命名，
  保存到本地忽略目录 `references/source/`，并把文件和用途登记到参考资料；
- 当前枚举设备为 `MV-CB016-10UM-S`、序列号 `DB2638436`，USB 相机在线；
- 相机文档确认 2 路双向、非隔离 IO 为 Line2 和 Line5；SDK 实测两路当前均为
  Input，可选触发方式包含上升沿、下降沿、高电平、低电平、任意边沿；
- SDK 实测 `TriggerMode=Off` 时开始取流即连续产帧；`TriggerMode=On` +
  Software 时开始取流只等待，每次 `TriggerSoftware` 恰产生 1 帧；
- Line2/Line5 无外部信号时均不产帧；物理脉冲与相机的实际帧数仍需接线后
  验收，不能用软件触发测试代替；
- 测试结束后已恢复原来的 `TriggerMode=Off`、
  `TriggerSource=Software`、`TriggerSelector=FrameBurstStart`。

核对依据和待实测项见
[海康相机、镜头与触发核对](../hardware/hikrobot-camera-lens-and-trigger-notes.md)。

## 6. 2026-12-13 资产整理与前端增强

- 用户确认 BF2-F491 V2 Nvidia 分割模型为当前实际可用模型；
- 将当前 `beifen-memory.sol` 整理为内部名和文件名均为
  `glue_bf2f491_inspection_v2.sol` 的正式方案；
- 保留原始方案副本，并记录正式方案在 VisionMaster 中再次保存后的当前哈希；
  正式方案包含 144 个条目、120 个模块附件，当前保存时间为 15:15:32；
- 将源数据 `D:\VMProjects\base\base\1` 完整复制到
  `bf2-f491-real-v2-20261208`，681 个文件复制后 SHA-256 全部一致；
- 将仓库根目录的 250 张分类照片和 52 MB 原始压缩包移入 V2 本地资产区，
  分类照片按 `OK=125 / NG=2 / 未分类=123` 生成独立清单；
- 数据集 `dataset.json` 记录 123 张图像，划分为 `97 / 26 / 0`；
- 生成 681 行数据清单，记录相对路径、字节数和 SHA-256；
- V2 模型、数据集和原始方案副本作为本地二进制资产保存，方案、说明和清单
  进入 Git；
- VM 结果查看器新增“双图同步”开关，开启时缩放、拖动和平移同步，关闭后
  两边独立；同步策略冒烟测试和窗口 UI 开关验证通过；
- 当前仍没有独立冻结测试集，资产归档不代表 S1-S4、Q1-Q6 或产线节拍已验收。

资产入口见
[BF2-F491 V2 资产包](../../deployment/visionmaster/glue_bf2f491_inspection_v2/README.md)。

## 7. 2026-11-27 历史基线

- 将 RPN、YOLO 反光检测、小波/Otsu 主链路、面积/骨架平均宽度、旧五类合成
  演示整体移入 `archive/legacy-paper-algorithm/`；
- 将 BOM、采购、相机选型、导师汇报和产品路线 Markdown 移入
  `archive/non-mainline-docs/`；
- 新建 `GlueSegmenter` 分割模型接口；
- 单帧流水线改为“模型分割 -> 二值后处理 -> 扫描矩形量测”；
- 扫描窗新增横向搜索宽度，默认至少为实测胶宽的 3 倍；
- 判定逻辑只保留断胶、过窄、过宽、宽窄不一致和弯曲；
- 移除了反光复判、RoI 数量断胶等旧主线分支；
- 新增合成掩膜驱动的主线冒烟脚本；
- 新增 VisionMaster 4.4 纯 VM 拖拽端到端 SOP，明确模块顺序、数据订阅、
  卡尺轨迹建模、判定条件和预览结果；
- 新增 M06 同轨迹验证集生成器，生成 100 张固定胶路配对样本；
- 归档 VisionMaster 4.4 首轮方案、VM 440 CPU 分割模型和配套 M06 数据；
- 首轮方案完成正式命名：`glue_m06_inspection_v1.sol`；
- 用户人工运行观察到方案可识别断胶、过宽、过窄和气泡；
- 完成独立 VM 结果查看前端：TCP 接收 OK/NG，按时间绑定原图和卡尺图，
  保存历史并支持回看与确认式清理；
- 新增 VM 内存图像帧发送端：C# 脚本将原图、卡尺图、判定和缺陷信息组为
  单个 TCP 二进制帧，配置在首次执行时读取；已通过 VM 4.4 脚本 API 静态
  编译和帧字段冒烟测试；
- 新增查看器内存帧接收：按 GIFR v1 从 TCP 流拆帧，Mono8/RGB24 原始像素
  直接生成 WPF 位图；OK 帧零图片写入，NG 帧原子保存双图和 `record.json`；
- 按用户确认替换为正确完整的 M06 方案：清理同目录旧方案和副本，仅保留正式
  `glue_m06_inspection_v1.sol`；同步改写内部方案名，并确认来源与正式文件均为
  124 个条目、100 张模块附件，逐条目比较仅 `VmServer.xml` 发生变化；
- 查看器加入缺陷类型中文显示、纯名称显示、NG 历史中文缺陷摘要和一键启动脚本；
- 保留单相机标定和像素到毫米换算能力；
- 保留 VisionTrain `background/glue` 数据生成与导出能力。

## 8. 当前可运行范围

当前主线单元测试为 48 项，全部通过。

可以运行：

```text
预计算胶条掩膜
  -> 二值化/形态学
  -> 旋转扫描矩形
  -> 左右边缘点
  -> 中点曲线
  -> 胶宽/断胶/弯曲判定
```

也可以在 VisionMaster 4.4 中打开首轮方案，加载 VM 440 CPU 分割模型，并按
M06 同轨迹数据检查分割、边缘对和缺陷输出。

旧结果输出和展示链路已跑通：

```text
VisionMaster 输出原图、卡尺图
  + TCP 发送 yyyyMMddHHmmssfff|OK/NG
  -> 独立 VM 结果查看器
  -> 时间绑定、实时显示、历史保存和回看
```

前端完成的是通信与数据管理冒烟验证，不改变检测算法指标口径。

正式 `.sol` 已包含 VM 内存帧发送端、图形输出和 TCP 接线，查看器源码也已
实现二进制接收、内存显示和 NG-only 落盘。尚未完成从正式方案连续发送、
同帧图片与判定一致性、断线重连和实际节拍验证。因此当前不能把该链路标记为
产线验收完成。

当前仍不能声明已经完成：

- M06 100 张图的逐类命中数、漏报数和正常误报率；
- 独立气泡测试集的检出率和误报率；
- 真实相机胶宽误差；
- 真实产线断胶、宽窄不一致和弯曲检出率；
- 端到端帧率和部署验收。
- 查看器在真实产线节拍下的长时间运行、异常断电和磁盘占满测试。

## 9. 当前产物

| 产物 | 位置 | 状态 |
|---|---|---|
| 分割接口与后处理 | `algo/segmentation.py` | 已完成 |
| 连通域和骨架工具 | `algo/maskops.py` | 已完成 |
| 旋转扫描量测 | `algo/scanline.py` | 已完成，合成验证 |
| 主线流水线 | `algo/pipeline.py` | 已完成；VM 模型适配器待接入 |
| 判定规则 | `algo/decide.py` | 已完成，合成验证 |
| 可视化 | `algo/visualize.py` | 已完成 |
| VisionTrain v5 数据 | `outputs/synthetic/visiontrain-glue-binary-v5/` | 已生成，非验收数据 |
| M06 同轨迹验证集 | `outputs/m06-validation/glue-m06-matched-v1-100/` | 已生成，非验收数据 |
| M06 首轮 VM 部署包 | `deployment/visionmaster/glue_m06_inspection_v1/` | 已归档，首轮人工运行 |
| BF2-F491 V2 资产包 | `deployment/visionmaster/glue_bf2f491_inspection_v2/` | 方案、模型、数据和清单已归档；无冻结测试指标 |
| VM 内存帧发送脚本 | `deployment/visionmaster/glue_m06_inspection_v1/scripts/VmFrameSender.cs` | 静态编译和协议冒烟通过；已接入正式 `.sol` |
| VM 结果查看前端 | `deployment/vm-viewer/` | 已完成；通信、时间绑定、历史与清理冒烟通过 |
| 查看器内存帧接收 | `deployment/vm-viewer/src/GlueInspect.VmViewer/` | 已实现；TCP 分包、像素转换、中文缺陷和 NG-only 保存冒烟通过 |
| 旧实现归档 | `archive/legacy-paper-algorithm/` | 已完成 |

## 10. 下一步

1. 用 M06 同轨迹验证集记录正常、断胶、过窄、过宽和弯曲的逐类结果；
2. 单独建立气泡冻结测试集，确认气泡判定口径、漏报和误报；
3. 在 VisionMaster 中固定并记录当前模型的类别映射、阈值和后处理参数；
4. 用长旋转 ROI 的多卡尺验证左右边缘、宽度和中心点；
5. 用 `边缘对模型缺陷检测` 建立纯 VM 曲线胶路主线；
6. 在 VM 条件检测和逻辑模块中完成断胶、宽窄、宽度稳定和轨迹偏移判定；
7. 用真实相机图像和标定结果验证分割掩膜、宽度和缺陷判定；
8. 保留 Python 扫描矩形实现作为离线对照和复杂胶路后备；
9. 纯 VM 闭环稳定后再评估外部部署适配器和性能优化。
10. 用真实 VM 连续运行查看器，记录通信断开、图片缺帧、磁盘清理和长时运行表现。
11. 用真实 VM 连续运行内存帧链路，核对同帧图片与判定、断线重连、缺帧和性能。

# 总体胶路三套三档合成样本集

> 状态：生成器、目录选择接口、模板校验和本地输入模式已实现
> 版本：`glue-route-sample-sets-v2`
> 边界：全部为非验收合成数据，`acceptance_eligible=false`

## 1. 目的

这套数据用于验证脱离 VisionMaster 后的完整软件流程：

```text
选择总体模板图片
  + 选择某套工程的某档样本文件夹
  -> 单击或连续输入局部拍摄图
  -> route 掩膜 ONNX 输出概率图并按阈值二值化
  -> 理论轨迹卡尺与边缘对
  -> 原图、二值检测叠加图、总体胶路质量图
```

它解决三个开发问题：

1. 不同总体胶路应使用各自的标准模板，不能拿一条路线套所有工件；
2. 同一路线下可以切换全部正常、少量缺陷和较多缺陷三档输入；
3. 拍摄图要覆盖总体胶路的不同弧长百分比，而不只集中在一个位置。

## 2. 三套总体路线

每套工程使用不同 `route_id` 和独立总体模板：

| 样本集 | 路线特征 | 模板 |
|---|---|---|
| `route-set-01` | 单波、平稳、中等宽度 | `template/route_reference.png` |
| `route-set-02` | 双波、反向漂移、较窄宽度 | `template/route_reference.png` |
| `route-set-03` | 多波、上升漂移、较宽宽度 | `template/route_reference.png` |

每套模板目录还包含：

- `route_reference_mask.png`：完整正常胶路的二值掩膜；
- `route_overlay.png`：理论与掩膜对照；
- `route.json`：模板对应的完整标准路线和唯一 `route_id`。

三档局部数据集中的 `route.json` 和 `global/route_reference.png` 必须与所属
工程模板完全一致；生成器用 SHA-256 核对，不一致时拒绝完成生成。

## 3. 三档组成

每个档位为独立自包含数据集，共 21 张 1440 × 1080 局部图：

| 档位 | 正常 | 缺陷 | 缺陷组成 |
|---|---:|---:|---|
| `clean` | 21 | 0 | 无 |
| `occasional` | 15 | 6 | 断胶 2、过宽 1、过窄 1、弯曲 2 |
| `severe` | 6 | 15 | 断胶 4、过宽 4、过窄 4、弯曲 3 |

三套合计：

```text
3 套模板
3 套 × 3 档 × 21 张 = 189 张局部图
189 张真值掩膜、标签、叠加图
```

显式 `scenario_sequence` 使正常和缺陷沿路线交错出现；局部拍摄中心按全局
样本顺序从约 10% 到约 90% 均匀分布。配置仍保留 6%～94% 的相机名义范围，
内部均匀中心点用于避免把第一张和最后一张直接贴在范围边界上。

## 4. 输出结构

生成目录位于被 Git 忽略的 `outputs/synthetic/`：

```text
glue-route-sample-sets-v2/
├── manifest.csv                 # 三套三档的总索引
├── summary.json                 # 模板摘要、档位统计和哈希
├── README.md
├── route-set-01/
│   ├── template/                # 界面选择的总体模板
│   ├── clean/                   # 自包含样本文件夹
│   ├── occasional/
│   └── severe/
├── route-set-02/
└── route-set-03/
```

每个档位内部保持单数据集协议：

```text
clean/
├── frames/                      # 局部 Mono8 PNG
├── masks/glue/                  # 同 ID 二值真值掩膜
├── overlays/
├── labels/                      # s、相机变换、缺陷区间和期望结果
├── global/                      # 本档使用的同模板参考图
├── route.json
├── manifest.csv
└── dataset.json
```

## 5. 软件选择与校验

工作台左侧提供两个独立按钮：

1. “选择总体模板”：选择某套工程的
   `template/route_reference.png`；
2. “选择样本文件夹”：选择同一套工程下的
   `clean`、`occasional` 或 `severe`。

单击列表中的局部图时，检测请求同时携带：

```text
ImagePath      局部拍摄图
TemplatePath   总体模板图
```

Python 后端执行以下校验：

- 模板附近必须存在配套 `route.json`；
- 模板 `route_id` 必须等于样本 `route.json.route_id`；
- 样本标签的 `route_id` 必须等于样本 `route.json.route_id`；
- 模板图尺寸必须能容纳路线坐标。

任一条件不满足立即失败，不静默换成数据集内置模板，也不允许跨工程检测。
未选择外部模板时，单数据集入口仍可使用该档自带的
`global/route_reference.png`，便于命令行冒烟。

## 6. 生成与配置

入口：

```powershell
py -3 scripts/generate_route_sample_sets.py `
  --out outputs/synthetic/glue-route-sample-sets-v2
```

核心配置在 `configs/default.yaml`：

```text
route_sample_sets.version
route_sample_sets.seed
route_sample_sets.tier_order
route_sample_sets.dataset_overrides
route_sample_sets.tiers.<tier>.scenario_sequence
route_sample_sets.sets[].sample_set_id
route_sample_sets.sets[].route_id
route_sample_sets.sets[].seed
route_sample_sets.sets[].dataset_overrides
```

`route_local_dataset` 仍提供基础路线、图像、相机、场景、胶条外观和缺陷参数；
`route_sample_sets` 在其上分层覆盖。业务生成参数均在 YAML 中，不在代码中
写死。

## 7. 当前验证

在 v2 输出上运行九次真值掩膜自研边缘对评测：

```text
主类别匹配：189 / 189
clean：      63 / 63 OK
occasional：63 / 63 匹配
severe：    63 / 63 匹配
```

该 189/189 验证把逐图真值掩膜注入 `MaskSegmenter`，检查卡尺、边缘对、
受限位姿和缺陷判定是否与生成场景一致。另一条工作台链路使用
route `mask.onnx` 的模型输出掩膜，对 `route-set-01/occasional` 21 张执行
检测：正常 15、断胶 2、弯曲 2、过窄 1、过宽 1，主类别 21/21 匹配；
结果来源为 `route_mask_unet_tiled512_onnx`，不读取 `masks/glue` 标注掩膜。
这些验证都不覆盖：

- 真实相机图像上的模型分割、尺寸和缺陷准确率；
- 产线节拍、重复性或误报率。

因此只能用于界面演示、样本切换和算法链路冒烟，不能写成真实指标。

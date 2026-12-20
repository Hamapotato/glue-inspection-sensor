"""后台可调参数的结构定义、校验和配置合并。

默认值始终来自 ``configs/default.yaml``。本模块只保存界面所需的专业中文名、
单位和输入范围，不复制一套业务默认值，避免界面与算法配置基线漂移。
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .config import REPO_ROOT, Config


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ParameterDefinition:
    """一个后台数值参数的中文展示信息与输入约束。"""

    key: str
    label: str
    unit: str
    description: str
    minimum: float
    maximum: float
    step: float
    decimal_places: int


@dataclass(frozen=True)
class GroupDefinition:
    """后台参数页中的一个专业参数分组。"""

    group_id: str
    title: str
    description: str
    parameters: tuple[ParameterDefinition, ...]


GROUP_DEFINITIONS: tuple[GroupDefinition, ...] = (
    GroupDefinition(
        "rpn_locator",
        "RPN 胶条定位",
        (
            "控制 320×320 胶条 RoI 定位模型的候选框筛选。"
            "定位框用于限定识别区域，不替代像素级胶条分割掩膜。"
        ),
        (
            ParameterDefinition(
                "rpn_locator.score_threshold",
                "RoI 置信度阈值",
                "比例",
                "RPN 分类分数低于该值的候选胶条框不参与后续筛选。",
                0.01,
                0.99,
                0.01,
                3,
            ),
            ParameterDefinition(
                "rpn_locator.min_size_px",
                "RoI 最小边长",
                "px",
                "候选框解码后的宽或高小于该值时被剔除。",
                1.0,
                320.0,
                1.0,
                2,
            ),
            ParameterDefinition(
                "rpn_locator.pre_nms_top_k",
                "NMS 前最大候选数",
                "个",
                "按置信度保留并送入非极大值抑制的候选框数量上限。",
                1.0,
                3600.0,
                1.0,
                0,
            ),
            ParameterDefinition(
                "rpn_locator.max_rois",
                "最终最大 RoI 数",
                "个",
                "完成 NMS 后允许返回并交给识别链路的胶条 RoI 数量上限。",
                1.0,
                100.0,
                1.0,
                0,
            ),
            ParameterDefinition(
                "rpn_locator.nms_iou_threshold",
                "RoI 重叠抑制阈值",
                "比例",
                "两个候选框的 CIoU 相似度超过该值时保留高分框并抑制低分框。",
                0.01,
                0.99,
                0.01,
                3,
            ),
        ),
    ),
    GroupDefinition(
        "geometry",
        "卡尺与边缘对搜索",
        "控制理论轨迹卡尺的布置密度、长度以及左右边缘对的候选搜索范围。",
        (
            ParameterDefinition(
                "route_inspection.geometry.mask_foreground_threshold",
                "掩膜前景判定阈值",
                "比例",
                "分割掩膜归一化值达到该阈值时视为胶条前景。",
                0.01,
                0.99,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.geometry.step_px",
                "卡尺布置步距",
                "px",
                "相邻理论卡尺中心沿标准胶路的弧长间距。",
                1.0,
                500.0,
                1.0,
                2,
            ),
            ParameterDefinition(
                "route_inspection.geometry.image_edge_margin_px",
                "图像边缘安全边距",
                "px",
                "卡尺中心距图像边界小于该值时，不参与有效量测。",
                0.0,
                1000.0,
                1.0,
                2,
            ),
            ParameterDefinition(
                "route_inspection.geometry.caliper_length_factor",
                "正式卡尺长度系数",
                "× 标准胶宽",
                "最终量测卡尺长度等于标准胶宽乘以该系数。",
                0.5,
                20.0,
                0.1,
                3,
            ),
            ParameterDefinition(
                "route_inspection.geometry.coarse_length_factor",
                "位姿搜索卡尺长度系数",
                "× 标准胶宽",
                "受限位姿搜索阶段使用的粗卡尺长度系数。",
                0.5,
                20.0,
                0.1,
                3,
            ),
            ParameterDefinition(
                "route_inspection.geometry.ray_step_px",
                "法向采样步距",
                "px",
                "沿卡尺法向剖面进行双线性采样的相邻点间距。",
                0.05,
                20.0,
                0.05,
                3,
            ),
            ParameterDefinition(
                "route_inspection.geometry.min_pair_ratio",
                "候选边缘对最小宽度比",
                "× 标准胶宽",
                "候选左右边缘对宽度相对标准胶宽的最小允许比例。",
                0.01,
                5.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.geometry.max_pair_ratio",
                "候选边缘对最大宽度比",
                "× 标准胶宽",
                "候选左右边缘对宽度相对标准胶宽的最大允许比例。",
                0.01,
                20.0,
                0.01,
                3,
            ),
        ),
    ),
    GroupDefinition(
        "pose",
        "受限刚体位姿修正",
        "只允许平移和旋转的小范围修正，不允许尺度缩放或非刚性拉伸。",
        (
            ParameterDefinition(
                "route_inspection.pose.max_translation_px",
                "最大平移修正量",
                "px",
                "平移修正向量的长度上限。",
                0.0,
                5000.0,
                1.0,
                2,
            ),
            ParameterDefinition(
                "route_inspection.pose.max_rotation_deg",
                "最大旋转修正角",
                "°",
                "单帧受约束二维刚体配准允许的最大旋转角度。",
                0.0,
                30.0,
                0.1,
                2,
            ),
            ParameterDefinition(
                "route_inspection.pose.robust_cutoff_px",
                "鲁棒残差截断阈值",
                "px",
                "稳健迭代最小二乘中用于降低离群点影响的残差尺度。",
                0.1,
                500.0,
                0.5,
                2,
            ),
            ParameterDefinition(
                "route_inspection.pose.inlier_threshold_px",
                "位姿内点残差阈值",
                "px",
                "卡尺中心残差不超过该值时计为位姿内点。",
                0.1,
                500.0,
                0.5,
                2,
            ),
            ParameterDefinition(
                "route_inspection.pose.min_pair_distance_px",
                "最小位姿配对间距",
                "px",
                "生成两点刚体假设时，两个卡尺中心之间的最小距离。",
                0.0,
                2000.0,
                1.0,
                2,
            ),
            ParameterDefinition(
                "route_inspection.pose.min_inlier_ratio",
                "最小位姿内点比例",
                "比例",
                "达到该比例才接受受限位姿结果，否则返回定位无效。",
                0.01,
                1.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.pose.min_samples",
                "最小位姿拟合样本数",
                "个",
                "执行稳健位姿拟合所需的最少有效边缘对数量。",
                3.0,
                1000.0,
                1.0,
                0,
            ),
            ParameterDefinition(
                "route_inspection.pose.iterations",
                "稳健迭代次数",
                "次",
                "快速路径稳健迭代最小二乘的最大迭代次数。",
                1.0,
                100.0,
                1.0,
                0,
            ),
            ParameterDefinition(
                "route_inspection.pose.max_pair_hypotheses",
                "最大位姿假设数",
                "个",
                "离群点较多时，两点刚体假设搜索的最大数量。",
                1.0,
                10000.0,
                1.0,
                0,
            ),
        ),
    ),
    GroupDefinition(
        "measure",
        "边缘对候选代价",
        "控制候选边缘对在中点偏差、宽度偏差、连续性和边缘强度之间的相对权重。",
        (
            ParameterDefinition(
                "route_inspection.measure.continuity_weight",
                "配对连续性代价权重",
                "权重",
                "相邻卡尺所选边缘对发生跳变时增加的代价。",
                0.0,
                10.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.measure.midpoint_cost_weight",
                "边缘对中点偏差代价权重",
                "权重",
                "候选边缘对中点偏离理论卡尺中心时的代价。",
                0.0,
                10.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.measure.width_cost_weight",
                "边缘对宽度偏差代价权重",
                "权重",
                "候选边缘对宽度偏离标准胶宽时的代价。",
                0.0,
                10.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.measure.strength_cost_weight",
                "边缘强度增益权重",
                "权重",
                "剖面边缘变化越强，候选边缘对总代价按该权重降低。",
                0.0,
                10.0,
                0.01,
                3,
            ),
        ),
    ),
    GroupDefinition(
        "decide",
        "缺陷判定与 NG 阈值",
        "以下阈值决定连续超限后何时输出 TOO_WIDE、TOO_NARROW、BENT、STEP 或测量无效。",
        (
            ParameterDefinition(
                "route_inspection.decide.width_low_ratio",
                "过窄判定下限比",
                "× 标准胶宽",
                "局部宽度比低于该值并达到最小连续缺陷数时判为过窄 NG。",
                0.01,
                0.99,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.decide.width_high_ratio",
                "过宽判定上限比",
                "× 标准胶宽",
                "局部宽度比高于该值并达到最小连续缺陷数时判为过宽 NG。",
                1.01,
                10.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.decide.position_alarm_width_factor",
                "位置偏移 NG 阈值系数",
                "× 标准胶宽",
                "局部中点偏移超过标准胶宽乘以该系数并连续超限时判为位置偏移 NG。",
                0.01,
                10.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.decide.step_alarm_width_factor",
                "相邻卡尺阶跃 NG 阈值系数",
                "× 标准胶宽",
                "相邻卡尺中点跳变超过标准胶宽乘以该系数时计为阶跃超限。",
                0.01,
                10.0,
                0.01,
                3,
            ),
            ParameterDefinition(
                "route_inspection.decide.min_defect_samples",
                "最小连续缺陷卡尺数",
                "个",
                "过宽、过窄、断胶或位置偏移至少连续出现的卡尺数量。",
                1.0,
                10000.0,
                1.0,
                0,
            ),
            ParameterDefinition(
                "route_inspection.decide.min_step_transitions",
                "最小连续阶跃次数",
                "次",
                "阶跃超限至少连续出现的次数，达到后才输出 STEP。",
                1.0,
                1000.0,
                1.0,
                0,
            ),
            ParameterDefinition(
                "route_inspection.decide.min_valid_ratio",
                "最小有效边缘对比例",
                "比例",
                "有效边缘对比例低于该值时返回测量无效，不生成 OK 判定。",
                0.01,
                1.0,
                0.01,
                3,
            ),
        ),
    ),
)


_PARAMETER_BY_KEY = {
    parameter.key: parameter
    for group in GROUP_DEFINITIONS
    for parameter in group.parameters
}


def resolve_model_path(value: str | Path) -> Path:
    """解析模型路径；相对路径统一以仓库根目录为基准。"""

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _lookup(config: Mapping[str, Any], dotted_key: str) -> Any:
    """按点号路径读取配置值。"""

    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(f"配置缺少字段：{dotted_key}")
        current = current[part]
    return current


def _set_dotted(config: Config, dotted_key: str, value: Any) -> None:
    """按点号路径更新配置，保持原始嵌套结构。"""

    parts = dotted_key.split(".")
    current: dict[str, Any] = config
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            raise KeyError(f"配置路径不是对象：{dotted_key}")
        current = child
    current[parts[-1]] = value


def build_settings_schema(config: Mapping[str, Any]) -> dict[str, Any]:
    """从配置基线生成后台参数页所需的字段、默认值和输入范围。"""

    groups: list[dict[str, Any]] = []
    for group in GROUP_DEFINITIONS:
        parameters: list[dict[str, Any]] = []
        for parameter in group.parameters:
            default_value = _lookup(config, parameter.key)
            if isinstance(default_value, bool) or not isinstance(
                default_value,
                (int, float),
            ):
                raise TypeError(
                    f"参数默认值不是数值：{parameter.key}={default_value!r}"
                )
            parameters.append(
                {
                    "key": parameter.key,
                    "label": parameter.label,
                    "unit": parameter.unit,
                    "description": parameter.description,
                    "default_value": float(default_value),
                    "minimum": parameter.minimum,
                    "maximum": parameter.maximum,
                    "step": parameter.step,
                    "decimal_places": parameter.decimal_places,
                }
            )
        groups.append(
            {
                "id": group.group_id,
                "title": group.title,
                "description": group.description,
                "parameters": parameters,
            }
        )

    configured_model_path = _lookup(config, "segmentation.model_path")
    default_model_path = (
        str(resolve_model_path(str(configured_model_path).strip()))
        if configured_model_path is not None
        and str(configured_model_path).strip()
        else ""
    )
    pose_enabled = _lookup(config, "route_inspection.pose.enabled")
    if not isinstance(pose_enabled, bool):
        raise TypeError(
            "route_inspection.pose.enabled 必须是布尔值："
            f"{pose_enabled!r}"
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "model_path": {
            "key": "segmentation.model_path",
            "label": "BF2 胶条像素分割模型（ONNX）文件路径",
            "description": (
                "Windows 识别前端加载 BF2 胶条像素分割 ONNX 模型；"
                "RPN 定位模型由配置中的 rpn_locator.model_path 单独提供，"
                "仅用于裁剪胶条 RoI。"
                "RKNN 文件仅用于 RK3588 板端，不能由当前 Windows 进程加载。"
                "未修改时保留默认或上次使用的路径。"
            ),
            "default_value": default_model_path,
        },
        "pose_correction": {
            "key": "route_inspection.pose.enabled",
            "label": "启用受限刚体位姿修正",
            "description": "启用后允许在机械范围内修正平移和旋转；关闭时仅按名义投影量测。",
            "default_value": pose_enabled,
        },
        "groups": groups,
    }


def _require_number(key: str, value: Any) -> float:
    """验证后台数值类型、有限性和输入范围。"""

    definition = _PARAMETER_BY_KEY[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"参数“{definition.label}”必须是数值")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"参数“{definition.label}”必须是有限数值")
    if definition.decimal_places == 0 and not number.is_integer():
        raise ValueError(f"参数“{definition.label}”必须是整数")
    if number < definition.minimum or number > definition.maximum:
        raise ValueError(
            f"参数“{definition.label}”超出允许范围 "
            f"[{definition.minimum:g}, {definition.maximum:g}]：{number:g}"
        )
    return number


def apply_settings_document(
    config: Config,
    document: Mapping[str, Any],
) -> Config:
    """把后台页保存的配置文档合并到默认配置并执行范围校验。"""

    if not isinstance(document, Mapping):
        raise ValueError("后台参数文件根节点必须是对象")
    version = document.get("schema_version", SCHEMA_VERSION)
    if isinstance(version, bool):
        raise ValueError("后台参数文件 schema_version 非法")
    try:
        parsed_version = int(version)
    except (TypeError, ValueError) as exc:
        raise ValueError("后台参数文件 schema_version 非法") from exc
    if parsed_version != SCHEMA_VERSION:
        raise ValueError(
            f"不支持的后台参数版本 {parsed_version}；"
            f"当前版本为 {SCHEMA_VERSION}"
        )

    updated = Config(copy.deepcopy(dict(config)))

    if "model_path" in document:
        raw_model_path = document["model_path"]
        if raw_model_path is not None and not isinstance(raw_model_path, str):
            raise ValueError("模型路径必须是字符串或 null")
        model_path = (
            raw_model_path.strip() if isinstance(raw_model_path, str) else ""
        )
        if model_path:
            resolved_model_path = resolve_model_path(model_path)
            if not resolved_model_path.is_file():
                raise FileNotFoundError(
                    f"模型文件不存在：{resolved_model_path}"
                )
            _set_dotted(
                updated,
                "segmentation.model_path",
                str(resolved_model_path),
            )

    if "pose_correction_enabled" in document:
        enabled = document["pose_correction_enabled"]
        if not isinstance(enabled, bool):
            raise ValueError("pose_correction_enabled 必须是布尔值")
        _set_dotted(updated, "route_inspection.pose.enabled", enabled)

    values = document.get("values", {})
    if values is None:
        values = {}
    if not isinstance(values, Mapping):
        raise ValueError("后台参数文件 values 必须是对象")
    for key, raw_value in values.items():
        if not isinstance(key, str) or key not in _PARAMETER_BY_KEY:
            raise ValueError(f"未知后台参数：{key!r}")
        _set_dotted(updated, key, _require_number(key, raw_value))

    width_low = float(
        _lookup(updated, "route_inspection.decide.width_low_ratio")
    )
    width_high = float(
        _lookup(updated, "route_inspection.decide.width_high_ratio")
    )
    if width_low >= width_high:
        raise ValueError(
            "过窄判定下限比必须小于过宽判定上限比："
            f"{width_low:g} >= {width_high:g}"
        )
    return updated


def load_settings_file(path: str | Path, config: Config) -> Config:
    """读取 JSON 后台参数文件并合并到默认配置。"""

    settings_path = Path(path).resolve()
    if not settings_path.is_file():
        raise FileNotFoundError(f"后台参数文件不存在：{settings_path}")
    document = json.loads(settings_path.read_text(encoding="utf-8"))
    return apply_settings_document(config, document)


def _is_legacy_non_mask_model_path(value: str) -> bool:
    """判断旧版 RPN、RKNN 或 VM .bin 模型路径。"""

    path = Path(value.strip())
    if path.name.lower() in {
        "rpn.onnx",
        "rpn-static.onnx",
        "rpn-fp16.rknn",
        "rpn-int8.rknn",
    }:
        return True
    return path.suffix.lower() in {".bin", ".rknn"}


def load_bf2_mask_settings_file(
    path: str | Path,
    config: Config,
) -> Config:
    """加载当前 BF2 掩膜模式参数，并迁移旧模型路径。

    旧版后台参数文件可能把 RPN 或 VisionMaster `.bin` 模型写入
    ``model_path``。当前 ``segmentation.model_path`` 已改为 BF2 掩膜 ONNX；
    这些旧路径必须忽略并回落到配置默认值，其他检测参数仍继续应用。
    """

    settings_path = Path(path).resolve()
    if not settings_path.is_file():
        raise FileNotFoundError(f"后台参数文件不存在：{settings_path}")
    document = json.loads(settings_path.read_text(encoding="utf-8"))
    if isinstance(document, dict):
        raw_model_path = document.get("model_path")
        if isinstance(raw_model_path, str) and _is_legacy_non_mask_model_path(
            raw_model_path
        ):
            document = dict(document)
            document.pop("model_path", None)
    return apply_settings_document(config, document)

"""生成多套总体胶路模板及三档局部拍摄合成样本集。

每个样本集包含一条独立总体标准胶路和 clean、occasional、severe 三档
自包含局部数据集。这里只编排现有 ``route_dataset`` 生成器，不改变分割、
卡尺或缺陷判定逻辑。所有输出均为非验收合成数据。
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .route_dataset import generate_route_local_dataset

TASK = "route_multitier_sample_sets"


@dataclass(frozen=True)
class RouteTierSummary:
    """单档局部拍摄数据的生成摘要。"""

    tier: str
    output_dir: Path
    sample_count: int
    defect_sample_count: int
    scenario_counts: dict[str, int]
    s_view_min: float
    s_view_max: float


@dataclass(frozen=True)
class RouteSetSummary:
    """一套总体胶路模板及其三档样本的生成摘要。"""

    sample_set_id: str
    display_name: str
    route_id: str
    seed: int
    template_path: Path
    template_sha256: str
    tiers: tuple[RouteTierSummary, ...]


@dataclass(frozen=True)
class RouteSampleSetsSummary:
    """完整三套样本集的生成摘要。"""

    output_dir: Path
    version: str
    seed: int
    sample_count: int
    sets: tuple[RouteSetSummary, ...]

    def as_dict(self) -> dict[str, Any]:
        """转换为可写入 JSON 的稳定结构。"""

        return {
            "output_dir": str(self.output_dir),
            "version": self.version,
            "source": "synthetic",
            "acceptance_eligible": False,
            "model_validation_status": "not_run",
            "seed": self.seed,
            "sample_set_count": len(self.sets),
            "sample_count": self.sample_count,
            "sets": [
                {
                    "sample_set_id": item.sample_set_id,
                    "display_name": item.display_name,
                    "route_id": item.route_id,
                    "seed": item.seed,
                    "template_path": str(item.template_path),
                    "template_sha256": item.template_sha256,
                    "tiers": [
                        {
                            "tier": tier.tier,
                            "output_dir": str(tier.output_dir),
                            "sample_count": tier.sample_count,
                            "defect_sample_count": tier.defect_sample_count,
                            "scenario_counts": tier.scenario_counts,
                            "s_view_min": tier.s_view_min,
                            "s_view_max": tier.s_view_max,
                        }
                        for tier in item.tiers
                    ],
                }
                for item in self.sets
            ],
        }


def _deep_merge(
    base: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """递归合并配置覆盖项，不修改调用方对象。"""

    result = copy.deepcopy(dict(base))
    for key, value in overrides.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _sha256(path: Path) -> str:
    """计算文件内容摘要，用于核对同一模板在三个档位中完全一致。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path) -> list[dict[str, str]]:
    """读取路线数据集清单。"""

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _validate_section(section: Mapping[str, Any]) -> None:
    """检查多样本集编排配置的基础结构。"""

    if not section.get("sets"):
        raise ValueError("route_sample_sets.sets 不能为空")
    tier_order = section.get("tier_order")
    shared_tiers = section.get("tiers")
    if (
        not isinstance(tier_order, list)
        or not tier_order
        or not isinstance(shared_tiers, Mapping)
    ):
        raise ValueError("route_sample_sets 必须定义 tier_order 和共享 tiers")
    missing = [name for name in tier_order if name not in shared_tiers]
    if missing:
        raise ValueError(f"route_sample_sets.tiers 缺少档位：{missing}")
    identifiers = [str(item.get("sample_set_id", "")) for item in section["sets"]]
    if any(not value for value in identifiers):
        raise ValueError("每个样本集必须设置 sample_set_id")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("sample_set_id 不能重复")
    route_ids = [str(item.get("route_id", "")) for item in section["sets"]]
    if any(not value for value in route_ids):
        raise ValueError("每个样本集必须设置 route_id")
    if len(set(route_ids)) != len(route_ids):
        raise ValueError("不同样本集必须使用不同 route_id")


def _tier_dataset_config(
    base_dataset: Mapping[str, Any],
    section: Mapping[str, Any],
    set_definition: Mapping[str, Any],
    tier_name: str,
    *,
    sample_set_id: str,
    route_id: str,
    seed: int,
) -> dict[str, Any]:
    """合并一个档位的路线数据集配置。"""

    shared_tier = section["tiers"][tier_name]
    set_tiers = set_definition.get("tiers", {})
    set_tier = set_tiers.get(tier_name, {})
    if not isinstance(shared_tier, Mapping) or not isinstance(set_tier, Mapping):
        raise ValueError(f"{tier_name} 档位配置必须是映射")

    settings = _deep_merge(base_dataset, section.get("dataset_overrides", {}))
    settings = _deep_merge(
        settings,
        set_definition.get("dataset_overrides", {}),
    )
    settings = _deep_merge(settings, shared_tier)
    settings = _deep_merge(settings, set_tier)
    settings.update(
        {
            "version": (
                f"{section['version']}-{sample_set_id}-{tier_name}"
            ),
            "seed": seed,
            "route_id": route_id,
            "sample_set_id": sample_set_id,
            "tier": tier_name,
        }
    )
    if not settings.get("scenario_sequence"):
        raise ValueError(f"{sample_set_id}/{tier_name} 缺少 scenario_sequence")
    return settings


def _write_readme(root: Path, summary: RouteSampleSetsSummary) -> None:
    """写入数据选择、目录结构和验收边界说明。"""

    lines = [
        "# 总体胶路三档合成样本集",
        "",
        f"- 版本：`{summary.version}`",
        f"- 样本集数量：{len(summary.sets)}",
        f"- 总局部图像数：{summary.sample_count}",
        "- 来源：`synthetic`",
        "- 验收资格：`acceptance_eligible=false`",
        "- 模型状态：`model_validation_status=not_run`",
        "",
        "## 选择方式",
        "",
        "在检测工作台先选择某套工程的 `template/route_reference.png` 作为总体",
        "模板图片，再选择同一工程下 `clean`、`occasional` 或 `severe` 目录",
        "作为样本文件夹。程序会校验模板与样本的 `route_id`，不同工程不能混用。",
        "",
        "## 档位约定",
        "",
        "| 样本集 | 档位 | 图像数 | 缺陷图像数 | 位置范围 |",
        "|---|---|---:|---:|---|",
    ]
    for sample_set in summary.sets:
        for tier in sample_set.tiers:
            lines.append(
                f"| {sample_set.sample_set_id} | {tier.tier} | "
                f"{tier.sample_count} | {tier.defect_sample_count} | "
                f"{tier.s_view_min:.4f}–{tier.s_view_max:.4f} |"
            )
    lines.extend(
        [
            "",
            "三档均由同一条完整正常总体胶路生成。`clean` 全部正常；",
            "`occasional` 仅少量缺陷；`severe` 含更多且交错分布的缺陷。",
            "每个样本集图像中的弧长百分比从接近起点均匀覆盖至接近终点。",
            "",
            "## 目录",
            "",
            "```text",
            "route-set-XX/",
            "├── template/                 # 可单独选择的总体模板",
            "├── clean/                    # 自包含局部检测数据集",
            "├── occasional/",
            "└── severe/",
            "```",
            "",
            "每个档位都包含 `frames/`、`masks/glue/`、`labels/`、`route.json`、",
            "`manifest.csv` 和 `dataset.json`，可直接交给当前自研检测后端。",
            "",
            "## 边界",
            "",
            "这些图像用于模板选择、位置覆盖、缺陷显示和算法链路冒烟，",
            "不能替代真实相机图像、真实缺陷标注或产线验收指标。",
            "",
        ]
    )
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def generate_route_sample_sets(
    output_dir: str | Path,
    config: Mapping[str, Any],
    *,
    seed: int | None = None,
) -> RouteSampleSetsSummary:
    """生成多套总体模板及各自的三档局部拍摄数据集。"""

    section = config.get("route_sample_sets")
    base_dataset = config.get("route_local_dataset")
    if not isinstance(section, Mapping):
        raise ValueError("配置缺少 route_sample_sets 段")
    if not isinstance(base_dataset, Mapping):
        raise ValueError("配置缺少 route_local_dataset 基础段")
    _validate_section(section)

    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"输出目录非空，请使用新版本目录：{root}")
    root.mkdir(parents=True, exist_ok=True)

    tier_order = [str(value) for value in section["tier_order"]]
    aggregate_rows: list[dict[str, str]] = []
    set_summaries: list[RouteSetSummary] = []

    for set_index, set_definition in enumerate(section["sets"]):
        sample_set_id = str(set_definition["sample_set_id"])
        display_name = str(
            set_definition.get("display_name", sample_set_id)
        )
        route_id = str(set_definition["route_id"])
        configured_seed = int(
            seed + set_index
            if seed is not None
            else set_definition.get("seed", section["seed"])
        )
        set_root = root / sample_set_id
        set_root.mkdir(parents=True, exist_ok=False)
        tier_summaries: list[RouteTierSummary] = []
        route_hashes: dict[str, str] = {}
        reference_hashes: dict[str, str] = {}

        for tier_name in tier_order:
            settings = _tier_dataset_config(
                base_dataset,
                section,
                set_definition,
                tier_name,
                sample_set_id=sample_set_id,
                route_id=route_id,
                seed=configured_seed,
            )
            tier_root = set_root / tier_name
            tier_config = {"route_local_dataset": settings}
            generate_route_local_dataset(
                tier_root,
                tier_config,
                seed=configured_seed,
            )
            rows = _read_rows(tier_root / "manifest.csv")
            if not rows:
                raise RuntimeError(f"{tier_root} 未生成样本")
            defect_count = sum(
                row["scenario"] != "normal" for row in rows
            )
            s_values = [float(row["s_view_center"]) for row in rows]
            scenario_counts: dict[str, int] = {}
            for row in rows:
                scenario = row["scenario"]
                scenario_counts[scenario] = (
                    scenario_counts.get(scenario, 0) + 1
                )
                aggregate_rows.append(
                    {
                        "sample_set_id": sample_set_id,
                        "tier": tier_name,
                        "route_id": route_id,
                        "image_id": row["image_id"],
                        "image": (
                            f"{sample_set_id}/{tier_name}/{row['image']}"
                        ),
                        "mask": (
                            f"{sample_set_id}/{tier_name}/{row['mask']}"
                        ),
                        "s_view_center": row["s_view_center"],
                        "scenario": row["scenario"],
                        "expected_result": row["expected_result"],
                        "defect_types": row["defect_types"],
                        "source": "synthetic",
                        "acceptance_eligible": "0",
                        "model_validation_status": "not_run",
                    }
                )
            route_hashes[tier_name] = _sha256(tier_root / "route.json")
            reference_hashes[tier_name] = _sha256(
                tier_root / "global" / "route_reference.png"
            )
            tier_summaries.append(
                RouteTierSummary(
                    tier=tier_name,
                    output_dir=tier_root,
                    sample_count=len(rows),
                    defect_sample_count=defect_count,
                    scenario_counts=scenario_counts,
                    s_view_min=min(s_values),
                    s_view_max=max(s_values),
                )
            )

        if len(set(route_hashes.values())) != 1:
            raise RuntimeError(f"{sample_set_id} 三个档位的 route.json 不一致")
        if len(set(reference_hashes.values())) != 1:
            raise RuntimeError(
                f"{sample_set_id} 三个档位的总体模板图像不一致"
            )

        template_root = set_root / "template"
        template_root.mkdir()
        canonical_tier = set_root / tier_order[0]
        for name in (
            "route_reference.png",
            "route_reference_mask.png",
            "route_overlay.png",
        ):
            shutil.copy2(
                canonical_tier / "global" / name,
                template_root / name,
            )
        shutil.copy2(canonical_tier / "route.json", template_root / "route.json")
        template_path = template_root / "route_reference.png"
        set_summaries.append(
            RouteSetSummary(
                sample_set_id=sample_set_id,
                display_name=display_name,
                route_id=route_id,
                seed=configured_seed,
                template_path=template_path,
                template_sha256=_sha256(template_path),
                tiers=tuple(tier_summaries),
            )
        )

    manifest_fields = [
        "sample_set_id",
        "tier",
        "route_id",
        "image_id",
        "image",
        "mask",
        "s_view_center",
        "scenario",
        "expected_result",
        "defect_types",
        "source",
        "acceptance_eligible",
        "model_validation_status",
    ]
    with (root / "manifest.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    summary = RouteSampleSetsSummary(
        output_dir=root.resolve(),
        version=str(section["version"]),
        seed=int(seed if seed is not None else section["seed"]),
        sample_count=len(aggregate_rows),
        sets=tuple(set_summaries),
    )
    (root / "summary.json").write_text(
        json.dumps(
            summary.as_dict(),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_readme(root, summary)
    return summary

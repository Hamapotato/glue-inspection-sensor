"""生成用于胶条像素分割训练的多样化总体胶路局部样本。

每个路线工程使用同一总体轨迹生成正常、断胶、过宽、过窄和弯曲局部图，
同时保留逐图像素真值掩膜。生成产物只用于合成数据训练与链路验证。
"""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .route_dataset import generate_route_local_dataset


@dataclass(frozen=True)
class RouteMaskDatasetRouteSummary:
    """单条总体路线生成的训练样本摘要。"""

    route_id: str
    output_dir: Path
    sample_count: int
    scenario_counts: dict[str, int]


@dataclass(frozen=True)
class RouteMaskDatasetSummary:
    """完整胶条掩膜训练样本集摘要。"""

    output_dir: Path
    version: str
    sample_count: int
    routes: tuple[RouteMaskDatasetRouteSummary, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "version": self.version,
            "source": "synthetic",
            "acceptance_eligible": False,
            "sample_count": self.sample_count,
            "routes": [
                {
                    "route_id": route.route_id,
                    "output_dir": str(route.output_dir),
                    "sample_count": route.sample_count,
                    "scenario_counts": route.scenario_counts,
                }
                for route in self.routes
            ],
        }


def _deep_merge(
    base: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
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


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def generate_route_mask_training_dataset(
    output_dir: str | Path,
    config: Mapping[str, Any],
    *,
    seed: int | None = None,
) -> RouteMaskDatasetSummary:
    """生成三类总体胶路、共 360 张带掩膜的局部训练图。"""

    section = config.get("route_mask_training")
    base_dataset = config.get("route_local_dataset")
    if not isinstance(section, Mapping):
        raise ValueError("配置缺少 route_mask_training 段")
    if not isinstance(base_dataset, Mapping):
        raise ValueError("配置缺少 route_local_dataset 基础段")
    route_definitions = section.get("routes")
    scenario_cycle = section.get("scenario_cycle")
    if not isinstance(route_definitions, list) or not route_definitions:
        raise ValueError("route_mask_training.routes 不能为空")
    if not isinstance(scenario_cycle, list) or not scenario_cycle:
        raise ValueError("route_mask_training.scenario_cycle 不能为空")

    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"输出目录非空，请使用新版本目录：{root}")
    root.mkdir(parents=True, exist_ok=True)

    aggregate_rows: list[dict[str, str]] = []
    route_summaries: list[RouteMaskDatasetRouteSummary] = []
    for route_index, route_definition in enumerate(route_definitions):
        if not isinstance(route_definition, Mapping):
            raise ValueError("route_mask_training.routes 项必须是映射")
        route_id = str(route_definition.get("route_id", "")).strip()
        if not route_id:
            raise ValueError("每条训练路线必须设置 route_id")
        sample_count = int(route_definition.get("sample_count", 0))
        if sample_count <= 0:
            raise ValueError(f"{route_id} 的 sample_count 必须大于 0")

        repeated = list(scenario_cycle) * (
            (sample_count + len(scenario_cycle) - 1) // len(scenario_cycle)
        )
        sequence = [str(value) for value in repeated[:sample_count]]
        settings = _deep_merge(
            base_dataset,
            section.get("dataset_overrides", {}),
        )
        settings = _deep_merge(
            settings,
            route_definition.get("dataset_overrides", {}),
        )
        configured_seed = int(
            seed + route_index
            if seed is not None
            else route_definition.get("seed", section.get("seed", 0))
        )
        settings.update(
            {
                "version": (
                    f"{section.get('version', 'route-mask-dataset')}-{route_id}"
                ),
                "seed": configured_seed,
                "route_id": route_id,
                "sample_set_id": route_id,
                "tier": "training",
                "scenario_sequence": sequence,
            }
        )

        route_root = root / route_id
        generate_route_local_dataset(
            route_root,
            {"route_local_dataset": settings},
            seed=configured_seed,
        )
        rows = _read_rows(route_root / "manifest.csv")
        scenario_counts: dict[str, int] = {}
        for row in rows:
            scenario = row["scenario"]
            scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
            aggregate_rows.append(
                {
                    "sample_set_id": route_id,
                    "tier": "training",
                    "route_id": route_id,
                    "image_id": row["image_id"],
                    "image": f"{route_id}/{row['image']}",
                    "mask": f"{route_id}/{row['mask']}",
                    "s_view_center": row["s_view_center"],
                    "scenario": scenario,
                    "expected_result": row["expected_result"],
                    "defect_types": row["defect_types"],
                    "source": "synthetic",
                    "acceptance_eligible": "0",
                    "model_validation_status": "not_run",
                }
            )
        route_summaries.append(
            RouteMaskDatasetRouteSummary(
                route_id=route_id,
                output_dir=route_root,
                sample_count=len(rows),
                scenario_counts=scenario_counts,
            )
        )

    fields = [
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
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    summary = RouteMaskDatasetSummary(
        output_dir=root.resolve(),
        version=str(section.get("version", "route-mask-dataset")),
        sample_count=len(aggregate_rows),
        routes=tuple(route_summaries),
    )
    (root / "summary.json").write_text(
        json.dumps(summary.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "\n".join(
            [
                "# 总体胶路胶条掩膜训练样本",
                "",
                f"- 版本：`{summary.version}`",
                f"- 路线工程：{len(summary.routes)}",
                f"- 局部图像：{summary.sample_count}",
                "- 来源：`synthetic`",
                "- 验收资格：`acceptance_eligible=false`",
                "",
                "各路线目录均包含 `frames/`、`masks/glue/`、`labels/` 和",
                "`manifest.csv`；根目录 `manifest.csv` 汇总全部训练样本。",
                "这些数据只用于自生成胶路分割模型训练和流程验证，不能替代",
                "真实相机数据验收。",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return summary

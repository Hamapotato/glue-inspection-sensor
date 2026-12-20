"""生成 3 条总体胶路、共 360 张带真值掩膜的分割训练样本。"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from algo.config import Config, load_config  # noqa: E402
from algo.route_mask_dataset import (  # noqa: E402
    generate_route_mask_training_dataset,
)


def _merge(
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
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="生成总体胶路掩膜训练样本集")
    parser.add_argument(
        "--config",
        default="configs/experiments/route-mask-360.yaml",
    )
    parser.add_argument(
        "--out",
        default="outputs/synthetic/glue-route-mask-360-v1",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        overrides = yaml.safe_load(handle) or {}
    merged = Config(_merge(load_config(), overrides))
    summary = generate_route_mask_training_dataset(
        args.out,
        merged,
        seed=args.seed,
    )
    print(f"样本集：{summary.output_dir}")
    print(f"总图像：{summary.sample_count}")
    for route in summary.routes:
        print(
            f"{route.route_id}: {route.sample_count} · "
            f"{route.scenario_counts}"
        )
    print("source=synthetic，acceptance_eligible=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""训练总体胶路胶条分割模型并输出冻结测试集指标。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from algo.config import Config, load_config  # noqa: E402
from algo.route_mask_training import train_route_mask_model  # noqa: E402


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
    parser = argparse.ArgumentParser(description="训练总体胶路掩膜模型")
    parser.add_argument(
        "--config",
        default="configs/experiments/route-mask-360.yaml",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        overrides = yaml.safe_load(handle) or {}
    merged = Config(_merge(load_config(), overrides))
    summary = train_route_mask_model(
        merged,
        device_name=args.device,
        max_epochs=args.epochs,
    )
    compact = {
        "experiment": summary["experiment"],
        "device": summary["device"],
        "split": summary["split"],
        "training": summary["training"],
        "validation": summary["validation"]["aggregate"],
        "test": summary["test"]["aggregate"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

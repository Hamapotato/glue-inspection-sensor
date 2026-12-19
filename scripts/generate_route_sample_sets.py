"""生成三套不同总体模板及三档局部拍摄合成样本集。

示例：
    py -3 scripts/generate_route_sample_sets.py `
      --out outputs/synthetic/glue-route-sample-sets-v2

所有输出均为合成数据，只能用于开发、界面演示和链路冒烟。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo.config import load_config  # noqa: E402
from algo.route_sample_sets import generate_route_sample_sets  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="生成多套总体胶路模板及三档局部样本"
    )
    parser.add_argument(
        "--out",
        default="outputs/synthetic/glue-route-sample-sets-v2",
        help="输出目录，必须不存在或为空",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="覆盖配置种子；第 1、2、3 套依次使用 seed、seed+1、seed+2",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="配置文件路径，默认 configs/default.yaml",
    )
    args = parser.parse_args()

    summary = generate_route_sample_sets(
        args.out,
        load_config(args.config),
        seed=args.seed,
    )
    print(f"样本集已写入：{summary.output_dir}")
    print(f"样本集数量：{len(summary.sets)}")
    print(f"局部图像总数：{summary.sample_count}")
    for sample_set in summary.sets:
        tier_text = "，".join(
            f"{tier.tier}={tier.sample_count}"
            f"（缺陷 {tier.defect_sample_count}）"
            for tier in sample_set.tiers
        )
        print(
            f"{sample_set.sample_set_id}: {sample_set.route_id}; "
            f"模板={sample_set.template_path}; {tier_text}"
        )
    print("警告：source=synthetic，acceptance_eligible=false。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

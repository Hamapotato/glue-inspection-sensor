"""生成总体标准胶路和局部拍摄验证数据集。

示例：
    py -3 scripts/generate_route_local_dataset.py `
      --out outputs/synthetic/glue-route-local-v1

所有输出均为合成数据，只能用于自研边缘对算法开发和冒烟。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo.config import load_config  # noqa: E402
from algo.route_dataset import generate_route_local_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="生成总体胶路和局部拍摄验证数据集"
    )
    parser.add_argument(
        "--out",
        default="outputs/synthetic/glue-route-local-v1",
        help="输出目录，必须不存在或为空",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="覆盖 route_local_dataset.seed",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="配置文件路径，默认 configs/default.yaml",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    summary = generate_route_local_dataset(
        args.out,
        config,
        seed=args.seed,
    )
    print(f"数据集已写入：{summary.output_dir}")
    print(f"路线：{summary.route_id}")
    print(f"随机种子：{summary.seed}")
    print(f"样本数：{summary.sample_count}")
    print(f"场景：{summary.scenario_counts}")
    print(f"总体参考图：{summary.global_reference}")
    print("警告：该数据集来源为 synthetic，acceptance_eligible=false。")
    print("模型状态：沿用现有灰度域并提供真值掩膜，尚未声明模型识别率已通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

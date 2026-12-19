"""输出后台参数页的字段定义和默认值。

WPF 只消费该 JSON，不在前端源码中复制业务阈值；默认值仍以
``configs/default.yaml`` 为唯一来源。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo.backend_settings import build_settings_schema  # noqa: E402
from algo.config import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="输出涂胶边缘对检测后台参数页的配置定义"
    )
    parser.add_argument(
        "--config",
        default=None,
        help="可选 YAML 配置；默认使用 configs/default.yaml",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="输出 JSON 参数定义（目前为唯一操作）",
    )
    args = parser.parse_args()
    if not args.schema:
        parser.error("请使用 --schema")

    config = load_config(args.config)
    schema = build_settings_schema(config)
    print(json.dumps(schema, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

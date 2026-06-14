#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from modular_rag.runtime import (
    add_common_args,
    add_tuning_args,
    build_bundle,
    build_overrides_from_args,
    load_effective_configs,
    parse_history,
    run_query,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="统一查询入口（混合检索 + 可选高级组件）")
    add_common_args(parser)
    add_tuning_args(parser)
    parser.add_argument("--query", required=False, help="用户问题")
    parser.add_argument("--indexes", required=False, help="逗号分隔索引名")
    parser.add_argument(
        "--history",
        default="",
        help='多轮历史(JSON字符串)，格式: [{"question":"...","answer":"..."}]',
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    overrides = build_overrides_from_args(args)

    if args.print_effective_config:
        db_cfg, model_cfg, comp_cfg = load_effective_configs(root, overrides=overrides)
        print(
            json.dumps(
                {"db": db_cfg, "model": model_cfg, "component": comp_cfg},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not args.query or not args.indexes:
        parser.error("非 --print-effective-config 模式下，--query 和 --indexes 必填")

    bundle = build_bundle(root, overrides=overrides)
    index_names = [x.strip() for x in args.indexes.split(",") if x.strip()]
    history = parse_history(args.history)

    result = run_query(bundle, query=args.query, index_names=index_names, history=history)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


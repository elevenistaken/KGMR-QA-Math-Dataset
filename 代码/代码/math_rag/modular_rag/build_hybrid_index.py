#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from modular_rag.runtime import (
    add_common_args,
    add_tuning_args,
    build_bundle,
    build_overrides_from_args,
    ingest_records,
    load_effective_configs,
    load_json,
    read_records,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="统一混合库管理入口（入库/删除/统计）")
    add_common_args(parser)
    add_tuning_args(parser)
    parser.add_argument("--index", required=False, help="目标索引名")
    parser.add_argument("--input", required=False, help="输入文件路径（jsonl/csv）")
    parser.add_argument(
        "--action",
        default="ingest",
        choices=[
            "ingest",
            "count",
            "delete_index",
            "delete_by_ids",
            "delete_by_field",
        ],
        help="执行动作",
    )
    parser.add_argument(
        "--create-index",
        action="store_true",
        help="若索引不存在则根据 configs/opensearch_config.json 创建",
    )
    parser.add_argument("--ids", default="", help="逗号分隔 _id 列表（delete_by_ids 使用）")
    parser.add_argument("--field", default="", help="删除字段名（delete_by_field 使用）")
    parser.add_argument("--value", default="", help="单个字段值（delete_by_field 使用）")
    parser.add_argument(
        "--values",
        default="",
        help="逗号分隔字段值列表（delete_by_field 使用，优先于 --value）",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="危险操作确认（delete_index）",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    overrides = build_overrides_from_args(args)

    if args.print_effective_config:
        db_cfg, model_cfg, comp_cfg = load_effective_configs(root, overrides=overrides)
        print(
            json.dumps(
                {
                "db": db_cfg,
                "model": model_cfg,
                "component": comp_cfg,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not args.index:
        parser.error("非 --print-effective-config 模式下，--index 必填")

    bundle = build_bundle(root, overrides=overrides)
    mapping_path = root / "configs" / "opensearch_config.json"

    action = args.action
    if action == "count":
        total = bundle.os_service.count(args.index)
        print(f"count index={args.index} total={total}")
        return

    if action == "delete_index":
        if not args.yes:
            parser.error("delete_index 为危险操作，请追加 --yes")
        resp = bundle.os_service.delete_index(args.index)
        print(json.dumps({"index": args.index, "action": action, "result": resp}, ensure_ascii=False, indent=2))
        return

    if action == "delete_by_ids":
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
        if not ids:
            parser.error("delete_by_ids 需要 --ids")
        deleted = bundle.os_service.delete_by_ids(args.index, ids)
        print(f"delete_by_ids_done index={args.index} deleted={deleted}")
        return

    if action == "delete_by_field":
        field = args.field.strip()
        if not field:
            parser.error("delete_by_field 需要 --field")
        values = [x.strip() for x in args.values.split(",") if x.strip()]
        if values:
            deleted = bundle.os_service.delete_by_field_terms(args.index, field=field, values=values)
        else:
            value = args.value.strip()
            if not value:
                parser.error("delete_by_field 需要 --value 或 --values")
            deleted = bundle.os_service.delete_by_field_term(args.index, field=field, value=value)
        print(f"delete_by_field_done index={args.index} field={field} deleted={deleted}")
        return

    # ingest
    if not args.input:
        parser.error("action=ingest 需要 --input")
    if args.create_index:
        mapping = load_json(mapping_path)
        bundle.os_service.ensure_index(args.index, mapping)
    records = read_records(Path(args.input))
    inserted = ingest_records(bundle, index_name=args.index, records=records)
    print(f"ingest_done index={args.index} count={inserted}")


if __name__ == "__main__":
    main()


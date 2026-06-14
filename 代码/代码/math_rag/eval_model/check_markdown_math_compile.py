#!/usr/bin/env python3
"""
check_markdown_math_compile.py
==============================

面向当前数学题数据（原始 json / 抽样 jsonl）的 Markdown + 数学公式编译检查脚本。

支持输入格式：
1) 原始数据集 JSON（list[dict]），字段如：
   - questions
   - answer.answer / answer.analyse / answer.solve
2) 抽样数据 JSONL（每行一个 dict），字段如：
   - question
   - gold_answer / gold_analyse / gold_solve

默认仅检查，不改数据；可通过 --auto-fix 启用“轻量修复后复检”。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TQDM_AVAILABLE = True
try:
    from tqdm.auto import tqdm  # type: ignore[reportMissingImports]
except Exception:
    TQDM_AVAILABLE = False

    def tqdm(iterable=None, *args, **kwargs):
        return iterable


DEFAULT_INPUT = "outputs/eval_sample.jsonl"
DEFAULT_REPORT = "outputs/math_compile_report.json"
DEFAULT_FAILURES = "outputs/math_compile_failures.jsonl"
DEFAULT_OUTPUT = ""
DEFAULT_WORKERS = max(4, (os.cpu_count() or 8) // 2)


@dataclass
class FormulaSegment:
    delimiter: str
    body: str
    start: int
    end: int


@dataclass
class FieldCheckResult:
    field: str
    has_math: bool
    errors: List[str]
    fixed: bool
    text_after: str


def safe_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def load_data(path: Path) -> Tuple[List[Dict[str, Any]], str]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
        return rows, "jsonl"

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("输入文件顶层必须是 list（json）或逐行对象（jsonl）")
    rows = [x for x in data if isinstance(x, dict)]
    return rows, "json"


def save_data(path: Path, rows: Sequence[Dict[str, Any]], fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with path.open("w", encoding="utf-8") as f:
            json.dump(list(rows), f, ensure_ascii=False, indent=2)


def _mask_code_regions(markdown_text: str) -> str:
    fenced = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
    inline = re.compile(r"`[^`\n]*`")
    masked = fenced.sub(lambda m: " " * (m.end() - m.start()), markdown_text)
    masked = inline.sub(lambda m: " " * (m.end() - m.start()), masked)
    return masked


def _collect_regex_segments(text: str, pattern: re.Pattern[str], delimiter: str) -> List[FormulaSegment]:
    segments: List[FormulaSegment] = []
    for m in pattern.finditer(text):
        body = m.group(1)
        if body is None:
            continue
        segments.append(FormulaSegment(delimiter=delimiter, body=body, start=m.start(), end=m.end()))
    return segments


def extract_formula_segments(markdown_text: str) -> List[FormulaSegment]:
    masked = _mask_code_regions(markdown_text)
    segments: List[FormulaSegment] = []

    pattern_dollar_block = re.compile(r"(?<!\\)\$\$([\s\S]*?)(?<!\\)\$\$")
    segments.extend(_collect_regex_segments(masked, pattern_dollar_block, "$$"))

    occupied = [False] * len(masked)
    for seg in segments:
        for i in range(seg.start, min(seg.end, len(occupied))):
            occupied[i] = True
    chars = list(masked)
    for i, ch in enumerate(chars):
        if i < len(occupied) and occupied[i]:
            chars[i] = " "
    masked_without_block = "".join(chars)

    pattern_dollar_inline = re.compile(r"(?<!\\)\$([^\n]*?)(?<!\\)\$")
    segments.extend(_collect_regex_segments(masked_without_block, pattern_dollar_inline, "$"))

    pattern_paren = re.compile(r"\\\(([\s\S]*?)\\\)")
    pattern_bracket = re.compile(r"\\\[([\s\S]*?)\\\]")
    segments.extend(_collect_regex_segments(masked, pattern_paren, r"\(\)"))
    segments.extend(_collect_regex_segments(masked, pattern_bracket, r"\[\]"))

    segments.sort(key=lambda x: (x.start, x.end))
    return segments


def detect_latex_compiler() -> Optional[str]:
    for name in ("tectonic", "pdflatex", "xelatex", "lualatex"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _build_tex_doc(formula: str, display: bool) -> str:
    body = f"\\[{formula}\\]" if display else f"${formula}$"
    return (
        "\\documentclass{article}\n"
        "\\usepackage{amsmath,amssymb}\n"
        "\\pagestyle{empty}\n"
        "\\begin{document}\n"
        f"{body}\n"
        "\\end{document}\n"
    )


def compile_formula_with_latex(formula: str, display: bool, latex_bin: str, timeout_sec: int = 10) -> Tuple[bool, str]:
    tex_source = _build_tex_doc(formula, display=display)
    with tempfile.TemporaryDirectory(prefix="md_math_check_") as td:
        workdir = Path(td)
        tex_file = workdir / "snippet.tex"
        tex_file.write_text(tex_source, encoding="utf-8")

        latex_name = Path(latex_bin).name.lower()
        if latex_name == "tectonic":
            cmd = [latex_bin, "snippet.tex", "--keep-logs", "--synctex"]
        else:
            cmd = [
                latex_bin,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-file-line-error",
                "snippet.tex",
            ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, "latex compile timeout"
        except Exception as e:  # noqa: BLE001
            return False, f"latex compile exception: {e!r}"

        if proc.returncode == 0:
            return True, ""
        log_tail = "\n".join(proc.stdout.splitlines()[-20:])
        return False, log_tail


def compile_markdown_with_pandoc(markdown_text: str, timeout_sec: int = 10) -> Tuple[bool, str]:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        return True, ""
    cmd = [pandoc, "--from=markdown", "--to=html", "--standalone"]
    try:
        proc = subprocess.run(
            cmd,
            input=markdown_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, "pandoc compile timeout"
    except Exception as e:  # noqa: BLE001
        return False, f"pandoc compile exception: {e!r}"
    if proc.returncode == 0:
        return True, ""
    return False, (proc.stderr or proc.stdout)[-2000:]


def _balance_braces(text: str) -> str:
    open_count = text.count("{")
    close_count = text.count("}")
    if open_count > close_count:
        text += "}" * (open_count - close_count)
    elif close_count > open_count:
        text = "{" * (close_count - open_count) + text
    return text


def _fix_formula_body(formula: str) -> str:
    trans = {
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "｛": "{",
        "｝": "}",
        "，": ",",
        "。": ".",
        "：": ":",
        "；": ";",
        "＝": "=",
        "＋": "+",
        "－": "-",
    }
    for src, dst in trans.items():
        formula = formula.replace(src, dst)
    formula = formula.replace("\u00a0", " ")
    formula = re.sub(r"[ \t]+", " ", formula).strip()
    formula = _balance_braces(formula)
    return formula


def _escape_last_lonely_dollar(text: str) -> str:
    positions: List[int] = []
    i = 0
    while i < len(text):
        if text[i] == "$":
            if i > 0 and text[i - 1] == "\\":
                i += 1
                continue
            if i + 1 < len(text) and text[i + 1] == "$":
                i += 2
                continue
            positions.append(i)
        i += 1
    if len(positions) % 2 == 1:
        idx = positions[-1]
        text = text[:idx] + "\\" + text[idx:]
    return text


def repair_markdown_math(text: str) -> str:
    text = _escape_last_lonely_dollar(text)

    def repl_block(m: re.Match[str]) -> str:
        return "$$" + _fix_formula_body(m.group(1)) + "$$"

    def repl_inline(m: re.Match[str]) -> str:
        return "$" + _fix_formula_body(m.group(1)) + "$"

    def repl_paren(m: re.Match[str]) -> str:
        return r"\(" + _fix_formula_body(m.group(1)) + r"\)"

    def repl_bracket(m: re.Match[str]) -> str:
        return r"\[" + _fix_formula_body(m.group(1)) + r"\]"

    text = re.sub(r"(?<!\\)\$\$([\s\S]*?)(?<!\\)\$\$", repl_block, text)
    text = re.sub(r"(?<!\\)\$([^\n]*?)(?<!\\)\$", repl_inline, text)
    text = re.sub(r"\\\(([\s\S]*?)\\\)", repl_paren, text)
    text = re.sub(r"\\\[([\s\S]*?)\\\]", repl_bracket, text)
    return text


def check_markdown_math(text: str, latex_bin: Optional[str], max_formula_errors: int) -> Tuple[bool, List[str], int]:
    errors: List[str] = []
    segments = extract_formula_segments(text)
    has_math = bool(segments)

    ok_md, md_err = compile_markdown_with_pandoc(text)
    if not ok_md:
        errors.append(f"markdown_compile_error: {md_err}")

    if not segments or not latex_bin:
        return has_math, errors, len(segments)

    for idx, seg in enumerate(segments, start=1):
        ok, err = compile_formula_with_latex(
            seg.body,
            display=(seg.delimiter in ("$$", r"\[\]")),
            latex_bin=latex_bin,
        )
        if not ok:
            snippet = seg.body.replace("\n", " ").strip()
            if len(snippet) > 120:
                snippet = snippet[:120] + "..."
            errors.append(f"formula_{idx}_{seg.delimiter}_compile_error: `{snippet}` | {err}")
        if len(errors) >= max_formula_errors:
            break
    return has_math, errors, len(segments)


def get_fields_to_check(row: Dict[str, Any]) -> Dict[str, str]:
    fields: Dict[str, str] = {}

    if "question" in row:
        fields["question"] = safe_text(row.get("question", ""))
    elif "questions" in row:
        fields["questions"] = safe_text(row.get("questions", ""))

    ans_obj = row.get("answer")
    if isinstance(ans_obj, dict):
        fields["answer.answer"] = safe_text(ans_obj.get("answer", ""))
        fields["answer.analyse"] = safe_text(ans_obj.get("analyse", ""))
        fields["answer.solve"] = safe_text(ans_obj.get("solve", ""))
    elif ans_obj is not None:
        fields["answer"] = safe_text(ans_obj)

    if "gold_answer" in row:
        fields["gold_answer"] = safe_text(row.get("gold_answer", ""))
    if "gold_analyse" in row:
        fields["gold_analyse"] = safe_text(row.get("gold_analyse", ""))
    if "gold_solve" in row:
        fields["gold_solve"] = safe_text(row.get("gold_solve", ""))

    return {k: v for k, v in fields.items() if v.strip()}


def set_field_value(row: Dict[str, Any], field: str, value: str) -> None:
    if field.startswith("answer.") and isinstance(row.get("answer"), dict):
        sub = field.split(".", 1)[1]
        row["answer"][sub] = value
        return
    row[field] = value


def row_identity(row: Dict[str, Any], idx: int) -> str:
    qid = safe_text(row.get("qid", "")).strip()
    if qid:
        return qid
    stage = safe_text(row.get("stage", "")).strip()
    qnum = safe_text(row.get("question_num", "")).strip()
    qtype = safe_text(row.get("type", "")).strip()
    if stage or qnum or qtype:
        return f"{stage}|{qtype}|{qnum}|{idx}"
    return f"row_{idx}"


def process_one_row(
    idx: int,
    row: Dict[str, Any],
    latex_bin: Optional[str],
    auto_fix: bool,
    max_formula_errors: int,
) -> Tuple[Dict[str, Any], List[FieldCheckResult], int]:
    working = dict(row)
    if isinstance(row.get("answer"), dict):
        working["answer"] = dict(row["answer"])

    fields = get_fields_to_check(working)
    results: List[FieldCheckResult] = []
    formula_count = 0

    for field, text in fields.items():
        has_math, errors, seg_cnt = check_markdown_math(text, latex_bin, max_formula_errors)
        formula_count += seg_cnt
        fixed = False
        final_text = text
        if errors and auto_fix:
            maybe_fixed = repair_markdown_math(text)
            has_math2, errors2, seg_cnt2 = check_markdown_math(maybe_fixed, latex_bin, max_formula_errors)
            if len(errors2) < len(errors):
                final_text = maybe_fixed
                errors = errors2
                has_math = has_math2
                formula_count += max(0, seg_cnt2 - seg_cnt)
                fixed = True
                set_field_value(working, field, final_text)

        results.append(
            FieldCheckResult(
                field=field,
                has_math=has_math,
                errors=errors,
                fixed=fixed,
                text_after=final_text,
            )
        )
    return working, results, formula_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查数学数据中的 Markdown/LaTeX 是否可编译。")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="输入文件路径（json 或 jsonl）")
    parser.add_argument("--report-json", type=str, default=DEFAULT_REPORT, help="汇总报告路径")
    parser.add_argument("--failures-jsonl", type=str, default=DEFAULT_FAILURES, help="失败明细路径")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="修复后输出路径（可选）")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="并发线程数")
    parser.add_argument(
        "--show-progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否显示进度条",
    )
    parser.add_argument(
        "--auto-fix",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否启用轻量自动修复后复检（默认关闭）",
    )
    parser.add_argument(
        "--max-formula-errors",
        type=int,
        default=20,
        help="每个字段最多记录多少条公式错误",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="仅检查前 N 条样本（0 为全量）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    report_path = Path(args.report_json).resolve()
    failures_path = Path(args.failures_jsonl).resolve()
    output_path = Path(args.output).resolve() if str(args.output).strip() else None

    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    rows, input_fmt = load_data(input_path)
    if int(args.max_samples) > 0:
        rows = rows[: int(args.max_samples)]
    if not rows:
        raise ValueError("输入数据为空。")

    latex_bin = detect_latex_compiler()
    pandoc_ok = bool(shutil.which("pandoc"))
    workers = max(1, int(args.workers))
    auto_fix = bool(args.auto_fix)
    max_formula_errors = int(args.max_formula_errors)
    use_progress = bool(args.show_progress) and TQDM_AVAILABLE

    checked_rows: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    failure_rows: List[Dict[str, Any]] = []

    records_failed = 0
    records_with_math = 0
    records_fixed = 0
    total_formula_segments = 0
    field_fail_counts: Dict[str, int] = defaultdict(int)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        fut_map = {
            executor.submit(
                process_one_row,
                i,
                row,
                latex_bin,
                auto_fix,
                max_formula_errors,
            ): i
            for i, row in enumerate(rows)
        }
        progress = tqdm(
            as_completed(list(fut_map.keys())),
            total=len(fut_map),
            desc="Checking rows",
            unit="row",
            disable=not use_progress,
        )
        for fu in progress:
            idx = fut_map[fu]
            fixed_row, field_results, seg_cnt = fu.result()
            checked_rows[idx] = fixed_row
            total_formula_segments += seg_cnt

            rid = row_identity(fixed_row, idx)
            row_errors: List[Dict[str, Any]] = []
            row_has_math = any(x.has_math for x in field_results)
            row_fixed = any(x.fixed for x in field_results)
            if row_has_math:
                records_with_math += 1
            if row_fixed:
                records_fixed += 1

            for fr in field_results:
                if fr.errors:
                    field_fail_counts[fr.field] += 1
                    row_errors.append({"field": fr.field, "errors": fr.errors})

            if row_errors:
                records_failed += 1
                failure_rows.append(
                    {
                        "row_id": rid,
                        "stage": safe_text(fixed_row.get("stage", "")),
                        "type": safe_text(fixed_row.get("type", "")),
                        "question_num": safe_text(fixed_row.get("question_num", "")),
                        "qid": safe_text(fixed_row.get("qid", "")),
                        "errors": row_errors,
                    }
                )
        if hasattr(progress, "close"):
            progress.close()

    final_rows = [x for x in checked_rows if x is not None]
    if output_path is not None:
        save_data(output_path, final_rows, input_fmt)

    failures_path.parent.mkdir(parents=True, exist_ok=True)
    with failures_path.open("w", encoding="utf-8") as f:
        for row in failure_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input": str(input_path),
        "input_format": input_fmt,
        "output": str(output_path) if output_path else "",
        "report_json": str(report_path),
        "failures_jsonl": str(failures_path),
        "total_records": len(rows),
        "records_with_math": records_with_math,
        "records_failed": records_failed,
        "records_passed": len(rows) - records_failed,
        "records_fixed": records_fixed,
        "total_formula_segments": total_formula_segments,
        "field_fail_counts": dict(sorted(field_fail_counts.items(), key=lambda x: x[0])),
        "latex_compiler": latex_bin or "",
        "latex_compile_enabled": bool(latex_bin),
        "pandoc_available": pandoc_ok,
        "auto_fix": auto_fix,
        "workers": workers,
        "max_formula_errors": max_formula_errors,
        "max_samples": int(args.max_samples),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

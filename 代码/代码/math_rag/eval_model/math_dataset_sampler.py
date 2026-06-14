#!/usr/bin/env python3
"""
数学题数据集抽样构建工具（仅采样，不含评测）。
"""

from __future__ import annotations

import argparse
import os
import json
import random
import re
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

TQDM_AVAILABLE = True
try:
    from tqdm.auto import tqdm  # type: ignore[reportMissingImports]
except Exception:
    TQDM_AVAILABLE = False

    def tqdm(iterable=None, *args, **kwargs):
        return iterable


DEFAULT_DATASETS = {
    "小学": "data/primary_exam_data.json",
    "初中": "data/junior_exam_data.json",
    "高中": "data/senior_exam_data.json",
}

TYPE_MAP = {
    "单选题": "单选题",
    "选择题": "单选题",
    "填空题": "填空题",
    "解答题": "解答题",
}

DEFAULT_USED_TYPES = ("单选题", "填空题", "解答题")
DEFAULT_WORKERS = max(4, (os.cpu_count() or 8) // 2)
# 默认黑名单（运行时自动启用，可按需修改）
DEFAULT_BAN_KEYWORDS = [
    "见详解",
    "见图",
    "略",
    "如图",
    "作图",
    "看图",
    "上图",
    "从图",
    "由图",
    "地图",
    "下列图形",
    "示意图",
    "图案",
    "展开图",
    "观察",
    "下图",
    "画",
    "见",
    "直方图",
    "饼",
    "下面图形",
    "折线图",
    "扇形图",
    "条形图",
    "柱状图",
    "统计图",
    "图1",
    "图甲",
    "左图",
    "右图",
]


@dataclass
class QAItem:
    qid: str
    stage: str
    qtype: str
    question: str
    gold_answer: str
    gold_analyse: str
    gold_solve: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "stage": self.stage,
            "type": self.qtype,
            "question": self.question,
            "gold_answer": self.gold_answer,
            "gold_analyse": self.gold_analyse,
            "gold_solve": self.gold_solve,
        }


@dataclass
class FormulaSegment:
    delimiter: str
    body: str
    start: int
    end: int


def maybe_tqdm(iterable, use_progress: bool, **kwargs):
    if use_progress and TQDM_AVAILABLE:
        return tqdm(iterable, **kwargs)
    return iterable


def iter_json_array(path: Path) -> Iterator[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    text = path.read_text(encoding="utf-8")
    idx = 0
    n = len(text)
    while idx < n and text[idx].isspace():
        idx += 1
    if idx >= n or text[idx] != "[":
        raise ValueError(f"{path} 不是 JSON 数组格式")
    idx += 1
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx < n and text[idx] == "]":
            break
        obj, next_idx = decoder.raw_decode(text, idx)
        if not isinstance(obj, dict):
            raise ValueError(f"{path} 中存在非对象元素")
        yield obj
        idx = next_idx
        while idx < n and text[idx].isspace():
            idx += 1
        if idx < n and text[idx] == ",":
            idx += 1


def safe_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def parse_answer_fields(answer_obj: Any) -> Tuple[str, str, str]:
    if isinstance(answer_obj, dict):
        return (
            safe_text(answer_obj.get("answer", "")),
            safe_text(answer_obj.get("analyse", "")),
            safe_text(answer_obj.get("solve", "")),
        )
    return safe_text(answer_obj), "", ""


def norm_type(raw: Any) -> str:
    return TYPE_MAP.get(str(raw or "").strip(), str(raw or "").strip())


def build_items(datasets: Dict[str, Path], used_types: Tuple[str, ...], use_progress: bool) -> List[QAItem]:
    items: List[QAItem] = []
    for stage, path in maybe_tqdm(
        datasets.items(),
        use_progress,
        total=len(datasets),
        desc="读取学段数据",
        unit="file",
    ):
        for idx, row in enumerate(iter_json_array(path), start=1):
            qtype = norm_type(row.get("type", ""))
            if qtype not in used_types:
                continue
            gold_answer, gold_analyse, gold_solve = parse_answer_fields(row.get("answer"))
            items.append(
                QAItem(
                    qid=f"{stage}-{qtype}-{idx}",
                    stage=stage,
                    qtype=qtype,
                    question=safe_text(row.get("questions", "")),
                    gold_answer=gold_answer,
                    gold_analyse=gold_analyse,
                    gold_solve=gold_solve,
                )
            )
    return items


def load_ban_keywords(cli_keywords: str, keywords_file: str) -> List[str]:
    kws: List[str] = list(DEFAULT_BAN_KEYWORDS)
    if cli_keywords.strip():
        kws.extend([x.strip() for x in cli_keywords.split(",") if x.strip()])
    if keywords_file.strip():
        p = Path(keywords_file)
        if not p.exists():
            raise FileNotFoundError(f"关键词文件不存在: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                kws.append(s)
    # 去重并保持顺序
    seen = set()
    out = []
    for k in kws:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def item_matches_keywords(item: QAItem, keywords: List[str]) -> bool:
    if not keywords:
        return False
    texts = [item.question, item.gold_answer, item.gold_analyse, item.gold_solve]
    merged = "\n".join(texts).lower()
    for kw in keywords:
        if kw.lower() in merged:
            return True
    return False


def filter_items_by_keywords(items: List[QAItem], keywords: List[str]) -> Tuple[List[QAItem], Dict[str, int]]:
    if not keywords:
        return items, {"checked": len(items), "kept": len(items), "dropped": 0}
    out: List[QAItem] = []
    dropped = 0
    for item in items:
        if item_matches_keywords(item, keywords):
            dropped += 1
        else:
            out.append(item)
    return out, {"checked": len(items), "kept": len(out), "dropped": dropped}


def has_empty_choice_option(question: str) -> bool:
    text = question.replace("\n", " ").upper()
    # 识别两类选项标记：
    # 1) A./A．/A、/A)/A）/A:
    # 2) 裸字母写法，如 "A C"、"A B C D"
    marker_pat = re.compile(r"(?<![A-Z])([A-D])(?:[\.\．、\)）:：]\s*|(?=\s|$))")
    markers = list(marker_pat.finditer(text))
    if len(markers) < 2:
        return False

    labels = [m.group(1) for m in markers]
    # 非连续选项（例如 A C）视为异常
    if labels != sorted(labels) or any(ord(labels[i + 1]) - ord(labels[i]) != 1 for i in range(len(labels) - 1)):
        return True

    for i, m in enumerate(markers):
        start = m.end()
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        seg = text[start:end].strip()
        seg = re.sub(r"^[\s,，;；:：。\.]+", "", seg)
        seg = re.sub(r"[\s,，;；:：。\.]+$", "", seg)
        if not seg:
            return True
    return False


def filter_items_by_option_quality(items: List[QAItem]) -> Tuple[List[QAItem], Dict[str, int]]:
    out: List[QAItem] = []
    dropped = 0
    for item in items:
        # 只要题干出现选项结构且存在空选项，就过滤（不限题型）
        if has_empty_choice_option(item.question):
            dropped += 1
            continue
        out.append(item)
    return out, {"checked": len(items), "kept": len(out), "dropped": dropped}


def extract_unique_single_choice_answer(answer_text: str) -> Optional[str]:
    """
    从单选题答案文本中解析唯一选项（A/B/C/D）。
    若无法唯一确定，则返回 None。
    """
    s = (answer_text or "").strip().upper()
    if not s:
        return None

    # 全角与常见符号归一化
    s = s.replace("Ａ", "A").replace("Ｂ", "B").replace("Ｃ", "C").replace("Ｄ", "D")
    s = s.replace("（", "(").replace("）", ")").replace("【", "[").replace("】", "]")

    # 1) 最强规则：纯字母
    m = re.fullmatch(r"\s*([A-D])\s*", s)
    if m:
        return m.group(1)

    # 2) 常见显式表述
    explicit_pats = [
        r"(?:故选|选|答案(?:是|为)?|正确选项(?:是|为)?)[\s:：]*([A-D])\b",
        r"^[\[\(]?\s*([A-D])\s*[\]\)]?$",
    ]
    cands: List[str] = []
    for pat in explicit_pats:
        for m2 in re.finditer(pat, s):
            cands.append(m2.group(1))
    if cands:
        uniq = sorted(set(cands))
        return uniq[0] if len(uniq) == 1 else None

    # 3) 兜底：去噪后只剩一个选项字母
    compact = re.sub(r"[\s\$\.\。,，;；:：\(\)\[\]{}<>《》“”\"'`_]+", "", s)
    if compact in ("A", "B", "C", "D"):
        return compact

    # 4) 最后兜底：独立字母唯一
    letters = re.findall(r"\b([A-D])\b", s)
    uniq_letters = sorted(set(letters))
    if len(uniq_letters) == 1:
        return uniq_letters[0]
    return None


def filter_single_choice_answer_quality(items: List[QAItem]) -> Tuple[List[QAItem], Dict[str, int]]:
    """
    仅保留 gold_answer 可唯一解析为 A/B/C/D 的单选题。
    同时将单选题 gold_answer 规范化为单字母，降低后续评测歧义。
    """
    out: List[QAItem] = []
    checked_single = 0
    kept_single = 0
    dropped_single = 0
    normalized_single = 0
    for item in items:
        if item.qtype != "单选题":
            out.append(item)
            continue
        checked_single += 1
        parsed = extract_unique_single_choice_answer(item.gold_answer)
        if parsed is None:
            dropped_single += 1
            continue
        if item.gold_answer.strip() != parsed:
            normalized_single += 1
        item.gold_answer = parsed
        kept_single += 1
        out.append(item)
    return out, {
        "checked_single_choice": checked_single,
        "kept_single_choice": kept_single,
        "dropped_single_choice": dropped_single,
        "normalized_single_choice": normalized_single,
    }


def group_items(items: List[QAItem], balance_by: str) -> Dict[Tuple[str, str], List[QAItem]]:
    buckets: Dict[Tuple[str, str], List[QAItem]] = defaultdict(list)
    for x in items:
        key = (x.stage, x.qtype) if balance_by == "stage_type" else ("全部学段", x.qtype)
        buckets[key].append(x)
    return buckets


def allocate_total_even(total: int, buckets: Dict[Tuple[str, str], List[QAItem]]) -> Dict[Tuple[str, str], int]:
    keys = sorted(buckets.keys())
    target = {k: 0 for k in keys}
    remain = total
    active = [k for k in keys if len(buckets[k]) > 0]
    while remain > 0 and active:
        each = max(1, remain // len(active))
        next_active: List[Tuple[str, str]] = []
        progressed = False
        for k in active:
            cap = len(buckets[k]) - target[k]
            if cap <= 0:
                continue
            take = min(each, cap, remain)
            if take > 0:
                target[k] += take
                remain -= take
                progressed = True
            if target[k] < len(buckets[k]):
                next_active.append(k)
            if remain == 0:
                break
        if not progressed:
            break
        active = next_active
    return target


def detect_latex_compiler() -> Optional[str]:
    for name in ("tectonic", "pdflatex", "xelatex", "lualatex"):
        p = shutil.which(name)
        if p:
            return p
    return None


def _mask_code_regions(text: str) -> str:
    fenced = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
    inline = re.compile(r"`[^`\n]*`")
    out = fenced.sub(lambda m: " " * (m.end() - m.start()), text)
    out = inline.sub(lambda m: " " * (m.end() - m.start()), out)
    return out


def extract_formula_segments(markdown_text: str) -> List[FormulaSegment]:
    masked = _mask_code_regions(markdown_text)
    segments: List[FormulaSegment] = []
    for pat, delim in (
        (re.compile(r"(?<!\\)\$\$([\s\S]*?)(?<!\\)\$\$"), "$$"),
        (re.compile(r"\\\(([\s\S]*?)\\\)"), r"\(\)"),
        (re.compile(r"\\\[([\s\S]*?)\\\]"), r"\[\]"),
    ):
        for m in pat.finditer(masked):
            segments.append(FormulaSegment(delimiter=delim, body=m.group(1), start=m.start(), end=m.end()))

    occupied = [False] * len(masked)
    for seg in segments:
        for i in range(seg.start, min(seg.end, len(occupied))):
            occupied[i] = True
    chars = list(masked)
    for i in range(len(chars)):
        if occupied[i]:
            chars[i] = " "
    no_block = "".join(chars)
    for m in re.compile(r"(?<!\\)\$([^\n]*?)(?<!\\)\$").finditer(no_block):
        segments.append(FormulaSegment(delimiter="$", body=m.group(1), start=m.start(), end=m.end()))
    segments.sort(key=lambda x: (x.start, x.end))
    return segments


def compile_markdown_with_pandoc(markdown_text: str, timeout_sec: int = 10) -> bool:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        return True
    try:
        proc = subprocess.run(
            [pandoc, "--from=markdown", "--to=html", "--standalone"],
            input=markdown_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except Exception:
        return False


def compile_formula_with_latex(formula: str, display: bool, latex_bin: str, timeout_sec: int = 10) -> bool:
    body = f"\\[{formula}\\]" if display else f"${formula}$"
    tex_source = (
        "\\documentclass{article}\n"
        "\\usepackage{amsmath,amssymb}\n"
        "\\begin{document}\n"
        f"{body}\n"
        "\\end{document}\n"
    )
    with tempfile.TemporaryDirectory(prefix="sampler_compile_") as td:
        wd = Path(td)
        (wd / "snippet.tex").write_text(tex_source, encoding="utf-8")
        name = Path(latex_bin).name.lower()
        cmd = [latex_bin, "snippet.tex", "--keep-logs", "--synctex"] if name == "tectonic" else [
            latex_bin,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            "snippet.tex",
        ]
        try:
            proc = subprocess.run(cmd, cwd=str(wd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_sec)
            return proc.returncode == 0
        except Exception:
            return False


def check_item_compile_pass(item: QAItem, latex_bin: Optional[str], max_formula_errors: int, cache: Dict[str, bool]) -> bool:
    texts = [item.question, item.gold_answer, item.gold_analyse, item.gold_solve]
    for text in texts:
        s = text.strip()
        if not s:
            continue
        if s in cache:
            ok = cache[s]
        else:
            ok = compile_markdown_with_pandoc(s)
            if ok and latex_bin:
                segs = extract_formula_segments(s)
                err = 0
                for seg in segs:
                    if not compile_formula_with_latex(seg.body, seg.delimiter in ("$$", r"\[\]"), latex_bin):
                        err += 1
                        if err >= max_formula_errors:
                            ok = False
                            break
            cache[s] = ok
        if not ok:
            return False
    return True


class CompileChecker:
    def __init__(self, latex_bin: Optional[str], max_formula_errors: int):
        self.latex_bin = latex_bin
        self.max_formula_errors = max_formula_errors
        self._cache: Dict[str, bool] = {}
        self._lock = threading.Lock()

    def _check_text(self, s: str) -> bool:
        with self._lock:
            cached = self._cache.get(s)
        if cached is not None:
            return cached

        ok = compile_markdown_with_pandoc(s)
        if ok and self.latex_bin:
            segs = extract_formula_segments(s)
            err = 0
            for seg in segs:
                if not compile_formula_with_latex(seg.body, seg.delimiter in ("$$", r"\[\]"), self.latex_bin):
                    err += 1
                    if err >= self.max_formula_errors:
                        ok = False
                        break

        with self._lock:
            self._cache[s] = ok
        return ok

    def check_item(self, item: QAItem) -> bool:
        texts = [item.question, item.gold_answer, item.gold_analyse, item.gold_solve]
        for text in texts:
            s = text.strip()
            if not s:
                continue
            if not self._check_text(s):
                return False
        return True


def _select_bucket_parallel(
    arr: List[QAItem],
    target: int,
    checker: CompileChecker,
    workers: int,
    pbar: Any,
) -> Tuple[List[QAItem], int, int, int]:
    if target <= 0 or not arr:
        return [], 0, 0, 0
    if workers <= 1:
        chosen: List[QAItem] = []
        checked = kept = dropped = 0
        for item in arr:
            if len(chosen) >= target:
                break
            checked += 1
            if checker.check_item(item):
                chosen.append(item)
                kept += 1
                if pbar is not None and hasattr(pbar, "update"):
                    pbar.update(1)
            else:
                dropped += 1
        return chosen, checked, kept, dropped

    chosen: List[QAItem] = []
    checked = kept = dropped = 0
    next_idx = 0
    future_map = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while next_idx < len(arr) and len(future_map) < workers:
            fu = ex.submit(checker.check_item, arr[next_idx])
            future_map[fu] = next_idx
            next_idx += 1

        while future_map and len(chosen) < target:
            done, _ = wait(set(future_map.keys()), return_when=FIRST_COMPLETED)
            done_sorted = sorted(done, key=lambda f: future_map[f])
            for fu in done_sorted:
                idx = future_map.pop(fu)
                ok = fu.result()
                checked += 1
                if ok:
                    kept += 1
                    if len(chosen) < target:
                        chosen.append(arr[idx])
                        if pbar is not None and hasattr(pbar, "update"):
                            pbar.update(1)
                else:
                    dropped += 1

                if next_idx < len(arr) and len(chosen) < target:
                    nf = ex.submit(checker.check_item, arr[next_idx])
                    future_map[nf] = next_idx
                    next_idx += 1

        for fu in future_map:
            fu.cancel()

    return chosen, checked, kept, dropped


def _filter_items_parallel(
    items: List[QAItem],
    checker: CompileChecker,
    workers: int,
    pbar: Any,
    target_total: int,
) -> Tuple[List[QAItem], int, int, int]:
    if workers <= 1:
        out: List[QAItem] = []
        checked = kept = dropped = 0
        for item in items:
            checked += 1
            if checker.check_item(item):
                out.append(item)
                kept += 1
                if pbar is not None and hasattr(pbar, "update") and (target_total <= 0 or kept <= target_total):
                    pbar.update(1)
            else:
                dropped += 1
        return out, checked, kept, dropped

    out: List[QAItem] = []
    checked = kept = dropped = 0
    next_idx = 0
    future_map = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while next_idx < len(items) and len(future_map) < workers:
            fu = ex.submit(checker.check_item, items[next_idx])
            future_map[fu] = next_idx
            next_idx += 1

        while future_map:
            done, _ = wait(set(future_map.keys()), return_when=FIRST_COMPLETED)
            done_sorted = sorted(done, key=lambda f: future_map[f])
            for fu in done_sorted:
                idx = future_map.pop(fu)
                ok = fu.result()
                checked += 1
                if ok:
                    out.append(items[idx])
                    kept += 1
                    if pbar is not None and hasattr(pbar, "update") and (target_total <= 0 or kept <= target_total):
                        pbar.update(1)
                else:
                    dropped += 1
                if next_idx < len(items):
                    nf = ex.submit(checker.check_item, items[next_idx])
                    future_map[nf] = next_idx
                    next_idx += 1

    return out, checked, kept, dropped


def sample_balanced(
    items: List[QAItem],
    seed: int,
    balance_by: str,
    per_stage: Optional[int],
    total: Optional[int],
    compile_check: bool,
    max_formula_errors: int,
    use_progress: bool,
    workers: int,
) -> Tuple[List[QAItem], Dict[Tuple[str, str], Dict[str, int]], Dict[str, Any]]:
    if total is not None and per_stage is not None:
        raise ValueError("使用 total 时，不能同时传 per_stage")
    if total is None and per_stage is None:
        raise ValueError("请至少提供 per_stage 或 total 之一")
    if per_stage is not None and balance_by != "stage_type":
        raise ValueError("per_stage 仅支持在 balance_by=stage_type 下使用")

    rng = random.Random(seed)
    buckets = group_items(items, balance_by)
    latex_bin = detect_latex_compiler() if compile_check else None
    checker = CompileChecker(latex_bin=latex_bin, max_formula_errors=max_formula_errors) if compile_check else None
    checked = kept = dropped = 0

    if per_stage is not None:
        plan = {k: per_stage for k in buckets}
        selected: Dict[Tuple[str, str], List[QAItem]] = {}
        target_total = sum(plan.values())
        pbar = None
        if compile_check:
            pbar = maybe_tqdm(
                [],
                use_progress,
                total=target_total,
                desc="编译通过入选",
                unit="row",
            )
        for k in sorted(buckets.keys()):
            arr = list(buckets[k])
            rng.shuffle(arr)
            if compile_check and checker is not None:
                chosen, c_checked, c_kept, c_dropped = _select_bucket_parallel(
                    arr=arr,
                    target=per_stage,
                    checker=checker,
                    workers=max(1, workers),
                    pbar=pbar,
                )
                checked += c_checked
                kept += c_kept
                dropped += c_dropped
            else:
                chosen = arr[:per_stage]
            selected[k] = chosen
        if pbar is not None and hasattr(pbar, "close"):
            pbar.close()
        sampled = [x for k in sorted(selected.keys()) for x in selected[k]]
        stats = {
            k: {"available": len(buckets[k]), "target": plan[k], "sampled": len(selected[k])}
            for k in sorted(buckets.keys())
        }
        rng.shuffle(sampled)
        mode = "sampling_with_retry" if compile_check else "disabled"
        return sampled, stats, {"mode": mode, "checked": checked, "kept": kept, "dropped": dropped}

    # total 模式
    filtered = items
    mode = "disabled"
    if compile_check:
        mode = "pre_filter_all"
        target_total = int(total or 0)
        pbar = maybe_tqdm(
            [],
            use_progress,
            total=target_total if target_total > 0 else None,
            desc="编译通过入选",
            unit="row",
        )
        ok_items, checked, kept, dropped = _filter_items_parallel(
            items=items,
            checker=checker,  # type: ignore[arg-type]
            workers=max(1, workers),
            pbar=pbar,
            target_total=target_total,
        )
        if hasattr(pbar, "close"):
            pbar.close()
        filtered = ok_items

    buckets2 = group_items(filtered, balance_by)
    plan = allocate_total_even(total or 0, buckets2)
    sampled: List[QAItem] = []
    stats: Dict[Tuple[str, str], Dict[str, int]] = {}
    for k in sorted(buckets2.keys()):
        arr = buckets2[k]
        need = min(plan.get(k, 0), len(arr))
        chosen = rng.sample(arr, need) if need > 0 else []
        sampled.extend(chosen)
        stats[k] = {"available": len(arr), "target": plan.get(k, 0), "sampled": len(chosen)}
    rng.shuffle(sampled)
    return sampled, stats, {"mode": mode, "checked": checked, "kept": kept, "dropped": dropped}


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="数学题数据集抽样构建工具（不含评测）")
    parser.add_argument("--balance-by", choices=["stage_type", "type"], default="stage_type")
    parser.add_argument("--per-stage", type=int, default=None, help="每个学段x题型桶采样数（仅 stage_type）")
    parser.add_argument("--total", type=int, default=None, help="总采样量（与 --per-stage 二选一）")
    parser.add_argument("--used-types", type=str, default="单选题,填空题,解答题")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile-check", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-formula-errors", type=int, default=20)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="编译检查并发线程数")
    parser.add_argument("--ban-keywords", type=str, default="", help="关键词黑名单，逗号分隔")
    parser.add_argument("--ban-keywords-file", type=str, default="", help="关键词黑名单文件（每行一个，#开头注释）")
    parser.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=str, default="outputs/sample_dataset.jsonl")
    parser.add_argument("--report-json", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = {k: Path(v) for k, v in DEFAULT_DATASETS.items()}
    missing = [str(p) for p in datasets.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"缺少数据文件: {missing}")

    used_types = tuple(x.strip() for x in args.used_types.split(",") if x.strip()) or DEFAULT_USED_TYPES
    items = build_items(datasets, used_types, bool(args.show_progress))
    ban_keywords = load_ban_keywords(str(args.ban_keywords), str(args.ban_keywords_file))
    items, keyword_filter_stats = filter_items_by_keywords(items, ban_keywords)
    items, option_quality_filter_stats = filter_items_by_option_quality(items)
    items, single_choice_answer_filter_stats = filter_single_choice_answer_quality(items)

    sampled, stats, compile_stats = sample_balanced(
        items=items,
        seed=int(args.seed),
        balance_by=args.balance_by,
        per_stage=args.per_stage,
        total=args.total,
        compile_check=bool(args.compile_check),
        max_formula_errors=int(args.max_formula_errors),
        use_progress=bool(args.show_progress),
        workers=max(1, int(args.workers)),
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, (x.to_dict() for x in sampled))

    report_path = Path(args.report_json) if str(args.report_json).strip() else out.with_suffix(".report.json")
    report = {
        "seed": int(args.seed),
        "balance_by": args.balance_by,
        "per_stage": args.per_stage,
        "total": args.total,
        "used_types": list(used_types),
        "ban_keywords": ban_keywords,
        "ban_keywords_count": len(ban_keywords),
        "keyword_filter_stats": keyword_filter_stats,
        "option_quality_filter_stats": option_quality_filter_stats,
        "single_choice_answer_filter_stats": single_choice_answer_filter_stats,
        "compile_check_enabled": bool(args.compile_check),
        "compile_check_mode": compile_stats["mode"],
        "compile_filter_stats": {k: v for k, v in compile_stats.items() if k != "mode"},
        "sample_size": len(sampled),
        "bucket_stats": [{"stage": k[0], "type": k[1], **v} for k, v in sorted(stats.items())],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 已生成样本: {out} ({len(sampled)} 条)")
    print(f"[OK] 采样报告: {report_path}")


if __name__ == "__main__":
    main()

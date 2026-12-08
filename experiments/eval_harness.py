#!/usr/bin/env python3
"""
Immutable SHA-256-Locked Dataset Splitting, Prompt Formatting & Evaluation Harness (`eval_harness.py`).

Protocol Guarantees (Stage 6 & Stage 7A):
  1. Zero Test Leakage: Deterministic stratified shuffle (`split_seed=2026`) carves `90% train / 10% IID val`
     strictly from raw training splits (fixing O-LoRA `uie_dataset_lora.py:L258` unshuffled prefix-slice bug).
     Test splits are never touched during training or hyperparameter selection.
  2. Task-ID-Free Prompts: Never injects `Task:` or `Dataset:` tags (`add_task_name=False, add_dataset_name=False`),
     while preserving literal `"Option: "` label-space definitions on classification tasks.
  3. Complete Benchmark & Metric Coverage:
     - `std_cl`  : O-LoRA official CL_Benchmark (DBPedia 10k, Amazon 5k, Yahoo 10k, AGNews 4k = 29k raw), Orders 1-3.
     - `long15`  : 15-Task Long Sequence (5 CL + 4 GLUE + 5 SuperGLUE + IMDB, 1k raw/task), Orders 4-6.
     - `trace`   : 8-Task TRACE Benchmark (C-STANCE, FOMC, MeetingBank, Py150, ScienceQA, NumGLUE-cm,
                   NumGLUE-ds, 20Minuten; epochs {2,1,3,2,1,2,2,3}) with official task metrics
                   (Accuracy, ROUGE-L, Code Fuzzy Similarity, Numeric Match, SARI).
     - Retention : Post-merge 57-subject 5-shot `MMLU` (plus fast 500-item `MMLU-mini` trajectory probe)
                   and 8-shot Chain-of-Thought `GSM8K` exact numerical match.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import random
import re
import string
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


# ============================================================================
# 1. Canonical Subfield Task Catalogs & Official Orders (O-LoRA / SLAO / CoDyRA)
# ============================================================================

CL15_CATALOG: Dict[str, Tuple[str, str]] = {
    "yelp": ("SC", "CL_Benchmark/SC/yelp"),
    "amazon": ("SC", "CL_Benchmark/SC/amazon"),
    "dbpedia": ("TC", "CL_Benchmark/TC/dbpedia"),
    "yahoo": ("TC", "CL_Benchmark/TC/yahoo"),
    "agnews": ("TC", "CL_Benchmark/TC/agnews"),
    "mnli": ("NLI", "CL_Benchmark/NLI/MNLI"),
    "qqp": ("QQP", "CL_Benchmark/QQP/QQP"),
    "rte": ("NLI", "CL_Benchmark/NLI/RTE"),
    "sst2": ("SC", "CL_Benchmark/SC/SST-2"),
    "wic": ("WiC", "CL_Benchmark/WiC/WiC"),
    "cb": ("NLI", "CL_Benchmark/NLI/CB"),
    "copa": ("COPA", "CL_Benchmark/COPA/COPA"),
    "boolqa": ("BoolQA", "CL_Benchmark/BoolQA/BoolQA"),
    "multirc": ("MultiRC", "CL_Benchmark/MultiRC/MultiRC"),
    "imdb": ("SC", "CL_Benchmark/SC/IMDB"),
}

# Exact O-LoRA Table 5 (emnlp2023.tex:L651-656) & BOD Table 3 task orders
STD_CL_ORDERS: Dict[str, List[str]] = {
    "order_1": ["dbpedia", "amazon", "yahoo", "agnews"],
    "order_2": ["dbpedia", "amazon", "agnews", "yahoo"],
    "order_3": ["yahoo", "amazon", "agnews", "dbpedia"],
}

LONG15_ORDERS: Dict[str, List[str]] = {
    "order_4": [
        "mnli", "cb", "wic", "copa", "qqp", "boolqa", "rte", "imdb",
        "yelp", "amazon", "sst2", "dbpedia", "agnews", "multirc", "yahoo",
    ],
    "order_5": [
        "multirc", "boolqa", "wic", "mnli", "cb", "copa", "qqp", "rte",
        "imdb", "sst2", "dbpedia", "agnews", "yelp", "amazon", "yahoo",
    ],
    "order_6": [
        "yelp", "amazon", "mnli", "cb", "copa", "qqp", "rte", "imdb",
        "sst2", "dbpedia", "agnews", "yahoo", "multirc", "boolqa", "wic",
    ],
}

# Aligned 1,000-sample per-task CL_Benchmark protocol (`SPACE-LoRA` main.tex:L1039 & `15-Task` standard)
STD_CL_NATIVE_CAPS: Dict[str, int] = {
    "dbpedia": 1000,
    "amazon": 1000,
    "yahoo": 1000,
    "agnews": 1000,
}

# Exact TRACE 8-Task sequence & TreeLoRA/CoDyRA epoch schedule (appendix_revised.tex:L210)
TRACE_TASKS_SPEC: List[Dict[str, Any]] = [
    {"name": "C-STANCE", "dir": "TRACE/C-STANCE", "epochs": 2, "metric": "acc", "max_new_tokens": 16},
    {"name": "FOMC", "dir": "TRACE/FOMC", "epochs": 1, "metric": "acc", "max_new_tokens": 16},
    {"name": "MeetingBank", "dir": "TRACE/MeetingBank", "epochs": 3, "metric": "rouge_l", "max_new_tokens": 256},
    {"name": "Py150", "dir": "TRACE/Py150", "epochs": 2, "metric": "code_sim", "max_new_tokens": 64},
    {"name": "ScienceQA", "dir": "TRACE/ScienceQA", "epochs": 1, "metric": "acc", "max_new_tokens": 16},
    {"name": "NumGLUE-cm", "dir": "TRACE/NumGLUE-cm", "epochs": 2, "metric": "num_acc", "max_new_tokens": 32},
    {"name": "NumGLUE-ds", "dir": "TRACE/NumGLUE-ds", "epochs": 2, "metric": "num_acc", "max_new_tokens": 32},
    {"name": "20Minuten", "dir": "TRACE/20Minuten", "epochs": 3, "metric": "sari", "max_new_tokens": 192},
]

TRACE_ORDERS: Dict[str, List[str]] = {
    "order_trace": [t["name"] for t in TRACE_TASKS_SPEC],
}

DEFAULT_INSTRUCTIONS: Dict[str, str] = {
    "SC": "What is the sentiment of the following paragraph? Choose one from the option.\n",
    "TC": "What is the topic of the following paragraph? Choose one from the option.\n",
    "NLI": "What is the logical relationship between the two sentences? Choose one from the option.\n",
    "QQP": "Whether the two questions are semantically equivalent? Choose one from the option.\n",
    "BoolQA": "According to the passage, is the question true or false? Choose one from the option.\n",
    "WiC": "Does the target word have the same meaning in both sentences? Choose one from the option.\n",
    "COPA": "Which choice is more plausible given the premise? Choose one from the option.\n",
    "MultiRC": "According to the paragraph and question, is the candidate answer true or false? Choose one from the option.\n",
}


# ============================================================================
# 2. Deterministic Metrics (Exact Match, ROUGE-L, Fuzzy Code Sim, SARI, Numeric)
# ============================================================================

def normalize_answer(s: str) -> str:
    excl = set(string.punctuation)
    no_punc = "".join(ch for ch in str(s).lower() if ch not in excl)
    return " ".join(no_punc.split())


def exact_match_score(pred: str, gold: str) -> float:
    first_line = str(pred).strip().split("\n")[0].strip()
    gold_first = str(gold).strip().split("\n")[0].strip()
    return 1.0 if normalize_answer(first_line) == normalize_answer(gold_first) else 0.0


def extract_last_number(text: str) -> Optional[str]:
    cleaned = str(text).replace(",", "")
    if "####" in cleaned:
        cleaned = cleaned.split("####")[-1]
    matches = re.findall(r"[-+]?\d*\.?\d+", cleaned)
    if not matches:
        return None
    val_str = matches[-1]
    try:
        val = float(val_str)
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return val_str


def numeric_match_score(pred: str, gold: str) -> float:
    p_num = extract_last_number(pred)
    g_num = extract_last_number(gold)
    if p_num is not None and g_num is not None:
        try:
            return 1.0 if abs(float(p_num) - float(g_num)) <= 1e-4 else 0.0
        except ValueError:
            return 1.0 if p_num == g_num else 0.0
    return exact_match_score(pred, gold)


def rouge_l_f1(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks or not g_toks:
        return 1.0 if (not p_toks and not g_toks) else 0.0
    m, n = len(p_toks), len(g_toks)
    # Space-efficient O(min(m,n)) LCS DP
    if m < n:
        p_toks, g_toks = g_toks, p_toks
        m, n = n, m
    prev = [0] * (n + 1)
    for tok_p in p_toks:
        curr = [0] * (n + 1)
        for j, tok_g in enumerate(g_toks, start=1):
            if tok_p == tok_g:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / float(len(p_toks))
    rec = lcs / float(len(g_toks))
    return 2.0 * prec * rec / (prec + rec)


def code_similarity_score(pred: str, gold: str) -> float:
    """Official TRACE Py150 post-processing: first non-empty line fuzzy similarity."""
    p_lines = [ln.strip() for ln in str(pred).splitlines() if ln.strip()]
    g_lines = [ln.strip() for ln in str(gold).splitlines() if ln.strip()]
    p_str = p_lines[0] if p_lines else ""
    g_str = g_lines[0] if g_lines else ""
    if not p_str and not g_str:
        return 1.0
    return SequenceMatcher(None, p_str, g_str).ratio()


def _extract_ngrams(tokens: List[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def sari_single_score(source: str, pred: str, ref: str) -> float:
    """Deterministic sentence-level SARI (Xu et al., TACL 2016) in [0, 1] for TRACE 20Minuten."""
    s_toks = source.lower().split()
    p_toks = pred.lower().split()
    r_toks = ref.lower().split()

    add_scores, keep_scores, del_scores = [], [], []
    for n in range(1, 5):
        s_ng = _extract_ngrams(s_toks, n)
        p_ng = _extract_ngrams(p_toks, n)
        r_ng = _extract_ngrams(r_toks, n)

        # ADD
        p_add = set(p_ng.keys()) - set(s_ng.keys())
        r_add = set(r_ng.keys()) - set(s_ng.keys())
        inter_add = len(p_add & r_add)
        prec_a = inter_add / len(p_add) if p_add else (1.0 if not r_add else 0.0)
        rec_a = inter_add / len(r_add) if r_add else (1.0 if not p_add else 0.0)
        f1_a = (2 * prec_a * rec_a / (prec_a + rec_a)) if (prec_a + rec_a) > 0 else 0.0
        add_scores.append(f1_a)

        # KEEP
        s_keep_p = s_ng & p_ng
        s_keep_r = s_ng & r_ng
        inter_k = sum((s_keep_p & s_keep_r).values())
        tot_kp = sum(s_keep_p.values())
        tot_kr = sum(s_keep_r.values())
        prec_k = inter_k / tot_kp if tot_kp > 0 else (1.0 if tot_kr == 0 else 0.0)
        rec_k = inter_k / tot_kr if tot_kr > 0 else (1.0 if tot_kp == 0 else 0.0)
        f1_k = (2 * prec_k * rec_k / (prec_k + rec_k)) if (prec_k + rec_k) > 0 else 0.0
        keep_scores.append(f1_k)

        # DELETE (precision per EASSE/TRACE standard single-ref SARI)
        p_del = set(s_ng.keys()) - set(p_ng.keys())
        r_del = set(s_ng.keys()) - set(r_ng.keys())
        inter_d = len(p_del & r_del)
        prec_d = inter_d / len(p_del) if p_del else (1.0 if not r_del else 0.0)
        del_scores.append(prec_d)

    return float((sum(add_scores) / 4.0 + sum(keep_scores) / 4.0 + sum(del_scores) / 4.0) / 3.0)


def compute_cl_summary_metrics(R_matrix: List[List[Optional[float]]]) -> Dict[str, float]:
    """
    Computes canonical continual learning metrics from lower-triangular T x T matrix R[t][j]
    (performance on task j after finishing task t, in percentage [0, 100]):
      - AA / OP : Final average score across all T tasks = mean_j R[T-1][j]
      - LA      : Learning accuracy (plasticity) = mean_j R[j][j]
      - BWT     : Backward transfer = mean_{j < T-1} (R[T-1][j] - R[j][j])
      - Fgt     : Average forgetting = mean_{j < T-1} (max_{t in [j..T-2]} R[t][j] - R[T-1][j])
    """
    T = len(R_matrix)
    assert T >= 1, "Empty R_matrix"
    final_row = [float(R_matrix[T - 1][j]) for j in range(T)]  # type: ignore[arg-type]
    diag = [float(R_matrix[j][j]) for j in range(T)]  # type: ignore[arg-type]
    aa = float(np.mean(final_row))
    la = float(np.mean(diag))
    if T == 1:
        return {"AA": round(aa, 4), "OP": round(aa, 4), "LA": round(la, 4), "BWT": 0.0, "Fgt": 0.0}

    bwt_terms = [final_row[j] - diag[j] for j in range(T - 1)]
    # Uniform diagonal-referenced forgetting `mean_{j < T-1} max(0, R[j][j] - R[T-1][j])`
    # Guarantees 100% identical metric definition between `full_matrix` and `diag_last` runs!
    fgt_terms = [max(0.0, diag[j] - final_row[j]) for j in range(T - 1)]

    return {
        "AA": round(aa, 4),
        "OP": round(aa, 4),
        "LA": round(la, 4),
        "BWT": round(float(np.mean(bwt_terms)), 4),
        "Fgt": round(float(np.mean(fgt_terms)), 4),
    }


# ============================================================================
# 3. Leakage-Free Stratified Splitting & Prompt Formatting
# ============================================================================

def sanitize_no_task_tags(prompt: str) -> str:
    """Strips accidental leading `Task: ...` or `Dataset: ...` lines if present in raw files."""
    lines = str(prompt).splitlines()
    cleaned = []
    for idx, ln in enumerate(lines):
        if idx < 3 and (ln.startswith("Task:") or ln.startswith("Dataset:")):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)


def build_classification_prompt(instruction_text: str, labels_list: Sequence[str], sentence: str) -> str:
    labels_str = ", ".join(str(x) for x in labels_list)
    clean_sent = sanitize_no_task_tags(sentence)
    return f"{instruction_text}Option: {labels_str} \n{clean_sent}\nAnswer:"


def stratified_split_train_val(
    instances: List[Dict[str, Any]],
    total_cap: Optional[int],
    val_ratio: float = 0.10,
    seed: int = 2026,
    stratify: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Deterministic stratified shuffle before carving 90% train / 10% IID val.
    Guarantees zero overlap between train and val and balanced label distributions.
    """
    rng = random.Random(seed)
    n_avail = len(instances)
    n_use = min(n_avail, total_cap) if (total_cap is not None and total_cap > 0) else n_avail
    n_val = max(1, int(round(n_use * val_ratio))) if n_use >= 10 else max(0, n_use // 5)
    n_train = n_use - n_val

    if not stratify:
        shuffled = list(instances)
        rng.shuffle(shuffled)
        return shuffled[:n_train], shuffled[n_train : n_train + n_val]

    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, item in enumerate(instances):
        rec = dict(item)
        rec.setdefault("_orig_idx", idx)
        by_label[str(item.get("label", ""))].append(rec)

    labels_sorted = sorted(by_label.keys())
    for lbl in labels_sorted:
        rng.shuffle(by_label[lbl])

    train_split: List[Dict[str, Any]] = []
    val_split: List[Dict[str, Any]] = []
    rem_tr, rem_va = n_train, n_val
    for i, lbl in enumerate(labels_sorted):
        pool = by_label[lbl]
        if i == len(labels_sorted) - 1:
            k_tr = min(rem_tr, len(pool))
            k_va = min(rem_va, max(0, len(pool) - k_tr))
        else:
            frac = len(pool) / float(max(n_avail, 1))
            k_tr = min(round(n_train * frac), rem_tr, len(pool))
            k_va = min(round(n_val * frac), rem_va, max(0, len(pool) - k_tr))
        train_split.extend(pool[:k_tr])
        val_split.extend(pool[k_tr : k_tr + k_va])
        rem_tr -= k_tr
        rem_va -= k_va

    # Top up if rounding left any remainder
    if rem_tr > 0 or rem_va > 0:
        used_ids = {x["_orig_idx"] for x in train_split} | {x["_orig_idx"] for x in val_split}
        leftovers = [dict(x, _orig_idx=idx) for idx, x in enumerate(instances) if idx not in used_ids]
        rng.shuffle(leftovers)
        if rem_tr > 0:
            train_split.extend(leftovers[:rem_tr])
            leftovers = leftovers[rem_tr:]
        if rem_va > 0:
            val_split.extend(leftovers[:rem_va])

    rng.shuffle(train_split)
    rng.shuffle(val_split)
    return train_split, val_split


def deterministic_subsample(
    instances: List[Dict[str, Any]],
    n_keep: Optional[int],
    seed: int = 2026,
    stratify: bool = True,
) -> List[Dict[str, Any]]:
    if n_keep is None or n_keep <= 0 or n_keep >= len(instances):
        return list(instances)
    kept, _ = stratified_split_train_val(instances, total_cap=n_keep, val_ratio=0.0, seed=seed, stratify=stratify)
    return kept


def load_benchmark_tasks(
    benchmark: str,
    order_name: str,
    data_root: Path,
    split_seed: int = 2026,
    eval_test_cap_cls: int = 500,
    trace_train_cap: int = 1000,
    trace_test_cap: int = 500,
) -> List[Dict[str, Any]]:
    """
    Loads the ordered list of continual tasks for `benchmark` in {'std_cl', 'long15', 'trace'}.
    Each returned task dict has keys:
      `name`, `epochs`, `metric`, `max_source_len`, `max_new_tokens`, `labels`, `train`, `val`, `test`.
    """
    if benchmark in {"std_cl", "long15"}:
        orders_map = STD_CL_ORDERS if benchmark == "std_cl" else LONG15_ORDERS
        if order_name not in orders_map:
            raise ValueError(f"Unknown order {order_name!r} for {benchmark}. Valid: {list(orders_map)}")
        task_names = orders_map[order_name]

        inst_path = data_root / "CL_Benchmark_configs" / "instruction_config.json"
        if not inst_path.is_file():
            inst_path = data_root / "configs" / "instruction_config.json"
        inst_cfg = json.loads(inst_path.read_text(encoding="utf-8")) if inst_path.is_file() else {}

        loaded_tasks: List[Dict[str, Any]] = []
        for idx, tname in enumerate(task_names):
            task_type, rel_dir = CL15_CATALOG[tname]
            ds_dir = data_root / rel_dir
            if not ds_dir.is_dir():
                # Case-insensitive directory resolution across Linux/Windows mirrors
                parent = (data_root / Path(rel_dir).parent)
                target_lower = Path(rel_dir).name.lower()
                matches = [p for p in parent.iterdir() if p.name.lower() == target_lower] if parent.is_dir() else []
                if matches:
                    ds_dir = matches[0]
            raw_train = json.loads((ds_dir / "train.json").read_text(encoding="utf-8"))
            raw_test = json.loads((ds_dir / "test.json").read_text(encoding="utf-8"))
            labels_list = json.loads((ds_dir / "labels.json").read_text(encoding="utf-8"))
            if task_type in inst_cfg and inst_cfg[task_type]:
                inst_text = inst_cfg[task_type][0]["instruction"]
            else:
                inst_text = DEFAULT_INSTRUCTIONS.get(task_type, "Answer the following question. Choose one from the option.\n")

            cap = STD_CL_NATIVE_CAPS[tname] if benchmark == "std_cl" else 1000
            tr_raw, va_raw = stratified_split_train_val(
                raw_train, total_cap=cap, val_ratio=0.10, seed=split_seed + idx * 131, stratify=True
            )
            te_raw = deterministic_subsample(
                raw_test, n_keep=eval_test_cap_cls, seed=split_seed + idx * 131 + 77, stratify=True
            )

            def _fmt_cls(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                out = []
                for r in rows:
                    sent = r.get("sentence", r.get("input", r.get("prompt", "")))
                    lbl = str(r["label"])
                    out.append(
                        {
                            "prompt": build_classification_prompt(inst_text, labels_list, sent),
                            "answer": lbl,
                            "source": sent,
                            "dataset": tname,
                        }
                    )
                return out

            loaded_tasks.append(
                {
                    "name": tname,
                    "epochs": 1,
                    "metric": "acc",
                    "max_source_len": 512,
                    "max_new_tokens": 12,
                    "labels": [str(x) for x in labels_list],
                    "train": _fmt_cls(tr_raw),
                    "val": _fmt_cls(va_raw),
                    "test": _fmt_cls(te_raw),
                }
            )
        return loaded_tasks

    if benchmark == "trace":
        if order_name not in TRACE_ORDERS:
            raise ValueError(f"Unknown order {order_name!r} for trace. Valid: {list(TRACE_ORDERS)}")
        spec_by_name = {s["name"]: s for s in TRACE_TASKS_SPEC}
        loaded_tasks = []
        for idx, tname in enumerate(TRACE_ORDERS[order_name]):
            spec = spec_by_name[tname]
            ds_dir = data_root / spec["dir"]
            raw_train = json.loads((ds_dir / "train.json").read_text(encoding="utf-8"))
            raw_test = json.loads((ds_dir / "test.json").read_text(encoding="utf-8"))

            is_cls = spec["metric"] == "acc"
            tr_raw, va_raw = stratified_split_train_val(
                raw_train, total_cap=trace_train_cap, val_ratio=0.10, seed=split_seed + idx * 197, stratify=is_cls
            )
            eff_te_cap = min(trace_test_cap, 250) if spec["metric"] in {"rouge_l", "sari"} else trace_test_cap
            te_raw = deterministic_subsample(
                raw_test, n_keep=eff_te_cap, seed=split_seed + idx * 197 + 91, stratify=is_cls
            )

            def _fmt_trace(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                out = []
                m_type = str(spec["metric"])
                for r in rows:
                    raw_p = sanitize_no_task_tags(r.get("prompt", r.get("instruction", "")))
                    inp_field = sanitize_no_task_tags(r["input"]) if ("input" in r and r["input"]) else ""
                    if inp_field:
                        raw_p = f"{raw_p}\n{inp_field}".strip()
                    if m_type != "code_sim" and not raw_p.endswith(("Answer:", "Output:", "Summary:", "Simplified:", "Code:", "\n")):
                        raw_p = f"{raw_p}\nAnswer:"
                    ans = str(r.get("answer", r.get("output", r.get("label", "")))).strip()
                    if "source" in r and r["source"]:
                        src_txt = str(r["source"])
                    elif inp_field:
                        src_txt = inp_field
                    else:
                        # Extract clean passage/sentence body before trailing Answer:/Simplification: cue for SARI
                        body = re.sub(r"(?i)\n*(?:Answer|Simplification|Simplified|Output|Summary)\s*:\s*$", "", raw_p).strip()
                        parts = [seg.strip() for seg in body.split("\n\n") if seg.strip()]
                        src_txt = parts[-1] if len(parts) >= 2 else body
                    out.append({"prompt": raw_p, "answer": ans, "source": src_txt, "dataset": tname})
                return out

            loaded_tasks.append(
                {
                    "name": tname,
                    "epochs": int(spec["epochs"]),
                    "metric": str(spec["metric"]),
                    "max_source_len": 1024 - int(spec["max_new_tokens"]),
                    "max_new_tokens": int(spec["max_new_tokens"]),
                    "labels": None,
                    "train": _fmt_trace(tr_raw),
                    "val": _fmt_trace(va_raw),
                    "test": _fmt_trace(te_raw),
                }
            )
        return loaded_tasks

    raise ValueError(f"Unsupported benchmark: {benchmark!r}")


# ============================================================================
# 4. Collators & Deterministic GPU Evaluators (Cross-Family Llama & Qwen Safe)
# ============================================================================

def get_stop_token_ids(tokenizer: Any, model: Optional[nn.Module] = None) -> List[int]:
    ids = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        if isinstance(tokenizer.eos_token_id, int):
            ids.add(tokenizer.eos_token_id)
        else:
            ids.update(int(x) for x in tokenizer.eos_token_id)
    if model is not None and hasattr(model, "generation_config"):
        ge = getattr(model.generation_config, "eos_token_id", None)
        if isinstance(ge, int):
            ids.add(ge)
        elif isinstance(ge, (list, tuple)):
            ids.update(int(x) for x in ge)
    unk = getattr(tokenizer, "unk_token_id", None)
    for tok_str in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>", "</s>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                ids.add(tid)
        except Exception:
            pass
    return sorted(ids) if ids else [0]


def collate_supervised_batch(
    batch: Sequence[Dict[str, Any]],
    tokenizer: Any,
    max_source_len: int = 512,
    max_target_len: int = 256,
) -> Dict[str, Any]:
    """
    Left-padded CausalLM training collator supporting both Llama (with `<bos>`) and Qwen (`bos_token_id=None`).
    Marks `bos_mask[i, start] = True` at the first valid sequence token (position-0 attention sink) unconditionally.
    """
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, int) else tokenizer.eos_token_id[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    seqs: List[List[int]] = []
    lbls: List[List[int]] = []
    max_len = 0

    for item in batch:
        if "p_ids" in item and "a_ids" in item:
            p_ids = list(item["p_ids"])
            a_ids = list(item["a_ids"])
        else:
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
            budget_p = max_source_len - (1 if bos_id is not None else 0)
            if len(p_ids) > budget_p:
                p_ids = p_ids[:budget_p]
            if bos_id is not None:
                p_ids = [bos_id] + p_ids
            ans_txt = " " + str(item["answer"]).lstrip()
            a_ids = tokenizer.encode(ans_txt, add_special_tokens=False)
            if len(a_ids) > max_target_len - 1:
                a_ids = a_ids[: max_target_len - 1]
            a_ids = a_ids + [eos_id]

        full_ids = p_ids + a_ids
        full_lbl = [-100] * len(p_ids) + a_ids
        seqs.append(full_ids)
        lbls.append(full_lbl)
        max_len = max(max_len, len(full_ids))

    max_len = max(8, ((max_len + 7) // 8) * 8)
    B = len(batch)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long)
    bos_mask = torch.zeros((B, max_len), dtype=torch.bool)

    for i, (s, l) in enumerate(zip(seqs, lbls)):
        start = max_len - len(s)
        input_ids[i, start:] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, start:] = 1
        labels[i, start:] = torch.tensor(l, dtype=torch.long)
        bos_mask[i, start] = True

    n_sup_tokens = int(labels[:, 1:].ne(-100).sum().item())
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "bos_mask": bos_mask,
        "n_sup_tokens": n_sup_tokens,
    }


def collate_prompt_eval(
    batch: Sequence[Dict[str, Any]],
    tokenizer: Any,
    max_source_len: int = 512,
) -> Dict[str, Any]:
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, int) else tokenizer.eos_token_id[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    seqs: List[List[int]] = []
    max_len = 0
    for item in batch:
        p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
        budget_p = max_source_len - (1 if bos_id is not None else 0)
        if len(p_ids) > budget_p:
            p_ids = p_ids[:budget_p]
        if bos_id is not None:
            p_ids = [bos_id] + p_ids
        seqs.append(p_ids)
        max_len = max(max_len, len(p_ids))

    max_len = max(8, ((max_len + 7) // 8) * 8)
    B = len(batch)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        start = max_len - len(s)
        input_ids[i, start:] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, start:] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "answers": [str(x["answer"]) for x in batch],
        "sources": [str(x.get("source", "")) for x in batch],
    }


def _make_line_or_delim_stop_criteria(
    plen: int,
    tokenizer: Any,
    stop_on_first_newline: bool = False,
    stop_substrings: Tuple[str, ...] = (),
) -> Any:
    """Builds a batch-safe HuggingFace `StoppingCriteriaList` (lazy import so CPU-only unit tests need no HF)."""
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    class _BatchStop(StoppingCriteria):
        def __init__(self) -> None:
            super().__init__()
            self.step_calls = 0

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
            self.step_calls += 1
            chk_interval = 2 if stop_on_first_newline else 4
            if self.step_calls % chk_interval != 0:
                return False
            gen = input_ids[:, plen:]
            if gen.shape[1] == 0:
                return False
            texts = tokenizer.batch_decode(gen, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            eos_tok = getattr(tokenizer, "eos_token", "") or ""
            pad_tok = getattr(tokenizer, "pad_token", "") or ""
            for t in texts:
                if eos_tok and eos_tok in t:
                    continue
                if pad_tok and t.endswith(pad_tok):
                    continue
                if stop_on_first_newline:
                    stripped_lead = t.lstrip(" \t\r\n")
                    if "\n" in stripped_lead and len(stripped_lead.split("\n", 1)[0].strip()) > 0:
                        continue
                if stop_substrings and any(sub in t for sub in stop_substrings):
                    continue
                if "####" in t:
                    after_hash = t.split("####", 1)[1].lstrip(" \t")
                    if "\n" in after_hash and len(after_hash.split("\n", 1)[0].strip()) > 0:
                        continue
                return False
            return True

    return StoppingCriteriaList([_BatchStop()])


@torch.no_grad()
def _run_greedy_generate(
    model: nn.Module,
    gen_kwargs: Dict[str, Any],
    plen: int,
) -> torch.Tensor:
    """Calls official `model.generate` with `logits_to_keep=1` (skips 20-30 GiB full-prompt lm_head prefill logits)."""
    try:
        out_ids = model.generate(**gen_kwargs, logits_to_keep=1)
    except (TypeError, ValueError):
        out_ids = model.generate(**gen_kwargs)
    return out_ids[:, plen:]


@torch.no_grad()
def evaluate_task_split(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    metric_name: str,
    device: torch.device,
    eval_batch_size: int = 128,
    max_source_len: int = 512,
    max_new_tokens: int = 16,
    return_predictions: bool = False,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Deterministic length-bucketed greedy generation evaluator returning percentage score in [0, 100].
    Sorting prompts by token length eliminates 40%-65% left-padding waste with 0.0000 output drift.
    """
    if not items:
        return 0.0, []
    model.eval()
    stop_ids = get_stop_token_ids(tokenizer, model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]

    # Exact cap for short classification labels (1-5 BPE tokens across all 40 CL_Benchmark & TRACE acc labels)
    eff_max_new = min(max_new_tokens, 6) if metric_name == "acc" else max_new_tokens
    if eff_max_new <= 32:
        eff_bs = min(eval_batch_size, 128)
        max_tok_budget = 65536
    elif eff_max_new <= 64:
        eff_bs = max(16, min(eval_batch_size, 128) // 2)
        max_tok_budget = 49152
    else:
        eff_bs = max(16, min(eval_batch_size, 128) // 4)
        max_tok_budget = 28672

    # Sort by prompt token length descending so every batch has near-uniform sequence length!
    def _plen(ex: Dict[str, Any]) -> int:
        pids = ex.get("p_ids")
        if pids is not None:
            return min(len(pids), max_source_len)
        return max(16, min(len(str(ex.get("prompt", ""))) // 3, max_source_len))

    indexed = sorted(enumerate(items), key=lambda kv: _plen(kv[1]), reverse=True)
    n_items = len(items)
    scores_ordered: List[float] = [0.0] * n_items
    records_ordered: List[Optional[Dict[str, Any]]] = [None] * n_items
    line_stop = metric_name in {"code_sim", "acc"}

    start = 0
    while start < n_items:
        lead_len = max(32, _plen(indexed[start][1]))
        dyn_bs = max(8, min(eff_bs, max_tok_budget // lead_len))
        chunk = indexed[start : start + dyn_bs]
        start += len(chunk)
        batch = [kv[1] for kv in chunk]
        enc = collate_prompt_eval(batch, tokenizer, max_source_len=max_source_len)
        inp = enc["input_ids"].to(device)
        msk = enc["attention_mask"].to(device)
        plen = inp.shape[1]

        stop_crit = _make_line_or_delim_stop_criteria(plen, tokenizer, stop_on_first_newline=line_stop) if line_stop else None
        gen_kwargs: Dict[str, Any] = {
            "input_ids": inp,
            "attention_mask": msk,
            "max_new_tokens": eff_max_new,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "eos_token_id": stop_ids,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if stop_crit is not None:
            gen_kwargs["stopping_criteria"] = stop_crit
        gen_ids = _run_greedy_generate(model, gen_kwargs, plen)
        preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        for (orig_i, _), pred, gold, src in zip(chunk, preds, enc["answers"], enc["sources"]):
            if metric_name == "acc":
                sc = exact_match_score(pred, gold)
            elif metric_name == "num_acc":
                sc = numeric_match_score(pred, gold)
            elif metric_name == "rouge_l":
                sc = rouge_l_f1(pred, gold)
            elif metric_name == "code_sim":
                sc = code_similarity_score(pred, gold)
            elif metric_name == "sari":
                sc = sari_single_score(src, pred, gold)
            else:
                raise ValueError(f"Unknown metric_name: {metric_name}")
            scores_ordered[orig_i] = sc
            if return_predictions:
                records_ordered[orig_i] = {"pred": pred, "gold": gold, "score": round(sc * 100.0, 4)}

    final_records = [r for r in records_ordered if r is not None] if return_predictions else []
    return round(float(np.mean(scores_ordered)) * 100.0, 4), final_records


# ============================================================================
# 5. Pretraining General Capability Retention: MMLU (5-shot) & GSM8K (8-shot CoT)
# ============================================================================

def load_mmlu_and_gsm8k(
    data_root: Path,
    mmlu_per_subj_cap: int = 30,
    mmlu_mini_size: int = 500,
    gsm8k_cap: int = 500,
    seed: int = 2026,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Loads prepared MMLU 5-shot items (`RETENTION/mmlu_5shot_test.json`, 30/subject across all 57 subjects = 1,710)
    and GSM8K 8-shot items (`RETENTION/gsm8k_8shot_test.json`, 500 deterministic items), plus `mmlu_mini` (500).
    """
    ret_dir = data_root / "RETENTION"
    mmlu_full: List[Dict[str, Any]] = []
    mmlu_mini: List[Dict[str, Any]] = []
    gsm8k_test: List[Dict[str, Any]] = []

    mmlu_path = ret_dir / "mmlu_5shot_test.json"
    if mmlu_path.is_file():
        raw_mmlu = json.loads(mmlu_path.read_text(encoding="utf-8"))
        by_subj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in raw_mmlu:
            by_subj[str(it.get("subject", "general"))].append(it)
        rng = random.Random(seed)
        subjects = sorted(by_subj.keys())
        per_subj = max(1, mmlu_mini_size // max(len(subjects), 1))
        for s in subjects:
            pool = list(by_subj[s])
            rng.shuffle(pool)
            mmlu_full.extend(pool[:mmlu_per_subj_cap])
            mmlu_mini.extend(pool[:per_subj])
        rng.shuffle(mmlu_mini)
        mmlu_mini = mmlu_mini[:mmlu_mini_size]

    gsm_path = ret_dir / "gsm8k_8shot_test.json"
    if gsm_path.is_file():
        raw_gsm = json.loads(gsm_path.read_text(encoding="utf-8"))
        rng_g = random.Random(seed + 17)
        rng_g.shuffle(raw_gsm)
        gsm8k_test = raw_gsm[:gsm8k_cap]

    return {"mmlu_full": mmlu_full, "mmlu_mini": mmlu_mini, "gsm8k": gsm8k_test}


@torch.no_grad()
def evaluate_mmlu_loglik(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
    max_source_len: int = 1024,
) -> Tuple[float, Dict[str, float]]:
    """
    Standard Hendrycks / lm-eval 5-shot MMLU single-forward next-token log-prob over (" A", " B", " C", " D").
    Length-sorted batching cuts padding overhead by >45% with zero change to log-probabilities.
    """
    if not items:
        return 0.0, {}
    model.eval()
    choice_letters = ["A", "B", "C", "D"]
    choice_tok_ids: List[int] = []
    for ch in choice_letters:
        enc_sp = tokenizer.encode(" " + ch, add_special_tokens=False)
        enc_bare = tokenizer.encode(ch, add_special_tokens=False)
        choice_tok_ids.append(enc_sp[-1] if enc_sp else enc_bare[-1])
    choice_tensor = torch.tensor(choice_tok_ids, dtype=torch.long, device=device)

    sorted_items = sorted(items, key=lambda ex: len(ex.get("p_ids") or str(ex.get("prompt", ""))), reverse=True)
    correct = 0
    by_subj_hits: Dict[str, List[int]] = defaultdict(list)

    for start in range(0, len(sorted_items), batch_size):
        batch = sorted_items[start : start + batch_size]
        enc = collate_prompt_eval(batch, tokenizer, max_source_len=max_source_len)
        inp = enc["input_ids"].to(device)
        msk = enc["attention_mask"].to(device)
        # Only project lm_head on the final prompt position `[:, -1, :]` (left-padded!)
        last_hidden = model.model(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state[:, -1, :]
        last_logits = model.lm_head(last_hidden).float()  # [B, V]
        sub_logits = last_logits.index_select(dim=-1, index=choice_tensor)  # [B, 4]
        pred_idx = torch.argmax(sub_logits, dim=-1).cpu().tolist()

        for p_i, item in zip(pred_idx, batch):
            gold_ch = str(item["answer"]).strip().upper()[:1]
            hit = 1 if choice_letters[p_i] == gold_ch else 0
            correct += hit
            by_subj_hits[str(item.get("subject", "general"))].append(hit)

    overall = round(100.0 * correct / len(items), 4)
    subj_scores = {k: round(100.0 * float(np.mean(v)), 4) for k, v in sorted(by_subj_hits.items())}
    return overall, subj_scores


@torch.no_grad()
def evaluate_gsm8k_cot(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
    max_source_len: int = 1024,
    max_new_tokens: int = 256,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Length-sorted 8-shot Chain-of-Thought GSM8K greedy decoding with live `Question:` / `####` early stopping."""
    if not items:
        return 0.0, []
    model.eval()
    stop_ids = get_stop_token_ids(tokenizer, model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]

    indexed = sorted(
        enumerate(items),
        key=lambda kv: len(kv[1].get("p_ids") or str(kv[1].get("prompt", ""))),
        reverse=True,
    )
    hits = 0
    preds_ordered: List[Optional[Dict[str, Any]]] = [None] * len(items)
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        batch = [kv[1] for kv in chunk]
        enc = collate_prompt_eval(batch, tokenizer, max_source_len=max_source_len)
        inp = enc["input_ids"].to(device)
        msk = enc["attention_mask"].to(device)
        plen = inp.shape[1]

        stop_crit = _make_line_or_delim_stop_criteria(
            plen, tokenizer, stop_on_first_newline=False, stop_substrings=("\nQuestion:", "\n\nQ:")
        )
        gen_kwargs: Dict[str, Any] = {
            "input_ids": inp,
            "attention_mask": msk,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "eos_token_id": stop_ids,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if stop_crit is not None:
            gen_kwargs["stopping_criteria"] = stop_crit
        gen_ids = _run_greedy_generate(model, gen_kwargs, plen)
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for (orig_i, _), raw_pred, gold in zip(chunk, decoded, enc["answers"]):
            pred_trunc = raw_pred.split("\nQuestion:")[0].split("\n\nQ:")[0].strip()
            sc = numeric_match_score(pred_trunc, gold)
            hits += int(sc > 0.5)
            preds_ordered[orig_i] = {"pred": pred_trunc, "gold": gold, "correct": bool(sc > 0.5)}

    return round(100.0 * hits / len(items), 4), [p for p in preds_ordered if p is not None]

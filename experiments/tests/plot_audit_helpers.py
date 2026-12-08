#!/usr/bin/env python3
"""Self-contained AST anti-hardcoding, figure binary, and @evidence tag audit helpers for unit tests."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import struct
from typing import Any

EVIDENCE_TAG_RE = re.compile(
    r"([+-]?\d+\.\d+)(?:[`*\s%]|(?:±|\\pm|\+-)\s*\d+\.\d+)*<!--\s*@evidence:([^#>]+)#([A-Za-z0-9_.-]+)\s*-->"
)
MD_FLOAT_CELL_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?\d+\.\d+(?![A-Za-z0-9_])")

LAYOUT_KWARG_WHITELIST = {
    "figsize", "xlim", "ylim", "zlim", "bbox_to_anchor", "rect", "pad", "wspace", "hspace",
    "width_ratios", "height_ratios", "dashes", "color", "c", "facecolor", "edgecolor",
    "alpha", "margins", "position", "xy", "xytext", "yticks", "xticks", "bins",
    "quantiles", "percentiles", "aspect", "gridspec_kw",
}
LAYOUT_VAR_SUBSTRINGS = (
    "color", "rgb", "rgba", "palette", "cmap", "figsize", "xlim", "ylim", "zlim",
    "tick", "bin", "margin", "ratio", "bbox", "offset", "pos", "alpha", "dash",
    "style", "width", "lw", "zorder", "pad", "grid",
)
LAYOUT_CALL_WHITELIST = {
    "set_xlim", "set_ylim", "set_zlim", "set_xticks", "set_yticks", "subplots",
    "figure", "GridSpec", "subplots_adjust", "linspace", "arange", "logspace",
}


def _is_signed_float_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, float)
    ):
        return True
    return False


def _mark_subtree(root_node: ast.AST, bucket: set[int]) -> None:
    for sub in ast.walk(root_node):
        bucket.add(id(sub))


def _target_is_layout_var(targets: list[ast.AST]) -> bool:
    names: list[str] = []
    for t in targets:
        for sub in ast.walk(t):
            if isinstance(sub, ast.Name):
                names.append(sub.id.lower())
    return bool(names) and all(any(tok in nm for tok in LAYOUT_VAR_SUBSTRINGS) for nm in names)


def scan_plot_script_ast(py_path: Path) -> list[str]:
    src = py_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src, filename=str(py_path))
    except SyntaxError as exc:
        return [f"SyntaxError in plot script {py_path.name}: {exc}"]

    data_load_names = {
        "load", "loads", "read_text", "read_bytes", "open", "read_csv",
        "read_json", "read_parquet", "loadtxt", "genfromtxt", "fromfile",
    }
    has_data_read = False
    whitelisted_ids: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _target_is_layout_var(node.targets):
            _mark_subtree(node.value, whitelisted_ids)
        elif isinstance(node, ast.AnnAssign) and node.value is not None and _target_is_layout_var([node.target]):
            _mark_subtree(node.value, whitelisted_ids)
        elif isinstance(node, ast.keyword) and node.arg in LAYOUT_KWARG_WHITELIST:
            _mark_subtree(node.value, whitelisted_ids)
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in data_load_names:
                has_data_read = True
            if fn_name in LAYOUT_CALL_WHITELIST:
                for arg in node.args:
                    _mark_subtree(arg, whitelisted_ids)
                for kw in node.keywords:
                    _mark_subtree(kw.value, whitelisted_ids)

    seq_float_literals = 0
    dict_float_literals = 0
    for node in ast.walk(tree):
        if id(node) in whitelisted_ids:
            continue
        if isinstance(node, (ast.List, ast.Tuple)):
            floats_in_seq = [elt for elt in node.elts if _is_signed_float_literal(elt)]
            if len(floats_in_seq) >= 3:
                seq_float_literals += len(floats_in_seq)
        elif isinstance(node, ast.Dict):
            str_float_pairs = [
                k for k, v in zip(node.keys, node.values)
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
                and v is not None and _is_signed_float_literal(v)
            ]
            if len(str_float_pairs) >= 3:
                dict_float_literals += len(str_float_pairs)

    issues: list[str] = []
    if not has_data_read:
        issues.append(f"Plot script `{py_path.name}` does not read any external data file.")
    if seq_float_literals >= 3:
        issues.append(f"Plot script `{py_path.name}` contains {seq_float_literals} hardcoded float literals.")
    if dict_float_literals >= 3:
        issues.append(f"Plot script `{py_path.name}` contains {dict_float_literals} hardcoded dict float values.")
    return issues


def check_figure_binary(fig_path: Path) -> list[str]:
    if not fig_path.is_file():
        return [f"Missing figure file: {fig_path}"]
    size = fig_path.stat().st_size
    if size < 256:
        return [f"Figure file {fig_path.name} is suspiciously tiny ({size} bytes)."]

    head = fig_path.read_bytes()[:32]
    suffix = fig_path.suffix.lower()
    if suffix == ".pdf" and not head.startswith(b"%PDF-"):
        return [f"Figure file {fig_path.name} does not have a valid %PDF- header."]
    if suffix == ".png":
        if not head.startswith(b"\x89PNG\r\n\x1a\n"):
            return [f"Figure file {fig_path.name} does not have a valid PNG header."]
        if len(head) >= 24 and head[12:16] == b"IHDR":
            width, height = struct.unpack(">II", head[16:24])
            if width < 200 or height < 120:
                return [f"PNG {fig_path.name} resolution too small ({width}x{height}px)."]
    return []


def resolve_json_keypath(data: Any, keypath: str) -> float:
    cur = data
    for part in keypath.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise KeyError(f"Key segment {part!r} not found in path {keypath!r}")
    if not isinstance(cur, (int, float)) or isinstance(cur, bool):
        raise ValueError(f"Resolved value at {keypath!r} is not numeric: {cur!r}")
    return float(cur)


def count_untagged_markdown_table_rows(text: str) -> tuple[int, list[str]]:
    untagged_examples: list[str] = []
    count = 0
    in_table = False
    seen_sep = False
    for lineno, raw in enumerate(text.splitlines(), start=1):
        s = raw.strip()
        if not s.startswith("|") or s.count("|") < 2:
            in_table = False
            seen_sep = False
            continue
        inner = s.strip("|").strip()
        if re.fullmatch(r"[\s:|=-]+", inner) and "-" in inner:
            in_table = True
            seen_sep = True
            continue
        if not in_table or not seen_sep:
            in_table = True
            continue
        if MD_FLOAT_CELL_RE.search(s) and "@evidence:" not in s:
            count += 1
            if len(untagged_examples) < 5:
                untagged_examples.append(f"L{lineno}: {s[:90]}")
    return count, untagged_examples


def verify_markdown_evidence_tags(
    md_path: Path,
    base_dir: Path,
    require_table_evidence: bool = False,
) -> tuple[int, int, list[str], list[str]]:
    text = md_path.read_text(encoding="utf-8")
    errors: list[str] = []
    warnings: list[str] = []
    checked = 0
    cache: dict[Path, Any] = {}

    for match in EVIDENCE_TAG_RE.finditer(text):
        checked += 1
        shown_val = float(match.group(1))
        rel_file = match.group(2).strip()
        keypath = match.group(3).strip()
        target = (base_dir / rel_file).resolve()
        if not target.is_file():
            alt_target = (md_path.parent / rel_file).resolve()
            if alt_target.is_file():
                target = alt_target
        if not target.is_file():
            errors.append(f"@evidence file missing: {rel_file}")
            continue
        if target not in cache:
            cache[target] = json.loads(target.read_text(encoding="utf-8"))
        try:
            raw_val = resolve_json_keypath(cache[target], keypath)
        except Exception as exc:
            errors.append(f"@evidence key resolution failed for {rel_file}#{keypath}: {exc}")
            continue
        if min(abs(shown_val - raw_val), abs(shown_val - raw_val * 100.0)) > 0.06:
            errors.append(f"@evidence numeric mismatch for {rel_file}#{keypath}: {shown_val} vs {raw_val}")

    untagged_cnt, examples = count_untagged_markdown_table_rows(text)
    if untagged_cnt > 0:
        msg = f"`{md_path.name}` has {untagged_cnt} untagged table rows (e.g. {', '.join(examples[:3])})."
        if require_table_evidence:
            errors.append(msg)
        else:
            warnings.append(msg)
    elif require_table_evidence and checked == 0:
        errors.append(f"`{md_path.name}` contains zero `@evidence:` tags.")

    return checked, untagged_cnt, errors, warnings

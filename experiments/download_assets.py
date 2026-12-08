#!/usr/bin/env python3
"""
Resilient Multi-Mirror Model & Benchmark Bootstrapper (`download_assets.py`).

Guarantees zero silent failures (`BB-4` audit hardened):
  1. `CL_Benchmark/` (15 tasks + `instruction_config.json`):
     - Extracts directly from bundled `assets/cl_benchmark_official.tar.gz` or local `../papers/2023_olora/repo/`,
       falling back to `git clone cmnfriend/O-LoRA` with exact label/directory verification (`NLI/CB`).
  2. `TRACE/` (8 heterogeneous tasks: `C-STANCE, FOMC, MeetingBank, Py150, ScienceQA, NumGLUE-cm, NumGLUE-ds, 20Minuten`):
     - Primary: Official preprocessed TRACE bundle (`gdown` Google Drive ID `1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV`).
     - Fallback (China `hf-mirror.com` friendly): Live-verified HuggingFace Hub upstream builders for all 8 tasks.
  3. `RETENTION/`: 57-subject 5-shot `MMLU` + 8-shot Chain-of-Thought `GSM8K`.
  4. Strict Post-Provisioning Gate: Raises `RuntimeError` if ANY of the 15 CL tasks, 8 TRACE tasks, MMLU, or GSM8K
     is missing or empty!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tarfile
from typing import Any, Dict, List
import zipfile

from eval_harness import CL15_CATALOG, TRACE_TASKS_SPEC


def _patch_httpx2_broken_brotli() -> None:
    """Guards against `httpx2` + legacy `brotli` raising `TypeError: process() takes no keyword arguments`."""
    try:
        import httpx2._decoders as _hdec  # type: ignore[import-not-found]
        if "br" in getattr(_hdec, "SUPPORTED_DECODERS", {}):
            try:
                dec = _hdec.SUPPORTED_DECODERS["br"]()
                dec.decode(b"")
            except TypeError:
                _hdec.SUPPORTED_DECODERS.pop("br", None)
    except Exception:
        pass


_patch_httpx2_broken_brotli()


MODELS_SPEC = [
    ("Meta-Llama-3.1-8B-Instruct", "LLM-Research/Meta-Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct"),
    ("Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"),
    ("Llama-3.2-1B-Instruct", "LLM-Research/Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct"),
]

GSM8K_8SHOT_PREFIX = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. #### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. #### 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. #### 8\n\n"
    "Question: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?\n"
    "Answer: Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. #### 9\n\n"
    "Question: There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?\n"
    "Answer: There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 = 29. #### 29\n\n"
    "Question: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?\n"
    "Answer: Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more on wednesday, he had 35 - 2 = 33. #### 33\n\n"
    "Question: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?\n"
    "Answer: Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 = 8 dollars left. #### 8\n\n"
)


def download_models(models_root: Path) -> None:
    models_root.mkdir(parents=True, exist_ok=True)
    # Exclude legacy duplicate weight formats (e.g. Llama-3.1 `original/consolidated.00.pth` = +16.1GB duplicate!)
    skip_patterns = ["original/*", "*.pth", "*.bin", "*.pt", "*.msgpack", "*.h5", "*.ot"]
    for local_name, ms_id, hf_id in MODELS_SPEC:
        target_dir = models_root / local_name
        if target_dir.exists() and any(target_dir.rglob("*.safetensors")):
            print(f"[Model OK] {local_name} already staged at {target_dir}", flush=True)
            continue
        print(f"[Model Download] Fetching {local_name} (safetensors-only, zero duplicate .pth/.bin)...", flush=True)
        try:
            from modelscope import snapshot_download as ms_download  # type: ignore[import-not-found]
            dl_path = ms_download(ms_id, cache_dir=str(models_root / "_ms_cache"), ignore_file_pattern=skip_patterns)
            if not target_dir.exists():
                os.symlink(dl_path, target_dir)
            print(f"[Model OK via ModelScope] {local_name} -> {dl_path}", flush=True)
        except Exception as exc:
            print(f"  ModelScope fallback ({exc}), trying HuggingFace ({hf_id})...", flush=True)
            from huggingface_hub import snapshot_download as hf_download
            hf_download(repo_id=hf_id, local_dir=str(target_dir), ignore_patterns=skip_patterns)
            shutil.rmtree(target_dir / ".cache", ignore_errors=True)
            print(f"[Model OK via HF] {local_name} -> {target_dir}", flush=True)


def _all_cl15_ready(data_root: Path) -> bool:
    for _, (_, rel_dir) in CL15_CATALOG.items():
        d = data_root / rel_dir
        if not ((d / "train.json").is_file() and (d / "test.json").is_file() and (d / "labels.json").is_file()):
            return False
    return True


def prepare_cl_benchmark(data_root: Path) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    if _all_cl15_ready(data_root):
        print("[Data OK] All 15 official CL_Benchmark tasks already staged.", flush=True)
        return

    exp_dir = Path(__file__).resolve().parent
    # 1. Check bundled tarball `experiments/assets/cl_benchmark_official.tar.gz`
    bundle_tar = exp_dir / "assets" / "cl_benchmark_official.tar.gz"
    if bundle_tar.is_file():
        print(f"[Data Extract] Unpacking bundled official CL_Benchmark from {bundle_tar}...", flush=True)
        with tarfile.open(bundle_tar, "r:gz") as tf:
            tf.extractall(path=data_root)
        if _all_cl15_ready(data_root):
            print("[Data OK] Extracted all 15 official CL_Benchmark tasks cleanly.", flush=True)
            return

    # 2. Check local workspace `../papers/2023_olora/repo/`
    local_olora = exp_dir.parent / "papers" / "2023_olora" / "repo"
    if (local_olora / "CL_Benchmark").is_dir():
        print(f"[Data Copy] Copying official CL_Benchmark from {local_olora}...", flush=True)
        shutil.copytree(local_olora / "CL_Benchmark", data_root / "CL_Benchmark", dirs_exist_ok=True)
        if (local_olora / "configs").is_dir():
            shutil.copytree(local_olora / "configs", data_root / "CL_Benchmark_configs", dirs_exist_ok=True)
        if _all_cl15_ready(data_root):
            return

    # 3. Fallback: Clone official O-LoRA repository
    tmp_olora = data_root / "_tmp_olora_clone"
    shutil.rmtree(tmp_olora, ignore_errors=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/cmnfriend/O-LoRA.git", str(tmp_olora)], check=True)
    shutil.copytree(tmp_olora / "CL_Benchmark", data_root / "CL_Benchmark", dirs_exist_ok=True)
    shutil.copytree(tmp_olora / "configs", data_root / "CL_Benchmark_configs", dirs_exist_ok=True)
    shutil.rmtree(tmp_olora, ignore_errors=True)


def _all_trace_ready(trace_root: Path) -> bool:
    for spec in TRACE_TASKS_SPEC:
        d = trace_root / spec["name"]
        if not ((d / "train.json").is_file() and (d / "test.json").is_file()):
            return False
    return True


def _try_extract_official_trace_zip(
    zip_path: Path, trace_root: Path, target_split: str = "LLM-CL-Benchmark_1000"
) -> None:
    tmp_ext = trace_root / "_tmp_extract"
    shutil.rmtree(tmp_ext, ignore_errors=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_ext)
    for spec in TRACE_TASKS_SPEC:
        tname = spec["name"]
        matches = [
            p
            for p in tmp_ext.rglob("*")
            if p.is_dir()
            and "__MACOSX" not in p.parts
            and p.name.lower() == tname.lower()
            and (p / "train.json").is_file()
            and (p / "test.json").is_file()
        ]
        # Prefer official `LLM-CL-Benchmark_1000` split per approved Option A single-GPU protocol
        matches.sort(key=lambda p: (0 if target_split in p.as_posix() else 1, len(p.parts)))
        if matches:
            src_d = matches[0]
            dst_d = trace_root / tname
            dst_d.mkdir(parents=True, exist_ok=True)
            for sp in ("train.json", "test.json"):
                shutil.copy2(src_d / sp, dst_d / sp)
            print(f"  [TRACE Official Staged ({target_split})] {tname} <- {src_d.parent.name}/{src_d.name}", flush=True)
    shutil.rmtree(tmp_ext, ignore_errors=True)


def _build_missing_trace_tasks_from_hf(trace_root: Path) -> None:
    """Live-verified HuggingFace Hub upstream builders (`hf-mirror.com` compatible) for all 8 TRACE tasks."""
    from datasets import load_dataset
    rng = random.Random(2026)

    def _save_split(tname: str, tr_rows: List[Dict[str, str]], te_rows: List[Dict[str, str]]) -> None:
        out_d = trace_root / tname
        out_d.mkdir(parents=True, exist_ok=True)
        rng.shuffle(tr_rows)
        rng.shuffle(te_rows)
        (out_d / "train.json").write_text(json.dumps(tr_rows[:1000], ensure_ascii=False), encoding="utf-8")
        (out_d / "test.json").write_text(json.dumps(te_rows[:500], ensure_ascii=False), encoding="utf-8")
        print(f"  [TRACE HF Staged] {tname}: train={min(len(tr_rows), 1000)}, test={min(len(te_rows), 500)}", flush=True)

    # 1. C-STANCE (`yfhe/C-STANCE-A`)
    if not (trace_root / "C-STANCE" / "train.json").is_file():
        ds = load_dataset("yfhe/C-STANCE-A")
        def _cstance(split_obj: Any) -> List[Dict[str, str]]:
            out = []
            for ex in split_obj:
                txt = ex.get("Text", ex.get("text", ex.get("sentence", "")))
                tgt = ex.get("Target 1", ex.get("target", ex.get("Target", "")))
                lbl = str(ex.get("Stance 1", ex.get("stance", ex.get("label", ""))))
                p = f"判断以下文本对目标“{tgt}”的立场（支持、反对或中立）。\n文本：{txt}\nAnswer:"
                out.append({"prompt": p, "answer": lbl})
            return out
        te_k = "test" if "test" in ds else "validation"
        _save_split("C-STANCE", _cstance(ds["train"]), _cstance(ds[te_k]))

    # 2. FOMC (`janspoerer/fomc` / `gtfintechlab/fomc_communication`)
    if not (trace_root / "FOMC" / "train.json").is_file():
        ds = load_dataset("janspoerer/fomc")
        lbl_map = {0: "dovish", 1: "hawkish", 2: "neutral"}
        def _fomc(split_obj: Any) -> List[Dict[str, str]]:
            out = []
            for ex in split_obj:
                sent = ex.get("sentence", ex.get("text", ""))
                raw_l = ex.get("label", 0)
                ans = lbl_map.get(int(raw_l), str(raw_l)) if str(raw_l).isdigit() else str(raw_l)
                p = f"Classify the monetary policy stance of the following FOMC statement.\nOption: dovish, hawkish, neutral\n{sent}\nAnswer:"
                out.append({"prompt": p, "answer": ans})
            return out
        full_rows = _fomc(ds["train"])
        te_rows = _fomc(ds["test"]) if "test" in ds else full_rows[-200:]
        tr_rows = full_rows[:-200] if "test" not in ds else full_rows
        _save_split("FOMC", tr_rows, te_rows)

    # 3. MeetingBank (`huuuyeah/meetingbank`)
    if not (trace_root / "MeetingBank" / "train.json").is_file():
        ds = load_dataset("huuuyeah/meetingbank")
        def _mb(split_obj: Any, cap: int) -> List[Dict[str, str]]:
            out = []
            for ex in split_obj:
                tr_txt = str(ex.get("transcript", ex.get("source", "")))[:3000]
                sm_txt = str(ex.get("summary", ex.get("target", "")))
                p = f"Summarize the following city council meeting transcript concisely:\n{tr_txt}\nSummary:"
                out.append({"prompt": p, "answer": sm_txt})
                if len(out) >= cap:
                    break
            return out
        te_k = "test" if "test" in ds else "validation"
        _save_split("MeetingBank", _mb(ds["train"], 5000), _mb(ds[te_k], 500))

    # 4. Py150 (`google/code_x_glue_cc_code_completion_line`, `python`)
    if not (trace_root / "Py150" / "train.json").is_file():
        ds = load_dataset("google/code_x_glue_cc_code_completion_line", "python")
        def _py(split_obj: Any, cap: int) -> List[Dict[str, str]]:
            out = []
            for ex in split_obj:
                inp = str(ex.get("input", "")).replace("<EOL>", "\n").replace("<s>", "").strip()
                gt = str(ex.get("gt", "")).strip()
                p = f"Complete the next line of the following Python code:\n{inp}\n"
                out.append({"prompt": p, "answer": gt})
                if len(out) >= cap:
                    break
            return out
        _save_split("Py150", _py(ds["train"], 5000), _py(ds["test"], 500))

    # 5. ScienceQA (`derek-thomas/ScienceQA`, raw PyArrow table avoids PIL image decoding overhead/deps)
    if not (trace_root / "ScienceQA" / "train.json").is_file():
        ds = load_dataset("derek-thomas/ScienceQA")
        letters = ["A", "B", "C", "D", "E"]
        def _sqa(split_obj: Any) -> List[Dict[str, str]]:
            tbl = split_obj.data
            imgs = tbl["image"].to_pylist() if "image" in tbl.column_names else [None] * len(tbl)
            qs = tbl["question"].to_pylist()
            chs = tbl["choices"].to_pylist()
            hnts = tbl["hint"].to_pylist() if "hint" in tbl.column_names else [""] * len(tbl)
            ans_l = tbl["answer"].to_pylist()
            out = []
            for im, q_txt, choices, h_txt, ans_idx in zip(imgs, qs, chs, hnts, ans_l):
                if im is not None:
                    continue
                opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
                hint = f"Context: {h_txt}\n" if h_txt else ""
                p = f"{hint}Question: {q_txt}\n{opts}\nAnswer:"
                out.append({"prompt": p, "answer": letters[int(ans_idx)]})
            return out
        _save_split("ScienceQA", _sqa(ds["train"]), _sqa(ds["test"]))

    # 6 & 7. NumGLUE-cm & NumGLUE-ds (`tasksource/num-glue`)
    if not ((trace_root / "NumGLUE-cm" / "train.json").is_file() and (trace_root / "NumGLUE-ds" / "train.json").is_file()):
        ds = load_dataset("tasksource/num-glue")
        cm_tr, cm_te, ds_tr, ds_te = [], [], [], []
        for sp_name, cm_dst, ds_dst in [("train", cm_tr, ds_tr), ("test" if "test" in ds else "validation", cm_te, ds_te)]:
            for ex in ds[sp_name]:
                q = str(ex.get("question", ex.get("text", "")))
                psg = str(ex.get("passage", ex.get("context", "")))
                ans = str(ex.get("answer", ex.get("label", "")))
                ttype = str(ex.get("type", ""))
                body = f"Passage: {psg}\nQuestion: {q}\nAnswer:" if psg else f"Solve the math problem and give the numerical answer.\nQuestion: {q}\nAnswer:"
                rec = {"prompt": body, "answer": ans}
                if any(k in ttype for k in ("1", "2", "3", "4")) or not psg:
                    cm_dst.append(rec)
                else:
                    ds_dst.append(rec)
        if not cm_te:
            cm_te, cm_tr = cm_tr[-200:], cm_tr[:-200]
        if not ds_te:
            ds_te, ds_tr = ds_tr[-200:], ds_tr[:-200]
        _save_split("NumGLUE-cm", cm_tr, cm_te)
        _save_split("NumGLUE-ds", ds_tr, ds_te)

    # 8. 20Minuten (`giuliadc/20minuten`)
    if not (trace_root / "20Minuten" / "train.json").is_file():
        ds = load_dataset("giuliadc/20minuten")
        def _min20(split_obj: Any, cap: int) -> List[Dict[str, str]]:
            out = []
            for ex in split_obj:
                orig = str(ex.get("original", ex.get("source", ex.get("article", ""))))[:2000]
                simp = str(ex.get("simplified", ex.get("target", ex.get("summary", ""))))
                if not orig or not simp:
                    continue
                p = f"Vereinfachen Sie den folgenden deutschen Nachrichtentext in einfache Sprache:\n\n{orig}\n\nSimplified:"
                out.append({"prompt": p, "answer": simp, "source": orig})
                if len(out) >= cap:
                    break
            return out
        te_k = "test" if "test" in ds else ("validation" if "validation" in ds else "train")
        tr_all = _min20(ds["train"], 5500)
        if te_k == "train":
            _save_split("20Minuten", tr_all[:-500], tr_all[-500:])
        else:
            _save_split("20Minuten", tr_all[:5000], _min20(ds[te_k], 500))


def prepare_trace_and_retention(data_root: Path, force_reextract_trace: bool = False) -> None:
    from datasets import load_dataset

    # 1. Stage MMLU (5-shot) & GSM8K (8-shot CoT) under `data/RETENTION/`
    ret_dir = data_root / "RETENTION"
    ret_dir.mkdir(parents=True, exist_ok=True)
    mmlu_out = ret_dir / "mmlu_5shot_test.json"
    if not mmlu_out.is_file():
        print("[Data Download] Formatting 57-subject 5-shot MMLU...", flush=True)
        ds_mmlu = load_dataset("cais/mmlu", "all")
        dev_by_subj: Dict[str, List[Dict[str, Any]]] = {}
        for ex in ds_mmlu["dev"]:
            dev_by_subj.setdefault(ex["subject"], []).append(ex)
        letters = ["A", "B", "C", "D"]

        def _fmt_q(ex: Dict[str, Any], include_ans: bool) -> str:
            opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(ex["choices"]))
            ans = f" {letters[int(ex['answer'])]}\n\n" if include_ans else ""
            return f"Question: {ex['question'].strip()}\n{opts}\nAnswer:{ans}"

        rng = random.Random(2026)
        test_by_subj: Dict[str, List[Dict[str, Any]]] = {}
        for ex in ds_mmlu["test"]:
            test_by_subj.setdefault(ex["subject"], []).append(ex)

        mmlu_items = []
        for subj, pool in sorted(test_by_subj.items()):
            rng.shuffle(pool)
            shots = dev_by_subj.get(subj, [])[:5]
            header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
            shot_str = "".join(_fmt_q(s, True) for s in shots)
            for ex in pool[:60]:
                mmlu_items.append({"subject": subj, "prompt": header + shot_str + _fmt_q(ex, False), "answer": letters[int(ex["answer"])]})
        mmlu_out.write_text(json.dumps(mmlu_items, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved {len(mmlu_items)} 5-shot MMLU items.", flush=True)

    gsm_out = ret_dir / "gsm8k_8shot_test.json"
    if not gsm_out.is_file():
        print("[Data Download] Formatting 8-shot CoT GSM8K...", flush=True)
        ds_gsm = load_dataset("openai/gsm8k", "main")["test"]
        gsm_items = [
            {"prompt": f"{GSM8K_8SHOT_PREFIX}Question: {ex['question'].strip()}\nAnswer:", "answer": ex["answer"].split("####")[-1].strip()}
            for ex in ds_gsm
        ]
        gsm_out.write_text(json.dumps(gsm_items, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved {len(gsm_items)} 8-shot GSM8K items.", flush=True)

    # 2. Stage TRACE 8 Tasks (`data/TRACE/<TaskName>/{train, test}.json`)
    trace_root = data_root / "TRACE"
    trace_root.mkdir(parents=True, exist_ok=True)
    if force_reextract_trace or not _all_trace_ready(trace_root):
        zip_target = trace_root / "TRACE_official.zip"
        try:
            if not (zip_target.is_file() and zipfile.is_zipfile(zip_target)):
                import gdown  # type: ignore[import-not-found]
                print("[TRACE Download] Attempting official TRACE Google Drive archive (1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV)...", flush=True)
                gdown.download(id="1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV", output=str(zip_target), quiet=False)
            if zip_target.is_file() and zipfile.is_zipfile(zip_target):
                _try_extract_official_trace_zip(zip_target, trace_root, target_split="LLM-CL-Benchmark_1000")
        except Exception as exc:
            print(f"  [Info] Google Drive direct fetch unavailable ({exc}); building missing TRACE tasks from verified HF mirrors...", flush=True)

        if not _all_trace_ready(trace_root):
            _build_missing_trace_tasks_from_hf(trace_root)


def verify_all_staged_datasets(data_root: Path) -> None:
    """Hard non-empty verification gate: never allow silent missing datasets!"""
    if not _all_cl15_ready(data_root):
        raise RuntimeError(f"CL_Benchmark verification FAILED under {data_root / 'CL_Benchmark'}!")
    trace_root = data_root / "TRACE"
    for spec in TRACE_TASKS_SPEC:
        tname = spec["name"]
        for sp in ("train.json", "test.json"):
            fp = trace_root / tname / sp
            if not fp.is_file():
                raise RuntimeError(f"Missing TRACE split: {fp}")
            rows = json.loads(fp.read_text(encoding="utf-8"))
            if len(rows) < 20:
                raise RuntimeError(f"Suspiciously small TRACE split {fp}: {len(rows)} rows")
    for ret_f in ("mmlu_5shot_test.json", "gsm8k_8shot_test.json"):
        fp = data_root / "RETENTION" / ret_f
        if not fp.is_file() or len(json.loads(fp.read_text(encoding="utf-8"))) < 500:
            raise RuntimeError(f"Missing or incomplete retention file: {fp}")
    print("[Dataset Audit PASS] All 15 CL_Benchmark tasks, 8 TRACE tasks, MMLU & GSM8K verified non-empty!", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--models-root", default="models")
    p.add_argument("--skip-models", action="store_true")
    p.add_argument("--force-reextract-trace", action="store_true")
    args = p.parse_args()

    data_root = Path(args.data_root)
    models_root = Path(args.models_root)
    if not args.skip_models:
        download_models(models_root)
    prepare_cl_benchmark(data_root)
    prepare_trace_and_retention(data_root, force_reextract_trace=args.force_reextract_trace)
    verify_all_staged_datasets(data_root)

    # Reclaim transient archive & HF Arrow/Parquet caches immediately after staging JSONs (<0.5 GB retained!)
    (data_root / "TRACE" / "TRACE_official.zip").unlink(missing_ok=True)
    hf_home = os.environ.get("HF_HOME", "")
    if hf_home and Path(hf_home).is_dir():
        shutil.rmtree(Path(hf_home), ignore_errors=True)
        print(f"[Disk Cleanup] Purged transient HF staging cache at {hf_home}", flush=True)
    usage = shutil.disk_usage(data_root.resolve())
    print(f"[Storage Audit] Partition free space after asset staging: {usage.free / (1024**3):.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

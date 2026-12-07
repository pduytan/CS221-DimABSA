"""Unified Stage 1 & End-to-End Baseline QLoRA pipeline for SemEval-2026 Task 3 (DimASTE).

Modes:
  - e2e        : Day 2 Local Baseline — extracts [{"Aspect", "Opinion", "VA"}]
  - stage1     : Day 3 Stage 1 Must-Have — extracts [{"Aspect", "Opinion"}]
  - stage1_mtl : Day 3/5 Should-Have — mixes Stage 1 (A, O) and auxiliary ST3 (A, Category, O)
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _import_metrics():
    import sys

    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module("02_metrics")


METRICS_MOD = _import_metrics()


SYSTEM_PROMPTS = {
    "e2e": (
        "You are an expert Aspect-Based Sentiment Analysis assistant. "
        "Given a customer review sentence and its domain, extract all explicit "
        "(Aspect, Opinion, VA) triplets where Aspect and Opinion are exact substrings "
        "of the input sentence (or 'NULL' only if implicit), and VA is formatted as "
        "'Valence#Arousal' with real numbers in [1.00, 9.00] (1=very negative/calm, "
        "5=neutral/medium, 9=very positive/excited). "
        'Return ONLY a valid JSON array of objects with keys "Aspect", "Opinion", "VA".'
    ),
    "stage1": (
        "You are an expert Aspect-Based Sentiment Analysis assistant. "
        "Given a customer review sentence and its domain, extract all "
        "(Aspect, Opinion) pairs where Aspect and Opinion are exact substrings "
        "of the input sentence. Include sentiment modifiers in Opinion (e.g., 'a little slow'). "
        'Return ONLY a valid JSON array of objects with keys "Aspect" and "Opinion".'
    ),
    "stage1_mtl": (
        "You are an expert Aspect-Based Sentiment Analysis assistant. "
        "Given a customer review sentence, its domain, and the requested schema, extract all "
        "sentiment tuples using exact substrings of the input sentence. "
        "Include sentiment modifiers in Opinion. Return ONLY a valid JSON array."
    ),
}


def build_user_prompt(domain: str, text: str, task_kind: str) -> str:
    dom_name = "Restaurant" if domain == "eng-rest" else "Laptop"
    if task_kind == "e2e":
        schema = '[{"Aspect": "<exact span>", "Opinion": "<exact span>", "VA": "<V>#<A>"}]'
    elif task_kind == "stage1_quad":
        schema = '[{"Aspect": "<exact span>", "Category": "<ENTITY#ATTRIBUTE>", "Opinion": "<exact span>"}]'
    else:
        schema = '[{"Aspect": "<exact span>", "Opinion": "<exact span>"}]'
    return f"Domain: {dom_name}\nOutput Schema: {schema}\nSentence: {text}"


def load_raw_records(path: Path, domain: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items = obj.get("Quadruplet") or obj.get("Triplet") or []
            records.append(
                {
                    "ID": str(obj["ID"]),
                    "Domain": domain,
                    "Text": str(obj["Text"]),
                    "Items": items,
                }
            )
    return records


def deduplicate_train_items(
    items: list[dict[str, Any]],
    filter_null: bool = True,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deduplicate (Aspect, Opinion) for ST2 (averaging VA), and retain unique ST3 tuples."""
    grouped_va: dict[tuple[str, str], list[tuple[str, str, float, float]]] = defaultdict(list)
    st3_seen: set[tuple[str, str, str]] = set()
    st3_items: list[dict[str, str]] = []

    for it in items:
        a = str(it["Aspect"]).strip()
        o = str(it["Opinion"]).strip()
        c = str(it.get("Category", "")).strip()
        if filter_null and (a.lower() == "null" or o.lower() == "null"):
            continue
        v_s, a_s = str(it["VA"]).split("#")
        key = (a.lower(), o.lower())
        grouped_va[key].append((a, o, float(v_s), float(a_s)))
        if c:
            k3 = (a.lower(), c.upper(), o.lower())
            if k3 not in st3_seen:
                st3_seen.add(k3)
                st3_items.append({"Aspect": a, "Category": c.upper(), "Opinion": o})

    st2_items: list[dict[str, str]] = []
    for _, vals in grouped_va.items():
        a_rep, o_rep = vals[0][0], vals[0][1]
        v_avg = sum(x[2] for x in vals) / len(vals)
        a_avg = sum(x[3] for x in vals) / len(vals)
        st2_items.append(
            {
                "Aspect": a_rep,
                "Opinion": o_rep,
                "VA": f"{v_avg:.2f}#{a_avg:.2f}",
            }
        )
    return st2_items, st3_items


def build_training_examples(
    raw_dir: Path,
    mode: str,
    filter_null_train: bool = True,
    mtl_ratio: float = 0.5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build chat training examples for e2e, stage1, or stage1_mtl."""
    rest = load_raw_records(raw_dir / "eng_restaurant_train_alltasks.jsonl", "eng-rest")
    lap = load_raw_records(raw_dir / "eng_laptop_train_alltasks.jsonl", "eng-lap")

    examples: list[dict[str, Any]] = []
    mtl_pool: list[dict[str, Any]] = []

    for rec in rest + lap:
        st2_items, st3_items = deduplicate_train_items(rec["Items"], filter_null=filter_null_train)
        if not st2_items:
            continue

        if mode == "e2e":
            target_obj = [{"Aspect": it["Aspect"], "Opinion": it["Opinion"], "VA": it["VA"]} for it in st2_items]
            task_kind = "e2e"
            sys_prompt = SYSTEM_PROMPTS["e2e"]
        else:
            target_obj = [{"Aspect": it["Aspect"], "Opinion": it["Opinion"]} for it in st2_items]
            task_kind = "stage1"
            sys_prompt = SYSTEM_PROMPTS[mode]

        examples.append(
            {
                "ID": rec["ID"],
                "Domain": rec["Domain"],
                "Text": rec["Text"],
                "system": sys_prompt,
                "user": build_user_prompt(rec["Domain"], rec["Text"], task_kind),
                "assistant": json.dumps(target_obj, ensure_ascii=False),
            }
        )

        if mode == "stage1_mtl" and st3_items:
            mtl_pool.append(
                {
                    "ID": rec["ID"] + "_mtl",
                    "Domain": rec["Domain"],
                    "Text": rec["Text"],
                    "system": SYSTEM_PROMPTS["stage1_mtl"],
                    "user": build_user_prompt(rec["Domain"], rec["Text"], "stage1_quad"),
                    "assistant": json.dumps(st3_items, ensure_ascii=False),
                }
            )

    rng = random.Random(seed)
    if mode == "stage1_mtl" and mtl_pool:
        n_mtl = min(len(mtl_pool), int(round(len(examples) * mtl_ratio)))
        examples.extend(rng.sample(mtl_pool, n_mtl))
    rng.shuffle(examples)
    return examples


def align_span_to_text(span: str, text: str) -> str | None:
    """Align predicted span back to exact substring of raw text (case- & space-normalized)."""
    s = span.strip().strip('"').strip("'")
    if not s:
        return None
    if s.lower() == "null":
        return "NULL"

    # 1. Exact substring
    if s in text:
        return s

    # 2. Case-insensitive substring
    idx = text.lower().find(s.lower())
    if idx != -1:
        return text[idx : idx + len(s)]

    # 3. Whitespace-stripped character-mapped alignment (handles Penn-Treebank spacing quirks)
    norm_chars: list[str] = []
    orig_indices: list[int] = []
    for i, ch in enumerate(text):
        if not ch.isspace():
            norm_chars.append(ch.lower())
            orig_indices.append(i)
    norm_text = "".join(norm_chars)
    norm_span = re.sub(r"\s+", "", s.lower())
    if not norm_span:
        return None
    pos = norm_text.find(norm_span)
    if pos != -1:
        start_orig = orig_indices[pos]
        end_orig = orig_indices[pos + len(norm_span) - 1]
        # Guard against matching inside middle of a larger word
        left_ok = start_orig == 0 or not text[start_orig - 1].isalnum() or not text[start_orig].isalnum()
        right_ok = (
            end_orig == len(text) - 1
            or not text[end_orig + 1].isalnum()
            or not text[end_orig].isalnum()
        )
        if left_ok and right_ok:
            return text[start_orig : end_orig + 1]
    return None


def parse_json_array(raw_output: str) -> tuple[bool, list[dict[str, Any]]]:
    """Extract JSON array from LLM output, with bracket/object regex fallback."""
    txt = raw_output.strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```$", "", txt)

    # Direct JSON parse or bracket slice
    candidates = [txt]
    lb = txt.find("[")
    rb = txt.rfind("]")
    if lb != -1 and rb > lb:
        candidates.append(txt[lb : rb + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, list):
                return True, [x for x in obj if isinstance(x, dict)]
            if isinstance(obj, dict):
                return True, [obj]
        except json.JSONDecodeError:
            pass

    # Fallback: extract individual {...} objects
    objs: list[dict[str, Any]] = []
    for match in re.finditer(r"\{[^{}]*\}", txt):
        try:
            item = json.loads(match.group(0))
            if isinstance(item, dict) and ("Aspect" in item or "aspect" in item):
                objs.append(item)
        except json.JSONDecodeError:
            continue
    return (len(objs) > 0), objs


def format_raw_items(raw_items: list[dict[str, Any]], mode: str) -> list[dict[str, str]]:
    """Minimal JSON formatting WITHOUT span alignment, NULL filtering, deduplication, or clamping."""
    formatted: list[dict[str, str]] = []
    for item in raw_items:
        raw_a = str(item.get("Aspect") or item.get("aspect") or "").strip()
        raw_o = str(item.get("Opinion") or item.get("opinion") or "").strip()
        if not raw_a or not raw_o:
            continue
        if mode == "e2e":
            va_raw = str(item.get("VA") or item.get("va") or "5.00#5.00").strip()
            try:
                vs, as_ = va_raw.split("#")
                va_str = f"{float(vs):.2f}#{float(as_):.2f}"
            except Exception:
                va_str = "5.00#5.00"
        else:
            va_str = "5.00#5.00"
        formatted.append({"Aspect": raw_a, "Opinion": raw_o, "VA": va_str})
    return formatted


def repair_and_format_items(
    raw_items: list[dict[str, Any]],
    text: str,
    mode: str,
    filter_null_pred: bool = True,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Align spans to raw text, filter NULL/unaligned, deduplicate (A, O), clamp VA."""
    stats = {"raw_items": len(raw_items), "dropped_null": 0, "dropped_unaligned": 0, "dropped_dup": 0}
    repaired: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for item in raw_items:
        raw_a = str(item.get("Aspect") or item.get("aspect") or "").strip()
        raw_o = str(item.get("Opinion") or item.get("opinion") or "").strip()
        if not raw_a or not raw_o:
            stats["dropped_unaligned"] += 1
            continue

        if filter_null_pred and (raw_a.lower() == "null" or raw_o.lower() == "null"):
            stats["dropped_null"] += 1
            continue

        aligned_a = align_span_to_text(raw_a, text)
        aligned_o = align_span_to_text(raw_o, text)
        if aligned_a is None or aligned_o is None:
            stats["dropped_unaligned"] += 1
            continue
        if filter_null_pred and (aligned_a == "NULL" or aligned_o == "NULL"):
            stats["dropped_null"] += 1
            continue

        key = (aligned_a.lower(), aligned_o.lower())
        if key in seen:
            stats["dropped_dup"] += 1
            continue
        seen.add(key)

        out_item: dict[str, str] = {"Aspect": aligned_a, "Opinion": aligned_o}
        if mode == "e2e":
            va_raw = str(item.get("VA") or item.get("va") or "5.00#5.00")
            try:
                vs, as_ = va_raw.split("#")
                v = min(9.0, max(1.0, float(vs)))
                a = min(9.0, max(1.0, float(as_)))
            except Exception:
                v, a = 5.0, 5.0
            out_item["VA"] = f"{v:.2f}#{a:.2f}"
        else:
            out_item["VA"] = "5.00#5.00"
        repaired.append(out_item)

    return repaired, stats


def aggregate_votes(
    vote_runs: list[list[dict[str, str]]],
    mode: str,
) -> list[dict[str, str]]:
    """Majority-vote (A, O) spans across N stochastic runs and average VA if e2e."""
    n = len(vote_runs)
    if n == 1:
        return vote_runs[0]

    min_votes = math.ceil(n / 2)
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_exemplar: dict[tuple[str, str], tuple[str, str]] = {}
    pair_vas: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

    for run_items in vote_runs:
        for it in run_items:
            k = (it["Aspect"].lower(), it["Opinion"].lower())
            pair_counts[k] += 1
            if k not in pair_exemplar:
                pair_exemplar[k] = (it["Aspect"], it["Opinion"])
            if mode == "e2e":
                v_s, a_s = it["VA"].split("#")
                pair_vas[k].append((float(v_s), float(a_s)))

    kept: list[dict[str, str]] = []
    for k, cnt in pair_counts.items():
        if cnt >= min_votes:
            a_str, o_str = pair_exemplar[k]
            if mode == "e2e" and pair_vas[k]:
                v_avg = sum(x[0] for x in pair_vas[k]) / len(pair_vas[k])
                a_avg = sum(x[1] for x in pair_vas[k]) / len(pair_vas[k])
                va_str = f"{v_avg:.2f}#{a_avg:.2f}"
            else:
                va_str = "5.00#5.00"
            kept.append({"Aspect": a_str, "Opinion": o_str, "VA": va_str})
    return kept


def format_chat(tokenizer: Any, system: str, user: str, assistant: str | None = None) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    add_gen = assistant is None
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_gen,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_gen,
        )


class SFTDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]], tokenizer: Any, max_length: int = 512) -> None:
        self.samples: list[dict[str, list[int]]] = []
        skipped = 0
        for ex in examples:
            prompt_str = format_chat(tokenizer, ex["system"], ex["user"], assistant=None)
            full_str = format_chat(tokenizer, ex["system"], ex["user"], assistant=ex["assistant"])
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
            if len(full_ids) > max_length:
                full_ids = full_ids[:max_length]
            prompt_len = min(len(prompt_ids), len(full_ids))
            if prompt_len >= len(full_ids):
                skipped += 1
                continue
            labels = [-100] * prompt_len + full_ids[prompt_len:]
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )
        if skipped:
            print(f"[WARN] Skipped {skipped} truncated samples with empty assistant tokens.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_masks, labels = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attn_masks.append(x["attention_mask"] + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


@torch.no_grad()
def batch_infer_split(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    mode: str,
    batch_size: int = 8,
    max_new_tokens: int = 256,
    num_votes: int = 1,
    temperature: float = 0.6,
    top_p: float = 0.9,
    filter_null_pred: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    sys_prompt = SYSTEM_PROMPTS[mode]
    task_kind = "e2e" if mode == "e2e" else "stage1"
    prompts = [format_chat(tokenizer, sys_prompt, build_user_prompt(r["Domain"], r["Text"], task_kind)) for r in records]

    all_vote_runs: list[list[list[dict[str, str]]]] = [[] for _ in records]
    first_raw_runs: list[list[dict[str, str]]] = [[] for _ in records]
    parse_stats: Counter[str] = Counter()

    for vote_idx in range(num_votes):
        do_sample = num_votes > 1
        for start in range(0, len(records), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_recs = records[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p

            out_ids = model.generate(**enc, **gen_kwargs)
            gen_texts = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)

            for local_i, (rec, raw_out) in enumerate(zip(batch_recs, gen_texts)):
                ok_json, raw_items = parse_json_array(raw_out)
                parse_stats["total_generations"] += 1
                if ok_json:
                    parse_stats["valid_json"] += 1
                if vote_idx == 0:
                    first_raw_runs[start + local_i] = format_raw_items(raw_items, mode=mode)
                repaired, st = repair_and_format_items(
                    raw_items, rec["Text"], mode=mode, filter_null_pred=filter_null_pred
                )
                for k_st, v_st in st.items():
                    parse_stats[k_st] += v_st
                all_vote_runs[start + local_i].append(repaired)

    tokenizer.padding_side = orig_side

    predictions: list[dict[str, Any]] = []
    raw_predictions: list[dict[str, Any]] = []
    for rec, runs, raw_it in zip(records, all_vote_runs, first_raw_runs):
        final_items = aggregate_votes(runs, mode=mode)
        predictions.append({"ID": rec["ID"], "Text": rec["Text"], "Triplet": final_items})
        raw_predictions.append({"ID": rec["ID"], "Text": rec["Text"], "Triplet": raw_it})

    summary = dict(parse_stats)
    tot_gen = max(1, parse_stats["total_generations"])
    summary["valid_json_rate"] = round(parse_stats["valid_json"] / tot_gen, 4)
    return predictions, summary, raw_predictions


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_preds_for_eval(preds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Lowercase Aspect/Opinion/Category in-memory to match load_subtask2_jsonl."""
    normed: list[dict[str, Any]] = []
    for r in preds:
        items = []
        for t in r.get("Triplet", []):
            items.append(
                {
                    "Aspect": str(t["Aspect"]).lower(),
                    "Category": str(t.get("Category", "unknown_category")).lower(),
                    "Opinion": str(t["Opinion"]).lower(),
                    "VA": str(t["VA"]),
                }
            )
        normed.append({"ID": str(r["ID"]), "Text": str(r.get("Text", "")), "Triplet": items})
    return normed


def run_dry_run(raw_dir: Path, mode: str, filter_null_train: bool) -> None:
    print(f"=== DRY RUN: mode={mode}, filter_null_train={filter_null_train} ===")
    t0 = time.time()
    train_ex = build_training_examples(raw_dir, mode=mode, filter_null_train=filter_null_train)
    rest_cnt = sum(1 for x in train_ex if x["Domain"] == "eng-rest" and not x["ID"].endswith("_mtl"))
    lap_cnt = sum(1 for x in train_ex if x["Domain"] == "eng-lap" and not x["ID"].endswith("_mtl"))
    mtl_cnt = sum(1 for x in train_ex if x["ID"].endswith("_mtl"))
    print(f"Built {len(train_ex)} training examples in {time.time() - t0:.2f}s (rest={rest_cnt}, lap={lap_cnt}, mtl={mtl_cnt})")
    print("Sample user prompt:\n", train_ex[0]["user"])
    print("Sample assistant JSON:\n", train_ex[0]["assistant"])

    # Verify zero duplicate (A, O) and zero NULL when filter_null_train=True
    for ex in train_ex:
        if ex["ID"].endswith("_mtl"):
            continue
        arr = json.loads(ex["assistant"])
        keys = [(it["Aspect"].lower(), it["Opinion"].lower()) for it in arr]
        assert len(keys) == len(set(keys)), f"Duplicate key in {ex['ID']}"
        if filter_null_train:
            assert all(a != "null" and o != "null" for a, o in keys), f"NULL leak in {ex['ID']}"

    # Stress test JSON parsing, Span Validation & Repair, and Voting
    raw_text = "Granted , the battery life is fairly low , and it's big for a laptop !"
    noisy_llm_1 = (
        '```json\n[\n'
        '  {"Aspect": "BATTERY LIFE", "Opinion": "fairly low", "VA": "3.75#6.00"},\n'
        '  {"Aspect": "battery life", "Opinion": "fairly low", "VA": "9.90#0.10"},\n'
        '  {"Aspect": "NULL", "Opinion": "great", "VA": "7.00#7.00"},\n'
        '  {"Aspect": "hallucinated", "Opinion": "bad", "VA": "2.00#5.00"}\n'
        ']\n```'
    )
    noisy_llm_2 = '[{"Aspect": "battery life", "Opinion": "fairly low", "VA": "3.95#6.20"}, {"Aspect": "laptop", "Opinion": "big", "VA": "4.50#6.50"}]'
    noisy_llm_3 = '[{"Aspect": "battery life", "Opinion": "fairly low", "VA": "4.00#6.10"}]'

    runs = []
    for raw_out in (noisy_llm_1, noisy_llm_2, noisy_llm_3):
        ok, items = parse_json_array(raw_out)
        assert ok
        raw_fmt = format_raw_items(items, mode=mode)
        rep, st = repair_and_format_items(items, raw_text, mode=mode, filter_null_pred=True)
        assert len(raw_fmt) >= len(rep)
        runs.append(rep)
        print("  Parsed+Repaired:", rep, st)
    voted = aggregate_votes(runs, mode=mode)
    print("  Voted (N=3):", voted)

    # Check Penn-Treebank whitespace alignment & case-normalized epoch eval
    ptb_text = "ca n ' t wait , this unit is ` ` pretty ` ` ."
    assert align_span_to_text("pretty", ptb_text) == "pretty"
    assert align_span_to_text("ca n't", ptb_text) == "ca n ' t"
    g_mock = [{"ID": "x1", "Text": "Food is Great", "Triplet": [{"Aspect": "food", "Opinion": "great", "VA": "7.50#7.25"}]}]
    p_mock = [{"ID": "x1", "Text": "Food is Great", "Triplet": [{"Aspect": "Food", "Opinion": "Great", "VA": "7.50#7.25"}]}]
    m_chk = METRICS_MOD.evaluate_subtask2(g_mock, normalize_preds_for_eval(p_mock))
    assert abs(m_chk["Exact_F1"] - 1.0) < 1e-9, f"Case normalization check failed: {m_chk}"
    print("[DRY RUN PASS] All dataset, parser, span alignment, dedup, voting, and eval normalization checks passed!")


def train_and_eval(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    root = Path(__file__).resolve().parent.parent
    raw_dir = Path(args.raw_dir) if args.raw_dir else (root / "data" / "raw")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        run_dry_run(raw_dir, args.mode, filter_null_train=not args.keep_null_train)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    has_native_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    print(f"Using model={args.model_name}, mode={args.mode}, compute_dtype={compute_dtype}, infer_only={args.infer_only}")

    best_adapter_dir = Path(args.adapter_dir) if args.adapter_dir else (out_dir / "best_adapter")
    tok_source = best_adapter_dir if (args.infer_only and best_adapter_dir.exists()) else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    dev_rest = load_raw_records(raw_dir / "eng_restaurant_dev_task2.jsonl", "eng-rest")
    dev_lap = load_raw_records(raw_dir / "eng_laptop_dev_task2.jsonl", "eng-lap")
    gold_dev_rest = METRICS_MOD.load_subtask2_jsonl(raw_dir / "eng_restaurant_dev_task2.jsonl", is_gold=True)
    gold_dev_lap = METRICS_MOD.load_subtask2_jsonl(raw_dir / "eng_laptop_dev_task2.jsonl", is_gold=True)
    history: list[dict[str, Any]] = []

    if not args.infer_only:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        train_examples = build_training_examples(
            raw_dir,
            mode=args.mode,
            filter_null_train=not args.keep_null_train,
            mtl_ratio=args.mtl_ratio,
            seed=args.seed,
        )
        train_ds = SFTDataset(train_examples, tokenizer, max_length=args.max_seq_len)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=make_collate_fn(tokenizer.pad_token_id),
        )

        total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
        warmup_steps = max(1, int(total_steps * 0.05))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        best_score = -1.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            model.config.use_cache = False
            running_loss = 0.0
            t_ep = time.time()
            optimizer.zero_grad()

            for step_i, batch in enumerate(train_loader, start=1):
                batch = {k: v.to(model.device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    out = model(**batch)
                    loss = out.loss / args.grad_accum
                loss.backward()
                running_loss += out.loss.item()

                if step_i % args.grad_accum == 0 or step_i == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                if step_i % 200 == 0 or step_i == len(train_loader):
                    print(
                        f"Epoch {epoch}/{args.epochs} | step {step_i}/{len(train_loader)} "
                        f"| avg_loss={running_loss / step_i:.4f} | elapsed={time.time() - t_ep:.1f}s"
                    )

            pred_rest, st_rest, _ = batch_infer_split(
                model, tokenizer, dev_rest, mode=args.mode, batch_size=args.eval_batch_size, num_votes=1
            )
            pred_lap, st_lap, _ = batch_infer_split(
                model, tokenizer, dev_lap, mode=args.mode, batch_size=args.eval_batch_size, num_votes=1
            )
            m_rest = METRICS_MOD.evaluate_subtask2(gold_dev_rest, normalize_preds_for_eval(pred_rest))
            m_lap = METRICS_MOD.evaluate_subtask2(gold_dev_lap, normalize_preds_for_eval(pred_lap))
            select_metric = "cF1" if args.mode == "e2e" else "Exact_F1"
            avg_score = 0.5 * (m_rest[select_metric] + m_lap[select_metric])

            ep_log = {
                "epoch": epoch,
                "train_loss": round(running_loss / len(train_loader), 4),
                "dev_rest_cF1": round(m_rest["cF1"], 4),
                "dev_rest_Exact_F1": round(m_rest["Exact_F1"], 4),
                "dev_lap_cF1": round(m_lap["cF1"], 4),
                "dev_lap_Exact_F1": round(m_lap["Exact_F1"], 4),
                "valid_json_rest": st_rest["valid_json_rate"],
                "valid_json_lap": st_lap["valid_json_rate"],
                "avg_select_score": round(avg_score, 4),
            }
            history.append(ep_log)
            print(f"[DEV EVAL EPOCH {epoch}] {json.dumps(ep_log)}")

            if avg_score > best_score:
                best_score = avg_score
                model.save_pretrained(best_adapter_dir)
                tokenizer.save_pretrained(best_adapter_dir)
                print(f"[SAVED BEST] {best_adapter_dir} ({select_metric}={best_score:.4f})")

        del model
        torch.cuda.empty_cache()

    # Load best adapter for final inference (supports voting N>=1 and logs raw vs repaired)
    from peft import PeftModel

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    best_model = PeftModel.from_pretrained(base_model, best_adapter_dir)

    prefix = args.output_prefix or ""
    final_summary: dict[str, Any] = {
        "mode": args.mode,
        "model_name": args.model_name,
        "num_votes": args.num_votes,
        "output_prefix": prefix,
        "history": history,
        "dev": {},
        "test": {},
    }

    def _eval_and_save(split_key: str, dom: str, recs: list[dict[str, Any]], gold_eval: list[dict[str, Any]]) -> None:
        preds, pstats, raw_preds = batch_infer_split(
            best_model, tokenizer, recs, mode=args.mode, batch_size=args.eval_batch_size, num_votes=args.num_votes
        )
        pred_out = [
            {"ID": r["ID"], "Text": r["Text"], "Triplet": [{"Aspect": t["Aspect"], "Opinion": t["Opinion"], "VA": t["VA"]} for t in r["Triplet"]]}
            for r in preds
        ]
        out_path = out_dir / f"{prefix}{split_key}_pred_{dom}.jsonl"
        save_jsonl(out_path, pred_out)
        eval_res = METRICS_MOD.evaluate_subtask2(gold_eval, METRICS_MOD.load_subtask2_jsonl(out_path, is_gold=False))

        raw_out_path = out_dir / f"{prefix}{split_key}_raw_pred_{dom}.jsonl"
        save_jsonl(raw_out_path, raw_preds)
        raw_res = METRICS_MOD.evaluate_subtask2(gold_eval, METRICS_MOD.load_subtask2_jsonl(raw_out_path, is_gold=False))
        final_summary[split_key][dom] = {
            "metrics": eval_res,
            "metrics_raw": raw_res,
            "parse_stats": pstats,
        }

    for dom, dev_recs, gold_dev in [
        ("eng_restaurant", dev_rest, gold_dev_rest),
        ("eng_laptop", dev_lap, gold_dev_lap),
    ]:
        _eval_and_save("dev", dom, dev_recs, gold_dev)

    if args.eval_test:
        for dom in ("eng_restaurant", "eng_laptop"):
            test_path = raw_dir / f"{dom}_test_task2.jsonl"
            test_recs = load_raw_records(test_path, "eng-rest" if "rest" in dom else "eng-lap")
            gold_test = METRICS_MOD.load_subtask2_jsonl(test_path, is_gold=True)
            _eval_and_save("test", dom, test_recs, gold_test)

    summary_path = out_dir / f"{prefix}metrics_summary.json"
    summary_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved all outputs and {summary_path.name} to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["e2e", "stage1", "stage1_mtl"], default="e2e")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--raw_dir", default=None)
    parser.add_argument("--output_dir", default="outputs/e2e_baseline")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--mtl_ratio", type=float, default=0.5)
    parser.add_argument("--num_votes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep_null_train", action="store_true")
    parser.add_argument("--eval_test", action="store_true")
    parser.add_argument("--infer_only", action="store_true")
    parser.add_argument("--adapter_dir", default=None)
    parser.add_argument("--output_prefix", default="")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    train_and_eval(args)


if __name__ == "__main__":
    main()

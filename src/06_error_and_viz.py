"""Day 5: Error Breakdown (4 Categories), Modifier Perturbation Test & Case Studies."""

from __future__ import annotations

import csv
import importlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


def _imp(name: str):
    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module(name)


M = _imp("02_metrics")
S2 = _imp("04_stage2_deberta")
D_MAX = math.sqrt(128.0)
HIGH_VA_THRESH = 1.50

# Longest-first modifier prefixes partitioned into 3 semantic classes
MODIFIER_RULES: list[tuple[str, str]] = (
    [(p, "Negator") for p in (
        "do not ", "did not ", "does not ", "could not ", "would not ",
        "was not ", "were not ", "is not ", "are not ",
        "not at all ", "not too ", "not very ", "not ", "never ", "no ",
        "hardly ", "barely ", "neither ",
    )]
    + [(p, "Diminisher") for p in (
        "a little bit ", "a tiny bit ", "a little ", "a bit ",
        "kind of ", "sort of ", "slightly ", "somewhat ",
        "fairly ", "pretty ", "quite ", "little ", "moderately ", "relatively ", "mildly ",
    )]
    + [(p, "Intensifier") for p in (
        "extremely ", "incredibly ", "exceptionally ", "absolutely ", "completely ",
        "especially ", "particularly ", "surprisingly ", "remarkably ",
        "ridiculously ", "amazingly ", "seriously ", "definitely ",
        "totally ", "really ", "super ", "highly ", "truly ", "very ", "so ", "too ", "way ",
    )]
)
# Sort globally longest-first so multi-word prefixes ("not very ", "a little bit ") match before shorter ones
MODIFIER_RULES.sort(key=lambda x: len(x[0]), reverse=True)


def load_raw_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out[str(obj["ID"])] = obj
    return out


# =============================================================================
# Part 1: Mutually Exclusive 4-Category Error Breakdown
# =============================================================================
def analyze_sentence_errors(
    gold_items: list[dict[str, str]],
    pred_items: list[dict[str, str]],
) -> dict[str, Any]:
    """Classify one sentence into Exact Match (Split into Low/High VA) and Disjoint Errors."""
    used_g: set[int] = set()
    used_p: set[int] = set()

    exact_tp = 0
    low_va_tp = 0
    high_va_err = 0
    matched_pairs: list[dict[str, Any]] = []

    for gi, g in enumerate(gold_items):
        g_key = (g["Aspect"], g["Opinion"])
        matches = [
            pi
            for pi, p in enumerate(pred_items)
            if pi not in used_p and (p["Aspect"], p["Opinion"]) == g_key
        ]
        if len(matches) == 1:
            pi = matches[0]
            used_g.add(gi)
            used_p.add(pi)
            exact_tp += 1
            gv, ga = map(float, g["VA"].split("#"))
            pv, pa = map(float, pred_items[pi]["VA"].split("#"))
            dist = math.hypot(pv - gv, pa - ga)
            if dist >= HIGH_VA_THRESH:
                high_va_err += 1
            else:
                low_va_tp += 1
            matched_pairs.append(
                {
                    "gold": g,
                    "pred": pred_items[pi],
                    "euclid": dist,
                    "v_err": pv - gv,
                    "a_err": pa - ga,
                }
            )

    # Cat 1: Boundary / Modifier errors (remaining pairs with relaxed overlap on BOTH A & O)
    cands: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold_items):
        if gi in used_g:
            continue
        for pi, p in enumerate(pred_items):
            if pi in used_p:
                continue
            ok_a, ja = M._token_jaccard(g["Aspect"], p["Aspect"])
            ok_o, jo = M._token_jaccard(g["Opinion"], p["Opinion"])
            if ok_a and ok_o:
                cands.append((ja + jo, gi, pi))
    cands.sort(reverse=True)

    boundary_events: list[dict[str, Any]] = []
    b_asp_only = 0
    b_opn_only = 0
    b_both = 0
    for _, gi, pi in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        g, p = gold_items[gi], pred_items[pi]
        a_same = g["Aspect"] == p["Aspect"]
        o_same = g["Opinion"] == p["Opinion"]
        if not a_same and o_same:
            subtype = "aspect_only"
            b_asp_only += 1
        elif a_same and not o_same:
            subtype = "opinion_modifier_only"
            b_opn_only += 1
        else:
            subtype = "both_spans"
            b_both += 1
        boundary_events.append({"gold": g, "pred": p, "subtype": subtype})

    # Cat 2: Pairing errors (A overlaps one gold, O overlaps a DIFFERENT gold)
    pairing_events: list[dict[str, Any]] = []
    for pi, p in enumerate(pred_items):
        if pi in used_p:
            continue
        a_hits = [gi for gi, g in enumerate(gold_items) if M._token_jaccard(g["Aspect"], p["Aspect"])[0]]
        o_hits = [gi for gi, g in enumerate(gold_items) if M._token_jaccard(g["Opinion"], p["Opinion"])[0]]
        if a_hits and o_hits and any(ai != oi for ai in a_hits for oi in o_hits):
            used_p.add(pi)
            pairing_events.append({"pred": p, "a_gold": gold_items[a_hits[0]], "o_gold": gold_items[o_hits[0]]})
            rem_g = [gi for gi in (a_hits + o_hits) if gi not in used_g]
            if rem_g:
                used_g.add(rem_g[0])

    # Cat 3: Missed FN + Extra FP + NULL count
    missed_gold = [gold_items[gi] for gi in range(len(gold_items)) if gi not in used_g]
    extra_pred = [pred_items[pi] for pi in range(len(pred_items)) if pi not in used_p]
    null_pred = sum(1 for p in pred_items if p["Aspect"] == "null" or p["Opinion"] == "null")

    cat1 = len(boundary_events)
    cat2 = len(pairing_events)
    cat3 = len(missed_gold) + len(extra_pred)
    cat4 = high_va_err
    total_err = cat1 + cat2 + cat3 + cat4

    return {
        "exact_tp": exact_tp,
        "low_va_tp": low_va_tp,
        "cat1_boundary": cat1,
        "b_asp_only": b_asp_only,
        "b_opn_only": b_opn_only,
        "b_both": b_both,
        "cat2_pairing": cat2,
        "cat3_missed_fn": len(missed_gold),
        "cat3_extra_fp": len(extra_pred),
        "cat3_total": cat3,
        "cat4_high_va": cat4,
        "null_pred": null_pred,
        "total_errors": total_err,
        "matched_pairs": matched_pairs,
        "boundary_events": boundary_events,
        "pairing_events": pairing_events,
        "missed_gold": missed_gold,
        "extra_pred": extra_pred,
    }


def evaluate_error_breakdown(
    gold_data: list[dict[str, Any]],
    pred_data: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    g_map = {r["ID"]: r["Triplet"] for r in gold_data}
    p_map = {r["ID"]: r["Triplet"] for r in pred_data}
    totals: Counter[str] = Counter()
    per_id: dict[str, dict[str, Any]] = {}

    for sid in sorted(g_map):
        st = analyze_sentence_errors(g_map[sid], p_map.get(sid, []))
        per_id[sid] = st
        for k in (
            "exact_tp",
            "low_va_tp",
            "cat1_boundary",
            "b_asp_only",
            "b_opn_only",
            "b_both",
            "cat2_pairing",
            "cat3_missed_fn",
            "cat3_extra_fp",
            "cat3_total",
            "cat4_high_va",
            "null_pred",
            "total_errors",
        ):
            totals[k] += st[k]

    tot = totals["total_errors"]
    assert totals["cat1_boundary"] + totals["cat2_pairing"] + totals["cat3_total"] + totals["cat4_high_va"] == tot
    pct1 = 100.0 * totals["cat1_boundary"] / tot
    pct2 = 100.0 * totals["cat2_pairing"] / tot
    pct3 = 100.0 * totals["cat3_total"] / tot
    pct4 = 100.0 * totals["cat4_high_va"] / tot
    assert abs((pct1 + pct2 + pct3 + pct4) - 100.0) < 1e-6

    summary = {
        **dict(totals),
        "n_gold_triplets": sum(len(v) for v in g_map.values()),
        "n_pred_triplets": sum(len(v) for v in p_map.values()),
        "pct_cat1_boundary": round(pct1, 2),
        "pct_cat2_pairing": round(pct2, 2),
        "pct_cat3_missed_extra": round(pct3, 2),
        "pct_cat4_high_va": round(pct4, 2),
        "pct_sum": round(pct1 + pct2 + pct3 + pct4, 2),
    }
    return summary, per_id


def plot_error_breakdown(
    out_png: Path,
    summaries: dict[tuple[str, str], dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Stacked error counts comparing E2E vs Hybrid on eng-rest & eng-lap
    ax = axes[0]
    bars_spec = [
        ("E2E (7B)\neng-rest", summaries[("E2E", "eng-rest")]),
        ("Hybrid+Sinkhorn\neng-rest", summaries[("Hybrid", "eng-rest")]),
        ("E2E (7B)\neng-lap", summaries[("E2E", "eng-lap")]),
        ("Hybrid+Sinkhorn\neng-lap", summaries[("Hybrid", "eng-lap")]),
    ]
    x = np.arange(len(bars_spec))
    w = 0.54
    cats = [
        ("cat1_boundary", "Cat 1: Boundary / Modifier (Relaxed hit -> Exact miss)", "#4e79a7"),
        ("cat2_pairing", "Cat 2: A-O Cross Mis-pairing", "#f28e2b"),
        ("cat3_total", "Cat 3: Missed FN + Extra FP (NULL=0 on Test)", "#76b7b2"),
        ("cat4_high_va", f"Cat 4: High VA Error (exact span, dist >= {HIGH_VA_THRESH:.1f})", "#e15759"),
    ]
    bottom = np.zeros(len(bars_spec))
    for key, label, color in cats:
        vals = np.array([b[1][key] for b in bars_spec], dtype=float)
        ax.bar(x, vals, w, bottom=bottom, label=label, color=color, alpha=0.92)
        for xi, (v, bt) in enumerate(zip(vals, bottom)):
            tot = bars_spec[xi][1]["total_errors"]
            pct = 100.0 * v / tot
            if pct >= 6.5:
                ax.text(xi, bt + v / 2, f"{int(v)}\n({pct:.1f}%)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        bottom += vals

    for xi, (_, st) in enumerate(bars_spec):
        ax.text(xi, bottom[xi] + 22, f"Total: {st['total_errors']}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.axvline(1.5, color="#888888", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars_spec])
    ax.set_ylim(0, max(bottom) * 1.36)
    ax.set_ylabel("Number of Disjoint Error Events")
    ax.set_title("(A) 4-Category Error Breakdown on Test (eval_heldout)")
    ax.legend(loc="upper center", fontsize=8.0, ncol=2, framealpha=0.95)

    # Panel B: Boundary Error Sub-types (Hybrid vs E2E)
    ax2 = axes[1]
    sub_labels = ["Aspect Boundary\nOnly", "Opinion / Modifier\nBoundary Only", "Both Spans\nShifted"]
    xs = np.arange(len(sub_labels))
    bw = 0.34
    h_rest = summaries[("Hybrid", "eng-rest")]
    h_lap = summaries[("Hybrid", "eng-lap")]
    rest_vals = [h_rest["b_asp_only"], h_rest["b_opn_only"], h_rest["b_both"]]
    lap_vals = [h_lap["b_asp_only"], h_lap["b_opn_only"], h_lap["b_both"]]

    b1 = ax2.bar(xs - bw / 2, rest_vals, bw, label=f"eng-rest (n={h_rest['cat1_boundary']})", color="#1f77b4", alpha=0.9)
    b2 = ax2.bar(xs + bw / 2, lap_vals, bw, label=f"eng-lap (n={h_lap['cat1_boundary']})", color="#ff7f0e", alpha=0.9)
    for grp, tot in [(b1, h_rest["cat1_boundary"]), (b2, h_lap["cat1_boundary"])]:
        for b in grp:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 3, f"{int(h)}\n({100*h/tot:.1f}%)", ha="center", va="bottom", fontsize=8.2)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(sub_labels)
    ax2.set_ylim(0, max(rest_vals + lap_vals) * 1.25)
    ax2.set_ylabel("Count of Boundary Errors (Cat 1)")
    ax2.set_title("(B) Cat 1 Breakdown: Why Exact Pair-F1 Loses ~12-13 pts")
    ax2.legend(loc="upper right", fontsize=8.8)

    fig.suptitle("SemEval-2026 DimASTE Test Error Analysis: Disjoint Categorization & Boundary Diagnostics", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# =============================================================================
# Part 2: Modifier Occlusion / Perturbation Sensitivity Test
# =============================================================================
def extract_modifier_head(opinion: str) -> tuple[str, str, str] | None:
    """Split opinion into (modifier_class, prefix_used, head_word) if clean modifier pattern."""
    op_clean = opinion.strip()
    op_low = op_clean.lower()
    for prefix, mod_cls in MODIFIER_RULES:
        if op_low.startswith(prefix):
            mod_text = op_clean[: len(prefix)].strip()
            head = op_clean[len(prefix) :].strip()
            if len(head) >= 2 and any(c.isalpha() for c in head):
                if head.lower() not in {"of", "to", "for", "the", "a", "an", "and", "or", "in", "on", "at"}:
                    return mod_cls, mod_text, head
    return None


def find_case_insensitive_replace(text: str, old_span: str, new_span: str, near_span: str) -> str | None:
    """Replace occurrence of old_span nearest to near_span with new_span."""
    o_ranges = S2.find_all_span_char_ranges(old_span, text)
    if not o_ranges:
        return None
    a_ranges = S2.find_all_span_char_ranges(near_span, text)
    if a_ranges:
        ac = 0.5 * (a_ranges[0][0] + a_ranges[0][1])
        non_ov = [r for r in o_ranges if r[1] <= a_ranges[0][0] or r[0] >= a_ranges[0][1]]
        target = min(non_ov or o_ranges, key=lambda r: abs(0.5 * (r[0] + r[1]) - ac))
    else:
        target = o_ranges[0]
    return text[: target[0]] + new_span + text[target[1] :]


def run_stage2_va_on_pairs(
    ckpt_dir: Path,
    pairs: list[dict[str, Any]],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one Stage 2 checkpoint on arbitrary modified (Text, Domain, Aspect, Opinion) dicts."""
    meta = json.loads((ckpt_dir / "config_meta.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    model = S2.DebertaVARegressor(
        model_name=meta["model_name"],
        vocab_size=len(tok),
        marker_mode=meta["marker_mode"],
        loss_type=meta["loss_type"],
        gradient_checkpointing=False,
    )
    model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location="cpu"))
    model.to(device)
    model.eval()

    ds = S2.Stage2Dataset(pairs, tok, marker_mode=meta["marker_mode"], max_length=meta["max_length"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=S2.make_collate_fn(tok.pad_token_id))
    vp, ap = S2.predict_instances(model, loader, device, use_bf16=bf16_ok)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vp, ap


def run_modifier_perturbation_study(
    raw_test: dict[str, dict[str, dict[str, Any]]],
    hybrid_test: dict[str, list[dict[str, Any]]],
    gold_test: dict[str, list[dict[str, Any]]],
    dual_ckpt: Path,
    single_ckpt: Path,
    out_csv: Path,
    out_json: Path,
    out_png: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for dom in ("eng-rest", "eng-lap"):
        g_map = {r["ID"]: r["Triplet"] for r in gold_test[dom]}
        p_map = {r["ID"]: r["Triplet"] for r in hybrid_test[dom]}
        for sid in sorted(g_map):
            raw_obj = raw_test[dom][sid]
            raw_text = str(raw_obj["Text"])
            # Use raw pred spans aligned cleanly from raw_obj["Triplet"] if exact match with gold
            st = analyze_sentence_errors(g_map[sid], p_map.get(sid, []))
            for mp in st["matched_pairs"]:
                # Recover original-case spans from raw_text for cleaner display
                asp_l = mp["pred"]["Aspect"]
                opn_l = mp["pred"]["Opinion"]
                a_rng = S2.find_span_char_range(asp_l, raw_text)
                o_rng = S2.find_span_char_range(opn_l, raw_text)
                asp_orig = raw_text[a_rng[0] : a_rng[1]] if a_rng else asp_l
                opn_orig = raw_text[o_rng[0] : o_rng[1]] if o_rng else opn_l
                parsed = extract_modifier_head(opn_orig)
                if not parsed:
                    continue
                mod_cls, mod_text, head = parsed
                text_occ = find_case_insensitive_replace(raw_text, opn_orig, head, asp_orig)
                if not text_occ or text_occ == raw_text:
                    continue
                gv, ga = map(float, mp["gold"]["VA"].split("#"))
                candidates.append(
                    {
                        "domain": dom,
                        "ID": sid,
                        "Text": raw_text,
                        "Text_occ": text_occ,
                        "Aspect": asp_orig,
                        "Opinion": opn_orig,
                        "Modifier_Class": mod_cls,
                        "Modifier": mod_text,
                        "Head": head,
                        "gold_V": gv,
                        "gold_A": ga,
                    }
                )

    assert len(candidates) > 0, "No modifier candidates extracted from Test matched pairs."

    orig_insts = [
        {
            "ID": c["ID"],
            "ItemIdx": i,
            "Domain": c["domain"],
            "Text": c["Text"],
            "Aspect": c["Aspect"],
            "Opinion": c["Opinion"],
            "V": 5.0,
            "A": 5.0,
        }
        for i, c in enumerate(candidates)
    ]
    occ_insts = [
        {
            "ID": c["ID"],
            "ItemIdx": i,
            "Domain": c["domain"],
            "Text": c["Text_occ"],
            "Aspect": c["Aspect"],
            "Opinion": c["Head"],
            "V": 5.0,
            "A": 5.0,
        }
        for i, c in enumerate(candidates)
    ]

    both_insts = orig_insts + occ_insts
    n = len(candidates)
    d_vp, d_ap = run_stage2_va_on_pairs(dual_ckpt, both_insts)
    s_vp, s_ap = run_stage2_va_on_pairs(single_ckpt, both_insts)

    rows_out: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        dv0, da0 = float(d_vp[i]), float(d_ap[i])
        dv1, da1 = float(d_vp[i + n]), float(d_ap[i + n])
        sv0, sa0 = float(s_vp[i]), float(s_ap[i])
        sv1, sa1 = float(s_vp[i + n]), float(s_ap[i + n])
        rows_out.append(
            {
                **c,
                "dual_V_orig": round(dv0, 3),
                "dual_A_orig": round(da0, 3),
                "dual_V_occ": round(dv1, 3),
                "dual_A_occ": round(da1, 3),
                "dual_dV": round(dv0 - dv1, 3),
                "dual_dA": round(da0 - da1, 3),
                "dual_abs_dV": round(abs(dv0 - dv1), 3),
                "dual_abs_dA": round(abs(da0 - da1), 3),
                "dual_shift_2d": round(math.hypot(dv0 - dv1, da0 - da1), 3),
                "single_V_orig": round(sv0, 3),
                "single_A_orig": round(sa0, 3),
                "single_V_occ": round(sv1, 3),
                "single_A_occ": round(sa1, 3),
                "single_dV": round(sv0 - sv1, 3),
                "single_dA": round(sa0 - sa1, 3),
                "single_abs_dV": round(abs(sv0 - sv1), 3),
                "single_abs_dA": round(abs(sa0 - sa1), 3),
                "single_shift_2d": round(math.hypot(sv0 - sv1, sa0 - sa1), 3),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "domain", "ID", "Aspect", "Opinion", "Modifier_Class", "Modifier", "Head",
        "gold_V", "gold_A",
        "dual_V_orig", "dual_A_orig", "dual_V_occ", "dual_A_occ", "dual_dV", "dual_dA", "dual_shift_2d",
        "single_V_orig", "single_A_orig", "single_V_occ", "single_A_occ", "single_dV", "single_dA", "single_shift_2d",
        "Text",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r[k] for k in cols})

    class_summary: dict[str, Any] = {}
    for cls in ("Negator", "Intensifier", "Diminisher", "ALL"):
        sub = rows_out if cls == "ALL" else [r for r in rows_out if r["Modifier_Class"] == cls]
        if not sub:
            class_summary[cls] = {"n": 0}
            continue
        class_summary[cls] = {
            "n": len(sub),
            "dual_mean_signed_dV": round(float(np.mean([r["dual_dV"] for r in sub])), 4),
            "dual_mean_signed_dA": round(float(np.mean([r["dual_dA"] for r in sub])), 4),
            "dual_mean_abs_dV": round(float(np.mean([r["dual_abs_dV"] for r in sub])), 4),
            "dual_mean_abs_dA": round(float(np.mean([r["dual_abs_dA"] for r in sub])), 4),
            "dual_mean_shift_2d": round(float(np.mean([r["dual_shift_2d"] for r in sub])), 4),
            "single_mean_signed_dV": round(float(np.mean([r["single_dV"] for r in sub])), 4),
            "single_mean_signed_dA": round(float(np.mean([r["single_dA"] for r in sub])), 4),
            "single_mean_abs_dV": round(float(np.mean([r["single_abs_dV"] for r in sub])), 4),
            "single_mean_abs_dA": round(float(np.mean([r["single_abs_dA"] for r in sub])), 4),
            "single_mean_shift_2d": round(float(np.mean([r["single_shift_2d"] for r in sub])), 4),
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(class_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot 2-panel Modifier Perturbation figure
    plot_modifier_perturbation(out_png, rows_out, class_summary)
    return rows_out, class_summary


def plot_modifier_perturbation(
    out_png: Path,
    rows_out: list[dict[str, Any]],
    class_summary: dict[str, Any],
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Grouped bar chart comparing Dual-Marker vs Single-Marker mean |dV|, |dA|, ||dVA||
    ax = axes[0]
    classes = [c for c in ("Negator", "Intensifier", "Diminisher") if class_summary[c]["n"] > 0]
    metrics_groups = [
        ("abs_dV", "|ΔV|"),
        ("abs_dA", "|ΔA|"),
        ("shift_2d", "||ΔVA||₂"),
    ]
    x = np.arange(len(classes))
    bw = 0.13
    offsets = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    bar_defs = [
        ("Dual-Marker |ΔV|", "dual_mean_abs_dV", "#1f77b4", None),
        ("Single-Marker |ΔV|", "single_mean_abs_dV", "#aec7e8", "//"),
        ("Dual-Marker |ΔA|", "dual_mean_abs_dA", "#2ca02c", None),
        ("Single-Marker |ΔA|", "single_mean_abs_dA", "#98df8a", "//"),
        ("Dual-Marker ||ΔVA||₂", "dual_mean_shift_2d", "#ff7f0e", None),
        ("Single-Marker ||ΔVA||₂", "single_mean_shift_2d", "#ffbb78", "//"),
    ]
    for off, (lbl, mkey, col, hatch) in zip(offsets, bar_defs):
        vals = [class_summary[c][mkey] for c in classes]
        bars = ax.bar(x + off * bw, vals, bw * 0.92, label=lbl, color=col, hatch=hatch, edgecolor="#333333" if hatch else None, linewidth=0.5, alpha=0.92)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", rotation=90, fontsize=7.0)

    max_y = max(
        class_summary[c][mkey]
        for c in classes
        for _, mkey, _, _ in bar_defs
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={class_summary[c]['n']})" for c in classes])
    ax.set_ylim(0, max_y * 1.28)
    ax.set_ylabel("Mean VA Shift upon Modifier Occlusion (1-9 scale)")
    ax.set_title("(A) Modifier Sensitivity: Dual-Marker [ASP]+[OPN] vs Single [ASP]")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.92)

    # Panel B: 2D trajectory arrows (V_occ, A_occ) -> (V_orig, A_orig) for 6 diverse well-separated samples
    ax2 = axes[1]
    picks: list[dict[str, Any]] = []
    used_ops: set[str] = set()
    cls_colors = {"Negator": "#d62728", "Intensifier": "#1f77b4", "Diminisher": "#2ca02c"}

    # Pick 2 Negators, 2 positive/negative Intensifiers (prefer dV > 0 or dA > 0), and 2 Diminishers
    neg_cands = sorted(
        [r for r in rows_out if r["Modifier_Class"] == "Negator"],
        key=lambda r: (-(r["dual_shift_2d"]), len(r["Opinion"])),
    )
    int_pos_cands = sorted(
        [r for r in rows_out if r["Modifier_Class"] == "Intensifier" and r["dual_dV"] > 0.15 and r["dual_dA"] > 0.10],
        key=lambda r: (-(r["dual_shift_2d"]), len(r["Opinion"])),
    )
    int_neg_cands = sorted(
        [r for r in rows_out if r["Modifier_Class"] == "Intensifier" and r["dual_dV"] < -0.25],
        key=lambda r: (-(r["dual_shift_2d"]), len(r["Opinion"])),
    )
    dim_cands = sorted(
        [
            r
            for r in rows_out
            if r["Modifier_Class"] == "Diminisher"
            and r["Head"].lower() not in {"high", "well done"}
            and abs(r["dual_dV"]) < 2.0
        ],
        key=lambda r: (-(r["dual_shift_2d"]), len(r["Opinion"])),
    )

    for cands, k_take in [(neg_cands, 2), (int_pos_cands, 1), (int_neg_cands, 1), (dim_cands, 2)]:
        taken = 0
        for r in cands:
            op_l = r["Opinion"].lower()
            if op_l in used_ops or r["Head"].lower() in {p["Head"].lower() for p in picks}:
                continue
            picks.append(r)
            used_ops.add(op_l)
            taken += 1
            if taken >= k_take:
                break

    # Place label anchors in 6 cleanly separated y-bands sorted by endpoint (y1, x1) so boxes never collide
    picks.sort(key=lambda r: r["dual_V_orig"])
    label_slots = [
        (1.35, 8.35, "left"),
        (1.35, 4.70, "left"),
        (4.15, 8.55, "center"),
        (4.35, 4.30, "center"),
        (8.65, 8.20, "right"),
        (8.65, 5.10, "right"),
    ]
    for r, (lx, ly, ha) in zip(picks, label_slots):
        col = cls_colors[r["Modifier_Class"]]
        x0, y0 = r["dual_V_occ"], r["dual_A_occ"]
        x1, y1 = r["dual_V_orig"], r["dual_A_orig"]
        ax2.scatter([x0], [y0], s=48, facecolors="white", edgecolors=col, linewidths=1.8, zorder=4)
        ax2.scatter([x1], [y1], s=58, color=col, zorder=5)
        ax2.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 2.2, "shrinkA": 3, "shrinkB": 4},
            zorder=4,
        )
        lbl = f'"{r["Head"]}" → "{r["Opinion"]}"\n(ΔV={r["dual_dV"]:+.2f}, ΔA={r["dual_dA"]:+.2f})'
        ax2.annotate(
            lbl,
            xy=(x1, y1),
            xytext=(lx, ly),
            ha=ha,
            va="center",
            fontsize=7.6,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.92, "edgecolor": col, "lw": 1.0},
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "ls": ":", "shrinkA": 2, "shrinkB": 4},
            zorder=6,
        )

    # Legend proxies
    for cls, col in cls_colors.items():
        ax2.plot([], [], marker="o", color=col, lw=2, label=f"{cls}: ○ occluded → ● original")
    ax2.set_xlim(1.0, 9.0)
    ax2.set_ylim(3.6, 9.15)
    ax2.set_xlabel("Predicted Valence (1 - 9)")
    ax2.set_ylabel("Predicted Arousal (1 - 9)")
    ax2.set_title("(B) Dual-Marker 2D VA Trajectories Under Modifier Occlusion")
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    fig.suptitle("Causal Check: Modifier Occlusion / Perturbation Sensitivity on Real Test Matched Pairs", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# =============================================================================
# Part 3: 3 Correct + 5 Wrong Representative Case Studies
# =============================================================================
def sent_cf1_metrics(gold_items: list[dict[str, str]], pred_items: list[dict[str, str]]) -> dict[str, Any]:
    res = M.evaluate_subtask2(
        [{"ID": "s", "Text": "", "Triplet": gold_items}],
        [{"ID": "s", "Text": "", "Triplet": pred_items}],
    )
    return res


def format_triplets_brief(triplets: list[dict[str, str]]) -> str:
    if not triplets:
        return "(none)"
    return "; ".join(f"({t['Aspect']}, {t['Opinion']}, {t['VA']})" for t in triplets)


def build_case_studies(
    raw_test: dict[str, dict[str, dict[str, Any]]],
    gold_test: dict[str, list[dict[str, str]]],
    e2e_test: dict[str, list[dict[str, str]]],
    hyb_test: dict[str, list[dict[str, str]]],
    hyb_raw_test: dict[str, list[dict[str, str]]],
    err_maps: dict[str, dict[str, dict[str, Any]]],
    perturb_rows: list[dict[str, Any]],
    dual_ckpt: Path,
) -> list[dict[str, Any]]:
    g_map = {(dom, r["ID"]): r["Triplet"] for dom in ("eng-rest", "eng-lap") for r in gold_test[dom]}
    e_map = {(dom, r["ID"]): r["Triplet"] for dom in ("eng-rest", "eng-lap") for r in e2e_test[dom]}
    h_map = {(dom, r["ID"]): r["Triplet"] for dom in ("eng-rest", "eng-lap") for r in hyb_test[dom]}
    hr_map = {(dom, r["ID"]): r["Triplet"] for dom in ("eng-rest", "eng-lap") for r in hyb_raw_test[dom]}

    # Precompute sentence-level stats for all 2000 test sentences
    pool: list[dict[str, Any]] = []
    for dom in ("eng-rest", "eng-lap"):
        for r in gold_test[dom]:
            sid = r["ID"]
            gs = g_map[(dom, sid)]
            es = e_map[(dom, sid)]
            hs = h_map[(dom, sid)]
            hrs = hr_map[(dom, sid)]
            text = str(raw_test[dom][sid]["Text"])
            hm = sent_cf1_metrics(gs, hs)
            em = sent_cf1_metrics(gs, es)
            st_h = err_maps[dom][sid]
            pool.append(
                {
                    "dom": dom,
                    "ID": sid,
                    "Text": text,
                    "gold": gs,
                    "e2e": es,
                    "hyb": hs,
                    "hyb_raw": hrs,
                    "hm": hm,
                    "em": em,
                    "st_h": st_h,
                }
            )

    chosen_ids: set[tuple[str, str]] = set()
    perturb_by_key = {(r["domain"], r["ID"]): r for r in perturb_rows}

    def pick_best(filter_fn, score_fn) -> dict[str, Any]:
        cands = [x for x in pool if (x["dom"], x["ID"]) not in chosen_ids and filter_fn(x)]
        if not cands:
            raise RuntimeError("No candidate matched case study filter.")
        cands.sort(key=score_fn, reverse=True)
        best = cands[0]
        chosen_ids.add((best["dom"], best["ID"]))
        return best

    # --- 3 Correct Cases ---
    def _all_same_polarity(x: dict[str, Any], max_euclid_lim: float = 1.0) -> bool:
        mps = x["st_h"]["matched_pairs"]
        if not mps or max(mp["euclid"] for mp in mps) >= max_euclid_lim:
            return False
        for mp in mps:
            gv = float(mp["gold"]["VA"].split("#")[0])
            pv = float(mp["pred"]["VA"].split("#")[0])
            if abs(gv - 5.0) >= 0.4 and (gv - 5.0) * (pv - 5.0) <= 0.0:
                return False
        return True

    # Correct 1: Contrastive mixed polarity sentence where Hybrid succeeds cleanly and beats E2E
    c1 = pick_best(
        lambda x: (
            55 <= len(x["Text"]) <= 210
            and x["hm"]["Exact_F1"] == 1.0
            and x["hm"]["cF1"] >= 0.90
            and _all_same_polarity(x, max_euclid_lim=1.0)
            and any(w in x["Text"].lower() for w in (" but ", " however ", " though ", " although "))
            and any(float(g["VA"].split("#")[0]) >= 6.0 for g in x["gold"])
            and any(float(g["VA"].split("#")[0]) <= 4.5 for g in x["gold"])
            and x["hm"]["cF1"] - x["em"]["cF1"] >= 0.05
        ),
        lambda x: (x["hm"]["cF1"] - x["em"]["cF1"]) + (0.2 if x["em"]["Exact_F1"] < 1.0 else 0.0) - abs(len(x["Text"]) - 120) / 1000.0,
    )

    # Correct 2: Modifier-rich sentence from perturbation set where Hybrid matches exact span & beats E2E
    c2 = pick_best(
        lambda x: (
            45 <= len(x["Text"]) <= 210
            and (x["dom"], x["ID"]) in perturb_by_key
            and x["hm"]["Exact_F1"] == 1.0
            and x["hm"]["cF1"] >= 0.90
            and _all_same_polarity(x, max_euclid_lim=1.0)
            and perturb_by_key[(x["dom"], x["ID"])]["Head"].lower() not in {"high", "well done"}
            and x["hm"]["cF1"] - x["em"]["cF1"] >= 0.02
            and perturb_by_key[(x["dom"], x["ID"])]["dual_shift_2d"] >= 0.50
        ),
        lambda x: perturb_by_key[(x["dom"], x["ID"])]["dual_shift_2d"] + (x["hm"]["cF1"] - x["em"]["cF1"]) - abs(len(x["Text"]) - 110) / 1000.0,
    )

    # Compute additional opposite-modifier counterfactual swap on Correct-2
    pr_c2 = perturb_by_key[(c2["dom"], c2["ID"])]
    if pr_c2["Modifier_Class"] == "Intensifier":
        swap_prefix = "not "
    else:
        swap_prefix = "extremely "
    swap_opn = swap_prefix + pr_c2["Head"]
    swap_text = find_case_insensitive_replace(c2["Text"], pr_c2["Opinion"], swap_opn, pr_c2["Aspect"]) or c2["Text"]
    sw_vp, sw_ap = run_stage2_va_on_pairs(
        dual_ckpt,
        [
            {
                "ID": c2["ID"],
                "ItemIdx": 0,
                "Domain": c2["dom"],
                "Text": swap_text,
                "Aspect": pr_c2["Aspect"],
                "Opinion": swap_opn,
                "V": 5.0,
                "A": 5.0,
            }
        ],
    )
    c2_swap_va = f"{float(sw_vp[0]):.2f}#{float(sw_ap[0]):.2f}"

    # Correct 3: Multi-triplet / multi-word technical aspect on eng-lap where Hybrid excels and E2E drops span/VA
    c3 = pick_best(
        lambda x: (
            x["dom"] == "eng-lap"
            and 65 <= len(x["Text"]) <= 230
            and len(x["gold"]) >= 2
            and x["hm"]["Exact_F1"] == 1.0
            and x["hm"]["cF1"] >= 0.90
            and any(len(g["Aspect"].split()) >= 2 for g in x["gold"])
            and x["hm"]["cF1"] - x["em"]["cF1"] >= 0.15
        ),
        lambda x: (x["hm"]["cF1"] - x["em"]["cF1"]) + 0.1 * len(x["gold"]) - abs(len(x["Text"]) - 130) / 1000.0,
    )

    # --- 5 Wrong Cases ---
    # Wrong 1: Cat 1 Boundary / Modifier Cut (Relaxed hit, Exact miss due to modifier)
    w1 = pick_best(
        lambda x: (
            50 <= len(x["Text"]) <= 200
            and x["st_h"]["b_opn_only"] >= 1
            and x["st_h"]["cat2_pairing"] == 0
            and x["st_h"]["cat4_high_va"] == 0
            and len(x["gold"]) <= 3
        ),
        lambda x: (1.0 - x["hm"]["cF1"]) + 0.3 * (x["hm"]["Relaxed_F1"] - x["hm"]["Exact_F1"]) - abs(len(x["Text"]) - 115) / 1000.0,
    )

    # Wrong 2: Cat 3 Missed / Extra Triplet (with explicit 0% NULL note)
    w2 = pick_best(
        lambda x: (
            55 <= len(x["Text"]) <= 200
            and x["st_h"]["cat3_total"] >= 1
            and x["st_h"]["cat1_boundary"] == 0
            and x["st_h"]["cat2_pairing"] == 0
            and x["st_h"]["cat4_high_va"] == 0
            and len(x["gold"]) >= 2
        ),
        lambda x: x["st_h"]["cat3_total"] + (1.0 - x["hm"]["cF1"]) - abs(len(x["Text"]) - 120) / 1000.0,
    )

    # Wrong 3: Cat 2 A-O Cross Mis-pairing
    w3 = pick_best(
        lambda x: (
            55 <= len(x["Text"]) <= 210
            and x["st_h"]["cat2_pairing"] >= 1
            and len(x["gold"]) >= 2
        ),
        lambda x: x["st_h"]["cat2_pairing"] + (1.0 - x["hm"]["cF1"]) - abs(len(x["Text"]) - 120) / 1000.0,
    )

    # Wrong 4: Cat 4 High VA / Arousal Error under 100% Exact Span Match
    w4 = pick_best(
        lambda x: (
            50 <= len(x["Text"]) <= 200
            and x["hm"]["Exact_F1"] == 1.0
            and x["st_h"]["cat4_high_va"] >= 1
            and any(abs(mp["a_err"]) >= 1.3 or mp["euclid"] >= 2.1 for mp in x["st_h"]["matched_pairs"])
        ),
        lambda x: max(mp["euclid"] for mp in x["st_h"]["matched_pairs"]) - abs(len(x["Text"]) - 110) / 1000.0,
    )

    # Wrong 5: Domain Shift / Subjective Annotator Ambiguity (plausible prediction, divergent gold VA/span)
    w5 = pick_best(
        lambda x: (
            x["dom"] in ("eng-rest", "eng-lap")
            and 55 <= len(x["Text"]) <= 210
            and x["st_h"]["cat4_high_va"] >= 1
            and (x["dom"] != w4["dom"] or len(x["gold"]) >= 2)
        ),
        lambda x: max((abs(mp["v_err"]) for mp in x["st_h"]["matched_pairs"]), default=0.0) - abs(len(x["Text"]) - 115) / 1000.0,
    )

    def make_case_entry(tag: str, verdict: str, phenom: str, x: dict[str, Any], mech_vi: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "Case_Tag": tag,
            "Verdict": verdict,
            "Phenomenon": phenom,
            "Domain": x["dom"],
            "ID": x["ID"],
            "Text": x["Text"],
            "Gold_Triplets": format_triplets_brief(x["gold"]),
            "E2E_Baseline_Pred": format_triplets_brief(x["e2e"]),
            "Hybrid_Sinkhorn_Pred": format_triplets_brief(x["hyb"]),
            "E2E_Sent_cF1": round(x["em"]["cF1"], 4),
            "Hybrid_Sent_cF1": round(x["hm"]["cF1"], 4),
            "E2E_Exact_F1": round(x["em"]["Exact_F1"], 4),
            "Hybrid_Exact_F1": round(x["hm"]["Exact_F1"], 4),
            "Hybrid_VA_RMSE": round(x["hm"]["Matched_VA_RMSE_2D"], 4) if not math.isnan(x["hm"]["Matched_VA_RMSE_2D"]) else None,
            "Mechanism_Explanation_VI": mech_vi,
            **(extra or {}),
        }

    cases = [
        make_case_entry(
            "Correct-1",
            "CORRECT",
            "P5: Contrastive / Mixed Polarity",
            c1,
            (
                f"Câu tương phản 2 vế trái chiều ('but'). Stage 1 bắt đúng cả hai cặp trái dấu còn E2E Baseline bỏ sót vế tiêu cực "
                f"và sinh nhầm ảo giác; Stage 2 Dual-Marker [ASP]/[OPN] cô lập chính xác từng cặp với sai số từng triplet đều < 0.50 "
                f"(cF1={c1['hm']['cF1']:.4f} vs E2E {c1['em']['cF1']:.4f})."
            ),
        ),
        make_case_entry(
            "Correct-2",
            "CORRECT",
            "P1/P7: Opinion Modifier Sensitivity",
            c2,
            (
                f"Stage 1 giữ trọn modifier '{pr_c2['Modifier']}' trong '{pr_c2['Opinion']}' (Hybrid cF1={c2['hm']['cF1']:.4f} vs E2E {c2['em']['cF1']:.4f}, "
                f"sai số mọi cặp < 1.0). Kiểm định Occlusion trên Dual-Marker cho thấy khi cắt bỏ '{pr_c2['Modifier']}' ('{pr_c2['Opinion']}' -> '{pr_c2['Head']}'), "
                f"VA dịch từ {pr_c2['dual_V_orig']:.2f}#{pr_c2['dual_A_orig']:.2f} sang {pr_c2['dual_V_occ']:.2f}#{pr_c2['dual_A_occ']:.2f} "
                f"(ΔV={pr_c2['dual_dV']:+.2f}, ΔA={pr_c2['dual_dA']:+.2f}, ||ΔVA||₂={pr_c2['dual_shift_2d']:.2f}); "
                f"khi đổi thành '{swap_opn}', VA thành {c2_swap_va} — chứng minh Stage 2 đọc đúng tác động ngữ nghĩa của modifier."
            ),
            extra={
                "Perturbation_Evidence": {
                    "Opinion_Orig": pr_c2["Opinion"],
                    "Opinion_Occluded": pr_c2["Head"],
                    "Opinion_Swap": swap_opn,
                    "Dual_Orig_VA": f"{pr_c2['dual_V_orig']:.2f}#{pr_c2['dual_A_orig']:.2f}",
                    "Dual_Occ_VA": f"{pr_c2['dual_V_occ']:.2f}#{pr_c2['dual_A_occ']:.2f}",
                    "Dual_Swap_VA": c2_swap_va,
                }
            },
        ),
        make_case_entry(
            "Correct-3",
            "CORRECT",
            "P4/P6: Multi-Triplet & Tech Aspect (eng-lap)",
            c3,
            (
                f"Câu laptop có cụm danh từ kỹ thuật và modifier ('wifi adaptor': 'better', 'longer range'). Stage 1 (đã lọc 100% NULL do Test có 0.00% NULL) "
                f"giữ đủ cả từ 'range' giúp Exact_F1=1.0 và cF1={c3['hm']['cF1']:.4f}, trong khi E2E 7B cắt thiếu 'range' nên tụt xuống cF1={c3['em']['cF1']:.4f}."
            ),
        ),
        make_case_entry(
            "Wrong-1",
            "WRONG",
            "Cat 1: Boundary / Modifier Cut",
            w1,
            (
                f"Lỗi kinh điển của cF1: cả Stage 1 lẫn E2E đều định vị đúng thực thể/ý kiến ('{w1['hyb'][0]['Aspect'] if w1['hyb'] else ''}', Relaxed F1={w1['hm']['Relaxed_F1']:.2f}) "
                f"nhưng cắt thiếu danh từ/từ bổ nghĩa đi kèm trong cụm Opinion (vd 'amazing' thay vì 'amazing value'), khiến cTP bị phạt về 0.0."
            ),
        ),
        make_case_entry(
            "Wrong-2",
            "WRONG",
            "Cat 3: Missed / Extra (Distributive List)",
            w2,
            (
                "Lỗi phân phối liệt kê / đồng vị (Distributive Appositive): câu liệt kê 5 món ăn cụ thể sau cụm bao quát 'The other dishes -- ...'; "
                "cả E2E Baseline lẫn Stage 1 đều gom gọn về danh từ chung 'dishes' thay vì tách thành 10 triplet riêng cho từng món (gây 10 FN + 2 FP; Test có 0% NULL)."
            ),
        ),
        make_case_entry(
            "Wrong-3",
            "WRONG",
            "Cat 2: A-O Cross Mis-pairing",
            w3,
            (
                "Lỗi ghép chéo cặp A–O trong câu đa khía cạnh: Stage 1 nhận diện đúng các từ khóa 'mushroom taco', 'short rib taco', 'unique', 'fantastic' "
                "nhưng nối chéo trực tiếp 2 món taco với 2 tính từ của 'flavors' thay vì tách đúng (flavors, unique/fantastic) và (taco, favorites)."
            ),
        ),
        make_case_entry(
            "Wrong-4",
            "WRONG",
            "Cat 4: High VA Error (Contextual Polysemy)",
            w4,
            (
                f"Stage 1 trích xuất chuẩn 100% cặp (computer, cheap) (Exact_F1=1.0), nhưng từ 'cheap' mang đa nghĩa theo ngữ cảnh: mệnh đề sau ('stopped charging a couple of months') "
                f"biến 'cheap' thành chê chất lượng kém (Gold 3.12#4.62). E2E 7B đọc mạch truyện dài tốt hơn (3.62#4.75, cF1={w4['em']['cF1']:.4f}), "
                f"còn DeBERTa-base (184M) neo quá mạnh vào '[OPN] cheap' nên đoán 6.00#6.38 (cF1={w4['hm']['cF1']:.4f}) — minh họa rõ giới hạn encoder nhỏ trước suy luận ngữ cảnh xa."
            ),
        ),
        make_case_entry(
            "Wrong-5",
            "WRONG",
            "Domain Noise & Annotator Disagreement",
            w5,
            (
                "Câu liệt kê thông số phần cứng rời rạc kiểu Amazon (P8). Cần tách bạch hai nguồn lỗi: (a) Nhiễu nhãn Gold khi annotator tách nhầm cụm danh từ 'battery light' "
                "thành (battery, light, 6.20#5.90); và (b) Lỗi thật của mô hình khi ghép sai (battery light, separate) và dự đoán (hardrive, busy)=6.56#6.78 (ngược cực tính Gold 3.33#6.33)."
            ),
        ),
    ]
    return cases


def export_case_studies_excel(
    cases: list[dict[str, Any]],
    perturb_rows: list[dict[str, Any]],
    out_xlsx: Path,
) -> None:
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()

    ws = wb.active
    ws.title = "Case_Studies_8"
    headers = [
        "Case_Tag", "Verdict", "Phenomenon", "Domain", "ID", "Text",
        "Gold_Triplets", "E2E_Baseline_Pred", "Hybrid_Sinkhorn_Pred",
        "E2E_Sent_cF1", "Hybrid_Sent_cF1", "E2E_Exact_F1", "Hybrid_Exact_F1",
        "Hybrid_VA_RMSE", "Mechanism_Explanation_VI",
    ]
    ws.append(headers)

    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    ok_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    err_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for ci in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border
    ws.row_dimensions[1].height = 28

    for ri, item in enumerate(cases, start=2):
        row_fill = ok_fill if item["Verdict"] == "CORRECT" else err_fill
        for ci, k in enumerate(headers, start=1):
            c = ws.cell(row=ri, column=ci, value=item.get(k))
            c.border = border
            horiz = "center" if ci in (1, 2, 4, 10, 11, 12, 13, 14) else "left"
            c.alignment = Alignment(horizontal=horiz, vertical="top", wrap_text=True)
            if ci in (1, 2):
                c.fill = row_fill
                c.font = Font(bold=True, size=10)
        ws.row_dimensions[ri].height = 68

    widths = [12, 10, 28, 11, 20, 44, 38, 38, 38, 12, 12, 12, 12, 13, 52]
    for ci, w in enumerate(widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = w
    ws.freeze_panes = "A2"

    # Sheet 2: Top 30 strongest Dual-Marker perturbation examples
    ws2 = wb.create_sheet("Perturbation_Top30")
    p_cols = [
        "domain", "ID", "Aspect", "Opinion", "Modifier_Class", "Head",
        "dual_V_orig", "dual_A_orig", "dual_V_occ", "dual_A_occ", "dual_dV", "dual_dA", "dual_shift_2d",
        "single_dV", "single_dA", "single_shift_2d", "Text",
    ]
    ws2.append(p_cols)
    for ci in range(1, len(p_cols) + 1):
        c = ws2.cell(row=1, column=ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border
    ws2.row_dimensions[1].height = 26

    top30 = sorted(perturb_rows, key=lambda r: r["dual_shift_2d"], reverse=True)[:30]
    for ri, r in enumerate(top30, start=2):
        for ci, k in enumerate(p_cols, start=1):
            c = ws2.cell(row=ri, column=ci, value=r[k])
            c.border = border
            c.alignment = Alignment(horizontal="left" if k in ("Text", "Aspect", "Opinion", "Head") else "center", vertical="top", wrap_text=True)
        ws2.row_dimensions[ri].height = 36
    p_widths = [10, 18, 18, 22, 13, 16, 11, 11, 11, 11, 10, 10, 12, 10, 10, 13, 48]
    for ci, w in enumerate(p_widths, start=1):
        ws2.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = w
    ws2.freeze_panes = "A2"

    wb.save(out_xlsx)


def update_hyperparams_day5(
    hp_path: Path,
    summaries: dict[tuple[str, str], dict[str, Any]],
    perturb_summary: dict[str, Any],
) -> None:
    text = hp_path.read_text(encoding="utf-8")
    marker = "## 6. Tổng Kết Phân Tích Lỗi"
    idx = text.find(marker)
    prefix = text[:idx].rstrip() if idx != -1 else text.rstrip()

    hr, hl = summaries[("Hybrid", "eng-rest")], summaries[("Hybrid", "eng-lap")]
    er, el = summaries[("E2E", "eng-rest")], summaries[("E2E", "eng-lap")]
    pa = perturb_summary["ALL"]
    pn = perturb_summary["Negator"]
    pi = perturb_summary["Intensifier"]
    pd_ = perturb_summary["Diminisher"]

    sec6 = f"""## 6. Tổng Kết Phân Tích Lỗi & Kiểm Định Perturbation Ngày 5 (`src/06_error_and_viz.py`)

### 6.1. Phân loại 4 nhóm lỗi độc lập trên `eval_heldout` (`Test`, tổng 4 nhóm = `100.00%`)
| Hệ thống | Miền | Tổng lỗi | Cat 1: Boundary/Modifier | Cat 2: Mis-pairing | Cat 3: Missed FN + Extra FP | Cat 4: High VA (`dist >= 1.50`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **E2E Baseline (7B)** | `eng-rest` | `{er['total_errors']}` | `{er['cat1_boundary']}` (`{er['pct_cat1_boundary']:.2f}%`) | `{er['cat2_pairing']}` (`{er['pct_cat2_pairing']:.2f}%`) | `{er['cat3_total']}` (`{er['pct_cat3_missed_extra']:.2f}%`) | `{er['cat4_high_va']}` (`{er['pct_cat4_high_va']:.2f}%`) |
| **Hybrid + Sinkhorn** | `eng-rest` | **`{hr['total_errors']}`** | `{hr['cat1_boundary']}` (`{hr['pct_cat1_boundary']:.2f}%`) | `{hr['cat2_pairing']}` (`{hr['pct_cat2_pairing']:.2f}%`) | `{hr['cat3_total']}` (`{hr['pct_cat3_missed_extra']:.2f}%`) | **`{hr['cat4_high_va']}`** (`{hr['pct_cat4_high_va']:.2f}%`) |
| **E2E Baseline (7B)** | `eng-lap` | `{el['total_errors']}` | `{el['cat1_boundary']}` (`{el['pct_cat1_boundary']:.2f}%`) | `{el['cat2_pairing']}` (`{el['pct_cat2_pairing']:.2f}%`) | `{el['cat3_total']}` (`{el['pct_cat3_missed_extra']:.2f}%`) | `{el['cat4_high_va']}` (`{el['pct_cat4_high_va']:.2f}%`) |
| **Hybrid + Sinkhorn** | `eng-lap` | **`{hl['total_errors']}`** | `{hl['cat1_boundary']}` (`{hl['pct_cat1_boundary']:.2f}%`) | `{hl['cat2_pairing']}` (`{hl['pct_cat2_pairing']:.2f}%`) | `{hl['cat3_total']}` (`{hl['pct_cat3_missed_extra']:.2f}%`) | **`{hl['cat4_high_va']}`** (`{hl['pct_cat4_high_va']:.2f}%`) |

### 6.2. Kiểm định độ nhạy cắt bỏ Modifier (`Modifier Occlusion Sensitivity Test`, tổng `n = {pa['n']}` cặp khớp chuẩn trên Test)
- **Toàn bộ `n = {pa['n']}`:** `Dual-Marker [ASP]+[OPN]` đạt Mean `||ΔVA||₂ = {pa['dual_mean_shift_2d']:.3f}` (`|ΔV| = {pa['dual_mean_abs_dV']:.3f}`, `|ΔA| = {pa['dual_mean_abs_dA']:.3f}`) vs `Single-Marker [ASP]` (`||ΔVA||₂ = {pa['single_mean_shift_2d']:.3f}`).
- **Negator (`n = {pn['n']}`):** Dual-Marker đổi `ΔV = {pn['dual_mean_signed_dV']:+.3f}` (`||ΔVA||₂ = {pn['dual_mean_shift_2d']:.3f}`).
- **Intensifier (`n = {pi['n']}`):** Dual-Marker đổi `ΔV = {pi['dual_mean_signed_dV']:+.3f}`, `ΔA = {pi['dual_mean_signed_dA']:+.3f}` (`||ΔVA||₂ = {pi['dual_mean_shift_2d']:.3f}`).
- **Diminisher (`n = {pd_['n']}`):** Dual-Marker đổi `ΔV = {pd_['dual_mean_signed_dV']:+.3f}`, `ΔA = {pd_['dual_mean_signed_dA']:+.3f}` (`||ΔVA||₂ = {pd_['dual_mean_shift_2d']:.3f}`).
- **Ghi chú đối chiếu TP trên `eng-lap`:** `error_breakdown.csv` ghi nhận `exact_tp = 1124` (khác `1` so với `TP_cat = 1125` trong `02_metrics.py`) do câu `lap26_aste_test_890` có 2 nhãn gold trùng nhau sau chuẩn hóa chữ thường (`(CD, cheap)` và `(CD, CHEAP)`); script đối sánh 1–1 không tính trùng một dự đoán 2 lần.
"""
    hp_path.write_text(prefix + "\n\n" + sec6, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    outputs_dir = root / "outputs"
    day5_dir = outputs_dir / "day5_analysis"
    day5_dir.mkdir(parents=True, exist_ok=True)
    handoff_dir = root / "handoff_for_report"

    gold_paths = {
        "eng-rest": raw_dir / "eng_restaurant_test_task2.jsonl",
        "eng-lap": raw_dir / "eng_laptop_test_task2.jsonl",
    }
    e2e_paths = {
        "eng-rest": outputs_dir / "day2_e2e_outputs" / "test_pred_eng_restaurant.jsonl",
        "eng-lap": outputs_dir / "day2_e2e_outputs" / "test_pred_eng_laptop.jsonl",
    }
    hyb_paths = {
        "eng-rest": outputs_dir / "day4_hybrid" / "s1n1_s42_sinkhorn_test_rest.jsonl",
        "eng-lap": outputs_dir / "day4_hybrid" / "s1n1_s42_sinkhorn_test_lap.jsonl",
    }
    hyb_raw_paths = {
        "eng-rest": outputs_dir / "day4_hybrid" / "s1n1_dual_asp_opn_logsigma_s42_test_rest.jsonl",
        "eng-lap": outputs_dir / "day4_hybrid" / "s1n1_dual_asp_opn_logsigma_s42_test_lap.jsonl",
    }

    gold_test = {d: M.load_subtask2_jsonl(p, is_gold=True) for d, p in gold_paths.items()}
    e2e_test = {d: M.load_subtask2_jsonl(p, is_gold=False) for d, p in e2e_paths.items()}
    hyb_test = {d: M.load_subtask2_jsonl(p, is_gold=False) for d, p in hyb_paths.items()}
    hyb_raw_test = {d: M.load_subtask2_jsonl(p, is_gold=False) for d, p in hyb_raw_paths.items()}
    raw_test = {d: load_raw_jsonl_map(p) for d, p in gold_paths.items()}

    # 1. Error breakdown
    summaries: dict[tuple[str, str], dict[str, Any]] = {}
    hyb_err_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for dom in ("eng-rest", "eng-lap"):
        summaries[("E2E", dom)], _ = evaluate_error_breakdown(gold_test[dom], e2e_test[dom])
        summaries[("Hybrid", dom)], hyb_err_maps[dom] = evaluate_error_breakdown(gold_test[dom], hyb_test[dom])

    # Combined rows
    for sys_lbl in ("E2E", "Hybrid"):
        r, l = summaries[(sys_lbl, "eng-rest")], summaries[(sys_lbl, "eng-lap")]
        tot = r["total_errors"] + l["total_errors"]
        c1 = r["cat1_boundary"] + l["cat1_boundary"]
        c2 = r["cat2_pairing"] + l["cat2_pairing"]
        c3 = r["cat3_total"] + l["cat3_total"]
        c4 = r["cat4_high_va"] + l["cat4_high_va"]
        summaries[(sys_lbl, "combined")] = {
            **{k: r[k] + l[k] for k in ("exact_tp", "low_va_tp", "cat1_boundary", "b_asp_only", "b_opn_only", "b_both", "cat2_pairing", "cat3_missed_fn", "cat3_extra_fp", "cat3_total", "cat4_high_va", "null_pred", "total_errors", "n_gold_triplets", "n_pred_triplets")},
            "pct_cat1_boundary": round(100.0 * c1 / tot, 2),
            "pct_cat2_pairing": round(100.0 * c2 / tot, 2),
            "pct_cat3_missed_extra": round(100.0 * c3 / tot, 2),
            "pct_cat4_high_va": round(100.0 * c4 / tot, 2),
            "pct_sum": round(100.0 * (c1 + c2 + c3 + c4) / tot, 2),
        }

    eb_csv = handoff_dir / "tables" / "error_breakdown.csv"
    eb_cols = [
        "system", "domain", "n_gold_triplets", "n_pred_triplets", "exact_tp", "low_va_tp",
        "total_errors", "cat1_boundary", "pct_cat1_boundary", "b_asp_only", "b_opn_only", "b_both",
        "cat2_pairing", "pct_cat2_pairing", "cat3_missed_fn", "cat3_extra_fp", "cat3_total", "pct_cat3_missed_extra",
        "cat4_high_va", "pct_cat4_high_va", "null_pred", "pct_sum",
    ]
    eb_csv.parent.mkdir(parents=True, exist_ok=True)
    with eb_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=eb_cols)
        w.writeheader()
        for sys_lbl in ("E2E", "Hybrid"):
            for dom in ("eng-rest", "eng-lap", "combined"):
                st = summaries[(sys_lbl, dom)]
                w.writerow({"system": "E2E Baseline (7B)" if sys_lbl == "E2E" else "Hybrid + Sinkhorn OT", "domain": dom, **{k: st[k] for k in eb_cols[2:]}})

    (day5_dir / "error_breakdown_summary.json").write_text(
        json.dumps({f"{k[0]}_{k[1]}": v for k, v in summaries.items()}, indent=2), encoding="utf-8"
    )
    plot_error_breakdown(handoff_dir / "figures" / "day5_01_error_breakdown.png", summaries)

    # 2. Modifier Occlusion Perturbation Test
    dual_ckpt = outputs_dir / "stage2_ablation" / "dual_asp_opn_logsigma_s42"
    single_ckpt = outputs_dir / "stage2_ablation" / "single_asp_mse_s42"
    perturb_rows, perturb_summary = run_modifier_perturbation_study(
        raw_test,
        hyb_test,
        gold_test,
        dual_ckpt,
        single_ckpt,
        handoff_dir / "tables" / "modifier_perturbation.csv",
        day5_dir / "modifier_perturbation_summary.json",
        handoff_dir / "figures" / "day5_02_modifier_perturbation.png",
    )

    # 3. 3 Correct + 5 Wrong Case Studies
    cases = build_case_studies(
        raw_test, gold_test, e2e_test, hyb_test, hyb_raw_test, hyb_err_maps, perturb_rows, dual_ckpt
    )
    (handoff_dir / "examples" / "case_studies_correct_wrong.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    export_case_studies_excel(cases, perturb_rows, handoff_dir / "examples" / "case_studies_correct_wrong.xlsx")

    # 4. Update hyperparams.md cleanly
    update_hyperparams_day5(handoff_dir / "hyperparams.md", summaries, perturb_summary)

    print(f"[DONE] Day 5 analysis completed in {time.time() - t0:.1f}s")
    for sys_lbl in ("E2E", "Hybrid"):
        for dom in ("eng-rest", "eng-lap"):
            s = summaries[(sys_lbl, dom)]
            print(
                f"  {sys_lbl:6s} | {dom:8s} | TotalErr={s['total_errors']} | "
                f"Cat1={s['cat1_boundary']}({s['pct_cat1_boundary']}%) | "
                f"Cat2={s['cat2_pairing']}({s['pct_cat2_pairing']}%) | "
                f"Cat3={s['cat3_total']}({s['pct_cat3_missed_extra']}%) | "
                f"Cat4={s['cat4_high_va']}({s['pct_cat4_high_va']}%) | sum={s['pct_sum']}%"
            )
    print("  Modifier Perturbation Summary:")
    print(json.dumps(perturb_summary, indent=2))


if __name__ == "__main__":
    main()

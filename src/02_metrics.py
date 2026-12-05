"""Official-parity Subtask 2 (DimASTE) evaluation + 3 diagnostic metrics + Paired Bootstrap CI."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr

D_MAX = math.sqrt(128.0)


def load_subtask2_jsonl(file_path: str | Path, is_gold: bool = True) -> list[dict[str, Any]]:
    """Load Subtask 2 JSONL records in exact parity with metrics_subtask_1_2_3.py."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    output_key = "Triplet"
    input_key = "Quadruplet" if is_gold else "Triplet"

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "ID" not in obj:
                raise ValueError(f"Missing 'ID' at {path}:{line_num}")

            items = obj.get(input_key, [])
            if is_gold and not items:
                items = obj.get(output_key, [])

            parsed_items: list[dict[str, str]] = []
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    aspect = item.get("Aspect")
                    opinion = item.get("Opinion")
                    va = item.get("VA")
                    if aspect is None or opinion is None or va is None:
                        raise ValueError(
                            f"Missing Aspect/Opinion/VA at {path}:{line_num} (ID={obj['ID']})"
                        )
                    parsed_items.append(
                        {
                            "Aspect": str(aspect).lower(),
                            "Category": str(item.get("Category", "unknown_category")).lower(),
                            "Opinion": str(opinion).lower(),
                            "VA": str(va),
                        }
                    )

            records.append(
                {
                    "ID": str(obj["ID"]),
                    "Text": str(obj.get("Text", "")),
                    output_key: parsed_items,
                }
            )
    return records


def _parse_va(va_str: str) -> tuple[float, float]:
    v_str, a_str = va_str.split("#")
    return float(v_str), float(a_str)


def _token_jaccard(s1: str, s2: str) -> tuple[bool, float]:
    s1_c = s1.strip().lower()
    s2_c = s2.strip().lower()
    if s1_c == "null" or s2_c == "null":
        matched = s1_c == s2_c
        return matched, 1.0 if matched else 0.0
    t1 = set(s1_c.split())
    t2 = set(s2_c.split())
    if not t1 or not t2:
        return False, 0.0
    inter = len(t1 & t2)
    if inter == 0:
        return False, 0.0
    return True, inter / len(t1 | t2)


def _compute_sentence_stats(
    gold_data: list[dict[str, Any]],
    pred_data: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gold_dict = {r["ID"]: r["Triplet"] for r in gold_data}
    pred_dict = {r["ID"]: r["Triplet"] for r in pred_data}
    all_ids = sorted(set(gold_dict.keys()) | set(pred_dict.keys()))

    per_sent: list[dict[str, Any]] = []
    matched_va_pairs: list[tuple[float, float, float, float]] = []
    warn_out_of_range = False
    warn_duplicate = False

    relaxed_tp_total = 0
    relaxed_pred_total = 0
    relaxed_gold_total = 0

    for id_ in all_ids:
        gold_quads = gold_dict.get(id_, [])
        pred_quads = pred_dict.get(id_, [])

        # --- Official cF1 & Exact Pair-F1 accounting ---
        tp_cat = 0
        fn_cat = 0
        matched_pred_num = 0
        ctp_sum = 0.0

        for g in gold_quads:
            g_key = (g["Aspect"], g["Opinion"])
            scores: list[float] = []
            valid_vas: list[tuple[float, float, float, float]] = []

            for p in pred_quads:
                p_key = (p["Aspect"], p["Opinion"])
                if g_key == p_key:
                    try:
                        gv, ga = _parse_va(g["VA"])
                        pv, pa = _parse_va(p["VA"])
                    except ValueError:
                        continue
                    if pa < 1.0 or pa > 9.0 or pv < 1.0 or pv > 9.0:
                        warn_out_of_range = True
                        scores.append(0.0)
                        continue
                    va_euclid = math.sqrt((pv - gv) ** 2 + (pa - ga) ** 2)
                    ctp_t = max(0.0, 1.0 - (va_euclid / D_MAX))
                    scores.append(ctp_t)
                    valid_vas.append((pv, pa, gv, ga))

            if len(scores) > 1:
                warn_duplicate = True
                fn_cat += 1
            elif len(scores) == 1:
                matched_pred_num += 1
                tp_cat += 1
                ctp_sum += scores[0]
                if valid_vas:
                    matched_va_pairs.append(valid_vas[0])
            else:
                fn_cat += 1

        fp_cat = len(pred_quads) - matched_pred_num

        # --- Diagnostic: Relaxed (token-overlap) 1-to-1 Pair-F1 ---
        candidates: list[tuple[float, int, int]] = []
        for gi, g in enumerate(gold_quads):
            for pi, p in enumerate(pred_quads):
                ok_a, jac_a = _token_jaccard(g["Aspect"], p["Aspect"])
                ok_o, jac_o = _token_jaccard(g["Opinion"], p["Opinion"])
                if ok_a and ok_o:
                    exact_bonus = 1.0 if (g["Aspect"] == p["Aspect"] and g["Opinion"] == p["Opinion"]) else 0.0
                    candidates.append((exact_bonus + 0.5 * (jac_a + jac_o), gi, pi))
        candidates.sort(key=lambda x: x[0], reverse=True)
        used_g: set[int] = set()
        used_p: set[int] = set()
        relaxed_tp = 0
        for _, gi, pi in candidates:
            if gi not in used_g and pi not in used_p:
                used_g.add(gi)
                used_p.add(pi)
                relaxed_tp += 1

        relaxed_tp_total += relaxed_tp
        relaxed_gold_total += len(gold_quads)
        relaxed_pred_total += len(pred_quads)

        per_sent.append(
            {
                "ID": id_,
                "cTP": ctp_sum,
                "TP_cat": tp_cat,
                "FP_cat": fp_cat,
                "FN_cat": fn_cat,
                "relaxed_tp": relaxed_tp,
                "n_gold": len(gold_quads),
                "n_pred": len(pred_quads),
            }
        )

    meta = {
        "matched_va_pairs": matched_va_pairs,
        "warn_out_of_range": warn_out_of_range,
        "warn_duplicate": warn_duplicate,
        "relaxed_tp_total": relaxed_tp_total,
        "relaxed_gold_total": relaxed_gold_total,
        "relaxed_pred_total": relaxed_pred_total,
    }
    return per_sent, meta


def _f1_from_counts(num: float, prec_denom: float, rec_denom: float) -> tuple[float, float, float]:
    p = num / prec_denom if prec_denom > 0 else 0.0
    r = num / rec_denom if rec_denom > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def _safe_pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
        return float("nan")
    return float(pearsonr(xs, ys)[0])


def evaluate_subtask2(
    gold_data: list[dict[str, Any]],
    pred_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute official cF1 plus Exact Pair-F1, Relaxed Pair-F1, and Matched VA-RMSE."""
    per_sent, meta = _compute_sentence_stats(gold_data, pred_data)

    ctp_total = sum(s["cTP"] for s in per_sent)
    tp_cat = sum(s["TP_cat"] for s in per_sent)
    fp_cat = sum(s["FP_cat"] for s in per_sent)
    fn_cat = sum(s["FN_cat"] for s in per_sent)

    c_prec, c_rec, c_f1 = _f1_from_counts(ctp_total, tp_cat + fp_cat, tp_cat + fn_cat)
    ex_prec, ex_rec, ex_f1 = _f1_from_counts(tp_cat, tp_cat + fp_cat, tp_cat + fn_cat)
    rl_prec, rl_rec, rl_f1 = _f1_from_counts(
        meta["relaxed_tp_total"],
        meta["relaxed_pred_total"],
        meta["relaxed_gold_total"],
    )

    pairs = meta["matched_va_pairs"]
    if pairs:
        pvs = [x[0] for x in pairs]
        pas = [x[1] for x in pairs]
        gvs = [x[2] for x in pairs]
        gas = [x[3] for x in pairs]
        sq_v = [(p - g) ** 2 for p, g in zip(pvs, gvs)]
        sq_a = [(p - g) ** 2 for p, g in zip(pas, gas)]
        v_rmse = math.sqrt(sum(sq_v) / len(pairs))
        a_rmse = math.sqrt(sum(sq_a) / len(pairs))
        va_rmse_2d = math.sqrt(sum(sv + sa for sv, sa in zip(sq_v, sq_a)) / len(pairs))
        mean_euclid = sum(math.sqrt(sv + sa) for sv, sa in zip(sq_v, sq_a)) / len(pairs)
        pcc_v = _safe_pearson(pvs, gvs)
        pcc_a = _safe_pearson(pas, gas)
    else:
        v_rmse = float("nan")
        a_rmse = float("nan")
        va_rmse_2d = float("nan")
        mean_euclid = float("nan")
        pcc_v = float("nan")
        pcc_a = float("nan")

    return {
        "TP_cat": tp_cat,
        "cTP": ctp_total,
        "FP": fp_cat,
        "FN": fn_cat,
        "cPrecision": c_prec,
        "cRecall": c_rec,
        "cF1": c_f1,
        "Exact_P": ex_prec,
        "Exact_R": ex_rec,
        "Exact_F1": ex_f1,
        "Relaxed_P": rl_prec,
        "Relaxed_R": rl_rec,
        "Relaxed_F1": rl_f1,
        "Matched_VA_Count": len(pairs),
        "Matched_VA_RMSE_2D": va_rmse_2d,
        "Matched_V_RMSE": v_rmse,
        "Matched_A_RMSE": a_rmse,
        "Mean_Euclid_Dist": mean_euclid,
        "Matched_PCC_V": pcc_v,
        "Matched_PCC_A": pcc_a,
        "warn_out_of_range": meta["warn_out_of_range"],
        "warn_duplicate": meta["warn_duplicate"],
    }


def paired_bootstrap_ci(
    gold_data: list[dict[str, Any]],
    pred_a: list[dict[str, Any]],
    pred_b: list[dict[str, Any]] | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% bootstrap CI for cF1 of pred_a and optional paired diff (pred_b - pred_a)."""
    sent_a, _ = _compute_sentence_stats(gold_data, pred_a)
    n = len(sent_a)
    rng = np.random.default_rng(seed)

    arr_ctp_a = np.array([s["cTP"] for s in sent_a], dtype=np.float64)
    arr_tp_a = np.array([s["TP_cat"] for s in sent_a], dtype=np.float64)
    arr_fp_a = np.array([s["FP_cat"] for s in sent_a], dtype=np.float64)
    arr_fn_a = np.array([s["FN_cat"] for s in sent_a], dtype=np.float64)

    if pred_b is not None:
        sent_b, _ = _compute_sentence_stats(gold_data, pred_b)
        if [s["ID"] for s in sent_a] != [s["ID"] for s in sent_b]:
            raise ValueError("Mismatched sentence IDs between pred_a and pred_b.")
        arr_ctp_b = np.array([s["cTP"] for s in sent_b], dtype=np.float64)
        arr_tp_b = np.array([s["TP_cat"] for s in sent_b], dtype=np.float64)
        arr_fp_b = np.array([s["FP_cat"] for s in sent_b], dtype=np.float64)
        arr_fn_b = np.array([s["FN_cat"] for s in sent_b], dtype=np.float64)

    cf1_a_samples = np.empty(n_resamples, dtype=np.float64)
    cf1_b_samples = np.empty(n_resamples, dtype=np.float64)
    diff_samples = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        _, _, f1_a = _f1_from_counts(
            float(arr_ctp_a[idx].sum()),
            float((arr_tp_a[idx] + arr_fp_a[idx]).sum()),
            float((arr_tp_a[idx] + arr_fn_a[idx]).sum()),
        )
        cf1_a_samples[i] = f1_a
        if pred_b is not None:
            _, _, f1_b = _f1_from_counts(
                float(arr_ctp_b[idx].sum()),
                float((arr_tp_b[idx] + arr_fp_b[idx]).sum()),
                float((arr_tp_b[idx] + arr_fn_b[idx]).sum()),
            )
            cf1_b_samples[i] = f1_b
            diff_samples[i] = f1_b - f1_a

    out: dict[str, Any] = {
        "n_sentences": n,
        "n_resamples": n_resamples,
        "cF1_A_mean": float(cf1_a_samples.mean()),
        "cF1_A_ci95": (
            float(np.percentile(cf1_a_samples, 2.5)),
            float(np.percentile(cf1_a_samples, 97.5)),
        ),
    }
    if pred_b is not None:
        obs_a = _f1_from_counts(
            float(arr_ctp_a.sum()),
            float((arr_tp_a + arr_fp_a).sum()),
            float((arr_tp_a + arr_fn_a).sum()),
        )[2]
        obs_b = _f1_from_counts(
            float(arr_ctp_b.sum()),
            float((arr_tp_b + arr_fp_b).sum()),
            float((arr_tp_b + arr_fn_b).sum()),
        )[2]
        obs_diff = obs_b - obs_a
        centered = diff_samples - diff_samples.mean()
        p_val = float(np.mean(np.abs(centered) >= abs(obs_diff)))
        out.update(
            {
                "cF1_B_mean": float(cf1_b_samples.mean()),
                "cF1_B_ci95": (
                    float(np.percentile(cf1_b_samples, 2.5)),
                    float(np.percentile(cf1_b_samples, 97.5)),
                ),
                "diff_B_minus_A_obs": float(obs_diff),
                "diff_ci95": (
                    float(np.percentile(diff_samples, 2.5)),
                    float(np.percentile(diff_samples, 97.5)),
                ),
                "p_value_two_sided": p_val,
            }
        )
    return out


def verify_against_official_script(
    official_script: Path,
    gold_path: Path,
    pred_path: Path,
    ours: dict[str, Any],
) -> None:
    """Assert numerical parity (< 1e-9) against data/official_eval/metrics_subtask_1_2_3.py."""
    cmd = [
        sys.executable,
        str(official_script),
        "-p",
        str(pred_path),
        "-g",
        str(gold_path),
        "-t",
        "2",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stdout = proc.stdout

    import ast

    parsed: dict[str, float] | None = None
    for line in stdout.splitlines():
        if line.strip().startswith("Final Results:"):
            raw_dict = line.split("Final Results:", 1)[1].strip()
            parsed = ast.literal_eval(raw_dict)
            break
    if not parsed:
        raise RuntimeError(f"Could not parse official output:\n{stdout}")

    for key in ("cPrecision", "cRecall", "cF1"):
        diff = abs(ours[key] - float(parsed[key]))
        if diff >= 1e-9:
            raise AssertionError(
                f"Parity mismatch on {key}: ours={ours[key]:.12f} vs official={float(parsed[key]):.12f}"
            )
    print(
        f"[PARITY PASS <1e-9] {pred_path.name}: "
        f"cP={ours['cPrecision']:.8f}, cR={ours['cRecall']:.8f}, cF1={ours['cF1']:.8f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gold", required=True, help="Gold JSONL path")
    parser.add_argument("-p", "--pred", required=True, help="Prediction JSONL path")
    parser.add_argument("--pred_b", default=None, help="Optional second prediction JSONL for paired bootstrap")
    parser.add_argument("--bootstrap", type=int, default=0, help="Number of bootstrap resamples (e.g., 1000)")
    parser.add_argument("--verify_official", default=None, help="Path to metrics_subtask_1_2_3.py")
    args = parser.parse_args()

    gold_data = load_subtask2_jsonl(args.gold, is_gold=True)
    pred_data = load_subtask2_jsonl(args.pred, is_gold=False)
    res = evaluate_subtask2(gold_data, pred_data)
    print(json.dumps(res, indent=2))

    if args.verify_official:
        verify_against_official_script(
            Path(args.verify_official), Path(args.gold), Path(args.pred), res
        )

    if args.bootstrap > 0:
        pred_b = load_subtask2_jsonl(args.pred_b, is_gold=False) if args.pred_b else None
        bs = paired_bootstrap_ci(gold_data, pred_data, pred_b, n_resamples=args.bootstrap)
        print("\n=== Bootstrap 95% CI ===")
        print(json.dumps(bs, indent=2))


if __name__ == "__main__":
    main()

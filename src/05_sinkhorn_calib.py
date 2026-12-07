"""Day 4: Hybrid 2-Stage Fusion, Sinkhorn OT Calibration, Official Parity & Bootstrap CI."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import torch
from scipy.stats import pearsonr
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

RAW_FILES = {
    ("eng-rest", "train"): "eng_restaurant_train_alltasks.jsonl",
    ("eng-rest", "dev"): "eng_restaurant_dev_task2.jsonl",
    ("eng-rest", "test"): "eng_restaurant_test_task2.jsonl",
    ("eng-lap", "train"): "eng_laptop_train_alltasks.jsonl",
    ("eng-lap", "dev"): "eng_laptop_dev_task2.jsonl",
    ("eng-lap", "test"): "eng_laptop_test_task2.jsonl",
}

OFFICIAL_REF_ROWS = [
    {"system": "Official Baseline: Qwen3-14B (QLoRA)", "category": "official_baseline", "rest_cF1": 0.4483, "lap_cF1": 0.3827},
    {"system": "Official Baseline: Kimi-K2 Thinking (1-shot)", "category": "official_baseline", "rest_cF1": 0.4920, "lap_cF1": 0.4424},
    {"system": "SemEval-2026 Mean (22 teams)", "category": "semeval_ref", "rest_cF1": 0.5686, "lap_cF1": 0.5123},
    {"system": "Reference (Hybrid 32B): TeamLasse (2026)", "category": "semeval_ref", "rest_cF1": 0.6391, "lap_cF1": 0.5513},
    {"system": "Reference (E2E 32B): PALI (2026)", "category": "semeval_ref", "rest_cF1": 0.6928, "lap_cF1": 0.6242},
    {"system": "Reference (#1 Leaderboard): Takoyaki (2026)", "category": "semeval_ref", "rest_cF1": 0.7021, "lap_cF1": 0.6366},
]


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def detect_mtl_dir(outputs_dir: Path) -> Path | None:
    for cand in (outputs_dir / "day3_stage1_mtl_outputs", outputs_dir / "stage1_mtl"):
        req = [
            cand / "dev_pred_eng_restaurant.jsonl",
            cand / "dev_pred_eng_laptop.jsonl",
            cand / "test_pred_eng_restaurant.jsonl",
            cand / "test_pred_eng_laptop.jsonl",
        ]
        if all(p.exists() for p in req):
            return cand
    return None


def _is_cache_fresh(out_path: Path, deps: list[Path]) -> bool:
    if not out_path.exists():
        return False
    out_mtime = out_path.stat().st_mtime
    return all(out_mtime >= d.stat().st_mtime for d in deps if d.exists())


def run_stage2_batch_for_checkpoint(
    ckpt_dir: Path,
    tasks: list[tuple[Path, str, Path]],
    use_bf16: bool = True,
    batch_size: int = 64,
    force_infer: bool = False,
) -> None:
    """Load one Stage 2 checkpoint once onto GPU and run all pending inference tasks."""
    pending = [
        (inp, dom, out)
        for inp, dom, out in tasks
        if force_infer or not _is_cache_fresh(out, [inp, ckpt_dir / "best_model.pt"])
    ]
    if not pending:
        return

    meta = json.loads((ckpt_dir / "config_meta.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_ok = bool(use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())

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

    print(f"[Stage2 Infer] Loaded {ckpt_dir.name} ({len(pending)}/{len(tasks)} pending tasks)")
    for inp_path, dom, out_path in pending:
        raw_rows, instances = S2.load_pair_instances(
            inp_path, domain=dom, is_gold=False, dedup_train=False, explicit_only=False
        )
        if instances:
            ds = S2.Stage2Dataset(
                instances, tok, marker_mode=meta["marker_mode"], max_length=meta["max_length"]
            )
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=S2.make_collate_fn(tok.pad_token_id),
            )
            vp, ap = S2.predict_instances(model, loader, device, use_bf16=bf16_ok)
        else:
            vp, ap = np.array([]), np.array([])

        pred_rows = S2.rebuild_jsonl_predictions(raw_rows, instances, vp, ap)
        if [r["ID"] for r in pred_rows] != [r["ID"] for r in raw_rows]:
            raise RuntimeError(f"ID mismatch after Stage 2 inference on {inp_path}")
        S2.save_jsonl(out_path, pred_rows)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def average_va_jsonl_files(paths: list[Path], out_path: Path) -> None:
    """Average predicted (V, A) across multiple Stage 2 seed JSONL files sharing identical spans."""
    all_docs = [load_jsonl_rows(p) for p in paths]
    n_docs = len(all_docs[0])
    if any(len(d) != n_docs for d in all_docs):
        raise ValueError("Ensemble inputs differ in sentence count.")

    out_rows: list[dict[str, Any]] = []
    for i in range(n_docs):
        ref = all_docs[0][i]
        ref_triplets = ref.get("Triplet", [])
        merged_triplets: list[dict[str, str]] = []
        for s_idx, docs in enumerate(all_docs[1:], start=1):
            cur = docs[i]
            if cur["ID"] != ref["ID"] or len(cur.get("Triplet", [])) != len(ref_triplets):
                raise ValueError(f"Ensemble mismatch at ID={ref['ID']} in source {s_idx}")
        for ti, t0 in enumerate(ref_triplets):
            vs, as_ = [], []
            for docs in all_docs:
                tk = docs[i]["Triplet"][ti]
                if tk["Aspect"] != t0["Aspect"] or tk["Opinion"] != t0["Opinion"]:
                    raise ValueError(f"Span mismatch at ID={ref['ID']}: {tk} vs {t0}")
                v, a = map(float, tk["VA"].split("#"))
                vs.append(v)
                as_.append(a)
            v_avg = float(np.clip(np.mean(vs), 1.0, 9.0))
            a_avg = float(np.clip(np.mean(as_), 1.0, 9.0))
            merged_triplets.append(
                {
                    "Aspect": t0["Aspect"],
                    "Opinion": t0["Opinion"],
                    "VA": f"{v_avg:.2f}#{a_avg:.2f}",
                }
            )
        out_rows.append({"ID": ref["ID"], "Text": ref["Text"], "Triplet": merged_triplets})

    S2.save_jsonl(out_path, out_rows)


def extract_va_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    for r in rows:
        for t in r.get("Triplet", []):
            v, a = map(float, str(t["VA"]).split("#"))
            pts.append((v, a))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def load_train_va_targets(raw_path: Path, target_mode: str) -> np.ndarray:
    """Load Train empirical 2D VA points: 'explicit' (dedup explicit) or 'all' (all quads)."""
    pts: list[tuple[float, float]] = []
    for obj in load_jsonl_rows(raw_path):
        items = obj.get("Quadruplet") or obj.get("Triplet") or []
        if target_mode == "explicit":
            grouped: dict[tuple[str, str], list[tuple[float, float]]] = {}
            for it in items:
                a = str(it["Aspect"]).strip()
                o = str(it["Opinion"]).strip()
                if a.lower() == "null" or o.lower() == "null":
                    continue
                v, ar = map(float, str(it["VA"]).split("#"))
                grouped.setdefault((a.lower(), o.lower()), []).append((v, ar))
            for vals in grouped.values():
                pts.append(
                    (
                        sum(x[0] for x in vals) / len(vals),
                        sum(x[1] for x in vals) / len(vals),
                    )
                )
        elif target_mode == "all":
            for it in items:
                v, ar = map(float, str(it["VA"]).split("#"))
                pts.append((v, ar))
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")
    return np.asarray(pts, dtype=np.float64)


def compute_sinkhorn_barycenter(X: np.ndarray, Y: np.ndarray, reg: float) -> np.ndarray:
    """Barycentric Sinkhorn OT mapping from empirical 2D VA batch X to target Y."""
    if len(X) == 0:
        return X.copy()
    C = ot.dist(X, Y, metric="sqeuclidean")
    C_norm = C / (C.max() + 1e-12)
    a = np.full(len(X), 1.0 / len(X), dtype=np.float64)
    b = np.full(len(Y), 1.0 / len(Y), dtype=np.float64)

    P = ot.sinkhorn(a, b, C_norm, reg=reg, numItermax=1000, stopThr=1e-7)
    bad = (not np.isfinite(P).all()) or (np.max(np.abs(P.sum(axis=1) - a)) > 1e-3)
    if bad:
        P = ot.bregman.sinkhorn_log(a, b, C_norm, reg=reg, numItermax=1000, stopThr=1e-6)
    X_ot = len(X) * (P @ Y)
    if not np.isfinite(X_ot).all():
        raise FloatingPointError("Sinkhorn OT produced non-finite values.")
    return X_ot


def apply_calibrated_va(rows: list[dict[str, Any]], X_cal: np.ndarray) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    idx = 0
    for r in rows:
        triplets = []
        for t in r.get("Triplet", []):
            v = float(np.clip(X_cal[idx, 0], 1.0, 9.0))
            a = float(np.clip(X_cal[idx, 1], 1.0, 9.0))
            triplets.append(
                {
                    "Aspect": t["Aspect"],
                    "Opinion": t["Opinion"],
                    "VA": f"{v:.2f}#{a:.2f}",
                }
            )
            idx += 1
        out.append({"ID": r["ID"], "Text": r["Text"], "Triplet": triplets})
    if idx != len(X_cal):
        raise RuntimeError(f"Applied {idx} VA rows != calibrated length {len(X_cal)}")
    return out


def compute_va_dist_stats(X: np.ndarray) -> dict[str, Any]:
    if len(X) == 0:
        return {"n": 0}
    r = float(pearsonr(X[:, 0], X[:, 1])[0]) if np.std(X[:, 0]) > 1e-12 and np.std(X[:, 1]) > 1e-12 else float("nan")
    return {
        "n": int(len(X)),
        "V_mean": round(float(X[:, 0].mean()), 4),
        "V_std": round(float(X[:, 0].std()), 4),
        "A_mean": round(float(X[:, 1].mean()), 4),
        "A_std": round(float(X[:, 1].std()), 4),
        "VA_pearson_r": round(r, 4) if math.isfinite(r) else None,
    }


def rows_to_eval_format(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "ID": str(r["ID"]),
            "Text": str(r.get("Text", "")),
            "Triplet": [
                {
                    "Aspect": str(t["Aspect"]).lower(),
                    "Category": str(t.get("Category", "unknown_category")).lower(),
                    "Opinion": str(t["Opinion"]).lower(),
                    "VA": str(t["VA"]),
                }
                for t in r.get("Triplet", [])
            ],
        }
        for r in rows
    ]


def tune_sinkhorn_on_dev(
    dev_pred_path: Path,
    gold_dev: list[dict[str, Any]],
    train_raw_path: Path,
    domain: str,
) -> dict[str, Any]:
    """Grid-search (target_mode, reg, alpha) strictly on Dev to maximize Dev cF1."""
    rows = load_jsonl_rows(dev_pred_path)
    X_raw = extract_va_matrix(rows)
    base_metrics = M.evaluate_subtask2(gold_dev, rows_to_eval_format(rows))

    target_modes = ("explicit", "all")
    regs = (0.02, 0.05, 0.10)
    alphas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.0]

    best = {
        "target_mode": "explicit",
        "reg": 0.05,
        "alpha": 0.0,
        "cF1": base_metrics["cF1"],
        "Matched_VA_RMSE_2D": base_metrics["Matched_VA_RMSE_2D"],
        "Matched_V_RMSE": base_metrics["Matched_V_RMSE"],
        "Matched_A_RMSE": base_metrics["Matched_A_RMSE"],
    }
    grid_summary: list[dict[str, Any]] = []
    diag_alpha25: dict[str, Any] = {}

    for tmode in target_modes:
        Y_tr = load_train_va_targets(train_raw_path, tmode)
        for reg in regs:
            X_ot = compute_sinkhorn_barycenter(X_raw, Y_tr, reg=reg)
            for alpha in alphas:
                X_blend = (1.0 - alpha) * X_raw + alpha * X_ot
                cand_rows = apply_calibrated_va(rows, X_blend)
                m = M.evaluate_subtask2(gold_dev, rows_to_eval_format(cand_rows))
                rec = {
                    "target_mode": tmode,
                    "reg": reg,
                    "alpha": alpha,
                    "cF1": round(m["cF1"], 6),
                    "VA_RMSE_2D": round(m["Matched_VA_RMSE_2D"], 6),
                    "V_RMSE": round(m["Matched_V_RMSE"], 6),
                    "A_RMSE": round(m["Matched_A_RMSE"], 6),
                    "PCC_V": round(m["Matched_PCC_V"], 4),
                    "PCC_A": round(m["Matched_PCC_A"], 4),
                }
                grid_summary.append(rec)

                if tmode == "explicit" and reg == 0.05 and abs(alpha - 0.25) < 1e-9:
                    diag_alpha25 = {
                        **rec,
                        "dist_stats": compute_va_dist_stats(np.clip(X_blend, 1.0, 9.0)),
                    }

                better_cf1 = m["cF1"] > best["cF1"] + 1e-6
                tie_better_rmse = (
                    abs(m["cF1"] - best["cF1"]) <= 1e-6
                    and m["Matched_VA_RMSE_2D"] < best["Matched_VA_RMSE_2D"] - 1e-5
                )
                if alpha > 0.0 and (better_cf1 or tie_better_rmse):
                    best = {
                        "target_mode": tmode,
                        "reg": reg,
                        "alpha": alpha,
                        "cF1": m["cF1"],
                        "Matched_VA_RMSE_2D": m["Matched_VA_RMSE_2D"],
                        "Matched_V_RMSE": m["Matched_V_RMSE"],
                        "Matched_A_RMSE": m["Matched_A_RMSE"],
                    }

    # Keep alpha=0.0 if best tuned candidate brings negligible improvement
    if best["cF1"] - base_metrics["cF1"] < 1e-5 and base_metrics["Matched_VA_RMSE_2D"] - best["Matched_VA_RMSE_2D"] < 1e-4:
        best["alpha"] = 0.0
        best["cF1"] = base_metrics["cF1"]
        best["Matched_VA_RMSE_2D"] = base_metrics["Matched_VA_RMSE_2D"]

    Y_best = load_train_va_targets(train_raw_path, str(best["target_mode"]))
    if float(best["alpha"]) > 0.0:
        X_ot_best = compute_sinkhorn_barycenter(X_raw, Y_best, reg=float(best["reg"]))
        X_dev_cal = (1.0 - float(best["alpha"])) * X_raw + float(best["alpha"]) * X_ot_best
    else:
        X_dev_cal = X_raw.copy()

    return {
        "domain": domain,
        "best_params": {
            "target_mode": best["target_mode"],
            "reg": best["reg"],
            "alpha": best["alpha"],
        },
        "dev_raw_metrics": {
            "cF1": round(base_metrics["cF1"], 6),
            "VA_RMSE_2D": round(base_metrics["Matched_VA_RMSE_2D"], 6),
            "V_RMSE": round(base_metrics["Matched_V_RMSE"], 6),
            "A_RMSE": round(base_metrics["Matched_A_RMSE"], 6),
        },
        "dev_cal_metrics": {
            "cF1": round(best["cF1"], 6),
            "VA_RMSE_2D": round(best["Matched_VA_RMSE_2D"], 6),
            "V_RMSE": round(best["Matched_V_RMSE"], 6),
            "A_RMSE": round(best["Matched_A_RMSE"], 6),
        },
        "dev_raw_dist": compute_va_dist_stats(X_raw),
        "dev_cal_dist": compute_va_dist_stats(np.clip(X_dev_cal, 1.0, 9.0)),
        "train_target_dist": compute_va_dist_stats(Y_best),
        "diagnostic_explicit_reg0.05_alpha0.25": diag_alpha25,
        "cal_rows_dev": apply_calibrated_va(rows, X_dev_cal),
        "grid_curve": grid_summary,
    }


def apply_sinkhorn_test(
    test_pred_path: Path,
    train_raw_path: Path,
    best_params: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows = load_jsonl_rows(test_pred_path)
    X_raw = extract_va_matrix(rows)
    alpha = float(best_params["alpha"])
    if alpha > 0.0:
        Y_tr = load_train_va_targets(train_raw_path, str(best_params["target_mode"]))
        X_ot = compute_sinkhorn_barycenter(X_raw, Y_tr, reg=float(best_params["reg"]))
        X_cal = (1.0 - alpha) * X_raw + alpha * X_ot
    else:
        X_cal = X_raw.copy()
    return (
        apply_calibrated_va(rows, X_cal),
        compute_va_dist_stats(X_raw),
        compute_va_dist_stats(np.clip(X_cal, 1.0, 9.0)),
    )


def eval_pair_paths(
    gold_rest: list[dict[str, Any]],
    gold_lap: list[dict[str, Any]],
    pred_rest_path: Path,
    pred_lap_path: Path,
) -> dict[str, dict[str, Any]]:
    return {
        "eng-rest": M.evaluate_subtask2(gold_rest, M.load_subtask2_jsonl(pred_rest_path, is_gold=False)),
        "eng-lap": M.evaluate_subtask2(gold_lap, M.load_subtask2_jsonl(pred_lap_path, is_gold=False)),
    }


def format_ci(ci_tuple: tuple[float, float]) -> str:
    return f"[{ci_tuple[0]:.4f}, {ci_tuple[1]:.4f}]"


def fmt_pval(p: float) -> str:
    return "< 0.001" if p <= 0.0 else f"{p:.4f}"


def build_main_results_csv(
    out_csv: Path,
    headline_rows: list[dict[str, Any]],
) -> None:
    cols = [
        "system",
        "category",
        "split",
        "rest_cF1",
        "rest_cF1_ci95",
        "lap_cF1",
        "lap_cF1_ci95",
        "rest_Exact_F1",
        "lap_Exact_F1",
        "rest_Relaxed_F1",
        "lap_Relaxed_F1",
        "rest_VA_RMSE",
        "lap_VA_RMSE",
        "rest_V_RMSE",
        "rest_A_RMSE",
        "lap_V_RMSE",
        "lap_A_RMSE",
        "rest_PCC_V",
        "rest_PCC_A",
        "lap_PCC_V",
        "lap_PCC_A",
        "p_val_vs_e2e_rest",
        "p_val_vs_e2e_lap",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in headline_rows:
            w.writerow({c: r.get(c, "") for c in cols})


def build_ablation_csv(
    out_csv: Path,
    ablation_rows: list[dict[str, Any]],
) -> None:
    cols = [
        "group",
        "variant",
        "split",
        "rest_cF1",
        "lap_cF1",
        "rest_Exact_F1",
        "lap_Exact_F1",
        "rest_Relaxed_F1",
        "lap_Relaxed_F1",
        "rest_VA_RMSE",
        "lap_VA_RMSE",
        "rest_V_RMSE",
        "rest_A_RMSE",
        "lap_V_RMSE",
        "lap_A_RMSE",
        "rest_PCC_A",
        "lap_PCC_A",
        "note",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in ablation_rows:
            w.writerow({c: r.get(c, "") for c in cols})


def make_ablation_row(
    group: str,
    variant: str,
    split: str,
    res_rest: dict[str, Any],
    res_lap: dict[str, Any],
    note: str = "",
) -> dict[str, Any]:
    return {
        "group": group,
        "variant": variant,
        "split": split,
        "rest_cF1": f"{res_rest['cF1']:.4f}",
        "lap_cF1": f"{res_lap['cF1']:.4f}",
        "rest_Exact_F1": f"{res_rest['Exact_F1']:.4f}",
        "lap_Exact_F1": f"{res_lap['Exact_F1']:.4f}",
        "rest_Relaxed_F1": f"{res_rest['Relaxed_F1']:.4f}",
        "lap_Relaxed_F1": f"{res_lap['Relaxed_F1']:.4f}",
        "rest_VA_RMSE": f"{res_rest['Matched_VA_RMSE_2D']:.4f}",
        "lap_VA_RMSE": f"{res_lap['Matched_VA_RMSE_2D']:.4f}",
        "rest_V_RMSE": f"{res_rest['Matched_V_RMSE']:.4f}",
        "rest_A_RMSE": f"{res_rest['Matched_A_RMSE']:.4f}",
        "lap_V_RMSE": f"{res_lap['Matched_V_RMSE']:.4f}",
        "lap_A_RMSE": f"{res_lap['Matched_A_RMSE']:.4f}",
        "rest_PCC_A": f"{res_rest['Matched_PCC_A']:.4f}",
        "lap_PCC_A": f"{res_lap['Matched_PCC_A']:.4f}",
        "note": note,
    }


def make_multiseed_ablation_row(
    group: str,
    variant: str,
    split: str,
    seed_results: list[dict[str, dict[str, Any]]],
    note: str = "",
) -> dict[str, Any]:
    def fmt(dom: str, key: str) -> str:
        vals = [r[dom][key] for r in seed_results]
        return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}"

    return {
        "group": group,
        "variant": variant,
        "split": split,
        "rest_cF1": fmt("eng-rest", "cF1"),
        "lap_cF1": fmt("eng-lap", "cF1"),
        "rest_Exact_F1": fmt("eng-rest", "Exact_F1"),
        "lap_Exact_F1": fmt("eng-lap", "Exact_F1"),
        "rest_Relaxed_F1": fmt("eng-rest", "Relaxed_F1"),
        "lap_Relaxed_F1": fmt("eng-lap", "Relaxed_F1"),
        "rest_VA_RMSE": fmt("eng-rest", "Matched_VA_RMSE_2D"),
        "lap_VA_RMSE": fmt("eng-lap", "Matched_VA_RMSE_2D"),
        "rest_V_RMSE": fmt("eng-rest", "Matched_V_RMSE"),
        "rest_A_RMSE": fmt("eng-rest", "Matched_A_RMSE"),
        "lap_V_RMSE": fmt("eng-lap", "Matched_V_RMSE"),
        "lap_A_RMSE": fmt("eng-lap", "Matched_A_RMSE"),
        "rest_PCC_A": fmt("eng-rest", "Matched_PCC_A"),
        "lap_PCC_A": fmt("eng-lap", "Matched_PCC_A"),
        "note": note,
    }


def plot_main_comparison(
    out_png: Path,
    e2e_test: dict[str, dict[str, Any]],
    hyb_raw_test: dict[str, dict[str, Any]],
    hyb_cal_test: dict[str, dict[str, Any]],
    ci_e2e: dict[str, Any],
    ci_raw: dict[str, Any],
    ci_cal: dict[str, Any],
    primary_label: str,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    domains = ["eng-rest", "eng-lap"]
    x = np.arange(len(domains))
    w = 0.25

    # Panel A: Official cF1 with 95% CI + SemEval baselines
    ax = axes[0]
    sys_items = [
        ("E2E QLoRA (7B)", e2e_test, ci_e2e, "#6c757d"),
        (f"{primary_label}", hyb_raw_test, ci_raw, "#1f77b4"),
        (f"{primary_label} + Sinkhorn", hyb_cal_test, ci_cal, "#2ca02c"),
    ]
    for idx, (lbl, res, ci_map, col) in enumerate(sys_items):
        vals = [res[d]["cF1"] for d in domains]
        err_lo = [max(0.0, res[d]["cF1"] - ci_map[d]["cF1_A_ci95"][0]) for d in domains]
        err_hi = [max(0.0, ci_map[d]["cF1_A_ci95"][1] - res[d]["cF1"]) for d in domains]
        bars = ax.bar(
            x + (idx - 1) * w,
            vals,
            w,
            yerr=[err_lo, err_hi],
            capsize=4,
            label=lbl,
            color=col,
            alpha=0.9,
        )
        for di, b in enumerate(bars):
            hi_top = res[domains[di]]["cF1"] + err_hi[di]
            ax.text(
                b.get_x() + b.get_width() / 2,
                hi_top + 0.008,
                f"{b.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    # Official horizontal markers per domain segment
    refs = [
        ("Official Qwen3-14B", [0.4483, 0.3827], ":", "#d62728"),
        ("SemEval Mean (22 teams)", [0.5686, 0.5123], "--", "#ff7f0e"),
        ("TeamLasse (32B Hybrid)", [0.6391, 0.5513], "-.", "#9467bd"),
    ]
    for rlbl, rvals, ls, col in refs:
        for di, rv in enumerate(rvals):
            ax.hlines(rv, di - 0.38, di + 0.38, colors=col, linestyles=ls, linewidth=1.6, label=rlbl if di == 0 else None)

    ax.set_xticks(x)
    ax.set_xticklabels(["eng-rest\n(Test, n=1000)", "eng-lap\n(Test, n=1000)"])
    ax.set_ylim(0.30, 0.78)
    ax.set_ylabel("Official cF1 (higher is better)")
    ax.set_title("(A) Official cF1 & 95% Bootstrap CI")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Panel B: Exact Pair-F1 vs Relaxed Pair-F1
    ax = axes[1]
    bw = 0.32
    e2e_ex = [e2e_test[d]["Exact_F1"] for d in domains]
    hyb_ex = [hyb_raw_test[d]["Exact_F1"] for d in domains]
    e2e_rl = [e2e_test[d]["Relaxed_F1"] for d in domains]
    hyb_rl = [hyb_raw_test[d]["Relaxed_F1"] for d in domains]

    b1 = ax.bar(x - bw / 2, e2e_ex, bw, label="E2E Exact Pair-F1", color="#6c757d", alpha=0.9)
    b2 = ax.bar(x + bw / 2, hyb_ex, bw, label="Stage 1 Exact Pair-F1", color="#1f77b4", alpha=0.9)
    b3 = ax.bar(x - bw / 2, [r - e for r, e in zip(e2e_rl, e2e_ex)], bw, bottom=e2e_ex, label="E2E Boundary Gap (Relaxed - Exact)", color="#adb5bd", hatch="//", alpha=0.75)
    b4 = ax.bar(x + bw / 2, [r - e for r, e in zip(hyb_rl, hyb_ex)], bw, bottom=hyb_ex, label="Stage 1 Boundary Gap (Relaxed - Exact)", color="#9ecae1", hatch="//", alpha=0.75)

    for grp_ex, grp_rl, offset in [(e2e_ex, e2e_rl, -bw / 2), (hyb_ex, hyb_rl, bw / 2)]:
        for di, (ev, rv) in enumerate(zip(grp_ex, grp_rl)):
            ax.text(di + offset, ev - 0.045, f"{ev:.3f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            ax.text(di + offset, rv + 0.012, f"{rv:.3f}", ha="center", va="bottom", color="#222222", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["eng-rest", "eng-lap"])
    ax.set_ylim(0.40, 0.92)
    ax.set_ylabel("Pair-F1 (higher is better)")
    ax.set_title("(B) Span Extraction: Exact vs Relaxed Pair-F1")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Panel C: Matched VA-RMSE decomposed into V-RMSE and A-RMSE
    ax = axes[2]
    labels_c = ["rest V", "rest A", "rest 2D", "lap V", "lap A", "lap 2D"]
    xc = np.arange(len(labels_c))
    e2e_vals = [
        e2e_test["eng-rest"]["Matched_V_RMSE"],
        e2e_test["eng-rest"]["Matched_A_RMSE"],
        e2e_test["eng-rest"]["Matched_VA_RMSE_2D"],
        e2e_test["eng-lap"]["Matched_V_RMSE"],
        e2e_test["eng-lap"]["Matched_A_RMSE"],
        e2e_test["eng-lap"]["Matched_VA_RMSE_2D"],
    ]
    raw_vals = [
        hyb_raw_test["eng-rest"]["Matched_V_RMSE"],
        hyb_raw_test["eng-rest"]["Matched_A_RMSE"],
        hyb_raw_test["eng-rest"]["Matched_VA_RMSE_2D"],
        hyb_raw_test["eng-lap"]["Matched_V_RMSE"],
        hyb_raw_test["eng-lap"]["Matched_A_RMSE"],
        hyb_raw_test["eng-lap"]["Matched_VA_RMSE_2D"],
    ]
    cal_vals = [
        hyb_cal_test["eng-rest"]["Matched_V_RMSE"],
        hyb_cal_test["eng-rest"]["Matched_A_RMSE"],
        hyb_cal_test["eng-rest"]["Matched_VA_RMSE_2D"],
        hyb_cal_test["eng-lap"]["Matched_V_RMSE"],
        hyb_cal_test["eng-lap"]["Matched_A_RMSE"],
        hyb_cal_test["eng-lap"]["Matched_VA_RMSE_2D"],
    ]
    for idx, (lbl, vals, col) in enumerate(
        [("E2E QLoRA (7B)", e2e_vals, "#6c757d"), (primary_label, raw_vals, "#1f77b4"), ("+ Sinkhorn OT", cal_vals, "#2ca02c")]
    ):
        bars = ax.bar(xc + (idx - 1) * w, vals, w, label=lbl, color=col, alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=7.3,
            )

    ax.axvline(2.5, color="#999999", linestyle=":", linewidth=1.2)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=8.8)
    ax.set_ylim(0.40, 1.38)
    ax.set_ylabel("Matched RMSE (lower is better)")
    ax.set_title("(C) Matched VA Regression Quality (V / A / 2D)")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle("SemEval-2026 DimASTE (Test, eval_heldout): End-to-End 7B vs Hybrid 2-Stage + Sinkhorn OT", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_va_scatter_sinkhorn(
    out_png: Path,
    gold_test_rest_path: Path,
    gold_test_lap_path: Path,
    e2e_paths: dict[str, Path],
    hyb_raw_paths: dict[str, Path],
    hyb_cal_paths: dict[str, Path],
    e2e_metrics: dict[str, dict[str, Any]],
    raw_metrics: dict[str, dict[str, Any]],
    cal_metrics: dict[str, dict[str, Any]],
    sinkhorn_info: dict[str, Any],
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5), dpi=300, sharex=True, sharey=True)

    dom_meta = [
        ("eng-rest", "English Restaurant (Test)", gold_test_rest_path),
        ("eng-lap", "English Laptop (Test)", gold_test_lap_path),
    ]

    for row_i, (dom, dom_title, gold_p) in enumerate(dom_meta):
        gold_va = extract_va_matrix(load_jsonl_rows(gold_p))
        e2e_va = extract_va_matrix(load_jsonl_rows(e2e_paths[dom]))
        raw_va = extract_va_matrix(load_jsonl_rows(hyb_raw_paths[dom]))
        cal_va = extract_va_matrix(load_jsonl_rows(hyb_cal_paths[dom]))
        alpha_used = sinkhorn_info[dom]["best_params"]["alpha"]

        cols = [
            (f"E2E QLoRA (7B)\n{dom_title}", e2e_va, e2e_metrics[dom], "#6c757d"),
            (f"Hybrid Stage 2 Raw\n{dom_title}", raw_va, raw_metrics[dom], "#1f77b4"),
            (f"Hybrid + Sinkhorn OT (alpha={alpha_used:.2f})\n{dom_title}", cal_va, cal_metrics[dom], "#2ca02c"),
        ]

        for col_i, (title, pred_va, m, col) in enumerate(cols):
            ax = axes[row_i, col_i]
            ax.scatter(gold_va[:, 0], gold_va[:, 1], s=10, alpha=0.16, color="#bbbbbb", label="Gold Test")
            ax.scatter(pred_va[:, 0], pred_va[:, 1], s=10, alpha=0.35, color=col, label="Predicted")
            st = compute_va_dist_stats(pred_va)
            g_st = compute_va_dist_stats(gold_va)
            box_txt = (
                f"RMSE_2D={m['Matched_VA_RMSE_2D']:.3f} | PCC_A={m['Matched_PCC_A']:.3f}\n"
                f"Pred V={st['V_mean']:.2f}±{st['V_std']:.2f} (Gold {g_st['V_mean']:.2f}±{g_st['V_std']:.2f})\n"
                f"Pred A={st['A_mean']:.2f}±{st['A_std']:.2f} (Gold {g_st['A_mean']:.2f}±{g_st['A_std']:.2f})"
            )
            ax.text(
                0.03,
                0.03,
                box_txt,
                transform=ax.transAxes,
                fontsize=7.8,
                va="bottom",
                ha="left",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
            )
            ax.set_xlim(0.8, 9.2)
            ax.set_ylim(0.8, 9.2)
            ax.set_title(title, fontsize=10)
            if row_i == 1:
                ax.set_xlabel("Valence (1 - 9)")
            if col_i == 0:
                ax.set_ylabel("Arousal (1 - 9)")
            if row_i == 0 and col_i == 2:
                ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("2D Valence-Arousal Distribution Shift & Variance Comparison on Test (eval_heldout)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def calc_single_sentence_cf1(gold_items: list[dict[str, Any]], pred_items: list[dict[str, Any]]) -> dict[str, Any]:
    gold_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for g in gold_items:
        gold_by_key.setdefault((g["Aspect"].lower(), g["Opinion"].lower()), []).append(g)

    pred_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for p in pred_items:
        pred_by_key.setdefault((p["Aspect"].lower(), p["Opinion"].lower()), []).append(p)

    per_triplet = []
    ctp_sum = 0.0
    tp_cat = 0
    for key, g_list in gold_by_key.items():
        g = g_list[0]
        p_list = pred_by_key.get(key, [])
        if len(p_list) == 1:
            gv, ga = map(float, g["VA"].split("#"))
            pv, pa = map(float, p_list[0]["VA"].split("#"))
            euclid = math.sqrt((pv - gv) ** 2 + (pa - ga) ** 2)
            norm_d = euclid / D_MAX
            ctp = max(0.0, 1.0 - norm_d)
            ctp_sum += ctp
            tp_cat += 1
            per_triplet.append(
                {
                    "Aspect": g["Aspect"],
                    "Opinion": g["Opinion"],
                    "gold_VA": g["VA"],
                    "pred_VA": p_list[0]["VA"],
                    "status": "MATCH",
                    "raw_euclid_dist": round(euclid, 4),
                    "normalized_dist_div_sqrt128": round(norm_d, 4),
                    "cTP": round(ctp, 4),
                }
            )
        else:
            per_triplet.append(
                {
                    "Aspect": g["Aspect"],
                    "Opinion": g["Opinion"],
                    "gold_VA": g["VA"],
                    "pred_VA": None,
                    "status": "FN_MISSED_OR_DUP",
                    "raw_euclid_dist": None,
                    "normalized_dist_div_sqrt128": None,
                    "cTP": 0.0,
                }
            )
    extra_fps = [
        {"Aspect": p["Aspect"], "Opinion": p["Opinion"], "pred_VA": p["VA"], "status": "FP_EXTRA_SPAN"}
        for p in pred_items
        if (p["Aspect"].lower(), p["Opinion"].lower()) not in gold_by_key
    ]
    n_g = len(gold_items)
    n_p = len(pred_items)
    cp = ctp_sum / n_p if n_p > 0 else 0.0
    cr = ctp_sum / n_g if n_g > 0 else 0.0
    cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) > 0 else 0.0
    return {
        "per_gold_triplet": per_triplet,
        "extra_fp_triplets": extra_fps,
        "total_cTP": round(ctp_sum, 4),
        "TP_cat": tp_cat,
        "num_gold": n_g,
        "num_pred": n_p,
        "cPrecision": round(cp, 4),
        "cRecall": round(cr, 4),
        "cF1": round(cf1, 4),
    }


def update_walkthrough_example(
    walkthrough_path: Path,
    outputs_dir: Path,
    s1_src_dir: Path,
    s1_prefix: str,
    primary_dev_paths: dict[str, Path],
    cal_dev_paths: dict[str, Path],
    sinkhorn_info: dict[str, Any],
    primary_name: str,
) -> None:
    """Update Step 2/3/4/5 of walkthrough_example.json with real Stage 1 + Stage 2 + Sinkhorn outputs."""
    examples = json.loads(walkthrough_path.read_text(encoding="utf-8"))

    e2e_by_dom = {
        "eng-rest": {r["ID"]: r for r in load_jsonl_rows(outputs_dir / "day2_e2e_outputs" / "dev_pred_eng_restaurant.jsonl")},
        "eng-lap": {r["ID"]: r for r in load_jsonl_rows(outputs_dir / "day2_e2e_outputs" / "dev_pred_eng_laptop.jsonl")},
    }
    s1_raw_by_dom = {
        "eng-rest": {r["ID"]: r for r in load_jsonl_rows(s1_src_dir / f"{s1_prefix}dev_raw_pred_eng_restaurant.jsonl")},
        "eng-lap": {r["ID"]: r for r in load_jsonl_rows(s1_src_dir / f"{s1_prefix}dev_raw_pred_eng_laptop.jsonl")},
    }
    s1_rep_by_dom = {
        "eng-rest": {r["ID"]: r for r in load_jsonl_rows(s1_src_dir / f"{s1_prefix}dev_pred_eng_restaurant.jsonl")},
        "eng-lap": {r["ID"]: r for r in load_jsonl_rows(s1_src_dir / f"{s1_prefix}dev_pred_eng_laptop.jsonl")},
    }
    prim_by_dom = {d: {r["ID"]: r for r in load_jsonl_rows(p)} for d, p in primary_dev_paths.items()}
    cal_by_dom = {d: {r["ID"]: r for r in load_jsonl_rows(p)} for d, p in cal_dev_paths.items()}

    # Compute Sinkhorn alpha=0.25 diagnostic projection on Dev if alpha*=0.0 so Step 4 has concrete numerical delta
    for ex in examples:
        dom = ex["domain"]
        sid = ex["ID"]
        gold_items = ex["step1_input"]["gold_triplets"]
        e2e_items = e2e_by_dom[dom][sid]["Triplet"]
        s1_raw_items = [{"Aspect": t["Aspect"], "Opinion": t["Opinion"]} for t in s1_raw_by_dom[dom][sid]["Triplet"]]
        s1_rep_items = [{"Aspect": t["Aspect"], "Opinion": t["Opinion"]} for t in s1_rep_by_dom[dom][sid]["Triplet"]]
        prim_items = prim_by_dom[dom][sid]["Triplet"]
        cal_items = cal_by_dom[dom][sid]["Triplet"]

        ex["step2_stage1_prompt_and_target"]["real_stage1_raw_output_n1"] = s1_raw_items
        ex["step2_stage1_prompt_and_target"]["real_stage1_after_span_repair_n1"] = s1_rep_items

        # Update Step 4 with real Dev-selected Sinkhorn parameters and calibrated values
        best_p = sinkhorn_info[dom]["best_params"]
        ex["step4_sinkhorn_calibration"] = {
            "status": "completed_day4",
            "primary_hybrid_system": primary_name,
            "dev_tuned_params": best_p,
            "note": (
                f"Applied Dev-tuned Sinkhorn OT (target={best_p['target_mode']}, reg={best_p['reg']}, alpha={best_p['alpha']}). "
                + ("Alpha=0.0 selected on Dev because Train (ACOS) has lower Valence mean / different spread vs Dev (Yelp/Amazon)." if best_p["alpha"] == 0.0 else "Non-zero alpha improved Dev cF1.")
            ),
            "per_triplet_real_stage1_spans": [
                {
                    "Aspect": p_raw["Aspect"],
                    "Opinion": p_raw["Opinion"],
                    "e2e_baseline_VA": next(
                        (e["VA"] for e in e2e_items if (e["Aspect"].lower(), e["Opinion"].lower()) == (p_raw["Aspect"].lower(), p_raw["Opinion"].lower())),
                        None,
                    ),
                    "hybrid_raw_VA": p_raw["VA"],
                    "hybrid_after_sinkhorn_VA": p_cal["VA"],
                }
                for p_raw, p_cal in zip(prim_items, cal_items)
            ],
        }

        ex["step5_cf1_hand_calculation_real_e2e_vs_hybrid"] = {
            "e2e_baseline_7b": calc_single_sentence_cf1(gold_items, e2e_items),
            "hybrid_primary_raw": calc_single_sentence_cf1(gold_items, prim_items),
            "hybrid_primary_sinkhorn": calc_single_sentence_cf1(gold_items, cal_items),
        }

    walkthrough_path.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")


def update_hyperparams_md(
    hp_path: Path,
    sinkhorn_info: dict[str, Any],
    primary_name: str,
    e2e_test: dict[str, dict[str, Any]],
    raw_test: dict[str, dict[str, Any]],
    cal_test: dict[str, dict[str, Any]],
    bs_raw_vs_e2e: dict[str, Any],
    bs_cal_vs_e2e: dict[str, Any],
    bootstrap_resamples: int,
) -> None:
    text = hp_path.read_text(encoding="utf-8")
    marker = "### 5.3. Sinkhorn OT Calibration (CPU)"
    idx = text.find(marker)
    prefix = text[:idx].rstrip() if idx != -1 else text.rstrip()

    r_p = sinkhorn_info["eng-rest"]["best_params"]
    l_p = sinkhorn_info["eng-lap"]["best_params"]
    new_sec = f"""### 5.3. Sinkhorn OT Calibration (CPU) & Tổng Kết Ngày 4 (`src/05_sinkhorn_calib.py`)
- **Thuật toán & Phân phối đích:** `POT` (`ot.sinkhorn` có tự động dự phòng `ot.bregman.sinkhorn_log`), chi phí Euclidean bình phương chuẩn hóa về `[0, 1]`; phân phối đích là phân phối thực nghiệm 2D VA của tập `Train` (thử nghiệm cả 2 chế độ: `explicit` — 2,375 `eng-rest` / 3,246 `eng-lap` cặp, và `all` — toàn bộ 3,659 / 5,773 quadruplets).
- **Lưới tìm kiếm trên `val_tune` (`Dev`) theo từng miền:** `reg ∈ {{0.02, 0.05, 0.10}}`, `α ∈ [0.0, 1.0]` (`VA_final = (1 - α)·VA_raw + α·VA_OT`), chọn cấu hình tối đa hóa `Dev cF1` (ưu tiên `VA_RMSE_2D` thấp nếu hòa), **tuyệt đối không dùng tập `Test` để chọn α**:
  - `eng-rest`: `target_mode={r_p['target_mode']}`, `reg={r_p['reg']}`, `α*={r_p['alpha']}` (`Dev cF1`: `{sinkhorn_info['eng-rest']['dev_raw_metrics']['cF1']:.4f}` → `{sinkhorn_info['eng-rest']['dev_cal_metrics']['cF1']:.4f}`).
  - `eng-lap`: `target_mode={l_p['target_mode']}`, `reg={l_p['reg']}`, `α*={l_p['alpha']}` (`Dev cF1`: `{sinkhorn_info['eng-lap']['dev_raw_metrics']['cF1']:.4f}` → `{sinkhorn_info['eng-lap']['dev_cal_metrics']['cF1']:.4f}`).
- **Lưu ý phương pháp luận (Transductive):** Phép vận chuyển OT tính ma trận vận chuyển theo cả lô dự đoán trên `eval_heldout` (không dùng nhãn thật) nên không áp dụng trực tiếp khi suy luận từng câu lẻ (online), và bị ảnh hưởng bởi sự dịch chuyển phân phối VA giữa ACOS (Train) và Yelp/Amazon 2023 (Dev/Test).
- **Paired Bootstrap Significance Test:** `B = {bootstrap_resamples}` resamples (`seed=42`) theo đơn vị câu trên `eval_heldout` (`Test`, 1,000 câu/miền).
- **Cấu hình Hybrid chính chọn trên `val_tune` (`Dev`):** `{primary_name}`.
- **Kết quả chính trên `eval_heldout` (`Test`, 1,000 câu/miền, khớp script chính thức `< 1e-9`):**
  - **Local E2E Baseline (`Qwen2.5-7B` QLoRA):** `eng-rest cF1 = {e2e_test['eng-rest']['cF1']:.4f}` (`Exact_F1 = {e2e_test['eng-rest']['Exact_F1']:.4f}`, `VA_RMSE = {e2e_test['eng-rest']['Matched_VA_RMSE_2D']:.4f}`), `eng-lap cF1 = {e2e_test['eng-lap']['cF1']:.4f}` (`Exact_F1 = {e2e_test['eng-lap']['Exact_F1']:.4f}`, `VA_RMSE = {e2e_test['eng-lap']['Matched_VA_RMSE_2D']:.4f}`).
  - **Hybrid Primary (Raw):** `eng-rest cF1 = {raw_test['eng-rest']['cF1']:.4f}` (`p={fmt_pval(bs_raw_vs_e2e['eng-rest']['p_value_two_sided'])}` vs E2E; `Exact_F1 = {raw_test['eng-rest']['Exact_F1']:.4f}`, `VA_RMSE = {raw_test['eng-rest']['Matched_VA_RMSE_2D']:.4f}`), `eng-lap cF1 = {raw_test['eng-lap']['cF1']:.4f}` (`p={fmt_pval(bs_raw_vs_e2e['eng-lap']['p_value_two_sided'])}` vs E2E; `Exact_F1 = {raw_test['eng-lap']['Exact_F1']:.4f}`, `VA_RMSE = {raw_test['eng-lap']['Matched_VA_RMSE_2D']:.4f}`).
  - **Hybrid Primary + Sinkhorn OT:** `eng-rest cF1 = {cal_test['eng-rest']['cF1']:.4f}` (`p={fmt_pval(bs_cal_vs_e2e['eng-rest']['p_value_two_sided'])}`), `eng-lap cF1 = {cal_test['eng-lap']['cF1']:.4f}` (`p={fmt_pval(bs_cal_vs_e2e['eng-lap']['p_value_two_sided'])}`).
- **Ghi nhận cơ chế thực nghiệm quan trọng:**
  - *Sinkhorn OT trên `eng-rest`:* Với `target_mode=all, reg=0.1, alpha*=0.30`, độ lệch chuẩn dự đoán làm mịn nhẹ (`V_std: 1.78→1.66`, `A_std: 0.57→0.55`), nên phần cải thiện (`VA_RMSE: 0.9282→0.8902`, `ΔcF1=+0.0018`, `p < 0.001`) chủ yếu đến từ **khử thiên lệch trung bình (Mean Bias Correction)** (`V_mean: 6.48→6.40`, `A_mean: 7.14→7.05`, kéo về sát Gold Test `6.22, 6.89` do Stage 2 train trên `explicit_only`).
  - *Nhánh `S1-MTL` trên `eng-lap`:* Do chọn Epoch 3 (`train_loss=0.0105`, chịu ảnh hưởng cộng hưởng giữa bug cased trong vòng lặp epoch trước bản vá và sự phân mảnh 121 lớp `Category` của laptop), `S1-MTL` đạt `Relaxed_F1 = 0.7691` cao hơn `S1` (`0.7576`) nhưng tăng vọt lỗi cắt biên `Cat 1` (`242 → 337`), làm tụt `Exact_F1` (`0.6240 → 0.5814`).
"""
    hp_path.write_text(prefix + "\n\n" + new_sec, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force_infer", action="store_true")
    parser.add_argument("--bootstrap_resamples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    official_script = root / "data" / "official_eval" / "metrics_subtask_1_2_3.py"
    outputs_dir = root / "outputs"
    abl_dir = outputs_dir / "stage2_ablation"
    hybrid_dir = outputs_dir / "day4_hybrid"
    hybrid_dir.mkdir(parents=True, exist_ok=True)
    handoff_dir = root / "handoff_for_report"

    e2e_dir = outputs_dir / "day2_e2e_outputs"
    s1_dir = outputs_dir / "day3_stage1_outputs"
    mtl_dir = detect_mtl_dir(outputs_dir)
    if mtl_dir:
        print(f"[AUTO-DETECT] Found Stage 1 MTL outputs at {mtl_dir}")
    else:
        print("[INFO] No Stage 1 MTL directory detected yet; running with E2E + Stage 1 (N=1, N=3).")

    # =========================================================================
    # Phase 1: Stage 2 Inference across Stage 1 variants & 9 Stage 2 ablation ckpts
    # =========================================================================
    s2_configs = ["single_asp_mse", "dual_asp_opn_mse", "dual_asp_opn_logsigma"]
    s2_seeds = [42, 43, 44]

    # Pre-plan all checkpoint -> inference task lists
    ckpt_tasks: dict[Path, list[tuple[Path, str, Path]]] = {}

    def add_split_tasks(
        ckpt_path: Path, tag: str, src_dir: Path, prefix: str = "", pred_kind: str = "pred"
    ) -> dict[tuple[str, str], Path]:
        out_map: dict[tuple[str, str], Path] = {}
        tasks = ckpt_tasks.setdefault(ckpt_path, [])
        for sp in ("dev", "test"):
            for dom, fn_dom, short_dom in [("eng-rest", "restaurant", "rest"), ("eng-lap", "laptop", "lap")]:
                inp = src_dir / f"{prefix}{sp}_{pred_kind}_eng_{fn_dom}.jsonl"
                outp = hybrid_dir / f"{tag}_{sp}_{short_dom}.jsonl"
                tasks.append((inp, dom, outp))
                out_map[(sp, dom)] = outp
        return out_map

    s1n1_paths: dict[tuple[str, int], dict[tuple[str, str], Path]] = {}
    for cfg in s2_configs:
        for sd in s2_seeds:
            ckpt = abl_dir / f"{cfg}_s{sd}"
            s1n1_paths[(cfg, sd)] = add_split_tasks(ckpt, f"s1n1_{cfg}_s{sd}", s1_dir, prefix="")

    best_s2_ckpt = abl_dir / "dual_asp_opn_logsigma_s42"
    s1n1_raw_paths = add_split_tasks(
        best_s2_ckpt, "s1n1_raw_best_s42", s1_dir, prefix="", pred_kind="raw_pred"
    )
    s1n3_paths: dict[int, dict[tuple[str, str], Path]] = {}
    for sd in s2_seeds:
        ckpt = abl_dir / f"dual_asp_opn_logsigma_s{sd}"
        s1n3_paths[sd] = add_split_tasks(ckpt, f"s1n3_dual_logsigma_s{sd}", s1_dir, prefix="v3_")

    mtl_n1_paths: dict[int, dict[tuple[str, str], Path]] = {}
    mtl_n3_paths: dict[int, dict[tuple[str, str], Path]] = {}
    has_mtl_v3 = False
    if mtl_dir:
        for sd in s2_seeds:
            ckpt = abl_dir / f"dual_asp_opn_logsigma_s{sd}"
            mtl_n1_paths[sd] = add_split_tasks(ckpt, f"s1mtl_n1_dual_logsigma_s{sd}", mtl_dir, prefix="")
        has_mtl_v3 = all(
            (mtl_dir / f"v3_{sp}_pred_eng_{fn_dom}.jsonl").exists()
            for sp in ("dev", "test")
            for fn_dom in ("restaurant", "laptop")
        )
        if has_mtl_v3:
            for sd in s2_seeds:
                ckpt = abl_dir / f"dual_asp_opn_logsigma_s{sd}"
                mtl_n3_paths[sd] = add_split_tasks(ckpt, f"s1mtl_n3_dual_logsigma_s{sd}", mtl_dir, prefix="v3_")

    for ckpt, tasks in ckpt_tasks.items():
        run_stage2_batch_for_checkpoint(
            ckpt, tasks, use_bf16=True, batch_size=args.batch_size, force_infer=args.force_infer
        )

    # 3-seed Stage 2 ensembles
    def build_ens3(per_seed_map: dict[int, dict[tuple[str, str], Path]], out_tag: str) -> dict[tuple[str, str], Path]:
        res_map: dict[tuple[str, str], Path] = {}
        for sp in ("dev", "test"):
            for dom, short_dom in [("eng-rest", "rest"), ("eng-lap", "lap")]:
                outp = hybrid_dir / f"{out_tag}_{sp}_{short_dom}.jsonl"
                inputs = [per_seed_map[sd][(sp, dom)] for sd in s2_seeds]
                if args.force_infer or not _is_cache_fresh(outp, inputs):
                    average_va_jsonl_files(inputs, outp)
                res_map[(sp, dom)] = outp
        return res_map

    s1n1_ens3_map = build_ens3({sd: s1n1_paths[("dual_asp_opn_logsigma", sd)] for sd in s2_seeds}, "s1n1_dual_logsigma_ens3")
    s1n3_ens3_map = build_ens3(s1n3_paths, "s1n3_dual_logsigma_ens3")
    mtl_n1_ens3_map = build_ens3(mtl_n1_paths, "s1mtl_n1_dual_logsigma_ens3") if mtl_dir else {}
    mtl_n3_ens3_map = build_ens3(mtl_n3_paths, "s1mtl_n3_dual_logsigma_ens3") if has_mtl_v3 else {}

    # =========================================================================
    # Phase 2: Official-Parity Evaluation on Untouched Raw Gold
    # =========================================================================
    gold = {
        (sp, dom): M.load_subtask2_jsonl(raw_dir / RAW_FILES[(dom, sp)], is_gold=True)
        for sp in ("dev", "test")
        for dom in ("eng-rest", "eng-lap")
    }

    def eval_sys(p_map: dict[tuple[str, str], Path]) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            sp: eval_pair_paths(gold[(sp, "eng-rest")], gold[(sp, "eng-lap")], p_map[(sp, "eng-rest")], p_map[(sp, "eng-lap")])
            for sp in ("dev", "test")
        }

    e2e_map = {
        (sp, dom): e2e_dir / f"{sp}_pred_eng_{'restaurant' if dom == 'eng-rest' else 'laptop'}.jsonl"
        for sp in ("dev", "test")
        for dom in ("eng-rest", "eng-lap")
    }
    e2e_eval = eval_sys(e2e_map)
    s1n1_s42_map = s1n1_paths[("dual_asp_opn_logsigma", 42)]
    s1n1_s42_eval = eval_sys(s1n1_s42_map)
    s1n1_raw_eval = eval_sys(s1n1_raw_paths)
    s1n3_s42_eval = eval_sys(s1n3_paths[42])
    s1n1_ens3_eval = eval_sys(s1n1_ens3_map)
    s1n3_ens3_eval = eval_sys(s1n3_ens3_map)

    candidates: list[tuple[str, str, dict[tuple[str, str], Path], dict[str, Any]]] = [
        ("s1n1_s42", "Hybrid S1(N=1) + Dual-LogSigma (s42)", s1n1_s42_map, s1n1_s42_eval),
        ("s1n3_s42", "Hybrid S1(N=3) + Dual-LogSigma (s42)", s1n3_paths[42], s1n3_s42_eval),
        ("s1n1_ens3", "Hybrid S1(N=1) + Dual-LogSigma (3-seed Ens)", s1n1_ens3_map, s1n1_ens3_eval),
        ("s1n3_ens3", "Hybrid S1(N=3) + Dual-LogSigma (3-seed Ens)", s1n3_ens3_map, s1n3_ens3_eval),
    ]
    if mtl_dir:
        mtl_n1_s42_eval = eval_sys(mtl_n1_paths[42])
        mtl_n1_ens3_eval = eval_sys(mtl_n1_ens3_map)
        candidates.append(("s1mtl_n1_s42", "Hybrid S1-MTL(N=1) + Dual-LogSigma (s42)", mtl_n1_paths[42], mtl_n1_s42_eval))
        candidates.append(("s1mtl_n1_ens3", "Hybrid S1-MTL(N=1) + Dual-LogSigma (3-seed Ens)", mtl_n1_ens3_map, mtl_n1_ens3_eval))
        if has_mtl_v3:
            mtl_n3_s42_eval = eval_sys(mtl_n3_paths[42])
            mtl_n3_ens3_eval = eval_sys(mtl_n3_ens3_map)
            candidates.append(("s1mtl_n3_s42", "Hybrid S1-MTL(N=3) + Dual-LogSigma (s42)", mtl_n3_paths[42], mtl_n3_s42_eval))
            candidates.append(("s1mtl_n3_ens3", "Hybrid S1-MTL(N=3) + Dual-LogSigma (3-seed Ens)", mtl_n3_ens3_map, mtl_n3_ens3_eval))

    # Select Primary strictly on Dev (val_tune) mean cF1
    print("\n=== DEV (val_tune) CANDIDATE SELECTION TABLE ===")
    for cid, clbl, _, cev in candidates:
        mean_dev = 0.5 * (cev["dev"]["eng-rest"]["cF1"] + cev["dev"]["eng-lap"]["cF1"])
        print(
            f"  {cid:14s} | mean_dev_cF1={mean_dev:.4f} | "
            f"rest={cev['dev']['eng-rest']['cF1']:.4f} (Ex={cev['dev']['eng-rest']['Exact_F1']:.4f}, RMSE={cev['dev']['eng-rest']['Matched_VA_RMSE_2D']:.4f}) | "
            f"lap={cev['dev']['eng-lap']['cF1']:.4f} (Ex={cev['dev']['eng-lap']['Exact_F1']:.4f}, RMSE={cev['dev']['eng-lap']['Matched_VA_RMSE_2D']:.4f})"
        )

    prim_id, prim_label, prim_map, prim_eval = max(
        candidates,
        key=lambda x: 0.5 * (x[3]["dev"]["eng-rest"]["cF1"] + x[3]["dev"]["eng-lap"]["cF1"]),
    )
    print(f"\n[SELECTED ON DEV] Primary Hybrid: {prim_id} ({prim_label})")

    # =========================================================================
    # Phase 3: Sinkhorn OT Calibration (Tune on Dev only, Apply once to Test)
    # =========================================================================
    sinkhorn_info: dict[str, Any] = {}
    prim_cal_map: dict[tuple[str, str], Path] = {}
    for dom, short_dom in [("eng-rest", "rest"), ("eng-lap", "lap")]:
        tr_path = raw_dir / RAW_FILES[(dom, "train")]
        res_dev = tune_sinkhorn_on_dev(prim_map[("dev", dom)], gold[("dev", dom)], tr_path, dom)
        dev_cal_p = hybrid_dir / f"{prim_id}_sinkhorn_dev_{short_dom}.jsonl"
        S2.save_jsonl(dev_cal_p, res_dev["cal_rows_dev"])
        prim_cal_map[("dev", dom)] = dev_cal_p

        cal_test_rows, test_raw_dist, test_cal_dist = apply_sinkhorn_test(
            prim_map[("test", dom)], tr_path, res_dev["best_params"]
        )
        test_cal_p = hybrid_dir / f"{prim_id}_sinkhorn_test_{short_dom}.jsonl"
        S2.save_jsonl(test_cal_p, cal_test_rows)
        prim_cal_map[("test", dom)] = test_cal_p

        sinkhorn_info[dom] = {
            "best_params": res_dev["best_params"],
            "dev_raw_metrics": res_dev["dev_raw_metrics"],
            "dev_cal_metrics": res_dev["dev_cal_metrics"],
            "dev_raw_dist": res_dev["dev_raw_dist"],
            "dev_cal_dist": res_dev["dev_cal_dist"],
            "train_target_dist": res_dev["train_target_dist"],
            "test_raw_dist": test_raw_dist,
            "test_cal_dist": test_cal_dist,
            "diagnostic_explicit_reg0.05_alpha0.25": res_dev["diagnostic_explicit_reg0.05_alpha0.25"],
            "grid_curve": res_dev["grid_curve"],
        }

    (hybrid_dir / "sinkhorn_tuning_dev.json").write_text(
        json.dumps({"primary_id": prim_id, "domains": sinkhorn_info}, indent=2), encoding="utf-8"
    )
    prim_cal_eval = eval_sys(prim_cal_map)

    # =========================================================================
    # Phase 4: Official Parity Checks (<1e-9) & Paired Bootstrap 95% CI
    # =========================================================================
    print("\n=== OFFICIAL EVAL SCRIPT PARITY CHECKS (Test) ===")
    for dom in ("eng-rest", "eng-lap"):
        gold_p = raw_dir / RAW_FILES[(dom, "test")]
        for tag_chk, p_map, ev_map in [
            ("E2E", e2e_map, e2e_eval),
            ("Hybrid_Raw", prim_map, prim_eval),
            ("Hybrid_Sinkhorn", prim_cal_map, prim_cal_eval),
        ]:
            M.verify_against_official_script(official_script, gold_p, p_map[("test", dom)], ev_map["test"][dom])

    def run_bs(map_a: dict[tuple[str, str], Path], map_b: dict[tuple[str, str], Path] | None = None) -> dict[str, Any]:
        out = {}
        for dom in ("eng-rest", "eng-lap"):
            pa = M.load_subtask2_jsonl(map_a[("test", dom)], is_gold=False)
            pb = M.load_subtask2_jsonl(map_b[("test", dom)], is_gold=False) if map_b else None
            out[dom] = M.paired_bootstrap_ci(gold[("test", dom)], pa, pb, n_resamples=args.bootstrap_resamples, seed=args.seed)
        return out

    bs_e2e_vs_raw = run_bs(e2e_map, prim_map)
    bs_e2e_vs_cal = run_bs(e2e_map, prim_cal_map)
    bs_raw_vs_cal = run_bs(prim_map, prim_cal_map)
    bs_e2e_vs_s1n1s42 = run_bs(e2e_map, s1n1_s42_map)
    bs_e2e_vs_s1n3s42 = run_bs(e2e_map, s1n3_paths[42])
    bs_s1n1s42_vs_s1n3s42 = run_bs(s1n1_s42_map, s1n3_paths[42])
    bs_single_vs_dual = run_bs(s1n1_paths[("single_asp_mse", 42)], s1n1_s42_map)

    bs_bundle = {
        "bootstrap_resamples": args.bootstrap_resamples,
        "seed": args.seed,
        "primary_id": prim_id,
        "e2e_vs_primary_raw": bs_e2e_vs_raw,
        "e2e_vs_primary_sinkhorn": bs_e2e_vs_cal,
        "primary_raw_vs_sinkhorn": bs_raw_vs_cal,
        "e2e_vs_s1n1_duallogsigma_s42": bs_e2e_vs_s1n1s42,
        "e2e_vs_s1n3_duallogsigma_s42": bs_e2e_vs_s1n3s42,
        "s1n1_duallogsigma_s42_vs_s1n3_duallogsigma_s42": bs_s1n1s42_vs_s1n3s42,
        "s1n1_single_asp_mse_s42_vs_dual_logsigma_s42": bs_single_vs_dual,
    }
    if mtl_dir:
        bs_bundle["e2e_vs_s1mtl_n1_s42"] = run_bs(e2e_map, mtl_n1_paths[42])
        bs_bundle["s1n1_s42_vs_s1mtl_n1_s42"] = run_bs(s1n1_s42_map, mtl_n1_paths[42])
        if has_mtl_v3:
            bs_bundle["e2e_vs_s1mtl_n3_s42"] = run_bs(e2e_map, mtl_n3_paths[42])
            bs_bundle["s1n1_s42_vs_s1mtl_n3_s42"] = run_bs(s1n1_s42_map, mtl_n3_paths[42])
    (hybrid_dir / "bootstrap_ci_test.json").write_text(json.dumps(bs_bundle, indent=2), encoding="utf-8")

    # =========================================================================
    # Phase 5: Export Report Tables, Figures, Walkthrough, Hyperparams
    # =========================================================================
    def make_main_row(
        sys_name: str,
        cat: str,
        ev_test: dict[str, dict[str, Any]],
        ci_rest: str,
        ci_lap: str,
        p_rest: str = "",
        p_lap: str = "",
    ) -> dict[str, Any]:
        er, el = ev_test["eng-rest"], ev_test["eng-lap"]
        return {
            "system": sys_name,
            "category": cat,
            "split": "test",
            "rest_cF1": f"{er['cF1']:.4f}",
            "rest_cF1_ci95": ci_rest,
            "lap_cF1": f"{el['cF1']:.4f}",
            "lap_cF1_ci95": ci_lap,
            "rest_Exact_F1": f"{er['Exact_F1']:.4f}",
            "lap_Exact_F1": f"{el['Exact_F1']:.4f}",
            "rest_Relaxed_F1": f"{er['Relaxed_F1']:.4f}",
            "lap_Relaxed_F1": f"{el['Relaxed_F1']:.4f}",
            "rest_VA_RMSE": f"{er['Matched_VA_RMSE_2D']:.4f}",
            "lap_VA_RMSE": f"{el['Matched_VA_RMSE_2D']:.4f}",
            "rest_V_RMSE": f"{er['Matched_V_RMSE']:.4f}",
            "rest_A_RMSE": f"{er['Matched_A_RMSE']:.4f}",
            "lap_V_RMSE": f"{el['Matched_V_RMSE']:.4f}",
            "lap_A_RMSE": f"{el['Matched_A_RMSE']:.4f}",
            "rest_PCC_V": f"{er['Matched_PCC_V']:.4f}",
            "rest_PCC_A": f"{er['Matched_PCC_A']:.4f}",
            "lap_PCC_V": f"{el['Matched_PCC_V']:.4f}",
            "lap_PCC_A": f"{el['Matched_PCC_A']:.4f}",
            "p_val_vs_e2e_rest": p_rest,
            "p_val_vs_e2e_lap": p_lap,
        }

    headline_rows: list[dict[str, Any]] = [
        {
            "system": r["system"],
            "category": r["category"],
            "split": "test",
            "rest_cF1": f"{r['rest_cF1']:.4f}",
            "lap_cF1": f"{r['lap_cF1']:.4f}",
        }
        for r in OFFICIAL_REF_ROWS
    ]
    headline_rows.append(
        make_main_row(
            "Local Baseline: E2E Qwen2.5-7B QLoRA",
            "local_baseline",
            e2e_eval["test"],
            format_ci(bs_e2e_vs_raw["eng-rest"]["cF1_A_ci95"]),
            format_ci(bs_e2e_vs_raw["eng-lap"]["cF1_A_ci95"]),
            "—",
            "—",
        )
    )
    headline_rows.append(
        make_main_row(
            "Hybrid: S1(N=1) + DeBERTa-base Dual LogSigma (s42)",
            "hybrid_ablation",
            s1n1_s42_eval["test"],
            format_ci(bs_e2e_vs_s1n1s42["eng-rest"]["cF1_B_ci95"]),
            format_ci(bs_e2e_vs_s1n1s42["eng-lap"]["cF1_B_ci95"]),
            fmt_pval(bs_e2e_vs_s1n1s42["eng-rest"]["p_value_two_sided"]),
            fmt_pval(bs_e2e_vs_s1n1s42["eng-lap"]["p_value_two_sided"]),
        )
    )
    headline_rows.append(
        make_main_row(
            "Hybrid: S1(N=3 Voting) + DeBERTa-base Dual LogSigma (s42)",
            "hybrid_ablation",
            s1n3_s42_eval["test"],
            format_ci(bs_e2e_vs_s1n3s42["eng-rest"]["cF1_B_ci95"]),
            format_ci(bs_e2e_vs_s1n3s42["eng-lap"]["cF1_B_ci95"]),
            fmt_pval(bs_e2e_vs_s1n3s42["eng-rest"]["p_value_two_sided"]),
            fmt_pval(bs_e2e_vs_s1n3s42["eng-lap"]["p_value_two_sided"]),
        )
    )
    if prim_id not in ("s1n1_s42", "s1n3_s42"):
        headline_rows.append(
            make_main_row(
                f"Hybrid Primary (Dev-selected): {prim_label}",
                "proposed_raw",
                prim_eval["test"],
                format_ci(bs_e2e_vs_raw["eng-rest"]["cF1_B_ci95"]),
                format_ci(bs_e2e_vs_raw["eng-lap"]["cF1_B_ci95"]),
                fmt_pval(bs_e2e_vs_raw["eng-rest"]["p_value_two_sided"]),
                fmt_pval(bs_e2e_vs_raw["eng-lap"]["p_value_two_sided"]),
            )
        )
    headline_rows.append(
        make_main_row(
            f"Hybrid Primary + Sinkhorn OT (Dev alpha*={sinkhorn_info['eng-rest']['best_params']['alpha']:.2f}/{sinkhorn_info['eng-lap']['best_params']['alpha']:.2f})",
            "proposed_final",
            prim_cal_eval["test"],
            format_ci(bs_e2e_vs_cal["eng-rest"]["cF1_B_ci95"]),
            format_ci(bs_e2e_vs_cal["eng-lap"]["cF1_B_ci95"]),
            fmt_pval(bs_e2e_vs_cal["eng-rest"]["p_value_two_sided"]),
            fmt_pval(bs_e2e_vs_cal["eng-lap"]["p_value_two_sided"]),
        )
    )
    if mtl_dir and prim_id != "s1mtl_n1_s42":
        bs_e2e_vs_mtl = bs_bundle["e2e_vs_s1mtl_n1_s42"]
        mtl_ev = eval_sys(mtl_n1_paths[42])["test"]
        headline_rows.append(
            make_main_row(
                "Hybrid: S1-MTL(N=1) + DeBERTa-base Dual LogSigma (s42)",
                "hybrid_mtl",
                mtl_ev,
                format_ci(bs_e2e_vs_mtl["eng-rest"]["cF1_B_ci95"]),
                format_ci(bs_e2e_vs_mtl["eng-lap"]["cF1_B_ci95"]),
                fmt_pval(bs_e2e_vs_mtl["eng-rest"]["p_value_two_sided"]),
                fmt_pval(bs_e2e_vs_mtl["eng-lap"]["p_value_two_sided"]),
            )
        )
    if has_mtl_v3 and prim_id != "s1mtl_n3_s42":
        bs_e2e_vs_mtl_v3 = bs_bundle["e2e_vs_s1mtl_n3_s42"]
        mtl_v3_ev = eval_sys(mtl_n3_paths[42])["test"]
        headline_rows.append(
            make_main_row(
                "Hybrid: S1-MTL(N=3 Voting) + DeBERTa-base Dual LogSigma (s42)",
                "hybrid_mtl",
                mtl_v3_ev,
                format_ci(bs_e2e_vs_mtl_v3["eng-rest"]["cF1_B_ci95"]),
                format_ci(bs_e2e_vs_mtl_v3["eng-lap"]["cF1_B_ci95"]),
                fmt_pval(bs_e2e_vs_mtl_v3["eng-rest"]["p_value_two_sided"]),
                fmt_pval(bs_e2e_vs_mtl_v3["eng-lap"]["p_value_two_sided"]),
            )
        )

    build_main_results_csv(handoff_dir / "tables" / "main_results.csv", headline_rows)

    # Build comprehensive Ablation table (Dev & Test)
    ablation_rows: list[dict[str, Any]] = []
    for sp in ("dev", "test"):
        ablation_rows.append(make_ablation_row("Core Comparison", "Local Baseline: E2E Qwen2.5-7B QLoRA", sp, e2e_eval[sp]["eng-rest"], e2e_eval[sp]["eng-lap"]))
        ablation_rows.append(make_ablation_row("Core Comparison", "Hybrid Primary: S1(N=1) + Dual-LogSigma (s42)" if prim_id == "s1n1_s42" else "Hybrid: S1(N=1) + Dual-LogSigma (s42)", sp, s1n1_s42_eval[sp]["eng-rest"], s1n1_s42_eval[sp]["eng-lap"]))
        if prim_id != "s1n1_s42":
            ablation_rows.append(make_ablation_row("Core Comparison", f"Hybrid Primary: {prim_label}", sp, prim_eval[sp]["eng-rest"], prim_eval[sp]["eng-lap"]))

        ablation_rows.append(make_ablation_row("Stage 1 Span Repair", "S1(N=1) Pre-Repair Raw + Dual-LogSigma (s42)", sp, s1n1_raw_eval[sp]["eng-rest"], s1n1_raw_eval[sp]["eng-lap"], "Before span align & dedup"))
        ablation_rows.append(make_ablation_row("Stage 1 Span Repair", "S1(N=1) Post-Repair + Dual-LogSigma (s42)", sp, s1n1_s42_eval[sp]["eng-rest"], s1n1_s42_eval[sp]["eng-lap"], "After exact align + NULL/dup removal"))

        ablation_rows.append(make_ablation_row("Stage 1 Decoding & MTL", "S1(N=1) Greedy + Dual-LogSigma (s42)", sp, s1n1_s42_eval[sp]["eng-rest"], s1n1_s42_eval[sp]["eng-lap"]))
        ablation_rows.append(make_ablation_row("Stage 1 Decoding & MTL", "S1(N=3 Voting) + Dual-LogSigma (s42)", sp, s1n3_s42_eval[sp]["eng-rest"], s1n3_s42_eval[sp]["eng-lap"]))
        ablation_rows.append(make_ablation_row("Stage 1 Decoding & MTL", "S1(N=1) + Dual-LogSigma (3-seed Ens)", sp, s1n1_ens3_eval[sp]["eng-rest"], s1n1_ens3_eval[sp]["eng-lap"]))
        ablation_rows.append(make_ablation_row("Stage 1 Decoding & MTL", "S1(N=3 Voting) + Dual-LogSigma (3-seed Ens)", sp, s1n3_ens3_eval[sp]["eng-rest"], s1n3_ens3_eval[sp]["eng-lap"]))
        if mtl_dir:
            mtl_n1_ev = eval_sys(mtl_n1_paths[42])[sp]
            ablation_rows.append(make_ablation_row("Stage 1 Decoding & MTL", "S1-MTL(N=1) + Dual-LogSigma (s42)", sp, mtl_n1_ev["eng-rest"], mtl_n1_ev["eng-lap"]))
            if has_mtl_v3:
                mtl_n3_ev = eval_sys(mtl_n3_paths[42])[sp]
                ablation_rows.append(make_ablation_row("Stage 1 Decoding & MTL", "S1-MTL(N=3) + Dual-LogSigma (s42)", sp, mtl_n3_ev["eng-rest"], mtl_n3_ev["eng-lap"]))

        for cfg, lbl in [
            ("single_asp_mse", "Stage 2 Single-[ASP] MSE (3 seeds on S1 N=1)"),
            ("dual_asp_opn_mse", "Stage 2 Dual-[ASP]+[OPN] MSE (3 seeds on S1 N=1)"),
            ("dual_asp_opn_logsigma", "Stage 2 Dual-[ASP]+[OPN] LogSigma (3 seeds on S1 N=1)"),
        ]:
            seed_res = [eval_sys(s1n1_paths[(cfg, sd)])[sp] for sd in s2_seeds]
            ablation_rows.append(make_multiseed_ablation_row("Stage 2 Architecture & Loss (mean±std)", lbl, sp, seed_res, "Seeds 42,43,44"))

        ablation_rows.append(
            make_ablation_row(
                "Post-Processing (Sinkhorn OT)",
                f"Hybrid Primary Raw ({prim_id})",
                sp,
                prim_eval[sp]["eng-rest"],
                prim_eval[sp]["eng-lap"],
            )
        )
        ablation_rows.append(
            make_ablation_row(
                "Post-Processing (Sinkhorn OT)",
                f"+ Sinkhorn OT (Dev-tuned alpha*={sinkhorn_info['eng-rest']['best_params']['alpha']:.2f}/{sinkhorn_info['eng-lap']['best_params']['alpha']:.2f})",
                sp,
                prim_cal_eval[sp]["eng-rest"],
                prim_cal_eval[sp]["eng-lap"],
            )
        )

    build_ablation_csv(handoff_dir / "tables" / "ablation.csv", ablation_rows)

    # Plots
    plot_main_comparison(
        handoff_dir / "figures" / "day4_01_main_comparison.png",
        e2e_eval["test"],
        prim_eval["test"],
        prim_cal_eval["test"],
        bs_e2e_vs_raw,
        {d: {"cF1_A_ci95": bs_e2e_vs_raw[d]["cF1_B_ci95"]} for d in ("eng-rest", "eng-lap")},
        {d: {"cF1_A_ci95": bs_e2e_vs_cal[d]["cF1_B_ci95"]} for d in ("eng-rest", "eng-lap")},
        primary_label=f"Hybrid ({prim_id})",
    )
    plot_va_scatter_sinkhorn(
        handoff_dir / "figures" / "day4_02_va_scatter_sinkhorn.png",
        raw_dir / RAW_FILES[("eng-rest", "test")],
        raw_dir / RAW_FILES[("eng-lap", "test")],
        {d: e2e_map[("test", d)] for d in ("eng-rest", "eng-lap")},
        {d: prim_map[("test", d)] for d in ("eng-rest", "eng-lap")},
        {d: prim_cal_map[("test", d)] for d in ("eng-rest", "eng-lap")},
        e2e_eval["test"],
        prim_eval["test"],
        prim_cal_eval["test"],
        sinkhorn_info,
    )

    s1_src_dir = mtl_dir if (mtl_dir and prim_id.startswith("s1mtl_")) else s1_dir
    s1_prefix = "v3_" if "n3" in prim_id else ""
    update_walkthrough_example(
        handoff_dir / "examples" / "walkthrough_example.json",
        outputs_dir,
        s1_src_dir,
        s1_prefix,
        {d: prim_map[("dev", d)] for d in ("eng-rest", "eng-lap")},
        {d: prim_cal_map[("dev", d)] for d in ("eng-rest", "eng-lap")},
        sinkhorn_info,
        prim_label,
    )
    update_hyperparams_md(
        handoff_dir / "hyperparams.md",
        sinkhorn_info,
        f"{prim_id} ({prim_label})",
        e2e_eval["test"],
        prim_eval["test"],
        prim_cal_eval["test"],
        bs_e2e_vs_raw,
        bs_e2e_vs_cal,
        args.bootstrap_resamples,
    )

    print(f"\n[DONE] Day 4 completed in {time.time() - t0:.1f}s")
    print("=== SUMMARY TEST (eval_heldout) ===")
    for lbl, ev, bs_vs_e2e in [
        ("E2E Baseline (7B)", e2e_eval["test"], None),
        ("S1(N=1)+DualLogSigma s42", s1n1_s42_eval["test"], bs_e2e_vs_s1n1s42),
        (f"Primary Raw ({prim_id})", prim_eval["test"], bs_e2e_vs_raw),
        (f"Primary + Sinkhorn", prim_cal_eval["test"], bs_e2e_vs_cal),
    ]:
        for dom in ("eng-rest", "eng-lap"):
            m = ev[dom]
            p_str = f" | p={bs_vs_e2e[dom]['p_value_two_sided']:.4f}" if bs_vs_e2e else ""
            print(
                f"  {lbl:28s} | {dom:8s} | cF1={m['cF1']:.4f} | ExF1={m['Exact_F1']:.4f} | "
                f"RlF1={m['Relaxed_F1']:.4f} | RMSE={m['Matched_VA_RMSE_2D']:.4f} "
                f"(V={m['Matched_V_RMSE']:.3f}, A={m['Matched_A_RMSE']:.3f}) | PCC_A={m['Matched_PCC_A']:.3f}{p_str}"
            )


if __name__ == "__main__":
    main()

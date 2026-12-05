"""Export Day 3 walkthrough_example.json using real Dev sentences and trained Stage 2 checkpoints."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


def _imp(name: str):
    import sys

    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module(name)


S1 = _imp("03_stage1_train_infer")
S2 = _imp("04_stage2_deberta")
D_MAX = math.sqrt(128.0)


def pick_rich_dev_sentence(jsonl_path: Path, domain: str) -> dict[str, Any]:
    rows = S1.load_raw_records(jsonl_path, domain)
    candidates = []
    for r in rows:
        items = r["Items"]
        if len(items) < 2:
            continue
        has_mod = any(len(it["Opinion"].split()) >= 2 for it in items)
        has_contrast = any(w in r["Text"].lower() for w in ("but ", "though ", "however ", "although "))
        score = (3 if has_contrast else 0) + (2 if has_mod else 0) + min(len(items), 3)
        candidates.append((score, len(r["Text"]), r))
    # Sort descending by score, preferring concise readable sentences (~70-160 chars)
    candidates.sort(key=lambda x: (-x[0], abs(x[1] - 100)))
    return candidates[0][2]


def run_stage2_on_record(ckpt_dir: Path, rec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta = json.loads((ckpt_dir / "config_meta.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())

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

    insts = [
        {
            "ID": rec["ID"],
            "ItemIdx": i,
            "Domain": rec["Domain"],
            "Text": rec["Text"],
            "Aspect": it["Aspect"],
            "Opinion": it["Opinion"],
            "V": float(it["VA"].split("#")[0]),
            "A": float(it["VA"].split("#")[1]),
        }
        for i, it in enumerate(rec["Items"])
    ]
    ds = S2.Stage2Dataset(insts, tok, marker_mode=meta["marker_mode"], max_length=meta["max_length"])
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=S2.make_collate_fn(tok.pad_token_id))
    vp, ap = S2.predict_instances(model, loader, device, use_bf16=use_bf16)

    per_item = []
    for it, v_hat, a_hat in zip(rec["Items"], vp, ap):
        marked = S2.format_marked_sentence(rec["Text"], rec["Domain"], it["Aspect"], it["Opinion"], meta["marker_mode"])
        per_item.append(
            {
                "Aspect": it["Aspect"],
                "Opinion": it["Opinion"],
                "marked_input": marked,
                "pred_V": round(float(v_hat), 2),
                "pred_A": round(float(a_hat), 2),
                "pred_VA": f"{float(v_hat):.2f}#{float(a_hat):.2f}",
            }
        )

    sigma_v = float(torch.exp(0.5 * model.log_var_v).item())
    sigma_a = float(torch.exp(0.5 * model.log_var_a).item())
    model_info = {
        "ckpt_dir": str(ckpt_dir),
        "marker_mode": meta["marker_mode"],
        "loss_type": meta["loss_type"],
        "sigma_V": round(sigma_v, 4),
        "sigma_A": round(sigma_a, 4),
        "weight_V": round(0.5 / (sigma_v**2), 4),
        "weight_A": round(0.5 / (sigma_a**2), 4),
    }
    return per_item, model_info


def calc_sample_cf1(gold_items: list[dict[str, Any]], pred_items: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    ctp_total = 0.0
    for g, p in zip(gold_items, pred_items):
        gv, ga = map(float, g["VA"].split("#"))
        pv, pa = float(p["pred_V"]), float(p["pred_A"])
        euclid = math.sqrt((pv - gv) ** 2 + (pa - ga) ** 2)
        norm_d = euclid / D_MAX
        ctp = max(0.0, 1.0 - norm_d)
        ctp_total += ctp
        rows.append(
            {
                "Aspect": g["Aspect"],
                "Opinion": g["Opinion"],
                "gold_VA": g["VA"],
                "pred_VA": p["pred_VA"],
                "raw_euclid_dist": round(euclid, 4),
                "normalized_dist_div_sqrt128": round(norm_d, 4),
                "cTP": round(ctp, 4),
            }
        )
    n = len(gold_items)
    c_prec = ctp_total / n
    c_rec = ctp_total / n
    c_f1 = 2 * c_prec * c_rec / (c_prec + c_rec) if (c_prec + c_rec) > 0 else 0.0
    return {
        "per_triplet": rows,
        "total_cTP": round(ctp_total, 4),
        "num_gold": n,
        "num_pred": n,
        "cPrecision": round(c_prec, 4),
        "cRecall": round(c_rec, 4),
        "cF1": round(c_f1, 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    abl_dir = root / "outputs" / "stage2_ablation"

    best_info = json.loads((abl_dir / "best_stage2_checkpoint.json").read_text(encoding="utf-8"))
    best_ckpt = Path(best_info["best_ckpt_dir"])
    base_ckpt = abl_dir / "single_asp_mse_s42"

    examples_out = []
    for dom, fn in [("eng-rest", "eng_restaurant_dev_task2.jsonl"), ("eng-lap", "eng_laptop_dev_task2.jsonl")]:
        rec = pick_rich_dev_sentence(raw_dir / fn, dom)
        s1_pairs = [{"Aspect": it["Aspect"], "Opinion": it["Opinion"]} for it in rec["Items"]]
        repaired_check, repair_stats = S1.repair_and_format_items(s1_pairs, rec["Text"], mode="stage1", filter_null_pred=True)

        base_preds, base_info = run_stage2_on_record(base_ckpt, rec)
        prop_preds, prop_info = run_stage2_on_record(best_ckpt, rec)

        paired_stage2 = []
        for bp, pp, g in zip(base_preds, prop_preds, rec["Items"]):
            paired_stage2.append(
                {
                    "Aspect": g["Aspect"],
                    "Opinion": g["Opinion"],
                    "gold_VA": g["VA"],
                    "marked_input_single_asp": bp["marked_input"],
                    "baseline_single_asp_mse_VA": bp["pred_VA"],
                    "marked_input_dual_asp_opn": pp["marked_input"],
                    "proposed_dual_logsigma_VA_raw": pp["pred_VA"],
                }
            )

        examples_out.append(
            {
                "domain": dom,
                "ID": rec["ID"],
                "step1_input": {
                    "sentence": rec["Text"],
                    "gold_triplets": rec["Items"],
                },
                "step2_stage1_prompt_and_target": {
                    "system_prompt": S1.SYSTEM_PROMPTS["stage1"],
                    "user_prompt": S1.build_user_prompt(dom, rec["Text"], "stage1"),
                    "target_or_oracle_stage1_json": s1_pairs,
                    "after_span_repair": [{"Aspect": x["Aspect"], "Opinion": x["Opinion"]} for x in repaired_check],
                    "repair_stats": repair_stats,
                },
                "step3_stage2_regression": {
                    "baseline_model": base_info,
                    "proposed_model": prop_info,
                    "per_triplet_predictions": paired_stage2,
                },
                "step4_sinkhorn_calibration": {
                    "status": "pending_day4_sinkhorn",
                    "note": "To be updated on Day 4 after Sinkhorn OT calibration on held-out / dev batch.",
                },
                "step5_cf1_hand_calculation_under_oracle_spans": {
                    "baseline_single_asp_mse": calc_sample_cf1(rec["Items"], base_preds),
                    "proposed_dual_logsigma_raw": calc_sample_cf1(rec["Items"], prop_preds),
                },
            }
        )

    out_path = root / "handoff_for_report" / "examples" / "walkthrough_example.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(examples_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved walkthrough examples to {out_path}")


if __name__ == "__main__":
    main()

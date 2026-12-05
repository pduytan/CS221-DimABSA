"""Day 3 Stage 2 Multi-Seed Ablation Runner (3 configs x 3 seeds = 9 runs on RTX 5060)."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


CONFIGS = [
    {"name": "single_asp_mse", "marker_mode": "single_asp", "loss_type": "mse"},
    {"name": "dual_asp_opn_mse", "marker_mode": "dual_asp_opn", "loss_type": "mse"},
    {"name": "dual_asp_opn_logsigma", "marker_mode": "dual_asp_opn", "loss_type": "logsigma_mse"},
]
SEEDS = [42, 43, 44]


def collect_and_export(root: Path) -> None:
    abl_dir = root / "outputs" / "stage2_ablation"
    tables_dir = root / "handoff_for_report" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for cfg in CONFIGS:
        for seed in SEEDS:
            rdir = abl_dir / f"{cfg['name']}_s{seed}"
            meta_path = rdir / "config_meta.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            best = meta["best_summary"]
            for dom in ("eng-rest", "eng-lap", "combined"):
                m = best[dom]
                row = {
                    "config": cfg["name"],
                    "marker_mode": cfg["marker_mode"],
                    "loss_type": cfg["loss_type"],
                    "seed": seed,
                    "domain": dom,
                    "n": m["n"],
                    "VA_RMSE_2D": m["VA_RMSE_2D"],
                    "V_RMSE": m["V_RMSE"],
                    "A_RMSE": m["A_RMSE"],
                    "PCC_V": m["PCC_V"],
                    "PCC_A": m["PCC_A"],
                    "Oracle_Span_cF1": m.get("Oracle_Span_cF1", ""),
                    "best_epoch": best["best_epoch"],
                    "sigma_V": best.get("sigma_V", 1.0),
                    "sigma_A": best.get("sigma_A", 1.0),
                    "peak_vram_gb": meta.get("peak_vram_gb", ""),
                    "elapsed_sec": meta.get("elapsed_sec", ""),
                    "ckpt_dir": str(rdir),
                }
                run_rows.append(row)
                grouped.setdefault((cfg["name"], dom), []).append(row)

    if not run_rows:
        return

    runs_csv = tables_dir / "stage2_ablation_dev_runs.csv"
    with runs_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(run_rows[0].keys()))
        w.writeheader()
        w.writerows(run_rows)

    summary_rows: list[dict[str, Any]] = []
    for cfg in CONFIGS:
        for dom in ("eng-rest", "eng-lap", "combined"):
            items = grouped.get((cfg["name"], dom), [])
            if not items:
                continue

            def _ms(key: str) -> tuple[float, float]:
                vals = [float(x[key]) for x in items]
                return round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)

            va_m, va_s = _ms("VA_RMSE_2D")
            v_m, v_s = _ms("V_RMSE")
            a_m, a_s = _ms("A_RMSE")
            pv_m, pv_s = _ms("PCC_V")
            pa_m, pa_s = _ms("PCC_A")
            sv_m, _ = _ms("sigma_V")
            sa_m, _ = _ms("sigma_A")
            cf1_vals = [float(x["Oracle_Span_cF1"]) for x in items if x["Oracle_Span_cF1"] != ""]
            cf1_str = (
                f"{np.mean(cf1_vals):.4f} ± {np.std(cf1_vals, ddof=1) if len(cf1_vals) > 1 else 0.0:.4f}"
                if cf1_vals
                else ""
            )
            summary_rows.append(
                {
                    "config": cfg["name"],
                    "marker_mode": cfg["marker_mode"],
                    "loss_type": cfg["loss_type"],
                    "domain": dom,
                    "num_seeds": len(items),
                    "VA_RMSE_2D_mean": va_m,
                    "VA_RMSE_2D_std": va_s,
                    "VA_RMSE_2D_fmt": f"{va_m:.4f} ± {va_s:.4f}",
                    "V_RMSE_fmt": f"{v_m:.4f} ± {v_s:.4f}",
                    "A_RMSE_fmt": f"{a_m:.4f} ± {a_s:.4f}",
                    "PCC_V_fmt": f"{pv_m:.4f} ± {pv_s:.4f}",
                    "PCC_A_fmt": f"{pa_m:.4f} ± {pa_s:.4f}",
                    "Oracle_Span_cF1_fmt": cf1_str,
                    "sigma_V_mean": sv_m,
                    "sigma_A_mean": sa_m,
                }
            )

    sum_csv = tables_dir / "stage2_ablation_dev.csv"
    with sum_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    abl_dir = root / "outputs" / "stage2_ablation"
    abl_dir.mkdir(parents=True, exist_ok=True)

    # Reuse Day 2 single_asp_mse seed 42 checkpoint so we don't duplicate an identical run
    day2_dir = root / "outputs" / "stage2_baseline_single_asp_mse"
    s42_dest = abl_dir / "single_asp_mse_s42"
    if (day2_dir / "dev_metrics.json").exists() and not (s42_dest / "dev_metrics.json").exists():
        shutil.copytree(day2_dir, s42_dest, dirs_exist_ok=True)
        print(f"[REUSED] Copied Day 2 seed 42 baseline to {s42_dest}")

    stage2_script = root / "src" / "04_stage2_deberta.py"
    for cfg in CONFIGS:
        for seed in SEEDS:
            out_dir = abl_dir / f"{cfg['name']}_s{seed}"
            if (out_dir / "dev_metrics.json").exists():
                print(f"[SKIP] Already completed: {out_dir.name}")
                collect_and_export(root)
                continue

            print(f"\n=== RUNNING {cfg['name']} | seed={seed} ===")
            cmd = [
                sys.executable,
                str(stage2_script),
                "--model_name",
                "microsoft/deberta-v3-base",
                "--marker_mode",
                cfg["marker_mode"],
                "--loss_type",
                cfg["loss_type"],
                "--train_null_mode",
                "explicit_only",
                "--epochs",
                "5",
                "--batch_size",
                "16",
                "--grad_accum",
                "2",
                "--lr",
                "2e-5",
                "--lr_log_var",
                "5e-3",
                "--seed",
                str(seed),
                "--output_dir",
                str(out_dir),
            ]
            subprocess.run(cmd, check=True)
            collect_and_export(root)

    # Select best overall Stage 2 checkpoint across Dual-Marker LogSigma (lowest combined VA_RMSE_2D)
    best_cfg_info = None
    best_rmse = float("inf")
    for seed in SEEDS:
        rdir = abl_dir / f"dual_asp_opn_logsigma_s{seed}"
        if (rdir / "dev_metrics.json").exists():
            dm = json.loads((rdir / "dev_metrics.json").read_text(encoding="utf-8"))
            rmse = float(dm["combined"]["VA_RMSE_2D"])
            if rmse < best_rmse:
                best_rmse = rmse
                best_cfg_info = {"best_ckpt_dir": str(rdir), "seed": seed, "combined_VA_RMSE_2D": rmse, "metrics": dm}
    if best_cfg_info:
        (abl_dir / "best_stage2_checkpoint.json").write_text(
            json.dumps(best_cfg_info, indent=2), encoding="utf-8"
        )
        print(f"\n[BEST STAGE 2] {best_cfg_info['best_ckpt_dir']} (combined VA_RMSE_2D={best_rmse:.4f})")

    sum_csv = root / "handoff_for_report" / "tables" / "stage2_ablation_dev.csv"
    if sum_csv.exists():
        print("\n=== FINAL STAGE 2 ABLATION SUMMARY ===")
        print(sum_csv.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    main()

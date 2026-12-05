"""Day 1 EDA (Train/Dev detailed + Test count/NULL sanity only) and stratified 50-sample Excel export."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from scipy.stats import pearsonr

SEED = 42


def load_raw_split(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items = obj.get("Quadruplet") or obj.get("Triplet") or []
            rows.append(
                {
                    "ID": str(obj["ID"]),
                    "Text": str(obj.get("Text", "")),
                    "Items": items,
                }
            )
    return rows


def is_null(val: str) -> bool:
    return val.strip().lower() == "null"


def word_count_non_null(val: str) -> int:
    if is_null(val):
        return 0
    return len(val.strip().split())


def compute_split_stats(domain: str, split: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    num_texts = len(rows)
    all_items = [it for r in rows for it in r["Items"]]
    num_triplets = len(all_items)

    null_a = sum(1 for it in all_items if is_null(it["Aspect"]))
    null_o = sum(1 for it in all_items if is_null(it["Opinion"]))
    any_null = sum(1 for it in all_items if is_null(it["Aspect"]) or is_null(it["Opinion"]))

    base: dict[str, Any] = {
        "domain": domain,
        "split": split,
        "num_texts": num_texts,
        "num_triplets": num_triplets,
        "triplets_per_text": round(num_triplets / num_texts, 4) if num_texts else 0.0,
        "null_aspect_cnt": null_a,
        "null_aspect_pct": round(100.0 * null_a / num_triplets, 2) if num_triplets else 0.0,
        "null_opinion_cnt": null_o,
        "null_opinion_pct": round(100.0 * null_o / num_triplets, 2) if num_triplets else 0.0,
        "any_null_pct": round(100.0 * any_null / num_triplets, 2) if num_triplets else 0.0,
    }

    if split == "test":
        # Strictly keep Test text & VA distributions unseen during EDA / development!
        for col in (
            "avg_aspect_words",
            "avg_opinion_words",
            "multiword_aspect_pct",
            "multiword_opinion_pct",
            "v_mean",
            "v_std",
            "a_mean",
            "a_std",
            "va_pearson_r",
            "lowercase_text_pct",
            "duplicate_ao_in_gold_cnt",
        ):
            base[col] = "HELD_OUT"
        return base

    a_lens = [word_count_non_null(it["Aspect"]) for it in all_items if not is_null(it["Aspect"])]
    o_lens = [word_count_non_null(it["Opinion"]) for it in all_items if not is_null(it["Opinion"])]

    vas = [tuple(map(float, it["VA"].split("#"))) for it in all_items]
    vs = np.array([v for v, _ in vas], dtype=np.float64)
    ars = np.array([a for _, a in vas], dtype=np.float64)
    va_r = float(pearsonr(vs, ars)[0]) if len(vs) >= 2 else float("nan")

    lowercase_cnt = sum(1 for r in rows if r["Text"] == r["Text"].lower())
    dup_ao = 0
    for r in rows:
        seen: Counter[tuple[str, str]] = Counter()
        for it in r["Items"]:
            seen[(it["Aspect"].strip().lower(), it["Opinion"].strip().lower())] += 1
        dup_ao += sum(c - 1 for c in seen.values() if c > 1)

    base.update(
        {
            "avg_aspect_words": round(float(np.mean(a_lens)), 3) if a_lens else 0.0,
            "avg_opinion_words": round(float(np.mean(o_lens)), 3) if o_lens else 0.0,
            "multiword_aspect_pct": round(100.0 * sum(1 for x in a_lens if x >= 2) / len(a_lens), 2)
            if a_lens
            else 0.0,
            "multiword_opinion_pct": round(100.0 * sum(1 for x in o_lens if x >= 2) / len(o_lens), 2)
            if o_lens
            else 0.0,
            "v_mean": round(float(vs.mean()), 3),
            "v_std": round(float(vs.std()), 3),
            "a_mean": round(float(ars.mean()), 3),
            "a_std": round(float(ars.std()), 3),
            "va_pearson_r": round(va_r, 4),
            "lowercase_text_pct": round(100.0 * lowercase_cnt / num_texts, 2),
            "duplicate_ao_in_gold_cnt": dup_ao,
        }
    )
    return base


def plot_eda_figures(data_map: dict[tuple[str, str], list[dict[str, Any]]], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    domains = [("eng-rest", "English Restaurant (eng-rest)"), ("eng-lap", "English Laptop (eng-lap)")]
    colors = {"train": "#2b6cb0", "dev": "#dd6b20"}

    # Figure 1: Triplets per text
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    buckets = ["1", "2", "3", "4+"]
    x = np.arange(len(buckets))
    w = 0.36
    for ax, (dom, title) in zip(axes, domains):
        for idx, sp in enumerate(["train", "dev"]):
            rows = data_map[(dom, sp)]
            cnts = [0, 0, 0, 0]
            for r in rows:
                k = len(r["Items"])
                if k <= 1:
                    cnts[0] += 1
                elif k == 2:
                    cnts[1] += 1
                elif k == 3:
                    cnts[2] += 1
                else:
                    cnts[3] += 1
            pcts = [100.0 * c / len(rows) for c in cnts]
            offset = -w / 2 if idx == 0 else w / 2
            bars = ax.bar(x + offset, pcts, w, label=f"{sp.upper()} (n={len(rows)})", color=colors[sp], alpha=0.9)
            for b, p in zip(bars, pcts):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{p:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.set_xticks(x, buckets)
        ax.set_xlabel("Triplets per Sentence")
        ax.set_ylim(0, 82)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Percentage of Sentences (%)")
    fig.suptitle("Triplet Density per Sentence: Train (ACOS) vs Dev (Yelp / Amazon 2023)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_01_triplets_per_text.png", dpi=300)
    plt.close(fig)

    # Figure 2: Span word lengths for Aspect (A) and Opinion (O)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey="row")
    len_buckets = ["1", "2", "3", "4+"]
    x = np.arange(len(len_buckets))
    for col_i, (dom, dom_label) in enumerate(domains):
        for row_i, field in enumerate(["Aspect", "Opinion"]):
            ax = axes[row_i, col_i]
            for sp_i, sp in enumerate(["train", "dev"]):
                rows = data_map[(dom, sp)]
                lens = [
                    word_count_non_null(it[field])
                    for r in rows
                    for it in r["Items"]
                    if not is_null(it[field])
                ]
                cnts = [
                    sum(1 for l in lens if l == 1),
                    sum(1 for l in lens if l == 2),
                    sum(1 for l in lens if l == 3),
                    sum(1 for l in lens if l >= 4),
                ]
                pcts = [100.0 * c / len(lens) for c in cnts]
                offset = -w / 2 if sp_i == 0 else w / 2
                bars = ax.bar(x + offset, pcts, w, label=f"{sp.upper()} (mean={np.mean(lens):.2f}w)", color=colors[sp], alpha=0.9)
                for b, p in zip(bars, pcts):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{p:.1f}%", ha="center", va="bottom", fontsize=8)
            ax.set_title(f"{dom_label} — {field} Span Length")
            ax.set_xticks(x, len_buckets)
            ax.set_xlabel("Word Count (excluding NULL)")
            ax.set_ylim(0, 96)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(frameon=False, fontsize=8.5)
    axes[0, 0].set_ylabel("Percentage of Spans (%)")
    axes[1, 0].set_ylabel("Percentage of Spans (%)")
    fig.suptitle("Aspect & Opinion Word Length Distribution (Train vs Dev)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_02_span_lengths.png", dpi=300)
    plt.close(fig)

    # Figure 3: NULL & Multi-word Rates across Train vs Dev
    groups = ["eng-rest\nTrain", "eng-rest\nDev", "eng-lap\nTrain", "eng-lap\nDev"]
    keys = [("eng-rest", "train"), ("eng-rest", "dev"), ("eng-lap", "train"), ("eng-lap", "dev")]
    null_a_pcts, null_o_pcts, mw_a_pcts, mw_o_pcts = [], [], [], []
    for dom, sp in keys:
        items = [it for r in data_map[(dom, sp)] for it in r["Items"]]
        null_a_pcts.append(100.0 * sum(1 for it in items if is_null(it["Aspect"])) / len(items))
        null_o_pcts.append(100.0 * sum(1 for it in items if is_null(it["Opinion"])) / len(items))
        al = [word_count_non_null(it["Aspect"]) for it in items if not is_null(it["Aspect"])]
        ol = [word_count_non_null(it["Opinion"]) for it in items if not is_null(it["Opinion"])]
        mw_a_pcts.append(100.0 * sum(1 for l in al if l >= 2) / len(al))
        mw_o_pcts.append(100.0 * sum(1 for l in ol if l >= 2) / len(ol))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    gx = np.arange(len(groups))
    bw = 0.19
    series = [
        ("NULL Aspect (%)", null_a_pcts, "#718096"),
        ("NULL Opinion (%)", null_o_pcts, "#a0aec0"),
        ("Multi-word Aspect >=2w (%)", mw_a_pcts, "#2b6cb0"),
        ("Multi-word Opinion >=2w (%)", mw_o_pcts, "#dd6b20"),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        pos = gx + (i - 1.5) * bw
        bars = ax.bar(pos, vals, bw, label=lbl, color=col, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(gx, groups)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, max(mw_a_pcts + mw_o_pcts + null_a_pcts + null_o_pcts) + 8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=2, frameon=False)
    ax.set_title("Implicit (NULL) & Multi-Word Modifier Rates: Train (ACOS) vs Dev (Yelp / Amazon 2023)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_03_null_and_multiword.png", dpi=300)
    plt.close(fig)

    # Figure 4: 2D Valence-Arousal Distribution (Train vs Dev)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), sharex=True, sharey=True)
    for col_i, (dom, dom_label) in enumerate(domains):
        for row_i, sp in enumerate(["train", "dev"]):
            ax = axes[row_i, col_i]
            items = [it for r in data_map[(dom, sp)] for it in r["Items"]]
            vs = np.array([float(it["VA"].split("#")[0]) for it in items])
            ars = np.array([float(it["VA"].split("#")[1]) for it in items])
            ax.scatter(vs, ars, s=14 if sp == "train" else 22, alpha=0.25 if sp == "train" else 0.55, color=colors[sp], edgecolors="none")
            ax.axvline(5.0, color="#4a5568", linestyle="--", linewidth=0.9, alpha=0.7)
            ax.axhline(5.0, color="#4a5568", linestyle="--", linewidth=0.9, alpha=0.7)
            mv, ma = vs.mean(), ars.mean()
            ax.scatter([mv], [ma], s=110, marker="X", color="#1a202c", edgecolor="white", linewidth=0.9, label=f"Mean ({mv:.2f}, {ma:.2f})")
            ax.set_xlim(0.8, 9.2)
            ax.set_ylim(0.8, 9.2)
            ax.set_title(f"{dom_label} — {sp.upper()} (n={len(items)})")
            ax.grid(True, linestyle=":", alpha=0.35)
            ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    axes[1, 0].set_xlabel("Valence (1 = Negative, 9 = Positive)")
    axes[1, 1].set_xlabel("Valence (1 = Negative, 9 = Positive)")
    axes[0, 0].set_ylabel("Arousal (1 = Calm/Low, 9 = Excited/High)")
    axes[1, 0].set_ylabel("Arousal (1 = Calm/Low, 9 = Excited/High)")
    fig.suptitle("2D Valence-Arousal Distribution: Train (ACOS) vs Dev (Yelp / Amazon 2023)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_04_va_distribution_2d.png", dpi=300)
    plt.close(fig)


def sample_stratified_25(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    domain_label: str,
    prefix: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample 15 Train (5 simple, 5 multi, 5 hard) + 10 Dev (~5 single, ~5 multi) without overlap."""
    used_train_ids: set[str] = set()

    def pick(pool: list[dict[str, Any]], k: int, fallback_pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
        avail = [r for r in pool if r["ID"] not in used_train_ids]
        avail_sorted = sorted(avail, key=lambda x: x["ID"])
        if len(avail_sorted) >= k:
            chosen = rng.sample(avail_sorted, k)
        else:
            chosen = list(avail_sorted)
            fb = sorted([r for r in fallback_pool if r["ID"] not in used_train_ids and r["ID"] not in {c["ID"] for c in chosen}], key=lambda x: x["ID"])
            chosen.extend(rng.sample(fb, k - len(chosen)))
        for c in chosen:
            used_train_ids.add(c["ID"])
        return chosen

    def has_any_null(r: dict[str, Any]) -> bool:
        return any(is_null(it["Aspect"]) or is_null(it["Opinion"]) for it in r["Items"])

    def has_multiword_opinion(r: dict[str, Any]) -> bool:
        return any(word_count_non_null(it["Opinion"]) >= 2 for it in r["Items"])

    train_hard_pool = [r for r in train_rows if has_any_null(r) or has_multiword_opinion(r)]
    train_simple_pool = [r for r in train_rows if len(r["Items"]) == 1 and not has_any_null(r)]
    train_multi_pool = [r for r in train_rows if len(r["Items"]) >= 2 and not has_any_null(r)]

    # Sample hard first (guarantees coverage of NULL & long modifier opinions), then simple, then multi
    chosen_hard = pick(train_hard_pool, 5, train_rows)
    chosen_simple = pick(train_simple_pool, 5, train_rows)
    chosen_multi = pick(train_multi_pool, 5, train_rows)
    train_selected = [(r, "Train") for r in (chosen_simple + chosen_multi + chosen_hard)]

    # Dev: 5 single-triplet + 5 multi-triplet
    dev_single = sorted([r for r in dev_rows if len(r["Items"]) == 1], key=lambda x: x["ID"])
    dev_multi = sorted([r for r in dev_rows if len(r["Items"]) >= 2], key=lambda x: x["ID"])
    k_single = min(5, len(dev_single))
    k_multi = min(5, len(dev_multi))
    picked_dev = rng.sample(dev_single, k_single) + rng.sample(dev_multi, k_multi)
    if len(picked_dev) < 10:
        picked_ids = {r["ID"] for r in picked_dev}
        rem = sorted([r for r in dev_rows if r["ID"] not in picked_ids], key=lambda x: x["ID"])
        picked_dev.extend(rng.sample(rem, 10 - len(picked_dev)))
    dev_selected = [(r, "Dev") for r in picked_dev]

    formatted: list[dict[str, Any]] = []
    for idx, (row, sp) in enumerate(train_selected + dev_selected, start=1):
        items = row["Items"]
        triplets_str = "; ".join(f"({it['Aspect']}, {it['Opinion']}, {it['VA']})" for it in items)
        co_null = "Co" if any(is_null(it["Aspect"]) or is_null(it["Opinion"]) for it in items) else "Khong"
        o_lens_str = "; ".join(
            "0(NULL)" if is_null(it["Opinion"]) else str(word_count_non_null(it["Opinion"]))
            for it in items
        )
        formatted.append(
            {
                "ID": f"{prefix}{idx:02d}",
                "Mien_Split": f"{domain_label} / {sp}",
                "Original_ID": row["ID"],
                "Text": row["Text"],
                "Gold_Triplets (A, O, V#A)": triplets_str,
                "So_Triplet": len(items),
                "Co_NULL": co_null,
                "Do_Dai_O_Tu": o_lens_str,
                "Ma_Hien_Tuong (P1-P8) [SV2 dien]": "",
                "Nhan_Xet_Ngu_Nghia_VA [SV2 dien]": "",
                "Du_Doan_Kho_Khan_Mo_Hinh [SV2 dien]": "",
            }
        )
    return formatted


def export_manual_50_excel(samples: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()

    ws = wb.active
    ws.title = "50_Samples"
    headers = list(samples[0].keys())
    ws.append(headers)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    sv2_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    sv2_header_fill = PatternFill(start_color="B45F06", end_color="B45F06", fill_type="solid")
    alt_fill = PatternFill(start_color="F7FAFC", end_color="F7FAFC", fill_type="solid")
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_idx, _ in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = sv2_header_fill if col_idx >= 9 else header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 30

    for row_idx, item in enumerate(samples, start=2):
        for col_idx, key in enumerate(headers, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=item[key])
            cell.border = border
            horiz = "center" if col_idx in (1, 2, 6, 7, 8) else "left"
            cell.alignment = Alignment(horizontal=horiz, vertical="top", wrap_text=True)
            if col_idx >= 9:
                cell.fill = sv2_fill
            elif row_idx % 2 == 1:
                cell.fill = alt_fill
        ws.row_dimensions[row_idx].height = 48

    col_widths = [8, 18, 20, 48, 45, 10, 10, 14, 22, 36, 36]
    for col_idx, w in enumerate(col_widths, start=1):
        col_letter = openpyxl.utils.get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = w
    ws.freeze_panes = "A2"

    # Sheet 2: Guide for P1-P8 codes
    ws2 = wb.create_sheet("Huong_Dan_Ma_P1_P8")
    guide_headers = ["Ma", "Ten hien tuong", "Dau hieu nhan biet khi doc mau", "Y nghia noi sang thiet ke mo hinh"]
    ws2.append(guide_headers)
    for col_idx in range(1, 5):
        c = ws2.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border
    ws2.row_dimensions[1].height = 26

    p_codes = [
        ("P1", "Opinion Modifier", 'O chua trang tu/phu dinh cuong do ("a little slow", "not very bright").', "Sai 1 tu lam cTP = 0; quyet dinh do chinh xac Arousal."),
        ("P2", "Implicit Aspect (A=NULL)", 'Khong goi ten doi tuong cu the ("Highly recommend!").', "Can LLM sinh chuoi (Stage 1) va nhanh xu ly NULL (Stage 2)."),
        ("P3", "Implicit Opinion (O=NULL)", 'Chi neu su viec ngu y khen/che ("The battery died after 1 hour").', "Kho uoc luong VA neu chi nhin tu khoa be mat."),
        ("P4", "Multi-Triplet / 1-to-Many", "Cau co >= 3 triplets, hoac 1 A di voi nhieu O (hoac nguoc lai).", "De sot triplet hoac ghep nham cap A-O."),
        ("P5", "Contrastive / Mixed", 'Co tu noi tuong phan ("but", "however", "although") trai chieu Valence.', "Can Dual-Marker [ASP]/[OPN] de khong tron cam xuc giua cac ve."),
        ("P6", "Multi-word / Tech Aspect", 'A dai >= 2 tu hoac thuat ngu ky thuat ("battery life", "IPS display").', "De lech bien A (rat pho bien tren eng-lap)."),
        ("P7", "Extreme vs Mild Arousal", 'Cam xuc cung chieu nhung cuong do khac ro ("good" vs "mind-blowing!").', "De dinh Mean Regression Trap -> can LogSigma & Sinkhorn."),
        ("P8", "Domain Noise / Sarcasm", "Cau review dai lon xon kieu Yelp/Amazon, viet tat, mia mai, nhan VA mo ho.", "Giai thich cac ca loi bat kha khang o Chuong 5."),
    ]
    for r_idx, row_vals in enumerate(p_codes, start=2):
        for c_idx, val in enumerate(row_vals, start=1):
            c = ws2.cell(row=r_idx, column=c_idx, value=val)
            c.border = border
            c.alignment = Alignment(horizontal="center" if c_idx == 1 else "left", vertical="top", wrap_text=True)
        ws2.row_dimensions[r_idx].height = 32
    for c_idx, w in enumerate([8, 28, 48, 52], start=1):
        ws2.column_dimensions[openpyxl.utils.get_column_letter(c_idx)].width = w

    wb.save(out_path)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    handoff = root / "handoff_for_report"
    tables_dir = handoff / "tables"
    figures_dir = handoff / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    files = {
        ("eng-rest", "train"): raw_dir / "eng_restaurant_train_alltasks.jsonl",
        ("eng-rest", "dev"): raw_dir / "eng_restaurant_dev_task2.jsonl",
        ("eng-rest", "test"): raw_dir / "eng_restaurant_test_task2.jsonl",
        ("eng-lap", "train"): raw_dir / "eng_laptop_train_alltasks.jsonl",
        ("eng-lap", "dev"): raw_dir / "eng_laptop_dev_task2.jsonl",
        ("eng-lap", "test"): raw_dir / "eng_laptop_test_task2.jsonl",
    }

    data_map = {k: load_raw_split(p) for k, p in files.items()}

    import pandas as pd

    stats_rows = [
        compute_split_stats(dom, sp, data_map[(dom, sp)])
        for dom in ("eng-rest", "eng-lap")
        for sp in ("train", "dev", "test")
    ]
    stats_df = pd.DataFrame(stats_rows)
    stats_csv = tables_dir / "eda_stats.csv"
    stats_df.to_csv(stats_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {stats_csv}")
    print(stats_df.to_string(index=False))

    plot_eda_figures(data_map, figures_dir)
    print(f"[OK] Saved 4 EDA figures to {figures_dir}")

    rng = random.Random(SEED)
    rest_25 = sample_stratified_25(data_map[("eng-rest", "train")], data_map[("eng-rest", "dev")], "eng-rest", "R", rng)
    lap_25 = sample_stratified_25(data_map[("eng-lap", "train")], data_map[("eng-lap", "dev")], "eng-lap", "L", rng)
    all_50 = rest_25 + lap_25

    xlsx_path = handoff / "manual_50_samples.xlsx"
    export_manual_50_excel(all_50, xlsx_path)
    print(f"[OK] Saved {len(all_50)} stratified samples to {xlsx_path}")


if __name__ == "__main__":
    main()

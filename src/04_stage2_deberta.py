"""Stage 2: Dual-Marker DeBERTa-v3 Valence-Arousal Regressor (RTX 5060 bf16 + LogSigma MSE)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer


def _import_metrics():
    import sys

    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module("02_metrics")


METRICS_MOD = _import_metrics()

SPECIAL_TOKENS = ["[ASP]", "[/ASP]", "[OPN]", "[/OPN]"]


def find_all_span_char_ranges(span: str, text: str) -> list[tuple[int, int]]:
    """Locate all occurrences of span in raw text (exact -> case-insensitive -> whitespace-normalized)."""
    s = span.strip()
    if not s or s.lower() == "null":
        return []

    ranges: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = text.find(s, start)
        if idx == -1:
            break
        ranges.append((idx, idx + len(s)))
        start = idx + 1
    if ranges:
        return ranges

    text_l = text.lower()
    s_l = s.lower()
    start = 0
    while True:
        idx_l = text_l.find(s_l, start)
        if idx_l == -1:
            break
        ranges.append((idx_l, idx_l + len(s)))
        start = idx_l + 1
    if ranges:
        return ranges

    norm_chars: list[str] = []
    orig_indices: list[int] = []
    for i, ch in enumerate(text):
        if not ch.isspace():
            norm_chars.append(ch.lower())
            orig_indices.append(i)
    norm_text = "".join(norm_chars)
    norm_span = re.sub(r"\s+", "", s_l)
    if not norm_span:
        return []
    pos = norm_text.find(norm_span)
    if pos != -1:
        return [(orig_indices[pos], orig_indices[pos + len(norm_span) - 1] + 1)]
    return []


def find_span_char_range(span: str, text: str) -> tuple[int, int] | None:
    ranges = find_all_span_char_ranges(span, text)
    return ranges[0] if ranges else None


def format_marked_sentence(
    text: str,
    domain: str,
    aspect: str,
    opinion: str,
    marker_mode: str,
) -> str:
    """Insert [ASP]...[/ASP] and optionally nearest non-overlapping [OPN]...[/OPN] with domain prefix."""
    dom_tag = "[Restaurant]" if domain == "eng-rest" else "[Laptop]"
    a_ranges = find_all_span_char_ranges(aspect, text)
    a_range = a_ranges[0] if a_ranges else None
    o_ranges = find_all_span_char_ranges(opinion, text) if marker_mode == "dual_asp_opn" else []

    inserts: list[tuple[int, int, str, str]] = []
    append_parts: list[str] = []

    if a_range is not None:
        inserts.append((a_range[0], a_range[1], "[ASP] ", " [/ASP]"))
    else:
        append_parts.append(f"[ASP] {aspect.strip()} [/ASP]")

    if marker_mode == "dual_asp_opn":
        if o_ranges:
            if a_range is not None:
                non_overlap = [r for r in o_ranges if r[1] <= a_range[0] or r[0] >= a_range[1]]
                if non_overlap:
                    a_center = 0.5 * (a_range[0] + a_range[1])
                    o_range = min(non_overlap, key=lambda r: abs(0.5 * (r[0] + r[1]) - a_center))
                    inserts.append((o_range[0], o_range[1], "[OPN] ", " [/OPN]"))
                else:
                    append_parts.append(f"[OPN] {opinion.strip()} [/OPN]")
            else:
                o_range = o_ranges[0]
                inserts.append((o_range[0], o_range[1], "[OPN] ", " [/OPN]"))
        else:
            append_parts.append(f"[OPN] {opinion.strip()} [/OPN]")

    # Apply insertions from right to left so earlier character indices remain valid
    marked = text
    for start, end, prefix, suffix in sorted(inserts, key=lambda x: x[0], reverse=True):
        marked = marked[:start] + prefix + marked[start:end] + suffix + marked[end:]

    if append_parts:
        marked = marked + " " + " ".join(append_parts)
    return f"{dom_tag} {marked}"


def load_pair_instances(
    path: Path,
    domain: str,
    is_gold: bool = True,
    dedup_train: bool = True,
    explicit_only: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load sentence records and flattened (sentence, aspect, opinion, V, A) instances."""
    raw_rows: list[dict[str, Any]] = []
    instances: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items = obj.get("Quadruplet") or obj.get("Triplet") or []

            if is_gold and dedup_train:
                grouped: dict[tuple[str, str], list[tuple[str, str, float, float]]] = defaultdict(list)
                for it in items:
                    a = str(it["Aspect"]).strip()
                    o = str(it["Opinion"]).strip()
                    if explicit_only and (a.lower() == "null" or o.lower() == "null"):
                        continue
                    v_s, a_s = str(it["VA"]).split("#")
                    grouped[(a.lower(), o.lower())].append((a, o, float(v_s), float(a_s)))
                clean_items = []
                for _, vals in grouped.items():
                    v_avg = sum(x[2] for x in vals) / len(vals)
                    a_avg = sum(x[3] for x in vals) / len(vals)
                    clean_items.append(
                        {"Aspect": vals[0][0], "Opinion": vals[0][1], "V": v_avg, "A": a_avg}
                    )
            else:
                clean_items = []
                for it in items:
                    a = str(it["Aspect"]).strip()
                    o = str(it["Opinion"]).strip()
                    if explicit_only and (a.lower() == "null" or o.lower() == "null"):
                        continue
                    v_s, a_s = str(it.get("VA", "5.00#5.00")).split("#")
                    clean_items.append({"Aspect": a, "Opinion": o, "V": float(v_s), "A": float(a_s)})

            rec = {"ID": str(obj["ID"]), "Domain": domain, "Text": str(obj["Text"]), "Items": clean_items}
            raw_rows.append(rec)
            for idx, it in enumerate(clean_items):
                instances.append(
                    {
                        "ID": rec["ID"],
                        "ItemIdx": idx,
                        "Domain": domain,
                        "Text": rec["Text"],
                        "Aspect": it["Aspect"],
                        "Opinion": it["Opinion"],
                        "V": it["V"],
                        "A": it["A"],
                    }
                )
    return raw_rows, instances


class Stage2Dataset(Dataset):
    def __init__(
        self,
        instances: list[dict[str, Any]],
        tokenizer: Any,
        marker_mode: str,
        max_length: int = 160,
    ) -> None:
        self.samples: list[dict[str, Any]] = []
        asp_start_id = tokenizer.convert_tokens_to_ids("[ASP]")
        asp_end_id = tokenizer.convert_tokens_to_ids("[/ASP]")
        opn_start_id = tokenizer.convert_tokens_to_ids("[OPN]")
        opn_end_id = tokenizer.convert_tokens_to_ids("[/OPN]")

        for inst in instances:
            marked = format_marked_sentence(
                inst["Text"],
                inst["Domain"],
                inst["Aspect"],
                inst["Opinion"],
                marker_mode=marker_mode,
            )
            enc = tokenizer(marked, truncation=True, max_length=max_length)
            ids = enc["input_ids"]
            asp_mask = _span_mask_between(ids, asp_start_id, asp_end_id)
            opn_mask = (
                _span_mask_between(ids, opn_start_id, opn_end_id)
                if marker_mode == "dual_asp_opn"
                else [0] * len(ids)
            )
            self.samples.append(
                {
                    "input_ids": ids,
                    "attention_mask": enc["attention_mask"],
                    "asp_mask": asp_mask,
                    "opn_mask": opn_mask,
                    "v": float(inst["V"]),
                    "a": float(inst["A"]),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def _span_mask_between(ids: list[int], start_id: int, end_id: int) -> list[int]:
    mask = [0] * len(ids)
    try:
        s_idx = ids.index(start_id)
        e_idx = ids.index(end_id, s_idx + 1)
        if e_idx > s_idx + 1:
            for j in range(s_idx + 1, e_idx):
                mask[j] = 1
            return mask
    except ValueError:
        pass
    # Fallback to [CLS] token at index 0 if marker was truncated
    mask[0] = 1
    return mask


def make_collate_fn(pad_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn, asp_m, opn_m, vs, ars = [], [], [], [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attn.append(x["attention_mask"] + [0] * pad)
            asp_m.append(x["asp_mask"] + [0] * pad)
            opn_m.append(x["opn_mask"] + [0] * pad)
            vs.append(x["v"])
            ars.append(x["a"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "asp_mask": torch.tensor(asp_m, dtype=torch.float32),
            "opn_mask": torch.tensor(opn_m, dtype=torch.float32),
            "v": torch.tensor(vs, dtype=torch.float32),
            "a": torch.tensor(ars, dtype=torch.float32),
        }

    return collate


class DebertaVARegressor(nn.Module):
    def __init__(
        self,
        model_name: str,
        vocab_size: int,
        marker_mode: str = "single_asp",
        loss_type: str = "mse",
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.marker_mode = marker_mode
        self.loss_type = loss_type
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        self.encoder.resize_token_embeddings(vocab_size)
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

        h_dim = self.config.hidden_size
        in_dim = h_dim * (3 if marker_mode == "dual_asp_opn" else 2)
        self.dropout = nn.Dropout(0.1)
        self.head_v = nn.Sequential(
            nn.Linear(in_dim, h_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h_dim // 2, 1),
        )
        self.head_a = nn.Sequential(
            nn.Linear(in_dim, h_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h_dim // 2, 1),
        )
        # Initialize bias near empirical midpoints for faster, smoother convergence
        nn.init.constant_(self.head_v[-1].bias, 6.2)
        nn.init.constant_(self.head_a[-1].bias, 6.8)

        # Homoscedastic log-variance parameters (s = log sigma^2) for LogSigma MSE
        self.log_var_v = nn.Parameter(torch.zeros(1))
        self.log_var_a = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask.unsqueeze(-1).to(hidden.dtype)
        denom = w.sum(dim=1).clamp(min=1e-6)
        return (hidden * w).sum(dim=1) / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        asp_mask: torch.Tensor,
        opn_mask: torch.Tensor,
        v: torch.Tensor | None = None,
        a: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        cls_vec = h[:, 0, :]
        asp_vec = self._masked_mean(h, asp_mask)
        if self.marker_mode == "dual_asp_opn":
            opn_vec = self._masked_mean(h, opn_mask)
            feat = torch.cat([cls_vec, asp_vec, opn_vec], dim=-1)
        else:
            feat = torch.cat([cls_vec, asp_vec], dim=-1)

        feat = self.dropout(feat.float())
        v_hat = self.head_v(feat).squeeze(-1).float()
        a_hat = self.head_a(feat).squeeze(-1).float()

        res: dict[str, torch.Tensor] = {"v_hat": v_hat, "a_hat": a_hat}
        if v is not None and a is not None:
            mse_v = F.mse_loss(v_hat, v)
            mse_a = F.mse_loss(a_hat, a)
            if self.loss_type == "logsigma_mse":
                # Exact Gaussian homoscedastic uncertainty loss (Kendall et al. 2018 / Hikal et al. 2026)
                loss = (
                    0.5 * torch.exp(-self.log_var_v) * mse_v
                    + 0.5 * torch.exp(-self.log_var_a) * mse_a
                    + 0.5 * (self.log_var_v + self.log_var_a)
                ).squeeze()
            else:
                loss = 0.5 * (mse_v + mse_a)
            res["loss"] = loss
        return res


@torch.no_grad()
def predict_instances(
    model: DebertaVARegressor,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    v_preds, a_preds = [], []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                asp_mask=batch["asp_mask"].to(device),
                opn_mask=batch["opn_mask"].to(device),
            )
        v_preds.append(out["v_hat"].float().clamp(1.0, 9.0).cpu().numpy())
        a_preds.append(out["a_hat"].float().clamp(1.0, 9.0).cpu().numpy())
    return np.concatenate(v_preds), np.concatenate(a_preds)


def compute_va_metrics(v_pred: np.ndarray, a_pred: np.ndarray, v_gold: np.ndarray, a_gold: np.ndarray) -> dict[str, float]:
    sq_v = (v_pred - v_gold) ** 2
    sq_a = (a_pred - a_gold) ** 2
    v_rmse = float(np.sqrt(np.mean(sq_v)))
    a_rmse = float(np.sqrt(np.mean(sq_a)))
    va_rmse_2d = float(np.sqrt(np.mean(sq_v + sq_a)))
    pcc_v = float(pearsonr(v_pred, v_gold)[0]) if np.std(v_pred) > 1e-9 else float("nan")
    pcc_a = float(pearsonr(a_pred, a_gold)[0]) if np.std(a_pred) > 1e-9 else float("nan")
    return {
        "n": int(len(v_gold)),
        "VA_RMSE_2D": round(va_rmse_2d, 4),
        "V_RMSE": round(v_rmse, 4),
        "A_RMSE": round(a_rmse, 4),
        "PCC_V": round(pcc_v, 4),
        "PCC_A": round(pcc_a, 4),
    }


def rebuild_jsonl_predictions(
    raw_rows: list[dict[str, Any]],
    instances: list[dict[str, Any]],
    v_pred: np.ndarray,
    a_pred: np.ndarray,
) -> list[dict[str, Any]]:
    by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for inst, vp, ap in zip(instances, v_pred, a_pred):
        by_id[inst["ID"]].append(
            {
                "Aspect": inst["Aspect"],
                "Opinion": inst["Opinion"],
                "VA": f"{float(vp):.2f}#{float(ap):.2f}",
            }
        )
    return [{"ID": r["ID"], "Text": r["Text"], "Triplet": by_id.get(r["ID"], [])} for r in raw_rows]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_infer_only(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.checkpoint_dir)
    meta = json.loads((ckpt_dir / "config_meta.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    model = DebertaVARegressor(
        model_name=meta["model_name"],
        vocab_size=len(tokenizer),
        marker_mode=meta["marker_mode"],
        loss_type=meta["loss_type"],
        gradient_checkpointing=False,
    )
    model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location="cpu"))
    model.to(device)

    dom = "eng-rest" if "rest" in args.domain else "eng-lap"
    raw_rows, instances = load_pair_instances(
        Path(args.input_jsonl), domain=dom, is_gold=False, dedup_train=False, explicit_only=False
    )
    if instances:
        ds = Stage2Dataset(instances, tokenizer, marker_mode=meta["marker_mode"], max_length=meta["max_length"])
        loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=make_collate_fn(tokenizer.pad_token_id))
        vp, ap = predict_instances(model, loader, device, use_bf16=use_bf16)
    else:
        vp, ap = np.array([]), np.array([])

    pred_rows = rebuild_jsonl_predictions(raw_rows, instances, vp, ap)
    save_jsonl(Path(args.output_jsonl), pred_rows)
    print(f"[OK] Wrote {len(pred_rows)} predicted records ({len(instances)} pairs) to {args.output_jsonl}")


def train(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    explicit_only = args.train_null_mode == "explicit_only"
    grad_ckpt = args.gradient_checkpointing or ("large" in args.model_name.lower())
    is_blackwell = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12
    use_8bit_adam = args.use_8bit_adam or is_blackwell

    print(
        f"Stage 2 Config: model={args.model_name}, marker_mode={args.marker_mode}, "
        f"loss={args.loss_type}, null_mode={args.train_null_mode}, bf16={use_bf16}, "
        f"grad_ckpt={grad_ckpt}, 8bit_adam={use_8bit_adam} (auto_sm120={is_blackwell}), seed={args.seed}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    _, tr_rest = load_pair_instances(
        raw_dir / "eng_restaurant_train_alltasks.jsonl", "eng-rest", is_gold=True, dedup_train=True, explicit_only=explicit_only
    )
    _, tr_lap = load_pair_instances(
        raw_dir / "eng_laptop_train_alltasks.jsonl", "eng-lap", is_gold=True, dedup_train=True, explicit_only=explicit_only
    )
    train_instances = tr_rest + tr_lap

    dev_rest_rows, dev_rest_inst = load_pair_instances(
        raw_dir / "eng_restaurant_dev_task2.jsonl", "eng-rest", is_gold=True, dedup_train=False, explicit_only=False
    )
    dev_lap_rows, dev_lap_inst = load_pair_instances(
        raw_dir / "eng_laptop_dev_task2.jsonl", "eng-lap", is_gold=True, dedup_train=False, explicit_only=False
    )
    gold_dev_rest = METRICS_MOD.load_subtask2_jsonl(raw_dir / "eng_restaurant_dev_task2.jsonl", is_gold=True)
    gold_dev_lap = METRICS_MOD.load_subtask2_jsonl(raw_dir / "eng_laptop_dev_task2.jsonl", is_gold=True)

    print(f"Train pairs: rest={len(tr_rest)}, lap={len(tr_lap)}, total={len(train_instances)}")
    print(f"Dev pairs  : rest={len(dev_rest_inst)}, lap={len(dev_lap_inst)}")

    train_ds = Stage2Dataset(train_instances, tokenizer, args.marker_mode, args.max_length)
    dev_rest_ds = Stage2Dataset(dev_rest_inst, tokenizer, args.marker_mode, args.max_length)
    dev_lap_ds = Stage2Dataset(dev_lap_inst, tokenizer, args.marker_mode, args.max_length)

    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    dev_rest_loader = DataLoader(dev_rest_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn)
    dev_lap_loader = DataLoader(dev_lap_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn)

    model = DebertaVARegressor(
        model_name=args.model_name,
        vocab_size=len(tokenizer),
        marker_mode=args.marker_mode,
        loss_type=args.loss_type,
        gradient_checkpointing=grad_ckpt,
    ).to(device)

    log_var_names = ("log_var_v", "log_var_a")
    no_decay = ("bias", "LayerNorm.weight")
    param_groups = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(ln in n for ln in log_var_names) and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.01,
            "lr": args.lr,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(ln in n for ln in log_var_names) and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
            "lr": args.lr,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(ln in n for ln in log_var_names)],
            "weight_decay": 0.0,
            "lr": args.lr_log_var,
        },
    ]
    if use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(param_groups, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    vg_rest = np.array([x["V"] for x in dev_rest_inst], dtype=np.float64)
    ag_rest = np.array([x["A"] for x in dev_rest_inst], dtype=np.float64)
    vg_lap = np.array([x["V"] for x in dev_lap_inst], dtype=np.float64)
    ag_lap = np.array([x["A"] for x in dev_lap_inst], dtype=np.float64)

    best_rmse = float("inf")
    best_summary: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step_i, batch in enumerate(train_loader, start=1):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    asp_mask=batch["asp_mask"].to(device),
                    opn_mask=batch["opn_mask"].to(device),
                    v=batch["v"].to(device),
                    a=batch["a"].to(device),
                )
                loss = out["loss"] / args.grad_accum
            loss.backward()
            running_loss += float(out["loss"].item())

            if step_i % args.grad_accum == 0 or step_i == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        vp_rest, ap_rest = predict_instances(model, dev_rest_loader, device, use_bf16)
        vp_lap, ap_lap = predict_instances(model, dev_lap_loader, device, use_bf16)

        m_rest = compute_va_metrics(vp_rest, ap_rest, vg_rest, ag_rest)
        m_lap = compute_va_metrics(vp_lap, ap_lap, vg_lap, ag_lap)
        m_comb = compute_va_metrics(
            np.concatenate([vp_rest, vp_lap]),
            np.concatenate([ap_rest, ap_lap]),
            np.concatenate([vg_rest, vg_lap]),
            np.concatenate([ag_rest, ag_lap]),
        )

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / len(train_loader), 4),
            "combined_VA_RMSE_2D": m_comb["VA_RMSE_2D"],
            "rest_VA_RMSE_2D": m_rest["VA_RMSE_2D"],
            "lap_VA_RMSE_2D": m_lap["VA_RMSE_2D"],
            "sigma_V": round(float(torch.exp(0.5 * model.log_var_v).item()), 4),
            "sigma_A": round(float(torch.exp(0.5 * model.log_var_a).item()), 4),
        }
        history.append(ep_rec)
        print(f"Epoch {epoch}/{args.epochs} | {json.dumps(ep_rec)}")
        if math.isnan(ep_rec["train_loss"]) or math.isnan(ep_rec["combined_VA_RMSE_2D"]):
            raise RuntimeError(f"NaN encountered at epoch {epoch}: {ep_rec}")

        if m_comb["VA_RMSE_2D"] < best_rmse:
            best_rmse = m_comb["VA_RMSE_2D"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            tokenizer.save_pretrained(out_dir)

            pred_rest_rows = rebuild_jsonl_predictions(dev_rest_rows, dev_rest_inst, vp_rest, ap_rest)
            pred_lap_rows = rebuild_jsonl_predictions(dev_lap_rows, dev_lap_inst, vp_lap, ap_lap)
            save_jsonl(out_dir / "dev_pred_eng_rest.jsonl", pred_rest_rows)
            save_jsonl(out_dir / "dev_pred_eng_lap.jsonl", pred_lap_rows)

            oracle_rest = METRICS_MOD.evaluate_subtask2(
                gold_dev_rest, METRICS_MOD.load_subtask2_jsonl(out_dir / "dev_pred_eng_rest.jsonl", is_gold=False)
            )
            oracle_lap = METRICS_MOD.evaluate_subtask2(
                gold_dev_lap, METRICS_MOD.load_subtask2_jsonl(out_dir / "dev_pred_eng_lap.jsonl", is_gold=False)
            )
            m_rest["Oracle_Span_cF1"] = round(oracle_rest["cF1"], 4)
            m_lap["Oracle_Span_cF1"] = round(oracle_lap["cF1"], 4)

            best_summary = {
                "best_epoch": epoch,
                "eng-rest": m_rest,
                "eng-lap": m_lap,
                "combined": m_comb,
                "sigma_V": ep_rec["sigma_V"],
                "sigma_A": ep_rec["sigma_A"],
            }

    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    elapsed_s = time.time() - t_start

    meta = {
        "model_name": args.model_name,
        "marker_mode": args.marker_mode,
        "loss_type": args.loss_type,
        "train_null_mode": args.train_null_mode,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "seed": args.seed,
        "use_bf16": use_bf16,
        "use_8bit_adam": use_8bit_adam,
        "gradient_checkpointing": grad_ckpt,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_sec": round(elapsed_s, 1),
        "best_summary": best_summary,
        "history": history,
    }
    (out_dir / "config_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "dev_metrics.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Stage 2 finished in {elapsed_s:.1f}s | Peak VRAM: {peak_vram_gb:.2f} GB")
    print(json.dumps(best_summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="microsoft/deberta-v3-base")
    parser.add_argument("--marker_mode", choices=["single_asp", "dual_asp_opn"], default="single_asp")
    parser.add_argument("--loss_type", choices=["mse", "logsigma_mse"], default="mse")
    parser.add_argument("--train_null_mode", choices=["explicit_only", "include_null"], default="explicit_only")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lr_log_var", type=float, default=5e-3)
    parser.add_argument("--max_length", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--output_dir", default="outputs/stage2_baseline_single_asp_mse")
    # Inference-only flags for Day 4 integration
    parser.add_argument("--infer_only", action="store_true")
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--domain", default="eng-rest")
    parser.add_argument("--input_jsonl", default=None)
    parser.add_argument("--output_jsonl", default=None)
    args = parser.parse_args()

    if args.infer_only:
        run_infer_only(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

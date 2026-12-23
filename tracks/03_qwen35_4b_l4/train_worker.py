"""Standalone PyTorch + PEFT LoRA training subprocess for Balatro <=4B on Colab L4 (24 GB).

Designed to run as an isolated CLI subprocess (`python train_worker.py --mode {sft,rest_em,rloo} ...`)
so 100% of CUDA memory is reclaimed by the OS on exit before the next vLLM FP8 rollout subprocess.

Supports:
  - `--mode sft`: Assistant-masked causal LM SFT (length-bucketed dynamic batching, BF16 LoRA r=64, PyTorch SDPA).
  - `--mode rest_em`: Weighted filtered SFT mixing 70% on-policy filtered trajectories + 30% SFT anchor,
    weighted by `utility_early` (Rounds 1-2) or `utility_late` (Rounds 3-6).
  - `--mode rloo`: Group-normalized RLOO/GRPO policy gradient with advantage clipping [-3, +5],
    annealed entropic tail weighting w_i ~ exp(alpha * u_norm_i), Schulman k3 KL penalty against a
    frozen reference adapter (or rollout ref logprobs), and dense play-phase shaping.

Saves both:
  1. Lightweight LoRA adapter (~150 MB) to `--save-adapter-dir` (Google Drive persistent checkpoint).
  2. Merged BF16 model (`merge_and_unload()`) to `--merge-out-dir` (`/tmp/.../merged_policy`)
     so vLLM can load it with `--quantization fp8` without `--enable-lora` conflicts.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, PeftModel, get_peft_model

import config


# ---------------------------------------------------------------------------
# JSONL Loading & Normalization Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file, skipping blank or malformed lines safely."""
    records: List[Dict[str, Any]] = []
    if not path or not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                continue
    return records


def extract_chat_triplet(rec: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    """Extract (system, user, assistant) strings from either messages-list or flat dict format."""
    if "messages" in rec and isinstance(rec["messages"], list):
        sys_txt = config.SYSTEM_PROMPT
        usr_txt = ""
        ast_txt = ""
        for msg in rec["messages"]:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", "")
            content = str(msg.get("content", ""))
            if role == "system" and content:
                sys_txt = content
            elif role == "user":
                usr_txt = content
            elif role == "assistant":
                ast_txt = content
        if usr_txt and ast_txt:
            return sys_txt, usr_txt, ast_txt
        return None

    sys_txt = str(rec.get("system", config.SYSTEM_PROMPT) or config.SYSTEM_PROMPT)
    usr_txt = str(rec.get("prompt", rec.get("observation", rec.get("user", ""))) or "")
    ast_txt = str(
        rec.get("response", rec.get("completion", rec.get("target", rec.get("assistant", ""))))
        or ""
    )
    if usr_txt and ast_txt:
        return sys_txt, usr_txt, ast_txt
    return None


def has_overseer_violation(rec: Dict[str, Any]) -> bool:
    """Return True if a record carries any flagged overseer/exploit violation."""
    flags = rec.get("overseer_flags")
    if isinstance(flags, list) and len(flags) > 0:
        return True
    if rec.get("exploit_detected", False):
        return True
    return False


# ---------------------------------------------------------------------------
# Tokenization (Strict Assistant-Only Loss Masking)
# ---------------------------------------------------------------------------

def tokenize_chat_example(
    tokenizer: Any,
    sys_txt: str,
    usr_txt: str,
    ast_txt: str,
    max_seq_len: int,
) -> Optional[Tuple[List[int], List[int], int]]:
    """Tokenize (system, user, assistant) with labels masked (-100) on non-assistant tokens.

    Returns `(input_ids, labels, prompt_len)` or `None` if assistant has 0 tokens.
    """
    prompt_msgs = [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": usr_txt},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": ast_txt}]

    prompt_str = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    full_str = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)

    # Guard against rare BPE boundary merges across the prompt/assistant seam
    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        asst_ids = full_ids[len(prompt_ids) :]
    else:
        eos_tok = tokenizer.eos_token or ""
        asst_ids = tokenizer.encode(ast_txt + eos_tok, add_special_tokens=False)
        full_ids = prompt_ids + asst_ids

    if not asst_ids:
        return None

    # Truncate prompt (preserving assistant tokens) if exceeding max_seq_len
    if len(full_ids) > max_seq_len:
        keep_prompt = max_seq_len - len(asst_ids)
        if keep_prompt < 32:
            # Extremely long assistant response: keep tail of prompt + head of assistant
            keep_prompt = min(len(prompt_ids), max_seq_len // 2)
            asst_ids = asst_ids[: max_seq_len - keep_prompt]
        prompt_ids = prompt_ids[:keep_prompt]
        full_ids = prompt_ids + asst_ids

    prompt_len = len(prompt_ids)
    labels = [-100] * prompt_len + list(asst_ids)
    return full_ids, labels, prompt_len


# ---------------------------------------------------------------------------
# Datasets & Length-Bucketed Sampler
# ---------------------------------------------------------------------------

class SFTDataset(Dataset):
    """Dataset of tokenized Balatro turns with per-sample scalar weights."""

    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Groups sequences of similar length to minimize padding (<5% waste) while shuffling batches."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        seed: int = 42,
        pool_mult: int = 32,
    ) -> None:
        self.lengths = list(lengths)
        self.batch_size = max(1, batch_size)
        self.seed = seed
        self.pool_mult = pool_mult
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        n = len(self.lengths)
        indices = list(range(n))
        rng.shuffle(indices)

        pool_size = self.batch_size * self.pool_mult
        batches: List[List[int]] = []
        for start in range(0, n, pool_size):
            pool = indices[start : start + pool_size]
            pool.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def make_collate_fn(pad_token_id: int, mode: str):
    """Dynamic-padding collator supporting SFT/ReST-EM weights and RLOO advantages/logprobs."""

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Round up to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8

        input_ids_list: List[List[int]] = []
        attn_mask_list: List[List[int]] = []
        labels_list: List[List[int]] = []
        weights: List[float] = []

        for x in batch:
            seq_len = len(x["input_ids"])
            pad_n = max_len - seq_len
            input_ids_list.append(x["input_ids"] + [pad_token_id] * pad_n)
            attn_mask_list.append([1] * seq_len + [0] * pad_n)
            labels_list.append(x["labels"] + [-100] * pad_n)
            weights.append(float(x.get("weight", 1.0)))

        out: Dict[str, Any] = {
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask_list, dtype=torch.long),
            "labels": torch.tensor(labels_list, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float32),
        }

        if mode == "rloo":
            out["advantages"] = torch.tensor(
                [float(x.get("advantage", 0.0)) for x in batch], dtype=torch.float32
            )
            out["tail_weights"] = torch.tensor(
                [float(x.get("tail_weight", 1.0)) for x in batch], dtype=torch.float32
            )
            # Align optional per-token old_logprobs / ref_logprobs to assistant label positions
            has_old = all(x.get("old_token_logprobs") is not None for x in batch)
            has_ref = all(x.get("ref_token_logprobs") is not None for x in batch)
            out["has_old_logprobs"] = has_old
            out["has_ref_logprobs"] = has_ref

            if has_old:
                old_lp_mat = torch.zeros((len(batch), max_len - 1), dtype=torch.float32)
                old_lp_mask = torch.zeros((len(batch), max_len - 1), dtype=torch.float32)
                for row_i, x in enumerate(batch):
                    p_len = x["prompt_len"]
                    lps = x["old_token_logprobs"]
                    # Shifted logits index t predicts token t+1; first assistant token is at p_len -> shift index p_len - 1
                    start_idx = max(0, p_len - 1)
                    end_idx = min(max_len - 1, start_idx + len(lps))
                    n_copy = end_idx - start_idx
                    if n_copy > 0:
                        old_lp_mat[row_i, start_idx:end_idx] = torch.tensor(
                            lps[:n_copy], dtype=torch.float32
                        )
                        old_lp_mask[row_i, start_idx:end_idx] = 1.0
                out["old_token_logprobs"] = old_lp_mat
                out["old_token_logprobs_mask"] = old_lp_mask

            if has_ref:
                ref_lp_mat = torch.zeros((len(batch), max_len - 1), dtype=torch.float32)
                ref_lp_mask = torch.zeros((len(batch), max_len - 1), dtype=torch.float32)
                for row_i, x in enumerate(batch):
                    p_len = x["prompt_len"]
                    lps = x["ref_token_logprobs"]
                    start_idx = max(0, p_len - 1)
                    end_idx = min(max_len - 1, start_idx + len(lps))
                    n_copy = end_idx - start_idx
                    if n_copy > 0:
                        ref_lp_mat[row_i, start_idx:end_idx] = torch.tensor(
                            lps[:n_copy], dtype=torch.float32
                        )
                        ref_lp_mask[row_i, start_idx:end_idx] = 1.0
                out["ref_token_logprobs"] = ref_lp_mat
                out["ref_token_logprobs_mask"] = ref_lp_mask

        return out

    return collate


# ---------------------------------------------------------------------------
# Data Preparation per Mode (SFT, ReST-EM, RLOO)
# ---------------------------------------------------------------------------

def build_sft_items(
    records: List[Dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    utility_mode: str = "none",
    base_weight: float = 1.0,
) -> List[Dict[str, Any]]:
    """Tokenize records and compute optional utility-based sample weights."""
    raw_items: List[Dict[str, Any]] = []
    raw_weights: List[float] = []

    for rec in records:
        if has_overseer_violation(rec):
            continue
        triplet = extract_chat_triplet(rec)
        if triplet is None:
            continue
        tok = tokenize_chat_example(tokenizer, *triplet, max_seq_len=max_seq_len)
        if tok is None:
            continue
        input_ids, labels, prompt_len = tok

        w = float(rec.get("weight", 1.0))
        if utility_mode in ("early", "late") and "best_hand" in rec:
            bh = float(rec["best_hand"])
            u = config.utility_early(bh) if utility_mode == "early" else config.utility_late(bh)
            # Smoothly map utility to positive weight multiplier in [0.5, 3.0]
            w *= max(0.5, min(3.0, 0.5 + u / 40.0))

        raw_weights.append(w)
        raw_items.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "prompt_len": prompt_len,
                "weight": w,
            }
        )

    if not raw_items:
        return []

    mean_w = sum(raw_weights) / len(raw_weights)
    norm_factor = base_weight / max(mean_w, 1e-6)
    for item in raw_items:
        item["weight"] = item["weight"] * norm_factor
    return raw_items


def prepare_rest_em_items(
    onpolicy_path: Path,
    anchor_path: Optional[Path],
    tokenizer: Any,
    max_seq_len: int,
    utility_mode: str,
    onpolicy_ratio: float,
    max_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Build 70% on-policy filtered + 30% SFT anchor dataset for ReST-EM."""
    rng = random.Random(seed)
    on_recs = load_jsonl(onpolicy_path)
    anc_recs = load_jsonl(anchor_path) if anchor_path else []

    if max_samples > 0:
        if anc_recs:
            n_on = min(len(on_recs), int(max_samples * onpolicy_ratio))
            n_anc = min(len(anc_recs), max(1, max_samples - n_on))
        else:
            n_on = min(len(on_recs), max_samples)
            n_anc = 0
    else:
        n_on = len(on_recs)
        if anc_recs and n_on > 0 and onpolicy_ratio < 1.0:
            target_anc = int(n_on * (1.0 - onpolicy_ratio) / max(onpolicy_ratio, 0.05))
            n_anc = min(len(anc_recs), max(1, target_anc))
        else:
            n_anc = 0

    if len(on_recs) > n_on:
        on_recs = rng.sample(on_recs, n_on)
    if anc_recs and len(anc_recs) > n_anc:
        anc_recs = rng.sample(anc_recs, n_anc)

    on_items = build_sft_items(
        on_recs, tokenizer, max_seq_len, utility_mode=utility_mode, base_weight=1.0
    )
    anc_items = build_sft_items(
        anc_recs, tokenizer, max_seq_len, utility_mode="none", base_weight=0.85
    )

    combined = on_items + anc_items
    rng.shuffle(combined)
    return combined


def prepare_rloo_items(
    rloo_path: Path,
    tokenizer: Any,
    max_seq_len: int,
    entropic_alpha: float,
    adv_clip_low: float,
    adv_clip_high: float,
    recompute_advantages: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Load RLOO/GRPO rollouts, compute group-normalized advantages + entropic tail weights."""
    records = load_jsonl(rloo_path)
    if not records:
        return [], {"num_records": 0}

    # Step 1: Compute scalar utility per record (with overseer violation penalty)
    utilities: List[float] = []
    groups: Dict[str, List[int]] = defaultdict(list)

    for idx, rec in enumerate(records):
        if has_overseer_violation(rec):
            u = -100.0
        elif "utility" in rec and rec["utility"] is not None:
            u = float(rec["utility"]) + float(rec.get("shaping_bonus", 0.0))
        else:
            bh = float(rec.get("best_hand", 0.0))
            u = config.utility_late(bh) + float(rec.get("shaping_bonus", 0.0))
        utilities.append(u)
        gid = str(rec.get("group_id", rec.get("seed", f"singleton_{idx}")))
        groups[gid].append(idx)

    # Batch-level utility stats for entropic tail weights and singleton fallback
    n_total = len(utilities)
    u_mean = sum(utilities) / n_total
    u_var = sum((u - u_mean) ** 2 for u in utilities) / max(n_total, 1)
    u_std = math.sqrt(u_var) + 1e-6

    # Step 2: Group-normalized RLOO advantages (Leave-One-Out baseline)
    advantages: List[float] = [0.0] * n_total
    for gid, idxs in groups.items():
        g_size = len(idxs)
        g_vals = [utilities[i] for i in idxs]
        g_mean = sum(g_vals) / g_size
        g_std = math.sqrt(sum((v - g_mean) ** 2 for v in g_vals) / max(g_size, 1))

        for i in idxs:
            rec = records[i]
            if not recompute_advantages and "advantage" in rec and rec["advantage"] is not None:
                adv = float(rec["advantage"])
            elif g_size >= 2 and g_std > 1e-6:
                loo_baseline = (sum(g_vals) - utilities[i]) / (g_size - 1)
                adv = (utilities[i] - loo_baseline) / (g_std + 1e-6)
            elif g_size == 1:
                adv = (utilities[i] - u_mean) / u_std
            else:
                adv = 0.0
            advantages[i] = max(adv_clip_low, min(adv_clip_high, adv))

    # Step 3: Annealed entropic tail weights w_i ~ exp(alpha * u_norm_i)
    raw_tail_w: List[float] = []
    for u in utilities:
        u_norm = max(-3.0, min(5.0, (u - u_mean) / u_std))
        raw_tail_w.append(math.exp(entropic_alpha * u_norm))
    mean_tw = sum(raw_tail_w) / max(len(raw_tail_w), 1)
    tail_weights = [max(0.25, min(4.0, w / max(mean_tw, 1e-6))) for w in raw_tail_w]

    # Step 4: Tokenize and attach aligned optional logprobs
    items: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        triplet = extract_chat_triplet(rec)
        if triplet is None:
            continue
        tok = tokenize_chat_example(tokenizer, *triplet, max_seq_len=max_seq_len)
        if tok is None:
            continue
        input_ids, labels, prompt_len = tok
        asst_len = len(input_ids) - prompt_len

        old_lps = rec.get("old_token_logprobs", rec.get("token_logprobs"))
        if not (isinstance(old_lps, list) and max(1, asst_len - 2) <= len(old_lps) <= asst_len):
            old_lps = None

        ref_lps = rec.get("ref_token_logprobs")
        if not (isinstance(ref_lps, list) and max(1, asst_len - 2) <= len(ref_lps) <= asst_len):
            ref_lps = None

        items.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "prompt_len": prompt_len,
                "advantage": advantages[i],
                "tail_weight": tail_weights[i],
                "weight": 1.0,
                "old_token_logprobs": old_lps,
                "ref_token_logprobs": ref_lps,
            }
        )

    stats = {
        "num_records": float(len(items)),
        "num_groups": float(len(groups)),
        "utility_mean": u_mean,
        "utility_std": u_std,
        "utility_max": max(utilities) if utilities else 0.0,
        "adv_mean": sum(advantages) / max(len(advantages), 1),
        "adv_abs_mean": sum(abs(a) for a in advantages) / max(len(advantages), 1),
    }
    return items, stats


# ---------------------------------------------------------------------------
# Loss Computation Helpers
# ---------------------------------------------------------------------------

def gather_token_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities for shifted next-token prediction.

    Args:
        logits: (B, T, V) model logits.
        labels: (B, T) token IDs with -100 on ignored positions.

    Returns:
        token_logprobs: (B, T-1) log-prob of target token at each shifted position (0 where masked).
        valid_mask: (B, T-1) float mask (1.0 on assistant tokens, 0.0 elsewhere).
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = (shift_labels != -100)
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    gathered = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    gathered = gathered * valid_mask.float()
    return gathered, valid_mask.float()


def compute_weighted_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Per-sample mean NLL over assistant tokens, weighted by sample weight."""
    token_lp, valid_mask = gather_token_logprobs(logits, labels)
    tok_counts = valid_mask.sum(dim=-1).clamp(min=1.0)
    sample_nll = -(token_lp.sum(dim=-1) / tok_counts)

    w = weights.to(sample_nll.device, dtype=sample_nll.dtype)
    loss = (sample_nll * w).sum() / w.sum().clamp(min=1e-6)
    return loss, int(valid_mask.sum().item())


def compute_rloo_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    advantages: torch.Tensor,
    tail_weights: torch.Tensor,
    ref_token_logprobs: Optional[torch.Tensor],
    ref_token_logprobs_mask: Optional[torch.Tensor],
    old_token_logprobs: Optional[torch.Tensor],
    old_token_logprobs_mask: Optional[torch.Tensor],
    kl_coef: float,
    clip_eps: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute clipped RLOO/GRPO policy gradient + Schulman k3 KL loss over assistant tokens."""
    cur_lp, valid_mask = gather_token_logprobs(logits, labels)
    tok_counts = valid_mask.sum(dim=-1).clamp(min=1.0)
    device = cur_lp.device

    adv = advantages.to(device, dtype=torch.float32).unsqueeze(-1)  # (B, 1)
    tw = tail_weights.to(device, dtype=torch.float32)  # (B,)

    if old_token_logprobs is not None:
        old_lp = old_token_logprobs.to(device, dtype=torch.float32)
        if old_token_logprobs_mask is not None:
            old_m = old_token_logprobs_mask.to(device, dtype=torch.float32)
            # On any trailing template stop token not in vLLM logprobs, set old_lp = cur_lp.detach() (ratio=1)
            old_lp = torch.where(old_m > 0.5, old_lp, cur_lp.detach())
        log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        pg_tok_loss = -torch.minimum(unclipped, clipped) * valid_mask
        clip_frac = (
            ((ratio - 1.0).abs() > clip_eps).float() * valid_mask
        ).sum() / valid_mask.sum().clamp(min=1.0)
    else:
        pg_tok_loss = -(cur_lp * adv) * valid_mask
        clip_frac = torch.tensor(0.0, device=device)

    sample_pg = pg_tok_loss.sum(dim=-1) / tok_counts
    pg_loss = (sample_pg * tw).sum() / tw.sum().clamp(min=1e-6)

    if ref_token_logprobs is not None and kl_coef > 0.0:
        ref_lp = ref_token_logprobs.to(device, dtype=torch.float32)
        if ref_token_logprobs_mask is not None:
            ref_m = ref_token_logprobs_mask.to(device, dtype=torch.float32)
            ref_lp = torch.where(ref_m > 0.5, ref_lp, cur_lp.detach())
        delta = (ref_lp - cur_lp).clamp(-10.0, 10.0)
        # Schulman k3 unbiased non-negative KL estimator: exp(log p_ref - log p) - (log p_ref - log p) - 1
        kl_tok = (torch.exp(delta) - delta - 1.0) * valid_mask
        sample_kl = kl_tok.sum(dim=-1) / tok_counts
        kl_loss = sample_kl.mean()
    else:
        kl_loss = torch.tensor(0.0, device=device)

    total_loss = pg_loss + kl_coef * kl_loss
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "clip_frac": float(clip_frac.detach().item()),
        "asst_tokens": float(valid_mask.sum().item()),
    }
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Model Setup (L4 24 GB VRAM Auto-Scaling, BF16 LoRA + PyTorch SDPA)
# ---------------------------------------------------------------------------

def detect_gpu_profile(mode: str, user_micro_batch: Optional[int]) -> Tuple[int, bool, float]:
    """Auto-scale micro-batch size and gradient checkpointing from actual GPU VRAM."""
    if not torch.cuda.is_available():
        return user_micro_batch or 1, True, 0.0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    use_grad_ckpt = vram_gb < 36.0
    if user_micro_batch is not None and user_micro_batch > 0:
        mb = user_micro_batch
    elif vram_gb >= 36.0:
        mb = 4 if mode == "rloo" else 8
    else:
        # L4 24 GB: safe zero-OOM micro-batch sizes
        mb = 2 if mode == "rloo" else 4
    return mb, use_grad_ckpt, vram_gb


def load_model_and_tokenizer(
    base_model_id: str,
    init_adapter_dir: Optional[Path],
    ref_adapter_dir: Optional[Path],
    use_grad_ckpt: bool,
    mode: str,
) -> Tuple[Any, Any, bool]:
    """Load BF16 base model with PyTorch SDPA + PEFT LoRA (and optional frozen ref adapter)."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    base_model.config.use_cache = False

    if init_adapter_dir and init_adapter_dir.exists():
        model = PeftModel.from_pretrained(
            base_model,
            str(init_adapter_dir),
            adapter_name="default",
            is_trainable=True,
        )
    else:
        lora_cfg = LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT,
            target_modules=list(config.LORA_TARGET_MODULES),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)

    has_ref_adapter = False
    if mode == "rloo" and ref_adapter_dir and ref_adapter_dir.exists():
        model.load_adapter(str(ref_adapter_dir), adapter_name="ref", is_trainable=False)
        model.set_adapter("default")
        # Ensure only 'default' adapter params require grad
        for name, param in model.named_parameters():
            if ".ref." in name or name.endswith(".ref"):
                param.requires_grad_(False)
        has_ref_adapter = True

    if use_grad_ckpt:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    model.train()
    return model, tokenizer, has_ref_adapter


def compute_ref_logprobs_with_model(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    has_ref_adapter: bool,
) -> torch.Tensor:
    """Compute exact BF16 reference logprobs using frozen 'ref' adapter or base model."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        if has_ref_adapter:
            model.set_adapter("ref")
            ref_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            model.set_adapter("default")
        else:
            with model.disable_adapter():
                ref_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        ref_lp, _ = gather_token_logprobs(ref_logits, labels)
        del ref_logits
    if was_training:
        model.train()
    return ref_lp.detach()


# ---------------------------------------------------------------------------
# Save Adapter + Clean BF16 Merge for vLLM FP8
# ---------------------------------------------------------------------------

def save_and_merge(
    model: Any,
    tokenizer: Any,
    save_adapter_dir: Path,
    merge_out_dir: Optional[Path],
    has_ref_adapter: bool,
) -> None:
    """Save lightweight LoRA adapter (Drive) and merged BF16 weights (local SSD for vLLM FP8)."""
    save_adapter_dir.mkdir(parents=True, exist_ok=True)
    if has_ref_adapter:
        model.delete_adapter("ref")
    model.set_adapter("default")
    model.save_pretrained(str(save_adapter_dir))
    tokenizer.save_pretrained(str(save_adapter_dir))

    if merge_out_dir is not None:
        model.eval()
        merged = model.merge_and_unload()
        tmp_dir = merge_out_dir.parent / f"{merge_out_dir.name}_tmp_{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(tmp_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(tmp_dir))

        if merge_out_dir.exists():
            shutil.rmtree(merge_out_dir, ignore_errors=True)
        tmp_dir.rename(merge_out_dir)
        del merged


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Balatro <=4B L4 LoRA Training Subprocess")
    p.add_argument("--mode", choices=["sft", "rest_em", "rloo"], required=True)
    p.add_argument("--base-model", type=str, default=config.BASE_MODEL_ID)
    p.add_argument("--init-adapter-dir", type=str, default="")
    p.add_argument("--ref-adapter-dir", type=str, default="")
    p.add_argument("--data-path", type=str, required=True, help="Primary JSONL dataset path")
    p.add_argument("--anchor-path", type=str, default="", help="SFT anchor JSONL for rest_em")
    p.add_argument("--save-adapter-dir", type=str, required=True)
    p.add_argument("--merge-out-dir", type=str, default=str(config.MERGED_POLICY_DIR))
    p.add_argument("--no-merge", action="store_true", help="Skip merge_and_unload export")
    p.add_argument("--metrics-out", type=str, default="")

    # Optimization hyperparameters
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="Hard cap on optimizer steps (0 = full epochs)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="Wall-clock budget in seconds (0 = unlimited)")
    p.add_argument("--lr", type=float, default=0.0, help="Learning rate (0 = mode default)")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--effective-batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=0, help="0 = auto-scale from VRAM")
    p.add_argument("--max-seq-len", type=int, default=config.MAX_SEQ_LEN)
    p.add_argument("--max-samples", type=int, default=0, help="Cap dataset samples (0 = all)")
    p.add_argument("--seed", type=int, default=42)

    # ReST-EM specifics
    p.add_argument("--utility-mode", choices=["none", "early", "late"], default="early")
    p.add_argument("--onpolicy-ratio", type=float, default=0.70)

    # RLOO / GRPO specifics
    p.add_argument("--entropic-alpha", type=float, default=0.30, help="Annealed 0.2 -> 0.5")
    p.add_argument("--kl-coef", type=float, default=0.03)
    p.add_argument("--clip-eps", type=float, default=0.20)
    p.add_argument("--adv-clip-low", type=float, default=-3.0)
    p.add_argument("--adv-clip-high", type=float, default=5.0)
    p.add_argument("--recompute-advantages", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Mode-specific default learning rates
    if args.lr <= 0.0:
        if args.mode == "sft":
            args.lr = 1.5e-4
        elif args.mode == "rest_em":
            args.lr = 6.0e-5
        else:  # rloo
            args.lr = 1.5e-5

    micro_bs, use_grad_ckpt, vram_gb = detect_gpu_profile(
        args.mode, args.micro_batch_size if args.micro_batch_size > 0 else None
    )
    grad_accum = max(1, math.ceil(args.effective_batch_size / micro_bs))

    print(
        f"[train_worker] mode={args.mode} model={args.base_model} "
        f"vram={vram_gb:.1f}GB micro_bs={micro_bs} grad_accum={grad_accum} "
        f"grad_ckpt={use_grad_ckpt} lr={args.lr:.2e}",
        flush=True,
    )

    init_adapter = Path(args.init_adapter_dir) if args.init_adapter_dir else None
    ref_adapter = Path(args.ref_adapter_dir) if args.ref_adapter_dir else None
    model, tokenizer, has_ref_adapter = load_model_and_tokenizer(
        base_model_id=args.base_model,
        init_adapter_dir=init_adapter,
        ref_adapter_dir=ref_adapter,
        use_grad_ckpt=use_grad_ckpt,
        mode=args.mode,
    )

    # Load and tokenize dataset
    data_path = Path(args.data_path)
    extra_stats: Dict[str, float] = {}
    if args.mode == "sft":
        recs = load_jsonl(data_path)
        if args.max_samples > 0 and len(recs) > args.max_samples:
            rng = random.Random(args.seed)
            recs = rng.sample(recs, args.max_samples)
        items = build_sft_items(recs, tokenizer, args.max_seq_len, utility_mode="none")
    elif args.mode == "rest_em":
        anchor_path = Path(args.anchor_path) if args.anchor_path else None
        items = prepare_rest_em_items(
            onpolicy_path=data_path,
            anchor_path=anchor_path,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            utility_mode=args.utility_mode,
            onpolicy_ratio=args.onpolicy_ratio,
            max_samples=args.max_samples,
            seed=args.seed,
        )
    else:  # rloo
        items, extra_stats = prepare_rloo_items(
            rloo_path=data_path,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            entropic_alpha=args.entropic_alpha,
            adv_clip_low=args.adv_clip_low,
            adv_clip_high=args.adv_clip_high,
            recompute_advantages=args.recompute_advantages,
        )

    if not items:
        raise RuntimeError(f"[train_worker] No valid training samples loaded from {data_path}")

    print(f"[train_worker] Loaded {len(items)} valid tokenized samples.", flush=True)

    dataset = SFTDataset(items)
    lengths = [len(x["input_ids"]) for x in items]
    sampler = LengthBucketBatchSampler(lengths=lengths, batch_size=micro_bs, seed=args.seed)
    collate_fn = make_collate_fn(tokenizer.pad_token_id, mode=args.mode)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    num_full_epochs = max(1, math.ceil(args.epochs))
    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    total_opt_steps = int(math.ceil(steps_per_epoch * args.epochs))
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_opt_steps)
    )

    device = next(model.parameters()).device
    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    global_step = 0
    total_tokens = 0
    total_asst_tokens = 0
    running_loss = 0.0
    running_pg = 0.0
    running_kl = 0.0
    running_clip = 0.0
    log_accum_steps = 0
    last_grad_norm = 0.0
    stopped_by_clock = False

    optimizer.zero_grad(set_to_none=True)
    train_start = time.time()

    for epoch in range(num_full_epochs):
        sampler.set_epoch(epoch)
        micro_count = 0

        for step_idx, batch in enumerate(loader):
            if global_step >= total_opt_steps:
                break
            if args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
                stopped_by_clock = True
                break

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            total_tokens += int(attention_mask.sum().item())

            # Compute reference logprobs for RLOO if not pre-supplied in batch
            ref_lp: Optional[torch.Tensor] = None
            ref_lp_mask: Optional[torch.Tensor] = None
            old_lp: Optional[torch.Tensor] = None
            old_lp_mask: Optional[torch.Tensor] = None
            if args.mode == "rloo":
                if batch.get("has_old_logprobs", False):
                    old_lp = batch["old_token_logprobs"]
                    old_lp_mask = batch.get("old_token_logprobs_mask")
                if batch.get("has_ref_logprobs", False) and not has_ref_adapter:
                    ref_lp = batch["ref_token_logprobs"]
                    ref_lp_mask = batch.get("ref_token_logprobs_mask")
                elif args.kl_coef > 0.0:
                    ref_lp = compute_ref_logprobs_with_model(
                        model, input_ids, attention_mask, labels, has_ref_adapter
                    )

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=torch.cuda.is_available()):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits

                if args.mode in ("sft", "rest_em"):
                    loss, n_asst = compute_weighted_sft_loss(logits, labels, batch["weights"])
                    total_asst_tokens += n_asst
                    step_metrics = {"pg_loss": float(loss.detach().item()), "kl_loss": 0.0, "clip_frac": 0.0}
                else:
                    loss, step_metrics = compute_rloo_loss(
                        logits=logits,
                        labels=labels,
                        advantages=batch["advantages"],
                        tail_weights=batch["tail_weights"],
                        ref_token_logprobs=ref_lp,
                        ref_token_logprobs_mask=ref_lp_mask,
                        old_token_logprobs=old_lp,
                        old_token_logprobs_mask=old_lp_mask,
                        kl_coef=args.kl_coef,
                        clip_eps=args.clip_eps,
                    )
                    total_asst_tokens += int(step_metrics["asst_tokens"])

            scaled_loss = loss / grad_accum
            scaled_loss.backward()

            running_loss += float(loss.detach().item()) / grad_accum
            running_pg += step_metrics["pg_loss"] / grad_accum
            running_kl += step_metrics["kl_loss"] / grad_accum
            running_clip += step_metrics["clip_frac"] / grad_accum
            micro_count += 1

            is_last_batch = (step_idx + 1) == len(loader)
            if micro_count % grad_accum == 0 or is_last_batch:
                last_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                log_accum_steps += 1

                if global_step % args.log_every == 0 or global_step == total_opt_steps:
                    elapsed = max(time.time() - train_start, 1e-3)
                    tps = total_tokens / elapsed
                    peak_gb = (
                        torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    avg_l = running_loss / max(log_accum_steps, 1)
                    avg_kl = running_kl / max(log_accum_steps, 1)
                    avg_clip = running_clip / max(log_accum_steps, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[train_worker] step={global_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} kl={avg_kl:.4f} clip={avg_clip:.3f} "
                        f"gnorm={last_grad_norm:.2f} lr={lr_now:.2e} "
                        f"tok/s={tps:.0f} peak_vram={peak_gb:.2f}GB",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_pg = 0.0
                    running_kl = 0.0
                    running_clip = 0.0
                    log_accum_steps = 0

        if global_step >= total_opt_steps or stopped_by_clock:
            break

    # Save LoRA adapter + merged BF16 policy for next vLLM FP8 rollout subprocess
    save_adapter_dir = Path(args.save_adapter_dir)
    merge_out_dir = None if args.no_merge else Path(args.merge_out_dir)
    print(
        f"[train_worker] Saving adapter -> {save_adapter_dir} "
        f"(merge -> {merge_out_dir})",
        flush=True,
    )
    save_and_merge(
        model=model,
        tokenizer=tokenizer,
        save_adapter_dir=save_adapter_dir,
        merge_out_dir=merge_out_dir,
        has_ref_adapter=has_ref_adapter,
    )

    elapsed_total = time.time() - t0
    peak_gb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "mode": args.mode,
        "global_steps": global_step,
        "total_tokens": total_tokens,
        "total_asst_tokens": total_asst_tokens,
        "tokens_per_sec": total_tokens / max(time.time() - train_start, 1e-3),
        "peak_vram_gb": round(peak_gb, 3),
        "elapsed_sec": round(elapsed_total, 2),
        "stopped_by_clock": stopped_by_clock,
        "save_adapter_dir": str(save_adapter_dir),
        "merge_out_dir": str(merge_out_dir) if merge_out_dir else "",
        **extra_stats,
    }

    if args.metrics_out:
        mpath = Path(args.metrics_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[train_worker] Done: {json.dumps(summary)}", flush=True)

    # Explicit cleanup before process exit
    del model, optimizer, scheduler, loader, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Fast 8 GB VRAM BF16 10-Module GDN LoRA / LoRA-Null SFT & RFT Trainer for Qwen/Qwen3.5-2B.

Designed for single local RTX 5070 Laptop GPU (8 GB VRAM, sm_120) with local `fla` Triton
kernels (`use_kernels=False` auto-dispatches local `fla` Priority #2 -> 9.3x faster GDN Fwd+Bwd
and ~4.7-5.5 GB peak VRAM).

Key Engineering Invariants:
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128` set before torch import.
  - `torch.cuda.set_per_process_memory_fraction(0.88, 0)` prevents silent Windows WDDM spillover.
  - Mandatory completion-only `lm_head` slicing (avoids 3.88 GB full-sequence 248k-vocab logit spike).
  - Length-bucketed mini-batching (ZERO unpadded sequence packing -> zero GDN cross-sample bleed).
  - Depth-separated module presets (`all10`, `shop_mid`, `core_strategy`, `hand_exec`) & `--layer-range`.
  - Optional `--init-wsp-delta` (0-SGD FP32->BF16 base pre-seed), `--init-adapter` (merge or resume),
    `--lora-null` (frozen null-space `lora_A`), and `--unfreeze-dt-bias` (288 GDN horizon scalars).
  - Per-example `weight` upweighting (for TailRL / ReST-EM high-score tail runs), `0.5x` LR on
    `linear_attn.`, cosine schedule with warmup, fused AdamW, clean `SIGTERM` save, & summary JSON.
"""

from __future__ import annotations

import os
import sys

# MUST be set before importing torch so the CUDA caching allocator honors it
# (Windows WDDM does not support expandable_segments; max_split_size_mb avoids fragmentation cleanly)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128" if sys.platform == "win32" else "expandable_segments:True,max_split_size_mb:128",
)

import argparse
import gc
import inspect
import json
import math
import random
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

torch.set_num_threads(6)
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

SRC_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SRC_DIR.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import wsp_toolkit as wsp


# ---------------------------------------------------------------------------
# Signal & Memory Utilities
# ---------------------------------------------------------------------------
_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[train_lora_local] Signal {signum} received; will checkpoint cleanly after current step.", flush=True)


def install_signal_handlers() -> None:
    signal.signal(signal.SIGINT, _handle_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop_signal)


def free_cuda() -> None:
    """Release cached GPU memory (ALWAYS call outside any `except` block!)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def verify_fla_triton_status() -> dict[str, Any]:
    """Check whether `transformers` Qwen3.5 GDN layers resolved local `fla` Triton kernels."""
    info: dict[str, Any] = {"fla_active": False, "chunk_fn": None, "recurrent_fn": None}
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as qm

        chunk_fn = getattr(qm, "chunk_gated_delta_rule", None)
        rec_fn = getattr(qm, "fused_recurrent_gated_delta_rule", None)
        chunk_mod = inspect.getmodule(chunk_fn).__name__ if chunk_fn is not None and inspect.getmodule(chunk_fn) else ""
        rec_mod = inspect.getmodule(rec_fn).__name__ if rec_fn is not None and inspect.getmodule(rec_fn) else ""
        info["chunk_fn"] = f"{chunk_mod}.{getattr(chunk_fn, '__name__', '')}" if chunk_fn else None
        info["recurrent_fn"] = f"{rec_mod}.{getattr(rec_fn, '__name__', '')}" if rec_fn else None
        info["fla_active"] = ("fla" in chunk_mod) or ("fla" in rec_mod)
    except Exception as exc:
        info["error"] = str(exc)
    return info


# ---------------------------------------------------------------------------
# Dataset Tokenization, Smart Truncation & Length-Bucketed Batching
# ---------------------------------------------------------------------------
@dataclass
class TokenizedTurn:
    input_ids: list[int]
    labels: list[int]
    weight: float = 1.0
    prompt_len: int = 0
    comp_len: int = 0
    token_weights: list[float] | None = None


def _compute_decision_token_weights(
    comp_text: str,
    c_ids: list[int],
    tokenizer: Any,
    decision_token_weight: float,
) -> list[float] | None:
    """Assign `decision_token_weight` to decision tokens (`| Now=`, `| Plan=`, `| Ord=`, `<tool_call>`..EOS)."""
    if decision_token_weight <= 1.0 + 1e-6 or not comp_text:
        return None
    split_idx = -1
    for marker in ("| Now=", "| Plan=", "| Ord=", "<tool_call>"):
        pos = comp_text.find(marker)
        if pos >= 0:
            split_idx = pos
            break
    if split_idx < 0:
        return None
    pref_len = len(tokenizer.encode(comp_text[:split_idx], add_special_tokens=False))
    pref_len = max(0, min(pref_len, len(c_ids)))
    tw = [1.0] * pref_len + [float(decision_token_weight)] * (len(c_ids) - pref_len)
    if not tw:
        return None
    # Normalize per-turn mean to 1.0 so loss scale & sample weights stay cleanly calibrated!
    mean_tw = sum(tw) / len(tw)
    return [w / mean_tw for w in tw]


def _strip_redundant_think_prefix(prompt_str: str, comp_text: str) -> str:
    """Prevent duplicate `<think>\\n<think>\\n` when chat template already opened `<think>\\n`."""
    if prompt_str.endswith("<think>\n") or prompt_str.rstrip().endswith("<think>"):
        if comp_text.startswith("<think>\n"):
            return comp_text[len("<think>\n") :]
        if comp_text.startswith("<think>"):
            rest = comp_text[len("<think>") :]
            return rest[1:] if rest.startswith("\n") else rest
    return comp_text


def _tokenize_record(
    rec: dict[str, Any],
    tokenizer: Any,
    max_seq_len: int = 1792,
    min_comp_tokens: int = 8,
    enable_thinking: bool = False,
    min_weight: float = 0.05,
    max_weight: float = 10.0,
    decision_token_weight: float = 1.0,
) -> TokenizedTurn | None:
    """Convert flexible JSONL turn schema into `(input_ids, labels, weight)` with completion-only labels."""
    raw_w = float(rec.get("weight", rec.get("sample_weight", 1.0)))
    if not math.isfinite(raw_w) or raw_w <= 0.0:
        raw_w = 1.0
    weight = max(float(min_weight), min(float(max_weight), raw_w))

    eos_id = tokenizer.eos_token_id
    comp_text_for_dw = ""

    if "prompt_ids" in rec and "completion_ids" in rec:
        p_ids = [int(t) for t in rec["prompt_ids"]]
        c_ids = [int(t) for t in rec["completion_ids"]]
    elif "messages" in rec and isinstance(rec["messages"], list):
        msgs = rec["messages"]
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            return None
        prefix_msgs = msgs[:-1]
        comp_text = str(msgs[-1].get("content", ""))
        if not comp_text:
            return None
        try:
            prompt_str = tokenizer.apply_chat_template(
                prefix_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                prefix_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        comp_text = _strip_redundant_think_prefix(prompt_str, comp_text)
        comp_text_for_dw = comp_text
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(comp_text, add_special_tokens=False)
    else:
        prompt_text = rec.get("prompt")
        if prompt_text is None:
            prompt_text = rec.get("prompt_observation", rec.get("prompt_text"))
        comp_text = rec.get("completion")
        if comp_text is None:
            comp_text = rec.get("raw_model_output", rec.get("target_tool_call"))
        if prompt_text is None or comp_text is None:
            return None
        prompt_text = str(prompt_text)
        comp_text = str(comp_text)
        if not comp_text:
            return None

        if rec.get("raw_prompt", False) or "<|im_start|>" in prompt_text:
            prompt_str = prompt_text
        else:
            msgs = []
            if rec.get("system"):
                msgs.append({"role": "system", "content": str(rec["system"])})
            msgs.append({"role": "user", "content": prompt_text})
            try:
                prompt_str = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                prompt_str = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        comp_text = _strip_redundant_think_prefix(prompt_str, comp_text)
        comp_text_for_dw = comp_text
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(comp_text, add_special_tokens=False)

    if not c_ids:
        return None
    if eos_id is not None and c_ids[-1] != eos_id:
        c_ids = c_ids + [int(eos_id)]

    # Smart truncation: always preserve full completion if possible; trim prompt from the middle/left
    # while keeping at least 1 prompt token so shift_labels aligns cleanly.
    if len(p_ids) + len(c_ids) > max_seq_len:
        if len(c_ids) >= max_seq_len - 1:
            c_ids = c_ids[: max_seq_len - 1]
            p_ids = p_ids[-1:] if p_ids else ([int(eos_id)] if eos_id is not None else [0])
        else:
            keep_p = max_seq_len - len(c_ids)
            # Keep the first 64 header tokens + the tail (GDN recency window!)
            if keep_p > 128 and len(p_ids) > keep_p:
                head_keep = min(64, keep_p // 4)
                tail_keep = keep_p - head_keep
                p_ids = p_ids[:head_keep] + p_ids[-tail_keep:]
            else:
                p_ids = p_ids[-keep_p:]

    if len(c_ids) < min(min_comp_tokens, 1) or len(p_ids) == 0:
        return None

    full_ids = p_ids + c_ids
    labels = ([-100] * len(p_ids)) + c_ids
    comp_tw = _compute_decision_token_weights(comp_text_for_dw, c_ids, tokenizer, decision_token_weight)
    full_tw = ([1.0] * len(p_ids) + comp_tw) if comp_tw is not None else None
    return TokenizedTurn(
        input_ids=full_ids,
        labels=labels,
        weight=weight,
        prompt_len=len(p_ids),
        comp_len=len(c_ids),
        token_weights=full_tw,
    )


def load_sft_examples(
    jsonl_paths: list[str | Path],
    tokenizer: Any,
    max_seq_len: int = 1792,
    max_examples: int | None = None,
    enable_thinking: bool = False,
    min_weight: float = 0.05,
    max_weight: float = 10.0,
    seed: int = 42,
    decision_token_weight: float = 1.0,
) -> list[TokenizedTurn]:
    """Load and tokenize one or more JSONL datasets with completion-only label masks and weights."""
    raw_records: list[dict[str, Any]] = []
    for jp in jsonl_paths:
        p = Path(jp)
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                raw_records.append(json.loads(s))

    if max_examples is not None and len(raw_records) > max_examples:
        rng = random.Random(seed)
        rng.shuffle(raw_records)
        raw_records = raw_records[:max_examples]

    examples: list[TokenizedTurn] = []
    for rec in raw_records:
        item = _tokenize_record(
            rec=rec,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            enable_thinking=enable_thinking,
            min_weight=min_weight,
            max_weight=max_weight,
            decision_token_weight=decision_token_weight,
        )
        if item is not None:
            examples.append(item)
    return examples


def build_length_bucketed_batches(
    lengths: list[int],
    batch_size: int,
    mega_mult: int = 32,
    seed: int = 42,
    prefix_keys: list[tuple[int, ...]] | None = None,
) -> list[list[int]]:
    """Build length-bucketed mini-batches (NO sequence packing -> zero GDN cross-sample bleed).

    1. Optionally groups by `prefix_keys` so Balatro turns (identical 495-token prefix) never mix
       with short English anchor turns in the same micro-batch (maximizes exact Shared-Prefix hit rate!).
    2. Shuffles indices deterministically within each group.
    3. Splits into mega-batches of size `batch_size * mega_mult` and sorts by length.
    4. Chunks into mini-batches of `batch_size` and shuffles ALL mini-batches together across groups!
    """
    n = len(lengths)
    if n == 0:
        return []
    rng = random.Random(int(seed))
    mega_size = max(batch_size, batch_size * max(1, int(mega_mult)))

    groups: list[list[int]]
    if prefix_keys is not None and len(prefix_keys) == n:
        by_key: dict[tuple[int, ...], list[int]] = {}
        for idx, pk in enumerate(prefix_keys):
            by_key.setdefault(pk, []).append(idx)
        groups = [by_key[k] for k in sorted(by_key.keys())]
    else:
        groups = [list(range(n))]

    batches: list[list[int]] = []
    for indices in groups:
        rng.shuffle(indices)
        for start in range(0, len(indices), mega_size):
            chunk = indices[start : start + mega_size]
            chunk.sort(key=lambda idx: lengths[idx])
            for b0 in range(0, len(chunk), batch_size):
                batches.append(chunk[b0 : b0 + batch_size])

    rng.shuffle(batches)
    return batches


def collate_padded_batch(
    batch_items: list[TokenizedTurn],
    pad_token_id: int,
    pad_to_multiple_of: int = 8,
    global_mean_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Right-pad a mini-batch of TokenizedTurns (never packs multiple examples in one sequence)."""
    max_len = max(len(x.input_ids) for x in batch_items)
    if pad_to_multiple_of > 1:
        max_len = int(math.ceil(max_len / pad_to_multiple_of) * pad_to_multiple_of)

    bs = len(batch_items)
    input_ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    token_weights = torch.ones((bs, max_len), dtype=torch.float32)
    weights = torch.ones((bs,), dtype=torch.float32)

    denom = max(1e-8, float(global_mean_weight))
    for i, item in enumerate(batch_items):
        L = len(item.input_ids)
        input_ids[i, :L] = torch.tensor(item.input_ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(item.labels, dtype=torch.long)
        if item.token_weights is not None:
            token_weights[i, :L] = torch.tensor(item.token_weights, dtype=torch.float32)
        weights[i] = float(item.weight) / denom

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "token_weights": token_weights,
        "sample_weights": weights,
    }


# ---------------------------------------------------------------------------
# Mandatory Completion-Only lm_head Slicing Loss (CPU/GPU Exact)
# ---------------------------------------------------------------------------
def compute_completion_only_lm_loss(
    backbone: torch.nn.Module,
    lm_head: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    labels: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    weight_norm: str = "global_mean",
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute exact causal LM cross-entropy by slicing hidden states strictly to completion tokens.

    Avoids materializing `[B, T, 248320]` FP32 logits (saves ~3.6 GB VRAM on Qwen3.5-2B) while
    remaining mathematically equivalent to full-sequence `F.cross_entropy(..., ignore_index=-100)`
    to `<1e-6`!

    Args:
        backbone: Transformer body returning `.last_hidden_state` (`[B, T, D]`) or raw tensor.
        lm_head: Linear projection `[D -> V]`.
        input_ids: `[B, T]` long tensor.
        attention_mask: Optional `[B, T]` mask tensor.
        labels: `[B, T]` long tensor with `-100` on prompt & pad positions.
        sample_weights: Optional `[B]` positive FP32 weights (pre-normalized by global dataset mean
                        when `weight_norm == "global_mean"`).
        weight_norm: `"global_mean"` (preserves true relative upweighting across micro-batches!) or
                     `"batch"` (normalizes by in-batch valid token weight sum).
    Returns:
        (scalar FP32 loss tensor, number of valid completion tokens)
    """
    bb_kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        bb_kwargs["attention_mask"] = attention_mask
    try:
        bb_out = backbone(**bb_kwargs, use_cache=False)
    except TypeError:
        bb_out = backbone(**bb_kwargs)

    hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out
    shift_h = hidden[:, :-1, :]  # [B, T-1, D]
    shift_labels = labels[:, 1:]  # [B, T-1]
    valid_mask = shift_labels != -100  # [B, T-1]
    n_valid = int(valid_mask.sum().item())

    if n_valid == 0:
        zero_loss = (shift_h.sum() * 0.0).float()
        return zero_loss, 0

    comp_h = shift_h[valid_mask]  # [N_valid, D]
    comp_targets = shift_labels[valid_mask]  # [N_valid]
    comp_logits = lm_head(comp_h).float()  # [N_valid, V] FP32
    per_tok_nll = F.cross_entropy(comp_logits, comp_targets, reduction="none")  # [N_valid]

    if sample_weights is None and token_weights is None:
        loss = per_tok_nll.mean()
    else:
        bs, t_minus_1 = shift_labels.shape
        if sample_weights is not None:
            row_ids = torch.arange(bs, device=shift_labels.device).unsqueeze(1).expand(bs, t_minus_1)
            w_tok = sample_weights.to(device=per_tok_nll.device, dtype=torch.float32)[row_ids[valid_mask]]
        else:
            w_tok = torch.ones_like(per_tok_nll)
        if token_weights is not None:
            shift_tw = token_weights[:, 1:].to(device=per_tok_nll.device, dtype=torch.float32)
            w_tok = w_tok * shift_tw[valid_mask]
        if weight_norm == "batch":
            loss = (per_tok_nll * w_tok).sum() / w_tok.sum().clamp_min(1e-8)
        elif weight_norm == "global_mean":
            loss = (per_tok_nll * w_tok).mean()
        else:
            raise ValueError(f"Unknown weight_norm '{weight_norm}'; expected 'global_mean' or 'batch'")

    return loss, n_valid


# ---------------------------------------------------------------------------
# Lean 88-Anchor Cached-Hidden-State Stock-KL Guard (~10 MB CPU RAM!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def cache_stock_kl_anchors(
    stock_model: Any,
    tokenizer: Any,
    device: str,
) -> list[dict[str, Any]]:
    """Cache stock `[T-1, D]` BF16 hidden states on CPU (~10 MB) for 80 prose/code + 8 chat anchors."""
    from src.chat_utils import CHAT_ANCHOR_PAIRS, ENG_FIT_SENTENCES, format_chat_prompt

    was_training = stock_model.training
    stock_model.eval()
    causal_lm = wsp.unwrap_causal_lm(stock_model)
    backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
    anchors: list[dict[str, Any]] = []

    for sent in ENG_FIT_SENTENCES:
        ids = tokenizer(sent, return_tensors="pt")["input_ids"]
        if ids.shape[1] < 4:
            continue
        out = backbone(input_ids=ids.to(device), use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        h_cpu = h[0, :-1, :].detach().to(device="cpu", dtype=torch.bfloat16)
        anchors.append({"ids_cpu": ids, "start_idx": 0, "h_stock_cpu": h_cpu})

    eos_str = tokenizer.eos_token or "<|im_end|>"
    for user_q, reply in CHAT_ANCHOR_PAIRS:
        p_txt = format_chat_prompt(tokenizer, "You are a helpful assistant.", user_q)
        p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
        c_ids = tokenizer.encode(reply + eos_str, add_special_tokens=False)
        ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        s_idx = max(0, len(p_ids) - 1)
        out = backbone(input_ids=ids.to(device), use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        h_cpu = h[0, s_idx:-1, :].detach().to(device="cpu", dtype=torch.bfloat16)
        anchors.append({"ids_cpu": ids, "start_idx": s_idx, "h_stock_cpu": h_cpu})

    if was_training:
        stock_model.train()
    return anchors


def compute_stock_kl_loss(
    backbone: torch.nn.Module,
    lm_head: torch.nn.Module,
    anchor: dict[str, Any],
    device: str,
) -> torch.Tensor:
    """Exact full-vocab FP32 `KL(p_stock || p_edit)` computed from lean cached `h_stock_cpu`."""
    ids_gpu = anchor["ids_cpu"].to(device)
    s_idx = int(anchor["start_idx"])
    try:
        out = backbone(input_ids=ids_gpu, use_cache=False)
    except TypeError:
        out = backbone(input_ids=ids_gpu)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
    h_edit = h[0, s_idx:-1, :]
    lp_edit = F.log_softmax(lm_head(h_edit).float(), dim=-1)
    with torch.no_grad():
        h_stock = anchor["h_stock_cpu"].to(device=device, dtype=h_edit.dtype)
        lp_stock = F.log_softmax(lm_head(h_stock).float(), dim=-1)
    t_len = lp_edit.shape[0]
    if t_len <= 96:
        return F.kl_div(lp_edit, lp_stock, log_target=True, reduction="batchmean")
    tot = torch.tensor(0.0, device=device, dtype=torch.float32)
    for st in range(0, t_len, 64):
        en = min(t_len, st + 64)
        tot = tot + F.kl_div(lp_edit[st:en], lp_stock[st:en], log_target=True, reduction="sum")
    return tot / float(t_len)


# ---------------------------------------------------------------------------
# Optimizer, Schedule, Layer Targeting & dt_bias Ablation
# ---------------------------------------------------------------------------
def resolve_target_modules_and_layers(
    module_preset: str,
    layer_range: str | None = None,
    num_layers: int = wsp.NUM_LAYERS,
) -> tuple[list[str], list[int]]:
    """Resolve module preset + optional layer range specification."""
    if module_preset not in wsp.MODULE_PRESETS:
        raise ValueError(
            f"Unknown module preset '{module_preset}'. Choices: {sorted(wsp.MODULE_PRESETS.keys())}"
        )
    target_modules = list(wsp.MODULE_PRESETS[module_preset])
    spec = layer_range if layer_range else wsp.PRESET_DEFAULT_LAYER_RANGES[module_preset]
    layers = wsp.parse_layer_range(spec, num_layers=num_layers)
    return target_modules, layers


def apply_unfreeze_dt_bias(
    model: Any,
    layers: list[int] | None = None,
) -> list[str]:
    """Unfreeze ONLY GDN `linear_attn.dt_bias` scalars (288 params across 18 GDN layers) in FP32!

    Crucial FP32 fix: BF16 ULP around `1.0..4.0` is `0.008..0.031`, which previously caused AdamW updates
    of `1.5e-5` to round to exact `0.00000` on every step! Casting these 288 scalars (1.1 KB) to FP32
    lets GDN memory horizons train cleanly with zero extra VRAM.
    """
    layer_set = set(layers) if layers is not None else None
    unfrozen: list[str] = []
    for name, param in model.named_parameters():
        if "linear_attn.dt_bias" not in name:
            continue
        if layer_set is not None:
            parts = wsp.canonicalize_param_name(name).split(".")
            if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) not in layer_set:
                continue
        if param.dtype != torch.float32:
            param.data = param.data.float()
        param.requires_grad_(True)
        unfrozen.append(name)
    return unfrozen


def assert_no_forbidden_trainable_params(model: Any, allow_dt_bias: bool = False) -> None:
    """Verify strictly zero forbidden GDN recurrence gates or embeddings are trainable."""
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wsp.assert_allowed_wsp_param(name, allow_dt_bias=allow_dt_bias)


def build_param_groups(
    model: torch.nn.Module,
    base_lr: float,
    gdn_lr_mult: float = 0.5,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Split trainable params into non-GDN (`1.0x` LR) and `linear_attn.` (`0.5x` LR) with clean WD."""
    other_decay: list[torch.nn.Parameter] = []
    other_nodecay: list[torch.nn.Parameter] = []
    gdn_decay: list[torch.nn.Parameter] = []
    gdn_nodecay: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_gdn = "linear_attn." in name
        no_decay = (param.ndim <= 1) or ("bias" in name) or ("norm" in name.lower())
        if is_gdn:
            (gdn_nodecay if no_decay else gdn_decay).append(param)
        else:
            (other_nodecay if no_decay else other_decay).append(param)

    groups: list[dict[str, Any]] = []
    if other_decay:
        groups.append({"params": other_decay, "lr": base_lr, "base_lr": base_lr, "weight_decay": weight_decay})
    if other_nodecay:
        groups.append({"params": other_nodecay, "lr": base_lr, "base_lr": base_lr, "weight_decay": 0.0})
    if gdn_decay:
        g_lr = base_lr * float(gdn_lr_mult)
        groups.append({"params": gdn_decay, "lr": g_lr, "base_lr": g_lr, "weight_decay": weight_decay})
    if gdn_nodecay:
        g_lr = base_lr * float(gdn_lr_mult)
        groups.append({"params": gdn_nodecay, "lr": g_lr, "base_lr": g_lr, "weight_decay": 0.0})
    return groups


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-3, float(step + 1) / float(warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))


def apply_lr_schedule(optimizer: torch.optim.Optimizer, mult: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = float(pg["base_lr"]) * float(mult)


def collect_effective_dt_bias_state(
    model: Any,
    unfrozen_dt_bias_names: list[str] | None = None,
    restored_dt_bias_state: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor] | None:
    """Combine any restored `dt_bias` state with newly trained `dt_bias` tensors (canonical FP32)."""
    dt_state: dict[str, torch.Tensor] = {}
    if restored_dt_bias_state:
        for k, v in restored_dt_bias_state.items():
            dt_state[wsp.canonicalize_param_name(str(k))] = (
                v.detach().to(device="cpu", dtype=torch.float32).clone()
            )
    if unfrozen_dt_bias_names:
        name_set = set(unfrozen_dt_bias_names)
        for n, p in model.named_parameters():
            if n in name_set:
                dt_state[wsp.canonicalize_param_name(n)] = (
                    p.detach().to(device="cpu", dtype=torch.float32).clone()
                )
    return dt_state or None


def compose_delta_dicts_fp32(
    *delta_dicts: dict[str, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    """Compute exact FP32 elementwise sum across one or more `{param_name: delta}` dicts."""
    composed: dict[str, torch.Tensor] = {}
    for d in delta_dicts:
        if not d:
            continue
        for raw_k, v in d.items():
            k = wsp.canonicalize_param_name(str(raw_k))
            wsp.assert_allowed_wsp_param(k)
            t = v.detach().to(device="cpu", dtype=torch.float32)
            if k in composed:
                composed[k] = (composed[k] + t).contiguous()
            else:
                composed[k] = t.clone().contiguous()
    return composed


def export_standalone_composed_delta(
    final_adapter_dir: str | Path,
    out_delta_path: str | Path,
    *,
    init_adapter_merged: str | Path | None = None,
    init_wsp_delta: str | Path | None = None,
    base_baked_deltas: dict[str, torch.Tensor] | None = None,
    metadata: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Compose `dW_total = dW_init_wsp + dW_init_adapter + dW_new_lora` streaming one tensor at a time (<3.5 GB RAM)."""
    import gc

    composed_bf16: dict[str, torch.Tensor] = {}
    if base_baked_deltas is not None:
        for k, v in base_baked_deltas.items():
            canon = wsp.canonicalize_param_name(k)
            wsp.assert_allowed_wsp_param(canon)
            composed_bf16[canon] = v.detach().to(device="cpu", dtype=dtype).contiguous()
    else:
        if init_wsp_delta:
            payload = torch.load(Path(init_wsp_delta), map_location="cpu", weights_only=True)
            raw = payload.get("deltas_bf16") or payload.get("deltas_fp32") or payload
            for k in list(raw.keys()):
                v = raw.pop(k)
                if not isinstance(v, torch.Tensor):
                    continue
                canon = wsp.canonicalize_param_name(k)
                wsp.assert_allowed_wsp_param(canon)
                composed_bf16[canon] = v.detach().to(device="cpu", dtype=dtype).contiguous()
                del v
            del payload, raw
            gc.collect()
        if init_adapter_merged:
            anc_factors, _ = wsp.extract_peft_lora_factors_fp32(init_adapter_merged, check_allowed=True)
            for k, (B, A, sc) in anc_factors.items():
                dw = (B * sc) @ A
                if k in composed_bf16:
                    composed_bf16[k] = (composed_bf16[k].float() + dw).to(dtype=dtype).contiguous()
                else:
                    composed_bf16[k] = dw.to(dtype=dtype).contiguous()
                del dw
            del anc_factors
            gc.collect()
    new_factors, _ = wsp.extract_peft_lora_factors_fp32(final_adapter_dir, check_allowed=True)
    for k, (B, A, sc) in new_factors.items():
        dw = (B * sc) @ A
        if k in composed_bf16:
            composed_bf16[k] = (composed_bf16[k].float() + dw).to(dtype=dtype).contiguous()
        else:
            composed_bf16[k] = dw.to(dtype=dtype).contiguous()
        del dw
    del new_factors
    gc.collect()
    out_p = wsp.save_deltas_compact(composed_bf16, out_delta_path, metadata=metadata, dtype=dtype)
    del composed_bf16
    gc.collect()
    return out_p


def save_checkpoint_bundle(
    model: Any,
    tokenizer: Any,
    out_dir: Path,
    meta: dict[str, Any] | None = None,
    unfrozen_dt_bias_names: list[str] | None = None,
    restored_dt_bias_state: dict[str, torch.Tensor] | None = None,
    mirror_dt_bias_dir: str | Path | None = None,
) -> Path:
    """Save PEFT LoRA adapter + tokenizer + preserved/trained `dt_bias_state.pt` + metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    eff_dt = collect_effective_dt_bias_state(
        model,
        unfrozen_dt_bias_names=unfrozen_dt_bias_names,
        restored_dt_bias_state=restored_dt_bias_state,
    )
    if eff_dt:
        torch.save(eff_dt, out_dir / "dt_bias_state.pt")
        if mirror_dt_bias_dir is not None:
            m_dir = Path(mirror_dt_bias_dir)
            m_dir.mkdir(parents=True, exist_ok=True)
            torch.save(eff_dt, m_dir / "dt_bias_state.pt")
    if meta is not None:
        (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def load_optional_dt_bias_state_dict(
    model: Any,
    source_path: str | Path,
) -> dict[str, torch.Tensor] | None:
    """Restore `dt_bias_state.pt` (from adapter dir or sibling to .pt) into `model` and return FP32 dict."""
    p = Path(source_path)
    dt_path = (p / "dt_bias_state.pt") if p.is_dir() else (p.parent / "dt_bias_state.pt")
    if not dt_path.exists():
        return None
    raw = torch.load(dt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        return None
    dt_state: dict[str, torch.Tensor] = {
        wsp.canonicalize_param_name(str(k)): v.detach().to(device="cpu", dtype=torch.float32).clone()
        for k, v in raw.items()
        if isinstance(v, torch.Tensor)
    }
    if not dt_state:
        return None
    with torch.no_grad():
        for name, param in model.named_parameters():
            canon = wsp.canonicalize_param_name(name)
            if canon in dt_state:
                param.data = dt_state[canon].to(device=param.device, dtype=torch.float32)
    return dt_state


def load_optional_dt_bias_state(model: Any, adapter_dir: Path) -> int:
    """Restore trained `dt_bias_state.pt` into `model` if present alongside an init adapter."""
    dt_state = load_optional_dt_bias_state_dict(model, adapter_dir)
    if not dt_state:
        return 0
    restored = 0
    for name, _ in model.named_parameters():
        if wsp.canonicalize_param_name(name) in dt_state:
            restored += 1
    return restored


# ---------------------------------------------------------------------------
# CLI & Full Local Training Loop
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Fast 8 GB VRAM BF16 10-Module GDN LoRA / LoRA-Null SFT & RFT Trainer"
    )
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--train-jsonl", type=str, nargs="+", required=True, help="One or more JSONL training files")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--init-adapter", type=str, default=None, help="Optional PEFT LoRA dir or merged model dir")
    ap.add_argument(
        "--init-adapter-mode",
        choices=["auto", "merge", "resume"],
        default="auto",
        help="How to handle --init-adapter PEFT checkpoint (auto merges for new layer-range/LoRA-Null)",
    )
    ap.add_argument("--init-wsp-delta", type=str, default=None, help="Optional compact 0-SGD WSP delta .pt")
    ap.add_argument("--module-preset", choices=sorted(wsp.MODULE_PRESETS.keys()), default="all10")
    ap.add_argument("--layer-range", type=str, default=None, help="e.g. 0..23, 8..18, 13..21, 19..23")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--lora-null", action="store_true", help="Freeze lora_A in preserved activation null space")
    ap.add_argument("--nullspace-cache", type=str, default=None, help="Precomputed null-space cache .pt")
    ap.add_argument("--nullspace-jsonl", type=str, default=None, help="Optional survival JSONL to build null space")
    ap.add_argument("--nullspace-tau", type=float, default=0.90)
    ap.add_argument("--lora-null-mode", choices=["svd_w", "random_orth"], default="svd_w")
    ap.add_argument("--unfreeze-dt-bias", action="store_true", help="Ablation: unfreeze 288 GDN dt_bias scalars")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-seq-len", type=int, default=1792)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--min-weight", type=float, default=0.1)
    ap.add_argument("--max-weight", type=float, default=6.0)
    ap.add_argument("--weight-norm", choices=["global_mean", "batch"], default="global_mean")
    ap.add_argument("--decision-token-weight", type=float, default=1.0, help="Upweight decision tokens (`| Now=`, `| Plan=`, `| Ord=`, `<tool_call>`) vs boilerplate")
    ap.add_argument("--mega-batch-mult", type=int, default=32)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--save-every", type=int, default=150, help="Save non-overwriting lora_upd{step} every N steps")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--vram-fraction", type=float, default=0.88)
    ap.add_argument("--use-liger", action="store_true")
    ap.add_argument("--fast-fla-ops", action="store_true", help="Patch fla pure-Triton causal_conv1d + rms_norm_gated")
    ap.add_argument("--fla-gate-in-kernel", action="store_true", help="Fuse GDN decay gate + beta sigmoid inside fla chunk kernel")
    ap.add_argument("--use-hf-kernels", action="store_true", help="Pass use_kernels=True to HF from_pretrained")
    ap.add_argument("--grad-ckpt-mode", choices=["all", "half", "every3", "attn_only", "none"], default="all")
    ap.add_argument("--grad-ckpt-layers", type=int, default=-1, help="Exact number of leading layers to checkpoint (overrides --grad-ckpt-mode when >= 0)")
    ap.add_argument("--fast-bf16-lora", action="store_true", help="Cast LoRA weights to BF16 in forward (keeps FP32 master weights, eliminates FP32 SGEMM!)")
    ap.add_argument("--shared-prefix", action="store_true", help="100% mathematically exact Shared-Prefix Backprop")
    ap.add_argument("--drop-right-pad-mask", action="store_true", help="100% exact right-pad mask drop for pure Flash SDPA")
    ap.add_argument("--stock-kl-weight", type=float, default=0.0, help="Optional cached-hidden-state Stock-KL weight (e.g. 1.25 for Stage 1 TM spine)")
    ap.add_argument("--stock-kl-every", type=int, default=2, help="Apply 1 Stock-KL anchor backward every N micro-batches")
    ap.add_argument("--max-wall-sec", type=float, default=0.0, help="Clean wall-clock training cap in seconds (0 = unlimited)")
    ap.add_argument("--always-export-delta", action="store_true", help="Always export standalone final_composed_delta.pt even from stock base")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _format_nullspace_prompt(
    raw_text: str,
    *,
    system_text: str | None = None,
    tokenizer: Any = None,
    enable_thinking: bool = False,
) -> str:
    txt = str(raw_text).strip()
    if not txt:
        return ""
    if "<|im_start|>" in txt:
        return txt
    sys_p = str(system_text) if system_text else None
    if sys_p is None:
        from src.human_balatro_env import build_system_prompt

        sys_p = build_system_prompt()
    msgs = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": txt},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return f"{sys_p}\n\n{txt}"


def _extract_texts_for_nullspace(
    path: str | Path,
    max_items: int = 200,
    *,
    tokenizer: Any = None,
    enable_thinking: bool = False,
) -> list[str]:
    """Load Balatro survival prompts from either `.json` (list of strings/dicts) or `.jsonl` and format via chat template."""
    p = Path(path)
    raw_content = p.read_text(encoding="utf-8").strip()
    if not raw_content:
        return []

    raw_items: list[Any] = []
    parsed_whole = False
    if p.suffix.lower() == ".json" or raw_content.startswith("["):
        try:
            obj = json.loads(raw_content)
            if isinstance(obj, list):
                raw_items = obj
                parsed_whole = True
            elif isinstance(obj, dict) and isinstance(obj.get("prompts"), list):
                raw_items = obj["prompts"]
                parsed_whole = True
        except json.JSONDecodeError:
            parsed_whole = False

    if not parsed_whole:
        for line in raw_content.splitlines():
            s = line.strip()
            if not s:
                continue
            raw_items.append(json.loads(s))

    texts: list[str] = []
    for rec in raw_items:
        formatted = ""
        if isinstance(rec, str):
            formatted = _format_nullspace_prompt(
                rec, tokenizer=tokenizer, enable_thinking=enable_thinking
            )
        elif isinstance(rec, dict):
            if "messages" in rec and isinstance(rec["messages"], list):
                msgs = [m for m in rec["messages"] if m.get("role") != "assistant"]
                if msgs and tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
                    try:
                        formatted = str(
                            tokenizer.apply_chat_template(
                                msgs,
                                tokenize=False,
                                add_generation_prompt=True,
                                enable_thinking=enable_thinking,
                            )
                        )
                    except TypeError:
                        formatted = str(
                            tokenizer.apply_chat_template(
                                msgs,
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        )
                else:
                    formatted = "\n".join(str(m.get("content", "")) for m in msgs)
            else:
                txt = str(rec.get("prompt", rec.get("prompt_observation", rec.get("prompt_text", ""))))
                if txt:
                    formatted = _format_nullspace_prompt(
                        txt,
                        system_text=rec.get("system"),
                        tokenizer=tokenizer,
                        enable_thinking=enable_thinking,
                    )
        if formatted:
            texts.append(formatted)
        if len(texts) >= int(max_items):
            break
    return texts


def main() -> None:
    args = parse_args()
    install_signal_handlers()
    t_start = time.perf_counter()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fast_kernel_report: dict[str, Any] = {}
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), 0)
        torch.set_float32_matmul_precision("high")
        if args.use_liger or args.fast_fla_ops or args.fla_gate_in_kernel:
            import fast_qwen35_kernels as fqk

            fast_kernel_report = fqk.apply_qwen35_fast_kernels(
                use_liger=bool(args.use_liger),
                patch_fla_conv1d=bool(args.fast_fla_ops),
                patch_fla_rmsnorm_gated=bool(args.fast_fla_ops),
                use_fla_gate_in_kernel=bool(args.fla_gate_in_kernel),
            )
            print(f"[train_lora_local] Fast Triton kernels: {fast_kernel_report}", flush=True)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine base model path (supports merged full checkpoint in --init-adapter)
    base_model_path = args.model_id
    init_adapter_is_peft = False
    if args.init_adapter:
        init_p = Path(args.init_adapter)
        if (init_p / "adapter_config.json").exists():
            init_adapter_is_peft = True
        elif init_p.is_dir() and (init_p / "config.json").exists():
            base_model_path = str(init_p)

    print(f"[train_lora_local] Loading tokenizer & BF16 model from {base_model_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=bool(args.use_hf_kernels),
    ).to(device)

    fla_status = verify_fla_triton_status()
    print(f"[train_lora_local] FLA Triton dispatch status: {fla_status}", flush=True)

    # Cache 88 Stock-KL hidden anchors BEFORE applying any adapter/delta edits (strictly stock Qwen reference!)
    stock_kl_anchors: list[dict[str, Any]] = []
    if float(args.stock_kl_weight) > 0.0:
        t_kl0 = time.perf_counter()
        stock_kl_anchors = cache_stock_kl_anchors(base, tokenizer, device)
        print(
            f"[train_lora_local] Cached {len(stock_kl_anchors)} lean Stock-KL hidden anchors in "
            f"{time.perf_counter() - t_kl0:.1f}s (weight={args.stock_kl_weight}, every={args.stock_kl_every}).",
            flush=True,
        )

    # Optional 0-SGD WSP delta baked into base weights out-of-place in FP32 -> BF16
    wsp_delta_summary: dict[str, Any] | None = None
    restored_dt_bias_state: dict[str, torch.Tensor] | None = None
    incremental_only = False
    init_adapter_merged = False

    if args.init_wsp_delta:
        dt_wsp = load_optional_dt_bias_state_dict(base, args.init_wsp_delta)
        if dt_wsp:
            restored_dt_bias_state = dict(dt_wsp)
        rel_norms, meta_wsp = wsp.apply_deltas_compact_streaming(base, args.init_wsp_delta)
        incremental_only = True
        wsp_delta_summary = {
            "path": str(args.init_wsp_delta),
            "num_tensors": len(rel_norms),
            "mean_rel_norm": round(sum(rel_norms.values()) / max(1, len(rel_norms)), 6),
            "meta": meta_wsp,
        }
        print(
            f"[train_lora_local] Baked 0-SGD WSP delta ({len(rel_norms)} tensors, "
            f"mean_rel_norm={wsp_delta_summary['mean_rel_norm']:.5f}).",
            flush=True,
        )

    num_layers = len(getattr(base.model, "language_model", base.model).layers)
    target_modules, target_layers = resolve_target_modules_and_layers(
        args.module_preset, args.layer_range, num_layers=num_layers
    )
    print(
        f"[train_lora_local] Target preset={args.module_preset} | modules={target_modules} | "
        f"layers={target_layers[0]}..{target_layers[-1]} ({len(target_layers)}L)",
        flush=True,
    )

    # Handle --init-adapter PEFT checkpoint (merge vs resume)
    resolved_init_mode = args.init_adapter_mode
    if init_adapter_is_peft and resolved_init_mode == "auto":
        if args.lora_null or args.layer_range is not None or args.module_preset != "all10":
            resolved_init_mode = "merge"
        else:
            resolved_init_mode = "resume"

    if init_adapter_is_peft and resolved_init_mode == "merge":
        init_p = Path(args.init_adapter)
        dt_init = load_optional_dt_bias_state_dict(base, init_p)
        if dt_init:
            restored_dt_bias_state = {**(restored_dt_bias_state or {}), **dt_init}
        restored_dt = len(dt_init) if dt_init else 0
        print(
            f"[train_lora_local] Merging init PEFT adapter {init_p} into base weights "
            f"(restored_dt_bias={restored_dt})...",
            flush=True,
        )
        # Out-of-place exact FP32 delta merge avoids BF16 rounding noise
        init_deltas, _ = wsp.extract_peft_lora_deltas_fp32(init_p)
        store_init = wsp.BaseWeightStore(base, param_names=list(init_deltas.keys()))
        store_init.apply_deltas(base, init_deltas, restore_first=False)
        del store_init, init_deltas
        init_adapter_merged = True
        incremental_only = True
        free_cuda()

    if init_adapter_is_peft and resolved_init_mode == "resume":
        init_p = Path(args.init_adapter)
        dt_init = load_optional_dt_bias_state_dict(base, init_p)
        if dt_init:
            restored_dt_bias_state = {**(restored_dt_bias_state or {}), **dt_init}
        restored_dt = len(dt_init) if dt_init else 0
        print(
            f"[train_lora_local] Resuming trainable PEFT adapter from {init_p} "
            f"(restored_dt_bias={restored_dt})...",
            flush=True,
        )
        model = PeftModel.from_pretrained(base, str(init_p), is_trainable=True)
    else:
        if args.init_adapter and not init_adapter_is_peft:
            dt_init = load_optional_dt_bias_state_dict(base, Path(args.init_adapter))
            if dt_init:
                restored_dt_bias_state = {**(restored_dt_bias_state or {}), **dt_init}
        lora_cfg = LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=float(args.lora_dropout),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            layers_to_transform=target_layers,
            layers_pattern="layers",
        )
        model = get_peft_model(base, lora_cfg)

    # Optional LoRA-Null initialization (computes exact null-space A and freezes A!)
    lora_null_report: dict[str, Any] | None = None
    if args.lora_null:
        target_param_names = wsp.list_editable_param_names(
            model, layers=target_layers, module_names=target_modules
        )
        if args.nullspace_cache and Path(args.nullspace_cache).exists():
            ns_cache = torch.load(Path(args.nullspace_cache), map_location="cpu", weights_only=True)
            print(f"[train_lora_local] Loaded null-space cache from {args.nullspace_cache}", flush=True)
        else:
            extra_texts = (
                _extract_texts_for_nullspace(
                    args.nullspace_jsonl,
                    max_items=200,
                    tokenizer=tokenizer,
                    enable_thinking=bool(args.enable_thinking),
                )
                if args.nullspace_jsonl
                else None
            )
            cache_dest = Path(args.nullspace_cache) if args.nullspace_cache else (out_dir / "lora_null_cache.pt")
            print(
                f"[train_lora_local] Building LoRA-Null activation cache ({len(target_param_names)} params, "
                f"extra_survival_prompts={len(extra_texts) if extra_texts else 0})...",
                flush=True,
            )
            ns_cache = wsp.build_or_load_nullspace_cache(
                model=model,
                tokenizer=tokenizer,
                cache_path=cache_dest,
                param_names=target_param_names,
                layers=target_layers,
                extra_texts=extra_texts,
                max_tokens=2048,
                max_extra_tokens=2048,
                extra_max_length=1536,
                extra_tail_tokens=64,
                batch_size=4,
                device=device,
                force_rebuild=True,
            )
        lora_null_report = wsp.apply_lora_null_init(
            peft_model=model,
            nullspace_source=ns_cache,
            tau=float(args.nullspace_tau),
            mode=args.lora_null_mode,
            freeze_a=True,
            seed=args.seed,
            compute_device=device,
        )
        del ns_cache
        free_cuda()
        print(
            f"[train_lora_local] LoRA-Null active: init={lora_null_report['n_initialized']} modules, "
            f"frozen_A={lora_null_report['n_frozen_a']}, max_rel_orth_err={lora_null_report['max_rel_orth_err']:.2e}, "
            f"trainable_reduction={lora_null_report['trainable_param_reduction_pct']:.1f}%",
            flush=True,
        )

    # Optional dt_bias ablation
    unfrozen_dt_bias: list[str] = []
    if args.unfreeze_dt_bias:
        unfrozen_dt_bias = apply_unfreeze_dt_bias(model, layers=target_layers)
        n_dt_scalars = sum(
            p.numel() for n, p in model.named_parameters() if n in unfrozen_dt_bias
        )
        print(
            f"[train_lora_local] Unfroze {len(unfrozen_dt_bias)} GDN dt_bias tensors ({n_dt_scalars} scalars).",
            flush=True,
        )

    # Hard safety assertion: zero forbidden recurrence gates or embeddings trainable!
    assert_no_forbidden_trainable_params(model, allow_dt_bias=bool(args.unfreeze_dt_bias))

    if bool(args.fast_bf16_lora) and device == "cuda":
        import fast_qwen35_kernels as fqk

        n_patched = fqk.patch_fast_bf16_lora(model)
        print(f"[train_lora_local] Patched {n_patched} PEFT LoRA layers with zero-cast BF16 Tensor-Core forward (FP32 master weights).", flush=True)

    if int(args.grad_ckpt_layers) < 0 and args.grad_ckpt_mode == "all":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        ckpt_report = {"mode": "all"}
    else:
        import fast_qwen35_kernels as fqk

        ckpt_report = fqk.set_selective_gradient_checkpointing(
            model, mode=str(args.grad_ckpt_mode), ckpt_layers=int(args.grad_ckpt_layers)
        )
    print(f"[train_lora_local] Gradient checkpointing: {ckpt_report}", flush=True)
    model.print_trainable_parameters()

    # Load dataset
    examples = load_sft_examples(
        jsonl_paths=args.train_jsonl,
        tokenizer=tokenizer,
        max_seq_len=int(args.max_seq_len),
        max_examples=args.max_examples,
        enable_thinking=bool(args.enable_thinking),
        min_weight=float(args.min_weight),
        max_weight=float(args.max_weight),
        seed=int(args.seed),
        decision_token_weight=float(args.decision_token_weight),
    )
    if not examples:
        raise RuntimeError("No valid training examples loaded from --train-jsonl")

    mean_weight = sum(x.weight for x in examples) / len(examples)
    avg_len = sum(len(x.input_ids) for x in examples) / len(examples)
    avg_comp = sum(x.comp_len for x in examples) / len(examples)
    n_tw = sum(1 for x in examples if x.token_weights is not None)
    print(
        f"[train_lora_local] Loaded {len(examples)} turns | avg_len={avg_len:.1f} tok "
        f"| avg_comp={avg_comp:.1f} tok | mean_weight={mean_weight:.3f} "
        f"| weight_range=[{min(x.weight for x in examples):.2f}, {max(x.weight for x in examples):.2f}] "
        f"| decision_tok_w={float(args.decision_token_weight):.2f} ({n_tw}/{len(examples)} weighted)",
        flush=True,
    )

    param_groups = build_param_groups(
        model,
        base_lr=float(args.lr),
        gdn_lr_mult=float(args.gdn_lr_mult),
        weight_decay=float(args.weight_decay),
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(args.lr),
        betas=(0.9, 0.99),
        fused=(device == "cuda"),
    )

    lengths = [len(x.input_ids) for x in examples]
    prefix_keys = (
        [tuple(x.input_ids[:64]) if len(x.input_ids) >= 64 else tuple(x.input_ids[:8]) for x in examples]
        if bool(args.shared_prefix)
        else None
    )
    epoch_batches = [
        build_length_bucketed_batches(
            lengths,
            batch_size=int(args.batch_size),
            mega_mult=int(args.mega_batch_mult),
            seed=args.seed + ep,
            prefix_keys=prefix_keys,
        )
        for ep in range(int(args.epochs))
    ]
    total_micros = sum(len(b) for b in epoch_batches)
    total_opt_steps = max(1, math.ceil(total_micros / int(args.grad_accum)))
    warmup_steps = int(round(total_opt_steps * float(args.warmup_ratio)))

    causal_lm = wsp.unwrap_causal_lm(model)
    backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
    lm_head = causal_lm.lm_head

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    apply_lr_schedule(optimizer, cosine_lr_multiplier(0, total_opt_steps, warmup_steps, args.min_lr_ratio))

    opt_step = 0
    micro_step_total = 0
    micro_in_accum = 0
    accum_loss = 0.0
    accum_kl = 0.0
    accum_kl_n = 0
    wall_budget_hit = False
    total_turns_seen = 0
    total_comp_toks = 0
    loss_history: list[dict[str, Any]] = []
    saved_ckpts: list[str] = []
    t_train = time.perf_counter()

    def _run_optimizer_step() -> None:
        nonlocal opt_step, micro_in_accum, accum_loss, accum_kl, accum_kl_n, wall_budget_hit
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], float(args.max_grad_norm)
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        step_loss = accum_loss
        step_kl = (accum_kl / max(1, accum_kl_n)) if accum_kl_n > 0 else 0.0
        accum_loss = 0.0
        accum_kl = 0.0
        accum_kl_n = 0
        micro_in_accum = 0

        lr_mult = cosine_lr_multiplier(opt_step, total_opt_steps, warmup_steps, args.min_lr_ratio)
        apply_lr_schedule(optimizer, lr_mult)

        elapsed = max(1e-6, time.perf_counter() - t_train)
        turns_min = 60.0 * total_turns_seen / elapsed
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
        rec_step = {
            "step": opt_step,
            "loss": round(step_loss, 5),
            "kl": round(step_kl, 6),
            "lr": optimizer.param_groups[0]["lr"],
            "turns_seen": total_turns_seen,
            "turns_per_min": round(turns_min, 1),
            "peak_alloc_gb": round(peak_gb, 3),
        }
        loss_history.append(rec_step)
        if opt_step == 1 or opt_step % max(1, int(args.log_every)) == 0 or opt_step == total_opt_steps:
            kl_tag = f" | kl={step_kl:.5f}" if float(args.stock_kl_weight) > 0.0 else ""
            print(
                f"  [step {opt_step:4d}/{total_opt_steps}] loss={step_loss:.4f}{kl_tag} | lr={rec_step['lr']:.2e} "
                f"| turns/min={turns_min:.1f} | elapsed={elapsed:.0f}s | peak_vram={peak_gb:.2f} GB",
                flush=True,
            )
        if float(args.max_wall_sec) > 0.0 and elapsed >= float(args.max_wall_sec):
            wall_budget_hit = True
            print(
                f"[train_lora_local] Reached --max-wall-sec={args.max_wall_sec:.0f}s at step {opt_step}; "
                "finishing cleanly and exporting checkpoint.",
                flush=True,
            )
        if int(args.save_every) > 0 and opt_step % int(args.save_every) == 0 and opt_step < total_opt_steps:
            ckpt_dir = out_dir / f"lora_upd{opt_step}"
            save_checkpoint_bundle(
                model,
                tokenizer,
                ckpt_dir,
                meta={
                    "step": opt_step,
                    "loss": step_loss,
                    "turns_seen": total_turns_seen,
                    "incremental_only": incremental_only,
                    "init_adapter": str(args.init_adapter) if args.init_adapter else None,
                    "init_adapter_mode": resolved_init_mode,
                    "init_wsp_delta": str(args.init_wsp_delta) if args.init_wsp_delta else None,
                },
                unfrozen_dt_bias_names=unfrozen_dt_bias,
                restored_dt_bias_state=restored_dt_bias_state,
            )
            saved_ckpts.append(str(ckpt_dir))

    for ep_idx, batches in enumerate(epoch_batches):
        if _STOP_REQUESTED or wall_budget_hit:
            break
        print(f"[train_lora_local] Starting epoch {ep_idx + 1}/{args.epochs} ({len(batches)} micro-batches)...", flush=True)
        for batch_idxs in batches:
            batch_items = [examples[i] for i in batch_idxs]
            batch = collate_padded_batch(
                batch_items,
                pad_token_id=int(tokenizer.pad_token_id),
                pad_to_multiple_of=8,
                global_mean_weight=mean_weight,
            )
            inp = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)
            sw = batch["sample_weights"].to(device, non_blocking=True)
            tw = batch["token_weights"].to(device, non_blocking=True)

            if bool(args.shared_prefix) or bool(args.drop_right_pad_mask):
                import fast_qwen35_kernels as fqk

                loss, n_valid = fqk.compute_fast_completion_lm_loss(
                    backbone=backbone,
                    lm_head=lm_head,
                    input_ids=inp,
                    attention_mask=mask,
                    labels=lbl,
                    sample_weights=sw,
                    weight_norm=args.weight_norm,
                    token_weights=tw,
                    use_shared_prefix=bool(args.shared_prefix),
                    min_prefix_len=128,
                    drop_right_pad_mask=bool(args.drop_right_pad_mask or args.shared_prefix),
                )
            else:
                loss, n_valid = compute_completion_only_lm_loss(
                    backbone=backbone,
                    lm_head=lm_head,
                    input_ids=inp,
                    attention_mask=mask,
                    labels=lbl,
                    sample_weights=sw,
                    weight_norm=args.weight_norm,
                    token_weights=tw,
                )
            if n_valid > 0:
                scaled_loss = loss / float(args.grad_accum)
                scaled_loss.backward()
                accum_loss += float(loss.item()) / float(args.grad_accum)
                total_comp_toks += n_valid
                del scaled_loss

            if (
                float(args.stock_kl_weight) > 0.0
                and stock_kl_anchors
                and int(args.stock_kl_every) > 0
                and (micro_step_total % int(args.stock_kl_every) == 0)
            ):
                a_idx = (micro_step_total // int(args.stock_kl_every)) % len(stock_kl_anchors)
                kl = compute_stock_kl_loss(backbone, lm_head, stock_kl_anchors[a_idx], device)
                ((float(args.stock_kl_weight) * kl) / float(args.grad_accum)).backward()
                accum_kl += float(kl.detach().item())
                accum_kl_n += 1
                del kl

            total_turns_seen += len(batch_items)
            micro_in_accum += 1
            micro_step_total += 1
            del inp, mask, lbl, sw, tw, loss

            if micro_in_accum >= int(args.grad_accum):
                _run_optimizer_step()
                if _STOP_REQUESTED or wall_budget_hit:
                    break

    if micro_in_accum > 0:
        # Rescale accumulated grads if trailing partial accumulation window
        scale_fix = float(args.grad_accum) / float(micro_in_accum)
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.mul_(scale_fix)
        accum_loss *= scale_fix
        _run_optimizer_step()

    final_name = f"lora_sigterm_step{opt_step}" if _STOP_REQUESTED else "final_lora"
    final_dir = out_dir / final_name
    train_sec = time.perf_counter() - t_train
    peak_alloc_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
    peak_res_gb = (torch.cuda.max_memory_reserved() / 1e9) if device == "cuda" else 0.0

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    summary = {
        "status": "interrupted_sigterm" if _STOP_REQUESTED else "completed",
        "incremental_only": incremental_only,
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "init_adapter_mode": resolved_init_mode,
        "init_wsp_delta": str(args.init_wsp_delta) if args.init_wsp_delta else None,
        "config": vars(args),
        "fla_status": fla_status,
        "target_modules": target_modules,
        "target_layers": target_layers,
        "wsp_delta_init": wsp_delta_summary,
        "lora_null_report": (
            {k: v for k, v in lora_null_report.items() if k != "per_module"} if lora_null_report else None
        ),
        "unfrozen_dt_bias_count": len(unfrozen_dt_bias),
        "restored_dt_bias_count": len(restored_dt_bias_state) if restored_dt_bias_state else 0,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "num_examples": len(examples),
        "total_turns_seen": total_turns_seen,
        "total_comp_tokens": total_comp_toks,
        "opt_steps": opt_step,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "train_sec": round(train_sec, 2),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "turns_per_min": round(60.0 * total_turns_seen / max(1e-6, train_sec), 2),
        "opt_steps_per_min": round(60.0 * opt_step / max(1e-6, train_sec), 2),
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_res_gb, 3),
        "final_checkpoint": str(final_dir),
        "final_composed_delta": None,
        "intermediate_checkpoints": saved_ckpts,
        "loss_history": loss_history,
    }
    save_checkpoint_bundle(
        model,
        tokenizer,
        final_dir,
        meta=summary,
        unfrozen_dt_bias_names=unfrozen_dt_bias,
        restored_dt_bias_state=restored_dt_bias_state,
        mirror_dt_bias_dir=out_dir,
    )
    if incremental_only or bool(args.always_export_delta):
        composed_path = export_standalone_composed_delta(
            final_dir,
            out_dir / "final_composed_delta.pt",
            init_adapter_merged=args.init_adapter if init_adapter_merged else None,
            init_wsp_delta=args.init_wsp_delta,
            metadata={
                "source": "train_lora_local",
                "incremental_only": True,
                "init_adapter": str(args.init_adapter) if args.init_adapter else None,
                "init_adapter_mode": resolved_init_mode,
                "init_wsp_delta": str(args.init_wsp_delta) if args.init_wsp_delta else None,
                "final_adapter_dir": str(final_dir),
            },
            dtype=torch.bfloat16,
        )
        summary["final_composed_delta"] = str(composed_path)
        (final_dir / "train_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[train_lora_local] Exported standalone composed delta -> {composed_path}",
            flush=True,
        )
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    free_cuda()
    print(
        f"[train_lora_local] DONE ({summary['status']}) -> {final_dir} | steps={opt_step} | "
        f"turns/min={summary['turns_per_min']} | peak_vram={peak_alloc_gb:.2f} GB ({train_sec:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

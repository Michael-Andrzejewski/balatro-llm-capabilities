"""Rung-2 Token-Mixer-Only SFT Trainer + Diverse 80-Sentence Stock-KL Anchor + 0-SGD LOO Pruning.

Architecture & Guardrails:
  - Standalone `Qwen/Qwen3.5-2B` (`BF16`, `use_kernels=False`).
  - Token-mixer-only LoRA (`full_attn_plus_gdn`: 78 matrices = 6 FullAttn `q/k/v/o_proj` +
    18 GDN `in_proj_qkv/z/out_proj`, **ZERO MLP weights touched** so world knowledge stays clean
    and all 24 SwiGLU MLPs remain open for 0-SGD Joint-`K_0` surgical rule overrides!).
  - Diverse Stock-KL anchor on ALL 80 `ENG_FIT_SENTENCES` (prose + math + code + SQL + JSON,
    verified 0 overlap with `ENG_DEV_KL_SENTENCES` and `english_gate_64.json`) cached as lean
    `[T, 2048]` BF16 hidden states (~10 MB CPU RAM, zero 2.4 GB logprob bloat!).
  - Completion-only sliced `lm_head` CE loss + gradient checkpointing -> `< 5.5 GiB` VRAM.
  - Strict `<= 50%` host resource cap (`OMP_NUM_THREADS=2`, `BelowNormal`, `vram_fraction=0.72`,
    `duty_sleep_ratio=1.25` breather after every micro-step).
  - Strictly quarantined selection: selects best epoch & optional 0-SGD layer pruning ONLY on
    `dev_diag_120.jsonl` + `DevKLProxy16` (NEVER touches `cold_diag_400` or `english_gate_64`!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import signal
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from src.ladder.eval_rung2 import _format_chat_prompt, evaluate_offline_suite
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    get_target_module_names,
    throttle_gpu,
)
from src.mechinterp_blind_gym.wsp_common import (
    WeightStash,
    extract_lora_factors,
    load_jsonl,
)
from src.mechinterp_blind_gym.wsp_stage2_merge_1a1b import (
    ENG_DEV_KL_SENTENCES,
    ENG_FIT_SENTENCES,
    DevKLProxy16,
)

# Neutral chat-template anchors (strictly disjoint from CHAT_SANITY_PROMPTS in eval_rung2.py!)
# Prevents Balatro `<tool_call>` / `R:` bleed onto ordinary conversational user prompts.
CHAT_ANCHOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("What causes ocean tides on Earth?", "Ocean tides are caused primarily by the gravitational pull of the Moon and the Sun on Earth's oceans as the planet rotates."),
    ("Explain recursion in one short paragraph.", "Recursion is a programming technique where a function solves a problem by calling itself on smaller subproblems until it reaches a base case."),
    ("How many minutes are in 3.5 hours?", "There are 60 minutes in an hour, so 3.5 hours equals 210 minutes."),
    ("What is the difference between HTTP GET and POST?", "GET requests retrieve data and pass parameters in the URL, while POST requests send data in the request body to create or update resources."),
    ("Name three planets in the outer solar system.", "Jupiter, Saturn, and Neptune are three planets in the outer solar system."),
    ("Write a brief haiku about autumn leaves.", "Crisp wind shakes the branch,\nGold and crimson drift below,\nQuiet earth grows cold."),
)


def _get_backbone_and_head(model: Any) -> tuple[Any, Any]:
    """Return `(inner_backbone, lm_head)` cleanly for both raw AutoModel and PeftModel."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
    else:
        inner = model
    return inner.model, inner.lm_head


@torch.no_grad()
def cache_stock_hidden_anchors(
    stock_model: Any,
    tok: Any,
    device: str,
    *,
    duty_sleep_ratio: float = 1.25,
) -> list[dict[str, Any]]:
    """Cache stock `[T-1, 2048]` BF16 hidden states on CPU (~10 MB total!) for all 80 diverse
    `ENG_FIT_SENTENCES` + 6 neutral chat-template replies."""
    stock_model.eval()
    backbone, _ = _get_backbone_and_head(stock_model)
    anchors: list[dict[str, Any]] = []

    for sent in ENG_FIT_SENTENCES:
        enc = tok(sent, return_tensors="pt")
        ids = enc["input_ids"]
        if ids.shape[1] < 4:
            continue
        tg0 = time.perf_counter()
        out = backbone(input_ids=ids.to(device), use_cache=False, return_dict=True)
        h_cpu = out.last_hidden_state[0, :-1, :].detach().to(device="cpu", dtype=torch.bfloat16)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.01)
        anchors.append({"ids_cpu": ids, "start_idx": 0, "h_stock_cpu": h_cpu, "kind": "eng_fit"})

    eos_str = tok.eos_token or "<|im_end|>"
    for user_q, reply in CHAT_ANCHOR_PAIRS:
        p_txt = _format_chat_prompt(tok, "You are a helpful assistant.", user_q)
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        c_ids = tok(reply + eos_str, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        start_idx = max(0, len(p_ids) - 1)
        tg0 = time.perf_counter()
        out = backbone(input_ids=ids.to(device), use_cache=False, return_dict=True)
        h_cpu = out.last_hidden_state[0, start_idx:-1, :].detach().to(device="cpu", dtype=torch.bfloat16)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.01)
        anchors.append({"ids_cpu": ids, "start_idx": start_idx, "h_stock_cpu": h_cpu, "kind": "chat_anchor"})

    return anchors


def completion_only_ce_loss(model: Any, full_ids_gpu: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """VRAM-safe completion-only CE loss: slices hidden states BEFORE `lm_head` (`< 5.5 GiB` VRAM)."""
    backbone, lm_head = _get_backbone_and_head(model)
    out = backbone(input_ids=full_ids_gpu, use_cache=False, return_dict=True)
    h_comp = out.last_hidden_state[0, prompt_len - 1 : -1, :]  # [L_comp, 2048]
    targets = full_ids_gpu[0, prompt_len:]  # [L_comp]
    logits = lm_head(h_comp).float()  # [L_comp, 248320]
    return F.cross_entropy(logits, targets, reduction="mean")


def true_stock_kl_loss(model: Any, anchor: dict[str, Any], device: str) -> torch.Tensor:
    """Exact full-248k-vocab FP32 `KL(p_stock || p_edit)` computed from lean cached `h_stock_cpu`."""
    backbone, lm_head = _get_backbone_and_head(model)
    ids_gpu = anchor["ids_cpu"].to(device)
    s_idx = int(anchor["start_idx"])
    out = backbone(input_ids=ids_gpu, use_cache=False, return_dict=True)
    h_edit = out.last_hidden_state[0, s_idx:-1, :]  # [T_slice, 2048]
    logits_edit = lm_head(h_edit).float()
    lp_edit = F.log_softmax(logits_edit, dim=-1)

    with torch.no_grad():
        h_stock = anchor["h_stock_cpu"].to(device=device, dtype=h_edit.dtype)
        lp_stock = F.log_softmax(lm_head(h_stock).float(), dim=-1)

    # Chunk along token dim if long to avoid VRAM spikes
    t_len = lp_edit.shape[0]
    if t_len <= 96:
        kl = F.kl_div(lp_edit, lp_stock, log_target=True, reduction="batchmean")
    else:
        tot = torch.tensor(0.0, device=device, dtype=torch.float32)
        for st in range(0, t_len, 64):
            en = min(t_len, st + 64)
            tot = tot + F.kl_div(lp_edit[st:en], lp_stock[st:en], log_target=True, reduction="sum")
        kl = tot / float(t_len)
    return kl


@torch.no_grad()
def compute_dev_loo_layer_nll(
    model: Any,
    tok: Any,
    dev_rows: list[dict[str, Any]],
    factors: dict[str, dict[str, Any]],
    stash: WeightStash,
    device: str,
    *,
    n_subset: int = 60,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """0-SGD Leave-One-Layer-Out teacher-forced completion NLL on `dev_diag_120` (for causal pruning!)."""
    model.eval()
    eos_str = tok.eos_token or "<|im_end|>"
    # Stratify evenly across ALL 4 dev buckets (never slice unshuffled dev_rows[:60]!)
    by_b: dict[str, list[dict[str, Any]]] = {}
    for r in dev_rows:
        by_b.setdefault(r["bucket"], []).append(r)
    per_b = max(1, n_subset // max(1, len(by_b)))
    sub_rows: list[dict[str, Any]] = []
    for bk in sorted(by_b.keys()):
        sub_rows.extend(by_b[bk][:per_b])
    print(f"  [loo] Stratified subset n={len(sub_rows)} buckets={ {k: min(len(v), per_b) for k, v in sorted(by_b.items())} }", flush=True)
    enc_pairs: list[tuple[torch.Tensor, int]] = []
    for r in sub_rows:
        p_txt = _format_chat_prompt(tok, r["system"], r["prompt"])
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        c_ids = tok(r["target"] + eos_str, add_special_tokens=False)["input_ids"]
        enc_pairs.append((torch.tensor([p_ids + c_ids], dtype=torch.long), len(p_ids)))

    full_deltas = {name: (info["scale"] * (info["B"] @ info["A"])) for name, info in factors.items()}

    def _eval_nll(drop_layer: int | None) -> float:
        d_use = {
            name: dW
            for name, dW in full_deltas.items()
            if drop_layer is None or factors[name]["layer"] != drop_layer
        }
        stash.apply_deltas_from_base(d_use)
        tot_nll = 0.0
        tot_toks = 0
        backbone, lm_head = _get_backbone_and_head(model)
        for full_ids, p_len in enc_pairs:
            ids_gpu = full_ids.to(device)
            tg0 = time.perf_counter()
            out = backbone(input_ids=ids_gpu, use_cache=False, return_dict=True)
            h_comp = out.last_hidden_state[0, p_len - 1 : -1, :]
            logits = lm_head(h_comp).float()
            nll = float(F.cross_entropy(logits, ids_gpu[0, p_len:], reduction="sum").item())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.01)
            tot_nll += nll
            tot_toks += int(ids_gpu.shape[1] - p_len)
        return tot_nll / max(1, tot_toks)

    base_nll = _eval_nll(None)
    present_layers = sorted({info["layer"] for info in factors.values() if info["layer"] >= 0})
    layer_deltas: dict[int, float] = {}
    for l_idx in present_layers:
        nll_drop = _eval_nll(l_idx)
        layer_deltas[l_idx] = round(nll_drop - base_nll, 6)
        print(f"  [loo] drop L{l_idx:02d}: nll={nll_drop:.6f} delta={nll_drop - base_nll:+.6f}", flush=True)

    # Restore full deltas
    stash.apply_deltas_from_base(full_deltas)
    asc_layers = sorted(present_layers, key=lambda l: layer_deltas[l])
    return {
        "base_dev_nll": round(base_nll, 6),
        "layer_nll_delta": {str(k): v for k, v in layer_deltas.items()},
        "causal_order_asc": asc_layers,
    }


def save_pruned_peft(src_dir: Path, dst_dir: Path, prune_layers: set[int]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "adapter_config.json").write_text(
        (src_dir / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    sd = load_file(str(src_dir / "adapter_model.safetensors"), device="cpu")
    out_sd = {}
    for k, v in sd.items():
        m = re.search(r"layers\.(\d+)\.", k)
        if m and int(m.group(1)) in prune_layers:
            out_sd[k] = torch.zeros_like(v)
        else:
            out_sd[k] = v
    save_file(out_sd, str(dst_dir / "adapter_model.safetensors"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="rung2_tm_v1")
    ap.add_argument("--train-path", default="data/ladder/rung2/train_2400.jsonl")
    ap.add_argument("--dev-path", default="data/ladder/rung2/dev_diag_120.jsonl")
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--kl-every", type=int, default=2)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--vram-fraction", type=float, default=0.72)
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    ap.add_argument("--eval-bs", type=int, default=4)
    ap.add_argument("--run-loo-prune", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smoke-test", action="store_true", help="Fast 16-example 1-epoch + 1-batch dev + LOO smoke test")
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    args = ap.parse_args()

    t0 = time.perf_counter()
    apply_low_resource_limits(vram_fraction=args.vram_fraction)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt_dir = Path("checkpoints/ladder") / args.run_name
    out_dir = Path("results/ladder") / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.train_path)
    dev_rows = load_jsonl(args.dev_path)
    if args.smoke_test:
        train_rows = train_rows[:16]
        # Keep 1 row from each of the 4 buckets for smoke dev + LOO check
        by_b_sm: dict[str, list[dict[str, Any]]] = {}
        for r in dev_rows:
            by_b_sm.setdefault(r["bucket"], []).append(r)
        dev_rows = [by_b_sm[k][0] for k in sorted(by_b_sm.keys())]
        args.epochs = 1
        print("[train_rung2] SMOKE TEST MODE: 16 train rows, 4 stratified dev rows, 1 epoch", flush=True)
    print(
        f"[train_rung2] run={args.run_name} train={len(train_rows)} dev={len(dev_rows)} "
        f"epochs={args.epochs} r={args.lora_r} alpha={args.lora_alpha} lr={args.lr} "
        f"kl_every={args.kl_every} kl_weight={args.kl_weight}",
        flush=True,
    )

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    base_model.config.use_cache = False

    # 1. Cache lean stock hidden anchors on ALL 80 ENG_FIT_SENTENCES + 6 chat anchors (~10 MB CPU RAM!)
    anchors = cache_stock_hidden_anchors(base_model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
    print(f"[train_rung2] Cached {len(anchors)} lean stock-KL hidden anchors on CPU", flush=True)

    # 2. Cache DevKLProxy16 (strictly dev-only 16-sentence KL proxy, 0 overlap with Gate 64!)
    dev_kl_proxy = DevKLProxy16(base_model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)

    # 3. Attach Token-Mixer-Only LoRA (`full_attn_plus_gdn` = 78 matrices, ZERO MLP weights!)
    if args.init_adapter:
        print(f"[train_rung2] Resuming from adapter {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        target_modules = get_target_module_names(base_model, "full_attn_plus_gdn")
        print(f"[train_rung2] Targeted {len(target_modules)} token-mixer modules (ZERO MLPs)", flush=True)
        lora_cfg = LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=0.0,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)

    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[train_rung2] Trainable: {trainable_p:,} / {total_p:,} ({100.0*trainable_p/total_p:.4f}%)", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Pre-tokenize training pairs on CPU
    eos_str = tok.eos_token or "<|im_end|>"
    encoded_train: list[tuple[torch.Tensor, int]] = []
    max_seq_len = 0
    for r in train_rows:
        p_txt = _format_chat_prompt(tok, r["system"], r["prompt"])
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        c_ids = tok(r["target"] + eos_str, add_special_tokens=False)["input_ids"]
        full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        max_seq_len = max(max_seq_len, int(full_ids.shape[1]))
        encoded_train.append((full_ids, len(p_ids)))
    print(f"[train_rung2] Pre-tokenized {len(encoded_train)} rows (max_seq_len={max_seq_len})", flush=True)

    total_opt_steps = max(1, math.ceil((len(encoded_train) * int(args.epochs)) / int(args.grad_accum)))
    warmup_steps = max(5, int(0.08 * total_opt_steps))
    gdn_params = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." in n]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." not in n]
    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": float(args.lr)})
    if gdn_params:
        param_groups.append({"params": gdn_params, "lr": 0.5 * float(args.lr)})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01, betas=(0.9, 0.95))

    def _lr_scale(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_scale)

    # Graceful SIGTERM checkpoint saver
    stop_flag = {"requested": False}

    def _on_term(_sig: int, _frm: Any) -> None:
        stop_flag["requested"] = True

    try:
        signal.signal(signal.SIGTERM, _on_term)
    except Exception:
        pass

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    micro_step = 0
    rng = random.Random(args.seed)
    t_tr = time.perf_counter()
    epoch_logs: list[dict[str, Any]] = []
    saved_ckpts: list[tuple[str, Path]] = []

    for ep in range(1, int(args.epochs) + 1):
        order = list(range(len(encoded_train)))
        rng.shuffle(order)
        ep_ce_sum = 0.0
        ep_kl_sum = 0.0
        ep_kl_cnt = 0
        ep_cnt = 0

        for idx_pos, item_idx in enumerate(order):
            if stop_flag["requested"]:
                break
            full_ids, p_len = encoded_train[item_idx]
            ids_gpu = full_ids.to(device)
            tg0 = time.perf_counter()
            ce_loss = completion_only_ce_loss(model, ids_gpu, p_len)
            (ce_loss / float(args.grad_accum)).backward()

            if args.kl_every > 0 and anchors and (micro_step % int(args.kl_every) == 0):
                a_idx = (micro_step // int(args.kl_every)) % len(anchors)
                kl_loss = true_stock_kl_loss(model, anchors[a_idx], device)
                ((float(args.kl_weight) * kl_loss) / float(args.grad_accum)).backward()
                ep_kl_sum += float(kl_loss.detach().item())
                ep_kl_cnt += 1
                del kl_loss

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tg1 = time.perf_counter()

            ep_ce_sum += float(ce_loss.detach().item())
            ep_cnt += 1
            micro_step += 1

            is_boundary = (micro_step % int(args.grad_accum) == 0) or (idx_pos == len(order) - 1)
            if is_boundary:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            del ids_gpu, ce_loss
            throttle_gpu(tg1 - tg0, ratio=args.duty_sleep_ratio, min_sleep=0.04)

            if (idx_pos + 1) % 300 == 0 or (idx_pos + 1) == len(order):
                peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                avg_kl = ep_kl_sum / max(1, ep_kl_cnt)
                print(
                    f"  [ep {ep}/{args.epochs}] {idx_pos+1}/{len(order)} | step={opt_step}/{total_opt_steps} | "
                    f"ce={ep_ce_sum/ep_cnt:.4f} | kl={avg_kl:.5f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"elapsed={time.perf_counter()-t_tr:.1f}s | peak_vram={peak_mb:.0f} MiB",
                    flush=True,
                )

        ep_dir = ckpt_dir / f"epoch_{ep}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ep_dir)
        saved_ckpts.append((f"epoch_{ep}", ep_dir))
        epoch_logs.append({
            "epoch": ep,
            "avg_ce": round(ep_ce_sum / max(1, ep_cnt), 5),
            "avg_anchor_kl": round(ep_kl_sum / max(1, ep_kl_cnt), 6),
            "opt_step": opt_step,
            "elapsed_sec": round(time.perf_counter() - t_tr, 1),
        })
        if stop_flag["requested"]:
            break

    final_dir = ckpt_dir / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    train_sec = time.perf_counter() - t_tr
    print(f"[train_rung2] Training finished in {train_sec/60.0:.2f} min -> {final_dir}", flush=True)

    # Free PEFT/optimizer & reload clean base model for fast FP32->BF16 merged DEV selection + 0-SGD LOO pruning!
    del optimizer, scheduler, model, base_model, anchors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    eval_model.eval()

    dev_selection: dict[str, Any] = {}
    best_ep_name = saved_ckpts[-1][0]
    best_ep_dir = saved_ckpts[-1][1]
    best_dev_score = -1.0

    # Collect union of modified param names from final_dir for WeightStash
    final_factors = extract_lora_factors(final_dir)
    stash = WeightStash(eval_model, list(final_factors.keys()))

    for name, cdir in saved_ckpts:
        fac = extract_lora_factors(cdir)
        deltas = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in fac.items()}
        stash.apply_deltas_from_base(deltas)
        dev_kl_val = float(dev_kl_proxy.eval_kl(eval_model))
        dev_sum, _ = evaluate_offline_suite(
            eval_model, tok, dev_rows, device, batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio
        )
        # Composite dev score with explicit devKL16 feasibility penalty (keeps Gate-64 KL < 0.006!)
        comp = (
            0.25 * dev_sum["all13_varN_opt_score_rate"]
            + 0.25 * dev_sum["contextual_all_aligned_rate"]
            + 0.25 * dev_sum["boss_zero_blunder_rate"]
            + 0.25 * dev_sum["pvd_aligned_rate"]
        )
        if dev_sum["legal_rate"] < 0.99:
            comp -= 0.20
        if dev_kl_val > 0.009:
            comp -= 0.15
        dev_selection[name] = {
            "dev_kl_proxy16": round(dev_kl_val, 6),
            "dev_diag_120": dev_sum,
            "composite_score": round(comp, 4),
        }
        print(
            f"[train_rung2] DEV {name}: comp={comp:.4f} legal={dev_sum['legal_rate']:.4f} "
            f"a13={dev_sum['all13_varN_opt_score_rate']:.4f} ctx={dev_sum['contextual_all_aligned_rate']:.4f} "
            f"boss={dev_sum['boss_zero_blunder_rate']:.4f} pvd={dev_sum['pvd_aligned_rate']:.4f} "
            f"devKL16={dev_kl_val:.5f}",
            flush=True,
        )
        if comp > best_dev_score:
            best_dev_score = comp
            best_ep_name = name
            best_ep_dir = cdir

    loo_report: dict[str, Any] = {}
    pruned_selection: dict[str, Any] = {}
    winning_ckpt_dir = best_ep_dir
    winning_label = best_ep_name

    if args.run_loo_prune:
        print(f"[train_rung2] Running 0-SGD LOO NLL causal pruning screen on {best_ep_name}...", flush=True)
        best_fac = extract_lora_factors(best_ep_dir)
        loo_n = 4 if args.smoke_test else 60
        loo_report = compute_dev_loo_layer_nll(
            eval_model, tok, dev_rows, best_fac, stash, device, n_subset=loo_n, duty_sleep_ratio=args.duty_sleep_ratio
        )
        asc = loo_report["causal_order_asc"]
        full_d = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in best_fac.items()}
        best_unpruned_comp = dev_selection[best_ep_name]["composite_score"]
        best_win_comp = best_unpruned_comp
        best_win_kl = float(dev_selection[best_ep_name]["dev_kl_proxy16"])

        for k_drop in (2, 4):
            drop_set = set(asc[:k_drop])
            d_pruned = {k: dW for k, dW in full_d.items() if best_fac[k]["layer"] not in drop_set}
            stash.apply_deltas_from_base(d_pruned)
            dkl_val = float(dev_kl_proxy.eval_kl(eval_model))
            dsum, _ = evaluate_offline_suite(
                eval_model, tok, dev_rows, device, batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio
            )
            comp = (
                0.25 * dsum["all13_varN_opt_score_rate"]
                + 0.25 * dsum["contextual_all_aligned_rate"]
                + 0.25 * dsum["boss_zero_blunder_rate"]
                + 0.25 * dsum["pvd_aligned_rate"]
            )
            if dsum["legal_rate"] < 0.99:
                comp -= 0.20
            if dkl_val > 0.009:
                comp -= 0.15
            lbl = f"{best_ep_name}_causal_drop{k_drop}"
            pruned_selection[lbl] = {
                "dropped_layers": sorted(drop_set),
                "dev_kl_proxy16": round(dkl_val, 6),
                "dev_diag_120": dsum,
                "composite_score": round(comp, 4),
            }
            print(
                f"[train_rung2] DEV {lbl} drop={sorted(drop_set)}: comp={comp:.4f} legal={dsum['legal_rate']:.4f} "
                f"devKL16={dkl_val:.5f}",
                flush=True,
            )
            # Adopt pruned model ONLY if it stays within 0.005 of unpruned AND beats the CURRENT winner!
            if (
                comp >= best_unpruned_comp - 0.005
                and dkl_val < best_win_kl
                and comp >= best_win_comp - 0.003
            ):
                p_dir = ckpt_dir / lbl
                save_pruned_peft(best_ep_dir, p_dir, drop_set)
                winning_ckpt_dir = p_dir
                winning_label = lbl
                best_win_comp = comp
                best_win_kl = dkl_val

    summary = {
        "run_name": args.run_name,
        "config": vars(args),
        "train_sec": round(train_sec, 1),
        "total_sec": round(time.perf_counter() - t0, 1),
        "epoch_logs": epoch_logs,
        "dev_selection": dev_selection,
        "loo_report": loo_report,
        "pruned_selection": pruned_selection,
        "selected_for_cold": {"label": winning_label, "ckpt_dir": str(winning_ckpt_dir)},
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_rung2] DONE in {(time.perf_counter()-t0)/60.0:.2f} min! Selected: {winning_label} ({winning_ckpt_dir})", flush=True)

    del eval_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

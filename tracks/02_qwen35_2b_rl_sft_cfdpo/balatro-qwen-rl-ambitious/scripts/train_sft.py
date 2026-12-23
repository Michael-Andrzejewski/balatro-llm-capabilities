"""BF16 LoRA Short-CoT SFT warmup for Qwen3.5-2B on Balatro traces (8 GB VRAM safe)."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import shutil
import signal
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.balatro_text import SYSTEM_PROMPT


def build_example_tensors(
    tokenizer: Any,
    state: str,
    completion: str,
    max_len: int = 1024,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt + assistant Short-CoT completion, masking prompt labels to -100."""
    # Note: we use enable_thinking=False so the assistant turn starts cleanly and
    # our completion explicitly provides <think>\n...\n</think>\n<tool_call>...</tool_call>.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": state},
    ]
    try:
        prompt_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    comp_ids = tokenizer.encode(completion, add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if eos is not None and (not comp_ids or comp_ids[-1] != eos):
        comp_ids = comp_ids + [eos]

    full_ids = (prompt_ids + comp_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + comp_ids)[:max_len]
    return full_ids, labels


def train_sft(args: argparse.Namespace) -> None:
    data_path = Path(args.data)
    if data_path.suffix == ".gz":
        with gzip.open(data_path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(args.seed)
    if args.strip_swap_joker:
        before = len(rows)
        rows = [r for r in rows if '"swap_joker"' not in r.get("completion", "")]
        print(f"[SFT] Stripped swap_joker from primary: {before} -> {len(rows)} rows", flush=True)
    if args.max_samples > 0 and len(rows) > args.max_samples:
        rng.shuffle(rows)
        rows = rows[: args.max_samples]
        print(f"[SFT] Subsampled primary to {len(rows)} rows", flush=True)
    if args.extra_data:
        epath = Path(args.extra_data)
        if epath.suffix == ".gz":
            with gzip.open(epath, "rt", encoding="utf-8") as f:
                erows = [json.loads(line) for line in f if line.strip()]
        else:
            erows = [json.loads(line) for line in epath.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.strip_swap_joker:
            erows = [r for r in erows if '"swap_joker"' not in r.get("completion", "")]
        rng.shuffle(erows)
        if args.extra_sample > 0:
            erows = erows[: args.extra_sample]
        print(f"[SFT] Mixed {len(erows)} replay rows from {epath.name} with {len(rows)} primary rows.", flush=True)
        rows.extend(erows)
    rng.shuffle(rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"[SFT] Loading {args.model_id} on {device} ({dtype}) | {len(rows)} examples...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    phase_w_map = {"shop": 1.5, "pack_opening": 1.3, "blind_select": 1.2, "selecting_hand": 1.0} if args.phase_weights else {}
    encoded = [
        (*build_example_tensors(tokenizer, r["state"], r["completion"], max_len=args.max_len), float(phase_w_map.get(r.get("phase", ""), 1.0)))
        for r in rows
    ]
    avg_len = sum(len(x[0]) for x in encoded) / max(1, len(encoded))
    avg_comp = sum(sum(1 for t in x[1] if t != -100) for x in encoded) / max(1, len(encoded))
    print(f"[SFT] Avg total tokens={avg_len:.1f} | Avg completion tokens={avg_comp:.1f}", flush=True)

    if args.use_liger:
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
            apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
            print("[SFT] Applied liger-kernel (RMSNorm/RoPE/SwiGLU) to Qwen3.5!", flush=True)
        except Exception as e:
            print(f"[SFT] liger-kernel skipped ({e}); continuing with standard kernels.", flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=dtype,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)

    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    if args.include_gdn:
        # Unlock all 18 GatedDeltaNet linear-attention layers safely (keep 16-dim a/b decay gates frozen)
        target_modules.extend(["in_proj_qkv", "in_proj_z", "out_proj"])

    if args.init_lora:
        print(f"[SFT] Resuming trainable LoRA from {args.init_lora}...", flush=True)
        model = PeftModel.from_pretrained(base, args.init_lora, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(base, lora_cfg)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    bs = max(1, args.batch_size)
    steps_per_ep = max(1, (len(encoded) + bs - 1) // bs)
    total_updates = max(1, (steps_per_ep * args.epochs) // args.grad_accum)
    gdn_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "linear_attn." in n:
            gdn_params.append(p)
        else:
            other_params.append(p)
    param_groups = [{"params": other_params, "lr": args.lr}]
    if gdn_params:
        param_groups.append({"params": gdn_params, "lr": args.lr * args.gdn_lr_mult})
        print(f"[SFT] GDN linear_attn params: {sum(p.numel() for p in gdn_params):,} (lr_mult={args.gdn_lr_mult})", flush=True)
    try:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            fused=(device == "cuda"),
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            betas=(0.9, 0.99),
            weight_decay=0.01,
        )

    def lr_lambda(step: int) -> float:
        warmup = max(1, int(0.08 * total_updates))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_updates - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    upd = 0
    accum_loss = 0.0
    micro = 0
    stop_requested = False

    def _handle_sigterm(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print("\n[SFT] SIGTERM received — will save LoRA checkpoint cleanly after current update!", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    # Access inner backbone + lm_head so we ONLY project valid completion tokens (~67/800) through 248k-vocab lm_head!
    causal_lm = model.base_model.model
    backbone = causal_lm.model
    lm_head = causal_lm.lm_head

    for ep in range(1, args.epochs + 1):
        rng.shuffle(encoded)
        # Length-bucketed mini-batches (reduces padding waste 30-40% with zero cross-sample GDN contamination)
        mega = bs * 32
        batches: list[list[tuple[list[int], list[int]]]] = []
        for mi in range(0, len(encoded), mega):
            chunk = sorted(encoded[mi : mi + mega], key=lambda x: len(x[0]))
            for bi in range(0, len(chunk), bs):
                batches.append(chunk[bi : bi + bs])
        rng.shuffle(batches)

        for batch_items in batches:
            max_l = max(len(x[0]) for x in batch_items)
            inp_rows, mask_rows, lbl_rows, w_rows = [], [], [], []
            for ids_l, labels_l, ex_w in batch_items:
                pad_n = max_l - len(ids_l)
                inp_rows.append(ids_l + [pad_id] * pad_n)
                mask_rows.append([1] * len(ids_l) + [0] * pad_n)
                lbl_rows.append(labels_l + [-100] * pad_n)
                w_rows.append(ex_w)
            inp = torch.tensor(inp_rows, dtype=torch.long, device=device)
            attn = torch.tensor(mask_rows, dtype=torch.long, device=device)
            lbl = torch.tensor(lbl_rows, dtype=torch.long, device=device)

            shift_lbl = lbl[:, 1:]
            valid_mask = shift_lbl != -100
            if not valid_mask.any():
                del inp, attn, lbl
                continue

            # Run backbone only, then slice completion hidden states BEFORE 248,320-vocab lm_head (12x smaller logits!)
            bb_out = backbone(input_ids=inp, attention_mask=attn, use_cache=False)
            shift_h = bb_out.last_hidden_state[:, :-1, :][valid_mask]
            shift_logits = lm_head(shift_h).float()
            shift_targets = shift_lbl[valid_mask]
            if args.phase_weights:
                tok_w = torch.tensor(w_rows, dtype=torch.float32, device=device).unsqueeze(1).expand_as(shift_lbl)[valid_mask]
                tok_ce = F.cross_entropy(shift_logits, shift_targets, reduction="none")
                ce_loss = (tok_ce * tok_w).sum() / tok_w.sum().clamp_min(1e-6)
            else:
                ce_loss = F.cross_entropy(shift_logits, shift_targets)
            (ce_loss / args.grad_accum).backward()
            accum_loss += float(ce_loss.item()) / args.grad_accum
            del bb_out, shift_h, shift_logits, shift_targets, ce_loss, inp, attn, lbl
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(other_params + gdn_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                upd += 1
                if upd % args.log_every == 0 or upd == total_updates:
                    vram = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
                    elapsed = time.perf_counter() - t0
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"ep {ep}/{args.epochs} | upd {upd:4d}/{total_updates} "
                        f"| loss={accum_loss:.4f} | lr={cur_lr:.2e} | vram={vram:.2f}G | t={elapsed:.1f}s",
                        flush=True,
                    )
                if args.save_every > 0 and upd % args.save_every == 0 and upd < total_updates:
                    mid_ckpt = out_dir / f"lora_upd{upd}"
                    model.save_pretrained(mid_ckpt)
                    tokenizer.save_pretrained(mid_ckpt)
                    print(f"[SFT] Saved intermediate LoRA checkpoint at upd {upd} -> {mid_ckpt}", flush=True)
                accum_loss = 0.0
                if stop_requested:
                    break
        if micro % args.grad_accum != 0 and not stop_requested:
            torch.nn.utils.clip_grad_norm_(other_params + gdn_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            upd += 1
            accum_loss = 0.0
            micro = 0
        # Save per-epoch checkpoint so we can compare ep1 vs ep2 on 50 val seeds!
        ep_ckpt = out_dir / f"lora_ep{ep}"
        model.save_pretrained(ep_ckpt)
        tokenizer.save_pretrained(ep_ckpt)
        print(f"[SFT] Saved epoch {ep} LoRA -> {ep_ckpt}", flush=True)
        if stop_requested:
            break

    ckpt = out_dir / "lora"
    model.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)
    if args.drive_sync_dir:
        dst = Path(args.drive_sync_dir) / out_dir.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ckpt, dst / "lora", dirs_exist_ok=True)
    print(f"[SFT] Done in {time.perf_counter() - t0:.1f}s -> saved LoRA to {ckpt.resolve()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/shortcot_sft_1500.jsonl")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--strip-swap-joker", action="store_true", default=False)
    ap.add_argument("--extra-data", type=str, default=None)
    ap.add_argument("--extra-sample", type=int, default=0)
    ap.add_argument("--init-lora", type=str, default=None)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out-dir", type=str, default="runs/qwen35_2b_shortcot_sft")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--phase-weights", action="store_true", default=True)
    ap.add_argument("--no-phase-weights", action="store_false", dest="phase_weights")
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--include-gdn", action="store_true", default=True)
    ap.add_argument("--no-gdn", action="store_false", dest="include_gdn")
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--use-liger", action="store_true", default=True)
    ap.add_argument("--no-liger", action="store_false", dest="use_liger")
    ap.add_argument("--no-grad-ckpt", action="store_true", default=False)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--log-every", type=int, default=15)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_sft(args)


if __name__ == "__main__":
    main()

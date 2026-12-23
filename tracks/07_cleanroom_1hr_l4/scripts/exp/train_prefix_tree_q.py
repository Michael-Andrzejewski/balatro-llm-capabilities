"""Trajectory B Trainer: 2-Level Exact Differentiable Prefix-Tree Listwise Soft-Q + HL-Gauss World-Model.

Trains bare stock `Qwen/Qwen3.5-2B` (or from an `--init-wsp-delta`) using flat-packed 2-level exact
prefix trees (`src/prefix_tree_q.py`):
  - Level 0 (Trunk): shared `SYSTEM_PROMPT` computed ONCE per batch (`B_states`)
  - Level 1 (Stems): B exact unpadded vanilla Balatro state observations -> feeds HL-Gauss `V(s)`
  - Level 2 (Leaves): K candidate action tails per state -> exact differentiable listwise Soft-Q KL,
    argmax SFT syntax anchor, and HL-Gauss exact game-physics heads (`log10(score)`, `clears_blind`)

Supports:
  - `--leaf-mode zero_cot | micro_tag` (compare Searchless Grandmaster vs compact ~10-tok commitment tag!)
  - `--aux-heads` (discarded at export -> 100% standalone vanilla `Qwen/Qwen3.5-2B`!)
  - `--optimizer adamw | lora_plus` + optional `--scaled-gd` (`r x r` Gram preconditioning for LoRA!)
  - `--stock-kl-weight 1.5` (88-anchor English preservation guardrail)
  - Exports standalone `final_composed_delta.pt` (+ `dt_bias_state.pt`) directly compatible with `eval_cleanroom.py`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_toolkit as wsp
from src.chat_utils import format_chat_prompt
from src.fast_qwen35_kernels import (
    apply_qwen35_fast_kernels,
    patch_fast_bf16_lora,
    set_selective_gradient_checkpointing,
)
from src.human_balatro_env import SYSTEM_PROMPT
from src.prefix_tree_q import PrefixTreeBatch, TreeAuxHeads, compute_prefix_tree_loss
from src.train_lora_local import (
    apply_unfreeze_dt_bias,
    cache_stock_kl_anchors,
    collect_effective_dt_bias_state,
    compute_stock_kl_loss,
    export_standalone_composed_delta,
    load_optional_dt_bias_state_dict,
    resolve_target_modules_and_layers,
)


def _apply_scaled_gd_precond(model: nn.Module, eps: float = 1e-4) -> None:
    """Apply exact `r x r` ScaledGD Gram preconditioning in-place to PEFT LoRA gradients!"""
    from peft.tuners.lora.layer import Linear as PeftLoraLinear

    for mod in model.modules():
        if not isinstance(mod, PeftLoraLinear):
            continue
        for ad in mod.active_adapters:
            if ad not in mod.lora_A or ad not in mod.lora_B:
                continue
            pA = mod.lora_A[ad].weight  # [r, in]
            pB = mod.lora_B[ad].weight  # [out, r]
            if pA.grad is None or pB.grad is None:
                continue
            r = pA.shape[0]
            eye = torch.eye(r, device=pA.device, dtype=torch.float32) * float(eps)
            with torch.no_grad():
                A = pA.data.float()
                B = pB.data.float()
                gA = pA.grad.float()
                gB = pB.grad.float()
                # gA_tilde = (B^T B + eps I)^(-1) gA
                gram_B = B.T @ B + eye
                pA.grad.copy_(torch.linalg.solve(gram_B, gA).to(pA.grad.dtype))
                # gB_tilde = gB (A A^T + eps I)^(-1)
                gram_A = A @ A.T + eye
                pB.grad.copy_(torch.linalg.solve(gram_A, gB.T).T.to(pB.grad.dtype))


def _tokenize_tree_dataset(
    jsonl_path: Path,
    tok: Any,
    leaf_mode: str,
    max_k: int,
    max_stem_len: int = 1150,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Tokenize multi-action states into `(trunk_ids, tokenized_states)` sharing exact SYSTEM_PROMPT trunk."""
    prefix_probe = format_chat_prompt(tok, SYSTEM_PROMPT, "ZZZ_SPLIT_HERE")
    trunk_str, suffix_template = prefix_probe.split("ZZZ_SPLIT_HERE", 1)
    trunk_ids = tok.encode(trunk_str, add_special_tokens=False)
    eos_id = int(tok.eos_token_id)

    states: list[dict[str, Any]] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            leaves = (rec.get("leaves") or [])[:max_k]
            if len(leaves) < 2:
                continue

            stem_str = str(rec["obs"]) + suffix_template
            s_ids = tok.encode(stem_str, add_special_tokens=False)
            if len(s_ids) > max_stem_len:
                s_ids = s_ids[-max_stem_len:]
            if len(s_ids) < 8:
                continue

            leaf_id_list: list[list[int]] = []
            probs: list[float] = []
            log_scores: list[float] = []
            score_masks: list[bool] = []
            clears: list[float] = []

            for lf in leaves:
                if leaf_mode == "zero_cot":
                    txt = str(lf["tool_call"]).strip()
                elif leaf_mode == "micro_tag":
                    txt = f"{lf['micro_tag']}\n{str(lf['tool_call']).strip()}"
                else:
                    raise ValueError(f"Unknown leaf_mode={leaf_mode}")
                c_ids = tok.encode(txt, add_special_tokens=False)
                if not c_ids or c_ids[-1] != eos_id:
                    c_ids = c_ids + [eos_id]
                leaf_id_list.append(c_ids)
                probs.append(float(lf["teacher_prob"]))
                ls = lf.get("log10_score")
                if ls is not None:
                    log_scores.append(float(ls))
                    score_masks.append(True)
                    clears.append(float(lf.get("clears_blind") or 0.0))
                else:
                    log_scores.append(0.0)
                    score_masks.append(False)
                    clears.append(0.0)

            states.append({
                "stem_ids": s_ids,
                "leaf_id_list": leaf_id_list,
                "probs": probs,
                "best_idx": int(rec.get("best_idx", 0)),
                "teacher_value": float(rec.get("teacher_value", 0.0)),
                "log_scores": log_scores,
                "score_masks": score_masks,
                "clears": clears,
                "phase": str(rec.get("phase") or ""),
            })
    return trunk_ids, states


def _collate_tree_batch(
    trunk_ids: list[int],
    items: list[dict[str, Any]],
    pad_id: int,
    device: str,
) -> PrefixTreeBatch:
    trunk_t = torch.tensor([trunk_ids], dtype=torch.long, device=device)
    stem_ts: list[torch.Tensor] = []
    leaf_ts: list[torch.Tensor] = []
    lbl_ts: list[torch.Tensor] = []
    prob_ts: list[torch.Tensor] = []
    best_idxs: list[int] = []
    vals: list[float] = []
    l_sc: list[torch.Tensor] = []
    l_sm: list[torch.Tensor] = []
    l_cl: list[torch.Tensor] = []

    for it in items:
        stem_ts.append(torch.tensor([it["stem_ids"]], dtype=torch.long, device=device))
        lids = it["leaf_id_list"]
        kb = len(lids)
        sb = max(len(x) for x in lids)
        lf_mat = torch.full((kb, sb), pad_id, dtype=torch.long, device=device)
        lb_mat = torch.full((kb, sb), -100, dtype=torch.long, device=device)
        for k, seq in enumerate(lids):
            n = len(seq)
            t_seq = torch.tensor(seq, dtype=torch.long, device=device)
            lf_mat[k, :n] = t_seq
            lb_mat[k, :n] = t_seq
        leaf_ts.append(lf_mat)
        lbl_ts.append(lb_mat)
        prob_ts.append(torch.tensor(it["probs"], dtype=torch.float32, device=device))
        best_idxs.append(int(it["best_idx"]))
        vals.append(float(it["teacher_value"]))
        l_sc.append(torch.tensor(it["log_scores"], dtype=torch.float32, device=device))
        l_sm.append(torch.tensor(it["score_masks"], dtype=torch.bool, device=device))
        l_cl.append(torch.tensor(it["clears"], dtype=torch.float32, device=device))

    return PrefixTreeBatch(
        trunk_ids=trunk_t,
        stem_ids=stem_ts,
        leaf_ids=leaf_ts,
        leaf_labels=lbl_ts,
        leaf_target_probs=prob_ts,
        best_leaf_idx=best_idxs,
        state_values=torch.tensor(vals, dtype=torch.float32, device=device),
        state_value_mask=torch.ones(len(items), dtype=torch.bool, device=device),
        leaf_log_scores=l_sc,
        leaf_score_masks=l_sm,
        leaf_clears=l_cl,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 2-Level Prefix-Tree Soft-Q + HL-Gauss World-Model LoRA")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-wsp-delta", type=str, default="")
    ap.add_argument("--train-jsonl", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--leaf-mode", type=str, default="micro_tag", choices=("zero_cot", "micro_tag"))
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--module-preset", type=str, default="all10")
    ap.add_argument("--layer-range", type=str, default="0..23")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--states-per-microbatch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-b-lr-mult", type=float, default=1.0, help="Set >1 (e.g. 4.0) for LoRA+!")
    ap.add_argument("--scaled-gd", action="store_true", help="Apply exact r x r ScaledGD preconditioning!")
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-sft", type=float, default=0.6)
    ap.add_argument("--w-value", type=float, default=0.25)
    ap.add_argument("--w-physics", type=float, default=0.35)
    ap.add_argument("--student-temp", type=float, default=1.0)
    ap.add_argument("--no-aux-heads", action="store_true")
    ap.add_argument("--unfreeze-dt-bias", action="store_true")
    ap.add_argument("--stock-kl-weight", type=float, default=1.5)
    ap.add_argument("--stock-kl-every", type=int, default=4)
    ap.add_argument("--grad-ckpt-layers", type=int, default=2)
    ap.add_argument("--max-wall-sec", type=float, default=900.0)
    ap.add_argument("--log-every", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    t0_all = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    k_rep = apply_qwen35_fast_kernels(use_liger=True, patch_fla_conv1d=True, patch_fla_rmsnorm_gated=True, use_fla_gate_in_kernel=True)
    print(f"[train_prefix_tree] Kernels: {k_rep}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    trunk_ids, states = _tokenize_tree_dataset(Path(args.train_jsonl), tok, args.leaf_mode, int(args.max_k))
    avg_k = sum(len(s["leaf_id_list"]) for s in states) / max(1, len(states))
    avg_stem = sum(len(s["stem_ids"]) for s in states) / max(1, len(states))
    avg_leaf = sum(len(lf) for s in states for lf in s["leaf_id_list"]) / max(1, sum(len(s["leaf_id_list"]) for s in states))
    print(f"[train_prefix_tree] Loaded {len(states)} states | trunk={len(trunk_ids)} tok | avg_stem={avg_stem:.1f} tok | "
          f"avg_K={avg_k:.2f} | avg_leaf={avg_leaf:.1f} tok | mode={args.leaf_mode}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=False
    )

    # Stock-KL English anchor bank (built on pure bare stock BEFORE baking init delta!)
    kl_anchors: list[dict[str, Any]] = []
    if float(args.stock_kl_weight) > 0.0:
        kl_anchors = cache_stock_kl_anchors(model, tok, device="cuda")
        print(f"[train_prefix_tree] Cached {len(kl_anchors)} Stock-KL anchors (w={args.stock_kl_weight}, every={args.stock_kl_every})", flush=True)

    init_delta_path = Path(args.init_wsp_delta) if args.init_wsp_delta else None
    if init_delta_path and init_delta_path.exists():
        load_optional_dt_bias_state_dict(model, init_delta_path)
        rel_n, _ = wsp.apply_deltas_compact_streaming(model, init_delta_path)
        print(f"[train_prefix_tree] Baked init delta ({len(rel_n)} tensors)", flush=True)

    target_modules, layers_to_transform = resolve_target_modules_and_layers(args.module_preset, args.layer_range)
    lcfg = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        target_modules=target_modules,
        layers_to_transform=layers_to_transform,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    patched = patch_fast_bf16_lora(model)
    print(f"[train_prefix_tree] Patched {patched} PEFT LoRA layers (r={args.lora_r}, layers={layers_to_transform[0]}..{layers_to_transform[-1]})", flush=True)

    if args.unfreeze_dt_bias:
        unfrozen_dt = apply_unfreeze_dt_bias(model, layers=layers_to_transform)
        print(f"[train_prefix_tree] Unfroze {len(unfrozen_dt)} GDN dt_bias tensors in FP32", flush=True)

    ckpt_info = set_selective_gradient_checkpointing(model, ckpt_layers=int(args.grad_ckpt_layers))
    print(f"[train_prefix_tree] Grad ckpt: {ckpt_info}", flush=True)

    causal_lm = wsp.unwrap_causal_lm(model)
    backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
    lm_head = causal_lm.lm_head
    d_model = int(causal_lm.config.hidden_size)

    aux_heads = None if args.no_aux_heads else TreeAuxHeads(d_model).to("cuda")

    # Build parameter groups (supporting LoRA+ lr_B = mult * lr_A and GDN 0.5x!)
    param_groups: list[dict[str, Any]] = []
    buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr_m = 1.0
        if "linear_attn." in name:
            lr_m *= float(args.gdn_lr_mult)
        if ".lora_B." in name:
            lr_m *= float(args.lora_b_lr_mult)
        wd = 0.0 if ("dt_bias" in name or "norm" in name) else 0.01
        buckets.setdefault((lr_m, wd), []).append(p)
    if aux_heads is not None:
        buckets.setdefault((3.0, 0.01), []).extend(list(aux_heads.parameters()))

    for (lr_m, wd), plist in buckets.items():
        param_groups.append({"params": plist, "lr": float(args.lr) * lr_m, "base_lr_mult": lr_m, "weight_decay": wd})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)

    bs = int(args.states_per_microbatch)
    ga = int(args.grad_accum)
    steps_per_ep = math.ceil(len(states) / (bs * ga))
    total_steps = max(1, steps_per_ep * int(args.epochs))
    warmup_steps = max(5, int(0.06 * total_steps))

    model.train()
    if aux_heads is not None:
        aux_heads.train()

    t_train0 = time.perf_counter()
    opt_step = 0
    micro_in_step = 0
    states_seen = 0
    leaves_seen = 0
    rng = random.Random(args.seed)
    opt.zero_grad(set_to_none=True)
    stopped_early = False

    acc_metrics = {"loss": 0.0, "loss_kl": 0.0, "loss_sft": 0.0, "top1_acc": 0.0, "loss_val": 0.0, "loss_phys_score": 0.0, "kl_eng": 0.0}
    acc_n = 0

    for ep in range(int(args.epochs)):
        order = list(range(len(states)))
        rng.shuffle(order)
        # Light length-bucketing within chunks of 64 for clean memory behavior
        bucketed: list[int] = []
        for i in range(0, len(order), 64):
            ch = order[i : i + 64]
            ch.sort(key=lambda idx: len(states[idx]["stem_ids"]))
            bucketed.extend(ch)

        for mb_start in range(0, len(bucketed), bs):
            if (time.perf_counter() - t_train0) >= float(args.max_wall_sec):
                stopped_early = True
                break
            idxs = bucketed[mb_start : mb_start + bs]
            batch = _collate_tree_batch(trunk_ids, [states[i] for i in idxs], int(tok.pad_token_id), "cuda")

            loss, m = compute_prefix_tree_loss(
                backbone,
                lm_head,
                batch,
                aux_heads=aux_heads,
                w_kl=float(args.w_kl),
                w_sft=float(args.w_sft),
                w_value=float(args.w_value),
                w_physics=float(args.w_physics),
                student_temp=float(args.student_temp),
            )
            (loss / ga).backward()

            states_seen += len(idxs)
            leaves_seen += int(m.get("n_leaves", 0))
            micro_in_step += 1
            for k in ("loss", "loss_kl", "loss_sft", "top1_acc", "loss_val", "loss_phys_score"):
                acc_metrics[k] += float(m.get(k, 0.0))
            acc_n += 1

            is_last_mb = (mb_start + bs >= len(bucketed)) and (ep == int(args.epochs) - 1)
            if micro_in_step >= ga or is_last_mb:
                # Stock-KL English guardrail every N opt steps
                kl_v = 0.0
                if kl_anchors and (opt_step % max(1, int(args.stock_kl_every)) == 0):
                    anc = kl_anchors[(opt_step // max(1, int(args.stock_kl_every))) % len(kl_anchors)]
                    kl_loss = compute_stock_kl_loss(backbone, lm_head, anc, device="cuda")
                    (float(args.stock_kl_weight) * kl_loss).backward()
                    kl_v = float(kl_loss.item())
                acc_metrics["kl_eng"] += kl_v

                if args.scaled_gd:
                    _apply_scaled_gd_precond(model, eps=1e-4)

                # Cosine LR schedule
                opt_step += 1
                if opt_step <= warmup_steps:
                    sched = opt_step / max(1, warmup_steps)
                else:
                    prog = min(1.0, (opt_step - warmup_steps) / max(1, total_steps - warmup_steps))
                    sched = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = float(args.lr) * pg["base_lr_mult"] * sched

                torch.nn.utils.clip_grad_norm_(
                    [p for pg in opt.param_groups for p in pg["params"] if p.grad is not None], 1.0
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                micro_in_step = 0

                if opt_step == 1 or (opt_step % int(args.log_every) == 0) or opt_step >= total_steps:
                    dt = max(1e-3, time.perf_counter() - t_train0)
                    st_min = 60.0 * states_seen / dt
                    lf_min = 60.0 * leaves_seen / dt
                    vram = torch.cuda.max_memory_allocated() / 1e9
                    d = max(1, acc_n)
                    print(
                        f"  [step {opt_step:4d}/{total_steps}] loss={acc_metrics['loss']/d:.4f} "
                        f"kl={acc_metrics['loss_kl']/d:.4f} sft={acc_metrics['loss_sft']/d:.4f} "
                        f"val={acc_metrics['loss_val']/d:.3f} phys={acc_metrics['loss_phys_score']/d:.3f} "
                        f"top1={acc_metrics['top1_acc']/d:.2f} eng_kl={kl_v:.5f} | "
                        f"{st_min:.1f} states/m ({lf_min:.0f} leaves/m) | {dt:.0f}s | {vram:.2f}GB",
                        flush=True,
                    )
                    for k in acc_metrics:
                        acc_metrics[k] = 0.0
                    acc_n = 0
        if stopped_early:
            print(f"[train_prefix_tree] Hit max_wall_sec={args.max_wall_sec}s at step {opt_step}; exporting cleanly.", flush=True)
            break

    # Export pure standalone composed delta (aux_heads completely discarded!)
    final_lora_dir = out_dir / "final_lora"
    final_lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_lora_dir))
    dt_sd = collect_effective_dt_bias_state(model)
    if dt_sd:
        torch.save(dt_sd, final_lora_dir / "dt_bias_state.pt")
        torch.save(dt_sd, out_dir / "dt_bias_state.pt")

    delta_out = out_dir / "final_composed_delta.pt"
    export_standalone_composed_delta(
        final_lora_dir,
        delta_out,
        init_wsp_delta=str(init_delta_path) if (init_delta_path and init_delta_path.exists()) else None,
        metadata={"trainer": "train_prefix_tree_q", "leaf_mode": args.leaf_mode, "aux_heads": not args.no_aux_heads},
    )

    dt_tot = time.perf_counter() - t_train0
    summary = {
        "leaf_mode": args.leaf_mode,
        "aux_heads": not args.no_aux_heads,
        "scaled_gd": bool(args.scaled_gd),
        "lora_b_lr_mult": float(args.lora_b_lr_mult),
        "steps": opt_step,
        "total_steps": total_steps,
        "states_seen": states_seen,
        "leaves_seen": leaves_seen,
        "states_per_min": round(60.0 * states_seen / max(1e-3, dt_tot), 2),
        "leaves_per_min": round(60.0 * leaves_seen / max(1e-3, dt_tot), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "train_sec": round(dt_tot, 1),
        "total_wall_sec": round(time.perf_counter() - t0_all, 1),
        "delta_path": str(delta_out),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_prefix_tree] DONE -> {delta_out} | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()

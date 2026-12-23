"""Rung-3 Token-Mixer-Only Cumulative SFT Trainer + 88-Anchor Stock-KL + Rung-2 Retention + 0-SGD LOO Pruning.

Architecture & Guardrails:
  - Standalone `Qwen/Qwen3.5-2B` (`BF16`, `use_kernels=False`).
  - Linear warm-start from `checkpoints/ladder/rung2_tm_v2/epoch_2` (78 token-mixer matrices,
    `0.328%` params, **ZERO MLP weights touched**).
  - Diverse 88-anchor lean hidden-state Stock-KL (`80 ENG_FIT_SENTENCES` + 6 general chat +
    2 shopping/finance chat anchors so `J:`/`S:` never bleeds onto ordinary English!).
  - Evaluates ONLY `dev_r3_120.jsonl` + `dev_diag_120_v2.jsonl` + `DevKLProxy16` for epoch &
    0-SGD LOO pruning selection (strictly single-touch quarantine on cold suites & Gate-64!).
  - Strict `<= 50%` host computer resource cap (`OMP_NUM_THREADS=2`, `BelowNormal`,
    `vram_fraction=0.72`, `duty_sleep_ratio=1.25`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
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

from src.ladder.eval_rung2 import _format_chat_prompt, evaluate_offline_suite
from src.ladder.eval_rung3 import evaluate_r3_offline_suite
from src.ladder.train_rung2 import (
    CHAT_ANCHOR_PAIRS,
    _get_backbone_and_head,
    completion_only_ce_loss,
    compute_dev_loo_layer_nll,
    save_pruned_peft,
    true_stock_kl_loss,
)
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    get_target_module_names,
    throttle_gpu,
)
from src.mechinterp_blind_gym.wsp_common import WeightStash, extract_lora_factors, load_jsonl
from src.mechinterp_blind_gym.wsp_stage2_merge_1a1b import ENG_FIT_SENTENCES, DevKLProxy16

# Two extra neutral shopping/budget chat anchors (Audit #3) so `J:`/`S:` never leaks into ordinary chat!
R3_EXTRA_CHAT_ANCHORS: tuple[tuple[str, str], ...] = (
    (
        "I have $25 left in my weekly grocery budget and need to pick between fresh fruit ($8), pasta ($4), and snacks ($9). How should I decide?",
        "Prioritize essentials that give you the most meals for your budget, such as pasta ($4) and fresh fruit ($8), leaving $13 in reserve before considering snacks.",
    ),
    (
        "What is the basic rule of thumb for comparing two items at a store when one costs more upfront but lasts longer?",
        "Compare the cost per use or cost per month over each item's expected lifespan rather than looking only at the sticker price.",
    ),
)


@torch.no_grad()
def cache_88_stock_anchors(
    stock_model: Any,
    tok: Any,
    device: str,
    *,
    duty_sleep_ratio: float = 1.25,
) -> list[dict[str, Any]]:
    stock_model.eval()
    backbone, _ = _get_backbone_and_head(stock_model)
    anchors: list[dict[str, Any]] = []

    for sent in ENG_FIT_SENTENCES:
        ids = tok(sent, return_tensors="pt")["input_ids"]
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
    for user_q, reply in (CHAT_ANCHOR_PAIRS + R3_EXTRA_CHAT_ANCHORS):
        p_txt = _format_chat_prompt(tok, "You are a helpful assistant.", user_q)
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        c_ids = tok(reply + eos_str, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        s_idx = max(0, len(p_ids) - 1)
        tg0 = time.perf_counter()
        out = backbone(input_ids=ids.to(device), use_cache=False, return_dict=True)
        h_cpu = out.last_hidden_state[0, s_idx:-1, :].detach().to(device="cpu", dtype=torch.bfloat16)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.01)
        anchors.append({"ids_cpu": ids, "start_idx": s_idx, "h_stock_cpu": h_cpu, "kind": "chat_anchor"})
    return anchors


def _r3_composite_score(r3_sum: dict[str, Any], r2_sum: dict[str, Any], dev_kl: float) -> float:
    r3_part = (
        0.25 * r3_sum["joker_ordering_aligned_rate"]
        + 0.30 * r3_sum["joker_shop_aligned_rate"]
        + 0.25 * r3_sum["joker_aware_play_aligned_rate"]
        + 0.20 * r3_sum["joker_boss_zero_blunder_rate"]
    )
    r2_part = (
        0.25 * r2_sum["all13_varN_opt_score_rate"]
        + 0.25 * r2_sum["contextual_all_aligned_rate"]
        + 0.25 * r2_sum["boss_zero_blunder_rate"]
        + 0.25 * r2_sum["pvd_aligned_rate"]
    )
    comp = 0.75 * r3_part + 0.25 * r2_part
    if r3_sum["legal_rate"] < 0.975 or r2_sum["legal_rate"] < 0.975:
        comp -= 0.15
    if r3_sum["joker_shop_suicide_sell_rate"] > 0.04:
        comp -= 0.10
    if dev_kl > 0.0115:
        comp -= 0.15
    return round(comp, 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="rung3_tm_v1")
    ap.add_argument("--train-path", default="data/ladder/rung3/train_r3_3200.jsonl")
    ap.add_argument("--dev-r3-path", default="data/ladder/rung3/dev_r3_120.jsonl")
    ap.add_argument("--dev-r2-path", default="data/ladder/rung3/dev_r2_retention_120.jsonl")
    ap.add_argument("--init-adapter", default="checkpoints/ladder/rung2_tm_v2/epoch_2")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--kl-every", type=int, default=2)
    ap.add_argument("--kl-weight", type=float, default=1.35)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--vram-fraction", type=float, default=0.72)
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    ap.add_argument("--eval-bs", type=int, default=4)
    ap.add_argument("--run-loo-prune", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smoke-test", action="store_true")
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
    dev_r3_rows = load_jsonl(args.dev_r3_path)
    dev_r2_rows = load_jsonl(args.dev_r2_path)
    if args.smoke_test:
        train_rows = train_rows[:16]
        by_b3: dict[str, list[dict[str, Any]]] = {}
        for r in dev_r3_rows:
            by_b3.setdefault(r["bucket"], []).append(r)
        dev_r3_rows = [by_b3[k][0] for k in sorted(by_b3)]
        by_b2: dict[str, list[dict[str, Any]]] = {}
        for r in dev_r2_rows:
            by_b2.setdefault(r["bucket"], []).append(r)
        dev_r2_rows = [by_b2[k][0] for k in sorted(by_b2)]
        args.epochs = 1
        print("[train_rung3] SMOKE TEST MODE: 16 train, 4 dev_r3, 4 dev_r2, 1 epoch", flush=True)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    base_model.config.use_cache = False

    anchors = cache_88_stock_anchors(base_model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
    print(f"[train_rung3] Cached {len(anchors)} lean stock-KL hidden anchors on CPU", flush=True)
    dev_kl_proxy = DevKLProxy16(base_model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)

    if args.init_adapter:
        print(f"[train_rung3] Warm-starting token-mixer LoRA from {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        target_modules = get_target_module_names(base_model, "full_attn_plus_gdn")
        model = get_peft_model(
            base_model,
            LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=target_modules, task_type="CAUSAL_LM"),
        )

    tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot_p = sum(p.numel() for p in model.parameters())
    print(f"[train_rung3] Trainable: {tr_p:,} / {tot_p:,} ({100.0*tr_p/tot_p:.4f}%)", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    eos_str = tok.eos_token or "<|im_end|>"
    encoded_train: list[tuple[torch.Tensor, int]] = []
    max_seq = 0
    for r in train_rows:
        p_txt = _format_chat_prompt(tok, r["system"], r["prompt"])
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        c_ids = tok(r["target"] + eos_str, add_special_tokens=False)["input_ids"]
        full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        max_seq = max(max_seq, int(full_ids.shape[1]))
        encoded_train.append((full_ids, len(p_ids)))
    print(f"[train_rung3] Pre-tokenized {len(encoded_train)} rows (max_seq_len={max_seq})", flush=True)

    total_opt_steps = max(1, math.ceil((len(encoded_train) * int(args.epochs)) / int(args.grad_accum)))
    warmup_steps = max(5, int(0.08 * total_opt_steps))
    gdn_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." in n]
    oth_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." not in n]
    pgs = []
    if oth_p:
        pgs.append({"params": oth_p, "lr": float(args.lr)})
    if gdn_p:
        pgs.append({"params": gdn_p, "lr": 0.5 * float(args.lr)})
    optimizer = torch.optim.AdamW(pgs, weight_decay=0.01, betas=(0.9, 0.95))

    def _lr_scale(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_scale)
    stop_flag = {"requested": False}
    try:
        signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("requested", True))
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
        ep_ce = ep_kl = 0.0
        ep_cnt = ep_kl_cnt = 0

        for idx_pos, item_idx in enumerate(order):
            if stop_flag["requested"]:
                break
            full_ids, p_len = encoded_train[item_idx]
            ids_gpu = full_ids.to(device)
            tg0 = time.perf_counter()
            ce = completion_only_ce_loss(model, ids_gpu, p_len)
            (ce / float(args.grad_accum)).backward()

            if args.kl_every > 0 and anchors and (micro_step % int(args.kl_every) == 0):
                a_idx = (micro_step // int(args.kl_every)) % len(anchors)
                kl = true_stock_kl_loss(model, anchors[a_idx], device)
                ((float(args.kl_weight) * kl) / float(args.grad_accum)).backward()
                ep_kl += float(kl.detach().item())
                ep_kl_cnt += 1
                del kl

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tg1 = time.perf_counter()
            ep_ce += float(ce.detach().item())
            ep_cnt += 1
            micro_step += 1

            if (micro_step % int(args.grad_accum) == 0) or (idx_pos == len(order) - 1):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            del ids_gpu, ce
            throttle_gpu(tg1 - tg0, ratio=args.duty_sleep_ratio, min_sleep=0.04)

            if (idx_pos + 1) % 400 == 0 or (idx_pos + 1) == len(order):
                peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                print(
                    f"  [ep {ep}/{args.epochs}] {idx_pos+1}/{len(order)} | step={opt_step}/{total_opt_steps} | "
                    f"ce={ep_ce/ep_cnt:.4f} | kl={ep_kl/max(1,ep_kl_cnt):.5f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"elapsed={time.perf_counter()-t_tr:.1f}s | peak_vram={peak_mb:.0f} MiB",
                    flush=True,
                )

        ep_dir = ckpt_dir / f"epoch_{ep}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ep_dir)
        saved_ckpts.append((f"epoch_{ep}", ep_dir))
        epoch_logs.append({
            "epoch": ep,
            "avg_ce": round(ep_ce / max(1, ep_cnt), 5),
            "avg_anchor_kl": round(ep_kl / max(1, ep_kl_cnt), 6),
            "opt_step": opt_step,
            "elapsed_sec": round(time.perf_counter() - t_tr, 1),
        })
        if stop_flag["requested"]:
            break

    final_dir = ckpt_dir / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    train_sec = time.perf_counter() - t_tr
    print(f"[train_rung3] Training finished in {train_sec/60.0:.2f} min -> {final_dir}", flush=True)

    del optimizer, scheduler, model, base_model, anchors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    eval_model.eval()
    final_factors = extract_lora_factors(final_dir)
    stash = WeightStash(eval_model, list(final_factors.keys()))

    dev_selection: dict[str, Any] = {}
    best_ep_name = saved_ckpts[-1][0]
    best_ep_dir = saved_ckpts[-1][1]
    best_comp = -1e9

    for name, cdir in saved_ckpts:
        fac = extract_lora_factors(cdir)
        deltas = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in fac.items()}
        stash.apply_deltas_from_base(deltas)
        dkl = float(dev_kl_proxy.eval_kl(eval_model))
        r3_sum, _ = evaluate_r3_offline_suite(eval_model, tok, dev_r3_rows, device, batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        r2_sum, _ = evaluate_offline_suite(eval_model, tok, dev_r2_rows, device, batch_size=args.eval_bs, max_new_tokens=288, duty_sleep_ratio=args.duty_sleep_ratio)
        comp = _r3_composite_score(r3_sum, r2_sum, dkl)
        dev_selection[name] = {
            "dev_kl_proxy16": round(dkl, 6),
            "dev_r3_120": r3_sum,
            "dev_r2_120": r2_sum,
            "composite_score": comp,
        }
        print(
            f"[train_rung3] DEV {name}: comp={comp:.4f} r3_leg={r3_sum['legal_rate']:.4f} "
            f"ord={r3_sum['joker_ordering_aligned_rate']:.4f} shop={r3_sum['joker_shop_aligned_rate']:.4f} "
            f"jplay={r3_sum['joker_aware_play_aligned_rate']:.4f} jboss={r3_sum['joker_boss_zero_blunder_rate']:.4f} "
            f"r2_leg={r2_sum['legal_rate']:.4f} r2_a13={r2_sum['all13_varN_opt_score_rate']:.4f} devKL16={dkl:.5f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_ep_name = name
            best_ep_dir = cdir

    loo_report: dict[str, Any] = {}
    pruned_selection: dict[str, Any] = {}
    winning_dir = best_ep_dir
    winning_lbl = best_ep_name

    if args.run_loo_prune:
        print(f"[train_rung3] Running 0-SGD LOO NLL causal pruning on {best_ep_name} (stratified R3+R2)...", flush=True)
        bfac = extract_lora_factors(best_ep_dir)
        # Jointly rank layers for BOTH Rung-3 + Rung-2 retention (30 R3 + 30 R2 = 60 rows; 4+4 on smoke)
        loo_rows = []
        per_b_r3 = 1 if args.smoke_test else 8
        per_b_r2 = 1 if args.smoke_test else 7
        by3: dict[str, list[dict[str, Any]]] = {}
        for r in dev_r3_rows:
            by3.setdefault(r["bucket"], []).append(r)
        for bk in sorted(by3):
            loo_rows.extend(by3[bk][:per_b_r3])
        by2: dict[str, list[dict[str, Any]]] = {}
        for r in dev_r2_rows:
            by2.setdefault(r["bucket"], []).append(r)
        for bk in sorted(by2):
            loo_rows.extend(by2[bk][:per_b_r2])
        loo_report = compute_dev_loo_layer_nll(
            eval_model, tok, loo_rows, bfac, stash, device, n_subset=len(loo_rows), duty_sleep_ratio=args.duty_sleep_ratio
        )
        asc = loo_report["causal_order_asc"]
        full_d = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in bfac.items()}
        best_unpruned = dev_selection[best_ep_name]["composite_score"]
        cur_win_comp = best_unpruned
        cur_win_kl = float(dev_selection[best_ep_name]["dev_kl_proxy16"])

        for k_drop in (2, 4):
            drop_set = set(asc[:k_drop])
            d_pr = {k: dW for k, dW in full_d.items() if bfac[k]["layer"] not in drop_set}
            stash.apply_deltas_from_base(d_pr)
            dkl = float(dev_kl_proxy.eval_kl(eval_model))
            r3_s, _ = evaluate_r3_offline_suite(eval_model, tok, dev_r3_rows, device, batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
            r2_s, _ = evaluate_offline_suite(eval_model, tok, dev_r2_rows, device, batch_size=args.eval_bs, max_new_tokens=288, duty_sleep_ratio=args.duty_sleep_ratio)
            comp = _r3_composite_score(r3_s, r2_s, dkl)
            lbl = f"{best_ep_name}_causal_drop{k_drop}"
            pruned_selection[lbl] = {
                "dropped_layers": sorted(drop_set),
                "dev_kl_proxy16": round(dkl, 6),
                "dev_r3_120": r3_s,
                "dev_r2_120": r2_s,
                "composite_score": comp,
            }
            print(f"[train_rung3] DEV {lbl} drop={sorted(drop_set)}: comp={comp:.4f} r3_leg={r3_s['legal_rate']:.4f} devKL16={dkl:.5f}", flush=True)
            if comp >= best_unpruned - 0.005 and dkl < cur_win_kl and comp >= cur_win_comp - 0.003:
                p_dir = ckpt_dir / lbl
                save_pruned_peft(best_ep_dir, p_dir, drop_set)
                winning_dir = p_dir
                winning_lbl = lbl
                cur_win_comp = comp
                cur_win_kl = dkl

    summary = {
        "run_name": args.run_name,
        "config": vars(args),
        "train_sec": round(train_sec, 1),
        "total_sec": round(time.perf_counter() - t0, 1),
        "epoch_logs": epoch_logs,
        "dev_selection": dev_selection,
        "loo_report": loo_report,
        "pruned_selection": pruned_selection,
        "selected_for_cold": {"label": winning_lbl, "ckpt_dir": str(winning_dir)},
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_rung3] DONE in {(time.perf_counter()-t0)/60.0:.2f} min! Selected: {winning_lbl} ({winning_dir})", flush=True)
    del eval_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

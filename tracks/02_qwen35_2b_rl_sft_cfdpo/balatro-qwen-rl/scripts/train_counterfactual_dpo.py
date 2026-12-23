"""Counterfactual Shop-Rollback DPO for Qwen3.5-2B on Balatro (BF16 vLLM + Exact Champion-Anchored DPO).

Instead of wasting 2 hours/round running CE on 13,000 already-greedy turns (loss=0.0023), this trainer:
1. Plays `cold_games` (e.g. 96) disjoint seeds in BF16 vLLM, recording the last 2 shop snapshots
   and the exact first action Qwen took at each shop.
2. For every Ante 2-8 death, rolls back to the preceding shop snapshot and runs `K=4` short
   counterfactual retries (up to +3 blinds or Ante-8 win) at `T_shop=0.65` (phase-conditional).
3. Whenever a retry beats >= +2 more blinds than the original death (or wins Ante 8) AND chose
   a DIFFERENT action `y_win != y_lose` at that exact shop state `s`, harvests a verified
   counterfactual preference pair `(s, y_win, y_lose)`!
4. Sleeps vLLM -> caches exact reference log-probs under the champion policy (zero extra VRAM) ->
   trains 2 epochs of exact KL-anchored DPO + 0.3x SFT anchor on the counterfactual pairs (~5 min!).
5. Wakes vLLM -> runs exact 50-seed unseen greedy benchmark (`10000-10049`) -> strict monotonic
   champion ratchet with AdamW state reset on rollback and automatic Drive checkpoint sync!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_grpo import format_chat_prompt
from scripts.train_selfplay_rft import FastVLLMEngine, _phase_temperature, play_games_vllm
from src.skill_envs import BalatroSkillEnv


def harvest_counterfactual_pairs(
    engine: FastVLLMEngine,
    tokenizer: Any,
    seeds: list[int],
    t_shop: float = 0.55,
    t_rollback: float = 0.70,
    rollback_k: int = 4,
    rollback_max_seeds: int = 48,
    rollback_max_turns: int = 90,
    max_new_tokens: int = 160,
    chunk_size: int = 64,
) -> dict[str, Any]:
    """Play cold games, roll back Ante 2-8 deaths to their last shop, and harvest (s, y_win, y_lose) pairs."""
    t0 = time.perf_counter()
    eos_id = tokenizer.eos_token_id
    total_toks = 0
    total_gen_sec = 0.0

    cold_wins = 0
    cold_blinds: list[int] = []
    # Each entry: (blinds_beaten, seed_int, snap_dict, shop_prompt_ids, lose_comp_ids, lose_text, blinds_at_snap)
    death_snaps: list[tuple[int, int, dict[str, Any], list[int], list[int], str, int]] = []

    for start in range(0, len(seeds), chunk_size):
        batch_seeds = seeds[start : start + chunk_size]
        envs = [BalatroSkillEnv(mode="full_run", max_turns=450, invalid_action_mode="fallback") for _ in batch_seeds]
        obs_list = [e.reset(s) for e, s in zip(envs, batch_seeds)]
        # Keep a rolling list of up to 2 most recent shop entries: (snap_dict, p_ids, r_ids, text, blinds_at_snap)
        shop_hist: list[list[tuple[dict[str, Any], list[int], list[int], str, int]]] = [[] for _ in batch_seeds]
        prev_phase: list[str] = ["" for _ in batch_seeds]
        pending_shop: list[tuple[dict[str, Any], int] | None] = [None for _ in batch_seeds]

        while True:
            active = [i for i, e in enumerate(envs) if not e.done]
            if not active:
                break
            for i in active:
                ph = str(envs[i].game.phase) if envs[i].game is not None else ""
                if ph == "shop" and prev_phase[i] != "shop":
                    pending_shop[i] = (envs[i].game.to_dict(), envs[i].blinds_beaten)
                else:
                    pending_shop[i] = None
                prev_phase[i] = ph

            prompts = [format_chat_prompt(tokenizer, obs_list[i], enable_thinking=False) for i in active]
            temps = [_phase_temperature(envs[i], obs_list[i], t_shop) for i in active]
            tg0 = time.perf_counter()
            p_rows, r_rows = engine.generate(prompts, max_new_tokens=max_new_tokens, temperature=temps)
            total_gen_sec += time.perf_counter() - tg0

            for row_idx, env_idx in enumerate(active):
                p_ids = p_rows[row_idx]
                r_ids = r_rows[row_idx] or [eos_id]
                total_toks += len(r_ids)
                text = tokenizer.decode(r_ids, skip_special_tokens=True)
                out = envs[env_idx].step(text)
                obs_list[env_idx] = out.observation
                if pending_shop[env_idx] is not None and out.parse.legal_ok and out.parse.format_ok:
                    snap_d, b_snap = pending_shop[env_idx]
                    comp = r_ids if (eos_id is None or r_ids[-1] == eos_id) else (r_ids + [eos_id])
                    shop_hist[env_idx].append((snap_d, p_ids, comp, text.strip(), b_snap))
                    if len(shop_hist[env_idx]) > 2:
                        shop_hist[env_idx] = shop_hist[env_idx][-2:]

        for i, e in enumerate(envs):
            cold_blinds.append(e.blinds_beaten)
            if e.game.won:
                cold_wins += 1
            elif int(e.game.ante) >= 2 and shop_hist[i]:
                # Prefer the shop right before death; if 2 shops exist, also include the earlier shop for deeper rescues
                for snap_d, p_ids, comp, txt, b_snap in shop_hist[i][-1:]:
                    death_snaps.append((e.blinds_beaten, batch_seeds[i], snap_d, p_ids, comp, txt, b_snap))

    # Counterfactual rollback search from each Ante 2-8 death's last shop
    death_snaps.sort(key=lambda x: -x[0])
    chosen = death_snaps[:rollback_max_seeds]
    rb_jobs: list[tuple[int, int, dict[str, Any], list[int], list[int], str, int]] = []
    for orig_b, s_int, snap_d, p_ids, lose_c, lose_txt, b_snap in chosen:
        for k_i in range(rollback_k):
            rb_jobs.append((orig_b, s_int * 100 + k_i, snap_d, p_ids, lose_c, lose_txt, b_snap))

    # Harvested pairs: (prompt_ids, win_comp_ids, lose_comp_ids, margin_blinds)
    pairs: list[tuple[list[int], list[int], list[int], float]] = []
    seen_pair_keys: set[tuple[int, str]] = set()
    rb_rescues = 0
    rb_full_wins = 0

    for start in range(0, len(rb_jobs), chunk_size):
        batch = rb_jobs[start : start + chunk_size]
        envs = [BalatroSkillEnv(mode="full_run", max_turns=rollback_max_turns, invalid_action_mode="fallback") for _ in batch]
        obs_list = [e.reset(job[1], snapshot_dict=job[2]) for e, job in zip(envs, batch)]
        for e, job in zip(envs, batch):
            e.blinds_beaten = job[6]
        first_action: list[tuple[list[int], str] | None] = [None for _ in batch]
        # Track all shop/pack turns of a winning retry too
        retry_shop_turns: list[list[tuple[list[int], list[int]]]] = [[] for _ in batch]

        while True:
            active = [i for i, e in enumerate(envs) if not e.done]
            if not active:
                break
            prompts = [format_chat_prompt(tokenizer, obs_list[i], enable_thinking=False) for i in active]
            temps = [_phase_temperature(envs[i], obs_list[i], t_rollback) for i in active]
            tg0 = time.perf_counter()
            p_rows, r_rows = engine.generate(prompts, max_new_tokens=max_new_tokens, temperature=temps)
            total_gen_sec += time.perf_counter() - tg0

            for row_idx, env_idx in enumerate(active):
                p_ids = p_rows[row_idx]
                r_ids = r_rows[row_idx] or [eos_id]
                total_toks += len(r_ids)
                text = tokenizer.decode(r_ids, skip_special_tokens=True)
                ph_before = str(envs[env_idx].game.phase) if envs[env_idx].game is not None else ""
                out = envs[env_idx].step(text)
                obs_list[env_idx] = out.observation
                if out.parse.legal_ok and out.parse.format_ok:
                    comp = r_ids if (eos_id is None or r_ids[-1] == eos_id) else (r_ids + [eos_id])
                    if first_action[env_idx] is None:
                        first_action[env_idx] = (comp, text.strip())
                    if ph_before in ("shop", "pack_opening", "blind_select"):
                        retry_shop_turns[env_idx].append((p_ids, comp))
                # Stop early once retry beats +3 blinds past original death (huge speedup!)
                if not envs[env_idx].done and envs[env_idx].blinds_beaten >= batch[env_idx][0] + 3:
                    envs[env_idx].done = True

        for i, e in enumerate(envs):
            orig_b, s_job, _snap, shop_p_ids, lose_c, lose_txt, _bsnap = batch[i]
            gain = e.blinds_beaten - orig_b
            won_a8 = bool(e.game.won)
            if (won_a8 or gain >= 3) and first_action[i] is not None:
                win_c, win_txt = first_action[i]
                rb_rescues += 1
                if won_a8:
                    rb_full_wins += 1
                # Compare the tool_call portion so we only create a preference pair if the ACTUAL ACTION differed!
                w_tc = win_txt.split("<tool_call>")[-1] if "<tool_call>" in win_txt else win_txt
                l_tc = lose_txt.split("<tool_call>")[-1] if "<tool_call>" in lose_txt else lose_txt
                if w_tc != l_tc:
                    key = (s_job // 100, w_tc)
                    if key not in seen_pair_keys:
                        seen_pair_keys.add(key)
                        pairs.append((shop_p_ids, win_c, lose_c, float(gain + (3 if won_a8 else 0))))

    return {
        "cold_n": len(seeds),
        "cold_wins": cold_wins,
        "cold_wr": cold_wins / max(1, len(seeds)),
        "cold_blinds": statistics.mean(cold_blinds) if cold_blinds else 0.0,
        "rb_attempted": len(rb_jobs),
        "rb_rescues": rb_rescues,
        "rb_full_wins": rb_full_wins,
        "pairs": pairs,
        "tok_per_sec": total_toks / max(1e-6, total_gen_sec),
        "wall_sec": time.perf_counter() - t0,
    }


def _seq_avg_logp(
    model: Any,
    p_ids: list[int],
    c_ids: list[int],
    device: str,
    max_len: int = 1408,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (avg_logp, cross_entropy_loss) over completion tokens only (completion-only lm_head)."""
    full_ids = (p_ids + c_ids)[:max_len]
    labels = ([-100] * len(p_ids) + c_ids)[:max_len]
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    lbl = torch.tensor([labels], dtype=torch.long, device=device)
    shift_lbl = lbl[:, 1:]
    vm = shift_lbl != -100
    causal_lm = model.base_model.model
    bb_out = causal_lm.model(input_ids=inp, use_cache=False)
    shift_h = bb_out.last_hidden_state[:, :-1, :][vm]
    logits = causal_lm.lm_head(shift_h).float()
    per_tok_nll = F.cross_entropy(logits, shift_lbl[vm], reduction="none")
    avg_nll = per_tok_nll.mean()
    return -avg_nll, avg_nll


def run_counterfactual_dpo(
    model: Any,
    optimizer: Any,
    pairs: list[tuple[list[int], list[int], list[int], float]],
    device: str,
    base_lr: float = 1.5e-5,
    gdn_lr_mult: float = 0.5,
    beta: float = 0.25,
    sft_weight: float = 0.25,
    epochs: int = 2,
    grad_accum: int = 4,
    seed: int = 42,
) -> dict[str, float]:
    """Exact champion-anchored DPO + SFT anchor on verified counterfactual shop pairs."""
    if not pairs:
        return {"dpo_loss": 0.0, "sft_loss": 0.0, "acc": 0.0, "n_pairs": 0}

    # 1. Cache exact reference log-probs under current champion (zero extra VRAM!)
    model.eval()
    ref_cache: list[tuple[list[int], list[int], list[int], float, float]] = []
    with torch.no_grad():
        for p_ids, w_ids, l_ids, _m in pairs:
            rw, _ = _seq_avg_logp(model, p_ids, w_ids, device)
            rl, _ = _seq_avg_logp(model, p_ids, l_ids, device)
            ref_cache.append((p_ids, w_ids, l_ids, float(rw.item()), float(rl.item())))

    # 2. Train `epochs` passes of KL-anchored DPO + SFT anchor with cosine LR decay
    rng = random.Random(seed)
    total_items = len(ref_cache) * epochs
    total_steps = max(1, math.ceil(total_items / grad_accum))

    def _set_lr(step_i: int) -> None:
        frac = min(1.0, step_i / max(1, total_steps))
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        optimizer.param_groups[0]["lr"] = base_lr * mult
        if len(optimizer.param_groups) > 1:
            optimizer.param_groups[1]["lr"] = base_lr * gdn_lr_mult * mult

    model.train()
    optimizer.zero_grad(set_to_none=True)
    _set_lr(0)

    sum_dpo = 0.0
    sum_sft = 0.0
    sum_acc = 0.0
    n_seen = 0
    micro = 0
    step_i = 0

    for _ep in range(epochs):
        order = list(range(len(ref_cache)))
        rng.shuffle(order)
        for idx in order:
            p_ids, w_ids, l_ids, ref_w, ref_l = ref_cache[idx]
            pol_w, ce_w = _seq_avg_logp(model, p_ids, w_ids, device)
            pol_l, _ = _seq_avg_logp(model, p_ids, l_ids, device)
            # Scale by ~40 (typical completion length) so beta acts on sequence-level log-prob margin
            margin = 40.0 * ((pol_w - ref_w) - (pol_l - ref_l))
            dpo_loss = -F.logsigmoid(beta * margin)
            loss = (dpo_loss + sft_weight * ce_w) / grad_accum
            loss.backward()

            sum_dpo += float(dpo_loss.item())
            sum_sft += float(ce_w.item())
            sum_acc += 1.0 if float(margin.item()) > 0.0 else 0.0
            n_seen += 1
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_i += 1
                _set_lr(step_i)

    if micro % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return {
        "dpo_loss": sum_dpo / max(1, n_seen),
        "sft_loss": sum_sft / max(1, n_seen),
        "acc": sum_acc / max(1, n_seen),
        "n_pairs": len(pairs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="qwen35_2b_l4_v6_cf_dpo")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-lora", type=str, required=True)
    ap.add_argument("--init-lora-2", type=str, default=None, help="Optional second LoRA to merge on top of --init-lora")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--cold-games", type=int, default=96)
    ap.add_argument("--eval-seeds", type=int, default=50)
    ap.add_argument("--t-shop", type=float, default=0.55)
    ap.add_argument("--t-rollback", type=float, default=0.70)
    ap.add_argument("--rollback-k", type=int, default=4)
    ap.add_argument("--rollback-max-seeds", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--sft-weight", type=float, default=0.50)
    ap.add_argument("--dpo-epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    args = ap.parse_args()

    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "cf_dpo_log.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
            apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
            print("[CF-DPO] Applied liger-kernel to Qwen3.5!", flush=True)
        except Exception as e:
            print(f"[CF-DPO] liger-kernel skipped ({e})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    print(f"[CF-DPO] Merging init LoRA {args.init_lora}...", flush=True)
    base = PeftModel.from_pretrained(base, args.init_lora).merge_and_unload()
    if args.init_lora_2:
        print(f"[CF-DPO] Merging second init LoRA {args.init_lora_2}...", flush=True)
        base = PeftModel.from_pretrained(base, args.init_lora_2).merge_and_unload()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    gdn_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." in n]
    oth_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." not in n]
    optimizer = torch.optim.AdamW(
        [{"params": oth_p, "lr": args.lr}, {"params": gdn_p, "lr": args.lr * args.gdn_lr_mult}],
        lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=(device == "cuda"),
    )

    engine = FastVLLMEngine(args.model_id, gpu_mem_util=0.50, max_num_seqs=64)
    engine.sync_from_peft(model)

    eval_seed_list = list(range(10000, 10000 + args.eval_seeds))
    print(f"\n=== ROUND 0: EXACT UNSEEN GREEDY BASELINE ({args.eval_seeds} seeds 10000+) ===", flush=True)
    base_ev = play_games_vllm(
        engine, tokenizer, eval_seed_list, temperature=0.0, max_new_tokens=args.max_new_tokens,
        chunk_size=args.eval_seeds, record_traces=False,
    )
    champ_score = (base_ev["win_rate"], base_ev["mean_blinds"])
    champ_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    print(
        f"[R0 BASELINE] win={100*base_ev['win_rate']:5.1f}% ({base_ev['wins']}/{base_ev['n']}) "
        f"| blinds={base_ev['mean_blinds']:.2f} | ante={base_ev['mean_ante']:.2f} "
        f"| maxH={int(base_ev['max_hand']):,} | legal={100*base_ev['legal_rate']:.2f}% "
        f"| tok/s={base_ev['tok_per_sec']:.1f} ({base_ev['wall_sec']:.1f}s)",
        flush=True,
    )

    pair_bank: list[tuple[list[int], list[int], list[int], float]] = []

    for r in range(1, args.rounds + 1):
        tr0 = time.perf_counter()
        train_seeds = list(range(30000 + (r - 1) * 1000, 30000 + (r - 1) * 1000 + args.cold_games))
        print(
            f"\n=== ROUND {r}/{args.rounds}: COUNTERFACTUAL SHOP-ROLLBACK HARVEST "
            f"({args.cold_games} seeds, K={args.rollback_k}) ===",
            flush=True,
        )
        harv = harvest_counterfactual_pairs(
            engine, tokenizer, train_seeds,
            t_shop=args.t_shop, t_rollback=args.t_rollback,
            rollback_k=args.rollback_k, rollback_max_seeds=args.rollback_max_seeds,
            max_new_tokens=args.max_new_tokens, chunk_size=64,
        )
        new_pairs = harv["pairs"]
        print(
            f"[R{r} HARVEST] cold_wins={harv['cold_wins']}/{harv['cold_n']} ({100*harv['cold_wr']:.1f}%) "
            f"| blinds={harv['cold_blinds']:.2f} | rb_rescues={harv['rb_rescues']}/{harv['rb_attempted']} "
            f"(A8_wins={harv['rb_full_wins']}) | cf_pairs={len(new_pairs)} "
            f"| tok/s={harv['tok_per_sec']:.1f} ({harv['wall_sec']:.1f}s)",
            flush=True,
        )

        # Mix new counterfactual pairs + up to 50% replay pairs from prior rounds
        train_pairs = list(new_pairs)
        if pair_bank:
            k_old = min(len(pair_bank), max(20, int(0.5 * max(20, len(new_pairs)))))
            train_pairs.extend(random.Random(r).sample(pair_bank, k_old))
        pair_bank.extend(new_pairs)
        if len(pair_bank) > 400:
            pair_bank = pair_bank[-400:]

        if not train_pairs:
            print(f"[R{r}] No counterfactual pairs harvested, skipping update.", flush=True)
            continue

        engine.sleep()
        td0 = time.perf_counter()
        dpo_stats = run_counterfactual_dpo(
            model, optimizer, train_pairs, device,
            base_lr=args.lr, gdn_lr_mult=args.gdn_lr_mult,
            beta=args.beta, sft_weight=args.sft_weight,
            epochs=args.dpo_epochs, grad_accum=args.grad_accum, seed=100 + r,
        )
        dpo_sec = time.perf_counter() - td0
        print(
            f"[R{r} CF-DPO] pairs={dpo_stats['n_pairs']} | dpo_loss={dpo_stats['dpo_loss']:.4f} "
            f"| sft_loss={dpo_stats['sft_loss']:.4f} | pref_acc={100*dpo_stats['acc']:.1f}% ({dpo_sec:.1f}s)",
            flush=True,
        )

        engine.wake_up()
        engine.sync_from_peft(model)
        ev = play_games_vllm(
            engine, tokenizer, eval_seed_list, temperature=0.0, max_new_tokens=args.max_new_tokens,
            chunk_size=args.eval_seeds, record_traces=False,
        )
        new_score = (ev["win_rate"], ev["mean_blinds"])
        promoted = (ev["win_rate"] > champ_score[0]) or (
            ev["win_rate"] == champ_score[0] and ev["mean_blinds"] > champ_score[1]
        )
        if promoted:
            champ_score = new_score
            champ_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
            ckpt = run_dir / "best_lora"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            (ckpt / "base_meta.json").write_text(
                json.dumps({"init_lora": str(Path(args.init_lora).resolve())}), encoding="utf-8"
            )
            if args.drive_sync_dir:
                dst = Path(args.drive_sync_dir) / args.run_name
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(ckpt, dst / "best_lora", dirs_exist_ok=True)
            status = "PROMOTED NEW CHAMPION!"
        else:
            sd = model.state_dict()
            for k, v in champ_lora_state.items():
                sd[k].copy_(v.to(device))
            optimizer.state.clear()
            engine.sync_from_peft(model)
            status = "KEPT CHAMPION (rolled back + AdamW reset)"

        rec = {
            "round": r,
            "cold_wr": harv["cold_wr"],
            "rb_rescues": harv["rb_rescues"],
            "rb_full_wins": harv["rb_full_wins"],
            "cf_pairs": len(new_pairs),
            "dpo_loss": dpo_stats["dpo_loss"],
            "sft_loss": dpo_stats["sft_loss"],
            "pref_acc": dpo_stats["acc"],
            "eval_wr": ev["win_rate"],
            "eval_wins": ev["wins"],
            "eval_blinds": ev["mean_blinds"],
            "eval_ante": ev["mean_ante"],
            "eval_max_hand": ev["max_hand"],
            "eval_legal": ev["legal_rate"],
            "promoted": promoted,
            "champ_wr": champ_score[0],
            "champ_blinds": champ_score[1],
            "round_sec": time.perf_counter() - tr0,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if args.drive_sync_dir:
            dst = Path(args.drive_sync_dir) / args.run_name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_path, dst / "cf_dpo_log.jsonl")

        print(
            f"[R{r} EVAL] win={100*ev['win_rate']:5.1f}% ({ev['wins']}/{ev['n']}) "
            f"| blinds={ev['mean_blinds']:.2f} | ante={ev['mean_ante']:.2f} "
            f"| maxH={int(ev['max_hand']):,} | legal={100*ev['legal_rate']:.2f}% "
            f"| {status} (round={rec['round_sec']/60:.1f}m)",
            flush=True,
        )


if __name__ == "__main__":
    main()

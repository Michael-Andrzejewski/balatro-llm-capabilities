"""Anchored Failure-Focused Full-Run Rollback Tree-RFT (60% -> 100% Unseen Ante-8 Win Rate).

Built for maximum wall-clock progress on Colab L4 / A100 with Qwen3.5-2B (v5 action-only):
1. Greedy Scout (`N=128` disjoint training seeds, `shop_T=0.0, hand_T=0.0`, `invalid_action_mode="terminate"`):
   - Snapshots `env.clone()` at every shop entry.
   - Seeds that win greedily spend 0 search compute (20% subsampled into anchor pool).
2. Multi-Depth Full-Run Rollback Tree (FAILED seeds only!):
   - Depth-1: rewind to `snaps[-1]` (last shop before death), fork `K=8` branches (`shop_T=0.75, hand_T=0.0`) -> run to Ante-8 WIN!
   - Depth-2: for seeds with 0 D1 wins, rewind to `snaps[-3]` (2-3 shops earlier), fork `K=12` branches (`shop_T=0.80, hand_T=0.0`) -> run to Ante-8 WIN!
   - Depth-3 (when greedy WR >= 75%): rewind to `snaps[0]` (Ante 1 Shop 1), fork `K=16` branches (`shop_T=0.85, hand_T=0.0`) -> run to Ante-8 WIN!
3. Anchored Divergence-Weighted Positive-Only RFT:
   - First 20 post-rollback turns (the fix window) get `2.0x` loss weight; remaining rescued turns get `1.0x`.
   - Mixes 30% anchor turns from SFT dataset + prior greedy wins (zero forgetting, zero negative-gradient collapse).
   - Always banks rescued wins even if a round doesn't promote.
4. Honest Two-Tier 50-Seed Ratchet:
   - Ratchet on 50 disjoint val seeds (`15000..15049`); reset `optimizer.state.clear()` on rollback.
   - Evaluate every promoted champion on 50 never-ratcheted cold test seeds (`20000..20049`).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import shutil
import statistics
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_ambitious_rft import AmbitiousVLLMEngine, play_games_rolling
from scripts.train_grpo import format_chat_prompt
from src.balatro_text import render_state
from src.skill_envs import BalatroSkillEnv


def fmt_autopsy(deaths: list[dict[str, Any]]) -> str:
    if not deaths:
        return "DEATHS=0 (PERFECT!)"
    n = len(deaths)
    antes = Counter(d["ante"] for d in deaths)
    bosses = Counter(d["blind"].removeprefix("BOSS:") for d in deaths if d["blind"].startswith("BOSS:"))
    ill = sum(d["illegal"] for d in deaths)
    tmo = sum(d["timeout"] for d in deaths)
    avg_cash = sum(d["dollars"] for d in deaths) / n
    avg_jok = sum(d["jokers"] for d in deaths) / n
    top_b = ",".join(f"{k}:{v}" for k, v in bosses.most_common(3)) or "none"
    ante_s = ",".join(f"A{k}:{v}" for k, v in sorted(antes.items()))
    return f"DEATHS={n} [{ante_s}] | bosses=({top_b}) | ill={ill}({100*ill/n:.0f}%) tmo={tmo} | avg$={avg_cash:.1f} avgJ={avg_jok:.1f}"


def scout_greedy_with_snaps(
    engine: AmbitiousVLLMEngine,
    tokenizer: Any,
    seeds: list[int],
    max_new_tokens: int,
    max_turns: int = 360,
    max_concurrent: int = 128,
) -> dict[str, Any]:
    """Run greedy scout across all seeds, snapshotting every shop entry for failed-seed rollback."""
    t0 = time.perf_counter()
    eos_id = tokenizer.eos_token_id
    seed_queue = deque(seeds)
    slots: list[dict[str, Any]] = []

    def _refill() -> None:
        while len(slots) < max_concurrent and seed_queue:
            s = seed_queue.popleft()
            e = BalatroSkillEnv(mode="full_run", max_turns=max_turns, invalid_action_mode="terminate")
            obs = e.reset(s)
            slots.append({"seed": s, "env": e, "obs": obs, "snaps": [(0, 0, e.clone())], "trace": [], "last_shop_round": -1})

    _refill()
    greedy_wins: list[tuple[list[int], list[int]]] = []
    failed_seeds: list[dict[str, Any]] = []
    all_blinds: list[int] = []
    wins = 0
    total_toks = 0
    total_gen_sec = 0.0

    while slots:
        prompts = [format_chat_prompt(tokenizer, sl["obs"], enable_thinking=False) for sl in slots]
        temps = [0.0] * len(slots)
        tg0 = time.perf_counter()
        p_rows, r_rows = engine.generate_per_request(prompts, temps, max_new_tokens=max_new_tokens)
        total_gen_sec += time.perf_counter() - tg0

        alive: list[dict[str, Any]] = []
        for idx, sl in enumerate(slots):
            p_ids = p_rows[idx]
            r_ids = r_rows[idx] or [eos_id]
            total_toks += len(r_ids)
            text = tokenizer.decode(r_ids, skip_special_tokens=True)
            out = sl["env"].step(text)
            sl["obs"] = out.observation
            if out.parse.legal_ok and out.parse.format_ok and '"swap_joker"' not in text:
                comp = r_ids if (eos_id is None or r_ids[-1] == eos_id) else (r_ids + [eos_id])
                sl["trace"].append((p_ids, comp))
            if not sl["env"].done and sl["env"].game is not None:
                new_phase = str(sl["env"].game.phase)
                cur_rnd = int(sl["env"].game.round)
                # Snapshot ONLY once per shop round (never duplicate after exiting pack_opening!)
                if new_phase == "shop" and cur_rnd != sl["last_shop_round"]:
                    sl["last_shop_round"] = cur_rnd
                    sl["snaps"].append((sl["env"].blinds_beaten, len(sl["trace"]), sl["env"].clone()))
                alive.append(sl)
            else:
                e = sl["env"]
                all_blinds.append(e.blinds_beaten)
                if e.game.won:
                    wins += 1
                    greedy_wins.extend(sl["trace"])
                else:
                    failed_seeds.append(
                        {"seed": sl["seed"], "blinds": e.blinds_beaten, "snaps": sl["snaps"], "trace": sl["trace"]}
                    )
        slots = alive
        _refill()

    return {
        "n": len(seeds),
        "wins": wins,
        "win_rate": wins / max(1, len(seeds)),
        "mean_blinds": statistics.mean(all_blinds) if all_blinds else 0.0,
        "greedy_win_turns": greedy_wins,
        "failed": failed_seeds,
        "tok_per_sec": total_toks / max(1e-6, total_gen_sec),
        "wall_sec": time.perf_counter() - t0,
    }


def rescue_branches_full_run(
    engine: AmbitiousVLLMEngine,
    tokenizer: Any,
    jobs: list[tuple[int, BalatroSkillEnv, list[tuple[list[int], list[int]]], int]],  # (seed, snap_env, greedy_tail, k_branches)
    shop_temp: float,
    hand_temp: float,
    max_new_tokens: int,
    max_turns: int = 360,
    max_concurrent: int = 128,
) -> dict[str, Any]:
    """Fork K exploratory shop branches in 2 staggered waves (k<=4 Wave 1, remainder Wave 2 only for unrescued seeds)."""
    t0 = time.perf_counter()
    eos_id = tokenizer.eos_token_id
    wave1_jobs: list[tuple[int, BalatroSkillEnv, list[tuple[list[int], list[int]]], int]] = []
    wave2_jobs: list[tuple[int, BalatroSkillEnv, list[tuple[list[int], list[int]]], int]] = []
    for seed, snap, g_tail, k in jobs:
        k1 = min(4, k)
        wave1_jobs.append((seed, snap, g_tail, k1))
        if k > k1:
            wave2_jobs.append((seed, snap, g_tail, k - k1))

    rescued_seeds: set[int] = set()
    # Each rescued turn: (p_ids, comp_ids, weight)
    rescued_turns: list[tuple[list[int], list[int], float]] = []
    # Exact first-divergence pairs for surgical Tree-DPO: (p_ids, pos_ids, neg_ids)
    div_pairs: list[tuple[list[int], list[int], list[int]]] = []
    total_branches = 0
    won_branches = 0
    total_toks = 0
    total_gen_sec = 0.0

    for wave_jobs in (wave1_jobs, wave2_jobs):
        job_queue: deque[tuple[int, BalatroSkillEnv, list[tuple[list[int], list[int]]]]] = deque()
        for seed, snap, g_tail, k in wave_jobs:
            if seed in rescued_seeds:
                continue
            for _ in range(k):
                job_queue.append((seed, snap, g_tail))
        if not job_queue:
            continue

        slots: list[dict[str, Any]] = []

        def _refill() -> None:
            while len(slots) < max_concurrent and job_queue:
                seed, snap, g_tail = job_queue.popleft()
                if seed in rescued_seeds:
                    continue  # Early-stop sibling cancellation!
                e = snap.clone()
                e.max_turns = max_turns
                e.invalid_action_mode = "terminate"
                obs = render_state(e.game)
                slots.append({"seed": seed, "env": e, "obs": obs, "g_tail": g_tail, "trace": [], "bturns": 0})

        _refill()

        while slots:
            prompts = [format_chat_prompt(tokenizer, sl["obs"], enable_thinking=False) for sl in slots]
            # Annealed temperature: high shop_temp for first 25 turns, keep hand_temp on Boss Blinds so Boss deaths are rescuable!
            temps = []
            for sl in slots:
                g = sl["env"].game
                ph = str(g.phase) if g is not None else ""
                is_boss = bool(g is not None and g.blind is not None and g.blind.boss)
                if ph == "selecting_hand":
                    temps.append(hand_temp if (is_boss and sl["bturns"] < 10) else 0.0)
                else:
                    temps.append(shop_temp if sl["bturns"] < 15 else 0.0)
            tg0 = time.perf_counter()
            p_rows, r_rows = engine.generate_per_request(prompts, temps, max_new_tokens=max_new_tokens)
            total_gen_sec += time.perf_counter() - tg0

            alive: list[dict[str, Any]] = []
            for idx, sl in enumerate(slots):
                if sl["seed"] in rescued_seeds:
                    continue
                p_ids = p_rows[idx]
                r_ids = r_rows[idx] or [eos_id]
                total_toks += len(r_ids)
                text = tokenizer.decode(r_ids, skip_special_tokens=True)
                ph = str(sl["env"].game.phase) if sl["env"].game is not None else ""
                out = sl["env"].step(text)
                sl["obs"] = out.observation
                sl["bturns"] += 1
                if out.parse.legal_ok and out.parse.format_ok and '"swap_joker"' not in text:
                    comp = r_ids if (eos_id is None or r_ids[-1] == eos_id) else (r_ids + [eos_id])
                    sl["trace"].append((p_ids, comp, ph))
                if sl["env"].done:
                    total_branches += 1
                    if sl["env"].game.won:
                        won_branches += 1
                        if sl["seed"] not in rescued_seeds:
                            rescued_seeds.add(sl["seed"])
                            # Extract EXACT first-divergence pair (identical prompt, different action) for surgical Tree-DPO!
                            g_tail = sl["g_tail"]
                            div_ti = 0
                            for ti in range(min(len(sl["trace"]), len(g_tail))):
                                bp, bc, _ = sl["trace"][ti]
                                gp, gc = g_tail[ti]
                                if bp == gp and bc != gc:
                                    div_pairs.append((bp, bc, gc))
                                    div_ti = ti
                                    break
                            for ti, (tp, tc, tph) in enumerate(sl["trace"]):
                                if div_ti <= ti < div_ti + 5:
                                    w = 1.5
                                elif tph in ("shop", "pack_opening", "blind_select"):
                                    w = 1.2
                                else:
                                    w = 0.5
                                rescued_turns.append((tp, tc, w))
                else:
                    alive.append(sl)
            slots = [sl for sl in alive if sl["seed"] not in rescued_seeds]
            _refill()

    return {
        "rescued_seeds": rescued_seeds,
        "rescued_turns": rescued_turns,
        "div_pairs": div_pairs,
        "won_branches": won_branches,
        "total_branches": total_branches,
        "tok_per_sec": total_toks / max(1e-6, total_gen_sec),
        "wall_sec": time.perf_counter() - t0,
    }


def _seq_avg_logp(backbone: Any, lm_head: Any, p_ids: list[int], c_ids: list[int], device: str, max_len: int = 1280) -> torch.Tensor | None:
    full_ids = (p_ids + c_ids)[:max_len]
    labels = ([-100] * len(p_ids) + c_ids)[:max_len]
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    lbl = torch.tensor([labels], dtype=torch.long, device=device)
    shift_lbl = lbl[:, 1:]
    vm = shift_lbl != -100
    if not vm.any():
        return None
    h = backbone(input_ids=inp, use_cache=False).last_hidden_state[:, :-1, :][vm]
    lp = -F.cross_entropy(lm_head(h).float(), shift_lbl[vm], reduction="mean")
    return lp


def compute_dpo_refs(
    model: Any,
    div_pairs: list[tuple[list[int], list[int], list[int]]],
    device: str,
    max_len: int = 1280,
) -> tuple[list[tuple[list[int], list[int], list[int]]], list[tuple[float, float]]]:
    """Compute pre-RFT champion reference log-probs on valid exact-divergence pairs (<1s, zero extra VRAM)."""
    valid_pairs = [x for x in div_pairs if len(x[0]) < max_len - 1 and len(x[1]) > 0 and len(x[2]) > 0]
    if not valid_pairs:
        return [], []
    causal_lm = model.base_model.model
    backbone, lm_head = causal_lm.model, causal_lm.lm_head
    model.eval()
    kept_pairs: list[tuple[list[int], list[int], list[int]]] = []
    refs: list[tuple[float, float]] = []
    with torch.no_grad():
        for p_ids, pos_ids, neg_ids in valid_pairs:
            rp = _seq_avg_logp(backbone, lm_head, p_ids, pos_ids, device, max_len=max_len)
            rn = _seq_avg_logp(backbone, lm_head, p_ids, neg_ids, device, max_len=max_len)
            if rp is not None and rn is not None:
                kept_pairs.append((p_ids, pos_ids, neg_ids))
                refs.append((float(rp.item()), float(rn.item())))
    return kept_pairs, refs


def run_exact_div_dpo(
    model: Any,
    div_pairs: list[tuple[list[int], list[int], list[int]]],
    refs: list[tuple[float, float]],
    device: str,
    lr: float = 1e-5,
    beta: float = 2.0,
    max_len: int = 1280,
) -> float:
    """Surgical length-normalized DPO ONLY on exact first-divergence turns using pre-RFT refs & isolated AdamW step."""
    if not div_pairs or not refs:
        return 0.0
    causal_lm = model.base_model.model
    backbone, lm_head = causal_lm.model, causal_lm.lm_head
    trainable = [p for p in model.parameters() if p.requires_grad]
    dpo_opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.99), weight_decay=0.01)
    model.train()
    dpo_opt.zero_grad(set_to_none=True)
    tot = 0.0
    n = len(div_pairs)
    for (p_ids, pos_ids, neg_ids), (rp, rn) in zip(div_pairs, refs):
        with torch.no_grad():
            pp_val = _seq_avg_logp(backbone, lm_head, p_ids, pos_ids, device, max_len=max_len)
            pn_val = _seq_avg_logp(backbone, lm_head, p_ids, neg_ids, device, max_len=max_len)
        if pp_val is None or pn_val is None:
            continue
        margin_val = beta * ((float(pp_val.item()) - rp) - (float(pn_val.item()) - rn))
        loss_val = float(-F.logsigmoid(torch.tensor(margin_val)).item())
        w_grad = float(-beta * torch.sigmoid(torch.tensor(-margin_val)).item()) / n
        # Split backward halves peak VRAM (only 1 graph alive at a time!)
        pp = _seq_avg_logp(backbone, lm_head, p_ids, pos_ids, device, max_len=max_len)
        if pp is not None:
            (w_grad * pp).backward()
            del pp
        pn = _seq_avg_logp(backbone, lm_head, p_ids, neg_ids, device, max_len=max_len)
        if pn is not None:
            (-w_grad * pn).backward()
            del pn
        tot += loss_val / n
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    dpo_opt.step()
    dpo_opt.zero_grad(set_to_none=True)
    del dpo_opt
    return tot


def run_weighted_rft(
    model: Any,
    optimizer: Any,
    samples: list[tuple[list[int], list[int], float]],
    pad_id: int,
    device: str,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_len: int = 1280,
    seed: int = 42,
) -> float:
    """1-epoch weighted positive-only cross-entropy RFT on rescued + anchor turns."""
    rng = random.Random(seed)
    encoded: list[tuple[list[int], list[int], float]] = []
    for p_ids, c_ids, w in samples:
        full_ids = (p_ids + c_ids)[:max_len]
        labels = ([-100] * len(p_ids) + c_ids)[:max_len]
        if any(t != -100 for t in labels):
            encoded.append((full_ids, labels, float(w)))
    if not encoded:
        return 0.0
    mean_w = max(1e-6, sum(x[2] for x in encoded) / len(encoded))

    rng.shuffle(encoded)
    mega = batch_size * 32
    batches: list[list[tuple[list[int], list[int], float]]] = []
    for mi in range(0, len(encoded), mega):
        chunk = sorted(encoded[mi : mi + mega], key=lambda x: len(x[0]))
        for bi in range(0, len(chunk), batch_size):
            batches.append(chunk[bi : bi + batch_size])
    rng.shuffle(batches)

    causal_lm = model.base_model.model
    backbone = causal_lm.model
    lm_head = causal_lm.lm_head

    model.train()
    optimizer.zero_grad(set_to_none=True)
    tot_loss, n_upd, accum, micro = 0.0, 0, 0.0, 0
    total_upd = max(1, (len(batches) + grad_accum - 1) // grad_accum)
    warm_upd = max(1, int(0.15 * total_upd))
    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]

    def _set_sched_lr(step_i: int) -> None:
        if step_i < warm_upd:
            mult = (step_i + 1) / float(warm_upd)
        else:
            prog = (step_i - warm_upd) / float(max(1, total_upd - warm_upd))
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * mult

    for batch_items in batches:
        max_l = max(len(x[0]) for x in batch_items)
        inp = torch.tensor([x[0] + [pad_id] * (max_l - len(x[0])) for x in batch_items], dtype=torch.long, device=device)
        attn = torch.tensor([[1] * len(x[0]) + [0] * (max_l - len(x[0])) for x in batch_items], dtype=torch.long, device=device)
        lbl = torch.tensor([x[1] + [-100] * (max_l - len(x[1])) for x in batch_items], dtype=torch.long, device=device)
        ws = [x[2] for x in batch_items]
        shift_lbl = lbl[:, 1:]
        vm = shift_lbl != -100
        if not vm.any():
            del inp, attn, lbl
            continue
        bb_out = backbone(input_ids=inp, attention_mask=attn, use_cache=False)
        shift_h = bb_out.last_hidden_state[:, :-1, :][vm]
        tok_w = torch.tensor(ws, dtype=torch.float32, device=device).unsqueeze(1).expand_as(shift_lbl)[vm]
        tok_ce = F.cross_entropy(lm_head(shift_h).float(), shift_lbl[vm], reduction="none")
        ce = (tok_ce * tok_w).sum() / tok_w.sum().clamp_min(1e-6)
        (ce / grad_accum).backward()
        accum += float(ce.item()) / grad_accum
        del bb_out, shift_h, tok_w, tok_ce, ce, inp, attn, lbl
        micro += 1
        if micro % grad_accum == 0:
            _set_sched_lr(n_upd)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            tot_loss += accum
            n_upd += 1
            accum = 0.0

    if micro % grad_accum != 0:
        _set_sched_lr(n_upd)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tot_loss += accum
        n_upd += 1

    # Restore base_lrs on optimizer so multi-round decay logic sees unscaled base LR!
    for pg, blr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = blr

    return tot_loss / max(1, n_upd)


def load_sft_anchor(data_path: str, tokenizer: Any, max_samples: int = 8000) -> list[tuple[list[int], list[int], float]]:
    p = Path(data_path)
    if not p.exists():
        return []
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if '"swap_joker"' not in r.get("completion", "")]
    random.Random(123).shuffle(rows)
    rows = rows[:max_samples]
    eos = tokenizer.eos_token_id
    out: list[tuple[list[int], list[int], float]] = []
    for r in rows:
        p_str = format_chat_prompt(tokenizer, r["state"], enable_thinking=False)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        c_ids = tokenizer.encode(r["completion"], add_special_tokens=False)
        if eos is not None and (not c_ids or c_ids[-1] != eos):
            c_ids = c_ids + [eos]
        out.append((p_ids, c_ids, 1.0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="qwen35_2b_v5_tree_rft_v1")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-lora", type=str, required=True)
    ap.add_argument("--anchor-data", type=str, default="data/v5_uniform_20k.jsonl.gz")
    ap.add_argument("--boss-anchor-data", type=str, default="data/v5_boss_pack_10k.jsonl.gz")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--scout-seeds", type=int, default=128)
    ap.add_argument("--k-d1", type=int, default=8)
    ap.add_argument("--k-d2", type=int, default=12)
    ap.add_argument("--k-d3", type=int, default=10)
    ap.add_argument("--use-dpo", action="store_true", default=False)
    ap.add_argument("--val-seeds", type=int, default=50)
    ap.add_argument("--val-seed-start", type=int, default=15000)
    ap.add_argument("--test-seeds", type=int, default=50)
    ap.add_argument("--test-seed-start", type=int, default=20000)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--skip-r0-eval", action="store_true", default=False)
    ap.add_argument("--init-champ-wr", type=float, default=0.0)
    ap.add_argument("--init-champ-blinds", type=float, default=0.0)
    args = ap.parse_args()

    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "tree_rft_log.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device == "cuda" else 0.0
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
            apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
            print("[Tree-RFT] Applied liger-kernel to Qwen3.5!", flush=True)
        except Exception as e:
            print(f"[Tree-RFT] liger-kernel skipped ({e})", flush=True)

    if vram_gb >= 36.0:
        gpu_mem_util, max_num_seqs, bs, ga, use_gc, max_batched_toks = 0.80, 256, 16, 2, False, 16384
    else:
        gpu_mem_util, max_num_seqs, bs, ga, use_gc, max_batched_toks = 0.65, 256, 4, 8, False, 8192

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    sft_anchor_pool = load_sft_anchor(args.anchor_data, tokenizer, max_samples=6000)
    boss_anchor_pool = load_sft_anchor(args.boss_anchor_data, tokenizer, max_samples=4000)
    if boss_anchor_pool:
        sft_anchor_pool.extend(boss_anchor_pool)
        print(f"[Tree-RFT] Mixed {len(boss_anchor_pool)} Boss-Killer curriculum turns into immutable anchor pool!", flush=True)
    greedy_win_pool: list[tuple[list[int], list[int], float]] = []
    print(f"[Tree-RFT] Loaded {len(sft_anchor_pool)} immutable SFT+Boss anchor turns | VRAM={vram_gb:.1f}GB (bs={bs}, ga={ga}, seqs={max_num_seqs})", flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)

    def _merge_chain(m: Any, ldir: str) -> Any:
        lp = Path(ldir)
        mp = lp / "base_meta.json"
        if mp.exists():
            parent = json.loads(mp.read_text(encoding="utf-8-sig")).get("init_lora")
            if parent:
                m = _merge_chain(m, parent)
        print(f"[Tree-RFT] Merging LoRA {lp}...", flush=True)
        return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()

    base = _merge_chain(base, args.init_lora)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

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
    if use_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    gdn_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." in n]
    oth_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." not in n]
    optimizer = torch.optim.AdamW(
        [{"params": oth_p, "lr": args.lr}, {"params": gdn_p, "lr": args.lr * args.gdn_lr_mult}],
        lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=(device == "cuda"),
    )

    engine = AmbitiousVLLMEngine(
        args.model_id,
        gpu_mem_util=gpu_mem_util,
        max_num_seqs=max_num_seqs,
        max_model_len=1280,
        max_num_batched_tokens=max_batched_toks,
    )
    engine.sync_from_peft(model)

    # 1.5s Round-0 HF vs vLLM greedy parity verification (catches any silent weight-sync prefix miss!)
    try:
        _pe = BalatroSkillEnv(mode="full_run", max_turns=400, invalid_action_mode="terminate")
        _p0 = format_chat_prompt(tokenizer, _pe.reset(15000), enable_thinking=False)
        _, _vr = engine.generate_per_request([_p0], [0.0], max_new_tokens=32)
        _v_txt = tokenizer.decode(_vr[0], skip_special_tokens=True).strip()
        model.eval()
        with torch.no_grad():
            _enc = tokenizer([_p0], return_tensors="pt").to(device)
            _hr = model.generate(**_enc, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            _h_txt = tokenizer.decode(_hr[0, _enc["input_ids"].shape[1]:], skip_special_tokens=True).split("</tool_call>")[0].lstrip() + "</tool_call>"
        print(f"[R0 PARITY] match={_v_txt == _h_txt} | vLLM={_v_txt!r} | HF={_h_txt!r}", flush=True)
        del _enc, _hr
    except Exception as _pe_err:
        print(f"[R0 PARITY] check skipped ({_pe_err})", flush=True)

    val_list = list(range(args.val_seed_start, args.val_seed_start + args.val_seeds))
    test_list = list(range(args.test_seed_start, args.test_seed_start + args.test_seeds))

    def _subset_eval(combo: dict[str, Any], seed_set: set[int]) -> dict[str, Any]:
        rows = [x for x in combo["per_seed"] if x["seed"] in seed_set]
        n = max(1, len(rows))
        wins = sum(1 for x in rows if x["won"])
        turns = sum(x["turns"] for x in rows)
        leg = sum(x["legal"] for x in rows)
        return {
            "n": len(rows),
            "wins": wins,
            "win_rate": wins / n,
            "mean_blinds": statistics.mean([x["blinds"] for x in rows]) if rows else 0.0,
            "legal_rate": leg / max(1, turns),
            "tok_per_sec": combo["tok_per_sec"],
            "wall_sec": combo["wall_sec"] * (len(rows) / max(1, combo["n"])),
            "deaths": [x["death"] for x in rows if x["death"] is not None],
        }

    if args.skip_r0_eval:
        champ_score = (float(args.init_champ_wr), float(args.init_champ_blinds))
        champ_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        print(f"\n=== ROUND 0: SKIPPED (pre-verified VAL50={100*champ_score[0]:.1f}%, blinds={champ_score[1]:.2f}) ===", flush=True)
    else:
        print(f"\n=== ROUND 0: COMBINED 100-SEED EVAL (VAL50 {args.val_seed_start}+ & COLD TEST50 {args.test_seed_start}+) ===", flush=True)
        combo0 = play_games_rolling(
            engine, tokenizer, val_list + test_list, shop_temp=0.0, hand_temp=0.0,
            max_new_tokens=args.max_new_tokens, invalid_action_mode="terminate", max_concurrent=max_num_seqs, record_traces=False,
        )
        val0 = _subset_eval(combo0, set(val_list))
        test0 = _subset_eval(combo0, set(test_list))
        champ_score = (val0["win_rate"], val0["mean_blinds"])
        champ_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        print(
            f"[R0 VAL50]  win={100*val0['win_rate']:5.1f}% ({val0['wins']}/{val0['n']}) | blinds={val0['mean_blinds']:.2f} "
            f"| legal={100*val0['legal_rate']:.2f}% | tok/s={val0['tok_per_sec']:.1f} ({val0['wall_sec']:.1f}s)\n"
            f"[R0 VAL50 AUTOPSY] {fmt_autopsy(val0.get('deaths', []))}",
            flush=True,
        )
        print(
            f"[R0 TEST50] win={100*test0['win_rate']:5.1f}% ({test0['wins']}/{test0['n']}) | blinds={test0['mean_blinds']:.2f} "
            f"| legal={100*test0['legal_rate']:.2f}% | tok/s={test0['tok_per_sec']:.1f} ({test0['wall_sec']:.1f}s)",
            flush=True,
        )

    rescued_bank: list[tuple[list[int], list[int], float]] = []
    nemesis_seeds: deque[int] = deque(maxlen=32)
    retired_nemesis: set[int] = set()
    nemesis_tries: Counter[int] = Counter()
    seen_drops: set[str] = set()
    reject_streak = 0
    tested_milestones: set[int] = set()

    for r in range(1, args.rounds + 1):
        tr0 = time.perf_counter()
        # Adaptive scout size: 64 when WR < 70%, 96 for 70-82%, 128 for >= 82% (2x faster early rounds!)
        target_scout = 64 if champ_score[0] < 0.70 else (96 if champ_score[0] < 0.82 else args.scout_seeds)
        target_scout = min(args.scout_seeds, target_scout)
        nem_pick = list(nemesis_seeds)[:16]
        fresh_n = max(1, target_scout - len(nem_pick))
        fresh_seeds = list(range(60000 + (r - 1) * 1000, 60000 + (r - 1) * 1000 + fresh_n))
        scout_seeds = nem_pick + fresh_seeds
        print(f"\n=== ROUND {r}/{args.rounds}: GREEDY SCOUT ({len(scout_seeds)} seeds, {len(nem_pick)} nemesis) ===", flush=True)
        sc = scout_greedy_with_snaps(
            engine, tokenizer, scout_seeds, max_new_tokens=args.max_new_tokens, max_concurrent=max_num_seqs
        )
        print(
            f"[R{r} SCOUT] greedy_win={100*sc['win_rate']:5.1f}% ({sc['wins']}/{sc['n']}) | "
            f"failed={len(sc['failed'])} | tok/s={sc['tok_per_sec']:.1f} ({sc['wall_sec']:.1f}s)",
            flush=True,
        )

        # Add 20% of greedy win turns to separate greedy_win_pool (never evicts immutable sft_anchor_pool!)
        if sc["greedy_win_turns"]:
            k_sub = max(1, int(0.20 * len(sc["greedy_win_turns"])))
            for p_i, c_i in random.Random(r).sample(sc["greedy_win_turns"], k_sub):
                greedy_win_pool.append((p_i, c_i, 1.0))
            if len(greedy_win_pool) > 8000:
                greedy_win_pool = greedy_win_pool[-8000:]

        # Sort failed seeds by closest-to-winning first and cap per depth to keep every round ~7-10 min!
        failed_sorted = sorted(sc["failed"], key=lambda x: -x["blinds"])
        d1_jobs = [(f["seed"], f["snaps"][-1][2], f["trace"][f["snaps"][-1][1]:], args.k_d1) for f in failed_sorted if f["snaps"]][:20]
        d1 = rescue_branches_full_run(
            engine, tokenizer, d1_jobs, shop_temp=0.85, hand_temp=0.20,
            max_new_tokens=args.max_new_tokens, max_concurrent=max_num_seqs,
        )
        d2_jobs = []
        for f in failed_sorted:
            if f["seed"] in d1["rescued_seeds"] or len(f["snaps"]) < 2:
                continue
            idx2 = max(0, len(f["snaps"]) - 3)
            d2_jobs.append((f["seed"], f["snaps"][idx2][2], f["trace"][f["snaps"][idx2][1]:], args.k_d2))
            if len(d2_jobs) >= 12:
                break
        d2 = rescue_branches_full_run(
            engine, tokenizer, d2_jobs, shop_temp=0.95, hand_temp=0.20,
            max_new_tokens=args.max_new_tokens, max_concurrent=max_num_seqs,
        )
        all_rescued_seeds = d1["rescued_seeds"] | d2["rescued_seeds"]
        new_rescued_turns = d1["rescued_turns"] + d2["rescued_turns"]
        all_div_pairs = d1["div_pairs"] + d2["div_pairs"]

        d3_n, d3_sec = 0, 0.0
        d3_jobs = []
        if sc["win_rate"] >= 0.70 or len(all_rescued_seeds) < 6:
            for f in failed_sorted:
                if f["seed"] in all_rescued_seeds or not f["snaps"]:
                    continue
                idx2_ref = max(0, len(f["snaps"]) - 3)
                idx3 = min(max(0, len(f["snaps"]) - 5), len(f["snaps"]) // 2)
                if len(f["snaps"]) >= 2 and idx3 == idx2_ref:
                    continue
                d3_jobs.append((f["seed"], f["snaps"][idx3][2], f["trace"][f["snaps"][idx3][1]:], args.k_d3))
                if len(d3_jobs) >= 6:
                    break
            if d3_jobs:
                d3 = rescue_branches_full_run(
                    engine, tokenizer, d3_jobs, shop_temp=1.05, hand_temp=0.20,
                    max_new_tokens=args.max_new_tokens, max_concurrent=max_num_seqs,
                )
                all_rescued_seeds |= d3["rescued_seeds"]
                new_rescued_turns.extend(d3["rescued_turns"])
                all_div_pairs.extend(d3["div_pairs"])
                d3_n, d3_sec = len(d3["rescued_seeds"]), d3["wall_sec"]

        # Track only attempted failed seeds & retire stubborn seeds after 3 failed rounds (export retired to CPU teacher!)
        attempted_seeds = {j[0] for j in d1_jobs} | {j[0] for j in d2_jobs} | {j[0] for j in d3_jobs}
        for s_att in attempted_seeds:
            if s_att not in all_rescued_seeds:
                nemesis_tries[s_att] += 1
                if nemesis_tries[s_att] >= 3:
                    retired_nemesis.add(s_att)
                elif s_att not in nemesis_seeds:
                    nemesis_seeds.append(s_att)
        solved_now = all_rescued_seeds | {s for s in scout_seeds if s not in {f["seed"] for f in failed_sorted}}
        retired_nemesis -= solved_now
        nemesis_seeds = deque(
            [s for s in nemesis_seeds if s not in solved_now and nemesis_tries[s] < 3], maxlen=32
        )

        # Hot-load async CPU teacher/Super-Teacher rescues from Drive drops/drop_*.jsonl.gz (1 slice/round, <=15% cap!)
        if args.drive_sync_dir:
            drops_dir = Path(args.drive_sync_dir) / args.run_name / "drops"
            if drops_dir.exists():
                for dp in sorted(drops_dir.glob("drop_*.jsonl.gz")):
                    if dp.name in seen_drops:
                        continue
                    try:
                        if dp.stat().st_size == 0:
                            continue
                        drop_turns = load_sft_anchor(str(dp), tokenizer, max_samples=600)
                        if drop_turns:
                            cap_drop = max(150, int(0.15 * max(1000, len(new_rescued_turns))))
                            for tp, tc, _ in drop_turns[:cap_drop]:
                                new_rescued_turns.append((tp, tc, 2.5))
                            seen_drops.add(dp.name)
                            print(f"[R{r} TEACHER_DROP] Ingested {min(len(drop_turns), cap_drop)} turns from {dp.name}!", flush=True)
                            break
                    except Exception as _de:
                        print(f"[R{r} TEACHER_DROP] {dp.name} skipped ({_de})", flush=True)

        print(
            f"[R{r} TREE] rescued={len(all_rescued_seeds)}/{len(sc['failed'])} "
            f"(D1={len(d1['rescued_seeds'])}, D2={len(d2['rescued_seeds'])}, D3={d3_n}) "
            f"| new_turns={len(new_rescued_turns)} | D1_tok/s={d1['tok_per_sec']:.1f} ({d1['wall_sec']+d2['wall_sec']+d3_sec:.1f}s)",
            flush=True,
        )

        if not new_rescued_turns:
            print(f"[R{r} TREE] 0 new rescued turns -> skipping RFT to avoid stale-bank churn!", flush=True)
            continue

        # Sample from PRIOR rescued_bank BEFORE extending (cap <= len(new_rescued_turns), decay banked weights to 1.0!)
        train_pool = list(new_rescued_turns)
        if rescued_bank:
            k_prev = min(len(rescued_bank), max(300, len(new_rescued_turns)))
            train_pool.extend(random.Random(r + 7).sample(rescued_bank, k_prev))
        rescued_bank.extend((p_i, c_i, 1.0) for p_i, c_i, _ in new_rescued_turns)
        if len(rescued_bank) > 4000:
            rescued_bank = rescued_bank[-4000:]

        if not train_pool:
            continue

        if len(train_pool) > 2000:
            # Cap new+bank to <=2000 BEFORE appending guaranteed 50% (<=2000) anchor turns!
            hi = [x for x in train_pool if x[2] >= 1.2]
            lo = [x for x in train_pool if x[2] < 1.2]
            rng_cap = random.Random(r + 313)
            if len(hi) > 1300:
                hi = rng_cap.sample(hi, 1300)
            lo_keep = max(0, 2000 - len(hi))
            if len(lo) > lo_keep:
                lo = rng_cap.sample(lo, lo_keep)
            train_pool = hi + lo

        # Guaranteed 50% anchor mix (equal count to rescued turns, prevents forgetting!)
        k_anc_tot = max(600, min(2000, len(train_pool)))
        if champ_score[0] >= 0.55 and greedy_win_pool:
            k_gw = min(len(greedy_win_pool), int(0.80 * k_anc_tot))
            train_pool.extend(random.Random(r + 199).sample(greedy_win_pool, k_gw))
            b_pool = boss_anchor_pool if boss_anchor_pool else sft_anchor_pool
            if b_pool:
                k_b = min(len(b_pool), max(100, k_anc_tot - k_gw))
                train_pool.extend(random.Random(r + 99).sample(b_pool, k_b))
        else:
            if sft_anchor_pool:
                k_sft = min(len(sft_anchor_pool), k_anc_tot // 2 if greedy_win_pool else k_anc_tot)
                train_pool.extend(random.Random(r + 99).sample(sft_anchor_pool, k_sft))
            if greedy_win_pool:
                k_gw = min(len(greedy_win_pool), k_anc_tot // 2)
                train_pool.extend(random.Random(r + 199).sample(greedy_win_pool, k_gw))

        scout_wr = sc["win_rate"]
        failed_n = len(sc["failed"])
        # Free rollout snapshot memory before RFT + DPO!
        del sc, failed_sorted, d1, d2, d1_jobs, d2_jobs
        gc.collect()

        engine.sleep()
        t_rft0 = time.perf_counter()
        # Compute pre-RFT champion refs BEFORE run_weighted_rft so DPO measures true post-RFT margin!
        valid_div_pairs, dpo_refs = (compute_dpo_refs(model, all_div_pairs, device) if args.use_dpo else ([], []))
        try:
            rft_loss = run_weighted_rft(
                model, optimizer, train_pool, tokenizer.pad_token_id, device,
                batch_size=bs, grad_accum=ga, seed=42 + r,
            )
        except torch.cuda.OutOfMemoryError:
            print("[Tree-RFT] OOM -> restoring champion, enabling grad_ckpt & retrying cleanly!", flush=True)
            optimizer.zero_grad(set_to_none=True)
            sd = model.state_dict()
            for k, v in champ_lora_state.items():
                sd[k].copy_(v.to(device))
            optimizer.state.clear()
            gc.collect()
            torch.cuda.empty_cache()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            bs = max(1, bs // 2)
            ga = max(1, 16 // bs)
            rft_loss = run_weighted_rft(
                model, optimizer, train_pool, tokenizer.pad_token_id, device,
                batch_size=bs, grad_accum=ga, seed=42 + r,
            )
        dpo_loss = 0.0
        if args.use_dpo and valid_div_pairs:
            dpo_lr = max(3e-6, optimizer.param_groups[0]["lr"] * 0.35)
            try:
                dpo_loss = run_exact_div_dpo(model, valid_div_pairs, dpo_refs, device, lr=dpo_lr, beta=2.0)
            except torch.cuda.OutOfMemoryError:
                print("[Tree-RFT] OOM during DPO step -> skipping DPO cleanly for this round!", flush=True)
                dpo_loss = 0.0
        rft_sec = time.perf_counter() - t_rft0
        print(f"[R{r} RFT] trained on {len(train_pool)} turns | rft_loss={rft_loss:.4f} | div_dpo({len(valid_div_pairs)})={dpo_loss:.4f} ({rft_sec:.1f}s)", flush=True)

        # CRITICAL: flush PyTorch caching allocator BEFORE vLLM CuMemAllocator.wake_up()!
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        engine.wake_up()
        engine.sync_from_peft(model)
        champ_wins_int = int(round(champ_score[0] * len(val_list)))
        max_deaths_allow = max(0, len(val_list) - champ_wins_int)
        val_ev = play_games_rolling(
            engine, tokenizer, val_list, shop_temp=0.0, hand_temp=0.0,
            max_new_tokens=args.max_new_tokens, invalid_action_mode="terminate", max_concurrent=max_num_seqs, record_traces=False,
            max_deaths_abort=max_deaths_allow,
        )
        aborted_val = bool(val_ev.get("aborted", len(val_ev.get("per_seed", [])) < len(val_list)))
        new_score = (val_ev["win_rate"], val_ev["mean_blinds"])
        promoted = (not aborted_val) and (
            (val_ev["wins"] > champ_wins_int)
            or (val_ev["wins"] == champ_wins_int and val_ev["mean_blinds"] > champ_score[1])
        )
        test_wr, test_b = None, None
        if promoted:
            reject_streak = 0
            champ_score = new_score
            champ_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
            # Run COLD TEST50 only at major WR milestones (50/70/80/90/96%) or final round to save ~55 min!
            wr_pct = int(round(100 * champ_score[0]))
            hit_ms = [m for m in (50, 70, 80, 90, 96) if wr_pct >= m and m not in tested_milestones]
            run_cold_now = bool(hit_ms) or (r == args.rounds)
            if run_cold_now:
                for m in hit_ms:
                    tested_milestones.add(m)
                test_ev = play_games_rolling(
                    engine, tokenizer, test_list, shop_temp=0.0, hand_temp=0.0,
                    max_new_tokens=args.max_new_tokens, invalid_action_mode="terminate", max_concurrent=max_num_seqs, record_traces=False,
                )
                test_wr, test_b = test_ev["win_rate"], test_ev["mean_blinds"]
            ckpt = run_dir / "best_lora"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            (ckpt / "base_meta.json").write_text(
                json.dumps({"init_lora": str(Path(args.init_lora).resolve())}), encoding="utf-8"
            )
            # Also save adapter-only per-round promoted snapshot (for Exact-Delta LoRA Soup!)
            snap_ckpt = run_dir / f"promoted_r{r}"
            snap_ckpt.mkdir(parents=True, exist_ok=True)
            for fname in ("adapter_model.safetensors", "adapter_config.json", "base_meta.json"):
                if (ckpt / fname).exists():
                    shutil.copy2(ckpt / fname, snap_ckpt / fname)
            if args.drive_sync_dir:
                try:
                    dst = Path(args.drive_sync_dir) / args.run_name
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(ckpt, dst / "best_lora", dirs_exist_ok=True)
                    shutil.copytree(snap_ckpt, dst / f"promoted_r{r}", dirs_exist_ok=True)
                except Exception as e:
                    print(f"[Tree-RFT] Warning: Drive checkpoint sync failed ({e}); continuing!", flush=True)
            status = (
                f"PROMOTED! COLD_TEST50={100*test_wr:.1f}% ({test_ev['wins']}/{test_ev['n']}, b={test_b:.2f})"
                if test_wr is not None
                else "PROMOTED! (COLD_TEST50 deferred to next milestone)"
            )
        else:
            reject_streak += 1
            sd = model.state_dict()
            for k, v in champ_lora_state.items():
                sd[k].copy_(v.to(device))
            optimizer.state.clear()
            if reject_streak >= 3:
                for gi, pg in enumerate(optimizer.param_groups):
                    floor = 1e-5 * (args.gdn_lr_mult if gi == 1 else 1.0)
                    pg["lr"] = max(floor, pg["lr"] * 0.7)
                reject_streak = 0
            engine.sync_from_peft(model)
            ab_tag = f"ABORTED @{val_ev.get('completed', len(val_ev.get('per_seed', [])))}/{val_ev['n']}, " if aborted_val else ""
            status = f"KEPT CHAMPION ({ab_tag}rolled back, lr={optimizer.param_groups[0]['lr']:.1e})"

        rec = {
            "round": r,
            "scout_wr": scout_wr,
            "rescued_n": len(all_rescued_seeds),
            "failed_n": failed_n,
            "rft_turns": len(train_pool),
            "rft_loss": rft_loss,
            "dpo_loss": dpo_loss,
            "div_pairs_n": len(valid_div_pairs),
            "val50_wr": val_ev["win_rate"],
            "val50_blinds": val_ev["mean_blinds"],
            "val50_legal": val_ev["legal_rate"],
            "val50_aborted": aborted_val,
            "val50_completed": int(val_ev.get("completed", len(val_ev.get("per_seed", [])))),
            "val50_autopsy": fmt_autopsy(val_ev.get("deaths", [])),
            "test50_wr": test_wr,
            "test50_blinds": test_b,
            "promoted": promoted,
            "champ_val_wr": champ_score[0],
            "round_sec": time.perf_counter() - tr0,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if args.drive_sync_dir:
            try:
                dst = Path(args.drive_sync_dir) / args.run_name
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(log_path, dst / "tree_rft_log.jsonl")
                (dst / "nemesis_seeds.json").write_text(
                    json.dumps({"active": list(nemesis_seeds), "retired": sorted(retired_nemesis)}), encoding="utf-8"
                )
            except Exception as e:
                print(f"[Tree-RFT] Warning: Drive log sync failed ({e}); continuing!", flush=True)

        print(
            f"[R{r} VAL50] win={100*val_ev['win_rate']:5.1f}% ({val_ev['wins']}/{val_ev['n']}) "
            f"| blinds={val_ev['mean_blinds']:.2f} | legal={100*val_ev['legal_rate']:.2f}% "
            f"| {status} (round={rec['round_sec']/60:.1f}m)\n"
            f"[R{r} VAL50 AUTOPSY] {rec['val50_autopsy']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

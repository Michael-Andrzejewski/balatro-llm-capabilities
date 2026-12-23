"""Cycle 160 (192): High-Volume `B=24` All-Phase Dr. GRPO RL (`G=4` x `24` Seeds = 96 Episodes/Round!) on `c159`!

Uses the full 95 GB Blackwell G4 (`B=24` CUDAGraphs in `worker_35b_v8h.py` + `bs=2` completion-only `lm_head` +
75-token computational scratchpad at `max_new=192`) to run **~10-minute 96-episode All-Phase Dr. GRPO rounds**
with an automatic monotonic champion ratchet on 16 unseen cold seeds (`BENCHMRK, VAL01..VAL15`)!

Reward per episode (strictly outcome-based, zero external bots):
  `R = blinds_beaten + (12.0 if won_ante8 else 0.0) - (2.0 if termination_reason == "forfeit" else 0.0)`
Advantage (Dr. GRPO — unnormalized group-centered, zero std-division bias):
  `A_i = clip(R_i - mean(R_group), -4.0, +4.0)` across `G=4` trajectories on the EXACT same seed!
Update (strictly Layer-Gated `L16..L36`, `L00..L15`, `L37..L39`, and `o_proj` FROZEN):
  `loss = -A_i * avg_logp_pol + beta_kl * (avg_logp_pol - avg_logp_ref)^2` (plus mild SFT anchor on `A_i > 0`!)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.human_balatro_env import HumanBalatroEnv, SYSTEM_PROMPT
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.run_c145_oracle_rft_ante8 import CACHE_DIR, E6_PT, GF_PT, GM3_PT, GT2_PT, _kill_resident_worker
from src.run_c153_dagger_recovery import _apply_delta_pt_inplace

C159_PT = "/content/wsp_work/checkpoints/c159_comp_scratchpad/c159_comp_6400_raw.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c160_b24_grpo_rl")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RL_LAYERS = list(range(16, 37))  # Strict L16..L36 layer gating!


def _phase_temp(env: HumanBalatroEnv, t_shop: float, t_combat: float) -> float:
    ph = str((env.player_view or {}).get("phase") or "")
    return t_shop if ph in ("shop", "pack_opening", "blind_select") else t_combat


def rollout_grpo_groups(
    base_pts: list[str],
    seeds: list[str],
    group_size: int = 4,
    t_shop: float = 0.65,
    t_combat: float = 0.35,
    max_new_tokens: int = 192,
    max_turns: int = 360,
    batch_size: int = 24,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run `len(seeds) * group_size` episodes in B=24 CUDAGraph batches and return advantage-labeled turns."""
    t0 = time.perf_counter()
    jobs = [(s, g_i) for s in seeds for g_i in range(group_size)]
    by_seed: dict[str, list[dict[str, Any]]] = {s: [] for s in seeds}

    for st in range(0, len(jobs), batch_size):
        chunk = jobs[st : st + batch_size]
        slots = []
        for s, g_i in chunk:
            env = HumanBalatroEnv(
                back="b_red", stake=1, endless=True,
                max_turns=max_turns, invalid_action_mode="retry_then_forfeit",
                auto_advance_cashout=True, enable_macros=True, enable_thinking=True,
            )
            obs = env.reset(seed=s, run_id=f"grpo_{s}_g{g_i}")
            slots.append({"seed": s, "g_i": g_i, "env": env, "obs": obs, "turns": []})

        while True:
            active = [sl for sl in slots if not sl["env"].done and not sl["env"].won_ante8]
            if not active:
                break
            items = []
            obs_snap = []
            for idx, sl in enumerate(active):
                obs_snap.append(sl["obs"])
                items.append({
                    "id": f"g{idx}",
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": sl["obs"],
                    "temperature": _phase_temp(sl["env"], t_shop, t_combat),
                })
            out_map = call({
                "cmd": "generate_batch", "items": items, "edit_pts": base_pts,
                "enable_thinking": True, "max_new_tokens": max_new_tokens, "batch_size": batch_size,
            }, 600)["result"]["outputs"]

            for idx, sl in enumerate(active):
                raw = str(out_map.get(f"g{idx}") or "")
                out = sl["env"].step(raw)
                if "</think>" in raw and "<tool_call>" in raw:
                    clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                    if 25 <= len(clean) <= 1200:
                        sl["turns"].append((obs_snap[idx], clean, bool(out.legal_ok)))
                sl["obs"] = out.observation

        for sl in slots:
            sm = sl["env"].finalize_episode()
            rew = float(sm.blinds_beaten) + (12.0 if sm.won_ante8 else 0.0) - (2.0 if sm.termination_reason == "forfeit" else 0.0)
            by_seed[sl["seed"]].append({
                "blinds": int(sm.blinds_beaten), "won8": bool(sm.won_ante8),
                "term": str(sm.termination_reason), "rew": rew, "turns": sl["turns"],
            })

    samples: list[dict[str, Any]] = []
    all_blinds: list[int] = []
    n_wins = 0
    n_active_groups = 0

    for s, eps in by_seed.items():
        if not eps:
            continue
        rews = [e["rew"] for e in eps]
        all_blinds.extend(e["blinds"] for e in eps)
        n_wins += sum(1 for e in eps if e["won8"])
        if max(rews) - min(rews) < 0.5:
            continue  # Zero group variance -> skip!
        n_active_groups += 1
        mean_r = statistics.mean(rews)
        for e in eps:
            adv = max(-4.0, min(4.0, e["rew"] - mean_r))
            if abs(adv) < 0.25:
                continue
            # Keep up to 24 evenly spaced turns per episode so long runs don't dominate memory/steps
            tr = [t for t in e["turns"] if (t[2] or adv < 0.0)]
            if len(tr) > 24:
                step_k = len(tr) / 24.0
                tr = [tr[int(i * step_k)] for i in range(24)]
            for obs, comp, _leg in tr:
                samples.append({"obs": obs, "comp": comp, "adv": adv})

    random.Random(160).shuffle(samples)
    stats = {
        "n_eps": len(all_blinds), "mean_blinds": round(statistics.mean(all_blinds) if all_blinds else 0.0, 2),
        "max_blinds": max(all_blinds) if all_blinds else 0, "wins": n_wins,
        "active_groups": n_active_groups, "n_samples": len(samples),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"  [B=24 DR.GRPO ROLLOUT] {stats}", flush=True)
    return samples[:800], stats


def _seq_avg_logp(model: nn.Module, p_ids: list[int], c_ids: list[int], max_len: int = 2400) -> tuple[torch.Tensor, torch.Tensor]:
    full = (p_ids + c_ids)[:max_len]
    p_len = min(len(p_ids), len(full) - 1)
    inp = torch.tensor([full], dtype=torch.long, device="cuda:0")
    hs = model.model(input_ids=inp, use_cache=False).last_hidden_state
    comp_hs = hs[:, p_len - 1 : -1, :]
    targets = inp[:, p_len:]
    logits = model.lm_head(comp_hs).float()
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    return -nll, nll


def eval_16_cold(base_pts: list[str], tag: str, max_new_tokens: int = 192) -> dict[str, Any]:
    all_16 = ["BENCHMRK"] + [f"VAL{i:02d}" for i in range(1, 16)]
    r = call({
        "cmd": "episode_batch", "seeds": all_16, "run_prefix": f"{tag}_all16", "edit_pts": base_pts,
        "enable_thinking": True, "max_new_tokens": max_new_tokens, "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)["result"]
    all_eps = r.get("episodes", [])
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in all_eps)
    n_won8 = sum(1 for e in all_eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in all_eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in all_eps)
    n_forf = sum(1 for e in all_eps if e.get("termination_reason") == "forfeit")
    print(f"  >>> [16-SEED {tag}] TOT={tot_b} ({tot_b/len(all_eps):.2f}/seed) | won_ante8={n_won8}/{len(all_eps)} | legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.2f}%) | forfeits={n_forf}/{len(all_eps)}", flush=True)
    for e in all_eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    leaks = []
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": base_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        leaks.append(bool(el))
        print(f"  [ENG_LEAK {tag} think={thk}] leak={el}", flush=True)
    return {"tot_b": tot_b, "won8": n_won8, "forfeits": n_forf, "leak": any(leaks)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", type=str, default=C159_PT)
    ap.add_argument("--init-won8", type=int, default=0)
    ap.add_argument("--init-blinds", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seeds-per-round", type=int, default=24)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--tag", type=str, default="c160_grpo")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    champ_pt = args.init_pt
    champ_score = (int(args.init_won8), int(args.init_blinds))  # (won8, tot_b) seeded from init champion!

    for rnd in range(1, args.rounds + 1):
        print(f"\n================ {args.tag.upper()} ROUND {rnd}/{args.rounds} | champ={Path(champ_pt).name} ================", flush=True)
        _kill_resident_worker()
        restart_worker_v5()
        pong = call({"cmd": "ping"}, 30)["result"]
        assert "v8h" in str(pong.get("version", "")) or "v8g" in str(pong.get("version", "")), f"Need v8g/v8h, got {pong}"

        seeds = [f"TRN{9000 + (rnd - 1) * 100 + i}" for i in range(args.seeds_per_round)]
        samples, _st = rollout_grpo_groups(
            gf_only + [champ_pt], seeds, group_size=args.group_size,
            max_new_tokens=args.max_new_tokens, batch_size=24,
        )
        if len(samples) < 32:
            print(f"  [ROUND {rnd}] Too few samples ({len(samples)}); skipping update.", flush=True)
            continue

        _kill_resident_worker()
        model_dir = _resolve_model_dir()
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        for p in model.parameters():
            p.requires_grad_(False)
        for pt_path in gf_only:
            _apply_delta_pt_inplace(model, pt_path)
        init_deltas = _apply_delta_pt_inplace(model, champ_pt)

        # Cache reference avg_logp under champion
        enc = []
        model.eval()
        with torch.no_grad():
            for sm in samples:
                p_str = tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sm["obs"]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=True,
                )
                p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
                c_ids = tok(sm["comp"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
                if len(p_ids) + len(c_ids) > 2400 or len(c_ids) < 5:
                    continue
                ref_lp, _ = _seq_avg_logp(model, p_ids, c_ids)
                enc.append((p_ids, c_ids, float(sm["adv"]), float(ref_lp.item())))

        lora_mods: dict[str, LoRADownProj] = {}
        sh_params, gdn_params = [], []
        for li in RL_LAYERS:
            blk = model.model.layers[li]
            for attr in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(blk.mlp.shared_expert, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=16)
                    setattr(blk.mlp.shared_expert, attr, w)
                    lora_mods[f"model.layers.{li}.mlp.shared_expert.{attr}.weight"] = w
                    sh_params.extend([w.A, w.B])
            if hasattr(blk, "linear_attn") and blk.linear_attn is not None:
                for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    lin = getattr(blk.linear_attn, attr, None)
                    if isinstance(lin, nn.Linear):
                        w = LoRADownProj(lin, r=16)
                        setattr(blk.linear_attn, attr, w)
                        lora_mods[f"model.layers.{li}.linear_attn.{attr}.weight"] = w
                        gdn_params.extend([w.A, w.B])
            if hasattr(blk, "self_attn") and blk.self_attn is not None:
                for attr in ("q_proj", "k_proj", "v_proj"):
                    lin = getattr(blk.self_attn, attr, None)
                    if isinstance(lin, nn.Linear):
                        w = LoRADownProj(lin, r=8)
                        setattr(blk.self_attn, attr, w)
                        lora_mods[f"model.layers.{li}.self_attn.{attr}.weight"] = w
                        gdn_params.extend([w.A, w.B])

        opt = torch.optim.AdamW([
            {"params": sh_params, "lr": 1.2e-5, "weight_decay": 0.01},
            {"params": gdn_params, "lr": 6.0e-6, "weight_decay": 0.01},
        ])
        all_params = sh_params + gdn_params
        grad_accum = 8
        beta_kl = 0.02

        model.train()
        opt.zero_grad(set_to_none=True)
        t_tr = time.perf_counter()
        loss_sum, micro = 0.0, 0
        for idx, (p_ids, c_ids, adv, ref_lp) in enumerate(enc):
            pol_lp, nll = _seq_avg_logp(model, p_ids, c_ids)
            kl_pen = beta_kl * (pol_lp - ref_lp).pow(2)
            # Clipped PPO / Dr. GRPO surrogate (prevents negative-advantage pol_lp -> -inf explosion!)
            log_ratio = (pol_lp - ref_lp).clamp(-2.0, 2.0)
            ratio = torch.exp(log_ratio)
            pg_loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv) + kl_pen + (0.15 * nll if adv > 0.0 else 0.0)
            (pg_loss / grad_accum).backward()
            loss_sum += float(pg_loss.item())
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if (micro // grad_accum) % 25 == 0:
                    print(f"  [R{rnd} step {micro//grad_accum:3d}/{len(enc)//grad_accum}] loss={loss_sum/micro:.4f} dt={time.perf_counter()-t_tr:.1f}s", flush=True)
        if micro % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        merged: dict[str, torch.Tensor] = {k: v.clone() for k, v in init_deltas.items()}
        for kw, mod in lora_mods.items():
            dw = mod.delta_weight().cpu().float()
            merged[kw] = (merged[kw].float() + dw).bfloat16() if kw in merged else dw.bfloat16()
        cand_pt = str(OUT_DIR / f"{args.tag}_r{rnd}_merged.pt")
        torch.save({"deltas": merged, "meta": {"round": rnd, "samples": len(enc)}}, cand_pt)

        del model, opt, lora_mods, sh_params, gdn_params
        gc.collect()
        torch.cuda.empty_cache()

        restart_worker_v5()
        ev = eval_16_cold(gf_only + [cand_pt], f"{args.tag}_r{rnd}", max_new_tokens=args.max_new_tokens)
        sc = (ev["won8"], ev["tot_b"])
        if (not ev["leak"]) and sc >= champ_score:
            print(f"  >>> [RATCHET ACCEPT R{rnd}] {sc} >= {champ_score} -> promoting {Path(cand_pt).name}!", flush=True)
            champ_pt = cand_pt
            champ_score = sc
        else:
            print(f"  >>> [RATCHET REJECT R{rnd}] {sc} < {champ_score} (leak={ev['leak']}) -> keeping {Path(champ_pt).name}", flush=True)

    print(f"\n[DONE {args.tag}] best_champ={champ_pt} best_score={champ_score} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

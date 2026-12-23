"""Cycle 153 (180): On-Policy DAgger + Error-Recovery + Ante 1-2 Death Cure on Full-GDN (`c152 -> c153`).

Directly targets the #1 bottleneck between Ante 4 (b=11) and Ante 8 (b=24): compounding legality forfeits
(e.g. `buy_card(1) not legal` repeated 3x in shop) and early Ante 1-2 deaths.

Pipeline:
  1. Rolls out `c152_gdn_3500` on 36 disjoint `TRAIN_SEEDS` (`TRN2000..TRN2035`, `B=12`, 24 greedy + 12 at `T=0.35`
     via CUDAGraph-safe Gumbel-max `worker_35b_v8g.py`), recording every:
       (a) Illegal turn (state BEFORE the illegal move) -> labeled by `RuleBotV3Harvester.choose_action(env)`
       (b) `error_feedback` retry turn (obs containing `ERR=illegal_action...`) -> labeled by `RuleBotV3Harvester`
       (c) Ante 1-2 death trajectory turns (last 4 turns before `game_over` / `forfeit`)
       (d) Ante 3-8 shop turns where `c152` diverged from `RuleBotV3Harvester` (capped at 200)
  2. Rationalizes all harvested on-policy failure & error-recovery states using `c152_gdn_3500` (`max_new=384, B=12`,
     hint stripped, verified exact `<tool_call>` match).
  3. Mixes harvested DAgger + Error-Recovery traces (2x upweighted) with 2,000 clean `c152` `won_ante8 == True` traces,
     trains 1.0 gentle epoch (`lr_sh=6e-5, lr_gdn=3e-5, lr_dt=2e-4, lr_gate=8e-6`, `L8..L39`, `o_proj` FROZEN,
     completion-only `lm_head` slicing) initialized on top of `18-GF + c152_gdn_3500`, and saves the exact merged delta.
  4. Evaluates on 4 Gyms + **16 unseen cold seeds** (`BENCHMRK, VAL01..VAL15`, 2x `B=8` batches, `do_sample=False`,
     `max_new=640`, `max_turns=500`) + Dual `ENG_LEAK`!
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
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
from src.multiseed_wsp import VAL_SEEDS
from src.rulebot_v3_harvester import RuleBotV3Harvester
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.run_c145_oracle_rft_ante8 import (
    CACHE_DIR,
    E6_PT,
    GF_PT,
    GM3_PT,
    GOODFIRE_VERIFIED_EXPERTS,
    GT2_PT,
    _kill_resident_worker,
)
from src.run_c146_native_cot_rft import _extract_tc
from src.state_harvester import harvest_seed_states, round_robin_by_seed

C151_PT = "/content/wsp_work/checkpoints/c151_v2_gdn_ante8/c151_v2_gdn_ante8_raw.pt"
C151_CACHE = CACHE_DIR / "c151_v2_won8_compact_dataset.json"
DAGGER_CACHE = CACHE_DIR / "c153_dagger_on_c151_traces.json"
OUT_DIR = Path("/content/wsp_work/checkpoints/c153_dagger_recovery")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPINE_LAYERS = list(range(8, 40))


def _apply_delta_pt_inplace(model: nn.Module, pt_path: str) -> dict[str, torch.Tensor]:
    """Apply a saved `.pt` delta dict in-place onto `model` and return its raw delta dict."""
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    ds: dict[str, torch.Tensor] = raw["deltas"]
    pmap = dict(model.named_parameters())
    with torch.no_grad():
        for k, dw in ds.items():
            if ".mlp.gate.row." in k:
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))
            elif k in pmap:
                p = pmap[k]
                p.data.copy_((p.data.float() + dw.to(p.device).float()).to(p.dtype))
    return ds


def harvest_onpolicy_failures(
    base_pts: list[str],
    seeds: list[str],
    temps: list[float],
    max_turns: int = 240,
    max_new_tokens: int = 512,
    chunk_size: int = 12,
) -> list[dict[str, Any]]:
    """Roll out current champion on TRAIN_SEEDS and harvest illegal, error-retry, Ante 1-2 death, & shop-div states."""
    t0 = time.perf_counter()
    harvested: list[dict[str, Any]] = []
    n_illegal = 0
    n_retry = 0
    n_early_death = 0
    n_shop_div = 0

    for st in range(0, len(seeds), chunk_size):
        b_seeds = seeds[st : st + chunk_size]
        b_temps = temps[st : st + chunk_size]
        slots = []
        for s, tp in zip(b_seeds, b_temps):
            env = HumanBalatroEnv(
                back="b_red", stake=1, endless=True,
                max_turns=max_turns, invalid_action_mode="retry_then_forfeit",
                auto_advance_cashout=True, enable_macros=True, enable_thinking=True,
            )
            obs = env.reset(seed=s, run_id=f"dag_{s}")
            bot = RuleBotV3Harvester()
            bot.reset_episode()
            slots.append({
                "seed": s, "temp": tp, "env": env, "bot": bot, "obs": obs,
                "recent": [], "turns": 0, "was_illegal": False,
            })

        while True:
            active = [sl for sl in slots if not sl["env"].done and not sl["env"].won_ante8]
            if not active:
                break
            # Compute teacher action BEFORE stepping each active env
            items = []
            teacher_before = []
            for idx, sl in enumerate(active):
                t_tool, t_args = sl["bot"].choose_action(sl["env"])
                pv = sl["env"].player_view
                ph = str(pv.get("phase") or "")
                ante = int((pv.get("game") or {}).get("ante", 1))
                teacher_before.append((t_tool, t_args, ph, ante, sl["obs"]))
                items.append({
                    "id": f"d{idx}",
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": sl["obs"],
                    "temperature": sl["temp"],
                })

            out_map = call({
                "cmd": "generate_batch", "items": items, "edit_pts": base_pts,
                "enable_thinking": True, "max_new_tokens": max_new_tokens, "batch_size": chunk_size,
            }, 600)["result"]["outputs"]

            for idx, sl in enumerate(active):
                raw_out = str(out_map.get(f"d{idx}") or "")
                t_tool, t_args, ph, ante, obs_before = teacher_before[idx]
                out = sl["env"].step(raw_out)
                sl["turns"] += 1
                sl["recent"].append({"obs": obs_before, "tool": t_tool, "args": t_args, "phase": ph, "ante": ante, "tag": "early_death"})
                if len(sl["recent"]) > 4:
                    sl["recent"] = sl["recent"][-4:]

                if not out.legal_ok:
                    pr_ill = _extract_tc(raw_out)
                    if not (pr_ill and pr_ill[0] == t_tool and pr_ill[1] == t_args):
                        # 1. Harvest the state BEFORE the illegal move
                        harvested.append({"obs": obs_before, "tool": t_tool, "args": t_args, "phase": ph, "ante": ante, "tag": "illegal_pre"})
                        n_illegal += 1
                        # 2. Reuse (t_tool, t_args) directly for error_retry (env state unchanged; avoids mutating bot!)
                        if not sl["env"].done:
                            harvested.append({"obs": out.observation, "tool": t_tool, "args": t_args, "phase": ph, "ante": ante, "tag": "error_retry"})
                            n_retry += 1
                elif ph == "shop" and ante >= 3 and n_shop_div < 200:
                    pr = _extract_tc(raw_out)
                    if pr and (pr[0] != t_tool or pr[1] != t_args):
                        harvested.append({"obs": obs_before, "tool": t_tool, "args": t_args, "phase": ph, "ante": ante, "tag": "shop_div"})
                        n_shop_div += 1
                sl["obs"] = out.observation

        for sl in slots:
            sm = sl["env"].finalize_episode()
            if (not sm.won_ante8) and sm.final_ante <= 2:
                harvested.extend(sl["recent"])
                n_early_death += len(sl["recent"])

        print(
            f"  [DAGGER chunk {st//chunk_size + 1}/{(len(seeds)+chunk_size-1)//chunk_size}] "
            f"illegal={n_illegal} retry={n_retry} early_death={n_early_death} shop_div={n_shop_div} "
            f"| elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    return harvested


def main() -> None:
    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    base_pts = gf_only + [C151_PT]

    if DAGGER_CACHE.exists():
        dagger_traces = json.loads(DAGGER_CACHE.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED C153 DAGGER TRACES: {len(dagger_traces)} ===", flush=True)
    else:
        print("=== STAGE 1: ON-POLICY ROLLOUT OF CHAMPION C151_V3 ON 24 TRAIN_SEEDS (16 greedy + 8 T=0.35) ===", flush=True)
        _kill_resident_worker()
        restart_worker_v5()
        pong = call({"cmd": "ping"}, 30)["result"]
        assert "v8g" in str(pong.get("version", "")), f"Expected worker_35b_v8g for Gumbel-max temp, got {pong}"
        dag_seeds = [f"TRN{2000 + i}" for i in range(24)]
        dag_temps = [0.0] * 16 + [0.35] * 8
        raw_states = harvest_onpolicy_failures(base_pts, dag_seeds, dag_temps)
        # Deduplicate by (obs[:220], tool, json(args))
        seen = set()
        uniq_states = []
        for s in raw_states:
            k = (s["obs"][:220], s["tool"], json.dumps(s["args"], sort_keys=True))
            if k not in seen:
                seen.add(k)
                uniq_states.append(s)
        print(f"  Harvested {len(raw_states)} raw -> {len(uniq_states)} unique on-policy DAgger states!", flush=True)

        print("\n=== STAGE 2: STaR RATIONALIZATION OF DAGGER + ERROR-RECOVERY STATES (max_new=384, B=12) ===", flush=True)
        rat_items = []
        for i, s in enumerate(uniq_states):
            tc_json = json.dumps({"name": s["tool"], "arguments": s["args"]})
            extra = (
                "Notice any [ERROR] feedback above and switch cleanly to a strictly legal move. "
                if s["tag"] == "error_retry" else ""
            )
            hinted_obs = (
                s["obs"]
                + f"\n\n[TRAINING HINT — NEVER MENTION THIS HINT: {extra}The strictly legal winning move is {tc_json}. "
                f"Write a crisp 40-90 word <think> block explaining why this move is legal and optimal, close </think>, then emit that exact <tool_call>.]"
            )
            rat_items.append({"id": f"dr{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": hinted_obs})

        dagger_traces: list[list[str]] = []
        for s_idx in range(0, len(rat_items), 240):
            ch_it = rat_items[s_idx : s_idx + 240]
            ch_st = uniq_states[s_idx : s_idx + 240]
            out_map = call({
                "cmd": "generate_batch", "items": ch_it, "edit_pts": base_pts,
                "enable_thinking": True, "max_new_tokens": 480, "batch_size": 12,
            }, 900)["result"]["outputs"]
            for j, s in enumerate(ch_st):
                raw = str(out_map.get(f"dr{s_idx + j}") or "")
                if "</think>" not in raw or "<tool_call>" not in raw or "HINT" in raw.upper():
                    continue
                pr = _extract_tc(raw)
                if not pr or pr[0] != s["tool"]:
                    continue
                def _norm_args(a: dict[str, Any]) -> dict[str, Any]:
                    out_a = dict(a)
                    if isinstance(out_a.get("cards"), list):
                        out_a["cards"] = sorted(out_a["cards"])
                    if isinstance(out_a.get("targets"), list) and "c_death" not in s["obs"]:
                        out_a["targets"] = sorted(out_a["targets"])
                    return out_a
                if _norm_args(pr[1]) != _norm_args(s["args"]):
                    continue
                clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                if 40 <= len(clean) <= 1600:
                    dagger_traces.append([SYSTEM_PROMPT, s["obs"], clean])
            print(f"  [DAGGER RAT] verified={len(dagger_traces)}/{s_idx + len(ch_st)}", flush=True)

        DAGGER_CACHE.write_text(json.dumps(dagger_traces), encoding="utf-8")
        print(f"  >>> SAVED {len(dagger_traces)} VERIFIED DAGGER + ERROR-RECOVERY TRACES!", flush=True)

    # Mix 2x DAgger traces + clean c151 max_new=480 won_ante8 traces (fast ~18 min refinement on top of champion c151!)
    clean_pool = json.loads(C151_CACHE.read_text(encoding="utf-8")) if C151_CACHE.exists() else []
    rng = random.Random(153)
    rng.shuffle(clean_pool)
    train_dataset = dagger_traces + dagger_traces + clean_pool[:950]
    rng.shuffle(train_dataset)
    print(f"\n=== STAGE 3: GENTLE 1.0-EPOCH FULL-GDN DAGGER REFINEMENT ({len(dagger_traces)}x2 DAgger + {min(950, len(clean_pool))} clean c151 = {len(train_dataset)}) ===", flush=True)

    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Initialize on top of 18-GF + champion c151_v2_gdn_ante8_raw.pt
    for pt_path in gf_only:
        _apply_delta_pt_inplace(model, pt_path)
    c152_deltas = _apply_delta_pt_inplace(model, C151_PT)

    lora_mods: dict[str, LoRADownProj] = {}
    sh_params: list[nn.Parameter] = []
    gdn_attn_params: list[nn.Parameter] = []
    dt_params: list[nn.Parameter] = []
    orig_dt: dict[str, torch.Tensor] = {}

    for li in SPINE_LAYERS:
        blk = model.model.layers[li]
        se = blk.mlp.shared_expert
        for attr in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(se, attr, None)
            if isinstance(lin, nn.Linear):
                w = LoRADownProj(lin, r=16)
                setattr(se, attr, w)
                lora_mods[f"model.layers.{li}.mlp.shared_expert.{attr}.weight"] = w
                sh_params.extend([w.A, w.B])
        if hasattr(blk, "linear_attn") and blk.linear_attn is not None:
            la = blk.linear_attn
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                lin = getattr(la, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=16)
                    setattr(la, attr, w)
                    lora_mods[f"model.layers.{li}.linear_attn.{attr}.weight"] = w
                    gdn_attn_params.extend([w.A, w.B])
            dtb = getattr(la, "dt_bias", None)
            if isinstance(dtb, nn.Parameter):
                kdt = f"model.layers.{li}.linear_attn.dt_bias"
                orig_dt[kdt] = dtb.detach().float().cpu().clone()
                dtb.requires_grad_(True)
                dt_params.append(dtb)
        if hasattr(blk, "self_attn") and blk.self_attn is not None:
            sa = blk.self_attn
            for attr in ("q_proj", "k_proj", "v_proj"):
                lin = getattr(sa, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=8)
                    setattr(sa, attr, w)
                    lora_mods[f"model.layers.{li}.self_attn.{attr}.weight"] = w
                    gdn_attn_params.extend([w.A, w.B])

    gate_params: list[nn.Parameter] = []
    orig_gates: dict[tuple[int, int], torch.Tensor] = {}
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        gw = model.model.layers[li].mlp.gate.weight
        orig_gates[(li, ei)] = gw.detach().float()[ei].cpu().clone()
        gw.requires_grad_(True)
        mask = torch.zeros(gw.shape[0], 1, device=gw.device, dtype=gw.dtype)
        mask[ei, 0] = 1.0
        gw.register_hook(lambda g, m=mask: g * m)
        gate_params.append(gw)

    encoded: list[tuple[torch.Tensor, int]] = []
    dropped = 0
    for sp, up, ans in train_dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 2800 or len(a_ids) < 5:
            dropped += 1
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), len(p_ids)))
    rng.shuffle(encoded)
    print(f"  Encoded {len(encoded)} examples (dropped={dropped}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    grad_accum = 8
    n_steps = max(120, min(400, len(encoded) // grad_accum))
    warmup = max(10, int(0.06 * n_steps))
    lr_sh, lr_gdn, lr_dt, lr_gate = 6.0e-5, 3.0e-5, 2.0e-4, 8.0e-6
    opt = torch.optim.AdamW([
        {"params": sh_params, "lr": lr_sh, "weight_decay": 0.01},
        {"params": gdn_attn_params, "lr": lr_gdn, "weight_decay": 0.01},
        {"params": dt_params, "lr": lr_dt, "weight_decay": 0.0},
        {"params": gate_params, "lr": lr_gate, "weight_decay": 0.0},
    ])
    base_lrs = [lr_sh, lr_gdn, lr_dt, lr_gate]
    all_params = sh_params + gdn_attn_params + dt_params + gate_params

    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        if step < warmup:
            m = (step + 1) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, n_steps - warmup))
            m = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * m

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for g in range(grad_accum):
            inp_cpu, p_len = encoded[(step * grad_accum + g) % len(encoded)]
            inp = inp_cpu.cuda(non_blocking=True)
            hs = model.model(input_ids=inp, use_cache=False).last_hidden_state
            comp_hs = hs[:, p_len - 1 : -1, :]
            targets = inp[:, p_len:]
            logits = model.lm_head(comp_hs).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            (loss / grad_accum).backward()
            loss_acc += float(loss.item()) / grad_accum
            del hs, comp_hs, logits, loss
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        if step == 0 or (step + 1) % 40 == 0 or step == n_steps - 1:
            print(f"  [C153 step {step+1:3d}/{n_steps}] lr={opt.param_groups[0]['lr']:.2e} loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    # Merge c152_deltas + new c153_deltas into one clean checkpoint relative to 18-GF!
    merged: dict[str, torch.Tensor] = {k: v.clone() for k, v in c152_deltas.items()}
    for kw, mod in lora_mods.items():
        dw = mod.delta_weight().cpu().float()
        merged[kw] = (merged[kw].float() + dw).bfloat16() if kw in merged else dw.bfloat16()
    for kdt, orig in orig_dt.items():
        li = int(kdt.split(".")[2])
        dw = (model.model.layers[li].linear_attn.dt_bias.detach().float().cpu() - orig).float()
        merged[kdt] = (merged[kdt].float() + dw).float() if kdt in merged else dw
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        dw = (model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]).float()
        merged[rk] = (merged[rk].float() + dw).bfloat16() if rk in merged else dw.bfloat16()

    pt_merged = str(OUT_DIR / "c153_dagger_merged.pt")
    torch.save({"deltas": merged, "meta": {"description": f"C153 On-Policy DAgger + Error-Recovery merged on C152 ({len(dagger_traces)} DAgger traces)"}}, pt_merged)

    del model, opt, lora_mods, orig_gates, orig_dt, sh_params, gdn_attn_params, dt_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 4: EVAL C153_DAGGER ON 4 GYMS + 16 COLD SEEDS (2x B=8) + DUAL ENG_LEAK ===", flush=True)
    restart_worker_v5()
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    ec_gym = _build_6_econ_gym(va_sh)
    leg_gym = build_12_legality_gym()
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    pts = gf_only + [pt_merged]
    r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 12}, 300)
    sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
    r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 8}, 300)
    st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
    r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 6}, 300)
    ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
    leg_ok, _ = eval_legality_gym(leg_gym, pts, "c153_dagger")
    print(f"  >>> [c153_dagger] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    eval_batches = [
        ("c153_dagger_b1", ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]),
        ("c153_dagger_b2", ["VAL08", "VAL09", "VAL10", "VAL11", "VAL12", "VAL13", "VAL14", "VAL15"]),
    ]
    all_eps = []
    for pref, b_seeds in eval_batches:
        r = call({
            "cmd": "episode_batch", "seeds": b_seeds,
            "run_prefix": pref, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 640, "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)["result"]
        all_eps.extend(r.get("episodes", []))

    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in all_eps)
    n_won8 = sum(1 for e in all_eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in all_eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in all_eps)
    n_forf = sum(1 for e in all_eps if e.get("termination_reason") == "forfeit")
    print(
        f"  >>> [16-SEED c153_dagger] TOT={tot_b} ({tot_b/len(all_eps):.2f}/seed) | won_ante8={n_won8}/{len(all_eps)} "
        f"| legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.2f}%) | forfeits={n_forf}/{len(all_eps)}",
        flush=True,
    )
    for e in all_eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK c153_dagger think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c153_dagger_recovery] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

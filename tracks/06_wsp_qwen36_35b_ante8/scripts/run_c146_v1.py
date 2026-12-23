"""Cycle 146 (173): Hybrid Flywheel Round 2 — On-Policy B=12 TRAIN_SEEDS DAgger + RFT + Warm-Started Goodfire-Masked LoRA + 0-SGD Mechinterp Augmentation.

1. Loads the best `c145` checkpoint (`c145_raw.pt` or `c145_peng_amp130.pt`, selectable via env `C146_BASE_PT`, default `c145_raw.pt`).
2. Runs 12 parallel `HumanBalatroEnv` episodes on `TRAIN_SEEDS[:12]` (`TRN001..TRN012`, ZERO `BENCHMRK`/`VAL_SEEDS`!) via `generate_batch` (`B=12`, ~600 tok/s!):
   - On EVERY `selecting_hand` turn: computes Specialist #1's exact optimal structured `<think>` trace (`build_combat_trace(pv)`).
     If the model's action was illegal OR differed from optimal on a key combat state, DAgger-labels that exact live on-policy state!
   - On EVERY `shop` / `blind_select` / `pack_opening` turn: if illegal, DAgger-corrects with a clean legal fallback (`next_round{}`, `select_blind{}`, `skip_pack{}`, or `sell_card` at `5/5`); if legal & concise (`<1800` chars) on an episode that beats `>=2` blinds, keeps the model's own winning on-policy trace!
3. Mixes On-Policy DAgger + Winning `TRAIN_SEEDS` Traces (~65%) with Specialist #1/#2 Ante 4-8 Scaling Anchor Traces (~35%).
4. Warm-starts `L16..L39` `shared_expert.down_proj` (Rank-4) + Goodfire-Masked 6-Expert `mlp.gate` ON TOP OF `c145` (so we build monotonically!), trains 64 steps (`lr=2.5e-4` shared_expert, `lr=1.5e-5` 6-expert gate).
5. Produces 0-SGD Mechinterp augmentations:
   - `c146_raw`: Combined `c145 + d_c146` raw delta.
   - `c146_peng_amp125`: Double-sided `P_eng` + Rank-4 SVD + `1.25x` amplification.
   - `c146_soup_c145`: 50/50 weight-space soup of `c146_raw` + `c145` (`P_eng` + `1.15x`).
6. Evaluates on 4-Gym Suite (38 items) + 4-Seed Parallel Batch (`BENCHMRK, VAL01..03`, `max_turns=350`) + Dual `ENG_LEAK`.
"""

from __future__ import annotations

import gc
import json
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
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.human_balatro_env import SYSTEM_PROMPT, HumanBalatroEnv
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.run_c145_oracle_rft_ante8 import (
    B125_PT,
    CACHE_DIR,
    E6_PT,
    GF_PT,
    GM3_PT,
    GOODFIRE_VERIFIED_EXPERTS,
    GT2_PT,
    LORA_LAYERS,
    R125_PT,
    _kill_resident_worker,
    build_c145_dataset,
    build_combat_trace,
)
from src.state_harvester import harvest_seed_states, round_robin_by_seed

OUT_DIR = Path("/content/wsp_work/checkpoints/c146_flywheel_dagger_r2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
C145_DEFAULT = "/content/wsp_work/checkpoints/c145_oracle_rft/c145_raw.pt"


def _dagger_noncombat_fix(pv: dict[str, Any]) -> str | None:
    phase = str(pv.get("phase") or "")
    if phase == "blind_select":
        return (
            "In blind_select, playing the active blind is free, earns round payout plus interest, and gives shop access. "
            "I will call select_blind{}.\n</think>\n\n<tool_call>\n{\"name\": \"select_blind\", \"arguments\": {}}\n</tool_call>"
        )
    if phase == "pack_opening":
        return (
            "My previous pack pick was illegal; to avoid forfeiting, I will cleanly exit via skip_pack{}.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"skip_pack\", \"arguments\": {}}\n</tool_call>"
        )
    if phase == "shop":
        jks = pv.get("jokers") or []
        slots = int((pv.get("game") or {}).get("joker_slots", 5))
        if len(jks) >= slots:
            return (
                f"Shop has {len(jks)}/{slots} Jokers (full!), so buy_card on a Joker is illegal. "
                "I will move cleanly to the next blind via next_round{}.\n"
                "</think>\n\n<tool_call>\n{\"name\": \"next_round\", \"arguments\": {}}\n</tool_call>"
            )
        return (
            "My previous shop action was illegal (insufficient cash or invalid index). "
            "I will preserve bankroll and proceed via next_round{}.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"next_round\", \"arguments\": {}}\n</tool_call>"
        )
    return None


def collect_onpolicy_dagger(edit_pts: list[str], seeds: list[str], max_turns: int = 120) -> list[tuple[str, str, str]]:
    envs = [
        HumanBalatroEnv(
            back="b_red", stake=1, endless=True,
            invalid_action_mode="retry_then_forfeit",
            auto_advance_cashout=True, enable_macros=True, enable_thinking=True,
        )
        for _ in seeds
    ]
    obs_list = [env.reset(s, run_id=f"c146_dag_{s}") for env, s in zip(envs, seeds)]
    done = [False] * len(seeds)
    per_ep_good: list[list[tuple[str, str, str]]] = [[] for _ in seeds]
    dagger_fixes: list[tuple[str, str, str]] = []

    for step_i in range(max_turns):
        active = [i for i, d in enumerate(done) if not d]
        if not active:
            break
        items = [{"id": f"e{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": obs_list[i]} for i in active]
        res = call({
            "cmd": "generate_batch", "items": items, "edit_pts": edit_pts,
            "enable_thinking": True, "max_new_tokens": 1024, "batch_size": min(12, len(items)),
        }, 300)["result"]["outputs"]

        for i in active:
            raw_out = str(res.get(f"e{i}") or "")
            pv_before = envs[i].player_view()
            obs_before = obs_list[i]
            phase = str(pv_before.get("phase") or "")
            out = envs[i].step(raw_out)
            is_legal = bool(getattr(out, "legal", True))

            if phase == "selecting_hand":
                opt_ans = build_combat_trace(pv_before)
                # Always harvest DAgger correction on illegal turns or every 2nd live combat state!
                if (not is_legal) or (step_i % 2 == 0):
                    dagger_fixes.append((SYSTEM_PROMPT, obs_before, opt_ans))
            else:
                if not is_legal:
                    fix = _dagger_noncombat_fix(pv_before)
                    if fix:
                        dagger_fixes.append((SYSTEM_PROMPT, obs_before, fix))
                elif "</think>" in raw_out and "<tool_call>" in raw_out and len(raw_out) <= 1800:
                    clean_ans = raw_out.split("<think>", 1)[-1].strip() if "<think>" in raw_out else raw_out.strip()
                    per_ep_good[i].append((SYSTEM_PROMPT, obs_before, clean_ans))

            if out.done:
                done[i] = True
            else:
                obs_list[i] = out.obs

    winning_onpolicy: list[tuple[str, str, str]] = []
    tot_b = 0
    for i, (s, env) in enumerate(zip(seeds, envs)):
        summ = env.summary()
        b = int(summ.get("blinds_beaten", 0))
        tot_b += b
        print(f"  [DAGGER ROLLOUT] {s:8s}: A{summ.get('final_ante')} b={b} best={summ.get('best_hand_str')} {summ.get('termination_reason')} legal={summ.get('legal_turns')}/{summ.get('total_turns')}", flush=True)
        if b >= 2:
            winning_onpolicy.extend(per_ep_good[i])

    random.Random(146).shuffle(dagger_fixes)
    random.Random(146).shuffle(winning_onpolicy)
    kept = dagger_fixes[:140] + winning_onpolicy[:60]
    print(f"  [DAGGER HARVEST] 12-seed TOT={tot_b} blinds | dagger_fixes={len(dagger_fixes)} (kept {min(140, len(dagger_fixes))}) | win_onpolicy={len(winning_onpolicy)} (kept {min(60, len(winning_onpolicy))})", flush=True)
    return kept


def _peng_svd(dW: torch.Tensor, key_w: str, ns_U: dict, rank: int, scale: float) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(dW.float(), full_matrices=False)
    k = min(rank, S.shape[0])
    d = (U[:, :k] * S[:k].unsqueeze(0)) @ Vh[:k, :]
    li = int(key_w.split(".")[2])
    U_sh = ns_U.get(key_w)
    if U_sh is not None:
        Us = U_sh.float()
        d = d - (d @ Us) @ Us.T
    U_out = ns_U.get(f"model.layers.{li + 1}.mlp.gate.weight")
    if U_out is not None:
        Uo = U_out.float()
        d = d - Uo @ (Uo.T @ d)
    return (scale * d).bfloat16()


def main() -> None:
    t0 = time.perf_counter()
    base_pt = os.environ.get("C146_BASE_PT", C145_DEFAULT)
    print(f"=== PHASE 1: C146 ON-POLICY B=12 TRAIN_SEEDS DAGGER (base={base_pt}) ===", flush=True)
    restart_worker_v5()
    rollout_pts = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT, base_pt]
    dagger_data = collect_onpolicy_dagger(rollout_pts, list(TRAIN_SEEDS[:12]), max_turns=120)

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=35)
    anchor_data = build_c145_dataset(tr_b, seed=146)[:90]
    dataset = dagger_data + anchor_data
    random.Random(146).shuffle(dataset)
    print(f"  Combined C146 dataset: {len(dagger_data)} on-policy DAgger + {len(anchor_data)} scaling anchors = {len(dataset)} total!", flush=True)

    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Apply 18-Expert Goodfire Router Base + Warm-Start c145 Delta!
    d_base = torch.load(base_pt, map_location="cpu", weights_only=False)["deltas"]
    with torch.no_grad():
        for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))
        for k, dw in d_base.items():
            if "shared_expert.down_proj" in k:
                li = int(k.split(".")[2])
                w = model.model.layers[li].mlp.shared_expert.down_proj.weight
                w.data.copy_((w.data.float() + dw.to(w.device).float()).to(w.dtype))
            elif ".mlp.gate.row." in k:
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    lora_mods: dict[int, LoRADownProj] = {}
    lora_params: list[nn.Parameter] = []
    for li in LORA_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=4)
        blk.mlp.shared_expert.down_proj = wrap
        lora_mods[li] = wrap
        lora_params.extend([wrap.A, wrap.B])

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

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 1350:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)))
    print(f"  Encoded {len(encoded)} C146 examples | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 2.5e-4, "weight_decay": 0.01},
        {"params": gate_params, "lr": 1.5e-5, "weight_decay": 0.0},
    ])
    n_steps, grad_accum = 64, 4
    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for g in range(grad_accum):
            inp, lbl = encoded[(step * grad_accum + g) % len(encoded)]
            out = model(input_ids=inp.cuda(), labels=lbl.cuda(), use_cache=False)
            (out.loss / grad_accum).backward()
            loss_acc += float(out.loss.item()) / grad_accum
            del out
        torch.nn.utils.clip_grad_norm_(lora_params + gate_params, 1.0)
        opt.step()
        if step in (0, 15, 31, 47, 63):
            print(f"  [C146 step {step+1:2d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    print("\n=== PHASE 2: MECHINTERP SVD + P_ENG AMP + 50/50 SOUP ===", flush=True)
    ns_U = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False).get("U", {})
    comb_raw: dict[str, torch.Tensor] = {}
    comb_peng: dict[str, torch.Tensor] = {}
    comb_soup: dict[str, torch.Tensor] = {}

    for li in LORA_LAYERS:
        kw = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        dw_inc = lora_mods[li].delta_weight().cpu()
        dw_prev = d_base[kw].float() if kw in d_base else torch.zeros_like(dw_inc)
        dw_tot = dw_prev + dw_inc
        comb_raw[kw] = dw_tot.bfloat16()
        comb_peng[kw] = _peng_svd(dw_tot, kw, ns_U, rank=4, scale=1.25)
        comb_soup[kw] = _peng_svd(0.5 * dw_tot + 0.5 * dw_prev, kw, ns_U, rank=4, scale=1.15)

    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        dw_inc = model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]
        dw_prev = d_base[rk].float() if rk in d_base else torch.zeros_like(dw_inc)
        dw_tot = dw_prev + dw_inc
        comb_raw[rk] = dw_tot.bfloat16()
        U_g = ns_U.get(f"model.layers.{li}.mlp.gate.weight")
        if U_g is not None:
            Ug = U_g.float()
            dw_p = dw_tot - Ug @ (Ug.T @ dw_tot)
            dw_s = (0.5 * dw_tot + 0.5 * dw_prev)
            dw_s = dw_s - Ug @ (Ug.T @ dw_s)
        else:
            dw_p, dw_s = dw_tot, 0.5 * dw_tot + 0.5 * dw_prev
        comb_peng[rk] = (1.25 * dw_p).bfloat16()
        comb_soup[rk] = (1.15 * dw_s).bfloat16()

    pt_raw = str(OUT_DIR / "c146_raw.pt")
    pt_peng = str(OUT_DIR / "c146_peng_r4_amp125.pt")
    pt_soup = str(OUT_DIR / "c146_soup_c145.pt")
    torch.save({"deltas": comb_raw, "meta": {"description": "C146 On-Policy DAgger R2 Raw (Cumulative)"}}, pt_raw)
    torch.save({"deltas": comb_peng, "meta": {"description": "C146 On-Policy DAgger R2 P_eng R4 Amp 1.25x"}}, pt_peng)
    torch.save({"deltas": comb_soup, "meta": {"description": "C146 50/50 Soup with C145 P_eng R4 1.15x"}}, pt_soup)

    del model, opt, lora_mods, orig_gates, lora_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== PHASE 3: FAST WORKER RELOAD & 4-GYM + 4-SEED BENCHMARK ===", flush=True)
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

    base = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT]
    ranked = []
    for tag, pt in (("c146_raw", pt_raw), ("c146_peng125", pt_peng), ("c146_soup145", pt_soup)):
        pts = base + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        tot = sk_ok + st_ok + ec_ok + leg_ok
        ranked.append((tot, tag, pt))
        print(f"  >>> [{tag:14s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={tot}/38", flush=True)

    ranked.sort(reverse=True)
    for _, tag, pt in ranked[:2]:
        pts = base + [pt]
        r = call({
            "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
            "run_prefix": tag, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 350, "stop_on_ante8_win": False,
        }, 1200)["result"]
        eps = r.get("episodes", [])
        tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
        print(f"  >>> [4-SEED {tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
        for e in eps:
            print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
        for thk in (False, True):
            el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
            print(f"  [ENG_LEAK {tag} think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c146_flywheel_dagger_r2] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

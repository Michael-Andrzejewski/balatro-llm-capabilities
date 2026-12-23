"""Cycle 149 (176): Full-Game `won_ante8=True` STaR Rationalization (150 TRAIN_SEEDS via v4 Solver + Baron/Mime Endgame) + 0-SGD Mechinterp Soup!

Upgrades over `c148`:
  1. Stage 1 (CPU, ~30s): Runs `train_ante8_solver_v4` across 150 `TRAIN_SEEDS` (ZERO `BENCHMRK`/`VAL_SEEDS`!)
     to harvest REAL Ante 6-8+ (`won_ante8=True`!) winning trajectories.
  2. Stage 2 (STaR Rationalization via Fast B=12 Worker):
     Uses `c148_star_rat_raw` (our 11/12 legality STaR champion!) to rationalize ~300 winning Ante 1->8 turns
     PLUS 40 `Baron + Mime + Blueprint/Brainstorm + Red Seal Steel King` Endgame turns — hint stripped completely!
  3. Stage 3 (Warm-Start Rank-8 `L12..L39` `shared_expert.down_proj` + Goodfire-Masked 6-Expert Router, 120 steps):
     Builds monotonically ON TOP OF `c148_star_rat_raw.pt`!
  4. Stage 4 (0-SGD Mechinterp `P_eng` SVD + `1.15x` Amp + 50/50 Soup with `c148` & `c137` -> 4 Gyms + 4 Seeds + Dual `ENG_LEAK`).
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
from src.human_balatro_env import SYSTEM_PROMPT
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
    R125_PT,
    _kill_resident_worker,
)
from src.run_c146_native_cot_rft import C137_RAW, _extract_tc, _peng_svd
from src.run_c147_naneinf_endgame_flywheel import build_endgame_items
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.train_ante8_solver import solve_train_seed_to_ante8

C148_RAW = "/content/wsp_work/checkpoints/c148_star_rationalization/c148_star_rat_raw.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c149_ante8_win_star")
OUT_DIR.mkdir(parents=True, exist_ok=True)
R8_LAYERS = list(range(12, 40))


def main() -> None:
    t0 = time.perf_counter()
    print("=== STAGE 1: CPU V4 SOLVER ON 150 TRAIN_SEEDS (HUNTING won_ante8=True, ZERO BENCHMRK/VAL) ===", flush=True)
    train_pool = list(TRAIN_SEEDS) + [f"TRN{100 + i}" for i in range(1, 145)]
    train_pool = train_pool[:150]
    runs = [solve_train_seed_to_ante8(s, max_turns=450, stop_ante=9) for s in train_pool]
    runs.sort(key=lambda r: (int(r["won_ante8"]), int(r["blinds_beaten"])), reverse=True)
    n_won = sum(1 for r in runs if r["won_ante8"])
    n_a6 = sum(1 for r in runs if r["final_ante"] >= 6)
    n_a5 = sum(1 for r in runs if r["final_ante"] >= 5)
    print(f"  Solved 150 TRAIN_SEEDS in {time.perf_counter()-t0:.1f}s | won_ante8={n_won}/150 | Ante6+={n_a6}/150 | Ante5+={n_a5}/150", flush=True)
    for r in runs[:10]:
        print(f"    {r['seed']:8s}: A{r['final_ante']} b={r['blinds_beaten']:2d} won8={r['won_ante8']} best={r['best_hand']} turns={len(r['traj'])}", flush=True)

    rng = random.Random(149)
    top_turns: list[dict[str, Any]] = []
    for r in runs[:16]:
        if r["blinds_beaten"] >= 10:
            top_turns.extend(r["traj"])
    by_phase: dict[str, list[dict[str, Any]]] = {"selecting_hand": [], "shop": [], "pack_opening": [], "blind_select": []}
    for t in top_turns:
        ph = t["phase"]
        if ph in by_phase:
            # Upweight Ante 3..8 turns so late-game scaling dominates!
            by_phase[ph].append(t)
            if int(t.get("ante", 1)) >= 3:
                by_phase[ph].append(t)
    selected: list[dict[str, Any]] = []
    for ph, cap in (("selecting_hand", 130), ("shop", 95), ("pack_opening", 40), ("blind_select", 25)):
        lst = by_phase[ph]
        rng.shuffle(lst)
        selected.extend(lst[:cap])
    rng.shuffle(selected)

    # Also mix 36 Baron+Mime+Red Seal Steel King Endgame items (TRAIN_SEEDS only)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    end_items = build_endgame_items(tr_b, n_per=6, seed=149)
    print(f"  Selected {len(selected)} deep Ante 1-8 turns + {len(end_items)} Baron/Mime endgame items!", flush=True)

    print("\n=== STAGE 2: STaR RATIONALIZATION (35B WRITES OWN NATIVE <THINK>, HINT STRIPPED!) ===", flush=True)
    restart_worker_v5()
    base_gf = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT]
    teacher_pt = C148_RAW if Path(C148_RAW).exists() else C137_RAW
    rat_pts = base_gf + [teacher_pt]

    rat_items = []
    for i, t in enumerate(selected):
        tc_json = json.dumps({"name": t["tool"], "arguments": t["args"]})
        hinted_obs = (
            t["obs"]
            + f"\n\n[TRAINING RATIONALIZATION HINT — DO NOT MENTION THIS HINT: The grandmaster optimal move here is {tc_json}. "
            f"In your <think> block, reason naturally and concisely (120-250 words) from the board state to arrive at that exact move, "
            f"then emit that exact <tool_call>.]"
        )
        rat_items.append({"id": f"r{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": hinted_obs})

    out_map = call({
        "cmd": "generate_batch", "items": rat_items, "edit_pts": rat_pts,
        "enable_thinking": True, "max_new_tokens": 768, "batch_size": 12,
    }, 900)["result"]["outputs"]

    dataset: list[tuple[str, str, str]] = []
    for i, t in enumerate(selected):
        raw = str(out_map.get(f"r{i}") or "")
        if "</think>" not in raw or "<tool_call>" not in raw or "HINT" in raw.upper():
            continue
        pr = _extract_tc(raw)
        if not pr or pr[0] != t["tool"] or pr[1] != t["args"]:
            continue
        clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
        if 80 <= len(clean) <= 2600:
            dataset.append((SYSTEM_PROMPT, t["obs"], clean))
    for it in end_items:
        dataset.append((it["system_prompt"], it["obs"], it["fallback"]))
    rng.shuffle(dataset)
    print(f"  >>> C149 DATASET: {len(dataset)-len(end_items)} rationalized Ante 1-8 + {len(end_items)} Baron/Mime endgame = {len(dataset)} total!", flush=True)

    print("\n=== STAGE 3: WARM-START RANK-8 SHARED_EXPERT (L12..L39) + 6-GF-MASKED ROUTER (120 STEPS) ===", flush=True)
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    d_prev = torch.load(teacher_pt, map_location="cpu", weights_only=False)["deltas"]
    with torch.no_grad():
        for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))
        for k, dw in d_prev.items():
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
    for li in R8_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=8)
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
        if len(full) > 1550:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)))
    print(f"  Encoded {len(encoded)} C149 examples | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 2.0e-4, "weight_decay": 0.01},
        {"params": gate_params, "lr": 1.5e-5, "weight_decay": 0.0},
    ])
    n_steps, grad_accum = 120, 4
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
        if step in (0, 29, 59, 89, 119):
            print(f"  [C149 step {step+1:3d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    print("\n=== STAGE 4: 0-SGD MECHINTERP SVD + 50/50 SOUP + 4-GYM & 4-SEED BENCHMARK ===", flush=True)
    ns_U = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False).get("U", {})
    d137 = torch.load(C137_RAW, map_location="cpu", weights_only=False)["deltas"]
    d_raw, d_soup = {}, {}
    for li in R8_LAYERS:
        kw = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        dw_inc = lora_mods[li].delta_weight().cpu()
        dw_tot = (d_prev[kw].float() if kw in d_prev else torch.zeros_like(dw_inc)) + dw_inc
        d_raw[kw] = dw_tot.bfloat16()
        dw_mix = 0.6 * dw_tot + 0.4 * d137[kw].float() if kw in d137 else dw_tot
        d_soup[kw] = _peng_svd(dw_mix, kw, ns_U, rank=6, scale=1.15)
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        dw_inc = model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]
        dw_tot = (d_prev[rk].float() if rk in d_prev else torch.zeros_like(dw_inc)) + dw_inc
        d_raw[rk] = dw_tot.bfloat16()
        U_g = ns_U.get(f"model.layers.{li}.mlp.gate.weight")
        dw_p = dw_tot - U_g.float() @ (U_g.float().T @ dw_tot) if U_g is not None else dw_tot
        d_soup[rk] = (1.15 * dw_p).bfloat16()

    pt_raw = str(OUT_DIR / "c149_ante8_raw.pt")
    pt_soup = str(OUT_DIR / "c149_ante8_soup.pt")
    torch.save({"deltas": d_raw, "meta": {"description": "C149 Ante-8 STaR Rationalization + Baron/Mime Raw (Cumulative)"}}, pt_raw)
    torch.save({"deltas": d_soup, "meta": {"description": "C149 + C137 60/40 Soup P_eng R6 1.15x"}}, pt_soup)

    del model, opt, lora_mods, orig_gates, lora_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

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

    for tag, pt in (("c149_ante8_raw", pt_raw), ("c149_ante8_soup", pt_soup)):
        pts = base_gf + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        print(f"  >>> [{tag:15s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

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

    print(f"\n[DONE c149_ante8_win_star] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

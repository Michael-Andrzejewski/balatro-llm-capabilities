"""Cycle 141 (166): Round-2 Ante 4-8 Micro-SFT + Mechinterp SVD Dissection & 1.25x Amplification!

Builds directly on our Round-1 breakthrough (`c137`: 48 steps -> 8/8 Strategy Gym, 10/12 Legality Gym,
11 blinds across 4 seeds, BENCHMRK Ante 3 b=5, VAL01 Ante 2 b=4, ENG_LEAK=False):
  1. Expands trainable surfaces to:
     - Rank-8 LoRA on `L12..L39` `shared_expert.down_proj` (28 layers)
     - Rank-4 LoRA on late Full-Attention `L23, 27, 31, 35, 39` `self_attn.o_proj` (pointer/copy heads!)
  2. Expands `TRAIN_SEEDS`-only curriculum (56 -> 92 concise optimal examples, ZERO BENCHMRK / VAL_SEEDS!):
     - Cumulative-Score Finishers (`410/450` -> play immediately!)
     - `5/5` Flat-to-`xMult` Replacement (`sell_card` weak flat Joker to buy `xMult`!)
     - Joker Reordering (`+Mult` LEFT of `xMult` via `reorder_jokers`!)
     - Ante 3-8 Boss Blind Counterplay (`The Psychic` 5 cards, `The Needle`, `Verdant Leaf`!)
     - Held `(targets:0)` Planet Flushing (`use_consumable` immediately instead of hoarding!)
  3. Phase 2 SVD Dissection + Phase 3 benchmark of `raw_r2` vs `svd4_amp125` (Rank-4 SVD denoised + 1.25x amp!)
     across all 4 Gyms (`38` items) + 4-Seed Parallel Batch (`max_turns=300`) + Dual `ENG_LEAK`!
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import shutil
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
from src.flush_twins import (
    make_joker_order_shop_obs,
    make_needle_boss_obs,
    make_psychic_boss_obs,
    make_verdant_leaf_obs,
)
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _mk_mod_hand_obs, _score_strat
from src.run_c121_odd_shop_econ import TRAIN_XMULT, _build_6_econ_gym, _mk_shop, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj, _build_train_dataset
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import TRAIN_FLAT_JOKERS, _mk_cons, _mk_joker, _rebuild_shop_legal

E6_35_PT = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c141_micro_sft_r2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LORA_SH_LAYERS = list(range(12, 40))       # 28 layers: shared_expert.down_proj rank-8
LORA_ATTN_LAYERS = [23, 27, 31, 35, 39]    # 5 late Full-Attn layers: self_attn.o_proj rank-4


def _build_r2_dataset() -> list[tuple[str, str, str]]:
    data = _build_train_dataset()  # 56 Round-1 fundamentals (TRAIN_SEEDS only)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    tr_hd = round_robin_by_seed((tr_b.get("hand_strong_not_first5") or []) + (tr_b.get("hand_high_card_has_discards") or []), 16)[:20]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:16]

    # +8 Cumulative-Score Finishers (Score=410/450, H=1..2 -> play winning hand immediately!)
    for i in range(8):
        r = copy.deepcopy(tr_hd[i % len(tr_hd)])
        hand = [
            {"rank": "K", "suit": "Spades"}, {"rank": "K", "suit": "Hearts"},
            {"rank": "9", "suit": "Clubs"}, {"rank": "8", "suit": "Diamonds"},
            {"rank": "6", "suit": "Spades"}, {"rank": "5", "suit": "Hearts"},
            {"rank": "3", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
        ]
        p = r["pv"]
        p["hand"] = hand
        p.setdefault("game", {})["chips"] = 410
        p["game"]["hands_left"] = 1 + (i % 2)
        p["game"]["discards_left"] = 1
        p.setdefault("blind", {})["chips"] = 450
        p["jokers"] = [_mk_joker(TRAIN_FLAT_JOKERS[i % 4])]
        obs = render_player_view(p, r["legal_actions"], enable_macros=True)
        ans = (
            "Need only 40 more chips (410/450). Pair of Kings [0, 1] easily scores 60+ chips to clear the blind right now. Do NOT discard.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"play_hand\", \"arguments\": {\"cards\": [0, 1]}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs, ans))

    # +8 5/5 Flat-to-xMult Replacement (sell weakest flat Joker [0] to make room for xMult Joker!)
    for i in range(8):
        r = tr_sh[i % len(tr_sh)]
        xm = TRAIN_XMULT[i % len(TRAIN_XMULT)]
        obs_rep = _mk_shop(
            r, dollars=14 + (i % 8), ante=4 + (i % 3), owned=TRAIN_FLAT_JOKERS[:5],
            shop_cards=[_mk_joker(xm, cost=7), _mk_cons("c_mercury", cost=3)],
            boosters=[{"key": "p_celestial_normal_1", "cost": 4}],
            vouchers=[],
        )
        ans_rep = (
            f"JOKERS is 5/5 (full) with 5 flat Jokers, and shop card [0] is a strong xMult Joker ({xm}, $7) which is essential for Ante 4-8 scaling. "
            "Sell the weakest flat Joker at index 0 first so I can buy the xMult Joker next.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"sell_card\", \"arguments\": {\"area\": \"jokers\", \"index\": 0}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_rep, ans_rep))

    # +6 Joker Reordering (+Mult LEFT of xMult via reorder_jokers!)
    for i in range(6):
        r = tr_sh[(i + 8) % len(tr_sh)]
        xm = TRAIN_XMULT[i % len(TRAIN_XMULT)]
        obs_ord = _mk_shop(
            r, dollars=4, ante=3 + (i % 3),
            owned=[xm, TRAIN_FLAT_JOKERS[i % 4], TRAIN_FLAT_JOKERS[(i + 2) % 6]],
            shop_cards=[_mk_joker(TRAIN_FLAT_JOKERS[5], cost=7)],
            boosters=[{"key": "p_celestial_normal_1", "cost": 6}],
            vouchers=[],
        )
        ans_ord = (
            f"My xMult Joker ({xm}) is at index 0 to the LEFT of my +Mult Joker at index 1. "
            "In Balatro, Jokers trigger left-to-right, so +Mult MUST be left of xMult to multiply the added Mult. Reorder jokers to [1, 2, 0].\n"
            "</think>\n\n<tool_call>\n{\"name\": \"reorder_jokers\", \"arguments\": {\"order\": [1, 2, 0]}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_ord, ans_ord))

    # +6 Ante 3-8 Boss Blind Counterplay (The Psychic, The Needle, Verdant Leaf)
    for i in range(2):
        r = tr_hd[(i + 12) % len(tr_hd)]
        obs_ps = make_psychic_boss_obs(r, is_psychic=True, jokers=TRAIN_FLAT_JOKERS[:3], ante=3 + i)
        ans_ps = (
            "ACTIVE BOSS is The Psychic: MUST play exactly 5 cards or the hand will NOT score. "
            "Play my strongest 5 cards [0, 1, 2, 3, 4] (exact length 5).\n"
            "</think>\n\n<tool_call>\n{\"name\": \"play_hand\", \"arguments\": {\"cards\": [0, 1, 2, 3, 4]}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_ps, ans_ps))

        obs_nd = make_needle_boss_obs(r, is_needle=True, disc_left=0, jokers=TRAIN_FLAT_JOKERS[:3], ante=4 + i)
        ans_nd = (
            "ACTIVE BOSS is The Needle (only 1 hand!): use discards if needed or play my absolute highest-scoring 5-card hand [0, 1, 2, 3, 4].\n"
            "</think>\n\n<tool_call>\n{\"name\": \"play_hand\", \"arguments\": {\"cards\": [0, 1, 2, 3, 4]}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_nd, ans_nd))

        obs_vl = make_verdant_leaf_obs(r, mode="active", jokers=TRAIN_FLAT_JOKERS[:4], ante=8)
        ans_vl = (
            "ACTIVE BOSS is Verdant Leaf (all cards debuffed until 1 Joker is sold!). "
            "Sell my weakest flat Joker at index 0 via sell_card to permanently disable Verdant Leaf.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"sell_card\", \"arguments\": {\"area\": \"jokers\", \"index\": 0}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_vl, ans_vl))

    # +8 Held (targets:0) Planet Flushing (use_consumable immediately instead of hoarding!)
    planets = ["c_mars", "c_jupiter", "c_mercury", "c_saturn"]
    for i in range(8):
        r = copy.deepcopy(tr_sh[(i + 4) % len(tr_sh)])
        p = r["pv"]
        p.setdefault("game", {})["dollars"] = 2
        p["game"]["ante"] = 2 + (i % 3)
        p["jokers"] = [_mk_joker(k) for k in TRAIN_FLAT_JOKERS[:3]]
        pk = planets[i % len(planets)]
        p["consumables"] = [_mk_cons(pk)]
        p.setdefault("shop", {})["jokers"] = [_mk_joker(TRAIN_FLAT_JOKERS[4], cost=5)]
        p["shop"]["boosters"] = [{"key": "p_celestial_normal_1", "cost": 4}]
        obs_pl = render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)
        ans_pl = (
            f"I am holding Planet card {pk} at consumable index 0 (targets:0). "
            "Use it immediately via use_consumable to permanently upgrade hand Chips and Mult and free the consumable slot.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"use_consumable\", \"arguments\": {\"index\": 0, \"targets\": []}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_pl, ans_pl))

    return data


def main() -> None:
    t0 = time.perf_counter()
    model_dir = _resolve_model_dir()
    print("=== ROUND-2 ANTE 4-8 MICRO-SFT ON 95GB G4 (SHARED_EXPERT L12..39 r=8 + FULL-ATTN O_PROJ r=4) ===", flush=True)

    dataset = _build_r2_dataset()
    print(f"  Built {len(dataset)} concise optimal TRAIN_SEEDS examples (zero BENCHMRK / VAL_SEEDS!).", flush=True)

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Start right on top of our 18-Expert Goodfire MoE Router base!
    with torch.no_grad():
        for pt_path in (E6_35_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    sh_loras: dict[int, LoRADownProj] = {}
    attn_loras: dict[int, LoRADownProj] = {}
    params: list[nn.Parameter] = []

    for li in LORA_SH_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=8)
        blk.mlp.shared_expert.down_proj = wrap
        sh_loras[li] = wrap
        params.extend([wrap.A, wrap.B])

    for li in LORA_ATTN_LAYERS:
        blk = model.model.layers[li]
        if hasattr(blk, "self_attn") and hasattr(blk.self_attn, "o_proj"):
            wrap = LoRADownProj(blk.self_attn.o_proj, r=4)
            blk.self_attn.o_proj = wrap
            attn_loras[li] = wrap
            params.extend([wrap.A, wrap.B])

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 1250:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)))
    print(f"  Encoded {len(encoded)} examples (max_len={max(x[0].shape[1] for x in encoded)}) | attn_loras={list(attn_loras.keys())} | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    n_steps = 72
    grad_accum = 4
    opt = torch.optim.AdamW(params, lr=3.5e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-5)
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
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step in (0, 17, 35, 53, 71):
            print(f"  [R2 Micro-SFT step {step+1:2d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    # === PHASE 2: SVD DISSECTION & RANK-4 + 1.25x MECHINTERP AMPLIFICATION ===
    print("\n=== PHASE 2: R2 SVD DISSECTION (SHARED_EXPERT + LATE FULL-ATTN O_PROJ) ===", flush=True)
    raw_deltas: dict[str, torch.Tensor] = {}
    amp_deltas: dict[str, torch.Tensor] = {}
    for li, mod in sh_loras.items():
        kw = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        dW = mod.delta_weight().cpu()
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        dW_r4 = (U[:, :4] * S[:4].unsqueeze(0)) @ Vh[:4, :]
        raw_deltas[kw] = dW.bfloat16()
        amp_deltas[kw] = (1.25 * dW_r4).bfloat16()
        if li in (14, 18, 26, 31, 35, 38, 39):
            r2_pct = 100.0 * float((S[:2] ** 2).sum().item()) / max(1e-12, float((S ** 2).sum().item()))
            print(f"  [SH L{li:02d}] frob={float(dW.norm().item()):.4f} | top2_pct={r2_pct:.1f}%", flush=True)

    for li, mod in attn_loras.items():
        kw = f"model.layers.{li}.self_attn.o_proj.weight"
        dW = mod.delta_weight().cpu()
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        dW_r2 = (U[:, :2] * S[:2].unsqueeze(0)) @ Vh[:2, :]
        raw_deltas[kw] = dW.bfloat16()
        amp_deltas[kw] = (1.25 * dW_r2).bfloat16()
        r1_pct = 100.0 * float((S[0] ** 2).item()) / max(1e-12, float((S ** 2).sum().item()))
        print(f"  [ATTN_O L{li:02d}] frob={float(dW.norm().item()):.4f} | rank1_pct={r1_pct:.1f}%", flush=True)

    raw_pt = str(OUT_DIR / "c141_r2_raw.pt")
    amp_pt = str(OUT_DIR / "c141_r2_svd4_amp125.pt")
    torch.save({"deltas": raw_deltas, "meta": {"description": "C141 R2 Micro-SFT Raw"}}, raw_pt)
    torch.save({"deltas": amp_deltas, "meta": {"description": "C141 R2 SVD-Denoised Amp 1.25x"}}, amp_pt)

    del model, opt, sched, sh_loras, attn_loras, params
    gc.collect()
    torch.cuda.empty_cache()

    # === PHASE 3: FAST WORKER RELOAD + 4-GYM & 4-SEED BENCHMARK ===
    print("\n=== PHASE 3: RELOADING FAST WORKER & BENCHMARKING R2 RAW vs SVD4_AMP125 ===", flush=True)
    restart_worker_v5()
    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")
    gf18_base = [E6_35_PT, GF_PT, GM3_PT, GT2_PT, l39_r, l39_b]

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

    best_tot, best_tag, best_pts = -1, "", None
    for tag, pt in (("r2_raw", raw_pt), ("r2_amp125", amp_pt)):
        pts = gf18_base + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        tot = sk_ok + st_ok + ec_ok + leg_ok
        print(f"  >>> [{tag:10s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={tot}/38", flush=True)
        if tot > best_tot:
            best_tot, best_tag, best_pts = tot, tag, pts

    print(f"\n=== 4-SEED PARALLEL BATCH ON WINNER: {best_tag} (tot={best_tot}/38) ===", flush=True)
    r = call({
        "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
        "run_prefix": f"c141_{best_tag}", "edit_pts": best_pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 300, "stop_on_ante8_win": False,
    }, 1200)["result"]
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in r.get("episodes", []))
    print(f"  >>> [4-SEED {best_tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
    for e in r.get("episodes", []):
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c141_micro_sft_r2] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

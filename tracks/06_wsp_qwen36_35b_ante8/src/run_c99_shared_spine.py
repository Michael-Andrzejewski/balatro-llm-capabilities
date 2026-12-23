"""Cycle 99 (117): Multi-Layer Dense Spine (`shared_expert.down_proj` at L28, L30, L32, L34 in P_eng)
+ Goodfire L20-L35 Poker/Concise Routers + 100%-Legal Clean-Core L39_E107!

Pure 0-SGD closed-form contrastive rank-1 dense-spine steering:
  At each layer l in (28, 30, 32, 34):
    - dv_l = unit(P_eng_out(mean(resid_l(pro_balatro_CoT) - resid_l(naive_pair_CoT))))  [2048]
    - u_l  = solve_onesided_margin_vec in shared_act_l [512] inside U_eng[shared_expert.down_proj]:
               pos = selecting_hand (D >= 1) -> +1.0
               neg = ENG_TRN (think + direct) + shop + blind_select -> <= 0.0
    - dW_l = alpha * outer(dv_l, u_l)   [2048, 512]  (zero router dilution, 0% English bleed!)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import hand_has_flush
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, ENG_VAL, restart_worker_v5
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
C97_DIR = Path("/content/wsp_work/checkpoints/c97_gf_recomp_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c99_shared_spine")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPINE_CACHE_PATH = CACHE_DIR / "c99_shared_spine_cache.pt"
SPINE_LAYERS = [28, 30, 32, 34]

PRO_COTS = [
    "Need to check exact remaining chips (Target - Score) and scan all 8 cards by rank and suit.\nExact Balatro formula: (Base + ScoringCards + JokerChips) * (BaseMult + JokerMult).\nNo made Straight, Flush, or Full House yet. With discards available, discard 4-5 dead cards (max 5!) to hunt a Straight, Flush, or Full House instead of playing a weak Pair.\n",
    "First check Target - Score and active Jokers.\nCount suits (S/H/C/D) for Flush and consecutive ranks for Straight; verify every card exists in hand.\nA weak Pair scores too little against the blind. Since Discards >= 1, discard up to 5 non-draw cards to draw a high-scoring hand.\n",
    "Scan hand carefully: list ranks descending and check for 5-card Flush, 5-card Straight, Full House, Three of a Kind, and Two Pair.\nInclude Joker bonuses (e.g. Runner +Chips, Mad Joker +10 Mult for Two Pair) in (Base + Cards + JokerChips) * Mult.\nNever play >5 or discard >5 cards. Use discards when current best hand falls far short of Target - Score.\n",
    "Evaluate exact remaining gap = Target - Score.\nCheck if any made hand (Straight, Flush, Full House, Two Pair) clears the gap immediately.\nIf only a weak Pair or High Card exists and Discards >= 1, discard 4-5 lowest non-synergy cards to build a Straight or Flush.\n",
]

NAIVE_COTS = [
    "The user wants me to play a hand in Balatro.\nPair is 30 points. Not enough. No straight possible. So I must play the Pair.\n",
    "The user is playing Balatro, Red Deck, White Stake, Ante 1.\nI have a Pair of 6s. Let's play it and hope for better cards.\n",
    "The player is in the selecting_hand phase.\nNo flush or straight. Playing High Card or Pair is the only option right now.\n",
    "The user wants me to play a hand in Balatro.\nScore is way below the blind. I will just play the first 5 cards [0, 1, 2, 3, 4].\n",
]


def _key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"gf||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _capture_spine_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if SPINE_CACHE_PATH.exists():
        cache = torch.load(SPINE_CACHE_PATH, map_location="cpu", weights_only=False)
    missing = [it for it in items if _key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [SpineCache] Capturing {len(missing)} states across layers {SPINE_LAYERS} (with GF_PT)...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope",
                "system_prompt": sp,
                "user_prompt": up,
                "probe_prefix": pfx,
                "enable_thinking": thk,
                "skip_gen": True,
                "edit_pts": [GF_PT],
                "run_id": f"c99_sp_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            cache[_key(sp, up, pfx, thk)] = {
                "a": {li: snap["shared_act_dec"][li].half().cpu() for li in SPINE_LAYERS},
                "h": {li: snap["resid_after_20_39"][li].half().cpu() for li in SPINE_LAYERS},
            }
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, SPINE_CACHE_PATH)
        print(f"  [SpineCache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [SpineCache] Loaded {len(cache)} cached spine states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:10]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:10]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:8]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:6]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:6]

    hand_tr = (tr_hc[:8] + tr_pr[:8])[:16]
    pro_items = [(r["system_prompt"], r["obs"], PRO_COTS[i % len(PRO_COTS)], True) for i, r in enumerate(hand_tr)]
    naive_items = [(r["system_prompt"], r["obs"], NAIVE_COTS[i % len(NAIVE_COTS)], True) for i, r in enumerate(hand_tr)]
    tok0_hand = [(r["system_prompt"], r["obs"], "", True) for r in hand_tr[:12]]
    other_bal = [(r["system_prompt"], r["obs"], "", True) for r in (tr_sh[:6] + tr_bl[:4])]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]
    va_hand = [(r["system_prompt"], r["obs"], "", True) for r in va_hc[:6]]
    eng_va = [("", p, "", True) for p in ENG_VAL[:6]] + [("", p, "", False) for p in ENG_VAL[:4]]

    cache = _capture_spine_cache(pro_items + naive_items + tok0_hand + other_bal + eng_tr + va_hand + eng_va)

    print("\n=== SOLVING L28/L30/L32/L34 SELF-GATING SHARED_EXPERT.DOWN_PROJ SPINE (P_eng) ===", flush=True)
    deltas: dict[str, torch.Tensor] = {}
    ALPHA = 0.25
    for li in SPINE_LAYERS:
        # 1. Contrastive residual direction dv_l [2048], projected into downstream router P_eng!
        diffs = [cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_items, naive_items)]
        dv = torch.stack(diffs, dim=0).mean(dim=0)
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")
        if U_out is not None:
            Uo = U_out.float()
            dv = dv - Uo @ (Uo.T @ dv)
        dv_unit = dv / max(1e-6, float(dv.norm().item()))

        # 2. Self-gating input vector u_l [512] in shared_expert post-SiLU space inside U_eng[shared_expert.down_proj]!
        U_sh = ns["U"][f"model.layers.{li}.mlp.shared_expert.down_proj.weight"].float()
        pos_a = [cache[_key(*x)]["a"][li].float() for x in (tok0_hand + pro_items[:10])]
        neg_a = [cache[_key(*x)]["a"][li].float() for x in (eng_tr + other_bal)]
        u_l, _ = solve_onesided_margin_vec(
            pos_h=pos_a, pos_targets=[1.0] * len(pos_a),
            neg_h=neg_a, neg_caps=[0.0] * len(neg_a),
            U_eng=U_sh, lam_pos=16.0, lam_neg=600.0, lam_ridge_rel=0.05,
        )
        va_b_act = [float(torch.dot(u_l, cache[_key(*x)]["a"][li].float()).item()) for x in va_hand]
        va_e_act = [float(torch.dot(u_l, cache[_key(*x)]["a"][li].float()).item()) for x in eng_va]
        # Scale by typical residual diff norm * ALPHA so steering is well-calibrated!
        raw_step = float(dv.norm().item())
        dW = (ALPHA * min(2.5, raw_step) * torch.outer(dv_unit, u_l)).contiguous()
        print(
            f"  [SPINE] L{li:02d} shared_down | frob={float(dW.norm().item()):.4f} | "
            f"VAL_BAL mean={sum(va_b_act)/len(va_b_act):.3f} min={min(va_b_act):.3f} | "
            f"VAL_ENG max={max(va_e_act):.4f}",
            flush=True,
        )
        deltas[f"model.layers.{li}.mlp.shared_expert.down_proj.weight"] = dW.bfloat16()

    spine_pt = str(OUT_DIR / "c99_shared_spine.pt")
    torch.save({"deltas": deltas, "meta": {"description": "C99 L28/30/32/34 Shared-Expert Contrastive Balatro Spine"}}, spine_pt)

    edit_pts = [GF_PT, spine_pt, str(C97_DIR / "c97_router_E107.pt"), str(C97_DIR / "c97_swarm_bank_E107.pt")]
    print("\n=== DEEP n=1 STUDY: BENCHMRK (Goodfire L20-35 + Shared-Spine L28-34 + 100%-Legal L39, 1536t) ===", flush=True)
    resp = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "c99_n1_benchmrk",
        "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)
    if not resp.get("ok"):
        raise RuntimeError(f"episode(BENCHMRK) failed: {resp.get('error')}\n{resp.get('tb', '')}")
    res = resp["result"]
    print(f"  >>> [BENCHMRK n=1] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)
    if res.get("txt_path") and Path(res["txt_path"]).exists():
        dst = "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c99_n1_benchmrk.txt"
        shutil.copy2(res["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C99 SHARED SPINE TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

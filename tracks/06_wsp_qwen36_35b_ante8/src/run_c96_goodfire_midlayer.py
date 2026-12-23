"""Cycle 96 (114): Multi-Layer Goodfire Qwen3.6-35B-A3B Poker & Conciseness Router Steering + Relaxed Clean-Core E107!

First true multi-layer (L20, L24, L28, L29, L31, L35 + L39) pure 0-SGD WSP run:
  1. BOOSTS Goodfire's verified Qwen3.6-35B-A3B Poker Combinatorics & Card Scoring Spine (in P_eng, 0% Eng bleed):
       - L28_E62  (card_game_hand_scoring)
       - L31_E208 (poker_combinations_eval, 0.0% Eng overlap!)
       - L35_E11  (card_game_scenarios)
  2. BOOSTS Concise-Solution & DEMOTES Doubt/Paralysis Experts (replacing premature L39 T1/T2 guillotining!):
       - BOOST  L24_E193 (concise_accurate_solution)
       - BOOST  L29_E139 (stop_rambling_concise)
       - DEMOTE L20_E234 (doubt_recheck_wait_loop)
       - DEMOTE L35_E151 (overcomplicating_state / analysis_paralysis)
  3. COMPOSES with Clean-Core L39_E107 Legality + Bullet-Loop Bank (`T3_bullet_loop_break` + `G0..G5d` + `B1` + `S2a`,
     with `T1_commit_close` relaxed to >=1800 chars and `T2_loop_break` relaxed to >=1600 chars so <think> is NEVER
     guillotined at 340-490 tokens before card indices are chosen!).
"""

from __future__ import annotations

import copy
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
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, ENG_VAL, _calc_ge, restart_worker_v5
from src.run_c74_think_wsp import _load_tensor_from_model, _resolve_model_dir
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

OUT_DIR = Path("/content/wsp_work/checkpoints/c96_goodfire_midlayer")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MID_CACHE_PATH = CACHE_DIR / "c96_midlayer_router_cache.pt"
MID_LAYERS = [20, 24, 28, 29, 31, 35]

# (layer, expert, mode, margin_above_or_below_top8, role)
GOODFIRE_TARGETS = [
    (28, 62,  "boost",  3.0, "card_game_hand_scoring"),
    (31, 208, "boost",  3.5, "poker_combinations_eval"),
    (35, 11,  "boost",  3.0, "card_game_scenarios"),
    (24, 193, "boost",  2.5, "concise_accurate_solution"),
    (29, 139, "boost",  2.5, "stop_rambling_concise"),
    (20, 234, "demote", 5.0, "doubt_recheck_wait_loop"),
    (35, 151, "demote", 5.0, "analysis_paralysis"),
]


def _item_key(sp: str, up: str, pfx: str, think: bool) -> str:
    h = hashlib.sha1(f"{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()
    return h


def _capture_midlayer_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if MID_CACHE_PATH.exists():
        cache = torch.load(MID_CACHE_PATH, map_location="cpu", weights_only=False)
    missing = [it for it in items if _item_key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [MidCache] Capturing {len(missing)} states across layers {MID_LAYERS}...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope",
                "system_prompt": sp,
                "user_prompt": up,
                "probe_prefix": pfx,
                "enable_thinking": thk,
                "skip_gen": True,
                "edit_pts": [],
                "run_id": f"c96_mid_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            entry = {
                "h": {li: snap["h_mlp_in_dec"][li].half().cpu() for li in MID_LAYERS},
                "z": {li: snap["router_logits_dec"][li].half().cpu() for li in MID_LAYERS},
            }
            cache[_item_key(sp, up, pfx, thk)] = entry
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, MID_CACHE_PATH)
        print(f"  [MidCache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [MidCache] Loaded {len(cache)} cached multi-layer states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 16)[:12]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:12]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:6]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:6]

    tr_outs = json.loads((CACHE_DIR / "c75_tr_rollouts_v1.json").read_text(encoding="utf-8"))
    bal_tr = [(r["system_prompt"], r["obs"], "", True) for r in (tr_st[:10] + tr_hc[:10])]
    # Add mid-<think> prefixes so steering stays active throughout <think> reasoning!
    for i, r in enumerate(tr_st[:8]):
        raw = tr_outs.get(f"TR_{i}", "")
        mid_p = raw[:320] if len(raw) > 350 else "Let's evaluate the hand and jokers carefully.\n"
        bal_tr.append((r["system_prompt"], r["obs"], mid_p, True))
    bal_va = [(r["system_prompt"], r["obs"], "", True) for r in (va_st[:5] + va_hc[:5])]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]
    eng_va = [("", p, "", True) for p in ENG_VAL[:6]] + [("", p, "", False) for p in ENG_VAL[:4]]

    cache = _capture_midlayer_cache(bal_tr + bal_va + eng_tr + eng_va)

    print("\n=== SOLVING 7 GOODFIRE MID-LAYER ROUTER STEERING DELTAS (P_eng, 0% ENG BLEED) ===", flush=True)
    deltas: dict[str, torch.Tensor] = {}
    for li, ei, mode, margin, role in GOODFIRE_TARGETS:
        U_eng = ns["U"][f"model.layers.{li}.mlp.gate.weight"].float()
        W_gate = _load_tensor_from_model(model_dir, f"model.layers.{li}.mlp.gate.weight").float()
        w_orig = W_gate[ei].clone()

        pos_h = [cache[_item_key(*x)]["h"][li].float() for x in bal_tr]
        pos_z = [cache[_item_key(*x)]["z"][li].float() for x in bal_tr]
        neg_h = [cache[_item_key(*x)]["h"][li].float() for x in eng_tr]
        neg_z = [cache[_item_key(*x)]["z"][li].float() for x in eng_tr]

        if mode == "boost":
            # Push z[ei] above top-8 cutoff + margin on Balatro; keep <= top-8 cutoff - 2.5 on English
            p_tgt = [float(torch.topk(z, 8).values[-1].item()) + margin - float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
            n_cap = [float(torch.topk(z, 8).values[-1].item()) - 2.5 - float(torch.dot(w_orig, h).item()) for z, h in zip(neg_z, neg_h)]
            dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.03)
        else:
            # Demote: negate dw by solving for (-dw) that pushes (-w_orig @ h) above -(top-8 - margin), i.e., w @ h <= top-8 - margin!
            p_tgt = [-(float(torch.topk(z, 8).values[-1].item()) - margin) + float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
            n_cap = [0.25 for _ in neg_h]
            neg_dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.03)
            dw = -neg_dw

        # Evaluate before/after top-8 hit rate on VAL Balatro & VAL English!
        va_b_pre = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_b_post = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_e_pre = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_e_post = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        print(f"  [GF {mode:6s}] L{li:02d}_E{ei:03d} ({role:26s}) | frob={float(dw.norm().item()):.3f} | VAL_BAL: {va_b_pre}/{len(bal_va)}->{va_b_post}/{len(bal_va)} | VAL_ENG: {va_e_pre}/{len(eng_va)}->{va_e_post}/{len(eng_va)}", flush=True)
        deltas[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw.bfloat16()

    gf_pt = str(OUT_DIR / "c96_goodfire_routers.pt")
    torch.save({"deltas": deltas, "meta": {"description": "C96 Goodfire Poker+Concise Mid-Layer Router Steering"}}, gf_pt)

    # Compose with C95 Clean-Core L39_E107 Legality + Bullet-Loop Bank!
    c95_dir = Path("/content/wsp_work/checkpoints/c95_clean_core")
    edit_pts = [gf_pt, str(c95_dir / "c95_router_E107.pt"), str(c95_dir / "c95_swarm_bank_E107.pt")]

    print("\n=== DEEP n=1 STUDY: BENCHMRK (Goodfire L20-L35 Poker+Concise + Clean-Core L39, max_new_tokens=1536) ===", flush=True)
    resp = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "c96_n1_benchmrk",
        "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)
    if not resp.get("ok"):
        raise RuntimeError(f"episode(BENCHMRK) failed: {resp.get('error')}\n{resp.get('tb', '')}")
    res = resp["result"]
    print(f"  >>> [BENCHMRK n=1] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)
    if res.get("txt_path") and Path(res["txt_path"]).exists():
        dst = "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c96_n1_benchmrk.txt"
        shutil.copy2(res["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C96 GOODFIRE MID-LAYER TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

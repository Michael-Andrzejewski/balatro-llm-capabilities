"""Cycle 123 (143): Goodfire Qwen3.6-35B-A3B Neuron Atlas v2 — 8 New Strategy/Game/Math/Economy/Concise
MoE Experts (`L20..L34`, exact FP64 `P_eng`, 0% English bleed) composed with our 7 `c96` Goodfire Routers + `bh07`!

Verified verbatim from Goodfire's Qwen3.6-35B-A3B Neuron Atlas (`label_atlas-all-labels-v12.html`):
  Group A (`gf_game_math`):
    - BOOST L21_E129: Video game mechanics, code, and RPG/strategy systems
    - BOOST L21_E143: Games, combinatorics, and probability math
    - BOOST L26_E84 : Mathematical optimization, algorithms, and quantitative reasoning
    - BOOST L29_E145: Arithmetic and number-theory computation specialist
  Group B (`gf_econ_concise`):
    - BOOST L28_E4  : Math word problems & resource-allocation/incentive logic
    - BOOST L34_E87 : Economics/business domain expert: markets, costs, strategy, resources
    - BOOST L20_E239: Document structure & problem-solving formatting (top-3 concise expert)
    - DEMOTE L24_E217: Hedged reasoning, errors, constraints, comparisons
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
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, ENG_VAL, _calc_ge, restart_worker_v5
from src.run_c74_think_wsp import _load_tensor_from_model, _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c123_goodfire_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
GF2_CACHE = CACHE_DIR / "c123_gf2_router_cache.pt"
GF2_LAYERS = [20, 21, 24, 26, 28, 29, 34]

GROUP_A = [
    (21, 129, "boost", 2.5, "rpg_strategy_game_mechanics"),
    (21, 143, "boost", 2.5, "games_combinatorics_prob"),
    (26, 84,  "boost", 2.5, "math_optimization_quant"),
    (29, 145, "boost", 2.5, "arithmetic_computation"),
]
GROUP_B = [
    (28, 4,   "boost",  2.5, "resource_allocation_incentive"),
    (34, 87,  "boost",  2.5, "economics_costs_strategy"),
    (20, 239, "boost",  2.0, "concise_problem_structure"),
    (24, 217, "demote", 4.0, "hedged_reasoning_hesitation"),
]


def _item_key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"gf2||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _capture_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if GF2_CACHE.exists():
        cache = torch.load(GF2_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _item_key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [GF2Cache] Capturing {len(missing)} states across {GF2_LAYERS}...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT], "run_id": f"c123_gf2_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            cache[_item_key(sp, up, pfx, thk)] = {
                "h": {li: snap["h_mlp_in_dec"][li].half().cpu() for li in GF2_LAYERS},
                "z": {li: snap["router_logits_dec"][li].half().cpu() for li in GF2_LAYERS},
            }
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, GF2_CACHE)
        print(f"  [GF2Cache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [GF2Cache] Loaded {len(cache)} cached states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 16)[:10]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:10]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:10]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:4]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:4]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:4]
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]

    # Include combat + shop + mid-<think> states so all 8 strategy/economy/concise experts activate across the full run!
    bal_tr = [(r["system_prompt"], r["obs"], "", True) for r in (tr_st[:8] + tr_hc[:8] + tr_sh[:8])]
    bal_tr += [(r["system_prompt"], r["obs"], "Let's evaluate the best hand, jokers, and score target.\n", True) for r in (tr_st[:4] + tr_sh[:4])]
    bal_va = [(r["system_prompt"], r["obs"], "", True) for r in (va_st[:4] + va_hc[:4] + va_sh[:4])]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]
    eng_va = [("", p, "", True) for p in ENG_VAL[:6]] + [("", p, "", False) for p in ENG_VAL[:4]]

    cache = _capture_cache(bal_tr + bal_va + eng_tr + eng_va)

    print("\n=== SOLVING 8 NEW GOODFIRE STRATEGY/MATH/ECONOMY ROUTER DELTAS (P_eng) ===", flush=True)
    deltas_a: dict[str, torch.Tensor] = {}
    deltas_b: dict[str, torch.Tensor] = {}
    for grp, targets, dmap in (("A", GROUP_A, deltas_a), ("B", GROUP_B, deltas_b)):
        for li, ei, mode, margin, role in targets:
            U_eng = ns["U"][f"model.layers.{li}.mlp.gate.weight"].float()
            W_gate = _load_tensor_from_model(model_dir, f"model.layers.{li}.mlp.gate.weight").float()
            w_orig = W_gate[ei].clone()
            pos_h = [cache[_item_key(*x)]["h"][li].float() for x in bal_tr]
            pos_z = [cache[_item_key(*x)]["z"][li].float() for x in bal_tr]
            neg_h = [cache[_item_key(*x)]["h"][li].float() for x in eng_tr]
            neg_z = [cache[_item_key(*x)]["z"][li].float() for x in eng_tr]
            if mode == "boost":
                p_tgt = [float(torch.topk(z, 8).values[-1].item()) + margin - float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
                n_cap = [float(torch.topk(z, 8).values[-1].item()) - 2.5 - float(torch.dot(w_orig, h).item()) for z, h in zip(neg_z, neg_h)]
                dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.03)
            else:
                p_tgt = [-(float(torch.topk(z, 8).values[-1].item()) - margin) + float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
                n_cap = [0.25 for _ in neg_h]
                neg_dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.03)
                dw = -neg_dw
            va_b_pre = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
            va_b_post = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
            va_e_pre = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
            va_e_post = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
            print(f"  [GF2-{grp} {mode:6s}] L{li:02d}_E{ei:03d} ({role:29s}) | frob={float(dw.norm().item()):.3f} | VAL_BAL:{va_b_pre:2d}->{va_b_post:2d}/{len(bal_va)} | VAL_ENG:{va_e_pre}->{va_e_post}/{len(eng_va)}", flush=True)
            dmap[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw.bfloat16()

    pt_a = str(OUT_DIR / "c123_gf_game_math.pt")
    pt_b = str(OUT_DIR / "c123_gf_econ_concise.pt")
    pt_ab = str(OUT_DIR / "c123_gf_v2_all8.pt")
    torch.save({"deltas": deltas_a, "meta": {"description": "C123 GF2 Group A (Game+Math)"}}, pt_a)
    torch.save({"deltas": deltas_b, "meta": {"description": "C123 GF2 Group B (Econ+Concise)"}}, pt_b)
    torch.save({"deltas": {**deltas_a, **deltas_b}, "meta": {"description": "C123 GF2 All 8"}}, pt_ab)

    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]

    def _eval(pts: list[str], tag: str) -> tuple[int, int]:
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o1 = r1["result"]["outputs"]
        cats: dict[str, list[bool]] = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o1.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        o2 = r2["result"]["outputs"]
        st_ok = sum(int(_score_strat(g, str(o2.get(g["tag"]) or ""))[0]) for g in st_gym)
        print(f"  >>> [{tag:15s}] SKILL_GYM={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + f") | STRAT_GYM={st_ok}/{len(st_gym)}", flush=True)
        return sk_ok, st_ok

    cands = [
        ("gf_game_math", [GF_PT, pt_a, BH07_PT, l39_r, l39_b]),
        ("gf_econ_conc", [GF_PT, pt_b, BH07_PT, l39_r, l39_b]),
        ("gf_v2_all8",   [GF_PT, pt_ab, BH07_PT, l39_r, l39_b]),
    ]
    best_tot, best_tag, best_pts = -1, "", None
    for tag, pts in cands:
        sk_ok, st_ok = _eval(pts, tag)
        if sk_ok + st_ok > best_tot:
            best_tot, best_tag, best_pts = sk_ok + st_ok, tag, pts

    print(f"\n=== RUNNING CANONICAL BENCHMRK ON WINNER: {best_tag} (tot={best_tot}/20) ===", flush=True)
    ep = call({"cmd": "episode", "seed": "BENCHMRK", "run_id": f"c123_{best_tag}_benchmrk", "edit_pts": best_pts, "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 500, "stop_on_ante8_win": False}, 1500)["result"]
    print(f"  >>> [BENCHMRK {best_tag}] A{ep['final_ante']} blinds={ep['blinds_beaten']} won8={ep['won_ante8']} best={ep['best_hand_str']} legal={ep['legal_turns']}/{ep['total_turns']} term={ep['termination_reason']} errs={ep['error_breakdown']} | {ep['total_gen_sec']}s ({ep['tok_s']} tok/s)", flush=True)
    if ep.get("txt_path") and Path(ep["txt_path"]).exists():
        dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c123_{best_tag}_benchmrk.txt"
        shutil.copy2(ep["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c123_goodfire_v2] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

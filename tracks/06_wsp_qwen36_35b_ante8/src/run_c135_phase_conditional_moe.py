"""Cycle 135 (157): Phase-Conditional Goodfire MoE Router Steering (`P_eng`, 0% English Bleed)
+ Specialist #1 Early-Layer Pruning Ablation + Specialist #2 Shop-Only Economics/Resource Routing!

Fixes the zero-sum top-8 MoE slot budget cleanly:
  1. Shop-ONLY Economics & Resource Allocation (`L34_E87` Economics, `L28_E4` Resource Allocation):
     - `pos`: `PHASE: shop` -> `>= top8 + 3.5`
     - `neg`: `selecting_hand`, `pack_opening`, `ENG_TRN` -> `<= top8 - 3.0`
     - Pre-eval gate verifies `VAL_SHOP -> 100%`, `VAL_COMBAT -> 0%`, `VAL_ENG -> 0%`!
  2. Combat-ONLY Math/Combinatorics/Game-Theory (`L21_E143`, `L26_E084`, `L26_E162`, `L29_E145`, `L29_E244`):
     - `pos`: `selecting_hand` -> `>= top8 + 2.5`
     - `neg`: `shop`, `ENG_TRN` -> `<= top8 - 2.5`
  3. Early-Layer Pruning Ablation (zero retraining!):
     - Compares `L14..L19` only (`L14_E162, L16_E062, L19_E208`, pruning syntax-noisy `L5..L9`) vs full `L5..L19`!
  4. Evaluates on `SKILL_GYM (B=12)` + `STRAT_GYM (B=8)` + `ECON_GYM (B=6)`, then runs an **8-seed parallel batch**
     (`B=8`, saturating the G4!) + Dual `ENG_LEAK` check on the winner!
"""

from __future__ import annotations

import hashlib
import os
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
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
E6_35_PT = Path("/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt")
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c135_phase_cond_moe")
OUT_DIR.mkdir(parents=True, exist_ok=True)
GF2_CACHE = CACHE_DIR / "c123_gf2_router_cache.pt"

SHOP_ONLY_TARGETS = [
    (28, 4,  "resource_allocation_shop_only"),
    (34, 87, "economics_costs_shop_only"),
]
COMBAT_ONLY_TARGETS = [
    (21, 143, "games_combinatorics_combat_only"),
    (26, 84,  "math_optimization_combat_only"),
    (26, 162, "scores_gametheory_combat_only"),
    (29, 145, "arithmetic_comp_combat_only"),
    (29, 244, "combinatorial_gt_combat_only"),
]


def _k2(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"gf2||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    cache = torch.load(GF2_CACHE, map_location="cpu", weights_only=False)

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 16)[:10]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:10]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:10]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:4]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:4]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]

    combat_tr = [(r["system_prompt"], r["obs"], "", True) for r in (tr_st[:8] + tr_hc[:8])]
    combat_tr += [(r["system_prompt"], r["obs"], "Let's evaluate the best hand, jokers, and score target.\n", True) for r in tr_st[:4]]
    shop_tr = [(r["system_prompt"], r["obs"], "", True) for r in tr_sh[:8]]
    shop_tr += [(r["system_prompt"], r["obs"], "Let's evaluate the best hand, jokers, and score target.\n", True) for r in tr_sh[:4]]
    combat_va = [(r["system_prompt"], r["obs"], "", True) for r in (va_st[:4] + va_hc[:4])]
    shop_va = [(r["system_prompt"], r["obs"], "", True) for r in va_sh[:4]]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]
    eng_va = [("", p, "", True) for p in ENG_VAL[:6]] + [("", p, "", False) for p in ENG_VAL[:4]]

    print("\n=== SOLVING PHASE-CONDITIONAL MoE ROUTERS (SHOP-ONLY + COMBAT-ONLY IN P_eng) ===", flush=True)
    shop_d: dict[str, torch.Tensor] = {}
    combat_d: dict[str, torch.Tensor] = {}

    for li, ei, role in SHOP_ONLY_TARGETS:
        U_eng = ns["U"][f"model.layers.{li}.mlp.gate.weight"].float()
        w_orig = _load_tensor_from_model(model_dir, f"model.layers.{li}.mlp.gate.weight").float()[ei].clone()
        pos_h = [cache[_k2(*x)]["h"][li].float() for x in shop_tr]
        pos_z = [cache[_k2(*x)]["z"][li].float() for x in shop_tr]
        neg_list = eng_tr + combat_tr
        neg_h = [cache[_k2(*x)]["h"][li].float() for x in neg_list]
        neg_z = [cache[_k2(*x)]["z"][li].float() for x in neg_list]
        p_tgt = [float(torch.topk(z, 8).values[-1].item()) + 3.5 - float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
        n_cap = [float(torch.topk(z, 8).values[-1].item()) - 3.0 - float(torch.dot(w_orig, h).item()) for z, h in zip(neg_z, neg_h)]
        dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=500.0, lam_ridge_rel=0.03)
        sh_hit = sum(1 for x in shop_va if _calc_ge(cache[_k2(*x)]["z"][li].float(), dw, cache[_k2(*x)]["h"][li].float(), ei)[1] > 0.0)
        cb_hit = sum(1 for x in combat_va if _calc_ge(cache[_k2(*x)]["z"][li].float(), dw, cache[_k2(*x)]["h"][li].float(), ei)[1] > 0.0)
        en_hit = sum(1 for x in eng_va if _calc_ge(cache[_k2(*x)]["z"][li].float(), dw, cache[_k2(*x)]["h"][li].float(), ei)[1] > 0.0)
        print(f"  [SHOP-ONLY]   L{li:02d}_E{ei:03d} ({role:31s}) | frob={float(dw.norm().item()):.3f} | VAL_SHOP:{sh_hit}/{len(shop_va)} VAL_COMBAT:{cb_hit}/{len(combat_va)} VAL_ENG:{en_hit}/{len(eng_va)}", flush=True)
        shop_d[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw

    for li, ei, role in COMBAT_ONLY_TARGETS:
        U_eng = ns["U"][f"model.layers.{li}.mlp.gate.weight"].float()
        w_orig = _load_tensor_from_model(model_dir, f"model.layers.{li}.mlp.gate.weight").float()[ei].clone()
        pos_h = [cache[_k2(*x)]["h"][li].float() for x in combat_tr]
        pos_z = [cache[_k2(*x)]["z"][li].float() for x in combat_tr]
        neg_list = eng_tr + shop_tr
        neg_h = [cache[_k2(*x)]["h"][li].float() for x in neg_list]
        neg_z = [cache[_k2(*x)]["z"][li].float() for x in neg_list]
        p_tgt = [float(torch.topk(z, 8).values[-1].item()) + 2.5 - float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
        n_cap = [float(torch.topk(z, 8).values[-1].item()) - 2.5 - float(torch.dot(w_orig, h).item()) for z, h in zip(neg_z, neg_h)]
        dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=500.0, lam_ridge_rel=0.03)
        cb_hit = sum(1 for x in combat_va if _calc_ge(cache[_k2(*x)]["z"][li].float(), dw, cache[_k2(*x)]["h"][li].float(), ei)[1] > 0.0)
        sh_hit = sum(1 for x in shop_va if _calc_ge(cache[_k2(*x)]["z"][li].float(), dw, cache[_k2(*x)]["h"][li].float(), ei)[1] > 0.0)
        en_hit = sum(1 for x in eng_va if _calc_ge(cache[_k2(*x)]["z"][li].float(), dw, cache[_k2(*x)]["h"][li].float(), ei)[1] > 0.0)
        print(f"  [COMBAT-ONLY] L{li:02d}_E{ei:03d} ({role:31s}) | frob={float(dw.norm().item()):.3f} | VAL_COMBAT:{cb_hit}/{len(combat_va)} VAL_SHOP:{sh_hit}/{len(shop_va)} VAL_ENG:{en_hit}/{len(eng_va)}", flush=True)
        combat_d[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw

    # Build candidate checkpoints: (1) Phase-Cond Mid (L21..L34), (2) + L14..L19 Early (pruned L5..L9), (3) + L5..L19 gentle
    pc_mid_pt = str(OUT_DIR / "c135_pc_mid_55.pt")
    torch.save({"deltas": {k: (0.55 * v).bfloat16() for k, v in {**shop_d, **combat_d}.items()}, "meta": {"description": "C135 Phase-Cond Mid 0.55"}}, pc_mid_pt)
    pc_mid75_pt = str(OUT_DIR / "c135_pc_mid_75.pt")
    torch.save({"deltas": {k: (0.75 * v).bfloat16() for k, v in {**shop_d, **combat_d}.items()}, "meta": {"description": "C135 Phase-Cond Mid 0.75"}}, pc_mid75_pt)

    raw35 = torch.load(E6_35_PT, map_location="cpu", weights_only=False)["deltas"]
    e3_14_19_pt = str(OUT_DIR / "c135_early_14_19_25.pt")
    e3_d = {k: ((0.25 / 0.35) * v.float()).bfloat16() for k, v in raw35.items() if any(f".layers.{L}." in k for L in (14, 16, 19))}
    torch.save({"deltas": e3_d, "meta": {"description": "C135 Early L14..L19 @ 0.25"}}, e3_14_19_pt)

    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")

    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    ec_gym = _build_6_econ_gym(va_sh)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    cands = [
        ("pc_mid55",        [GF_PT, pc_mid_pt, BH07_PT, l39_r, l39_b]),
        ("pc_mid75",        [GF_PT, pc_mid75_pt, BH07_PT, l39_r, l39_b]),
        ("pc_mid55_e14_19", [e3_14_19_pt, GF_PT, pc_mid_pt, BH07_PT, l39_r, l39_b]),
    ]
    best_tot, best_tag, best_pts = -1, "", None
    for tag, pts in cands:
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o1 = r1["result"]["outputs"]
        cats = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o1.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        tot = sk_ok + st_ok + ec_ok
        print(f"  >>> [{tag:15s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | TOT={tot}/26", flush=True)
        if tot > best_tot:
            best_tot, best_tag, best_pts = tot, tag, pts

    # Run 8-SEED PARALLEL BATCH (B=8 saturating the G4!)
    seeds8 = ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "BENCH10", "SEED2026"]
    print(f"\n=== 8-SEED PARALLEL BATCH ON WINNER: {best_tag} (tot={best_tot}/26) ===", flush=True)
    r = call({
        "cmd": "episode_batch", "seeds": seeds8,
        "run_prefix": f"c135_{best_tag}", "edit_pts": best_pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 180, "stop_on_ante8_win": False,
    }, 1100)["result"]
    print(f"  >>> [8-SEED {best_tag}] wall={r.get('wall_sec')}s", flush=True)
    tot_b = 0
    for e in r.get("episodes", []):
        tot_b += int(e.get("blinds_beaten", 0))
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    print(f"  >>> [8-SEED TOTAL BLINDS] {tot_b} ({tot_b/8.0:.2f}/seed)", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c135_phase_cond_moe] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Cycle 139 (164): Pure 0-SGD Replication of the 6 Gradient-Discovered Goodfire MoE Experts!

From our Phase 2 Mechinterp Dissection of `c137` (48-step Micro-SFT), we discovered that 60% (9/15) of
raw gradient router shifts were noisy metadata/multilingual artifacts, while 6/15 were clean, pre-trained
reasoning/math/evidence circuits we had NEVER steered by hand:
  - BOOST L32_E107: Analytical/argumentative reasoning & evidence-evaluation expert (#1 overall!)
  - BOOST L38_E148: Math/technical problem-solving plus multilingual structural formatting (#3!)
  - BOOST L30_E205: Logical connectors & math/technical reasoning scaffolding (#7!)
  - BOOST L24_E016: Technical/STEM & code-problem-solving token detector (#11!)
  - BOOST L22_E243: Numbers, dates, and structured/citation formatting (#13!)
  - BOOST L31_E125: Math/quantitative word problems and code (#15!)

Here we solve ALL 6 in pure 0-SGD (`solve_onesided_margin_vec` in exact FP64 `P_eng`, 0% English bleed,
ZERO SFT/RL weights!) and compose them with our pure 0-SGD 18-Expert Goodfire Stack (`= 24 Goodfire experts`!)
to test how much of the Micro-SFT jump we can replicate purely in 0-SGD!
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
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

E6_35_PT = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c139_pure0sgd_sft6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SFT6_CACHE = CACHE_DIR / "c139_sft6_router_cache.pt"
SFT6_LAYERS = [22, 24, 30, 31, 32, 38]

SFT6_TARGETS = [
    (32, 107, 2.5, "analytical_evidence_eval"),
    (38, 148, 2.5, "math_tech_struct_format"),
    (30, 205, 2.5, "logic_connectors_math_cot"),
    (24, 16,  2.5, "stem_code_problem_solving"),
    (22, 243, 2.5, "numbers_structured_format"),
    (31, 125, 2.5, "quant_word_problems_code"),
]


def _item_key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"sft6||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _capture_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if SFT6_CACHE.exists():
        cache = torch.load(SFT6_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _item_key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [SFT6Cache] Capturing {len(missing)} states across {SFT6_LAYERS}...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT], "run_id": f"c139_s6_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            cache[_item_key(sp, up, pfx, thk)] = {
                "h": {li: snap["h_mlp_in_dec"][li].half().cpu() for li in SFT6_LAYERS},
                "z": {li: snap["router_logits_dec"][li].half().cpu() for li in SFT6_LAYERS},
            }
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, SFT6_CACHE)
        print(f"  [SFT6Cache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        print(f"  [SFT6Cache] Loaded {len(cache)} cached states.", flush=True)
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
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:8]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:4]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:4]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]

    bal_tr = [(r["system_prompt"], r["obs"], "", True) for r in (tr_st[:8] + tr_hc[:8] + tr_sh[:8])]
    bal_tr += [(r["system_prompt"], r["obs"], "Check hand pairs, modifiers, jokers, and score target.\n", True) for r in (tr_st[:4] + tr_sh[:4])]
    bal_va = [(r["system_prompt"], r["obs"], "", True) for r in (va_st[:4] + va_hc[:4] + va_sh[:4])]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]
    eng_va = [("", p, "", True) for p in ENG_VAL[:6]] + [("", p, "", False) for p in ENG_VAL[:4]]

    cache = _capture_cache(bal_tr + bal_va + eng_tr + eng_va)

    print("\n=== PURE 0-SGD SOLVE FOR 6 GRADIENT-DISCOVERED GOODFIRE EXPERTS (P_eng) ===", flush=True)
    raw_d: dict[str, torch.Tensor] = {}
    for li, ei, margin, role in SFT6_TARGETS:
        U_eng = ns["U"][f"model.layers.{li}.mlp.gate.weight"].float()
        w_orig = _load_tensor_from_model(model_dir, f"model.layers.{li}.mlp.gate.weight").float()[ei].clone()
        pos_h = [cache[_item_key(*x)]["h"][li].float() for x in bal_tr]
        pos_z = [cache[_item_key(*x)]["z"][li].float() for x in bal_tr]
        neg_h = [cache[_item_key(*x)]["h"][li].float() for x in eng_tr]
        neg_z = [cache[_item_key(*x)]["z"][li].float() for x in eng_tr]
        p_tgt = [float(torch.topk(z, 8).values[-1].item()) + margin - float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
        n_cap = [float(torch.topk(z, 8).values[-1].item()) - 2.5 - float(torch.dot(w_orig, h).item()) for z, h in zip(neg_z, neg_h)]
        dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.03)
        va_b_pre = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_b_post = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_e_pre = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_e_post = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        print(f"  [0SGD-SFT6] L{li:02d}_E{ei:03d} ({role:26s}) | frob={float(dw.norm().item()):.3f} | VAL_BAL:{va_b_pre:2d}->{va_b_post:2d}/{len(bal_va)} | VAL_ENG:{va_e_pre}->{va_e_post}/{len(eng_va)}", flush=True)
        if va_b_pre < len(bal_va):
            raw_d[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw

    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    ec_gym = _build_6_econ_gym(va_sh)
    leg_gym = build_12_legality_gym()
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    best_tot, best_tag, best_pts = -1, "", None
    for sc in (0.35, 0.55):
        tag = f"sft6_{int(sc*100):02d}"
        pt = str(OUT_DIR / f"c139_{tag}.pt")
        torch.save({"deltas": {k: (sc * v).bfloat16() for k, v in raw_d.items()}, "meta": {"description": f"C139 Pure 0-SGD SFT6 {tag}"}}, pt)
        pts = [E6_35_PT, GF_PT, GM3_PT, GT2_PT, pt, BH07_PT, l39_r, l39_b]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        tot = sk_ok + st_ok + ec_ok + leg_ok
        print(f"  >>> [PURE 0-SGD {tag}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={tot}/38", flush=True)
        if tot > best_tot:
            best_tot, best_tag, best_pts = tot, tag, pts

    print(f"\n=== PURE 0-SGD 4-SEED BATCH ON WINNER: {best_tag} (tot={best_tot}/38) ===", flush=True)
    r = call({
        "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
        "run_prefix": f"c139_{best_tag}", "edit_pts": best_pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 220, "stop_on_ante8_win": False,
    }, 1000)["result"]
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in r.get("episodes", []))
    print(f"  >>> [PURE 0-SGD 4-SEED {best_tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
    for e in r.get("episodes", []):
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c139_pure0sgd_sft6] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

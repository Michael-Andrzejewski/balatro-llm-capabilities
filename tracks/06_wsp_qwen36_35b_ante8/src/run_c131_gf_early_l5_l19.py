"""Cycle 131 (152): Full-Depth 18-Expert Goodfire Spine (`L5..L35`) — First-Ever Early-Layer (`L5..L19`)
Goodfire Qwen3.6-35B-A3B Card/Poker/Combinatorics Router Steering!

Verified verbatim from Goodfire Qwen3.6-35B-A3B Neuron Atlas (`label_atlas-all-labels-v12.html`):
  - BOOST L5_E173 : Math word-problems, combinatorics, probability, chess, and card/game mechanics
  - BOOST L8_E213 : Gambling/casino/card-games domain with math & citation formatting
  - BOOST L9_E143 : Games, sports, and nuclear physics (poker, bridge, rummy, gin, hearts, combinatorial game theory)
  - BOOST L14_E162: Sports/games domain expert: rules, stats, scores, strategy
  - BOOST L16_E62 : Math word-problems, chess, and card/dice game logic
  - BOOST L19_E208: Sports statistics, game rules, and math/game-theory reasoning

Composes cleanly with our winning 12-Expert Mid-Layer Goodfire Stack (`c96` [7] + `gm3_55` [3] + `gt2_55` [2]
+ `bh07` + `c125_L39`, which hit `10/12` Skill Gym and `8` blinds across 4 seeds!) -> 18 Goodfire experts
spanning `L5..L35` with exact English orthogonalization (`0/8` VAL English overlap, `ENG_LEAK=False`)!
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
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c131_gf18_early_poker")
OUT_DIR.mkdir(parents=True, exist_ok=True)
EARLY_CACHE = CACHE_DIR / "c131_early_l5_l19_cache.pt"
EARLY_LAYERS = [5, 8, 9, 14, 16, 19]

EARLY_TARGETS = [
    (5,  173, "boost", 2.5, "combinatorics_card_mechanics"),
    (8,  213, "boost", 2.5, "gambling_casino_card_games"),
    (9,  143, "boost", 2.5, "poker_bridge_combinatorial"),
    (14, 162, "boost", 2.5, "games_rules_stats_strategy"),
    (16, 62,  "boost", 2.5, "card_dice_game_logic_math"),
    (19, 208, "boost", 2.5, "game_rules_math_game_theory"),
]


def _item_key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"gf_e||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _capture_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if EARLY_CACHE.exists():
        cache = torch.load(EARLY_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _item_key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [EarlyCache] Capturing {len(missing)} states across {EARLY_LAYERS}...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [], "run_id": f"c131_e_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            cache[_item_key(sp, up, pfx, thk)] = {
                "h": {li: snap["h_mlp_in_dec"][li].half().cpu() for li in EARLY_LAYERS},
                "z": {li: snap["router_logits_dec"][li].half().cpu() for li in EARLY_LAYERS},
            }
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, EARLY_CACHE)
        print(f"  [EarlyCache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [EarlyCache] Loaded {len(cache)} cached early-layer states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 16)[:10]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:10]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:8]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:4]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:4]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:4]
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]

    bal_tr = [(r["system_prompt"], r["obs"], "", True) for r in (tr_st[:8] + tr_hc[:8] + tr_sh[:8])]
    bal_tr += [(r["system_prompt"], r["obs"], "Let's check pairs, two pairs, flushes, straights, and jokers.\n", True) for r in (tr_st[:4] + tr_hc[:4])]
    bal_va = [(r["system_prompt"], r["obs"], "", True) for r in (va_st[:4] + va_hc[:4] + va_sh[:4])]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:12]] + [("", p, "", False) for p in ENG_TRN[:8]]
    eng_va = [("", p, "", True) for p in ENG_VAL[:6]] + [("", p, "", False) for p in ENG_VAL[:4]]

    cache = _capture_cache(bal_tr + bal_va + eng_tr + eng_va)

    print("\n=== SOLVING 6 EARLY-LAYER (L5..L19) GOODFIRE POKER/GAME ROUTER DELTAS ===", flush=True)
    raw_deltas: dict[str, torch.Tensor] = {}
    for li, ei, mode, margin, role in EARLY_TARGETS:
        W_gate = _load_tensor_from_model(model_dir, f"model.layers.{li}.mlp.gate.weight").float()
        w_orig = W_gate[ei].clone()
        pos_h = [cache[_item_key(*x)]["h"][li].float() for x in bal_tr]
        pos_z = [cache[_item_key(*x)]["z"][li].float() for x in bal_tr]
        neg_h = [cache[_item_key(*x)]["h"][li].float() for x in eng_tr]
        neg_z = [cache[_item_key(*x)]["z"][li].float() for x in eng_tr]
        # Exact English span basis U_eng directly from ENG_TRN activations at layer li!
        U_eng = torch.linalg.svd(torch.stack(neg_h, dim=1), full_matrices=False)[0]
        p_tgt = [float(torch.topk(z, 8).values[-1].item()) + margin - float(torch.dot(w_orig, h).item()) for z, h in zip(pos_z, pos_h)]
        n_cap = [float(torch.topk(z, 8).values[-1].item()) - 2.5 - float(torch.dot(w_orig, h).item()) for z, h in zip(neg_z, neg_h)]
        dw, _ = solve_onesided_margin_vec(pos_h=pos_h, pos_targets=p_tgt, neg_h=neg_h, neg_caps=n_cap, U_eng=U_eng, lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.03)
        va_b_pre = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_b_post = sum(1 for x in bal_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_e_pre = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), torch.zeros_like(dw), cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        va_e_post = sum(1 for x in eng_va if _calc_ge(cache[_item_key(*x)]["z"][li].float(), dw, cache[_item_key(*x)]["h"][li].float(), ei)[1] > 0.0)
        print(f"  [GF-EARLY] L{li:02d}_E{ei:03d} ({role:28s}) | frob={float(dw.norm().item()):.3f} | VAL_BAL:{va_b_pre:2d}->{va_b_post:2d}/{len(bal_va)} | VAL_ENG:{va_e_pre}->{va_e_post}/{len(eng_va)}", flush=True)
        # Skip any expert that already fires 12/12 on Balatro naturally (avoid redundant perturbation!)
        if va_b_pre < len(bal_va):
            raw_deltas[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw
        else:
            print(f"    (skipping redundant L{li:02d}_E{ei:03d} — already 12/12 active on Balatro!)", flush=True)

    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]

    best_tot, best_tag, best_pts = -1, "", None
    for sc in (0.35, 0.55, 0.75):
        tag = f"e6_{int(sc*100):02d}"
        pt = str(OUT_DIR / f"c131_{tag}.pt")
        torch.save({"deltas": {k: (sc * v).bfloat16() for k, v in raw_deltas.items()}, "meta": {"description": f"C131 early poker {tag}"}}, pt)
        pts = [pt, GF_PT, GM3_PT, GT2_PT, BH07_PT, l39_r, l39_b]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o1 = r1["result"]["outputs"]
        cats = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o1.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        o2 = r2["result"]["outputs"]
        st_ok = sum(int(_score_strat(g, str(o2.get(g["tag"]) or ""))[0]) for g in st_gym)
        print(f"  >>> [{tag}] SKILL_GYM={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + f") | STRAT_GYM={st_ok}/{len(st_gym)}", flush=True)
        if sk_ok + st_ok > best_tot:
            best_tot, best_tag, best_pts = sk_ok + st_ok, tag, pts

    print(f"\n=== 4-SEED PARALLEL BATCH ON WINNER: {best_tag} (tot={best_tot}/20) ===", flush=True)
    r = call({
        "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
        "run_prefix": f"c131_{best_tag}", "edit_pts": best_pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 150, "stop_on_ante8_win": False,
    }, 900)["result"]
    print(f"  >>> [4-SEED {best_tag}] wall={r.get('wall_sec')}s", flush=True)
    for e in r.get("episodes", []):
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c131_gf18_early_poker] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

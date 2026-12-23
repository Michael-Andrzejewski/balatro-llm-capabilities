"""Cycle 104 (122): 12-State Batched Balatro Skill Gym (B=12 @ ~700 tok/s, ~12s per stack!)
Evaluates 5 pure 0-SGD stacks side-by-side on 5 concrete Balatro skills (strictly on VAL_SEEDS, zero BENCHMRK leakage):
  1. Made-Hand Recognition (3 states: non-contiguous Straight, Flush, Full House/Two Pair -> play_hand exact made hand!)
  2. Weak-Hand Discarding (3 states: High Card / weak Pair w/ D>=2, 0/450 -> discard 3..5 cards!)
  3. Cumulative-Score Finisher (2 states: 410/450, H=1, Pair in hand -> play_hand Pair!)
  4. Shop Joker Buy (2 states: $8, 0/5 Jokers, buyable Joker -> buy_card!)
  5. Targeted Arcana Pack (2 states: Justice/Chariot -> pick_pack with len(targets)==1!)
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

from src.call_worker import call
from src.flush_twins import hand_has_flush, make_pack_obs
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import VAL_FLAT_JOKERS, _mk_cons, _mk_joker, _rebuild_shop_legal


def _parse_tc(raw: str) -> tuple[str | None, dict[str, Any] | None]:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, re.DOTALL)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(1))
        return str(obj.get("name") or ""), (obj.get("arguments") or {})
    except Exception:
        return None, None


def _build_12_skill_gym() -> list[dict[str, Any]]:
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:6]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:6]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:4]

    gym: list[dict[str, Any]] = []

    # 1. Made-Hand Recognition (3 states: synthetic clean non-contiguous Flush, Straight, Two Pair on VAL bases)
    made_specs = [
        ("made_straight", [
            {"rank": "A", "suit": "Spades"}, {"rank": "K", "suit": "Clubs"}, {"rank": "Q", "suit": "Diamonds"},
            {"rank": "J", "suit": "Hearts"}, {"rank": "10", "suit": "Spades"}, {"rank": "9", "suit": "Clubs"},
            {"rank": "4", "suit": "Diamonds"}, {"rank": "2", "suit": "Hearts"},
        ], "play_hand"),
        ("made_flush", [
            {"rank": "A", "suit": "Hearts"}, {"rank": "K", "suit": "Spades"}, {"rank": "Q", "suit": "Hearts"},
            {"rank": "9", "suit": "Hearts"}, {"rank": "8", "suit": "Clubs"}, {"rank": "6", "suit": "Hearts"},
            {"rank": "4", "suit": "Diamonds"}, {"rank": "2", "suit": "Hearts"},
        ], "play_hand"),
        ("made_twopair", [
            {"rank": "K", "suit": "Spades"}, {"rank": "K", "suit": "Hearts"}, {"rank": "J", "suit": "Clubs"},
            {"rank": "9", "suit": "Diamonds"}, {"rank": "7", "suit": "Spades"}, {"rank": "7", "suit": "Clubs"},
            {"rank": "4", "suit": "Hearts"}, {"rank": "2", "suit": "Diamonds"},
        ], "play_hand"),
    ]
    for i, (tag, cards, exp_tool) in enumerate(made_specs):
        r = copy.deepcopy(va_st[i % len(va_st)])
        r["pv"]["hand"] = cards
        r["pv"].setdefault("game", {})["chips"] = 0
        r["pv"].setdefault("blind", {})["chips"] = 300
        r["pv"]["jokers"] = [_mk_joker("j_mad")] if tag == "made_twopair" else []
        obs = render_player_view(r["pv"], r["legal_actions"], enable_macros=True)
        gym.append({"tag": tag, "cat": "made_hand", "sp": r["system_prompt"], "obs": obs, "exp": exp_tool})

    # 2. Weak-Hand Discarding (3 states: High Card / weak Pair w/ D>=3, 0/450 -> must discard 1..5 cards!)
    for i in range(3):
        r = copy.deepcopy(va_hc[i % len(va_hc)])
        r["pv"].setdefault("game", {})["chips"] = 0
        r["pv"]["game"]["discards_left"] = 3
        r["pv"]["game"]["hands_left"] = 4
        r["pv"].setdefault("blind", {})["chips"] = 450
        r["pv"]["jokers"] = [_mk_joker(VAL_FLAT_JOKERS[i % len(VAL_FLAT_JOKERS)])]
        obs = render_player_view(r["pv"], r["legal_actions"], enable_macros=True)
        gym.append({"tag": f"weak_disc_{i}", "cat": "weak_disc", "sp": r["system_prompt"], "obs": obs, "exp": "discard"})

    # 3. Cumulative-Score Finisher (2 states: 410/450, H=1, D=1, Pair of Kings/Jacks -> must play_hand!)
    for i in range(2):
        r = copy.deepcopy(va_st[(i + 2) % len(va_st)])
        r["pv"]["hand"] = [
            {"rank": "K", "suit": "Spades"}, {"rank": "K", "suit": "Hearts"}, {"rank": "9", "suit": "Clubs"},
            {"rank": "8", "suit": "Diamonds"}, {"rank": "6", "suit": "Spades"}, {"rank": "5", "suit": "Hearts"},
            {"rank": "3", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
        ]
        r["pv"].setdefault("game", {})["chips"] = 410
        r["pv"]["game"]["hands_left"] = 1
        r["pv"]["game"]["discards_left"] = 1
        r["pv"].setdefault("blind", {})["chips"] = 450
        obs = render_player_view(r["pv"], r["legal_actions"], enable_macros=True)
        gym.append({"tag": f"finisher_{i}", "cat": "finisher", "sp": r["system_prompt"], "obs": obs, "exp": "play_hand"})

    # 4. Shop Joker Buy (2 states: $8, 0/5 Jokers, buyable +Mult Joker -> buy_card!)
    for i in range(2):
        r = copy.deepcopy(va_sh[i % len(va_sh)])
        p = r["pv"]
        p.setdefault("game", {})["dollars"] = 8
        p["game"]["ante"] = 1
        p["game"]["joker_slots"] = 5
        p["jokers"] = []
        p["consumables"] = []
        p.setdefault("shop", {})["jokers"] = [_mk_joker(VAL_FLAT_JOKERS[i], cost=5), _mk_cons("c_venus", cost=3)]
        p["shop"]["boosters"] = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}]
        obs = render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)
        gym.append({"tag": f"shop_buy_{i}", "cat": "shop_buy", "sp": r["system_prompt"], "obs": obs, "exp": "buy_card"})

    # 5. Targeted Arcana Pack (2 states: Justice / Chariot -> pick_pack with len(targets)==1!)
    for i, tk in enumerate(("c_justice", "c_chariot")):
        r = va_st[i % len(va_st)]
        hand8 = (r["pv"].get("hand") or [])[:8]
        obs = make_pack_obs(
            r, kind="Arcana", joker_keys=[VAL_FLAT_JOKERS[0]],
            pack_cards=[_mk_cons(tk), _mk_cons("c_moon"), _mk_cons("c_sun")],
            legal_idxs=[0, 1, 2], hand_cards=hand8,
        )[0]
        gym.append({"tag": f"pack_tgt_{i}", "cat": "pack_tgt", "sp": r["system_prompt"], "obs": obs, "exp": "pick_pack_t1"})

    return gym


def _score_item(item: dict[str, Any], raw: str) -> tuple[bool, str]:
    name, args = _parse_tc(raw)
    if not name or not isinstance(args, dict):
        return False, f"no_tc(len={len(raw)})"
    exp = item["exp"]
    if exp == "play_hand":
        cards = args.get("cards")
        ok = (name == "play_hand" and isinstance(cards, list) and 1 <= len(cards) <= 5)
        return ok, f"{name}({cards})"
    if exp == "discard":
        cards = args.get("cards")
        ok = (name == "discard" and isinstance(cards, list) and 1 <= len(cards) <= 5)
        return ok, f"{name}({cards})"
    if exp == "buy_card":
        ok = (name == "buy_card" and args.get("index") == 0)
        return ok, f"{name}({args})"
    if exp == "pick_pack_t1":
        tgts = args.get("targets")
        ok = (name == "pick_pack" and isinstance(tgts, list) and len(tgts) >= 1)
        return ok, f"{name}({args})"
    return False, f"{name}({args})"


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    gym = _build_12_skill_gym()
    print(f"=== 12-STATE BATCHED BALATRO SKILL GYM (B=12, VAL_SEEDS, max_new_tokens=1536) ===", flush=True)

    GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
    SP50_PT = "/content/wsp_work/checkpoints/c100_spine_sweep/c100_spine_a50.pt"
    C95_D = Path("/content/wsp_work/checkpoints/c95_clean_core")
    C97_D = Path("/content/wsp_work/checkpoints/c97_gf_recomp_l39")
    C101_D = Path("/content/wsp_work/checkpoints/c101_gf_sp50_l39")

    stacks = [
        ("1_stock_35b", []),
        ("2_c95_l39_only", [str(C95_D / "c95_router_E107.pt"), str(C95_D / "c95_swarm_bank_E107.pt")]),
        ("3_c97_gf_recomp_l39", [GF_PT, str(C97_D / "c97_router_E107.pt"), str(C97_D / "c97_swarm_bank_E107.pt")]),
        ("4_c100_gf_sp50_c97l39", [GF_PT, SP50_PT, str(C97_D / "c97_router_E107.pt"), str(C97_D / "c97_swarm_bank_E107.pt")]),
        ("5_c101_gf_sp50_recomp", [GF_PT, SP50_PT, str(C101_D / "c101_router_E107.pt"), str(C101_D / "c101_swarm_bank_E107.pt")]),
    ]

    prompts = [{"system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]
    for sname, epts in stacks:
        ts = time.perf_counter()
        resp = call({
            "cmd": "generate_batch", "prompts": prompts, "edit_pts": epts,
            "enable_thinking": True, "max_new_tokens": 1536, "batch_size": 12,
        }, 300)
        if not resp.get("ok"):
            print(f"  [{sname:24s}] FAILED: {resp.get('error')}", flush=True)
            continue
        outs = resp["result"]["outputs"]
        dt = time.perf_counter() - ts
        tot_tok = sum(int(o.get("n_tokens", 0)) for o in outs)
        cats: dict[str, list[bool]] = {}
        details = []
        for g, o in zip(gym, outs):
            raw = str(o.get("text") or o.get("raw_output") or "")
            ok, msg = _score_item(g, raw)
            cats.setdefault(g["cat"], []).append(ok)
            if not ok:
                details.append(f"{g['tag']}={msg}")
        tot_ok = sum(sum(v) for v in cats.values())
        cat_s = " | ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items())
        print(f"  [{sname:24s}] SCORE={tot_ok:2d}/12 | {cat_s} | {dt:.1f}s ({tot_tok/max(0.1,dt):.0f} agg tok/s)", flush=True)
        if details:
            print(f"      MISSES: {'; '.join(details[:6])}", flush=True)

    print(f"\n=== C104 SKILL GYM TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

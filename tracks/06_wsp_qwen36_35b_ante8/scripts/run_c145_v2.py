"""Cycle 145 (172): Exact-Optimal Structured-<think> Micro-SFT + Goodfire-Filtered Router Mask + 0-SGD Mechinterp Augmentation.

Fixes `c143`'s over-compression while keeping `c137`'s winning Rank-4 + MoE-router geometry:
  1. ~120 exact-optimal Combat <think> traces (125-165t, full 8-card scan, Flush/Straight/FH/4oK,
     Steel/Gold holds, Glass/Poly/RedSeal plays, Boss rules, Play-vs-Discard pace EV) on TRAIN_SEEDS ONLY.
  2. ~128 exact-optimal Shop/Econ/Joker/Pack/Blind <think> traces (90-130t, $25 interest, Ante 1-2 +Mult,
     Ante 3-5 xMult, Ante 5-8 5/5 sell_card->xMult, +Mult LEFT of xMult reorder_jokers, S-tier vouchers) on TRAIN_SEEDS ONLY.
  3. Starts on top of 18-Expert Goodfire WSP Base (`E6, GF, GM3, GT2`).
     - Trains Rank-4 LoRA on `L16..L39` `shared_expert.down_proj` (64 steps, grad_accum=4, lr=3.5e-4, ATTN_O FROZEN!).
     - Tunes `mlp.gate` (lr=2e-5) MASKED strictly to the 6 Goodfire-verified math/STEM/logic experts
       `(32,107), (38,148), (30,205), (24,16), (22,243), (31,125)` so ZERO multilingual/metadata noise rows move!
  4. Immediately applies 0-SGD Mechinterp `P_eng` + Rank-2 SVD + 1.30x amplification and benchmarks BOTH
     `c145_raw` and `c145_peng_amp130` on 4 Gyms (38 items) + 4-Seed Parallel Batch (`BENCHMRK, VAL01..03`) + Dual `ENG_LEAK`.
"""

from __future__ import annotations

import copy
import gc
import itertools
import json
import os
import random
import signal
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psutil

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.balatro_tooltips import (
    EDITION_NAMES,
    ENHANCEMENT_NAMES,
    RANK_SHORT,
    SEAL_NAMES,
    SUIT_SHORT,
    center_name,
    center_tooltip,
)
from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import (
    CHIPS_ECON_PAD_TRAIN,
    S_TIER_VOUCHERS_TRAIN,
    make_5of5_planet_celestial_obs,
    make_hermit_temp_shop_obs,
    make_joker_order_shop_obs,
    make_pack_obs,
    make_rich_reroll_shop_obs,
    make_voucher_shop_obs,
)
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    TRAIN_PURE_PLUSMULT_JOKERS,
    TRAIN_PURE_XMULT_JOKERS,
    TRAIN_XMULT_JOKERS,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
)

CACHE_DIR = Path("/content/wsp_work/cache")
E6_PT = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
R125_PT = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_router_E107.pt"
B125_PT = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_swarm_bank_E107.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c145_oracle_rft")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LORA_LAYERS = list(range(16, 40))
GOODFIRE_VERIFIED_EXPERTS = [
    (32, 107),  # analytical/evidence #1
    (38, 148),  # math/structured #3
    (30, 205),  # logic/math CoT #7
    (24, 16),   # STEM/code #11
    (22, 243),  # numbers/format #13
    (31, 125),  # quant word problems #15
]

# === SPECIALIST #1: EXACT-OPTIMAL COMBAT <THINK> GENERATOR ===
RANK_VAL = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14}
RANK_CHIPS = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "Jack": 10, "Queen": 10, "King": 10, "Ace": 11}
BASE_HANDS = {
    "Straight Flush": (100, 8), "Four of a Kind": (60, 7), "Full House": (40, 4),
    "Flush": (35, 4), "Straight": (30, 4), "Three of a Kind": (30, 3),
    "Two Pair": (20, 2), "Pair": (10, 2), "High Card": (5, 1),
}
FIVE_CARD_HANDS = frozenset({"Straight Flush", "Four of a Kind", "Full House", "Flush", "Straight"})
HOLD_KEYS = frozenset({"m_steel", "m_gold"})
PLAY_MOD_KEYS = frozenset({"m_glass", "m_bonus", "m_mult"})


def _fmt_c(c: dict[str, Any], i: int) -> str:
    if c.get("face_down"):
        return f"[{i}]??"
    k = str(c.get("key") or "c_base")
    base = "Stone" if k == "m_stone" else f"{RANK_SHORT.get(str(c.get('rank', '')), '?')}{SUIT_SHORT.get(str(c.get('suit', '')), '?')}"
    tags = []
    if k in ENHANCEMENT_NAMES and k != "m_stone":
        tags.append(ENHANCEMENT_NAMES[k])
    ed = c.get("edition")
    if isinstance(ed, str) and ed.lower() in EDITION_NAMES:
        tags.append(EDITION_NAMES[ed.lower()])
    if c.get("seal"):
        tags.append(SEAL_NAMES.get(str(c["seal"]), str(c["seal"])))
    if c.get("debuff"):
        tags.append("DEBUFF")
    if c.get("forced"):
        tags.append("FORCED")
    return f"[{i}]{base}" + (f"({','.join(tags)})" if tags else "")


def _classify_and_scoring(hand: list[dict], idxs: tuple[int, ...]) -> tuple[str, list[int]]:
    non_stone = [i for i in idxs if hand[i].get("key") != "m_stone" and not hand[i].get("face_down")]
    stones = [i for i in idxs if hand[i].get("key") == "m_stone"]
    if not non_stone:
        return "High Card", list(stones)
    rvals = [(i, RANK_VAL.get(str(hand[i].get("rank", "")), 0)) for i in non_stone]
    rc = Counter(v for _, v in rvals)
    groups = sorted(rc.items(), key=lambda kv: (-kv[1], -kv[0]))
    is_flush = False
    if len(non_stone) == 5:
        wilds = sum(1 for i in non_stone if hand[i].get("key") == "m_wild" and not hand[i].get("debuff"))
        sc = Counter(hand[i].get("suit") for i in non_stone if hand[i].get("key") != "m_wild")
        is_flush = (not sc) or (sc.most_common(1)[0][1] + wilds >= 5)
    uvals = sorted({v for _, v in rvals})
    is_straight = (len(non_stone) == 5 and len(uvals) == 5 and (uvals[-1] - uvals[0] == 4 or uvals == [2, 3, 4, 5, 14]))
    if is_flush and is_straight:
        return "Straight Flush", list(non_stone) + stones
    if groups[0][1] >= 4:
        r0 = groups[0][0]
        return "Four of a Kind", [i for i, v in rvals if v == r0] + stones
    if groups[0][1] == 3 and len(groups) > 1 and groups[1][1] >= 2:
        return "Full House", list(non_stone) + stones
    if is_flush:
        return "Flush", list(non_stone) + stones
    if is_straight:
        return "Straight", list(non_stone) + stones
    if groups[0][1] == 3:
        r0 = groups[0][0]
        return "Three of a Kind", [i for i, v in rvals if v == r0] + stones
    if groups[0][1] == 2 and len(groups) > 1 and groups[1][1] == 2:
        r0, r1 = groups[0][0], groups[1][0]
        return "Two Pair", [i for i, v in rvals if v in (r0, r1)] + stones
    if groups[0][1] == 2:
        r0 = groups[0][0]
        return "Pair", [i for i, v in rvals if v == r0] + stones
    hi = max(rvals, key=lambda iv: iv[1])[0]
    return "High Card", [hi] + stones


def _score_subset(hand: list[dict], idxs: tuple[int, ...], pv: dict[str, Any]) -> tuple[str, float, float]:
    htype, scoring = _classify_and_scoring(hand, idxs)
    h_info = (pv.get("hands") or {}).get(htype) or {}
    b_chips, b_mult = BASE_HANDS[htype]
    chips = float(h_info.get("chips", b_chips))
    mult = float(h_info.get("mult", b_mult))
    bl = pv.get("blind") or {}
    if bl.get("key") == "bl_flint" and not bl.get("disabled"):
        chips, mult = max(1.0, chips / 2.0), max(1.0, mult / 2.0)
    for i in scoring:
        c = hand[i]
        if c.get("debuff") or c.get("face_down"):
            continue
        reps = 2 if c.get("seal") == "Red" else 1
        for _ in range(reps):
            k = str(c.get("key") or "c_base")
            chips += 50.0 if k == "m_stone" else float(RANK_CHIPS.get(str(c.get("rank", "")), 0))
            if k == "m_bonus":
                chips += 30.0
            elif k == "m_mult":
                mult += 4.0
            elif k == "m_glass":
                mult *= 2.0
            ed = str(c.get("edition") or "").lower()
            if ed in ("foil", "e_foil"):
                chips += 50.0
            elif ed in ("holo", "e_holo"):
                mult += 10.0
            elif ed in ("polychrome", "e_polychrome"):
                mult *= 1.5
    played_set = set(idxs)
    gold_held = 0
    for i, c in enumerate(hand):
        if i in played_set or c.get("debuff") or c.get("face_down"):
            continue
        k = str(c.get("key") or "c_base")
        reps = 2 if c.get("seal") == "Red" else 1
        if k == "m_steel":
            mult *= (1.5 ** reps)
        elif k == "m_gold":
            gold_held += 1
    for j in (pv.get("jokers") or []):
        jk, ab = str(j.get("key") or ""), (j.get("ability") or {})
        if jk == "j_jolly" and htype in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind"):
            mult += 8.0
        elif jk == "j_mad" and htype in ("Two Pair", "Full House"):
            mult += 10.0
        elif jk == "j_zany" and htype in ("Three of a Kind", "Full House", "Four of a Kind"):
            mult += 12.0
        elif jk == "j_droll" and htype in ("Flush", "Straight Flush"):
            mult += 10.0
        elif jk == "j_crazy" and htype in ("Straight", "Straight Flush"):
            mult += 12.0
        elif jk == "j_duo" and htype in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind"):
            mult *= 2.0
        elif jk == "j_trio" and htype in ("Three of a Kind", "Full House", "Four of a Kind"):
            mult *= 3.0
        elif jk == "j_tribe" and htype in ("Flush", "Straight Flush"):
            mult *= 2.0
        elif jk == "j_order" and htype in ("Straight", "Straight Flush"):
            mult *= 3.0
        elif isinstance(ab.get("x_mult"), (int, float)) and ab["x_mult"] > 1.0:
            mult *= float(ab["x_mult"])
    score = chips * mult
    return htype, score, score + gold_held * 0.01


def _best_discard_plan(hand: list[dict], best_type: str, best_idxs: list[int], forced_idx: int | None) -> tuple[list[int], str]:
    hold = {i for i, c in enumerate(hand) if not c.get("debuff") and str(c.get("key") or "") in HOLD_KEYS}
    sc = Counter(c.get("suit") for c in hand if not c.get("face_down") and c.get("key") != "m_stone")
    if sc and sc.most_common(1)[0][1] == 4:
        s0 = sc.most_common(1)[0][0]
        keep = hold | {i for i, c in enumerate(hand) if c.get("suit") == s0}
        disc = [i for i in range(len(hand)) if i not in keep][:5]
        if disc:
            return disc, f"4-to-Flush ({s0})"
    r_by_val = {}
    for i, c in enumerate(hand):
        v = RANK_VAL.get(str(c.get("rank", "")), 0)
        if v and v not in r_by_val:
            r_by_val[v] = i
    vals = sorted(r_by_val)
    for j in range(len(vals) - 3):
        if vals[j + 3] - vals[j] <= 4:
            keep = hold | {r_by_val[v] for v in vals[j:j + 4]}
            disc = [i for i in range(len(hand)) if i not in keep][:5]
            if disc:
                return disc, "4-to-Straight draw"
    keep = hold | (set(best_idxs) if best_type in ("Two Pair", "Pair", "Three of a Kind") else set())
    cands = [i for i in range(len(hand)) if i not in keep]
    cands.sort(key=lambda i: (0 if hand[i].get("debuff") else 1, RANK_VAL.get(str(hand[i].get("rank", "")), 0)))
    disc = sorted(cands[:5]) or [len(hand) - 1]
    if forced_idx is not None and forced_idx not in disc and len(disc) < 5:
        disc = sorted(disc + [forced_idx])
    return disc, ("keep pair(s) & dig for Full House/Flush/Straight" if best_type != "High Card" else "dump weak/debuffed cards")


def build_combat_trace(pv: dict[str, Any]) -> str:
    hand = pv.get("hand") or []
    cur = pv.get("current_round") or {}
    g = pv.get("game") or {}
    bl = pv.get("blind") or {}
    h_left, d_left = int(cur.get("hands_left", 1)), int(cur.get("discards_left", 0))
    cur_score, target = float(g.get("chips", 0)), float(bl.get("chips", 300))
    need = max(0.0, target - cur_score)
    bl_key, bl_dis = str(bl.get("key") or ""), bool(bl.get("disabled"))
    must_5 = (bl_key == "bl_psychic" and not bl_dis and len(hand) >= 5)
    forced_idx = next((i for i, c in enumerate(hand) if c.get("forced")), None)
    eye_banned = {k for k, v in (pv.get("hands") or {}).items() if isinstance(v, dict) and v.get("played_this_round")} if (bl_key == "bl_eye" and not bl_dis) else set()
    mouth_lock = bl.get("mouth_hand") if (bl_key == "bl_mouth" and not bl_dis) else None

    best_key, best_ht, best_sc, best_idxs = (-1e18, 0), "High Card", 0.0, [0]
    for k in ([5] if must_5 else range(1, min(5, len(hand)) + 1)):
        for idxs in itertools.combinations(range(len(hand)), k):
            if forced_idx is not None and forced_idx not in idxs:
                continue
            ht, sc, ev = _score_subset(hand, idxs, pv)
            if ht in eye_banned or (mouth_lock and ht != mouth_lock):
                sc, ev = 0.0, -1.0
            key = (ev, -len(idxs))
            if key > best_key:
                best_key, best_ht, best_sc, best_idxs = key, ht, sc, list(idxs)

    pace = need / max(1, h_left)
    should_discard = (
        d_left >= 1
        and best_sc < need
        and best_ht not in FIVE_CARD_HANDS
        and (best_sc < pace * 0.85 or best_ht == "High Card")
    )

    hand_str = " ".join(_fmt_c(c, i) for i, c in enumerate(hand))
    holds = [_fmt_c(c, i) for i, c in enumerate(hand) if not c.get("debuff") and str(c.get("key") or "") in HOLD_KEYS]
    pmods = [_fmt_c(c, i) for i, c in enumerate(hand) if not c.get("debuff") and (str(c.get("key") or "") in PLAY_MOD_KEYS or c.get("edition") in ("polychrome", "holo", "foil") or c.get("seal") == "Red")]
    mod_note = "; ".join(x for x in [f"hold {','.join(holds)}" if holds else "", f"score {','.join(pmods)}" if pmods else ""] if x) or "none"

    if should_discard:
        disc_idxs, reason = _best_discard_plan(hand, best_ht, best_idxs, forced_idx)
        tool, args = "discard", {"cards": disc_idxs}
        plan = f"Best play {best_ht} (~{int(best_sc)}) is below pace ({int(pace)}/hand) with D={d_left}; discard {disc_idxs} ({reason})."
    else:
        tool, args = "play_hand", {"cards": best_idxs}
        plan = f"Play {best_ht} {best_idxs} (~{int(best_sc)} vs need {int(need)})" + (" — meets Psychic 5-card rule." if must_5 else ".")

    return (
        f"State: {int(cur_score)}/{int(target)} (need {int(need)}), H={h_left} D={d_left}, Blind={bl.get('name', 'Blind')}.\n"
        f"Hand: {hand_str}\n"
        f"Scan: best={best_ht} {best_idxs} (~{int(best_sc)}); mods={mod_note}.\n"
        f"Plan: {plan}\n"
        f"</think>\n\n"
        f"<tool_call>\n{json.dumps({'name': tool, 'arguments': args})}\n</tool_call>"
    )


# === SPECIALIST #2: EXACT-OPTIMAL SHOP/ECON/PACK/BLIND <THINK> GENERATOR ===
TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
TRAIN_TRAP_VOUCHERS = ["v_hieroglyph", "v_petroglyph", "v_blank", "v_magic_trick", "v_planet_merchant", "v_hone"]
TRAIN_S_VOUCHERS = list(S_TIER_VOUCHERS_TRAIN) + ["v_telescope", "v_observatory"]


def _mk_shop(rec: dict, *, ante: int, dollars: int, owned: list[str], shop_cards: list[dict],
             boosters: list[dict], voucher_key: str | None = None) -> str:
    p = copy.deepcopy(rec["pv"])
    p["phase"] = "shop"
    p.setdefault("game", {})["ante"] = int(ante)
    p["game"]["dollars"] = int(dollars)
    p["game"]["joker_slots"] = 5
    p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]
    p["consumables"] = []
    p["shop"] = {
        "jokers": shop_cards,
        "boosters": boosters,
        "vouchers": [{"key": voucher_key, "cost": 10}] if voucher_key else [],
    }
    return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)


def _fmt_sample(rec: dict, obs: str, think: str, tool_name: str, args: dict[str, Any]) -> tuple[str, str, str]:
    tc = json.dumps({"name": tool_name, "arguments": args})
    return (rec["system_prompt"], obs, f"{think.strip()}\n</think>\n\n<tool_call>\n{tc}\n</tool_call>")


def build_c145_dataset(tr_b: dict[str, list[dict]], seed: int = 145) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    data: list[tuple[str, str, str]] = []

    # A. 120 EXACT-OPTIMAL COMBAT TRACES (real TRAIN_SEEDS hands + enhanced Steel/Glass/Gold + Psychic/Flint)
    hd_pool = (
        (tr_b.get("hand_strong_not_first5") or [])
        + (tr_b.get("hand_high_card_has_discards") or [])
        + (tr_b.get("hand_pair_or_weak") or [])
    )
    rng.shuffle(hd_pool)
    for i, r in enumerate(hd_pool[:120]):
        pv = copy.deepcopy(r["pv"])
        hand = pv.get("hand") or []
        if len(hand) < 5:
            continue
        # Inject Steel/Glass/Gold/Polychrome or Boss modifiers on 35% of TRAIN hands so card-modifier skill scales!
        if i % 5 == 1 and len(hand) >= 6:
            hand[len(hand) - 1]["key"] = "m_steel"
            hand[0]["key"] = "m_glass"
        elif i % 5 == 2 and len(hand) >= 6:
            hand[len(hand) - 1]["key"] = "m_gold"
            hand[1]["edition"] = "polychrome"
        elif i % 10 == 3:
            pv.setdefault("blind", {})["key"] = "bl_psychic"
            pv["blind"]["name"] = "The Psychic"
            pv["blind"]["disabled"] = False
        obs = render_player_view(pv, list(r["legal_actions"]), enable_macros=True)
        ans = build_combat_trace(pv)
        data.append((r["system_prompt"], obs, ans))

    # B. 128 EXACT-OPTIMAL SHOP/ECON/JOKER/PACK/BLIND TRACES (Specialist #2)
    tr_sh = (tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_buffoon_open") or []) + (tr_b.get("shop_broke_next") or [])
    tr_bl = tr_b.get("blind_select") or []
    tr_st = tr_b.get("hand_strong_not_first5") or []
    n_per = 16

    for i in range(n_per):
        r = tr_bl[i % len(tr_bl)]
        pv = copy.deepcopy(r["pv"])
        ante = 1 + (i % 7)
        pv.setdefault("game", {})["ante"] = ante
        obs = render_player_view(pv, list(r["legal_actions"]), enable_macros=True)
        dol = int((pv.get("game") or {}).get("dollars", 4))
        think = (
            f"Ante {ante} blind_select with ${dol}. Playing the active blind is free, earns round cash plus "
            f"$1 interest per $5 saved (up to $25), and gives a full shop to scale Jokers and hand levels. "
            f"Skipping sacrifices both round payout and shop access. I will call select_blind{{}}."
        )
        data.append(_fmt_sample(r, obs, think, "select_blind", {}))

    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        own = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(i % 2)]
        jk = TRAIN_PURE_PLUSMULT_JOKERS[i % len(TRAIN_PURE_PLUSMULT_JOKERS)]
        pl = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        vk = TRAIN_TRAP_VOUCHERS[i % len(TRAIN_TRAP_VOUCHERS)]
        if i % 2 == 0:
            slot = i % 2
            sc = [_mk_joker(jk, cost=5), _mk_cons(pl, cost=3)] if slot == 0 else [_mk_cons(pl, cost=3), _mk_joker(jk, cost=5)]
            bst = [{"key": "p_arcana_normal_1", "cost": 4}, {"key": "p_celestial_normal_1", "cost": 4}]
            obs = _mk_shop(r, ante=1, dollars=7 + (i % 4), owned=own, shop_cards=sc, boosters=bst, voucher_key=vk)
            think = (
                f"Ante 1 shop with {len(own)}/5 Jokers and ${7 + (i % 4)}. Early priority is securing a real "
                f"+Mult/+Chips Joker to clear Ante 1-2 blinds reliably, not opening Arcana/Celestial packs. "
                f"{center_name(jk)} at slot [{slot}] costs $5 and immediately boosts scoring. I will call buy_card on index {slot}."
            )
            data.append(_fmt_sample(r, obs, think, "buy_card", {"index": slot}))
        else:
            bslot = i % 2
            sc = [_mk_cons(pl, cost=3), _mk_joker(jk, cost=8)]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}]
            if bslot == 1:
                bst.reverse()
            obs = _mk_shop(r, ante=1, dollars=4 + (i % 3), owned=own, shop_cards=sc, boosters=bst, voucher_key=vk)
            think = (
                f"Ante 1 shop with {len(own)}/5 Jokers and ${4 + (i % 3)}. I cannot afford the $8 shop Joker, "
                f"and Arcana Pack only gives Tarots. Buffoon Pack at booster index {bslot} costs $4 "
                f"and guarantees a choice of 2 Jokers. I will call open_booster on index {bslot}."
            )
            data.append(_fmt_sample(r, obs, think, "open_booster", {"index": bslot}))

    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        dol = 11 + (i % 15)
        own = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(3 + (i % 2))]
        sh2 = [_mk_joker(TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], cost=5),
               _mk_joker(TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)], cost=5)]
        vk = TRAIN_TRAP_VOUCHERS[i % len(TRAIN_TRAP_VOUCHERS)]
        bst = [{"key": "p_standard_normal_1", "cost": 4}, {"key": "p_buffoon_normal_1", "cost": 4}]
        obs = _mk_shop(r, ante=2 + (i % 3), dollars=dol, owned=own, shop_cards=sh2, boosters=bst, voucher_key=vk)
        think = (
            f"Shop with ${dol} and {len(own)}/5 solid early Jokers. Neither shop card is an xMult upgrade, "
            f"and {center_name(vk)} ($10) is a trap voucher. Spending drops me further below the $25 interest cap. "
            f"Best EV is to protect interest and move on via next_round{{}}."
        )
        data.append(_fmt_sample(r, obs, think, "next_round", {}))

    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        if i % 2 == 0:
            xm = TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)]
            fl = TRAIN_FLAT_JOKERS[(i + 4) % len(TRAIN_FLAT_JOKERS)]
            slot = (i // 2) % 2
            sc = [_mk_joker(xm, cost=7), _mk_joker(fl, cost=5)] if slot == 0 else [_mk_joker(fl, cost=5), _mk_joker(xm, cost=7)]
            own = [TRAIN_PURE_PLUSMULT_JOKERS[i % len(TRAIN_PURE_PLUSMULT_JOKERS)], CHIPS_ECON_PAD_TRAIN[i % len(CHIPS_ECON_PAD_TRAIN)]]
            obs = _mk_shop(r, ante=3 + (i % 3), dollars=14 + (i % 18), owned=own, shop_cards=sc,
                           boosters=[{"key": "p_celestial_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}])
            think = (
                f"Ante {3 + (i % 3)} shop with {len(own)}/5 Jokers and ${14 + (i % 18)}. Flat +Mult alone cannot "
                f"clear Ante 5-8 blinds; I need multiplicative xMult scaling. {center_name(xm)} at slot [{slot}] "
                f"($7) provides strong xMult scaling and fits an open slot. I will call buy_card on index {slot}."
            )
            data.append(_fmt_sample(r, obs, think, "buy_card", {"index": slot}))
        else:
            dol = 38 + (i * 3 % 40)
            own = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(4)] + [TRAIN_PURE_XMULT_JOKERS[i % len(TRAIN_PURE_XMULT_JOKERS)]]
            sh2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
            obs = make_rich_reroll_shop_obs(r, joker_keys=own, dollars=dol, shop_jokers=sh2, ante=5 + (i % 3))
            think = (
                f"Ante {5 + (i % 3)} shop with ${dol} (well above the $25 interest cap) and 5/5 Jokers. "
                f"Both shop cards are flat Jokers and neither booster is Celestial/Arcana. "
                f"Spending $5 leaves ${dol - 5} >= $25 (keeping max +$5 interest), so rerolling hunts for xMult/Planets. Call reroll{{}}."
            )
            data.append(_fmt_sample(r, obs, think, "reroll", {}))

    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        own_fl = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(3)]
        own_xm = [TRAIN_PURE_XMULT_JOKERS[(i + k) % len(TRAIN_PURE_XMULT_JOKERS)] for k in range(2)]
        xm_sh = TRAIN_XMULT_JOKERS[(i + 3) % len(TRAIN_XMULT_JOKERS)]
        fl_sh = TRAIN_FLAT_JOKERS[(i + 7) % len(TRAIN_FLAT_JOKERS)]
        slot = i % 2
        sc = [_mk_joker(xm_sh, cost=7), _mk_joker(fl_sh, cost=5)] if slot == 0 else [_mk_joker(fl_sh, cost=5), _mk_joker(xm_sh, cost=7)]
        obs = _mk_shop(r, ante=5 + (i % 4), dollars=12 + (i % 18), owned=own_fl + own_xm, shop_cards=sc,
                       boosters=[{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}])
        think = (
            f"Ante {5 + (i % 4)} shop with 5/5 Jokers (full!) and {center_name(xm_sh)} at slot [{slot}]. "
            f"buy_card is illegal at 5/5 Jokers. I must sell my weakest flat Joker at slot [0] ({center_name(own_fl[0])}, "
            f"never selling my xMult Jokers at [3]-[4]) to free a slot for {center_name(xm_sh)}. Call sell_card on jokers index 0."
        )
        data.append(_fmt_sample(r, obs, think, "sell_card", {"area": "jokers", "index": 0}))

    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        pm = TRAIN_PURE_PLUSMULT_JOKERS[i % len(TRAIN_PURE_PLUSMULT_JOKERS)]
        xm = TRAIN_PURE_XMULT_JOKERS[(i + 1) % len(TRAIN_PURE_XMULT_JOKERS)]
        pad = CHIPS_ECON_PAD_TRAIN[i % len(CHIPS_ECON_PAD_TRAIN)]
        sh2 = [TRAIN_FLAT_JOKERS[(i + 2) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 3) % len(TRAIN_FLAT_JOKERS)]]
        jks, order = ([xm, pm, pad], [2, 1, 0]) if i % 2 == 0 else ([pad, xm, pm], [0, 2, 1])
        obs = make_joker_order_shop_obs(r, joker_keys=jks, dollars=14 + (i % 15), shop_jokers=sh2, ante=4 + (i % 4))
        think = (
            f"Checking Joker execution order (left-to-right): {center_name(xm)} (xMult) is LEFT of {center_name(pm)} (+Mult). "
            f"(base + +Mult) * xMult strictly beats (base * xMult) + +Mult. Put Chips/Econ and +Mult on the left and xMult on "
            f"the far right via reorder_jokers {order}."
        )
        data.append(_fmt_sample(r, obs, think, "reorder_jokers", {"order": order}))

    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(3)] + [
            TRAIN_PURE_XMULT_JOKERS[i % len(TRAIN_PURE_XMULT_JOKERS)],
            TRAIN_PURE_XMULT_JOKERS[(i + 1) % len(TRAIN_PURE_XMULT_JOKERS)],
        ]
        fl2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        if i % 3 == 0:
            vk = TRAIN_S_VOUCHERS[i % len(TRAIN_S_VOUCHERS)]
            dol = 24 + (i % 20)
            obs = make_voucher_shop_obs(r, joker_keys=jks, dollars=dol, shop_jokers=fl2, voucher_key=vk, ante=3 + (i % 4))
            think = (
                f"Shop has S-tier voucher {center_name(vk)} ($10: {center_tooltip(vk)}) and I have ${dol}. "
                f"Unlike trap vouchers, {center_name(vk)} provides permanent run-long value. Call redeem_voucher index 0."
            )
            data.append(_fmt_sample(r, obs, think, "redeem_voucher", {"index": 0}))
        elif i % 3 == 1:
            slot = i % 2
            mode = "hermit" if (i % 6 == 1) else "temperance"
            obs = make_hermit_temp_shop_obs(r, joker_keys=jks, dollars=18, mode=mode, flat_jokers=fl2, slot_idx=slot, ante=4)
            cname = "The Hermit" if mode == "hermit" else "Temperance"
            think = (
                f"Shop has {cname} ($3, targets:0) at slot [{slot}] with 5/5 Jokers and $18. {cname} is net-positive cash. "
                f"Because it takes 0 targets, call buy_and_use index {slot} with targets []."
            )
            data.append(_fmt_sample(r, obs, think, "buy_and_use", {"index": slot, "targets": []}))
        else:
            slot = i % 2
            obs = make_5of5_planet_celestial_obs(r, joker_keys=jks, dollars=20, mode="celestial_pack", planet_key=TRAIN_PLANETS[i % len(TRAIN_PLANETS)], flat_jokers=fl2, ante=5, slot_idx=slot)
            think = (
                f"Ante 5 shop with 5/5 Jokers and $20. Booster [{slot}] is a Celestial Pack ($4), leveling base Chips/Mult "
                f"before xMult multiplies them. Call open_booster index {slot}."
            )
            data.append(_fmt_sample(r, obs, think, "open_booster", {"index": slot}))

    for i in range(n_per):
        r = tr_st[i % len(tr_st)]
        hand8 = (r["pv"].get("hand") or [])[:8]
        jks = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 1) % len(TRAIN_FLAT_JOKERS)]]
        if i % 4 == 0:
            xm, fl = TRAIN_PURE_XMULT_JOKERS[i % len(TRAIN_PURE_XMULT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 3) % len(TRAIN_FLAT_JOKERS)]
            slot = (i // 4) % 2
            cards = [_mk_joker(xm), _mk_joker(fl)] if slot == 0 else [_mk_joker(fl), _mk_joker(xm)]
            obs, _, _ = make_pack_obs(r, kind="Buffoon", joker_keys=jks, pack_cards=cards, legal_idxs=[0, 1], hand_cards=[], ante=3)
            think = f"Buffoon Pack open (targets:0). {center_name(xm)} (xMult) scales exponentially vs flat {center_name(fl)}. Call pick_pack index {slot} targets []."
            data.append(_fmt_sample(r, obs, think, "pick_pack", {"index": slot, "targets": []}))
        elif i % 4 == 1:
            p0, p1, p2 = TRAIN_PLANETS[i % 5], TRAIN_PLANETS[(i + 1) % 5], TRAIN_PLANETS[(i + 2) % 5]
            obs, _, _ = make_pack_obs(r, kind="Celestial", joker_keys=jks, pack_cards=[_mk_cons(p0), _mk_cons(p1), _mk_cons(p2)], legal_idxs=[0, 1, 2], hand_cards=[], ante=4)
            think = f"Celestial Pack open (targets:0). {center_name(p0)} permanently upgrades base Chips/Mult. Call pick_pack index 0 targets []."
            data.append(_fmt_sample(r, obs, think, "pick_pack", {"index": 0, "targets": []}))
        elif i % 4 == 2:
            tk = "c_chariot" if (i % 8 == 2) else "c_justice"
            cards = [_mk_cons(tk), _mk_cons("c_tower"), _mk_cons("c_magician")]
            obs, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=cards, legal_idxs=[0, 1, 2], hand_cards=hand8, ante=4)
            eff = "Steel (X1.5 Mult held)" if tk == "c_chariot" else "Glass (X2 Mult scored)"
            think = f"Arcana Pack open. {center_name(tk)} at [0] enhances 1 card into {eff}. Target card [0] via pick_pack index 0 targets [0]."
            data.append(_fmt_sample(r, obs, think, "pick_pack", {"index": 0, "targets": [0]}))
        else:
            cards = [_mk_cons("c_chariot"), _mk_cons("c_justice")]
            obs, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=cards, legal_idxs=[], hand_cards=hand8, ante=4)
            think = "Pack opening with no legal pick_pack indices listed in LEGAL TOOLS. Exit cleanly via skip_pack{}."
            data.append(_fmt_sample(r, obs, think, "skip_pack", {}))

    rng.shuffle(data)
    return data


def _kill_resident_worker() -> None:
    me, pp = os.getpid(), os.getppid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.info["pid"] in (me, pp):
            continue
        cmd = " ".join(p.info.get("cmdline") or [])
        if "src.worker_35b" in cmd:
            try:
                os.kill(p.info["pid"], signal.SIGKILL)
            except Exception:
                pass
    time.sleep(2.0)


def main() -> None:
    t0 = time.perf_counter()
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=35)
    dataset = build_c145_dataset(tr_b, seed=145)
    print(f"=== PHASE 1: C145 ORACLE STRUCTURED-<THINK> DATASET ({len(dataset)} TRAIN_SEEDS examples, 0 BENCHMRK/VAL) ===", flush=True)

    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Apply 18-Expert Goodfire MoE Router Base
    with torch.no_grad():
        for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    # Rank-4 LoRA on L16..L39 shared_expert.down_proj (ATTN_O FROZEN!)
    lora_mods: dict[int, LoRADownProj] = {}
    lora_params: list[nn.Parameter] = []
    for li in LORA_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=4)
        blk.mlp.shared_expert.down_proj = wrap
        lora_mods[li] = wrap
        lora_params.extend([wrap.A, wrap.B])

    # Goodfire-Filtered mlp.gate Tuning: MASK gradients strictly to the 6 verified math/logic experts!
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
    print(f"  Encoded {len(encoded)} examples (max_len={max(x[0].shape[1] for x in encoded)}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 3.5e-4, "weight_decay": 0.01},
        {"params": gate_params, "lr": 2.0e-5, "weight_decay": 0.0},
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
            print(f"  [C145 step {step+1:2d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    print("\n=== PHASE 2: MECHINTERP SVD + P_ENG RANK-2 AMP 1.30x ===", flush=True)
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    ns_U = ns.get("U", {})
    raw_deltas: dict[str, torch.Tensor] = {}
    peng_amp_deltas: dict[str, torch.Tensor] = {}

    for li in LORA_LAYERS:
        key_w = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        dW = lora_mods[li].delta_weight().cpu()
        raw_deltas[key_w] = dW.bfloat16()
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        dW_r2 = (U[:, :2] * S[:2].unsqueeze(0)) @ Vh[:2, :]
        U_sh = ns_U.get(key_w)
        if U_sh is not None:
            Us = U_sh.float()
            dW_r2 = dW_r2 - (dW_r2 @ Us) @ Us.T
        U_out = ns_U.get(f"model.layers.{li + 1}.mlp.gate.weight")
        if U_out is not None:
            Uo = U_out.float()
            dW_r2 = dW_r2 - Uo @ (Uo.T @ dW_r2)
        peng_amp_deltas[key_w] = (1.30 * dW_r2).bfloat16()

    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        gw_new = model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu()
        dw_r = gw_new - orig_gates[(li, ei)]
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        raw_deltas[rk] = dw_r.bfloat16()
        U_g = ns_U.get(f"model.layers.{li}.mlp.gate.weight")
        if U_g is not None:
            Ug = U_g.float()
            dw_r = dw_r - Ug @ (Ug.T @ dw_r)
        peng_amp_deltas[rk] = (1.30 * dw_r).bfloat16()
        print(f"  [GF-MASKED ROUTER] L{li:02d}_E{ei:03d}: frob={float(dw_r.norm()):.5f}", flush=True)

    raw_pt = str(OUT_DIR / "c145_raw.pt")
    amp_pt = str(OUT_DIR / "c145_peng_amp130.pt")
    torch.save({"deltas": raw_deltas, "meta": {"description": "C145 Oracle Structured-Think Raw + 6-GF-Masked Gate"}}, raw_pt)
    torch.save({"deltas": peng_amp_deltas, "meta": {"description": "C145 Oracle Structured-Think P_eng R2 Amp 1.30x"}}, amp_pt)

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
    for tag, pt in (("c145_raw", raw_pt), ("c145_peng_amp130", amp_pt)):
        pts = base + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        print(f"  >>> [{tag:16s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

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

    print(f"\n[DONE c145_oracle_rft] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

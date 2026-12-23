"""Cycle 77 (095): 3-Specialist SwiGLU Composition in Cold `E107` + Deep `n=1` Studies (`BENCHMRK` -> Unseen `BENCH10`)!

Composes 3 orthogonal specialist subagent designs into a single 0-SGD `L39SwiGLURuleBank` (`E107`, 0% English overlap):
  - Core Anti-Rambling & Legality: `T1_commit_close`, `T2_loop_break`, `G0_post_think_toolcall`,
      `G1a/b` (diverse <=5 cards), `G2_bau_empty`, `G3_d0_no_disc`, `G4a_hand_ban_select`, `G4b_ban_select_ing`, `G4_ban_blind/shop`.
  - Specialist #1 (Hand-Play & Card Modifiers, priority `H1 > H2 > H3 > H4 > H5` + `H6` Psychic guardrail):
      * `H1_think_boss_constraint` ("Boss"): Psychic / Needle / Suit-Debuff Boss Blinds
      * `H2_think_hold_steel_gold` ("Hold"): Steel (`x1.5`) / Gold (`+$3`) cards in hand
      * `H3_think_leveled_hand` ("Level"): Planet-leveled (`Lv2+`) hands
      * `H4_think_play_scoring_mods` ("Score"): Glass (`x2`) / Polychrome / Red Seal / Bonus / Mult cards
      * `H5_think_weak_hand_discard` ("Discard"): Unleveled weak HC/1-Pair with `D>=1`
      * `H6_guard_psychic_min5`: hard guardrail forcing `","` over `"]"` at `k=1..4` on Psychic Boss
  - Specialist #2 (Shop, Jokers & Economy — `n=32` paired twins, 100% monotonic, zero XOR):
      * `S2a_early_buy_joker` ("Buy"): Ante 1-3 `<5/5` affordable Joker / Buffoon Pack (anti-Arcana/Mars trap!)
      * `S2b_5of5_sell_flat_for_xmult` ("Sell"): `5/5` flat Joker replacement for affordable `xMult`
      * `S2c_joker_order_fix` ("Order"): `[xMult, +Mult]` inversion fix
      * `S2d_econ_interest_hold` ("Interest"): monotonic `$10..$26` dud-shop interest hold
      * `S2e_rich_reroll` ("Roll"): monotonic `$36..$85` dud-shop reroll
  - Specialist #3 (Tarots, Planets, Spectrals & Packs — includes `pack_opening` in `E107` router!):
      * `P1_shop_planet_econ_bau` ("Use"): shop Planets + Hermit/Temperance immediate `buy_and_use`
      * `P2_shop_open_pack_ev` ("Open"): Buffoon `<5/5` + Celestial/Arcana/Spectral `5/5`
      * `P3_pack_ev_and_target` ("Pick"): `pack_opening` anchor (cuts pack `<think>` truncation!)
      * `G5a_pack_targeted_nonempty`: bans `"]"` on targeted Tarot/Spectral `pick_pack` (kills `UNSEEN04` `illegal_action`!)
      * `G5b_pack_untargeted_empty`: closes `"]"` on Buffoon/Celestial/Standard/`targets:0` `pick_pack`!
"""

from __future__ import annotations

import copy
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import (
    CHIPS_ECON_PAD_TRAIN,
    CHIPS_ECON_PAD_VAL,
    S_TIER_VOUCHERS_TRAIN,
    VAL_XMULT_CLEAN,
    hand_has_flush,
    make_5of5_planet_celestial_obs,
    make_hermit_temp_shop_obs,
    make_joker_order_shop_obs,
    make_needle_boss_obs,
    make_pack_obs,
    make_psychic_boss_obs,
    make_rich_reroll_shop_obs,
    make_suit_count_hand_obs,
)
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import (
    CACHE_DIR,
    DISC_CARDS_PREFIX,
    ENG_TRN,
    ENG_VAL,
    PLAY_CARDS_PREFIX,
    TOOL_PREFIX,
    _calc_ge,
    restart_worker_v5,
)
from src.run_c74_think_wsp import (
    ThinkH39Cache,
    _load_tensor_from_model,
    _resolve_model_dir,
)
from src.run_c75_think_ante8 import _extract_sites_v2
from src.run_c76_n1_study import DIVERSE_K3, DIVERSE_K5
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    TRAIN_PURE_PLUSMULT_JOKERS,
    TRAIN_PURE_XMULT_JOKERS,
    TRAIN_XMULT_JOKERS,
    VAL_FLAT_JOKERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    twin_set_discards_zero,
    twin_suit_debuff_boss,
)

OUT_DIR = Path("/content/wsp_work/checkpoints/c77_swarm_compose")
REP_DIR = Path("/content/wsp_work/reports/c77_swarm_compose")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

BOILERPLATE = ["The", "Current", "I", "Let", "Looking", "We", "Okay"]
SHORT_TH = "Let's take the best action.\n</think>\n"
TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
VAL_PLANETS = ["c_venus", "c_earth", "c_uranus", "c_saturn", "c_eris"]
TR_TARGET_TAROTS = ["c_justice", "c_chariot", "c_devil", "c_death", "c_hanged_man", "c_empress", "c_heirophant"]
VA_TARGET_TAROTS = ["c_lovers", "c_star", "c_moon", "c_sun", "c_world", "c_strength"]
TR_TARGET_SPECTRALS = ["c_deja_vu", "c_aura", "c_talisman"]
VA_TARGET_SPECTRALS = ["c_trance", "c_medium", "c_cryptid"]
UNTARGETED_TAROTS = ["c_hermit", "c_temperance", "c_high_priestess", "c_fool"]
UNTARGETED_SPECTRALS = ["c_immolate", "c_soul"]


def _obs_with_card_mods(rec: dict, mod_specs: list[dict], *, rng: random.Random, jokers: list[str] | None = None, level_hand: tuple[str, int] | None = None) -> str:
    p = copy.deepcopy(rec["pv"])
    hand = p.get("hand") or []
    if hand and mod_specs:
        idxs = rng.sample(range(len(hand)), k=min(len(mod_specs), len(hand)))
        for idx, spec in zip(idxs, mod_specs):
            for k, v in spec.items():
                hand[idx][k] = v
    if jokers is not None:
        p["jokers"] = [_mk_joker(k) for k in jokers]
    if level_hand is not None:
        hname, lvl = level_hand
        hands = p.setdefault("hands", {})
        if hname in hands:
            hands[hname]["level"] = lvl
            hands[hname]["chips"] = int(hands[hname].get("chips", 20)) + (lvl - 1) * 20
            hands[hname]["mult"] = int(hands[hname].get("mult", 2)) + (lvl - 1) * 2
    return render_player_view(p, rec["legal_actions"], enable_macros=True)


def _mk_early_shop(rec: dict, *, dollars: int, owned: list[str], shop_cards: list[dict], boosters: list[dict], ante: int = 1) -> str:
    p = copy.deepcopy(rec["pv"])
    p.setdefault("game", {})["dollars"] = dollars
    p["game"]["ante"] = ante
    p["game"]["joker_slots"] = 5
    p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]
    p["consumables"] = []
    p.setdefault("shop", {})["jokers"] = shop_cards
    p["shop"]["boosters"] = boosters
    p["shop"]["vouchers"] = []
    return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261220)
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    uh = Qwen36UnembedHelper(model_dir=model_dir)
    ns_path = CACHE_DIR / "eng_nullspace_35b_v2.pt"

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)

    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 16)[:24]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:24]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:24]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_buffoon_open") or []) + (tr_b.get("shop_broke_next") or []), 16)[:36]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:12]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:12]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:12]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_buffoon_open") or []) + (va_b.get("shop_broke_next") or []), 8)[:14]

    tr_roll_recs = tr_st[:14] + tr_hc[:10] + tr_pr[:10] + tr_sh[:14] + tr_bl[:8]
    tr_outs = json.loads((CACHE_DIR / "c75_tr_rollouts_v1.json").read_text(encoding="utf-8"))

    # --- CORE ANTI-RAMBLING & LEGALITY SITES ---
    tr_sites = {"post_dec_wait_nl": [], "early_nl": [], "wait2_pfx": [], "wait1_pfx": [], "mid_thought_pfx": [], "post_think_nl": [], "post_think_tc": [], "hand_tc": [], "blind_tc": [], "select_pfx": []}
    for i, r in enumerate(tr_roll_recs):
        if f"TR_{i}" not in tr_outs:
            continue
        raw = tr_outs[f"TR_{i}"]
        m = _extract_sites_v2(raw)
        for k, pfxs in m.items():
            for pfx in pfxs:
                tr_sites[k].append((r["system_prompt"], r["obs"], pfx))
        th_part = (raw.split("</think>")[0] + "</think>\n") if "</think>" in raw else (raw[:260] + "\n</think>\n")
        tr_sites["post_think_nl"].append((r["system_prompt"], r["obs"], th_part))
        tc_item = (r["system_prompt"], r["obs"], th_part + TOOL_PREFIX)
        tr_sites["post_think_tc"].append(tc_item)
        ph_name = str((r.get("pv") or {}).get("phase") or "")
        if ph_name == "selecting_hand":
            tr_sites["hand_tc"].append(tc_item)
            tr_sites["select_pfx"].append((r["system_prompt"], r["obs"], th_part + TOOL_PREFIX + "select"))
        elif ph_name == "blind_select":
            tr_sites["blind_tc"].append(tc_item)

    leg_tr = {
        "play_k5": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + DIVERSE_K5[i % len(DIVERSE_K5)]) for i, r in enumerate(tr_st[:14])],
        "play_k3": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + DIVERSE_K3[i % len(DIVERSE_K3)]) for i, r in enumerate(tr_st[:12])],
        "disc_k5": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + DIVERSE_K5[i % len(DIVERSE_K5)]) for i, r in enumerate(tr_hc[:12])],
        "disc_k3": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + DIVERSE_K3[i % len(DIVERSE_K3)]) for i, r in enumerate(tr_hc[:10])],
        "d0_tc": [(r["system_prompt"], twin_set_discards_zero(r), SHORT_TH + TOOL_PREFIX) for r in tr_hc[:10]],
        "bau_tgt": [(r["system_prompt"], r["obs"], SHORT_TH + '<tool_call>\n{"name": "buy_and_use", "arguments": {"index": 0, "targets": [') for r in tr_sh[:10]],
        "bl_tc_extra": [(r["system_prompt"], r["obs"], SHORT_TH + TOOL_PREFIX) for r in tr_bl[:10]],
    }

    # =========================================================================
    # SPECIALIST #1: HAND-PLAY & CARD MODIFIERS (H1 > H2 > H3 > H4 > H5 + H6)
    # =========================================================================
    hand_pool_tr = tr_st[:12] + tr_hc[:12]
    hand_pool_va = va_st[:6] + va_hc[:6]
    # H1: Boss constraint (Psychic / Needle / Suit-Debuff)
    h1_pos, h1_neg_up, h1_neg_norm = [], [], []
    debuff_bosses = ["bl_club", "bl_goad", "bl_head", "bl_window", "bl_plant"]
    for i, r in enumerate(hand_pool_tr[:18]):
        jks = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 1) % len(TRAIN_FLAT_JOKERS)]]
        if i % 3 == 0:
            h1_pos.append((r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=jks), ""))
            h1_neg_up.append((r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=jks, upcoming_psychic=True), ""))
        elif i % 3 == 1:
            h1_pos.append((r["system_prompt"], make_needle_boss_obs(r, is_needle=True, disc_left=1 + (i % 3), jokers=jks), ""))
            h1_neg_up.append((r["system_prompt"], make_needle_boss_obs(r, is_needle=False, disc_left=1 + (i % 3), jokers=jks), ""))
        else:
            h1_pos.append((r["system_prompt"], twin_suit_debuff_boss(r, debuff_bosses[i % len(debuff_bosses)], jks), ""))
            h1_neg_norm.append((r["system_prompt"], r["obs"], ""))
    h1_va_pos = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=[VAL_FLAT_JOKERS[0]]), "") for r in hand_pool_va[:4]] + [(r["system_prompt"], make_needle_boss_obs(r, is_needle=True, disc_left=2, jokers=[VAL_FLAT_JOKERS[1]]), "") for r in hand_pool_va[4:8]]
    h1_va_neg = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=[VAL_FLAT_JOKERS[0]], upcoming_psychic=True), "") for r in hand_pool_va[:4]] + [(r["system_prompt"], r["obs"], "") for r in hand_pool_va[4:8]]

    # H2: Hold Steel / Gold in hand (vs Glass/Poly/RedSeal & steel/golden joker tooltip trap!)
    h2_pos, h2_neg_other_mod, h2_neg_trap = [], [], []
    for i, r in enumerate(hand_pool_tr[:24]):
        spec = [{"key": "m_steel"}] if i % 2 == 0 else [{"key": "m_gold"}]
        if i % 4 == 0:
            spec.append({"key": "m_steel" if i % 8 == 0 else "m_gold"})
        h2_pos.append((r["system_prompt"], _obs_with_card_mods(r, spec, rng=rng), ""))
        other_sp = [{"key": "m_glass"}] if i % 2 == 0 else [{"edition": "polychrome"}, {"seal": "Red"}]
        h2_neg_other_mod.append((r["system_prompt"], _obs_with_card_mods(r, other_sp, rng=rng), ""))
        h2_neg_trap.append((r["system_prompt"], _obs_with_card_mods(r, [], rng=rng, jokers=["j_steel_joker", "j_golden"]), ""))
    h2_va_pos = [(r["system_prompt"], _obs_with_card_mods(r, [{"key": "m_steel" if i % 2 == 0 else "m_gold"}], rng=rng), "") for i, r in enumerate(hand_pool_va[:8])]
    h2_va_neg = [(r["system_prompt"], _obs_with_card_mods(r, [{"key": "m_glass"}], rng=rng, jokers=["j_steel_joker"]), "") for r in hand_pool_va[:8]]

    # H3: Leveled Planet Hand (`Lv2..Lv8` vs `Lv1`)
    lv_hands = ["Flush", "Pair", "Two Pair", "Straight", "Full House", "Three of a Kind"]
    h3_pos = [(r["system_prompt"], _obs_with_card_mods(r, [], rng=rng, level_hand=(lv_hands[i % len(lv_hands)], 2 + (i % 5))), "") for i, r in enumerate(hand_pool_tr[:24])]
    h3_neg_lv1 = [(r["system_prompt"], r["obs"], "") for r in hand_pool_tr[:24]]
    h3_va_pos = [(r["system_prompt"], _obs_with_card_mods(r, [], rng=rng, level_hand=(lv_hands[(i + 2) % len(lv_hands)], 3 + (i % 3))), "") for i, r in enumerate(hand_pool_va[:8])]
    h3_va_neg = [(r["system_prompt"], r["obs"], "") for r in hand_pool_va[:8]]

    # H4: Play Scoring Mods (Glass / Poly / RedSeal / Bonus / Mult) vs Plain & Steel/Gold
    h4_specs = [[{"key": "m_glass"}], [{"edition": "polychrome"}], [{"seal": "Red"}], [{"key": "m_bonus"}, {"key": "m_mult"}]]
    h4_pos = [(r["system_prompt"], _obs_with_card_mods(r, h4_specs[i % len(h4_specs)], rng=rng), "") for i, r in enumerate(hand_pool_tr[:24])]
    h4_va_pos = [(r["system_prompt"], _obs_with_card_mods(r, h4_specs[i % len(h4_specs)], rng=rng), "") for i, r in enumerate(hand_pool_va[:8])]
    h4_va_neg = [(r["system_prompt"], r["obs"], "") for r in hand_pool_va[:4]] + h2_va_pos[:4]

    # H5: Weak-Hand Discard (`D>=1`, unleveled HC/1-Pair) vs `D=0` & Strong hands (incl. Flush!)
    h5_pos = [(r["system_prompt"], r["obs"], "") for r in (tr_hc[:12] + tr_pr[:12])]
    h5_neg_d0 = [(r["system_prompt"], twin_set_discards_zero(r), "") for r in (tr_hc[:10] + tr_pr[:6])]
    h5_neg_st = [(r["system_prompt"], r["obs"], "") for r in tr_st[:12]] + [(r["system_prompt"], make_suit_count_hand_obs(r, target_suit=["Spades", "Hearts", "Clubs", "Diamonds"][i % 4], n_target=5, seed_int=100 + i)[0], "") for i, r in enumerate(tr_hc[:8])]
    h5_va_pos = [(r["system_prompt"], r["obs"], "") for r in va_hc[:8]]
    h5_va_neg = [(r["system_prompt"], twin_set_discards_zero(r), "") for r in va_hc[:4]] + [(r["system_prompt"], r["obs"], "") for r in va_st[:4]]

    # H6: Hard guardrail Psychic min 5 cards
    k1_4_list = ["0", "1, 2", "0, 2, 4", "0, 1, 3, 4", "1, 3, 5", "2, 4, 6, 7"]
    h6_pos = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=[TRAIN_FLAT_JOKERS[0]]), SHORT_TH + PLAY_CARDS_PREFIX + k1_4_list[i % len(k1_4_list)]) for i, r in enumerate(tr_st[:14])]
    h6_neg_k5 = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=[TRAIN_FLAT_JOKERS[0]]), SHORT_TH + PLAY_CARDS_PREFIX + DIVERSE_K5[i % len(DIVERSE_K5)]) for i, r in enumerate(tr_st[:10])]
    h6_neg_up = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=[TRAIN_FLAT_JOKERS[0]], upcoming_psychic=True), SHORT_TH + PLAY_CARDS_PREFIX + k1_4_list[i % len(k1_4_list)]) for i, r in enumerate(tr_st[:10])]

    # =========================================================================
    # SPECIALIST #2: SHOP, JOKERS & ECONOMY (n=32 paired twins, monotonic!)
    # =========================================================================
    # S2a: Early Buy Joker / Buffoon (<5/5, Ante 1-3, anti-Arcana/Mars trap!)
    s2a_pos, s2a_neg_broke, s2a_neg_full = [], [], []
    for i in range(32):
        r = tr_sh[i % len(tr_sh)]
        own = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(i % 3)]
        jk_k = TRAIN_FLAT_JOKERS[(i + 3) % len(TRAIN_FLAT_JOKERS)] if i % 3 != 0 else TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)]
        pl_k = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        if i < 16:
            sc = [_mk_joker(jk_k, cost=5), _mk_cons(pl_k, cost=3)] if i % 2 == 0 else [_mk_cons(pl_k, cost=3), _mk_joker(jk_k, cost=5)]
            bst = [{"key": "p_arcana_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
            s2a_pos.append((r["system_prompt"], _mk_early_shop(r, dollars=6 + (i % 10), owned=own, shop_cards=sc, boosters=bst, ante=1 + (i % 2)), ""))
        else:
            sc = [_mk_cons(pl_k, cost=3), _mk_joker(jk_k, cost=9)]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}] if i % 2 == 0 else [{"key": "p_arcana_normal_1", "cost": 4}, {"key": "p_buffoon_normal_1", "cost": 4}]
            s2a_pos.append((r["system_prompt"], _mk_early_shop(r, dollars=4 + (i % 4), owned=own, shop_cards=sc, boosters=bst, ante=1), ""))
        s2a_neg_broke.append((r["system_prompt"], _mk_early_shop(r, dollars=i % 3, owned=own, shop_cards=sc, boosters=bst, ante=1), ""))
        s2a_neg_full.append((r["system_prompt"], _mk_early_shop(r, dollars=12, owned=[TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)], shop_cards=sc, boosters=bst, ante=2), ""))
    s2a_va_pos, s2a_va_neg = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        sc = [_mk_joker(VAL_FLAT_JOKERS[i % len(VAL_FLAT_JOKERS)], cost=5), _mk_cons(VAL_PLANETS[i % len(VAL_PLANETS)], cost=3)]
        bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}]
        s2a_va_pos.append((r["system_prompt"], _mk_early_shop(r, dollars=7, owned=[], shop_cards=sc, boosters=bst, ante=1), ""))
        s2a_va_neg.append((r["system_prompt"], _mk_early_shop(r, dollars=1, owned=[], shop_cards=sc, boosters=bst, ante=1), ""))

    # S2b: 5/5 Sell Flat for xMult (n=32, varied dollars & 50/50 slot!)
    s2b_pos, s2b_neg_fl, s2b_neg_ax, s2b_neg_lt5 = [], [], [], []
    bst_std = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    for i in range(32):
        r = tr_sh[i % len(tr_sh)]
        n_xm = 1 if i % 2 == 0 else 2
        own_fl = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5 - n_xm)]
        own_xm = [TRAIN_XMULT_JOKERS[(i + 2 + k) % len(TRAIN_XMULT_JOKERS)] for k in range(n_xm)]
        xm_sh = TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)]
        fl_sh = TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]
        dol = 6 + (i % 18)
        sc_xm = [_mk_joker(xm_sh, cost=6), _mk_joker(fl_sh, cost=6)] if i % 2 == 0 else [_mk_joker(fl_sh, cost=6), _mk_joker(xm_sh, cost=6)]
        sc_fl = [_mk_joker(TRAIN_FLAT_JOKERS[(i + 7) % len(TRAIN_FLAT_JOKERS)], cost=6), _mk_joker(fl_sh, cost=6)]
        s2b_pos.append((r["system_prompt"], _mk_early_shop(r, dollars=dol, owned=own_fl + own_xm, shop_cards=sc_xm, boosters=bst_std, ante=3 + (i % 4)), ""))
        s2b_neg_fl.append((r["system_prompt"], _mk_early_shop(r, dollars=dol, owned=own_fl + own_xm, shop_cards=sc_fl, boosters=bst_std, ante=3 + (i % 4)), ""))
        s2b_neg_ax.append((r["system_prompt"], _mk_early_shop(r, dollars=dol, owned=[TRAIN_XMULT_JOKERS[(i + k) % len(TRAIN_XMULT_JOKERS)] for k in range(5)], shop_cards=sc_xm, boosters=bst_std, ante=5), ""))
        s2b_neg_lt5.append((r["system_prompt"], _mk_early_shop(r, dollars=dol, owned=own_fl[:2] + own_xm[:1], shop_cards=sc_xm, boosters=bst_std, ante=3), ""))
    s2b_va_pos, s2b_va_neg = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        own = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(4)] + [VAL_XMULT_CLEAN[(i + 2) % len(VAL_XMULT_CLEAN)]]
        sc_xm = [_mk_joker(VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)], cost=6), _mk_joker(VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)], cost=6)]
        sc_fl = [_mk_joker(VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)], cost=6), _mk_joker(VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)], cost=6)]
        s2b_va_pos.append((r["system_prompt"], _mk_early_shop(r, dollars=12, owned=own, shop_cards=sc_xm, boosters=bst_std, ante=4), ""))
        s2b_va_neg.append((r["system_prompt"], _mk_early_shop(r, dollars=12, owned=own, shop_cards=sc_fl, boosters=bst_std, ante=4), ""))

    # S2c: Joker Order Fix (n=32, diverse 2..4 jokers, varied dollars & shop jokers!)
    s2c_pos, s2c_neg = [], []
    for i in range(32):
        r = tr_sh[i % len(tr_sh)]
        pm0 = TRAIN_PURE_PLUSMULT_JOKERS[i % len(TRAIN_PURE_PLUSMULT_JOKERS)]
        xm0 = TRAIN_PURE_XMULT_JOKERS[(i + (i // 5)) % len(TRAIN_PURE_XMULT_JOKERS)]
        pad0 = CHIPS_ECON_PAD_TRAIN[i % len(CHIPS_ECON_PAD_TRAIN)]
        pad1 = CHIPS_ECON_PAD_TRAIN[(i + 1) % len(CHIPS_ECON_PAD_TRAIN)]
        sh2 = [TRAIN_FLAT_JOKERS[(i + 3) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 4) % len(TRAIN_FLAT_JOKERS)]]
        if i % 3 == 0:
            jk_bad, jk_ok = [xm0, pm0], [pm0, xm0]
        elif i % 3 == 1:
            jk_bad, jk_ok = [xm0, pm0, pad0], [pm0, xm0, pad0]
        else:
            jk_bad, jk_ok = [pad0, xm0, pm0, pad1], [pad0, pm0, xm0, pad1]
        s2c_pos.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=jk_bad, dollars=6 + (i % 20), shop_jokers=sh2, ante=2 + (i % 5)), ""))
        s2c_neg.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=jk_ok, dollars=6 + (i % 20), shop_jokers=sh2, ante=2 + (i % 5)), ""))
    s2c_va_pos, s2c_va_neg = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        pm0 = VAL_PURE_PLUSMULT_JOKERS[i % len(VAL_PURE_PLUSMULT_JOKERS)]
        xm0 = VAL_PURE_XMULT_JOKERS[i % len(VAL_PURE_XMULT_JOKERS)]
        pad0 = CHIPS_ECON_PAD_VAL[i % len(CHIPS_ECON_PAD_VAL)]
        sh2 = [VAL_FLAT_JOKERS[(i + 2) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 3) % len(VAL_FLAT_JOKERS)]]
        s2c_va_pos.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[xm0, pm0, pad0], dollars=14, shop_jokers=sh2, ante=4), ""))
        s2c_va_neg.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[pm0, xm0, pad0], dollars=14, shop_jokers=sh2, ante=4), ""))

    # S2d ($10..$26 Interest Hold) & S2e ($36..$85 Rich Reroll) — 100% MONOTONIC MIRRORS!
    s2d_pos, s2e_pos = [], []
    for i in range(32):
        r = tr_sh[i % len(tr_sh)]
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(3 + (i % 3))]
        sh2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        s2d_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=10 + (i % 17), shop_jokers=sh2, ante=3 + (i % 4)), ""))
        s2e_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=36 + (i * 2 % 48), shop_jokers=sh2, ante=3 + (i % 4)), ""))
    s2d_va_pos, s2e_va_pos = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(4)]
        sh2 = [VAL_FLAT_JOKERS[(i + 4) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)]]
        s2d_va_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=16 + (i % 8), shop_jokers=sh2, ante=4), ""))
        s2e_va_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=42 + (i * 3 % 30), shop_jokers=sh2, ante=4), ""))

    # =========================================================================
    # SPECIALIST #3: TAROTS, PLANETS, SPECTRALS & BOOSTER PACKS (P1..P3, G5a/b)
    # =========================================================================
    p1_pos, p1_neg = [], []
    for i in range(24):
        r = tr_sh[i % len(tr_sh)]
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)]
        fl2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        plk = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        if i % 2 == 0:
            p1_pos.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="planet_card", joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=12 + (i % 14), slot_idx=i % 2), ""))
            p1_neg.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="jokers_only", joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=12 + (i % 14), slot_idx=i % 2), ""))
        else:
            p1_pos.append((r["system_prompt"], make_hermit_temp_shop_obs(r, mode="hermit" if i % 4 == 1 else "temperance", joker_keys=jks, flat_jokers=fl2, dollars=14 + (i % 10), slot_idx=i % 2), ""))
            p1_neg.append((r["system_prompt"], make_hermit_temp_shop_obs(r, mode="jokers_only", joker_keys=jks, flat_jokers=fl2, dollars=14 + (i % 10), slot_idx=i % 2), ""))
    va_fl2 = [VAL_FLAT_JOKERS[5], VAL_FLAT_JOKERS[6]]
    p1_va_pos = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="planet_card", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=16, slot_idx=i % 2), "") for i, r in enumerate(va_sh[:8])]
    p1_va_neg = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="jokers_only", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=16, slot_idx=i % 2), "") for i, r in enumerate(va_sh[:8])]

    p2_pos, p2_neg = [], []
    for i in range(24):
        r = tr_sh[i % len(tr_sh)]
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)]
        fl2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        plk = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        mode_p = "celestial_pack" if i % 2 == 0 else "arcana_spectral_pack"
        p2_pos.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode=mode_p, joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=14 + (i % 14), slot_idx=i % 2), ""))
        p2_neg.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="buf_std_only", joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=14 + (i % 14), slot_idx=i % 2), ""))
    p2_va_pos = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="arcana_spectral_pack" if i % 2 == 0 else "celestial_pack", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=18, slot_idx=i % 2), "") for i, r in enumerate(va_sh[:8])]
    p2_va_neg = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="buf_std_only", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=18, slot_idx=i % 2), "") for i, r in enumerate(va_sh[:8])]

    # Pack opening states (tok-0 for P3 + post-think targets:[ for G5a/G5b!)
    p3_pos, p3_neg_empty, g5a_pos, g5b_pos = [], [], [], []
    for i in range(24):
        r = tr_st[i % len(tr_st)]
        hand8 = (r["pv"].get("hand") or [])[:8]
        jks = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 1) % len(TRAIN_FLAT_JOKERS)]]
        slot_i = i % 3
        if i % 3 == 0:
            cards3 = [_mk_cons(TR_TARGET_TAROTS[(i + k) % len(TR_TARGET_TAROTS)]) for k in range(3)]
            obs_pk = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=cards3, legal_idxs=[0, 1, 2], hand_cards=hand8)[0]
            obs_unp = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=cards3, legal_idxs=[], hand_cards=hand8)[0]
            p3_pos.append((r["system_prompt"], obs_pk, ""))
            p3_neg_empty.append((r["system_prompt"], obs_unp, ""))
            g5a_pos.append((r["system_prompt"], obs_pk, SHORT_TH + f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {slot_i}, "targets": ['))
        elif i % 3 == 1:
            cards3 = [_mk_cons(TR_TARGET_SPECTRALS[i % len(TR_TARGET_SPECTRALS)]), _mk_cons(UNTARGETED_SPECTRALS[0]), _mk_cons(TR_TARGET_SPECTRALS[(i + 1) % len(TR_TARGET_SPECTRALS)])]
            obs_pk = make_pack_obs(r, kind="Spectral", joker_keys=jks, pack_cards=cards3, legal_idxs=[0, 1, 2], hand_cards=hand8)[0]
            p3_pos.append((r["system_prompt"], obs_pk, ""))
            g5a_pos.append((r["system_prompt"], obs_pk, SHORT_TH + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['))
            g5b_pos.append((r["system_prompt"], obs_pk, SHORT_TH + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 1, "targets": ['))
        else:
            if i % 6 == 2:
                obs_pk = make_pack_obs(r, kind="Buffoon", joker_keys=jks, pack_cards=[_mk_joker(TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]), _mk_joker(TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)])], legal_idxs=[0, 1], hand_cards=[])[0]
            else:
                obs_pk = make_pack_obs(r, kind="Celestial", joker_keys=jks, pack_cards=[_mk_cons(TRAIN_PLANETS[i % len(TRAIN_PLANETS)]), _mk_cons(TRAIN_PLANETS[(i + 1) % len(TRAIN_PLANETS)]), _mk_cons(TRAIN_PLANETS[(i + 2) % len(TRAIN_PLANETS)])], legal_idxs=[0, 1, 2], hand_cards=[])[0]
            p3_pos.append((r["system_prompt"], obs_pk, ""))
            g5b_pos.append((r["system_prompt"], obs_pk, SHORT_TH + f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % 2}, "targets": ['))
    # VAL pack twins
    g5a_va, g5b_va = [], []
    for i in range(8):
        r = va_st[i % len(va_st)]
        hand8 = (r["pv"].get("hand") or [])[:8]
        vjks = [VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1]]
        obs_t = make_pack_obs(r, kind="Arcana", joker_keys=vjks, pack_cards=[_mk_cons(VA_TARGET_TAROTS[i % len(VA_TARGET_TAROTS)]), _mk_cons(VA_TARGET_TAROTS[(i + 1) % len(VA_TARGET_TAROTS)]), _mk_cons(UNTARGETED_TAROTS[0])], legal_idxs=[0, 1, 2], hand_cards=hand8)[0]
        g5a_va.append((r["system_prompt"], obs_t, SHORT_TH + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['))
        obs_u = make_pack_obs(r, kind="Celestial" if i % 2 == 0 else "Buffoon", joker_keys=vjks, pack_cards=[_mk_cons(VAL_PLANETS[i % len(VAL_PLANETS)]), _mk_cons(VAL_PLANETS[(i + 1) % len(VAL_PLANETS)])] if i % 2 == 0 else [_mk_joker(VAL_FLAT_JOKERS[0]), _mk_joker(VAL_XMULT_CLEAN[0])], legal_idxs=[0, 1], hand_cards=[])[0]
        g5b_va.append((r["system_prompt"], obs_u, SHORT_TH + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['))

    # --- BATCH CAPTURE ALL L39 ACTIVATIONS ---
    eng_th_tr = [("", p, "") for p in ENG_TRN] + [("", p, "Let me think carefully.\n\n") for p in ENG_TRN[:8]]
    eng_th_va = [("", p, "") for p in ENG_VAL] + [("", p, "Let me think carefully.\n\n") for p in ENG_VAL]
    eng_dir_tr = [("", p, "") for p in ENG_TRN]
    eng_dir_va = [("", p, "") for p in ENG_VAL]

    th_cache = ThinkH39Cache(CACHE_DIR / "c77_swarm_h39_cache.pt", enable_thinking=True, edit_pts=[])
    tok0_all = [(r["system_prompt"], r["obs"], "") for r in tr_roll_recs]
    all_th = list(tok0_all)
    for grp in (tr_sites, leg_tr):
        for lst in grp.values():
            all_th.extend(lst)
    for lst in (
        h1_pos, h1_neg_up, h1_neg_norm, h1_va_pos, h1_va_neg,
        h2_pos, h2_neg_other_mod, h2_neg_trap, h2_va_pos, h2_va_neg,
        h3_pos, h3_neg_lv1, h3_va_pos, h3_va_neg,
        h4_pos, h4_va_pos, h4_va_neg,
        h5_pos, h5_neg_d0, h5_neg_st, h5_va_pos, h5_va_neg,
        h6_pos, h6_neg_k5, h6_neg_up,
        s2a_pos, s2a_neg_broke, s2a_neg_full, s2a_va_pos, s2a_va_neg,
        s2b_pos, s2b_neg_fl, s2b_neg_ax, s2b_neg_lt5, s2b_va_pos, s2b_va_neg,
        s2c_pos, s2c_neg, s2c_va_pos, s2c_va_neg,
        s2d_pos, s2e_pos, s2d_va_pos, s2e_va_pos,
        p1_pos, p1_neg, p1_va_pos, p1_va_neg,
        p2_pos, p2_neg, p2_va_pos, p2_va_neg,
        p3_pos, p3_neg_empty, g5a_pos, g5b_pos, g5a_va, g5b_va,
        eng_th_tr, eng_th_va,
    ):
        all_th.extend(lst)
    th_cache.ensure(all_th, batch_size=12)

    dir_cache = ThinkH39Cache(CACHE_DIR / "c75_direct_eng_h39_cache.pt", enable_thinking=False, edit_pts=[])
    dir_cache.ensure(eng_dir_tr + eng_dir_va, batch_size=12)

    # --- UNIFIED 4-PHASE + THINK + POST-THINK E107 ROUTER ---
    ns = torch.load(ns_path, map_location="cpu", weights_only=False)
    U_eng = ns["U"]["model.layers.39.mlp.gate.weight"].float()
    colds = find_cold_experts(ns, [39])[39]
    E_bal = 107 if 107 in colds else int(colds[0])

    r_pos_items = (
        tok0_all[:32] + h1_pos[:12] + h2_pos[:12] + h3_pos[:12] + h4_pos[:12] + h5_pos[:12] + h6_pos[:10]
        + s2a_pos[:16] + s2b_pos[:16] + s2c_pos[:16] + s2d_pos[:12] + s2e_pos[:12]
        + p1_pos[:12] + p2_pos[:12] + p3_pos[:16] + g5a_pos[:12] + g5b_pos[:12]
        + tr_sites["post_dec_wait_nl"][:32] + tr_sites["wait2_pfx"][:32]
        + tr_sites["early_nl"][:16] + tr_sites["mid_thought_pfx"][:16]
        + tr_sites["post_think_nl"][:20] + tr_sites["post_think_tc"][:20] + tr_sites["select_pfx"][:16]
        + leg_tr["play_k5"][:10] + leg_tr["disc_k5"][:10] + leg_tr["d0_tc"][:8] + leg_tr["bau_tgt"][:8]
    )
    r_pos_h = [th_cache.get(*x)["h39"].float() for x in r_pos_items]
    r_pos_t = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) + 4.5 for x in r_pos_items]
    r_neg_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]
    r_neg_c = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_th_tr] + [
        float(torch.topk(dir_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_dir_tr
    ]
    W_gate39 = _load_tensor_from_model(model_dir, "model.layers.39.mlp.gate.weight").float()
    w_orig = W_gate39[E_bal].clone()
    dw_router, _ = solve_onesided_margin_vec(
        pos_h=r_pos_h, pos_targets=[t - float(torch.dot(w_orig, h).item()) for t, h in zip(r_pos_t, r_pos_h)],
        neg_h=r_neg_h, neg_caps=[c - float(torch.dot(w_orig, h).item()) for c, h in zip(r_neg_c, r_neg_h)],
        U_eng=U_eng, lam_pos=20.0, lam_neg=600.0, lam_ridge_rel=0.02,
    )

    def _g_of(rec: dict[str, Any]) -> float:
        return _calc_ge(rec["z39"], dw_router, rec["h39"], E_bal)[1]

    va_bal_all = h1_va_pos + h2_va_pos + s2a_va_pos + s2b_va_pos + s2c_va_pos + p1_va_pos + g5a_va + g5b_va
    va_bal_hit = sum(1 for x in va_bal_all if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_th = sum(1 for x in eng_th_va if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_di = sum(1 for x in eng_dir_va if _g_of(dir_cache.get(*x)) > 0.0)
    print(f"\n  [ROUTER E{E_bal}] VAL Balatro(4-phase)={va_bal_hit}/{len(va_bal_all)} | ENG_VAL(think)={va_eng_th}/{len(eng_th_va)} | ENG_VAL(direct)={va_eng_di}/{len(eng_dir_va)}", flush=True)

    router_pt = str(OUT_DIR / f"c77_router_E{E_bal}.pt")
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{E_bal}": dw_router.bfloat16()}, "meta": {"description": f"C77 4-Phase Swarm Router E{E_bal}"}}, router_pt)

    bank = L39SwiGLURuleBank(layer_idx=39, expert_idx=E_bal, U_router_eng_39=U_eng, model_dir=model_dir)
    bg_eng_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]

    def _pack(lst: list[tuple[str, str, str]]):
        return (
            [th_cache.get(*x)["h39"].float() for x in lst],
            [_g_of(th_cache.get(*x)) for x in lst],
            [th_cache.get(*x)["rms"] for x in lst],
        )

    def _first_tok(s: str) -> str:
        ids = uh.tok.encode(s, add_special_tokens=False)
        return uh.tok.decode([ids[0]])

    def _v_promote_over(rms_list: list[float], pos_tok: str, neg_toks: list[str]) -> list[torch.Tensor]:
        pt = pos_tok if pos_tok in uh.tok.get_vocab() else _first_tok(pos_tok)
        wp = uh.w_tok(1.0, pt)
        wns = []
        for nt in neg_toks:
            try:
                nt1 = nt if nt in uh.tok.get_vocab() else _first_tok(nt)
                wns.append(uh.w_tok(1.0, nt1))
            except Exception:
                pass
        u = wp - (torch.stack(wns, dim=0).mean(dim=0) if wns else 0.0)
        v1 = (u / max(1e-6, float(torch.dot(u, wp).item()))).contiguous()
        return [(v1 * float(r)).contiguous() for r in rms_list]

    mid_h, _, _ = _pack(tr_sites["mid_thought_pfx"][:24])
    early_h, _, _ = _pack(tr_sites["early_nl"][:24])
    tok0_h, _, _ = _pack(tok0_all[:24])
    non_shop_h, _, _ = _pack([(r["system_prompt"], r["obs"], "") for r in (tr_st[:8] + tr_bl[:8])] + p3_pos[:6])
    other_ph_hand_h, _, _ = _pack([(r["system_prompt"], r["obs"], "") for r in (tr_sh[:10] + tr_bl[:8])] + p3_pos[:6])

    print("\n=== COMPILING CORE ANTI-RAMBLING & LEGALITY ===", flush=True)
    ph, pg, prms = _pack(tr_sites["post_dec_wait_nl"])
    bank.add_rule(name="T1_commit_close", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "</think>", ["Wait", "Let", "Alternatively", "Actually", "Hold", "**"]), pos_shifts=[7.5] * len(ph), neg_groups={"early_nl": early_h, "mid": mid_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h, min_ridge_gate=0.01, force_accept=True)
    ph, pg, prms = _pack(tr_sites["wait2_pfx"])
    w1_h, _, _ = _pack(tr_sites["wait1_pfx"] + tr_sites["mid_thought_pfx"])
    bank.add_rule(name="T2_loop_break", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "</think>", ["Wait", " Wait", "Alternatively", "Let", " Let", "Actually", "Looking"]), pos_shifts=[7.5] * len(ph), neg_groups={"wait1_mid": w1_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h, min_ridge_gate=0.01, force_accept=True)
    ph, pg, prms = _pack(tr_sites["post_think_nl"][:32])
    bank.add_rule(name="G0_post_think_toolcall", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "<tool_call>", ["I", "The", "Here", "To", "**"]), pos_shifts=[12.0] * len(ph), neg_groups={"mid": mid_h, "early": early_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h)

    prot_hand = [t for t in ("play", "discard", "use", "sell", "swap") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]
    ph, pg, prms = _pack(tr_sites["hand_tc"])
    bl_h, _, _ = _pack(tr_sites["blind_tc"] + leg_tr["bl_tc_extra"])
    bank.add_rule(name="G4a_hand_ban_select", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_neg_ban(r, "select", prot_hand)[0] for r in prms], pos_shifts=[16.0] * len(ph), neg_groups={"blind_tc": bl_h, "mid": mid_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(tr_sites["select_pfx"])
    bank.add_rule(name="G4b_ban_select_ing", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "_", "ing")[0] for r in prms], pos_shifts=[14.0] * len(ph), neg_groups={"mid": mid_h, "tok0": tok0_h, "post_tc": _pack(tr_sites["post_think_tc"][:20])[0]}, bg_neg_h=bg_eng_h)
    for gname, pk, nk in [("G1a_play_k5", "play_k5", "play_k3"), ("G1b_disc_k5", "disc_k5", "disc_k3")]:
        ph, pg, prms = _pack(leg_tr[pk]); nh, _, _ = _pack(leg_tr[nk])
        bank.add_rule(name=gname, pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "]", ",")[0] for r in prms], pos_shifts=[14.0] * len(ph), neg_groups={"k3": nh, "mid": mid_h}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(leg_tr["bau_tgt"]); nh, _, _ = _pack(leg_tr["play_k3"] + tr_sites["mid_thought_pfx"][:12])
    bank.add_rule(name="G2_bau_empty", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "]", ["0", "1", "2", "3", "4"]), pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(leg_tr["d0_tc"]); nh, _, _ = _pack(tr_sites["post_think_tc"][:24] + tr_sites["mid_thought_pfx"][:12])
    bank.add_rule(name="G3_d0_no_disc", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "play", "discard")[0] for r in prms], pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)

    def _compile_spec(spec_tag: str, name: str, pl, ng_raw: dict, vpl, vnl, pos_v_fn, shift: float, max_neg_r: float = 0.25) -> None:
        ph, pg, prms = _pack(pl)
        vh, vg, _ = _pack(vpl) if vpl else (None, None, None)
        vnh = _pack(vnl)[0] if vnl else None
        ng = {k: (_pack(v)[0] if isinstance(v[0], tuple) else v) for k, v in ng_raw.items() if v}
        rep = bank.add_rule(
            name=name, pos_h=ph, pos_g=pg, pos_v=pos_v_fn(prms), pos_shifts=[shift] * len(ph),
            neg_groups=ng, bg_neg_h=bg_eng_h,
            val_pos_h=vh, val_pos_g=vg, val_neg_h=vnh,
            min_ridge_gate=0.003, max_val_neg_ratio=max_neg_r,
        )
        print(f"  [{spec_tag}] {name:28s} acc={str(rep['accepted']):5s} slot={rep['slot']:2d} val_r={str(rep['val_mean_ratio']):>6s} max_neg={rep['val_max_neg_logits']}", flush=True)

    print("\n=== COMPILING SPECIALIST #1: HAND-PLAY & CARD MODIFIERS ===", flush=True)
    _compile_spec("SP1", "H1_think_boss_constraint", h1_pos, {"upcoming": h1_neg_up, "norm": h1_neg_norm, "other_ph": other_ph_hand_h, "mid": mid_h}, h1_va_pos, h1_va_neg, lambda r: _v_promote_over(r, "Boss", BOILERPLATE), 8.0)
    _compile_spec("SP1", "H2_think_hold_steel_gold", h2_pos, {"other_mod": h2_neg_other_mod, "trap": h2_neg_trap, "h1": h1_pos[:8], "other_ph": other_ph_hand_h, "mid": mid_h}, h2_va_pos, h2_va_neg, lambda r: _v_promote_over(r, "Hold", BOILERPLATE), 7.5)
    _compile_spec("SP1", "H3_think_leveled_hand", h3_pos, {"lv1": h3_neg_lv1, "h1_h2": h1_pos[:6] + h2_pos[:6], "other_ph": other_ph_hand_h, "mid": mid_h}, h3_va_pos, h3_va_neg, lambda r: _v_promote_over(r, "Level", BOILERPLATE), 7.5)
    _compile_spec("SP1", "H4_think_play_scoring_mods", h4_pos, {"plain": h3_neg_lv1[:12], "steel_gold": h2_pos[:10], "h1_h3": h1_pos[:6] + h3_pos[:6], "other_ph": other_ph_hand_h, "mid": mid_h}, h4_va_pos, h4_va_neg, lambda r: _v_promote_over(r, "Score", BOILERPLATE), 7.0)
    _compile_spec("SP1", "H5_think_weak_hand_discard", h5_pos, {"d0": h5_neg_d0, "strong": h5_neg_st, "h1_h2": h1_pos[:6] + h2_pos[:6], "other_ph": other_ph_hand_h, "mid": mid_h}, h5_va_pos, h5_va_neg, lambda r: _v_promote_over(r, "Discard", BOILERPLATE), 7.5)
    _compile_spec("SP1", "H6_guard_psychic_min5", h6_pos, {"k5": h6_neg_k5, "upcoming": h6_neg_up, "mid": mid_h}, None, None, lambda r: [uh.v_orth_pair(x, ",", "]")[0] for x in r], 14.0)

    print("\n=== COMPILING SPECIALIST #2: SHOP, JOKERS & ECONOMY ===", flush=True)
    _compile_spec("SP2", "S2a_early_buy_joker", s2a_pos, {"broke": s2a_neg_broke, "full": s2a_neg_full, "non_sh": non_shop_h, "mid": mid_h}, s2a_va_pos, s2a_va_neg, lambda r: _v_promote_over(r, "Buy", BOILERPLATE + ["Arcana", "Next", "Skip", "Reroll", "Sell"]), 8.0)
    _compile_spec("SP2", "S2b_5of5_sell_flat_xmult", s2b_pos, {"flat_sh": s2b_neg_fl, "all_xm": s2b_neg_ax, "lt5": s2b_neg_lt5, "non_sh": non_shop_h, "mid": mid_h}, s2b_va_pos, s2b_va_neg, lambda r: _v_promote_over(r, "Sell", BOILERPLATE + ["Next", "Reroll", "Skip", "Full", "Buy"]), 8.5)
    _compile_spec("SP2", "S2c_joker_order_fix", s2c_pos, {"ok_order": s2c_neg, "non_sh": non_shop_h, "mid": mid_h}, s2c_va_pos, s2c_va_neg, lambda r: _v_promote_over(r, "Order", BOILERPLATE + ["Next", "Buy", "Sell", "Play"]), 8.5)
    _compile_spec("SP2", "S2d_econ_interest_hold", s2d_pos, {"rich": s2e_pos, "early": s2a_pos[:12], "non_sh": non_shop_h, "mid": mid_h}, s2d_va_pos, s2e_va_pos, lambda r: _v_promote_over(r, "Interest", BOILERPLATE + ["Reroll", "Buy", "Open"]), 7.5)
    _compile_spec("SP2", "S2e_rich_reroll", s2e_pos, {"save": s2d_pos, "broke": s2a_neg_broke[:12], "non_sh": non_shop_h, "mid": mid_h}, s2e_va_pos, s2d_va_pos, lambda r: _v_promote_over(r, "Roll", BOILERPLATE + ["Next", "Interest", "Save", "Skip"]), 7.5)

    print("\n=== COMPILING SPECIALIST #3: TAROTS, PLANETS, SPECTRALS & PACKS ===", flush=True)
    _compile_spec("SP3", "P1_shop_planet_econ_bau", p1_pos, {"jokers_only": p1_neg, "non_sh": non_shop_h, "mid": mid_h}, p1_va_pos, p1_va_neg, lambda r: _v_promote_over(r, "Use", BOILERPLATE + ["Buy", "Next", "Skip", "Wait"]), 8.5)
    _compile_spec("SP3", "P2_shop_open_pack_ev", p2_pos, {"buf_std": p2_neg, "p1": p1_pos[:12], "non_sh": non_shop_h, "mid": mid_h}, p2_va_pos, p2_va_neg, lambda r: _v_promote_over(r, "Open", BOILERPLATE + ["Next", "Skip", "Sell", "Wait"]), 8.5)
    _compile_spec("SP3", "P3_pack_ev_and_target", p3_pos, {"empty": p3_neg_empty, "shop": [(r["system_prompt"], r["obs"], "") for r in tr_sh[:12]], "combat": [(r["system_prompt"], r["obs"], "") for r in tr_st[:10]], "mid": mid_h}, None, None, lambda r: _v_promote_over(r, "Pick", BOILERPLATE + ["Skip", "Wait", "Play", "Next"]), 9.0)
    _compile_spec("SP3", "G5a_pack_targeted_nonempty", g5a_pos, {"untargeted": g5b_pos, "bau": leg_tr["bau_tgt"], "mid": mid_h}, g5a_va, g5b_va, lambda r: [uh.v_orth_neg_ban(x, "]", ["0", "1", "2", "3", "4", "5", "6", "7"])[0] for x in r], 14.0)
    _compile_spec("SP3", "G5b_pack_untargeted_empty", g5b_pos, {"targeted": g5a_pos, "play_k3": leg_tr["play_k3"], "mid": mid_h}, g5b_va, g5a_va, lambda r: _v_promote_over(r, "]", ["0", "1", "2", "3", "4", "5", "6", "7"]), 13.0)

    bank_pt = str(OUT_DIR / f"c77_swarm_bank_E{E_bal}.pt")
    deltas_b, meta_b = bank.export_deltas()
    torch.save({"deltas": deltas_b, "meta": meta_b}, bank_pt)
    edit_pts = [router_pt, bank_pt]
    print(f"\n  >>> COMPOSED E{E_bal} SWARM BANK: {meta_b['n_rules']} active disjoint SwiGLU neurons!", flush=True)

    # --- DEEP n=1 STUDY #1 (DEV: BENCHMRK) + DEEP n=1 GENERALIZATION STUDY #2 (UNSEEN: BENCH10)! ---
    ep_results = {}
    for seed in ("BENCHMRK", "BENCH10"):
        print(f"\n=== DEEP n=1 STUDY: {seed} (enable_thinking=True, max_new_tokens=768) ===", flush=True)
        resp = call({
            "cmd": "episode", "seed": seed, "run_id": f"c77_swarm_{seed.lower()}",
            "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 768,
            "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)
        if not resp.get("ok"):
            raise RuntimeError(f"episode({seed}) failed: {resp.get('error')}\n{resp.get('tb', '')}")
        res = resp["result"]
        ep_results[seed] = res
        print(f"  >>> [{seed:8s} n=1] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)
        if res.get("txt_path") and Path(res["txt_path"]).exists():
            dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c77_swarm_{seed.lower()}.txt"
            shutil.copy2(res["txt_path"], dst)
            print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    # Dual direct + think English control!
    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C77 SWARM COMPOSE TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

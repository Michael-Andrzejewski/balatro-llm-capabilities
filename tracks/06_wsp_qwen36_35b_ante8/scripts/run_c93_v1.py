"""Cycle 78 (096): 3-Specialist SwiGLU Composition v2 — Sharp `v_orth_pair(pos_tok, "The")` Tok-0 Anchors + 100% Real-Trace Legality + Split Single-Concept Neurons!

Merges all Cycle 78 upgrades from our 3 persistent specialists (`d8e31a3a`, `faa2fec0`, `6c418a02`):
  - Universal Tok-0 Fix: Uses `uh.v_orth_pair(r, pos_tok, "The")[0]` @ `shift=13.0..14.0` (instead of 1/12-diluted mean)
    so `<think>` tok-0 ACTUALLY flips off `"The user wants me to play Balatro..."` live (cuts ~150 boilerplate tokens!).
  - 100% Real-Trace Legality:
      * Restores `G4_ban_blind` & `G4_ban_shop`, adds `G4c_ban_play_ing` (kills `playing_hand`!).
      * Trains `G1a_play_k5` & `G1b_disc_k5` on 50% REAL `th_part` traces + unsorted 5-card lists @ `shift=18.0` (kills `cards > 5`!).
      * Adds `G5c_use_cons_targeted_nonempty` (combat counterpart to `G5a`).
  - Specialist #1 (Single-Concept Split + Matched Jokers + Paired CV):
      * `H1a_psychic`, `H1b_needle`, `H1c_debuff`, `H2a_hold_steel`, `H2b_hold_gold`,
        `H3_leveled_hand` (matched `HAND LEVELS:` header on Lv1 negs!), `H4a_play_glass`, `H4b_play_redseal`, `H4c_play_poly`,
        `H5_d_ge1_play_or_disc` ("Should", linearly separable on `D>=1` vs `D=0`), `H6_guard_psychic_min5`.
  - Specialist #2 (`min_ridge_gate=1e-4`, `pos_pair_ids`, 1:1 neg balance, zero dollar XOR):
      * `S2a_early_buy_joker` (keeps Vouchers + adds Celestial Pack distractor!),
        `S2b_5of5_sell_flat_xmult` (`n=48`, merged `no_sell`, dropped `j_blueprint`),
        `S2c_joker_order_fix` (`n=48` + `no_xmult`),
        `S2d_econ_interest_hold` (matched `early_0j` at SAME `$12..$26` — zero XOR!),
        `S2e_rich_reroll` (matched `broke` `$0..$4`).
  - Specialist #3 (`slot_idx` parity fix + Combat Tarot Usage):
      * `P1_shop_planet_econ_bau`, `P2_shop_open_pack_ev` (`slot_idx=(i//2)%4`), `P3_pack_ev_and_target`,
        `P4_combat_use_tarot` (kills `BENCH10` T16-T20 Tarot hoarding!), `G5a`, `G5b`, `G5c`.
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
    VAL_XMULT_CLEAN,
    hand_has_flush,
    make_5of5_planet_celestial_obs,
    make_hermit_temp_shop_obs,
    make_joker_order_shop_obs,
    make_needle_boss_obs,
    make_pack_obs,
    make_psychic_boss_obs,
    make_rich_reroll_shop_obs,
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
    twin_add_consumable_combat,
    twin_clear_consumables_combat,
    twin_set_discards_zero,
    twin_suit_debuff_boss,
)

OUT_DIR = Path("/content/wsp_work/checkpoints/c93_benchmrk_n1")
REP_DIR = Path("/content/wsp_work/reports/c93_benchmrk_n1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

SHORT_TH = "Let's take the best action.\n</think>\n"
TH_VARIANTS = [
    "Let's take the best action.\n</think>\n\n",
    "I will pick the strongest option now.\n</think>\n\n",
    "Let's take the best action.\n</think>\n",
    "I should use this card now.</think>",
]
TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
VAL_PLANETS = ["c_venus", "c_earth", "c_uranus", "c_saturn", "c_eris"]
TR_TARGET_TAROTS = ["c_justice", "c_chariot", "c_devil", "c_death", "c_hanged_man", "c_empress", "c_heirophant"]
VA_TARGET_TAROTS = ["c_lovers", "c_star", "c_moon", "c_sun", "c_world", "c_strength"]
TR_TARGET_SPECTRALS = ["c_deja_vu", "c_aura", "c_talisman"]
UNTARGETED_TAROTS = ["c_hermit", "c_temperance", "c_high_priestess", "c_fool"]
UNTARGETED_SPECTRALS = ["c_immolate", "c_soul"]
TRAIN_S2B_XMULT = [k for k in TRAIN_XMULT_JOKERS if k != "j_blueprint"]
LOW_VOUCHERS = ["v_tarot_merchant", "v_planet_merchant", "v_magic_trick", "v_hone"]
DIVERSE_K5_ALL = DIVERSE_K5 + ["1, 2, 3, 4, 0", "0, 2, 4, 6, 7", "3, 1, 5, 6, 7", "2, 0, 4, 5, 6"]


def _obs_card_mods(rec: dict, mod_specs: list[dict], *, rng: random.Random, jokers: list[str] | None = None, level_hand: tuple[str, int, int] | None = None) -> str:
    """Render `selecting_hand` twin with exact `mod_specs`, matched `jokers`, and optional `(hand_name, level, played)`."""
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
        hname, lvl, played = level_hand
        hands = p.setdefault("hands", {})
        if hname in hands:
            hands[hname]["level"] = lvl
            hands[hname]["played"] = max(played, int(hands[hname].get("played", 0)))
            hands[hname]["chips"] = int(hands[hname].get("chips", 20)) + (lvl - 1) * 20
            hands[hname]["mult"] = int(hands[hname].get("mult", 2)) + (lvl - 1) * 2
    return render_player_view(p, rec["legal_actions"], enable_macros=True)


def _mk_shop_obs(rec: dict, *, dollars: int, owned: list[str], shop_cards: list[dict], boosters: list[dict], ante: int = 1, keep_voucher: bool = True, voucher_key: str | None = None) -> str:
    p = copy.deepcopy(rec["pv"])
    p.setdefault("game", {})["dollars"] = dollars
    p["game"]["ante"] = ante
    p["game"]["joker_slots"] = 5
    p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]
    p["consumables"] = []
    p.setdefault("shop", {})["jokers"] = shop_cards
    p["shop"]["boosters"] = boosters
    if voucher_key is not None:
        p["shop"]["vouchers"] = [{"key": voucher_key, "cost": 10}]
    elif not keep_voucher:
        p["shop"]["vouchers"] = []
    return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261221)
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    uh = Qwen36UnembedHelper(model_dir=model_dir)
    ns_path = CACHE_DIR / "eng_nullspace_35b_v2.pt"

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)

    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 16)[:24]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:24]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:24]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_buffoon_open") or []) + (tr_b.get("shop_broke_next") or []), 16)[:48]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:12]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:12]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:12]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_buffoon_open") or []) + (va_b.get("shop_broke_next") or []), 8)[:14]

    tr_roll_recs = tr_st[:14] + tr_hc[:10] + tr_pr[:10] + tr_sh[:14] + tr_bl[:8]
    tr_outs = json.loads((CACHE_DIR / "c75_tr_rollouts_v1.json").read_text(encoding="utf-8"))

    # --- CORE ANTI-RAMBLING & REAL-TRACE LEGALITY SITES ---
    tr_sites = {"post_dec_wait_nl": [], "early_nl": [], "wait2_pfx": [], "wait1_pfx": [], "mid_thought_pfx": [], "post_think_nl": [], "post_think_tc": [], "hand_tc": [], "blind_tc": [], "select_pfx": [], "play_pfx": []}
    real_th_parts_hand: list[tuple[dict, str]] = []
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
            th_nn = th_part.rstrip() + "\n\n"
            tr_sites["hand_tc"].append(tc_item)
            tr_sites["hand_tc"].append((r["system_prompt"], r["obs"], th_nn + TOOL_PREFIX))
            tr_sites["select_pfx"].append((r["system_prompt"], r["obs"], th_part + TOOL_PREFIX + "select"))
            tr_sites["select_pfx"].append((r["system_prompt"], r["obs"], th_nn + TOOL_PREFIX + "select"))
            tr_sites["play_pfx"].append((r["system_prompt"], r["obs"], th_part + TOOL_PREFIX + "play"))
            tr_sites["play_pfx"].append((r["system_prompt"], r["obs"], th_nn + TOOL_PREFIX + "play"))
            real_th_parts_hand.append((r, th_part))
        elif ph_name == "blind_select":
            tr_sites["blind_tc"].append(tc_item)

    # 50% REAL th_part + 50% SHORT_TH for <=5 card cap (kills GDN shift & cards > 5!)
    play_k5, play_k3, disc_k5, disc_k3 = [], [], [], []
    for i, (r, thp) in enumerate(real_th_parts_hand[:14]):
        pfx_th = (thp.rstrip() + "\n\n") if (i % 2 == 0) else (SHORT_TH.rstrip() + "\n\n" if i % 4 == 1 else SHORT_TH)
        play_k5.append((r["system_prompt"], r["obs"], pfx_th + PLAY_CARDS_PREFIX + DIVERSE_K5_ALL[i % len(DIVERSE_K5_ALL)]))
        play_k3.append((r["system_prompt"], r["obs"], pfx_th + PLAY_CARDS_PREFIX + DIVERSE_K3[i % len(DIVERSE_K3)]))
        disc_k5.append((r["system_prompt"], r["obs"], pfx_th + DISC_CARDS_PREFIX + DIVERSE_K5_ALL[(i + 3) % len(DIVERSE_K5_ALL)]))
        disc_k3.append((r["system_prompt"], r["obs"], pfx_th + DISC_CARDS_PREFIX + DIVERSE_K3[(i + 2) % len(DIVERSE_K3)]))

    leg_tr = {
        "play_k5": play_k5, "play_k3": play_k3, "disc_k5": disc_k5, "disc_k3": disc_k3,
        "d0_tc": [(r["system_prompt"], twin_set_discards_zero(r), SHORT_TH + TOOL_PREFIX) for r in tr_hc[:10]],
        "bau_tgt": [(r["system_prompt"], r["obs"], TH_VARIANTS[i % len(TH_VARIANTS)] + f'<tool_call>\n{{"name": "buy_and_use", "arguments": {{"index": {i % 2}, "targets": [') for i, r in enumerate(tr_sh[:12])],
        "bl_tc_extra": [(r["system_prompt"], r["obs"], SHORT_TH + TOOL_PREFIX) for r in tr_bl[:10]],
    }

    # =========================================================================
    # SPECIALIST #1: SPLIT SINGLE-CONCEPT HAND-PLAY & CARD MODIFIERS (MATCHED JOKERS!)
    # =========================================================================
    hand_pool_tr = tr_st[:12] + tr_hc[:12]
    hand_pool_va = va_st[:6] + va_hc[:6]

    # H1a Psychic, H1b Needle, H1c Debuff (matched jks count 0..2 on BOTH pos & neg!)
    h1a_pos, h1a_neg, h1b_pos, h1b_neg, h1c_pos, h1c_neg = [], [], [], [], [], []
    debuff_bosses = ["bl_club", "bl_goad", "bl_head", "bl_window", "bl_plant"]
    for i, r in enumerate(hand_pool_tr[:24]):
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(i % 3)]
        h1a_pos.append((r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=jks), ""))
        h1a_neg.append((r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=jks, upcoming_psychic=(i % 2 == 0)), ""))
        h1b_pos.append((r["system_prompt"], make_needle_boss_obs(r, is_needle=True, disc_left=1 + (i % 3), jokers=jks), ""))
        h1b_neg.append((r["system_prompt"], make_needle_boss_obs(r, is_needle=False, disc_left=1 + (i % 3), jokers=jks), ""))
        h1c_pos.append((r["system_prompt"], twin_suit_debuff_boss(r, debuff_bosses[i % len(debuff_bosses)], jks), ""))
        h1c_neg.append((r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=jks), ""))
    h1a_va_pos = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=[VAL_FLAT_JOKERS[i % 4]]), "") for i, r in enumerate(hand_pool_va[:8])]
    h1a_va_neg = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=[VAL_FLAT_JOKERS[i % 4]], upcoming_psychic=True), "") for i, r in enumerate(hand_pool_va[:8])]
    h1b_va_pos = [(r["system_prompt"], make_needle_boss_obs(r, is_needle=True, disc_left=2, jokers=[VAL_FLAT_JOKERS[i % 4]]), "") for i, r in enumerate(hand_pool_va[:8])]
    h1b_va_neg = [(r["system_prompt"], make_needle_boss_obs(r, is_needle=False, disc_left=2, jokers=[VAL_FLAT_JOKERS[i % 4]]), "") for i, r in enumerate(hand_pool_va[:8])]
    h1c_va_pos = [(r["system_prompt"], twin_suit_debuff_boss(r, debuff_bosses[i % len(debuff_bosses)], [VAL_FLAT_JOKERS[i % 4]]), "") for i, r in enumerate(hand_pool_va[:8])]
    h1c_va_neg = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=[VAL_FLAT_JOKERS[i % 4]]), "") for i, r in enumerate(hand_pool_va[:8])]

    # H2a Steel, H2b Gold, H4a Glass, H4b RedSeal (EXACT same jokers on pos & neg, incl. steel/golden trap on BOTH!)
    h2a_pos, h2a_neg, h2b_pos, h2b_neg, h4a_pos, h4a_neg, h4b_pos, h4b_neg = [], [], [], [], [], [], [], []
    for i, r in enumerate(hand_pool_tr[:24]):
        jks_st = ["j_steel_joker"] if (i % 2 == 0) else []
        jks_gd = ["j_golden"] if (i % 2 == 0) else []
        jks_pl = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]] if i % 2 == 0 else []
        k_m = 2 if i % 2 == 0 else 3
        h2a_pos.append((r["system_prompt"], _obs_card_mods(r, [{"key": "m_steel"}] * k_m, rng=rng, jokers=jks_st), ""))
        h2a_neg.append((r["system_prompt"], _obs_card_mods(r, [{"key": "m_glass"}] if i % 2 == 0 else [], rng=rng, jokers=jks_st), ""))
        h2b_pos.append((r["system_prompt"], _obs_card_mods(r, [{"key": "m_gold"}] * k_m, rng=rng, jokers=jks_gd), ""))
        h2b_neg.append((r["system_prompt"], _obs_card_mods(r, [{"key": "m_steel"}] if i % 2 == 0 else [], rng=rng, jokers=jks_gd), ""))
        h4a_pos.append((r["system_prompt"], _obs_card_mods(r, [{"key": "m_glass"}] * k_m, rng=rng, jokers=jks_pl), ""))
        h4a_neg.append((r["system_prompt"], _obs_card_mods(r, [{"key": "m_steel"}] if i % 2 == 0 else [], rng=rng, jokers=jks_pl), ""))
        h4b_pos.append((r["system_prompt"], _obs_card_mods(r, [{"seal": "Red"}] * k_m, rng=rng, jokers=jks_pl), ""))
        h4b_neg.append((r["system_prompt"], _obs_card_mods(r, [{"key": "m_gold"}] if i % 2 == 0 else [], rng=rng, jokers=jks_pl), ""))
    h2a_va_pos = [(r["system_prompt"], _obs_card_mods(r, [{"key": "m_steel"}], rng=rng, jokers=["j_steel_joker"] if i % 2 == 0 else []), "") for i, r in enumerate(hand_pool_va[:8])]
    h2a_va_neg = [(r["system_prompt"], _obs_card_mods(r, [{"key": "m_glass"}], rng=rng, jokers=["j_steel_joker"] if i % 2 == 0 else []), "") for i, r in enumerate(hand_pool_va[:8])]
    h2b_va_pos = [(r["system_prompt"], _obs_card_mods(r, [{"key": "m_gold"}], rng=rng, jokers=["j_golden"] if i % 2 == 0 else []), "") for i, r in enumerate(hand_pool_va[:8])]
    h2b_va_neg = [(r["system_prompt"], _obs_card_mods(r, [{"key": "m_steel"}], rng=rng, jokers=["j_golden"] if i % 2 == 0 else []), "") for i, r in enumerate(hand_pool_va[:8])]
    h4a_va_pos = [(r["system_prompt"], _obs_card_mods(r, [{"key": "m_glass"}], rng=rng, jokers=[]), "") for r in hand_pool_va[:8]]
    h4a_va_neg = [(r["system_prompt"], _obs_card_mods(r, [{"key": "m_steel"}], rng=rng, jokers=[]), "") for r in hand_pool_va[:8]]
    h4b_va_pos = [(r["system_prompt"], _obs_card_mods(r, [{"seal": "Red"}], rng=rng, jokers=[]), "") for r in hand_pool_va[:8]]
    h4b_va_neg = [(r["system_prompt"], _obs_card_mods(r, [{"key": "m_gold"}], rng=rng, jokers=[]), "") for r in hand_pool_va[:8]]

    # H3: Leveled Planet Hand (`Lv2..Lv7` vs `Lv1` WITH `played=1` so BOTH render `HAND LEVELS:`!)
    lv_hands = ["Flush", "Pair", "Two Pair", "Straight", "Full House", "Three of a Kind"]
    h3_pos = [(r["system_prompt"], _obs_card_mods(r, [], rng=rng, level_hand=(lv_hands[i % len(lv_hands)], 2 + (i % 5), 1)), "") for i, r in enumerate(hand_pool_tr[:24])]
    h3_neg = [(r["system_prompt"], _obs_card_mods(r, [], rng=rng, level_hand=(lv_hands[i % len(lv_hands)], 1, 1)), "") for i, r in enumerate(hand_pool_tr[:24])]
    h3_va_pos = [(r["system_prompt"], _obs_card_mods(r, [], rng=rng, level_hand=(lv_hands[(i + 2) % len(lv_hands)], 3 + (i % 3), 1)), "") for i, r in enumerate(hand_pool_va[:8])]
    h3_va_neg = [(r["system_prompt"], _obs_card_mods(r, [], rng=rng, level_hand=(lv_hands[(i + 2) % len(lv_hands)], 1, 1)), "") for i, r in enumerate(hand_pool_va[:8])]

    # H5: Linearly-Separable `D>=1` vs `D=0` ("Should" -> forces "Should I play or discard?" instead of "The user wants me to play"!)
    h5_base = (tr_hc[:12] + tr_pr[:12] + tr_st[:12])[:36]
    h5_pos, h5_neg_d0 = [], []
    for i, r in enumerate(h5_base):
        nj = i % 5  # 0..4 Jokers identically on BOTH pos (D>=1) and neg (D=0)!
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(nj)]
        r_j = copy.deepcopy(r)
        if nj > 0:
            r_j["pv"]["jokers"] = [_mk_joker(k) for k in jks]
            r_j["obs"] = render_player_view(r_j["pv"], r_j["legal_actions"], enable_macros=True)
        h5_pos.append((r_j["system_prompt"], r_j["obs"], ""))
        h5_neg_d0.append((r_j["system_prompt"], twin_set_discards_zero(r_j), ""))
    h5_va_pos, h5_va_neg = [], []
    for i, r in enumerate(hand_pool_va[:8]):
        nj = i % 4
        r_j = copy.deepcopy(r)
        if nj > 0:
            r_j["pv"]["jokers"] = [_mk_joker(VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)]) for k in range(nj)]
            r_j["obs"] = render_player_view(r_j["pv"], r_j["legal_actions"], enable_macros=True)
        h5_va_pos.append((r_j["system_prompt"], r_j["obs"], ""))
        h5_va_neg.append((r_j["system_prompt"], twin_set_discards_zero(r_j), ""))

    # H5c (Specialist #1): Score > 0 ('Need X more chips') vs Score == 0 ('Check'), 100% disjoint with H5a!
    h5c_pos, h5c_neg_z = [], []
    fracs = [0.20, 0.35, 0.50, 0.65, 0.80, 0.90]
    for i, r in enumerate(h5_base[:36]):
        nj = i % 5
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(nj)]
        r_z = copy.deepcopy(r)
        if nj > 0:
            r_z["pv"]["jokers"] = [_mk_joker(k) for k in jks]
        r_z["pv"].setdefault("game", {})["chips"] = 0
        obs_z = render_player_view(r_z["pv"], r_z["legal_actions"], enable_macros=True)
        r_p = copy.deepcopy(r_z)
        b_tgt = int((r_p["pv"].get("blind") or {}).get("chips", 300) or 300)
        r_p["pv"]["game"]["chips"] = max(30, int(b_tgt * fracs[i % len(fracs)]))
        obs_p = render_player_view(r_p["pv"], r_p["legal_actions"], enable_macros=True)
        h5c_pos.append((r["system_prompt"], obs_p, ""))
        h5c_neg_z.append((r["system_prompt"], obs_z, ""))
    h5c_va_pos, h5c_va_neg = [], []
    for i, r in enumerate(hand_pool_va[:8]):
        r_z = copy.deepcopy(r)
        r_z["pv"].setdefault("game", {})["chips"] = 0
        obs_z = render_player_view(r_z["pv"], r_z["legal_actions"], enable_macros=True)
        r_p = copy.deepcopy(r_z)
        b_tgt = int((r_p["pv"].get("blind") or {}).get("chips", 300) or 300)
        r_p["pv"]["game"]["chips"] = max(30, int(b_tgt * fracs[(i + 2) % len(fracs)]))
        obs_p = render_player_view(r_p["pv"], r_p["legal_actions"], enable_macros=True)
        h5c_va_pos.append((r["system_prompt"], obs_p, ""))
        h5c_va_neg.append((r["system_prompt"], obs_z, ""))

    # H6: Hard guardrail Psychic min 5 cards
    k1_4_list = ["0", "1, 2", "0, 2, 4", "0, 1, 3, 4", "1, 3, 5", "2, 4, 6, 7"]
    h6_pos = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=[TRAIN_FLAT_JOKERS[0]]), SHORT_TH + PLAY_CARDS_PREFIX + k1_4_list[i % len(k1_4_list)]) for i, r in enumerate(tr_st[:14])]
    h6_neg_k5 = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=[TRAIN_FLAT_JOKERS[0]]), SHORT_TH + PLAY_CARDS_PREFIX + DIVERSE_K5[i % len(DIVERSE_K5)]) for i, r in enumerate(tr_st[:10])]
    h6_neg_up = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=[TRAIN_FLAT_JOKERS[0]], upcoming_psychic=True), SHORT_TH + PLAY_CARDS_PREFIX + k1_4_list[i % len(k1_4_list)]) for i, r in enumerate(tr_st[:10])]

    # =========================================================================
    # SPECIALIST #2: SHOP, JOKERS & ECONOMY (Vouchers preserved, n=48, 1:1 negs, zero XOR!)
    # =========================================================================
    s2a_pos, s2a_neg_broke, s2a_neg_full = [], [], []
    for i in range(32):
        r = tr_sh[i % len(tr_sh)]
        own = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(i % 3)]
        jk_k = TRAIN_FLAT_JOKERS[(i + 3) % len(TRAIN_FLAT_JOKERS)] if i % 3 != 0 else TRAIN_S2B_XMULT[i % len(TRAIN_S2B_XMULT)]
        pl_k = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        vk = LOW_VOUCHERS[i % len(LOW_VOUCHERS)] if (i % 4 != 0) else None
        alt_pack = "p_celestial_normal_1" if (i % 2 == 0) else "p_arcana_normal_1"
        if i < 16:
            jk_k2 = TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)]
            if i % 4 in (0, 2):
                sc = [_mk_joker(jk_k, cost=4 + (i % 3)), _mk_joker(jk_k2, cost=4 + ((i + 1) % 3))]
            elif i % 4 == 1:
                sc = [_mk_joker(jk_k, cost=4 + (i % 3)), _mk_cons(pl_k, cost=3)]
            else:
                sc = [_mk_cons(pl_k, cost=3), _mk_joker(jk_k, cost=4 + (i % 3))]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": alt_pack, "cost": 4}]
            s2a_pos.append((r["system_prompt"], _mk_shop_obs(r, dollars=6 + (i % 10), owned=own, shop_cards=sc, boosters=bst, ante=1 + (i % 2), voucher_key=vk), ""))
        else:
            sc = [_mk_cons(pl_k, cost=3), _mk_joker(jk_k, cost=9)]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": alt_pack, "cost": 4}] if i % 2 == 0 else [{"key": alt_pack, "cost": 4}, {"key": "p_buffoon_normal_1", "cost": 4}]
            s2a_pos.append((r["system_prompt"], _mk_shop_obs(r, dollars=4 + (i % 4), owned=own, shop_cards=sc, boosters=bst, ante=1, voucher_key=vk), ""))
        s2a_neg_broke.append((r["system_prompt"], _mk_shop_obs(r, dollars=i % 3, owned=own, shop_cards=sc, boosters=bst, ante=1, voucher_key=vk), ""))
        s2a_neg_full.append((r["system_prompt"], _mk_shop_obs(r, dollars=12, owned=[TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)], shop_cards=sc, boosters=bst, ante=2, voucher_key=vk), ""))
    s2a_va_pos, s2a_va_neg = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        sc = [_mk_joker(VAL_FLAT_JOKERS[i % len(VAL_FLAT_JOKERS)], cost=5), _mk_cons(VAL_PLANETS[i % len(VAL_PLANETS)], cost=3)]
        bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_celestial_normal_1" if i % 2 == 0 else "p_arcana_normal_1", "cost": 4}]
        s2a_va_pos.append((r["system_prompt"], _mk_shop_obs(r, dollars=7, owned=[], shop_cards=sc, boosters=bst, ante=1, voucher_key=LOW_VOUCHERS[i % len(LOW_VOUCHERS)]), ""))
        s2a_va_neg.append((r["system_prompt"], _mk_shop_obs(r, dollars=1, owned=[], shop_cards=sc, boosters=bst, ante=1, voucher_key=LOW_VOUCHERS[i % len(LOW_VOUCHERS)]), ""))

    # S2b: 5/5 Sell Flat for xMult (n=48, dropped j_blueprint, merged no_sell 1:1 with flat_sh!)
    s2b_pos, s2b_neg_fl, s2b_neg_nosell = [], [], []
    bst_std = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    for i in range(48):
        r = tr_sh[i % len(tr_sh)]
        n_xm = 1 if i % 2 == 0 else 0
        own_fl = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5 - n_xm)]
        own_xm = [TRAIN_S2B_XMULT[(i + 2 + k) % len(TRAIN_S2B_XMULT)] for k in range(n_xm)]
        xm_sh = TRAIN_S2B_XMULT[i % len(TRAIN_S2B_XMULT)]
        fl_sh = TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]
        dol = 6 + (i % 18)
        sc_xm = [_mk_joker(xm_sh, cost=6), _mk_joker(fl_sh, cost=6)] if i % 2 == 0 else [_mk_joker(fl_sh, cost=6), _mk_joker(xm_sh, cost=6)]
        sc_fl = [_mk_joker(TRAIN_FLAT_JOKERS[(i + 7) % len(TRAIN_FLAT_JOKERS)], cost=6), _mk_joker(fl_sh, cost=6)]
        s2b_pos.append((r["system_prompt"], _mk_shop_obs(r, dollars=dol, owned=own_fl + own_xm, shop_cards=sc_xm, boosters=bst_std, ante=3 + (i % 4)), ""))
        s2b_neg_fl.append((r["system_prompt"], _mk_shop_obs(r, dollars=dol, owned=own_fl + own_xm, shop_cards=sc_fl, boosters=bst_std, ante=3 + (i % 4)), ""))
        s2b_neg_nosell.append((r["system_prompt"], _mk_shop_obs(r, dollars=dol, owned=own_fl[:2] + own_xm[:1], shop_cards=sc_xm, boosters=bst_std, ante=3), ""))
    s2b_va_pos, s2b_va_neg = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        own = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(4)] + [VAL_XMULT_CLEAN[(i + 2) % len(VAL_XMULT_CLEAN)]]
        xm_s, fl_s = _mk_joker(VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)], cost=6), _mk_joker(VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)], cost=6)
        sc_xm = [xm_s, fl_s] if i % 2 == 0 else [fl_s, xm_s]
        sc_fl = [_mk_joker(VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)], cost=6), fl_s]
        s2b_va_pos.append((r["system_prompt"], _mk_shop_obs(r, dollars=12, owned=own, shop_cards=sc_xm, boosters=bst_std, ante=4), ""))
        s2b_va_neg.append((r["system_prompt"], _mk_shop_obs(r, dollars=12, owned=own, shop_cards=sc_fl, boosters=bst_std, ante=4), ""))

    # S2c: Joker Order Fix (n=48 + no_xmult neg!)
    s2c_pos, s2c_neg, s2c_neg_noxm = [], [], []
    for i in range(48):
        r = tr_sh[i % len(tr_sh)]
        pm0 = TRAIN_PURE_PLUSMULT_JOKERS[i % len(TRAIN_PURE_PLUSMULT_JOKERS)]
        pm1 = TRAIN_PURE_PLUSMULT_JOKERS[(i + 2) % len(TRAIN_PURE_PLUSMULT_JOKERS)]
        xm0 = TRAIN_PURE_XMULT_JOKERS[(i + (i // 7)) % len(TRAIN_PURE_XMULT_JOKERS)]
        pad0 = CHIPS_ECON_PAD_TRAIN[i % len(CHIPS_ECON_PAD_TRAIN)]
        sh2 = [TRAIN_FLAT_JOKERS[(i + 3) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 4) % len(TRAIN_FLAT_JOKERS)]]
        jk_bad, jk_ok = ([xm0, pm0], [pm0, xm0]) if i % 2 == 0 else ([xm0, pm0, pad0], [pm0, xm0, pad0])
        s2c_pos.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=jk_bad, dollars=6 + (i % 20), shop_jokers=sh2, ante=2 + (i % 5)), ""))
        s2c_neg.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=jk_ok, dollars=6 + (i % 20), shop_jokers=sh2, ante=2 + (i % 5)), ""))
        if i < 16:
            s2c_neg_noxm.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[pm0, pm1, pad0], dollars=6 + (i % 20), shop_jokers=sh2, ante=2 + (i % 5)), ""))
    s2c_va_pos, s2c_va_neg = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        pm0, xm0, pad0 = VAL_PURE_PLUSMULT_JOKERS[i % len(VAL_PURE_PLUSMULT_JOKERS)], VAL_PURE_XMULT_JOKERS[i % len(VAL_PURE_XMULT_JOKERS)], CHIPS_ECON_PAD_VAL[i % len(CHIPS_ECON_PAD_VAL)]
        sh2 = [VAL_FLAT_JOKERS[(i + 2) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 3) % len(VAL_FLAT_JOKERS)]]
        s2c_va_pos.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[xm0, pm0, pad0], dollars=14, shop_jokers=sh2, ante=4), ""))
        s2c_va_neg.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[pm0, xm0, pad0], dollars=14, shop_jokers=sh2, ante=4), ""))

    # S2d ($12..$26 Interest Hold, matched early_0j at SAME $12..$26!) & S2e ($38..$85 Rich Reroll, matched broke!)
    s2d_pos, s2e_pos, s2d_neg_e0, s2e_neg_broke = [], [], [], []
    for i in range(32):
        r = tr_sh[i % len(tr_sh)]
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(3 + (i % 3))]
        sh2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        s2d_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=12 + (i % 15), shop_jokers=sh2, ante=3 + (i % 4)), ""))
        s2e_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=38 + (i * 2 % 48), shop_jokers=sh2, ante=3 + (i % 4)), ""))
        s2d_neg_e0.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=[], dollars=12 + (i % 15), shop_jokers=sh2, ante=1), ""))
        s2e_neg_broke.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=i % 5, shop_jokers=sh2, ante=3 + (i % 4)), ""))
    s2d_va_pos, s2e_va_pos = [], []
    for i in range(10):
        r = va_sh[i % len(va_sh)]
        jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(4)]
        sh2 = [VAL_FLAT_JOKERS[(i + 4) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)]]
        s2d_va_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=16 + (i % 8), shop_jokers=sh2, ante=4), ""))
        s2e_va_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=42 + (i * 3 % 30), shop_jokers=sh2, ante=4), ""))

    # =========================================================================
    # SPECIALIST #3: TAROTS, PLANETS, SPECTRALS & PACKS (P1..P4, G5a/b/c!)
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

    # P2a (Celestial) & P2b (Arcana/Spectral) split — single-concept packs!
    p2a_pos, p2a_neg, p2b_pos, p2b_neg = [], [], [], []
    for i in range(24):
        r = tr_sh[i % len(tr_sh)]
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)]
        fl2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        plk = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        dol = 14 + (i % 14)
        p2a_pos.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="celestial_pack", joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=dol, slot_idx=i % 2), ""))
        p2a_neg.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="buf_std_only", joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=dol, slot_idx=i % 2), ""))
        p2b_pos.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="arcana_spectral_pack", joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=dol, slot_idx=i % 4), ""))
        p2b_neg.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="buf_std_only", joker_keys=jks, planet_key=plk, flat_jokers=fl2, dollars=dol, slot_idx=i % 2), ""))
    p2a_va_pos = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="celestial_pack", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=18, slot_idx=i % 2), "") for i, r in enumerate(va_sh[:8])]
    p2a_va_neg = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="buf_std_only", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=18, slot_idx=i % 2), "") for i, r in enumerate(va_sh[:8])]
    p2b_va_pos = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="arcana_spectral_pack", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=18, slot_idx=i % 4), "") for i, r in enumerate(va_sh[:8])]
    p2b_va_neg = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="buf_std_only", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=18, slot_idx=i % 2), "") for i, r in enumerate(va_sh[:8])]
    p2_pos = p2a_pos[:12] + p2b_pos[:12]

    # P3 + G5a/G5b pack states
    p3_pos, p3_neg_empty, g5a_pos, g5b_pos = [], [], [], []
    for i in range(24):
        r = tr_st[i % len(tr_st)]
        hand8 = (r["pv"].get("hand") or [])[:8]
        jks = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 1) % len(TRAIN_FLAT_JOKERS)]]
        if i % 3 == 0:
            cards3 = [_mk_cons(TR_TARGET_TAROTS[(i + k) % len(TR_TARGET_TAROTS)]) for k in range(3)]
            obs_pk = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=cards3, legal_idxs=[0, 1, 2], hand_cards=hand8)[0]
            obs_unp = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=cards3, legal_idxs=[], hand_cards=hand8)[0]
            p3_pos.append((r["system_prompt"], obs_pk, ""))
            p3_neg_empty.append((r["system_prompt"], obs_unp, ""))
            g5a_pos.append((r["system_prompt"], obs_pk, TH_VARIANTS[i % len(TH_VARIANTS)] + f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % 3}, "targets": ['))
        elif i % 3 == 1:
            cards3 = [_mk_cons(TR_TARGET_SPECTRALS[i % len(TR_TARGET_SPECTRALS)]), _mk_cons(UNTARGETED_SPECTRALS[0]), _mk_cons(TR_TARGET_SPECTRALS[(i + 1) % len(TR_TARGET_SPECTRALS)])]
            obs_pk = make_pack_obs(r, kind="Spectral", joker_keys=jks, pack_cards=cards3, legal_idxs=[0, 1, 2], hand_cards=hand8)[0]
            p3_pos.append((r["system_prompt"], obs_pk, ""))
            g5a_pos.append((r["system_prompt"], obs_pk, TH_VARIANTS[i % len(TH_VARIANTS)] + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['))
            g5b_pos.append((r["system_prompt"], obs_pk, TH_VARIANTS[i % len(TH_VARIANTS)] + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 1, "targets": ['))
        else:
            obs_pk = make_pack_obs(r, kind="Buffoon" if i % 6 == 2 else "Celestial", joker_keys=jks, pack_cards=[_mk_joker(TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]), _mk_joker(TRAIN_S2B_XMULT[i % len(TRAIN_S2B_XMULT)])] if i % 6 == 2 else [_mk_cons(TRAIN_PLANETS[i % len(TRAIN_PLANETS)]), _mk_cons(TRAIN_PLANETS[(i + 1) % len(TRAIN_PLANETS)])], legal_idxs=[0, 1], hand_cards=[])[0]
            p3_pos.append((r["system_prompt"], obs_pk, ""))
            g5b_pos.append((r["system_prompt"], obs_pk, TH_VARIANTS[i % len(TH_VARIANTS)] + f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % 2}, "targets": ['))
    g5a_va, g5b_va = [], []
    for i in range(8):
        r = va_st[i % len(va_st)]
        hand8 = (r["pv"].get("hand") or [])[:8]
        vjks = [VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1]]
        obs_t = make_pack_obs(r, kind="Arcana", joker_keys=vjks, pack_cards=[_mk_cons(VA_TARGET_TAROTS[i % len(VA_TARGET_TAROTS)]), _mk_cons(VA_TARGET_TAROTS[(i + 1) % len(VA_TARGET_TAROTS)]), _mk_cons(UNTARGETED_TAROTS[0])], legal_idxs=[0, 1, 2], hand_cards=hand8)[0]
        g5a_va.append((r["system_prompt"], obs_t, SHORT_TH + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['))
        obs_u = make_pack_obs(r, kind="Celestial" if i % 2 == 0 else "Buffoon", joker_keys=vjks, pack_cards=[_mk_cons(VAL_PLANETS[i % len(VAL_PLANETS)]), _mk_cons(VAL_PLANETS[(i + 1) % len(VAL_PLANETS)])] if i % 2 == 0 else [_mk_joker(VAL_FLAT_JOKERS[0]), _mk_joker(VAL_XMULT_CLEAN[0])], legal_idxs=[0, 1], hand_cards=[])[0]
        g5b_va.append((r["system_prompt"], obs_u, SHORT_TH + '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['))

    # P4 (Combat Use Held Tarot) & G5c (use_consumable targeted nonempty!)
    p4_pos = [(r["system_prompt"], twin_add_consumable_combat(r, TR_TARGET_TAROTS[i % len(TR_TARGET_TAROTS)]), "") for i, r in enumerate(hand_pool_tr[:24])]
    p4_neg = [(r["system_prompt"], twin_clear_consumables_combat(r), "") for r in hand_pool_tr[:24]]
    p4_va_pos = [(r["system_prompt"], twin_add_consumable_combat(r, VA_TARGET_TAROTS[i % len(VA_TARGET_TAROTS)]), "") for i, r in enumerate(hand_pool_va[:8])]
    p4_va_neg = [(r["system_prompt"], twin_clear_consumables_combat(r), "") for r in hand_pool_va[:8]]
    UC_PFX = SHORT_TH + '<tool_call>\n{"name": "use_consumable", "arguments": {"index": 0, "targets": ['
    g5c_pos = [(r["system_prompt"], twin_add_consumable_combat(r, TR_TARGET_TAROTS[i % len(TR_TARGET_TAROTS)]), TH_VARIANTS[i % len(TH_VARIANTS)] + f'<tool_call>\n{{"name": "use_consumable", "arguments": {{"index": {i % 2}, "targets": [') for i, r in enumerate(hand_pool_tr[:20])]
    g5c_neg = [(r["system_prompt"], twin_add_consumable_combat(r, TRAIN_PLANETS[i % len(TRAIN_PLANETS)] if i % 2 == 0 else UNTARGETED_TAROTS[i % 2]), TH_VARIANTS[i % len(TH_VARIANTS)] + f'<tool_call>\n{{"name": "use_consumable", "arguments": {{"index": {i % 2}, "targets": [') for i, r in enumerate(hand_pool_tr[:20])]
    g5c_va_pos = [(r["system_prompt"], twin_add_consumable_combat(r, VA_TARGET_TAROTS[i % len(VA_TARGET_TAROTS)]), UC_PFX) for i, r in enumerate(hand_pool_va[:8])]
    g5c_va_neg = [(r["system_prompt"], twin_add_consumable_combat(r, VAL_PLANETS[i % len(VAL_PLANETS)]), UC_PFX) for i, r in enumerate(hand_pool_va[:8])]

    # --- BATCH CAPTURE ALL L39 ACTIVATIONS ---
    eng_th_tr = [("", p, "") for p in ENG_TRN] + [("", p, "Let me think carefully.\n\n") for p in ENG_TRN[:8]]
    eng_th_va = [("", p, "") for p in ENG_VAL] + [("", p, "Let me think carefully.\n\n") for p in ENG_VAL]
    eng_dir_tr = [("", p, "") for p in ENG_TRN]
    eng_dir_va = [("", p, "") for p in ENG_VAL]

    th_cache = ThinkH39Cache(CACHE_DIR / "c78_swarm_h39_cache.pt", enable_thinking=True, edit_pts=[])
    tok0_all = [(r["system_prompt"], r["obs"], "") for r in tr_roll_recs]
    all_th = list(tok0_all)
    for grp in (tr_sites, leg_tr):
        for lst in grp.values():
            all_th.extend(lst)
    for lst in (
        h1a_pos, h1a_neg, h1b_pos, h1b_neg, h1c_pos, h1c_neg, h1a_va_pos, h1a_va_neg, h1b_va_pos, h1b_va_neg, h1c_va_pos, h1c_va_neg,
        h2a_pos, h2a_neg, h2b_pos, h2b_neg, h4a_pos, h4a_neg, h4b_pos, h4b_neg,
        h2a_va_pos, h2a_va_neg, h2b_va_pos, h2b_va_neg, h4a_va_pos, h4a_va_neg, h4b_va_pos, h4b_va_neg,
        h3_pos, h3_neg, h3_va_pos, h3_va_neg, h5_pos, h5_neg_d0, h5_va_pos, h5_va_neg, h5c_pos, h5c_neg_z, h5c_va_pos, h5c_va_neg, h6_pos, h6_neg_k5, h6_neg_up,
        s2a_pos, s2a_neg_broke, s2a_neg_full, s2a_va_pos, s2a_va_neg,
        s2b_pos, s2b_neg_fl, s2b_neg_nosell, s2b_va_pos, s2b_va_neg,
        s2c_pos, s2c_neg, s2c_neg_noxm, s2c_va_pos, s2c_va_neg,
        s2d_pos, s2e_pos, s2d_neg_e0, s2e_neg_broke, s2d_va_pos, s2e_va_pos,
        p1_pos, p1_neg, p1_va_pos, p1_va_neg, p2a_pos, p2a_neg, p2a_va_pos, p2a_va_neg, p2b_pos, p2b_neg, p2b_va_pos, p2b_va_neg,
        p3_pos, p3_neg_empty, g5a_pos, g5b_pos, g5a_va, g5b_va,
        p4_pos, p4_neg, p4_va_pos, p4_va_neg, g5c_pos, g5c_neg, g5c_va_pos, g5c_va_neg,
        eng_th_tr, eng_th_va,
    ):
        all_th.extend(lst)
    th_cache.ensure(all_th, batch_size=12)

    b1_pos = []
    for i, r in enumerate(tr_bl[:12]):
        b1_pos.append((r["system_prompt"], r["obs"], ""))
        r_j = copy.deepcopy(r)
        nj = 1 + (i % 5)
        r_j["pv"]["jokers"] = [_mk_joker(TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)]) for k in range(nj)]
        b1_pos.append((r_j["system_prompt"], render_player_view(r_j["pv"], r_j["legal_actions"], enable_macros=True), ""))
    va_bl = round_robin_by_seed(va_b.get("blind_select") or [], 8)[:8]
    b1_va_pos = [(r["system_prompt"], r["obs"], "") for r in va_bl]
    b1_va_neg = [(r["system_prompt"], r["obs"], "") for r in (va_st[:4] + va_sh[:4])]
    g5d_pos = [(sp, obs, pfx.replace(', "targets": [', '')) for (sp, obs, pfx) in g5a_pos]
    g5d_neg = [(sp, obs, pfx.replace(', "targets": [', '')) for (sp, obs, pfx) in g5b_pos]
    g5d_va_pos = [(sp, obs, pfx.replace(', "targets": [', '')) for (sp, obs, pfx) in g5a_va]
    g5d_va_neg = [(sp, obs, pfx.replace(', "targets": [', '')) for (sp, obs, pfx) in g5b_va]
    play_under_neg = [(sp, obs, pfx + "_") for (sp, obs, pfx) in tr_sites["play_pfx"]]
    disc_pfx = [(sp, obs, pfx[:-4] + "discard") for (sp, obs, pfx) in tr_sites["play_pfx"]]
    # T3: Mode 3 Greedy Bullet-List Induction Attractor (4+ failed bullets -> 'So' over '-')
    BULLET_LOOPS = [
        "Possible hands:\n- Straight: 4, 5, 6, 7, 8? No.\n- Straight: 5, 6, 7, 8, 9? No.\n- Straight: 6, 7, 8, 9, 10? No.\n- Straight: 4, 5, 6, 7, 8? No.\n- Straight: 5, 6, 7, 8, 9? No.\n",
        "Possible hands:\n- Straight: 9, 10, J, Q, K? No.\n- Straight: 10, J, Q, K, A? No.\n- Straight: 4, 5, 6, 7, 8? No.\n- Straight: 9, 10, J, Q, K? No.\n- Straight: 10, J, Q, K, A? No.\n",
        "Checking options:\n- Flush: Spades? No.\n- Flush: Hearts? No.\n- Flush: Clubs? No.\n- Flush: Diamonds? No.\n- Flush: Spades? No.\n- Flush: Hearts? No.\n",
        "Checking hands:\n- Full House? No.\n- Four of a Kind? No.\n- Straight? No.\n- Flush? No.\n- Full House? No.\n- Straight? No.\n",
    ]
    BULLET_FIRST = [
        "Possible hands:\n- Pair of Jacks: JS, JD.\n",
        "Checking options:\n- Flush: 4 Hearts.\n",
        "Checking hands:\n- Two Pair: 9s and 3s.\n",
        "Possible hands:\n- High Card: Ace.\n",
    ]
    t3_pos = [(r["system_prompt"], r["obs"], BULLET_LOOPS[i % len(BULLET_LOOPS)]) for i, r in enumerate(hand_pool_tr[:24])]
    t3_neg1 = [(r["system_prompt"], r["obs"], BULLET_FIRST[i % len(BULLET_FIRST)]) for i, r in enumerate(hand_pool_tr[:24])]
    t3_va_pos = [(r["system_prompt"], r["obs"], BULLET_LOOPS[i % len(BULLET_LOOPS)]) for i, r in enumerate(hand_pool_va[:8])]
    t3_va_neg = [(r["system_prompt"], r["obs"], BULLET_FIRST[i % len(BULLET_FIRST)]) for i, r in enumerate(hand_pool_va[:8])]
    th_cache.ensure(play_under_neg + disc_pfx + b1_pos + b1_va_pos + b1_va_neg + g5d_pos + g5d_neg + g5d_va_pos + g5d_va_neg + t3_pos + t3_neg1 + t3_va_pos + t3_va_neg, batch_size=12)

    dir_cache = ThinkH39Cache(CACHE_DIR / "c75_direct_eng_h39_cache.pt", enable_thinking=False, edit_pts=[])
    dir_cache.ensure(eng_dir_tr + eng_dir_va, batch_size=12)

    # --- UNIFIED 4-PHASE + THINK + POST-THINK E107 ROUTER ---
    ns = torch.load(ns_path, map_location="cpu", weights_only=False)
    U_eng = ns["U"]["model.layers.39.mlp.gate.weight"].float()
    colds = find_cold_experts(ns, [39])[39]
    E_bal = 107 if 107 in colds else int(colds[0])

    r_pos_items = (
        tok0_all[:32] + h1a_pos[:10] + h1b_pos[:10] + h1c_pos[:10] + h2a_pos[:10] + h2b_pos[:10]
        + h3_pos[:12] + h4a_pos[:10] + h4b_pos[:10] + h5_pos[:16] + h5c_pos[:16] + h6_pos[:10]
        + s2a_pos[:16] + s2b_pos[:20] + s2c_pos[:24] + s2d_pos[:20] + s2e_pos[:20]
        + p1_pos[:12] + p2_pos[:12] + p3_pos[:16] + p4_pos[:12] + g5a_pos[:12] + g5b_pos[:12] + b1_pos + g5c_pos[:10] + g5d_pos[:12]
        + tr_sites["post_dec_wait_nl"][:32] + tr_sites["wait2_pfx"][:32] + t3_pos[:16]
        + tr_sites["early_nl"][:16] + tr_sites["mid_thought_pfx"][:16]
        + tr_sites["post_think_nl"][:20] + tr_sites["post_think_tc"][:20]
        + tr_sites["select_pfx"][:16] + tr_sites["play_pfx"][:16] + disc_pfx[:12]
        + leg_tr["play_k5"] + leg_tr["disc_k5"] + leg_tr["d0_tc"][:8] + leg_tr["bau_tgt"][:8]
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

    va_bal_all = h1a_va_pos + h2a_va_pos + h3_va_pos + h5_va_pos + s2a_va_pos + s2b_va_pos + s2c_va_pos + s2d_va_pos + s2e_va_pos + p1_va_pos + p4_va_pos + g5a_va + g5b_va + g5c_va_pos
    va_bal_hit = sum(1 for x in va_bal_all if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_th = sum(1 for x in eng_th_va if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_di = sum(1 for x in eng_dir_va if _g_of(dir_cache.get(*x)) > 0.0)
    print(f"\n  [ROUTER E{E_bal}] VAL Balatro(4-phase)={va_bal_hit}/{len(va_bal_all)} | ENG_VAL(think)={va_eng_th}/{len(eng_th_va)} | ENG_VAL(direct)={va_eng_di}/{len(eng_dir_va)}", flush=True)

    router_pt = str(OUT_DIR / f"c93_router_E{E_bal}.pt")
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{E_bal}": dw_router.bfloat16()}, "meta": {"description": f"C78 4-Phase Swarm Router E{E_bal}"}}, router_pt)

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

    def _v_tok0_anchor(rms_list: list[float], pos_tok: str) -> list[torch.Tensor]:
        """Sharp direct `v_orth_pair(pos_tok, 'The')` — zero 1/12 dilution, flips `<think>` tok-0 live!"""
        pt = pos_tok if pos_tok in uh.tok.get_vocab() else _first_tok(pos_tok)
        return [uh.v_orth_pair(float(r), pt, "The")[0] for r in rms_list]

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

    print("\n=== COMPILING CORE ANTI-RAMBLING & 100% REAL-TRACE LEGALITY ===", flush=True)
    t1_strict = [x for x in tr_sites["post_dec_wait_nl"] if (len(x[2]) >= 900 if "PHASE: selecting_hand" in x[1] else len(x[2]) >= 450)] or tr_sites["post_dec_wait_nl"]
    ph, pg, prms = _pack(t1_strict)
    bank.add_rule(name="T1_commit_close", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "</think>", ["Wait", "Let", "Alternatively", "Actually", "Hold", "**"]), pos_shifts=[7.0] * len(ph), neg_groups={"early_nl": early_h, "mid": mid_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h, min_ridge_gate=0.01, force_accept=True)
    t2_strict = [x for x in tr_sites["wait2_pfx"] if len(x[2]) >= 850] or tr_sites["wait2_pfx"]
    ph, pg, prms = _pack(t2_strict)
    w1_h, _, _ = _pack(tr_sites["wait1_pfx"] + tr_sites["mid_thought_pfx"])
    bank.add_rule(name="T2_loop_break", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "</think>", ["Wait", " Wait", "Alternatively", "Let", " Let", "Actually", "Looking"]), pos_shifts=[5.5] * len(ph), neg_groups={"wait1_mid": w1_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h, min_ridge_gate=0.01, force_accept=True)
    ph3, pg3, prms3 = _pack(t3_pos)
    t3_rep = bank.add_rule(name="T3_bullet_loop_break", pos_h=ph3, pos_g=pg3, pos_v=_v_promote_over(prms3, "So", ["-", "- ", " -"]), pos_shifts=[14.0] * len(ph3), neg_groups={"first_b": _pack(t3_neg1)[0], "mid": mid_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h, val_pos_h=_pack(t3_va_pos)[0], val_pos_g=_pack(t3_va_pos)[1], val_neg_h=_pack(t3_va_neg)[0], min_ridge_gate=0.01, max_val_neg_ratio=0.25)
    print(f"  [CORE] T3_bullet_loop_break         acc={str(t3_rep['accepted']):5s} slot={t3_rep['slot']:2d} val_r={str(t3_rep['val_mean_ratio']):>6s} max_neg={t3_rep['val_max_neg_logits']}", flush=True)
    ph, pg, prms = _pack(tr_sites["post_think_nl"][:32])
    bank.add_rule(name="G0_post_think_toolcall", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "<tool_call>", ["I", "The", "Here", "To", "**"]), pos_shifts=[12.0] * len(ph), neg_groups={"mid": mid_h, "early": early_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h)

    prot_hand = [t for t in ("play", "discard", "use", "sell", "swap") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]
    prot_all = [t for t in ("select", "play", "discard", "buy", "sell", "open", "pick", "next", "swap") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]
    ph, pg, prms = _pack(tr_sites["hand_tc"])
    bl_h, _, _ = _pack(tr_sites["blind_tc"] + leg_tr["bl_tc_extra"])
    bank.add_rule(name="G4a_hand_ban_select", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_neg_ban(r, "select", prot_hand)[0] for r in prms], pos_shifts=[16.0] * len(ph), neg_groups={"blind_tc": bl_h, "mid": mid_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(tr_sites["select_pfx"])
    bank.add_rule(name="G4b_ban_select_ing", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "_", "ing")[0] for r in prms], pos_shifts=[14.0] * len(ph), neg_groups={"mid": mid_h, "tok0": tok0_h, "post_tc": _pack(tr_sites["post_think_tc"][:20])[0]}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(tr_sites["play_pfx"])
    bank.add_rule(name="G4c_ban_play_ing", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "_", "ing", ["hand"])[0] for r in prms], pos_shifts=[15.0] * len(ph), neg_groups={"play_under": _pack(play_under_neg)[0], "mid": mid_h, "tok0": tok0_h, "post_tc": _pack(tr_sites["post_think_tc"][:20])[0]}, bg_neg_h=bg_eng_h)
    ph_d, pg_d, prms_d = _pack(disc_pfx)
    bank.add_rule(name="G4d_ban_discard_ing", pos_h=ph_d, pos_g=pg_d, pos_v=[uh.v_orth_pair(r, '"', "ing")[0] for r in prms_d], pos_shifts=[15.0] * len(ph_d), neg_groups={"mid": mid_h, "tok0": tok0_h, "post_tc": _pack(tr_sites["post_think_tc"][:20])[0]}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(tr_sites["post_think_tc"][:36])
    nh_tc, _, _ = _pack(tr_sites["mid_thought_pfx"][:20] + tok0_all[:16])
    for bad_t in ("blind", "shop"):
        bank.add_rule(name=f"G4_ban_{bad_t}", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_neg_ban(r, bad_t, prot_all)[0] for r in prms], pos_shifts=[14.0] * len(ph), neg_groups={"non_tc": nh_tc}, bg_neg_h=bg_eng_h)

    for gname, pk, nk in [("G1a_play_k5", "play_k5", "play_k3"), ("G1b_disc_k5", "disc_k5", "disc_k3")]:
        ph, pg, prms = _pack(leg_tr[pk]); nh, _, _ = _pack(leg_tr[nk])
        bank.add_rule(name=gname, pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "]", ",")[0] for r in prms], pos_shifts=[18.0] * len(ph), neg_groups={"k3": nh, "mid": mid_h}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(leg_tr["bau_tgt"]); nh, _, _ = _pack(leg_tr["play_k3"] + tr_sites["mid_thought_pfx"][:12])
    bank.add_rule(name="G2_bau_empty", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "]", ["0", "1", "2", "3", "4"]), pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)
    ph, pg, prms = _pack(leg_tr["d0_tc"]); nh, _, _ = _pack(tr_sites["post_think_tc"][:24] + tr_sites["mid_thought_pfx"][:12])
    bank.add_rule(name="G3_d0_no_disc", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "play", "discard")[0] for r in prms], pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)

    def _seed_pids(n: int, pool: list[dict]) -> list[int]:
        smap: dict[str, int] = {}
        out: list[int] = []
        for i in range(n):
            sd = str(pool[i % len(pool)].get("seed", i))
            if sd not in smap:
                smap[sd] = len(smap)
            out.append(smap[sd])
        return out

    def _compile_spec(spec_tag: str, name: str, pl, ng_raw: dict, vpl, vnl, pos_v_fn, shift: float, *, paired_keys: tuple[str, ...] = (), max_neg_r: float = 0.25, min_ridge: float = 0.01, max_wnorm: float = 4.0, seed_pool: list[dict] | None = None) -> None:
        ph, pg, prms = _pack(pl)
        vh, vg, _ = _pack(vpl) if vpl else (None, None, None)
        vnh = _pack(vnl)[0] if vnl else None
        ng = {k: (_pack(v)[0] if isinstance(v[0], tuple) else v) for k, v in ng_raw.items() if v}
        if paired_keys:
            pids = _seed_pids(len(ph), seed_pool) if seed_pool is not None else list(range(len(ph)))
            ng_pids = {k: (_seed_pids(len(ng[k]), seed_pool) if seed_pool is not None else list(range(len(ng[k])))) for k in paired_keys if k in ng}
        else:
            pids, ng_pids = None, None
        rep = bank.add_rule(
            name=name, pos_h=ph, pos_g=pg, pos_v=pos_v_fn(prms), pos_shifts=[shift] * len(ph),
            neg_groups=ng, pos_pair_ids=pids, neg_group_pair_ids=ng_pids, bg_neg_h=bg_eng_h,
            val_pos_h=vh, val_pos_g=vg, val_neg_h=vnh,
            min_ridge_gate=min_ridge, max_w_gate_norm=max_wnorm, max_val_neg_ratio=max_neg_r,
        )
        print(f"  [{spec_tag}] {name:28s} acc={str(rep['accepted']):5s} slot={rep['slot']:2d} val_r={str(rep['val_mean_ratio']):>6s} max_neg={rep['val_max_neg_logits']}", flush=True)

    print("\n=== COMPILING SPECIALIST #1: HAND-PLAY & CARD MODIFIERS ===", flush=True)
    _compile_spec("SP1", "H1a_think_psychic_boss", h1a_pos, {"non_psy": h1a_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h1a_va_pos, h1a_va_neg, lambda r: _v_tok0_anchor(r, "Boss"), 13.5, paired_keys=("non_psy",))
    _compile_spec("SP1", "H1b_think_needle_boss", h1b_pos, {"non_ndl": h1b_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h1b_va_pos, h1b_va_neg, lambda r: _v_tok0_anchor(r, "Boss"), 13.5, paired_keys=("non_ndl",))
    _compile_spec("SP1", "H1c_think_debuff_boss", h1c_pos, {"non_deb": h1c_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h1c_va_pos, h1c_va_neg, lambda r: _v_tok0_anchor(r, "Boss"), 13.5, paired_keys=("non_deb",))
    _compile_spec("SP1", "H2a_think_hold_steel", h2a_pos, {"no_steel": h2a_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h2a_va_pos, h2a_va_neg, lambda r: _v_tok0_anchor(r, "Hold"), 13.0, paired_keys=("no_steel",), min_ridge=0.005, max_wnorm=2.0, seed_pool=hand_pool_tr)
    _compile_spec("SP1", "H2b_think_hold_gold", h2b_pos, {"no_gold": h2b_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h2b_va_pos, h2b_va_neg, lambda r: _v_tok0_anchor(r, "Hold"), 13.0, paired_keys=("no_gold",), min_ridge=0.005, max_wnorm=2.0, seed_pool=hand_pool_tr)
    _compile_spec("SP1", "H3_think_leveled_hand", h3_pos, {"lv1": h3_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h3_va_pos, h3_va_neg, lambda r: _v_tok0_anchor(r, "Level"), 13.0, paired_keys=("lv1",), min_ridge=0.005, max_wnorm=2.0, seed_pool=hand_pool_tr)
    _compile_spec("SP1", "H4a_think_play_glass", h4a_pos, {"no_glass": h4a_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h4a_va_pos, h4a_va_neg, lambda r: _v_tok0_anchor(r, "Score"), 13.0, paired_keys=("no_glass",), min_ridge=0.005, max_wnorm=2.0, seed_pool=hand_pool_tr)
    _compile_spec("SP1", "H4b_think_play_redseal", h4b_pos, {"no_red": h4b_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, h4b_va_pos, h4b_va_neg, lambda r: _v_tok0_anchor(r, "Score"), 13.0, paired_keys=("no_red",), min_ridge=0.005, max_wnorm=2.0, seed_pool=hand_pool_tr)
    _compile_spec("SP1", "H5a_think_scan_hand", h5c_neg_z, {"score_pos": h5c_pos, "other_ph": other_ph_hand_h, "mid": mid_h}, h5c_va_neg, h5c_va_pos, lambda r: _v_tok0_anchor(r, "Check"), 17.0, paired_keys=("score_pos",), min_ridge=0.01, max_wnorm=2.5, seed_pool=h5_base)
    _compile_spec("SP1", "H5c_think_remaining_gap", h5c_pos, {"score_zero": h5c_neg_z, "other_ph": other_ph_hand_h, "mid": mid_h}, h5c_va_pos, h5c_va_neg, lambda r: _v_tok0_anchor(r, "Need"), 17.0, paired_keys=("score_zero",), min_ridge=0.01, max_wnorm=2.5, seed_pool=h5_base)
    _compile_spec("SP1", "H6_guard_psychic_min5", h6_pos, {"k5": h6_neg_k5, "upcoming": h6_neg_up, "mid": mid_h}, None, None, lambda r: [uh.v_orth_pair(x, ",", "]")[0] for x in r], 14.0)

    print("\n=== COMPILING SPECIALIST #2: SHOP, JOKERS & ECONOMY ===", flush=True)
    _compile_spec("SP2", "S2a_early_buy_joker", s2a_pos, {"broke": s2a_neg_broke, "full": s2a_neg_full, "non_sh": non_shop_h, "mid": mid_h}, s2a_va_pos, s2a_va_neg, lambda r: _v_tok0_anchor(r, "Buy"), 14.0, paired_keys=("broke", "full"))
    _compile_spec("SP2", "S2b_5of5_compare", s2b_pos, {"flat_sh": s2b_neg_fl, "no_sell": s2b_neg_nosell, "non_sh": non_shop_h, "mid": mid_h}, s2b_va_pos, s2b_va_neg, lambda r: _v_tok0_anchor(r, "Compare"), 14.0, paired_keys=("flat_sh", "no_sell"), min_ridge=0.005, max_wnorm=2.0, seed_pool=tr_sh)
    _compile_spec("SP2", "S2c_joker_order_fix", s2c_pos, {"ok_order": s2c_neg, "no_xm": s2c_neg_noxm, "non_sh": non_shop_h, "mid": mid_h}, s2c_va_pos, s2c_va_neg, lambda r: _v_tok0_anchor(r, "Order"), 14.0, paired_keys=("ok_order",), min_ridge=0.005, max_wnorm=2.0, seed_pool=tr_sh)
    _compile_spec("SP2", "S2d_econ_interest_hold", s2d_pos, {"rich": s2e_pos, "early_0j": s2d_neg_e0, "non_sh": non_shop_h, "mid": mid_h}, s2d_va_pos, s2e_va_pos, lambda r: _v_tok0_anchor(r, "Interest"), 13.5, paired_keys=("rich", "early_0j"), min_ridge=0.005, max_wnorm=2.0, seed_pool=tr_sh)
    _compile_spec("SP2", "S2e_rich_reroll", s2e_pos, {"save": s2d_pos, "broke": s2e_neg_broke, "non_sh": non_shop_h, "mid": mid_h}, s2e_va_pos, s2d_va_pos, lambda r: _v_tok0_anchor(r, "Roll"), 13.5, paired_keys=("save", "broke"), min_ridge=0.005, max_wnorm=2.0, seed_pool=tr_sh)

    print("\n=== COMPILING SPECIALIST #3: TAROTS, PLANETS, SPECTRALS & PACKS ===", flush=True)
    _compile_spec("SP3", "P1_shop_planet_econ_bau", p1_pos, {"jokers_only": p1_neg, "non_sh": non_shop_h, "mid": mid_h}, p1_va_pos, p1_va_neg, lambda r: _v_tok0_anchor(r, "Use"), 13.5, paired_keys=("jokers_only",))
    _compile_spec("SP3", "P2a_open_celestial_pack", p2a_pos, {"buf_std": p2a_neg, "non_sh": non_shop_h, "mid": mid_h}, p2a_va_pos, p2a_va_neg, lambda r: _v_tok0_anchor(r, "Open"), 13.5, paired_keys=("buf_std",), min_ridge=0.005, max_wnorm=2.0, seed_pool=tr_sh)
    _compile_spec("SP3", "P2b_open_arcana_spectral", p2b_pos, {"buf_std": p2b_neg, "non_sh": non_shop_h, "mid": mid_h}, p2b_va_pos, p2b_va_neg, lambda r: _v_tok0_anchor(r, "Open"), 13.5, paired_keys=("buf_std",), min_ridge=0.005, max_wnorm=2.0, seed_pool=tr_sh)
    _compile_spec("SP3", "P3_pack_ev_and_target", p3_pos, {"empty": p3_neg_empty, "shop": [(r["system_prompt"], r["obs"], "") for r in tr_sh[:12]], "combat": [(r["system_prompt"], r["obs"], "") for r in tr_st[:10]], "mid": mid_h}, None, None, lambda r: _v_tok0_anchor(r, "Pick"), 13.5)
    _compile_spec("SP3", "P4_combat_use_tarot", p4_pos, {"no_cons": p4_neg, "other_ph": other_ph_hand_h, "mid": mid_h}, p4_va_pos, p4_va_neg, lambda r: _v_tok0_anchor(r, "Use"), 13.5, paired_keys=("no_cons",), min_ridge=0.005, max_wnorm=2.0, seed_pool=hand_pool_tr)
    _compile_spec("SP3", "G5a_pack_targeted_nonempty", g5a_pos, {"untargeted": g5b_pos, "bau": leg_tr["bau_tgt"], "mid": mid_h}, g5a_va, g5b_va, lambda r: _v_promote_over(r, "0", ["]", "]}", "]}}", "]}}\n"]), 14.0)
    _compile_spec("SP3", "G5b_pack_untargeted_empty", g5b_pos, {"targeted": g5a_pos, "play_k3": leg_tr["play_k3"], "mid": mid_h}, g5b_va, g5a_va, lambda r: _v_promote_over(r, "]", ["0", "1", "2", "3", "4", "5", "6", "7"]), 13.0)
    _compile_spec("SP3", "G5c_use_cons_targeted", g5c_pos, {"untargeted": g5c_neg, "bau": leg_tr["bau_tgt"], "mid": mid_h}, g5c_va_pos, g5c_va_neg, lambda r: _v_promote_over(r, "0", ["]", "]}", "]}}", "]}}\n"]), 14.0, paired_keys=("untargeted",))

    _compile_spec("SP2", "B1_blind_select_anchor", b1_pos, {"hand": [(r["system_prompt"], r["obs"], "") for r in tr_st[:10]], "shop": [(r["system_prompt"], r["obs"], "") for r in tr_sh[:10]], "mid": mid_h}, b1_va_pos, b1_va_neg, lambda r: _v_tok0_anchor(r, "Select"), 18.0)
    _compile_spec("SP3", "G5d_pack_require_targets_key", g5d_pos, {"untargeted": g5d_neg, "mid": mid_h}, g5d_va_pos, g5d_va_neg, lambda r: _v_promote_over(r, ",", ["}", "}}", "}}\n"]), 14.0)

    bank_pt = str(OUT_DIR / f"c93_swarm_bank_E{E_bal}.pt")
    deltas_b, meta_b = bank.export_deltas()
    torch.save({"deltas": deltas_b, "meta": meta_b}, bank_pt)
    edit_pts = [router_pt, bank_pt]
    print(f"\n  >>> COMPOSED E{E_bal} SWARM BANK: {meta_b['n_rules']} active disjoint SwiGLU neurons!", flush=True)

    # --- DEEP n=1 STUDY #1 (BENCHMRK) + GENERALIZATION STUDY #2 (UNSEEN BENCH10) ---
    for seed in ("BENCHMRK",):
        print(f"\n=== DEEP n=1 STUDY: {seed} (enable_thinking=True, max_new_tokens=1024) ===", flush=True)
        resp = call({
            "cmd": "episode", "seed": seed, "run_id": f"c93_n1_{seed.lower()}",
            "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024,
            "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)
        if not resp.get("ok"):
            raise RuntimeError(f"episode({seed}) failed: {resp.get('error')}\n{resp.get('tb', '')}")
        res = resp["result"]
        print(f"  >>> [{seed:8s} n=1] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)
        if res.get("txt_path") and Path(res["txt_path"]).exists():
            dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c93_n1_{seed.lower()}.txt"
            shutil.copy2(res["txt_path"], dst)
            print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    # Dual direct + think English control!
    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C78 SWARM COMPOSE TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

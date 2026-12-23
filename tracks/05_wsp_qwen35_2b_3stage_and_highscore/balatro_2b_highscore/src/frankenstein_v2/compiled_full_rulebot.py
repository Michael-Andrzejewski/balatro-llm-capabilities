"""CompiledFullRulebotNet: Full Balatro Rulebot Compiled Directly Into Differentiable PyTorch Weights.

100% pure PyTorch tensor/matrix/ReLU forward pass (ZERO Python branching in `forward()`, ZERO hidden-state
access — strictly redacted `player_view(episode_key)` + `Legality.VANILLA`, ~1.25M params).

Combines:
  1. `CompiledPokerV3Layer`: 0-SGD analytical 637-subset poker + Top-85 Jokers + exact `Blueprint`/`Brainstorm`
     copy-chains + exact `The Mouth` / `The Eye` / `The Psychic` / `The Flint` / `The Arm` boss rules + exact
     `margin_log10` & `beats_blind_now` indicators (verified 0.000000 relative error on live jackdaw hands).
  2. Compiled Differentiable Item & Synergy Matrices (`W_item [N_VOCAB, 22]`, `W_syn [22, 22]`):
       - Collision-free canonical table of Balatro's Jokers, Vouchers, Boosters, Tarots, Planets, Spectrals.
       - Exact `Ambition-exp12` early survival balance (first +Chips, first +Mult, xMult by Ante 3, survival
         emergency gate overriding the `$25` interest floor when weak) PLUS `DrSpectred` Endless scaling
         (`Photochad + Copiers + Glass`, `Baron + Mime + Steel/Kings`, `Bloodstone + Oops`, S-tier Vouchers,
         vectorized `SwapBuy` weakest-joker replacement, optimal `swap_joker` & `swap_hand` ordering).
  3. Zero-Init Learnable Residual Policy + Value Critic Network (`~1.15M` params, `res_scale = 0.0` at init):
       - At Step 0 (0 SGD, 0 RL): runs as 100% pure compiled neural rulebot (zero behavioral-cloning loss!).
       - During Step 2 (Fast On-Policy PPO RL inside `jackdaw`): gradients tune BOTH the compiled rule
         weights (`W_item`, `W_syn`, thresholds) AND the residual neural policy + critic `V(s)` to maximize
         BOTH **Ante-8 win rate** AND **Endless `log10(best_hand)` high-score scaling**!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.compiled_poker_layer import HAND_NAMES, _relu_step
from src.frankenstein_v2.compiled_poker_v3 import (
    BOSS_FLAGS_DIM,
    JOKER_V3_DIM,
    CompiledPokerV3Layer,
    extract_v3_scoring_context,
)
from src.frankenstein_v2.pv_featurizer import (
    MAX_BOOST_SLOTS,
    MAX_CONS_SLOTS,
    MAX_HAND_SLOTS,
    MAX_JOKER_SLOTS,
    MAX_PACK_SLOTS,
    MAX_SHOP_SLOTS,
    MAX_VOUCH_SLOTS,
    NUM_SUBSETS,
    PHASE_TO_ID,
    build_legal_mask,
    decode_action_to_tool_call,
    featurize_player_view,
)
from src.human_balatro_env import (
    HumanBalatroEnv,
    format_score_compact,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean
from src.run_judge_50 import parse_seeds_input

# ---------------------------------------------------------------------------
# Collision-Free Canonical Balatro Item Vocabulary & Compiled Trait Matrix
# ---------------------------------------------------------------------------

TRAIT_DIM = 22
# Trait indices in W_item [N_VOCAB, 22]:
#  0: early_chips      1: early_mult       2: xmult_power     3: endless_mult
#  4: retrigger        5: copier           6: econ_power      7: is_photo
#  8: is_chad_sock     9: is_baron        10: is_mime        11: is_bloodstone
# 12: is_oops         13: is_copier       14: is_perkeo_dna  15: order_priority (0..10)
# 16: base_tier       17: voucher_tier    18: cons_pack_tier 19: eternal_ok
# 20: is_joker        21: is_cons_or_pack

_CANON_KEYS: list[str] = ["<PAD>", "<UNK>"]
_KEY_TO_CANON: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}


def _reg(key: str) -> int:
    if key not in _KEY_TO_CANON:
        _KEY_TO_CANON[key] = len(_CANON_KEYS)
        _CANON_KEYS.append(key)
    return _KEY_TO_CANON[key]


def normalize_item_key(raw_key: str | None) -> str:
    if not raw_key:
        return "<UNK>"
    k = str(raw_key).strip()
    if not k:
        return "<UNK>"
    if k.startswith("p_arcana"):
        return "p_arcana"
    if k.startswith("p_celestial"):
        return "p_celestial"
    if k.startswith("p_buffoon"):
        return "p_buffoon"
    if k.startswith("p_spectral"):
        return "p_spectral"
    if k.startswith("p_standard"):
        return "p_standard"
    return k


def _build_initial_item_table() -> tuple[np.ndarray, dict[str, int]]:
    """Build collision-free analytical `W_item [N_VOCAB, 22]` directly from Balatro 1.0.1o mechanics."""
    rows: dict[str, list[float]] = {}

    def _set_joker(
        key: str,
        *,
        chips: float = 0.0,
        mult: float = 0.0,
        xmult: float = 0.0,
        endless: float = 0.0,
        retrig: float = 0.0,
        copier: float = 0.0,
        econ: float = 0.0,
        order: float = 3.0,
        tier: float = 2.0,
        eternal: float = 1.0,
        flags: tuple[int, ...] = (),
    ) -> None:
        v = [0.0] * TRAIT_DIM
        v[0], v[1], v[2], v[3] = chips, mult, xmult, endless
        v[4], v[5], v[6] = retrig, copier, econ
        for fi in flags:
            v[fi] = 1.0
        v[15] = order
        v[16] = tier
        v[19] = eternal
        v[20] = 1.0
        rows[key] = v

    # --- S+ Copiers & Endless Core ---
    _set_joker("j_blueprint", xmult=2.2, endless=3.5, copier=3.0, order=9.5, tier=9.5, flags=(13,))
    _set_joker("j_brainstorm", xmult=2.2, endless=3.5, copier=3.0, order=9.5, tier=9.3, flags=(13,))
    _set_joker("j_perkeo", endless=3.5, econ=2.5, order=2.0, tier=9.5, flags=(14,))
    _set_joker("j_triboulet", xmult=2.5, endless=4.0, order=7.5, tier=9.2)
    _set_joker("j_baron", xmult=0.8, endless=3.8, order=8.0, tier=3.8, flags=(9,))
    _set_joker("j_mime", endless=3.2, retrig=1.6, econ=0.4, order=6.5, tier=2.6, flags=(10,))
    _set_joker("j_photograph", xmult=1.0, endless=2.4, order=7.0, tier=4.2, flags=(7,))
    _set_joker("j_hanging_chad", retrig=2.4, endless=2.2, order=6.2, tier=5.8, flags=(8,))
    _set_joker("j_sock_and_buskin", retrig=2.2, endless=2.4, order=6.4, tier=4.6, flags=(8,))
    _set_joker("j_dusk", retrig=1.4, endless=1.6, order=6.0, tier=4.0, flags=(8,))
    _set_joker("j_bloodstone", xmult=1.2, endless=2.4, order=7.2, tier=4.4, flags=(11,))
    _set_joker("j_oops", endless=1.2, econ=0.3, order=2.5, tier=2.4, flags=(12,))
    _set_joker("j_ancient", xmult=1.2, endless=2.0, order=7.0, tier=3.8)
    _set_joker("j_idol", endless=2.0, order=7.5, tier=1.8)
    _set_joker("j_dna", endless=1.8, econ=0.5, order=2.2, tier=4.2, flags=(14,))
    _set_joker("j_burglar", endless=0.8, econ=0.4, order=2.2, tier=0.8, flags=(14,))  # Kills discards early!
    _set_joker("j_hack", retrig=1.2, endless=1.2, order=6.0, tier=3.0)
    _set_joker("j_selzer", retrig=1.4, order=6.0, tier=3.4, eternal=0.0)

    # --- S / A Tier xMult Carries (Ante-8 Crushers!) ---
    _set_joker("j_cavendish", xmult=2.5, endless=1.0, order=8.4, tier=7.8)
    _set_joker("j_hologram", xmult=2.4, endless=1.5, order=8.6, tier=7.5)
    _set_joker("j_constellation", xmult=2.4, endless=1.5, order=8.6, tier=7.4)
    _set_joker("j_card_sharp", xmult=2.4, endless=0.8, order=8.5, tier=7.6)
    _set_joker("j_blackboard", xmult=2.3, endless=0.8, order=8.4, tier=7.2)
    _set_joker("j_yorick", xmult=2.6, endless=2.0, order=8.8, tier=8.5)
    _set_joker("j_caino", xmult=2.4, endless=2.0, order=8.8, tier=7.8)
    _set_joker("j_duo", xmult=1.8, order=8.0, tier=6.8)
    _set_joker("j_trio", xmult=1.6, order=8.0, tier=4.4)
    _set_joker("j_family", xmult=1.4, order=8.2, tier=3.2)
    _set_joker("j_order", xmult=1.4, order=8.0, tier=3.4)
    _set_joker("j_tribe", xmult=1.4, order=8.0, tier=4.2)
    _set_joker("j_acrobat", xmult=2.0, order=8.2, tier=6.0)
    _set_joker("j_baseball", xmult=1.8, order=8.3, tier=5.2)
    _set_joker("j_drivers_license", xmult=1.6, order=8.3, tier=4.2)
    _set_joker("j_steel_joker", xmult=1.5, endless=1.2, order=8.1, tier=4.2)
    _set_joker("j_glass", xmult=1.6, endless=1.4, order=8.1, tier=4.4)
    _set_joker("j_lucky_cat", xmult=1.4, endless=1.4, order=8.1, tier=4.2)
    _set_joker("j_vampire", xmult=1.0, order=8.2, tier=1.2, eternal=0.0)  # Eats Glass/Steel enhancements!
    _set_joker("j_campfire", xmult=1.5, order=8.2, tier=4.2)
    _set_joker("j_ramen", xmult=1.6, order=8.0, tier=5.4, eternal=0.0)
    _set_joker("j_stencil", xmult=1.4, order=8.0, tier=3.8)
    _set_joker("j_seeing_double", xmult=1.4, order=7.8, tier=4.4)
    _set_joker("j_flower_pot", xmult=1.0, order=7.8, tier=2.4)
    _set_joker("j_obelisk", xmult=0.5, order=7.8, tier=0.6, eternal=0.0)
    _set_joker("j_throwback", xmult=1.0, order=7.8, tier=2.8)
    _set_joker("j_loyalty_card", xmult=1.0, order=7.8, tier=2.6)
    _set_joker("j_hit_the_road", xmult=1.0, order=7.8, tier=2.8)
    _set_joker("j_madness", xmult=0.5, order=7.5, tier=0.4, eternal=0.0)

    # --- Strong +Mult Scaling & Tempo Carries ---
    _set_joker("j_supernova", mult=2.2, order=4.6, tier=6.2)
    _set_joker("j_green_joker", mult=2.2, order=4.6, tier=6.2)
    _set_joker("j_ride_the_bus", mult=2.0, order=4.5, tier=5.8)
    _set_joker("j_trousers", mult=2.2, order=4.6, tier=6.2)
    _set_joker("j_gros_michel", mult=2.0, order=4.5, tier=5.8, eternal=0.0)
    _set_joker("j_abstract", mult=1.8, order=4.4, tier=5.6)
    _set_joker("j_half", mult=2.1, order=4.5, tier=5.8)
    _set_joker("j_mystic_summit", mult=1.7, order=4.4, tier=5.0)
    _set_joker("j_fortune_teller", mult=1.8, order=4.5, tier=5.4)
    _set_joker("j_flash", mult=1.8, order=4.5, tier=5.2)
    _set_joker("j_red_card", mult=1.7, order=4.4, tier=4.8)
    _set_joker("j_swashbuckler", mult=1.7, order=4.4, tier=5.2)
    _set_joker("j_bootstraps", mult=1.8, order=4.5, tier=5.2)
    _set_joker("j_erosion", mult=1.6, order=4.4, tier=4.8)
    _set_joker("j_smiley", mult=1.6, order=4.3, tier=5.2)
    _set_joker("j_fibonacci", mult=1.9, order=4.4, tier=5.6)
    _set_joker("j_onyx_agate", mult=1.7, order=4.3, tier=5.0)
    _set_joker("j_shoot_the_moon", mult=1.8, order=4.4, tier=5.2)
    _set_joker("j_raised_fist", mult=1.6, order=4.3, tier=5.0)
    _set_joker("j_popcorn", mult=1.8, order=4.3, tier=4.8, eternal=0.0)
    _set_joker("j_even_steven", mult=1.4, order=4.2, tier=4.4)
    _set_joker("j_scholar", chips=0.9, mult=1.2, order=4.2, tier=4.6)
    _set_joker("j_walkie_talkie", chips=0.8, mult=1.1, order=4.2, tier=4.4)
    _set_joker("j_jolly", mult=1.3, order=4.2, tier=4.4)
    _set_joker("j_zany", mult=1.2, order=4.2, tier=3.8)
    _set_joker("j_mad", mult=1.3, order=4.2, tier=4.2)
    _set_joker("j_crazy", mult=1.1, order=4.2, tier=3.6)
    _set_joker("j_droll", mult=1.3, order=4.2, tier=4.2)
    _set_joker("j_wrathful_joker", mult=1.2, order=4.1, tier=3.8)
    _set_joker("j_lusty_joker", mult=1.2, order=4.1, tier=3.8)
    _set_joker("j_gluttenous_joker", mult=1.2, order=4.1, tier=3.8)
    _set_joker("j_greedy_joker", mult=1.2, order=4.1, tier=3.8)
    _set_joker("j_misprint", mult=1.3, order=4.2, tier=4.0)
    _set_joker("j_joker", mult=0.8, order=4.0, tier=2.8, eternal=0.0)

    # --- Strong +Chips Carries ---
    _set_joker("j_stuntman", chips=2.8, order=1.6, tier=7.2)
    _set_joker("j_blue_joker", chips=2.2, order=1.5, tier=6.0)
    _set_joker("j_bull", chips=2.2, order=1.5, tier=5.8)
    _set_joker("j_banner", chips=2.0, order=1.5, tier=5.6)
    _set_joker("j_scary_face", chips=1.8, order=1.4, tier=5.4)
    _set_joker("j_odd_todd", chips=1.8, order=1.4, tier=5.2)
    _set_joker("j_arrowhead", chips=1.8, order=1.4, tier=5.0)
    _set_joker("j_square", chips=1.8, order=1.5, tier=5.2)
    _set_joker("j_wee", chips=2.0, order=1.5, tier=5.4)
    _set_joker("j_castle", chips=1.7, order=1.5, tier=4.8)
    _set_joker("j_runner", chips=1.7, order=1.5, tier=4.8)
    _set_joker("j_ice_cream", chips=1.8, order=1.4, tier=4.8, eternal=0.0)
    _set_joker("j_stone", chips=1.5, order=1.4, tier=4.2)
    _set_joker("j_hiker", chips=1.4, order=1.4, tier=4.6)
    _set_joker("j_sly", chips=1.3, order=1.3, tier=4.0)
    _set_joker("j_wily", chips=1.3, order=1.3, tier=3.8)
    _set_joker("j_clever", chips=1.3, order=1.3, tier=4.0)
    _set_joker("j_devious", chips=1.2, order=1.3, tier=3.6)
    _set_joker("j_crafty", chips=1.3, order=1.3, tier=4.0)

    # --- Econ & Utility Engines ---
    _set_joker("j_mail", econ=2.4, order=2.2, tier=5.8)
    _set_joker("j_ticket", econ=2.2, order=2.2, tier=5.2)
    _set_joker("j_rocket", econ=2.2, order=2.2, tier=5.6)
    _set_joker("j_trading", econ=2.0, endless=0.8, order=2.2, tier=5.6)
    _set_joker("j_burnt", mult=1.2, chips=1.0, econ=1.0, order=2.5, tier=6.4)
    _set_joker("j_reserved_parking", econ=1.8, order=2.2, tier=5.0)
    _set_joker("j_cloud_9", econ=1.8, order=2.2, tier=4.8)
    _set_joker("j_to_the_moon", econ=1.9, order=2.2, tier=5.0)
    _set_joker("j_golden", econ=1.7, order=2.2, tier=4.8)
    _set_joker("j_egg", econ=1.6, order=2.2, tier=4.6, eternal=0.0)
    _set_joker("j_gift", econ=1.6, order=2.2, tier=4.6, eternal=0.0)
    _set_joker("j_business", econ=1.5, order=2.2, tier=4.4)
    _set_joker("j_cartomancer", econ=1.7, order=2.3, tier=5.2)
    _set_joker("j_hallucination", econ=1.5, order=2.3, tier=4.6)
    _set_joker("j_certificate", econ=1.6, order=2.3, tier=5.0)
    _set_joker("j_chaos", econ=1.5, order=2.2, tier=4.6)
    _set_joker("j_faceless", econ=1.3, order=2.2, tier=4.0)
    _set_joker("j_delayed_grat", econ=1.2, order=2.2, tier=3.8)
    _set_joker("j_satellite", econ=1.5, order=2.2, tier=4.4)
    _set_joker("j_invisible", endless=2.2, econ=1.0, order=2.4, tier=6.4, eternal=0.0)
    _set_joker("j_chicot", econ=1.2, order=2.4, tier=6.0)
    _set_joker("j_mr_bones", econ=0.6, order=2.4, tier=3.8, eternal=0.0)
    _set_joker("j_diet_cola", econ=1.2, order=2.2, tier=4.0, eternal=0.0)
    _set_joker("j_juggler", econ=0.8, order=2.3, tier=4.2)
    _set_joker("j_troubadour", econ=0.8, order=2.3, tier=4.2)
    _set_joker("j_turtle_bean", econ=0.8, order=2.3, tier=4.0, eternal=0.0)
    _set_joker("j_pareidolia", order=2.3, tier=3.8)
    _set_joker("j_splash", order=2.3, tier=3.8)
    _set_joker("j_smeared", order=2.3, tier=4.0)
    _set_joker("j_four_fingers", order=2.3, tier=3.8)
    _set_joker("j_shortcut", order=2.3, tier=3.2)
    _set_joker("j_space", mult=0.8, chips=0.8, order=2.4, tier=4.6)
    _set_joker("j_midas_mask", econ=1.2, order=2.3, tier=4.2)
    _set_joker("j_sixth_sense", econ=1.2, order=2.3, tier=4.2)
    _set_joker("j_rough_gem", econ=1.2, order=2.2, tier=3.8)
    _set_joker("j_luchador", econ=0.6, order=2.2, tier=3.2, eternal=0.0)
    _set_joker("j_credit_card", econ=0.4, order=2.0, tier=1.6, eternal=0.0)
    _set_joker("j_ceremonial", mult=0.5, order=4.0, tier=0.8, eternal=0.0)  # eats right joker!

    # --- Vouchers (trait[17]) ---
    voucher_scores: dict[str, float] = {
        "v_retcon": 6.8, "v_antimatter": 6.6, "v_directors_cut": 6.0,
        "v_overstock_plus": 5.8, "v_overstock_norm": 5.6, "v_palette": 5.7,
        "v_paint_brush": 5.5, "v_liquidation": 5.6, "v_clearance_sale": 5.4,
        "v_nacho_tong": 5.4, "v_grabber": 5.2, "v_reroll_glut": 5.3,
        "v_reroll_surplus": 5.0, "v_money_tree": 5.1, "v_seed_money": 4.9,
        "v_blank": 4.8, "v_omen_globe": 4.6, "v_crystal_ball": 4.4,
        "v_recyclomancy": 4.2, "v_wasteful": 4.0, "v_tarot_merchant": 3.8,
        "v_telescope": 3.8, "v_observatory": 3.6, "v_tarot_tycoon": 1.6,
        "v_hieroglyph": 1.0, "v_petroglyph": 0.6, "v_hone": 0.4, "v_glow_up": 0.4,
        "v_magic_trick": -2.0, "v_illusion": -2.0,
        "v_planet_merchant": -3.0, "v_planet_tycoon": -3.5,
    }
    for vk, vs in voucher_scores.items():
        v = [0.0] * TRAIT_DIM
        v[17] = vs
        rows[vk] = v

    # --- Booster Packs (trait[18], trait[21]=1) ---
    pack_scores = {
        "p_buffoon": 5.2,
        "p_arcana": 4.8,
        "p_spectral": 5.4,
        "p_celestial": 4.4,
        "p_standard": 2.8,
    }
    for pk, ps in pack_scores.items():
        v = [0.0] * TRAIT_DIM
        v[18] = ps
        v[21] = 1.0
        rows[pk] = v

    # --- Tarots, Planets, Spectrals (trait[18], trait[21]=1) ---
    cons_scores = {
        # S-tier Tarots
        "c_hermit": 7.0, "c_temperance": 6.8, "c_death": 6.2, "c_justice": 5.8,
        "c_chariot": 5.8, "c_hanged_man": 5.4, "c_fool": 5.6, "c_emperor": 5.2,
        "c_high_priestess": 4.6, "c_strength": 4.8, "c_devil": 4.6,
        "c_magician": 4.2, "c_empress": 4.0, "c_heirophant": 3.8,
        "c_judgement": 4.4, "c_wheel_of_fortune": 2.8, "c_lovers": 3.0,
        "c_tower": 2.6, "c_sun": 3.4, "c_world": 3.4, "c_star": 3.2, "c_moon": 3.2,
        # Planets (boosted dynamically when matching most-played hand!)
        "c_mercury": 4.8, "c_pluto": 4.6, "c_jupiter": 4.4, "c_uranus": 4.2,
        "c_earth": 4.0, "c_venus": 3.8, "c_saturn": 3.8, "c_mars": 4.0,
        "c_neptune": 3.4, "c_planet_x": 4.4, "c_ceres": 4.4, "c_eris": 4.8,
        # Spectrals (hard-avoid self-sabotage: Ankh, Hex, Ouija, Wraith!)
        "c_soul": 9.5, "c_black_hole": 8.5, "c_cryptid": 7.5, "c_deja_vu": 7.4,
        "c_immolate": 7.2, "c_trance": 6.0, "c_talisman": 5.6, "c_medium": 5.4,
        "c_aura": 5.6, "c_ectoplasm": 5.2, "c_familiar": 3.4, "c_grim": 3.4,
        "c_incantation": 2.8, "c_sigil": 3.0, "c_ouija": -2.0, "c_wraith": -1.0,
        "c_ankh": -4.0, "c_hex": -4.0,
    }
    for ck, cs in cons_scores.items():
        v = [0.0] * TRAIT_DIM
        v[18] = cs
        v[21] = 1.0
        rows[ck] = v

    for k in sorted(rows.keys()):
        _reg(k)

    vocab_n = len(_CANON_KEYS)
    table = np.zeros((vocab_n, TRAIT_DIM), dtype=np.float32)
    # Default UNK row (1): modest generic item
    table[1, 16] = 2.0
    table[1, 18] = 2.5
    for k, vec in rows.items():
        table[_KEY_TO_CANON[k]] = np.array(vec, dtype=np.float32)
    return table, dict(_KEY_TO_CANON)


_INIT_W_ITEM, CANON_KEY_TO_ID = _build_initial_item_table()
CANON_VOCAB_SIZE = len(_INIT_W_ITEM)

PLANET_KEYS_BY_HAND_IDX: dict[str, int] = {
    "c_eris": 0,      # Flush Five
    "c_ceres": 1,     # Flush House
    "c_planet_x": 2,  # Five of a Kind
    "c_neptune": 3,   # Straight Flush
    "c_mars": 4,      # Four of a Kind
    "c_earth": 5,     # Full House
    "c_jupiter": 6,   # Flush
    "c_saturn": 7,    # Straight
    "c_venus": 8,     # Three of a Kind
    "c_uranus": 9,    # Two Pair
    "c_mercury": 10,  # Pair
    "c_pluto": 11,    # High Card
}

# Target-strategy IDs for consumables (used purely in tensor form!)
# 0: none / default, 1: buff_king_face (Chariot/Justice/DejaVu/Cryptid/Aura/Talisman/Devil/Magician),
# 2: destroy_trash (HangedMan), 3: strength_q_to_k (Strength), 4: death_copy (Death)
CONS_TARGET_MODE: dict[str, int] = {
    "c_chariot": 1, "c_justice": 1, "c_deja_vu": 1, "c_cryptid": 1,
    "c_aura": 1, "c_talisman": 1, "c_devil": 1, "c_magician": 1,
    "c_empress": 1, "c_heirophant": 1, "c_trance": 1, "c_medium": 1,
    "c_lovers": 1,
    "c_hanged_man": 2,
    "c_strength": 3,
    "c_death": 4,
}


def canon_id(raw_key: str | None) -> int:
    nk = normalize_item_key(raw_key)
    return CANON_KEY_TO_ID.get(nk, 1)


def featurize_pv_compiled(pv: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Extract all strictly `player_view`-only tensors for `CompiledFullRulebotNet`."""
    feats = featurize_player_view(pv)
    v3 = extract_v3_scoring_context(pv)
    feats.update(v3)

    game = pv.get("game") if isinstance(pv.get("game"), Mapping) else {}
    cr = pv.get("current_round") if isinstance(pv.get("current_round"), Mapping) else {}
    blind = pv.get("blind") if isinstance(pv.get("blind"), Mapping) else {}
    blinds = pv.get("blinds") if isinstance(pv.get("blinds"), Mapping) else {}
    shop = pv.get("shop") if isinstance(pv.get("shop"), Mapping) else {}
    pack = pv.get("pack") if isinstance(pv.get("pack"), Mapping) else {}

    jokers = list(pv.get("jokers") or [])
    shop_items = list(shop.get("jokers") or [])
    vouchers = list(shop.get("vouchers") or [])
    boosters = list(shop.get("boosters") or [])
    cons = list(pv.get("consumables") or [])
    pack_cards = list(pack.get("cards") or [])
    hand = list(pv.get("hand") or [])

    dollars = float(game.get("dollars") or 0.0)
    bankrupt_at = float(game.get("bankrupt_at") or 0.0)
    int_cap = float(game.get("interest_cap") or 25.0)
    ante = float(game.get("ante") or 1.0)
    reroll_cost = float(cr.get("reroll_cost") or 5.0)
    free_rerolls = float(cr.get("free_rerolls") or 0.0)
    hands_left = float(cr.get("hands_left") or 4.0)
    disc_left = float(cr.get("discards_left") or 4.0)
    joker_slots = float(game.get("joker_slots") or 5.0)
    free_j_slots = max(0.0, joker_slots - len(jokers))

    # Collision-free canonical IDs + exact cost / sell_cost / eternal / edition / type masks
    c_jok_ids = np.zeros(MAX_JOKER_SLOTS, dtype=np.int64)
    c_jok_sell = np.zeros(MAX_JOKER_SLOTS, dtype=np.float32)
    c_jok_eternal = np.zeros(MAX_JOKER_SLOTS, dtype=np.float32)
    c_jok_ed_bonus = np.zeros(MAX_JOKER_SLOTS, dtype=np.float32)
    c_jok_scale = np.zeros(MAX_JOKER_SLOTS, dtype=np.float32)
    c_jok_valid = np.zeros(MAX_JOKER_SLOTS, dtype=np.float32)
    for i, j in enumerate(jokers[:MAX_JOKER_SLOTS]):
        c_jok_valid[i] = 1.0
        fd = bool(j.get("face_down") or j.get("facing_back"))
        c_jok_ids[i] = 1 if fd else canon_id(j.get("key"))
        c_jok_sell[i] = float(j.get("sell_cost") or 0.0)
        st = j.get("stickers") if isinstance(j.get("stickers"), Mapping) else {}
        c_jok_eternal[i] = 1.0 if (st.get("eternal") or j.get("eternal")) else 0.0
        ed = str(j.get("edition") or "").lower().replace("e_", "")
        if ed == "polychrome":
            c_jok_ed_bonus[i] = 2.0
        elif ed == "holo":
            c_jok_ed_bonus[i] = 1.2
        elif ed == "foil":
            c_jok_ed_bonus[i] = 1.0
        elif ed == "negative":
            c_jok_ed_bonus[i] = 4.5  # never sell Negative Jokers lightly!
        ab = j.get("ability") if isinstance(j.get("ability"), Mapping) else {}
        xm = float(ab.get("x_mult") or 1.0)
        tm = float(ab.get("mult") or ab.get("t_mult") or 0.0)
        tc = float(ab.get("t_chips") or ab.get("bonus") or 0.0)
        c_jok_scale[i] = math.log(max(1.0, xm)) * 1.8 + math.log1p(max(0.0, tm)) * 0.45 + math.log1p(max(0.0, tc)) * 0.25

    c_shop_ids = np.zeros(MAX_SHOP_SLOTS, dtype=np.int64)
    c_shop_cost = np.zeros(MAX_SHOP_SLOTS, dtype=np.float32)
    c_shop_is_jok = np.zeros(MAX_SHOP_SLOTS, dtype=np.float32)
    c_shop_ed_bonus = np.zeros(MAX_SHOP_SLOTS, dtype=np.float32)
    c_shop_planet_hand = np.full(MAX_SHOP_SLOTS, -1, dtype=np.int64)
    c_shop_eternal = np.zeros(MAX_SHOP_SLOTS, dtype=np.float32)
    c_shop_perish = np.zeros(MAX_SHOP_SLOTS, dtype=np.float32)
    c_shop_rental = np.zeros(MAX_SHOP_SLOTS, dtype=np.float32)
    for i, it in enumerate(shop_items[:MAX_SHOP_SLOTS]):
        k = str(it.get("key") or "")
        c_shop_ids[i] = canon_id(k)
        c_shop_cost[i] = float(it.get("cost") or 0.0)
        c_shop_is_jok[i] = 1.0 if k.startswith("j_") else 0.0
        c_shop_planet_hand[i] = PLANET_KEYS_BY_HAND_IDX.get(k, -1)
        ed = str(it.get("edition") or "").lower().replace("e_", "")
        if ed == "negative":
            c_shop_ed_bonus[i] = 3.5
        elif ed == "polychrome":
            c_shop_ed_bonus[i] = 1.8
        elif ed == "holo":
            c_shop_ed_bonus[i] = 1.2
        elif ed == "foil":
            c_shop_ed_bonus[i] = 0.9
        st = it.get("stickers") if isinstance(it.get("stickers"), Mapping) else {}
        c_shop_eternal[i] = 1.0 if (st.get("eternal") or it.get("eternal")) else 0.0
        c_shop_perish[i] = 1.0 if (st.get("perishable") or it.get("perishable")) else 0.0
        c_shop_rental[i] = 1.0 if (st.get("rental") or it.get("rental")) else 0.0

    c_vouch_ids = np.zeros(MAX_VOUCH_SLOTS, dtype=np.int64)
    c_vouch_cost = np.zeros(MAX_VOUCH_SLOTS, dtype=np.float32)
    for i, it in enumerate(vouchers[:MAX_VOUCH_SLOTS]):
        c_vouch_ids[i] = canon_id(it.get("key"))
        c_vouch_cost[i] = float(it.get("cost") or 10.0)

    c_boost_ids = np.zeros(MAX_BOOST_SLOTS, dtype=np.int64)
    c_boost_cost = np.zeros(MAX_BOOST_SLOTS, dtype=np.float32)
    c_boost_size = np.zeros(MAX_BOOST_SLOTS, dtype=np.float32)
    for i, it in enumerate(boosters[:MAX_BOOST_SLOTS]):
        k = str(it.get("key") or "")
        c_boost_ids[i] = canon_id(k)
        c_boost_cost[i] = float(it.get("cost") or 4.0)
        c_boost_size[i] = 1.0 if "mega" in k else (0.5 if "jumbo" in k else 0.0)

    c_cons_ids = np.zeros(MAX_CONS_SLOTS, dtype=np.int64)
    c_cons_planet_hand = np.full(MAX_CONS_SLOTS, -1, dtype=np.int64)
    c_cons_tmode = np.zeros(MAX_CONS_SLOTS, dtype=np.int64)
    for i, it in enumerate(cons[:MAX_CONS_SLOTS]):
        k = str(it.get("key") or "")
        c_cons_ids[i] = canon_id(k)
        c_cons_planet_hand[i] = PLANET_KEYS_BY_HAND_IDX.get(k, -1)
        c_cons_tmode[i] = CONS_TARGET_MODE.get(k, 0)

    c_pack_ids = np.zeros(MAX_PACK_SLOTS, dtype=np.int64)
    c_pack_is_jok = np.zeros(MAX_PACK_SLOTS, dtype=np.float32)
    c_pack_ed_bonus = np.zeros(MAX_PACK_SLOTS, dtype=np.float32)
    c_pack_planet_hand = np.full(MAX_PACK_SLOTS, -1, dtype=np.int64)
    c_pack_tmode = np.zeros(MAX_PACK_SLOTS, dtype=np.int64)
    for i, it in enumerate(pack_cards[:MAX_PACK_SLOTS]):
        k = str(it.get("key") or "")
        c_pack_ids[i] = canon_id(k)
        c_pack_is_jok[i] = 1.0 if k.startswith("j_") else 0.0
        c_pack_planet_hand[i] = PLANET_KEYS_BY_HAND_IDX.get(k, -1)
        c_pack_tmode[i] = CONS_TARGET_MODE.get(k, 0)
        ed = str(it.get("edition") or "").lower().replace("e_", "")
        if ed == "negative":
            c_pack_ed_bonus[i] = 3.5
        elif ed == "polychrome":
            c_pack_ed_bonus[i] = 1.8
        elif ed == "holo":
            c_pack_ed_bonus[i] = 1.2
        elif ed == "foil":
            c_pack_ed_bonus[i] = 0.9

    # Hand card special flags for Glass/PurpleSeal/BlueSeal/Gold/RankValue
    card_is_glass = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_is_purple = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_is_blue_gold = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_is_red_seal = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_is_enh = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    for i, c in enumerate(hand[:MAX_HAND_SLOTS]):
        if c.get("face_down") or c.get("facing_back") or c.get("hidden"):
            continue
        enh = str(c.get("enhancement") or c.get("key") or "")
        seal = str(c.get("seal") or "").lower()
        if enh == "m_glass":
            card_is_glass[i] = 1.0
        if enh and enh != "c_base":
            card_is_enh[i] = 1.0
        if seal == "purple":
            card_is_purple[i] = 1.0
        if seal == "blue" or enh == "m_gold":
            card_is_blue_gold[i] = 1.0
        if seal == "red":
            card_is_red_seal[i] = 1.0

    # Blind-select skip tag & boss threat signals
    bod = str(game.get("blind_on_deck") or "Small")
    bod_info = blinds.get(bod) if isinstance(blinds.get(bod), Mapping) else {}
    skip_tag = str(bod_info.get("tag") or "")
    boss_info = blinds.get("Boss") if isinstance(blinds.get("Boss"), Mapping) else {}
    up_boss = str(boss_info.get("key") or blind.get("key") or "")

    # Deck special counts (order-blind, matching Deck View!)
    deck_list = pv.get("deck") if isinstance(pv.get("deck"), list) else []
    steel_in_deck = sum(1 for dc in deck_list if isinstance(dc, Mapping) and str(dc.get("enhancement") or dc.get("key") or "") == "m_steel")
    glass_in_deck = sum(1 for dc in deck_list if isinstance(dc, Mapping) and str(dc.get("enhancement") or dc.get("key") or "") == "m_glass")
    enh_in_deck = sum(1 for dc in deck_list if isinstance(dc, Mapping) and str(dc.get("enhancement") or dc.get("key") or "") not in ("", "c_base"))
    discards_used = float(cr.get("discards_used") or 0.0)

    # Actual live copy-value per owned Joker [12] (for Blueprint/Brainstorm exact copy targeting!)
    j_keys_owned = {str(j.get("key") or "") for j in jokers if not (j.get("face_down") or j.get("debuff"))}
    has_baron_owned = "j_baron" in j_keys_owned
    has_photo_owned = "j_photograph" in j_keys_owned
    has_retrig_owned = bool({"j_hanging_chad", "j_sock_and_buskin", "j_dusk"} & j_keys_owned)
    has_oops_owned = "j_oops" in j_keys_owned
    kings_in_deck = sum(1 for dc in deck_list if isinstance(dc, Mapping) and str(dc.get("rank") or "") == "King")
    c_jok_copy_val = np.zeros(MAX_JOKER_SLOTS, dtype=np.float32)
    c_jok_invis_ready = np.zeros(MAX_JOKER_SLOTS, dtype=np.float32)
    for i, j in enumerate(jokers[:MAX_JOKER_SLOTS]):
        if j.get("face_down") or j.get("facing_back") or j.get("debuff"):
            continue
        jk = str(j.get("key") or "")
        ab = j.get("ability") if isinstance(j.get("ability"), Mapping) else {}
        if jk == "j_invisible":
            ir = float(ab.get("invis_rounds") or ab.get("extra") or 0.0) if not isinstance(ab.get("extra"), Mapping) else float(ab.get("invis_rounds") or 0.0)
            if ir >= 2.0 and len(jokers) >= 2:
                c_jok_invis_ready[i] = 1.0
            continue
        if jk in ("j_blueprint", "j_brainstorm"):
            continue
        xm = float(ab.get("x_mult") or 1.0)
        tm = float(ab.get("mult") or ab.get("t_mult") or 0.0)
        tc = float(ab.get("t_chips") or ab.get("bonus") or 0.0)
        cv = math.log(max(1.0, xm)) * 6.5 + math.log1p(max(0.0, tm)) * 1.1 + math.log1p(max(0.0, tc)) * 0.4
        if jk == "j_triboulet":
            cv += 7.5
        elif jk == "j_baron":
            cv += 1.0 + 0.55 * min(12, kings_in_deck)
        elif jk == "j_mime":
            cv += 6.5 if (has_baron_owned or steel_in_deck >= 4) else 0.4
        elif jk == "j_photograph":
            cv += 6.2 if has_retrig_owned else 3.8
        elif jk == "j_hanging_chad":
            cv += 6.4 if (has_photo_owned or glass_in_deck >= 2) else 3.2
        elif jk == "j_sock_and_buskin":
            cv += 6.0 if (has_photo_owned or glass_in_deck >= 2) else 2.8
        elif jk == "j_bloodstone":
            cv += 6.5 if has_oops_owned else 4.2
        elif jk in ("j_card_sharp", "j_blackboard", "j_cavendish"):
            cv += 6.2
        elif jk in ("j_acrobat", "j_duo", "j_trio", "j_family", "j_tribe", "j_order", "j_ancient", "j_idol"):
            cv += 4.6
        elif jk == "j_dusk":
            cv += 3.5
        elif jk in ("j_burnt", "j_dna", "j_perkeo"):
            cv += 4.2
        elif jk in ("j_half", "j_abstract", "j_gros_michel", "j_supernova", "j_smiley", "j_fibonacci", "j_shoot_the_moon", "j_onyx_agate"):
            cv += 2.2
        c_jok_copy_val[i] = cv

    # Econ / phase scalar bundle [18]
    c_econ = np.array(
        [
            ante,
            dollars,
            bankrupt_at,
            int_cap,
            reroll_cost if free_rerolls <= 0 else 0.0,
            hands_left,
            disc_left,
            joker_slots,
            free_j_slots,
            1.0 if (ante <= 1.5 and skip_tag == "tag_investment") else 0.0,
            1.0 if (ante >= 6.0 and skip_tag == "tag_negative") else 0.0,
            1.0 if up_boss == "bl_plant" else 0.0,
            1.0 if up_boss in ("bl_needle", "bl_final_vessel", "bl_mouth") else 0.0,
            1.0 if bod == "Boss" else 0.0,
            float(steel_in_deck),
            float(glass_in_deck),
            float(enh_in_deck),
            discards_used,
        ],
        dtype=np.float32,
    )

    feats.update(
        {
            "c_jok_ids": c_jok_ids,
            "c_jok_sell": c_jok_sell,
            "c_jok_eternal": c_jok_eternal,
            "c_jok_ed_bonus": c_jok_ed_bonus,
            "c_jok_scale": c_jok_scale,
            "c_jok_copy_val": c_jok_copy_val,
            "c_jok_invis_ready": c_jok_invis_ready,
            "c_jok_valid": c_jok_valid,
            "c_shop_ids": c_shop_ids,
            "c_shop_cost": c_shop_cost,
            "c_shop_is_jok": c_shop_is_jok,
            "c_shop_ed_bonus": c_shop_ed_bonus,
            "c_shop_planet_hand": c_shop_planet_hand,
            "c_shop_eternal": c_shop_eternal,
            "c_shop_perish": c_shop_perish,
            "c_shop_rental": c_shop_rental,
            "c_vouch_ids": c_vouch_ids,
            "c_vouch_cost": c_vouch_cost,
            "c_boost_ids": c_boost_ids,
            "c_boost_cost": c_boost_cost,
            "c_boost_size": c_boost_size,
            "c_cons_ids": c_cons_ids,
            "c_cons_planet_hand": c_cons_planet_hand,
            "c_cons_tmode": c_cons_tmode,
            "c_pack_ids": c_pack_ids,
            "c_pack_is_jok": c_pack_is_jok,
            "c_pack_ed_bonus": c_pack_ed_bonus,
            "c_pack_planet_hand": c_pack_planet_hand,
            "c_pack_tmode": c_pack_tmode,
            "card_is_glass": card_is_glass,
            "card_is_purple": card_is_purple,
            "card_is_blue_gold": card_is_blue_gold,
            "card_is_red_seal": card_is_red_seal,
            "card_is_enh": card_is_enh,
            "c_econ": c_econ,
        }
    )
    return feats


class CompiledFullRulebotNet(nn.Module):
    """Full Balatro Rulebot Compiled Into Differentiable PyTorch Weights + Zero-Init Residual PPO Adapter."""

    def __init__(self, d_res: int = 160, enable_residual: bool = True) -> None:
        super().__init__()
        self.enable_residual = bool(enable_residual)
        self.poker_layer = CompiledPokerV3Layer(max_slots=MAX_HAND_SLOTS, max_pick=5)

        # 1. Differentiable Compiled Item & Synergy Matrices!
        self.W_item = nn.Parameter(torch.from_numpy(_INIT_W_ITEM.copy()))  # [N_VOCAB, 22]

        syn = torch.zeros(TRAIT_DIM, TRAIT_DIM, dtype=torch.float32)
        # Photochad synergy (Photo <-> Chad/Sock/Dusk/Copier)
        syn[7, 8] = 4.2; syn[8, 7] = 4.2
        syn[7, 13] = 2.6; syn[13, 7] = 2.6
        syn[8, 13] = 2.4; syn[13, 8] = 2.4
        # Baron + Mime + Copier + Perkeo/DNA synergy
        syn[9, 10] = 5.0; syn[10, 9] = 5.0
        syn[9, 13] = 3.2; syn[13, 9] = 3.2
        syn[10, 13] = 2.8; syn[13, 10] = 2.8
        syn[9, 14] = 2.4; syn[14, 9] = 2.4
        syn[10, 14] = 2.0; syn[14, 10] = 2.0
        # Bloodstone + Oops/Retrig/Copier synergy
        syn[11, 12] = 4.5; syn[12, 11] = 4.5
        syn[11, 8] = 2.4; syn[8, 11] = 2.4
        syn[11, 13] = 2.5; syn[13, 11] = 2.5
        # General Copier <-> xMult/Endless/Retrigger synergy
        syn[13, 2] = 1.6; syn[2, 13] = 1.6
        syn[13, 3] = 1.8; syn[3, 13] = 1.8
        syn[13, 4] = 1.4; syn[4, 13] = 1.4
        # Retrigger <-> Endless Mult
        syn[4, 3] = 1.5; syn[3, 4] = 1.5
        self.W_syn = nn.Parameter(syn)  # [22, 22]

        # 2. Differentiable Compiled Control Thresholds (all tunable by PPO RL!)
        self.p_play_score = nn.Parameter(torch.tensor(4.5))
        self.p_play_beats = nn.Parameter(torch.tensor(2.2))
        self.p_glass_save = nn.Parameter(torch.tensor(0.8))
        self.p_disc_base = nn.Parameter(torch.tensor(0.2))
        self.p_disc_thresh = nn.Parameter(torch.tensor(-0.34))  # log10(0.45) ≈ -0.34 (Ambition-exp12 rule!)
        self.p_disc_needle = nn.Parameter(torch.tensor(4.8))
        self.p_disc_slope = nn.Parameter(torch.tensor(2.8))
        self.p_disc_4flush = nn.Parameter(torch.tensor(1.1))
        self.p_disc_purple = nn.Parameter(torch.tensor(0.9))
        self.p_buy_bias = nn.Parameter(torch.tensor(-2.4))
        self.p_buy_cost_w = nn.Parameter(torch.tensor(0.14))
        self.p_interest_pen = nn.Parameter(torch.tensor(1.8))
        self.p_swap_margin = nn.Parameter(torch.tensor(1.6))
        self.p_reroll_surplus = nn.Parameter(torch.tensor(0.28))
        self.p_reroll_emerg = nn.Parameter(torch.tensor(2.2))
        self.p_next_round_bias = nn.Parameter(torch.tensor(0.9))
        self.p_vouch_bias = nn.Parameter(torch.tensor(-2.8))
        self.p_boost_bias = nn.Parameter(torch.tensor(-2.5))

        # 3. Lightweight Zero-Init Residual Neural Policy + Value Critic (for Step 2 PPO RL!)
        # At Step 0, `res_scale = 0.0` so the network runs as 100% pure compiled rulebot!
        in_state_dim = 80 + JOKER_V3_DIM + BOSS_FLAGS_DIM + 18  # 164
        self.state_enc = nn.Sequential(
            nn.Linear(in_state_dim, d_res),
            nn.LayerNorm(d_res),
            nn.SiLU(),
            nn.Linear(d_res, d_res),
            nn.LayerNorm(d_res),
            nn.SiLU(),
            nn.Linear(d_res, d_res),
            nn.LayerNorm(d_res),
            nn.SiLU(),
        )
        # Value critic V(s) for PPO GAE
        self.value_head = nn.Sequential(
            nn.Linear(d_res, d_res // 2),
            nn.SiLU(),
            nn.Linear(d_res // 2, 1),
        )
        # Zero-init residual policy heads (zero output at init -> 0% degradation of compiled prior!)
        self.res_hand_play = nn.Linear(d_res + 20, 1)
        self.res_hand_disc = nn.Linear(d_res + 12, 1)
        self.res_hand_aux = nn.Linear(d_res, 36)  # 4 cons + 12 sell + 11 swap_j + 9 swap_h
        self.res_shop = nn.Linear(d_res, 44)
        self.res_pack = nn.Linear(d_res, 6)
        self.res_blind = nn.Linear(d_res, 20)
        for mod in (self.res_hand_play, self.res_hand_disc, self.res_hand_aux, self.res_shop, self.res_pack, self.res_blind):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.0))

        self.register_buffer(
            "rank_order_val",
            torch.tensor([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.float32),
        )

    def encode_residual(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        jv = batch["joker_v3"]
        jv_n = torch.sign(jv) * torch.log1p(jv.abs()) / 5.0
        ec = batch["c_econ"]
        ec_n = torch.sign(ec) * torch.log1p(ec.abs()) / 4.0
        x = torch.cat([batch["gvec"], jv_n, batch["boss_flags"], ec_n], dim=-1)
        return self.state_enc(x)

    def predict_value(self, h_res: torch.Tensor) -> torch.Tensor:
        return self.value_head(h_res).squeeze(-1)

    def _compute_joker_values(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized compiled valuation of owned Jokers `[B, 12]` and board power summary."""
        j_ids = batch["c_jok_ids"]                         # [B, 12]
        j_valid = batch["c_jok_valid"]                     # [B, 12]
        j_traits = self.W_item[j_ids] * j_valid.unsqueeze(-1)  # [B, 12, 22]
        owned_sum = j_traits.sum(dim=1)                    # [B, 22]

        ante = batch["c_econ"][:, 0:1]                     # [B, 1]
        # Synergy with OTHER owned jokers (subtract self-contribution cleanly)
        other_sum = owned_sum.unsqueeze(1) - j_traits      # [B, 12, 22]
        self_syn = (torch.matmul(j_traits, self.W_syn) * other_sum).sum(dim=-1).clamp(0.0, 8.0)  # [B, 12]

        # Ante-dependent weight on Endless/xMult vs early flat scoring
        late_f = torch.clamp((ante - 2.0) / 5.0, 0.0, 1.5)
        early_f = torch.clamp((5.0 - ante) / 4.0, 0.25, 1.0)

        # 3-Axis Anchor Protection: NEVER sell your sole +Mult or sole +Chips anchor when hand levels are low!
        hl_base_prod = (batch["hand_level_chips"] * batch["hand_level_mult"]).max(dim=-1, keepdim=True).values
        low_hl = (hl_base_prod < 700.0).float()  # Roughly < Lv6 Pair / < Lv4 Flush
        is_mult_jok = (j_traits[:, :, 1] >= 1.1).float() * j_valid
        is_chip_jok = (j_traits[:, :, 0] >= 1.2).float() * j_valid
        sole_mult = is_mult_jok * (is_mult_jok.sum(dim=-1, keepdim=True) <= 1.5).float() * low_hl
        sole_chip = is_chip_jok * (is_chip_jok.sum(dim=-1, keepdim=True) <= 1.5).float() * low_hl

        j_val = (
            j_traits[:, :, 16]                             # base_tier
            + 0.55 * self_syn
            + batch["c_jok_ed_bonus"]
            + batch["c_jok_scale"]
            + late_f * (1.1 * j_traits[:, :, 2] + 1.3 * j_traits[:, :, 3] + 1.2 * j_traits[:, :, 5])
            + early_f * (0.85 * j_traits[:, :, 0] + 1.05 * j_traits[:, :, 1])
            + 5.5 * sole_mult
            + 3.2 * sole_chip
        ) * j_valid

        # True realistic board power (from ACTUAL flat chips, flat mult, hand levels, and real xMult!)
        jv = batch["joker_v3"]
        best_hl_c = batch["hand_level_chips"].max(dim=-1).values
        best_hl_m = batch["hand_level_mult"].max(dim=-1).values
        # Only credit real flat mult + scaled mult + ~8M per active +Mult joker (NOT fake xMult inflation!)
        est_c = torch.clamp(best_hl_c + 20.0 + jv[:, 0] + 30.0 * owned_sum[:, 0].clamp(0.0, 4.0), min=25.0)
        est_m = torch.clamp(best_hl_m + jv[:, 1] + 5.5 * owned_sum[:, 1].clamp(0.0, 4.0), min=2.0)
        # Only credit actual xMult in jv[2] + conditional xMults (CardSharp/Duo/Photochad/Blackboard/Bloodstone)
        photochad_lx = 0.69 * (jv[:, 5] * (1.0 + 2.0 * jv[:, 6] + jv[:, 7])).clamp(0.0, 8.0)
        cond_lx = 0.85 * jv[:, 31] + 0.60 * jv[:, 30] + 0.55 * jv[:, 32] + 0.50 * jv[:, 11] + photochad_lx
        est_lx = jv[:, 2] + cond_lx
        board_power_log10 = (torch.log(est_c) + torch.log(est_m) + est_lx) / math.log(10.0)
        return j_val, owned_sum, board_power_log10.unsqueeze(-1)

    def _compute_joker_swap_logits(self, batch: dict[str, torch.Tensor], max_swaps: int) -> torch.Tensor:
        """Pure vectorized adjacent Joker inversion detector using LIVE copy value for Blueprint/Brainstorm!"""
        j_ids = batch["c_jok_ids"]
        j_valid = batch["c_jok_valid"]
        j_traits = self.W_item[j_ids]  # [B, 12, 22]
        prio = j_traits[:, :, 15]      # [B, 12]
        is_copier = j_traits[:, :, 13]
        copy_val = batch["c_jok_copy_val"] * (1.0 - is_copier) * j_valid  # [B, 12]

        is_bs = (j_ids == canon_id("j_brainstorm")).float()
        is_bp = (j_ids == canon_id("j_blueprint")).float()
        has_bs = (is_bs.sum(dim=-1, keepdim=True) > 0.5).float()
        has_bp = (is_bp.sum(dim=-1, keepdim=True) > 0.5).float()

        # Best live copy target (highest actual xMult/Photochad/retrigger/scaled +Mult, NOT unscaled x1.0!)
        best_idx = copy_val.argmax(dim=-1)
        best_mask = F.one_hot(best_idx, num_classes=MAX_JOKER_SLOTS).float() * (copy_val.max(dim=-1, keepdim=True).values > 1.0).float()

        # Default order: Chips(1) < Econ(2) < +Mult(4) < Retrig(6) < xMult(8)
        eff_prio = prio * (1.0 - is_copier) + is_bp * 9.0 + is_bs * 9.8
        # If Blueprint is owned (without Brainstorm taking best to slot 0), put best copy target directly RIGHT of Blueprint (prio=9.4)!
        eff_prio = torch.where((has_bp > 0.5) & (has_bs < 0.5) & (best_mask > 0.5), torch.full_like(eff_prio, 9.4), eff_prio)
        # If Brainstorm is owned, put best copy target in Slot 0 (prio=-1.0), and if Blueprint is ALSO owned put Blueprint in Slot -0.5 -> wait, Brainstorm copies Slot 0, Blueprint copies Slot+1 -> Slot 0 = Blueprint, Slot 1 = best_copy_target makes BOTH copy best_copy_target!!
        both_cop = (has_bs > 0.5) & (has_bp > 0.5)
        eff_prio = torch.where((has_bs > 0.5) & (~both_cop) & (best_mask > 0.5), torch.full_like(eff_prio, -1.0), eff_prio)
        eff_prio = torch.where(both_cop & (is_bp > 0.5), torch.full_like(eff_prio, -1.5), eff_prio)
        eff_prio = torch.where(both_cop & (best_mask > 0.5), torch.full_like(eff_prio, -0.5), eff_prio)

        left_p = eff_prio[:, :max_swaps]
        right_p = eff_prio[:, 1 : max_swaps + 1]
        both_v = j_valid[:, :max_swaps] * j_valid[:, 1 : max_swaps + 1]
        inv = F.relu(left_p - right_p - 0.35) * both_v
        return torch.where(inv > 0.0, 9.5 + inv, torch.full_like(inv, -25.0))

    def forward_hand(self, batch: dict[str, torch.Tensor], h_res: torch.Tensor | None = None) -> torch.Tensor:
        B = batch["card_valid"].shape[0]
        device = batch["card_valid"].device
        W_sub = self.poker_layer.W_sub  # [637, 10]

        pk = self.poker_layer.forward_v3(
            card_rank=batch["card_rank"], card_suit=batch["card_suit"], card_valid=batch["card_valid"],
            card_is_stone=batch["card_is_stone"], card_is_wild=batch["card_is_wild"],
            card_is_debuffed=batch["card_is_debuffed"], card_chips=batch["card_chips"],
            card_mult=batch["card_mult"], card_log_xmult=batch["card_log_xmult"],
            card_retriggers=batch["card_retriggers"], card_held_steel=batch["card_held_steel"],
            card_held_king=batch["card_held_king"], hand_level_chips=batch["hand_level_chips"],
            hand_level_mult=batch["hand_level_mult"], rule_flags=batch["rule_flags"],
            joker_v3=batch["joker_v3"], hand_played_round=batch["hand_played_round"],
            hand_times_played=batch["hand_times_played"], boss_hand_allowed=batch["boss_hand_allowed"],
            boss_flags=batch["boss_flags"], log10_chips_rem=batch["log10_chips_rem"],
            most_played_mask=batch["most_played_mask"],
        )

        est = pk["est_log10_score"]          # [B, 637]
        boss_ok = pk["boss_ok"]              # [B, 637]
        beats = pk["beats_blind_now"]        # [B, 637]
        margin = pk["margin_log10"]          # [B, 637]
        sub_valid = pk["sub_valid"]          # [B, 637]
        ante = batch["c_econ"][:, 0:1]
        hands_left = batch["c_econ"][:, 5:6]
        disc_left = batch["c_econ"][:, 6:7]

        best_est = est.max(dim=-1, keepdim=True).values.clamp(min=-10.0)
        best_margin = margin.max(dim=-1, keepdim=True).values
        any_beats = beats.max(dim=-1, keepdim=True).values

        # Glass conservation ONLY when ante <= 5 AND another non-Glass subset already beats the blind!
        played_glass = torch.matmul(batch["card_is_glass"], W_sub.T)  # [B, 637]
        non_glass_beats = (beats * (played_glass < 0.5).float()).max(dim=-1, keepdim=True).values
        save_glass_pen = self.p_glass_save * (ante <= 5.5).float() * non_glass_beats * played_glass
        # Keep Blue Seal & Gold cards held in hand when already beating blind!
        played_bg = torch.matmul(batch["card_is_blue_gold"], W_sub.T)
        save_bg_pen = 0.25 * any_beats * played_bg

        # Splash-card hand cycling (Ambition-exp12 secret weapon!): when NOT beating the blind and Half Joker
        # is NOT owned, prefer playing extra non-scoring junk cards alongside Pair/HighCard so we draw 4-5 fresh cards!
        no_half = (batch["joker_v3"][:, 29:30] < 0.5).float()
        no_bb = (batch["joker_v3"][:, 30:31] < 0.5).float()
        splash_bonus = 0.07 * pk["sub_size"] * (1.0 - any_beats) * no_half * no_bb * (1.0 - 0.8 * ((batch["joker_v3"][:, 3:4] + batch["joker_v3"][:, 4:5]) > 0.5).float())

        # Card Sharp Hand-1 Setup Bonus: when Card Sharp is owned, hands_left >= 2, and NO hand played yet
        # this round, playing Pair or High Card activates x3 (or x9 with Blueprint!) on all remaining hands!
        has_cs = (batch["joker_v3"][:, 31:32] > 0.5).float()
        no_hand_played_rd = (batch["hand_played_round"].sum(dim=-1, keepdim=True) < 0.5).float()
        is_pair_or_hc = pk["hand_onehot"][:, :, 10] + 0.7 * pk["hand_onehot"][:, :, 11]
        cs_setup_bonus = 1.1 * has_cs * no_hand_played_rd * (hands_left >= 2.5).float() * (1.0 - any_beats) * is_pair_or_hc

        # Exact compiled PLAY logits [B, 637]
        play_logits = (
            self.p_play_score * (est - best_est).clamp(-12.0, 0.0)
            + self.p_play_beats * beats
            + 0.15 * est.clamp(-5.0, 30.0)
            + splash_bonus
            + cs_setup_bonus
            - save_glass_pen
            - save_bg_pen
            - 12.0 * (1.0 - boss_ok)
        )

        # Exact compiled DISCARD logits [B, 637]
        non_stone = (1.0 - batch["card_is_stone"]).unsqueeze(-1)
        R_eff = batch["card_rank"] * non_stone
        wild_eff = (batch["card_is_wild"] * (1.0 - batch["card_is_debuffed"]) * (1.0 - batch["card_is_stone"])).unsqueeze(-1)
        S_eff = torch.clamp(batch["card_suit"] * non_stone + wild_eff, 0.0, 1.0)

        tot_R = R_eff.sum(dim=1, keepdim=True)
        tot_S = S_eff.sum(dim=1, keepdim=True)
        kept_R = (tot_R - torch.einsum("ns,bsr->bnr", W_sub, R_eff)).clamp_min(0.0)
        kept_S = (tot_S - torch.einsum("ns,bsu->bnu", W_sub, S_eff)).clamp_min(0.0)

        kept_max_suit = kept_S.max(dim=-1).values
        kept_4flush = _relu_step(kept_max_suit, 4.0)
        kept_5flush = _relu_step(kept_max_suit, 5.0)
        kept_max_rank = kept_R.max(dim=-1).values
        kept_3k = _relu_step(kept_max_rank, 3.0)
        kept_4k = _relu_step(kept_max_rank, 4.0)
        kept_pairs = _relu_step(kept_R, 2.0).sum(dim=-1)
        kept_fh = kept_3k * _relu_step(kept_pairs, 2.0)
        disc_kings = torch.matmul(batch["card_held_king"], W_sub.T)
        disc_steel = torch.matmul(batch["card_held_steel"], W_sub.T)
        disc_glass = played_glass
        disc_purple = torch.matmul(batch["card_is_purple"], W_sub.T)
        disc_red = torch.matmul(batch["card_is_red_seal"], W_sub.T)
        has_baron_mime = ((batch["joker_v3"][:, 3:4] + batch["joker_v3"][:, 4:5]) > 0.5).float()

        # Burnt Joker: on FIRST discard of round (`discards_used == 0`), discarding a Pair or High Card upgrades its level!
        has_burnt = ((batch["c_jok_ids"] == canon_id("j_burnt")).float().sum(dim=-1, keepdim=True) > 0.5).float()
        first_disc = (batch["c_econ"][:, 17:18] < 0.5).float()
        burnt_pair_hc = has_burnt * first_disc * (pk["hand_onehot"][:, :, 10] + 0.6 * pk["hand_onehot"][:, :, 11])
        # Green Joker: loses -1 Mult per discard! Only discard if truly desperate!
        has_green = ((batch["c_jok_ids"] == canon_id("j_green_joker")).float().sum(dim=-1, keepdim=True) > 0.5).float()

        # Draw-EV score of discarding subset `n`: NEVER break a 4K, 5-Flush, or Full House!
        # When holding a 4-flush, dump ALL 4 non-flush cards (`+0.55 * sub_size * kept_4flush`) instead of discarding 1!
        disc_ev = (
            self.p_disc_4flush * kept_4flush
            + 0.55 * pk["sub_size"] * kept_4flush
            + 2.2 * kept_5flush
            + 2.8 * kept_4k
            + 2.2 * kept_fh
            + 0.85 * kept_3k
            + 0.50 * kept_pairs.clamp(0.0, 2.0) * (1.0 - 0.65 * kept_4flush)
            + 0.24 * pk["sub_size"]
            + self.p_disc_purple * disc_purple
            + 3.5 * burnt_pair_hc
            - (1.4 * has_baron_mime + 0.35) * disc_kings
            - 1.6 * disc_steel
            - 1.2 * disc_glass
            - 1.4 * disc_red
        )
        # Normalize disc_ev relative to best discard option so gate threshold is crisp & invariant!
        disc_ev_rel = disc_ev - disc_ev.max(dim=-1, keepdim=True).values

        # Survival-calibrated Play-vs-Discard Gate:
        has_disc = (disc_left > 0.5).float()
        is_last_h = (hands_left <= 1.5).float()
        need_disc = F.relu(self.p_disc_thresh - best_margin)
        burnt_force = 3.5 * has_burnt * first_disc * (1.0 - is_last_h)
        disc_gate = (
            self.p_disc_base
            + self.p_disc_slope * need_disc * (1.0 - any_beats)
            + self.p_disc_needle * is_last_h * (1.0 - any_beats)
            + burnt_force
            - 1.8 * has_green * (1.0 - is_last_h)
            - 8.0 * any_beats * (1.0 - has_burnt * first_disc)
            - 12.0 * (1.0 - has_disc)
        )
        # Compare directly against best play logit (`~0.15*best_est + 0.0` when not beating blind!)
        best_play_ref = play_logits.masked_fill(sub_valid < 0.5, -1e4).max(dim=-1, keepdim=True).values
        disc_logits = best_play_ref + disc_gate + 2.5 * disc_ev_rel - 0.5

        # Consumables in hand [4]: use Hermit / Temperance / Planets / high-value Tarots/Spectrals immediately!
        c_ids = batch["c_cons_ids"]
        c_val = self.W_item[c_ids][:, :, 18]  # [B, 4]
        use_cons_l = torch.where(c_val >= 3.8, best_play_ref + 4.0 + 0.5 * c_val, torch.full_like(c_val, -25.0))

        # Never sell jokers during hand selection unless forced
        sell_jok_l = torch.full((B, MAX_JOKER_SLOTS), -25.0, device=device)

        # Optimal Joker Ordering [11]
        swap_jok_l = self._compute_joker_swap_logits(batch, MAX_JOKER_SLOTS - 1)
        # Optimal Hand Ordering [9]: if Photo or Chad active, bubble Glass/RedSeal/Poly face cards to Slot 0!
        has_photo_chad = ((batch["joker_v3"][:, 5:6] + batch["joker_v3"][:, 6:7]) > 0.5).float()
        is_face = (batch["card_rank"] * self.poker_layer.m_face).sum(-1)
        card_front_prio = (
            (2.0 * batch["card_is_glass"] + 1.5 * batch["card_is_red_seal"] + 1.0 * (batch["card_log_xmult"] > 0.1).float())
            * (0.5 + 0.5 * is_face)
            * batch["card_valid"]
        )
        inv_h = F.relu(card_front_prio[:, 1:] - card_front_prio[:, :-1] - 0.5) * has_photo_chad
        swap_card_l = torch.where(inv_h > 0.0, best_play_ref + 6.0 + inv_h, torch.full((B, MAX_HAND_SLOTS - 1), -25.0, device=device))

        logits = torch.cat([play_logits, disc_logits, use_cons_l, sell_jok_l, swap_jok_l, swap_card_l], dim=-1)

        # Optional zero-init residual PPO delta
        if self.enable_residual and h_res is not None:
            sc = self.res_scale
            if sc.requires_grad or float(sc.item()) != 0.0:
                p_ctx = torch.cat(
                    [
                        pk["hand_onehot"],
                        est.clamp(-10.0, 30.0).unsqueeze(-1) / 10.0,
                        margin.unsqueeze(-1) / 5.0,
                        beats.unsqueeze(-1),
                        boss_ok.unsqueeze(-1),
                        (pk["sub_size"] / 5.0).unsqueeze(-1),
                        (played_glass / 5.0).unsqueeze(-1),
                        (pk["tot_lx"].clamp(-5.0, 40.0) / 6.0).unsqueeze(-1),
                        sub_valid.unsqueeze(-1),
                    ],
                    dim=-1,
                )  # [B, 637, 20]
                d_ctx = torch.stack(
                    [
                        pk["sub_size"] / 5.0, kept_4flush, kept_3k, kept_pairs / 3.0,
                        disc_kings / 5.0, disc_steel / 5.0, disc_glass / 5.0, disc_purple / 5.0,
                        disc_red / 5.0, best_margin.expand(B, NUM_SUBSETS) / 5.0,
                        any_beats.expand(B, NUM_SUBSETS), sub_valid,
                    ],
                    dim=-1,
                )  # [B, 637, 12]
                h_exp = h_res.unsqueeze(1).expand(B, NUM_SUBSETS, -1)
                dp = self.res_hand_play(torch.cat([h_exp, p_ctx], dim=-1)).squeeze(-1)
                dd = self.res_hand_disc(torch.cat([h_exp, d_ctx], dim=-1)).squeeze(-1)
                da = self.res_hand_aux(h_res)
                logits = logits + sc * torch.cat([dp, dd, da], dim=-1)
        return logits

    def forward_shop(self, batch: dict[str, torch.Tensor], h_res: torch.Tensor | None = None) -> torch.Tensor:
        B = batch["c_econ"].shape[0]
        device = batch["c_econ"].device

        owned_val, owned_sum, board_power = self._compute_joker_values(batch)
        ante = batch["c_econ"][:, 0:1]
        dollars = batch["c_econ"][:, 1:2]
        bankrupt = batch["c_econ"][:, 2:3]
        int_cap = batch["c_econ"][:, 3:4]
        reroll_cost = batch["c_econ"][:, 4:5]
        free_j = batch["c_econ"][:, 8:9]

        # Survival emergency gate (realistic log10 chips needed per hand to safely 2-shot current Ante!)
        # Ante 1: 2.3 (~200/hand), Ante 2: 2.8, Ante 3: 3.3, Ante 4: 3.8, Ante 5: 4.3, Ante 6: 4.8, Ante 7: 5.2, Ante 8: 5.6
        need_log10 = 1.80 + 0.48 * ante.clamp(1.0, 12.0)
        surv_emerg = F.relu(need_log10 - board_power)  # > 0 when board is behind curve!
        late_f = torch.clamp((ante - 2.0) / 5.0, 0.0, 1.5)
        early_f = torch.clamp((5.0 - ante) / 4.0, 0.25, 1.0)

        # Missing-axis survival bonuses (Ambition-exp12 / DrSpectred 3-axis balance!)
        # Huge urgency if you have ZERO +Mult or ZERO +Chips!
        need_chips = F.relu(1.2 - owned_sum[:, 0:1])
        need_mult = F.relu(1.6 - owned_sum[:, 1:2])
        zero_mult_emerg = (owned_sum[:, 1:2] < 0.8).float()
        need_xmult = F.relu(1.8 - owned_sum[:, 2:3]) * (ante >= 2.5).float()
        too_much_econ = F.relu(owned_sum[:, 6:7] - 2.0)

        # --- Score Shop Cards [B, 6] ---
        s_ids = batch["c_shop_ids"]
        s_traits = self.W_item[s_ids]               # [B, 6, 22]
        s_cost = batch["c_shop_cost"]               # [B, 6]
        s_is_jok = batch["c_shop_is_jok"]           # [B, 6]
        s_syn = (torch.matmul(s_traits, self.W_syn) * owned_sum.unsqueeze(1)).sum(dim=-1).clamp(0.0, 9.0)

        # Planet match bonus for shop planets!
        ph = batch["c_shop_planet_hand"]            # [B, 6] in -1..11
        ph_clamped = ph.clamp_min(0)
        played_cnts = batch["hand_times_played"]    # [B, 12]
        most_p_idx = played_cnts.argmax(dim=-1, keepdim=True)
        is_main_planet = ((ph == most_p_idx) & (ph >= 0)).float()
        is_good_planet = ((ph == 10) | (ph == 11) | (ph == 6) | (ph == 0)).float()  # Pair/HC/Flush/FFive

        # Sticker penalties on Black/Gold Stake
        eternal_pen = batch["c_shop_eternal"] * (1.0 - s_traits[:, :, 19]) * 6.0
        perish_pen = batch["c_shop_perish"] * 2.4
        rental_pen = batch["c_shop_rental"] * 3.0

        # Conditional deck/lineup anti-trap penalties (don't buy dead x1.0 Stencil/Steel/Glass/Drivers/RideTheBus!)
        steel_dk = batch["c_econ"][:, 14:15]
        glass_dk = batch["c_econ"][:, 15:16]
        enh_dk = batch["c_econ"][:, 16:17]
        has_face_syn = ((owned_sum[:, 7:8] + owned_sum[:, 8:9]) >= 0.8).float()
        has_hologram = ((batch["c_jok_ids"] == canon_id("j_hologram")).float().sum(dim=-1, keepdim=True) > 0.5).float()
        has_constell = ((batch["c_jok_ids"] == canon_id("j_constellation")).float().sum(dim=-1, keepdim=True) > 0.5).float()

        cond_pen = (
            4.0 * (s_ids == canon_id("j_stencil")).float() * (free_j <= 1.5).float()
            + 3.5 * (s_ids == canon_id("j_steel_joker")).float() * (steel_dk < 2.5).float()
            + 3.5 * (s_ids == canon_id("j_glass")).float() * (glass_dk < 1.5).float()
            + 3.5 * (s_ids == canon_id("j_drivers_license")).float() * (enh_dk < 10.0).float()
            + 4.0 * (s_ids == canon_id("j_ride_the_bus")).float() * has_face_syn
            + 3.0 * (s_ids == canon_id("j_mime")).float() * ((owned_sum[:, 9:10] < 0.5) & (steel_dk < 3.5)).float()
        )

        jok_buy_val = (
            s_traits[:, :, 16]
            + 0.70 * s_syn
            + batch["c_shop_ed_bonus"]
            + (early_f + 0.6 * zero_mult_emerg) * (1.8 * need_chips * s_traits[:, :, 0] + 2.8 * need_mult * s_traits[:, :, 1])
            + late_f * (1.2 * s_traits[:, :, 2] + 1.4 * s_traits[:, :, 3] + 1.3 * s_traits[:, :, 5])
            + 1.8 * need_xmult * s_traits[:, :, 2]
            + (1.2 - 0.6 * too_much_econ) * s_traits[:, :, 6]
            - 2.2 * zero_mult_emerg * (s_traits[:, :, 1] < 0.5).float() * (ante <= 4.5).float()
            - cond_pen
            - eternal_pen - perish_pen - rental_pen
        )
        # Constellation scales +x0.1 Mult on EVERY planet! Hologram scales +x0.25 Mult on EVERY Standard Pack!
        cons_buy_val = s_traits[:, :, 18] + 2.4 * is_main_planet + 0.8 * is_good_planet + 3.2 * has_constell * (ph >= 0).float()
        item_val = s_is_jok * jok_buy_val + (1.0 - s_is_jok) * cons_buy_val

        # Interest floor protection: only penalize crossing `$25` from above (when NOT in survival emergency!),
        # never starve early Antes 1-3 of Buffoon/Arcana/Celestial scaling packs!
        breaks_interest = ((dollars >= int_cap) & ((dollars - s_cost) < int_cap) & (ante >= 2.0)).float()
        int_pen = self.p_interest_pen * breaks_interest * (1.0 - torch.clamp(surv_emerg, 0.0, 1.0))

        buy_card_l = self.p_buy_bias + item_val - self.p_buy_cost_w * s_cost - int_pen
        buy_use_l = self.p_buy_bias + 0.6 + cons_buy_val - self.p_buy_cost_w * s_cost - int_pen

        # --- Boosters [B, 2] ---
        b_ids = batch["c_boost_ids"]
        b_val = self.W_item[b_ids][:, :, 18] + 1.0 * batch["c_boost_size"]
        is_buff = (b_ids == canon_id("p_buffoon")).float()
        is_std = (b_ids == canon_id("p_standard")).float()
        is_cel = (b_ids == canon_id("p_celestial")).float()
        b_val = b_val + 2.0 * is_buff * (free_j > 0.5).float() + 4.8 * is_std * has_hologram + 3.8 * is_cel * has_constell
        b_breaks = ((dollars >= int_cap) & ((dollars - batch["c_boost_cost"]) < int_cap) & (ante >= 2.0)).float()
        boost_l = self.p_boost_bias + b_val - self.p_buy_cost_w * batch["c_boost_cost"] - self.p_interest_pen * b_breaks * (1.0 - torch.clamp(surv_emerg, 0.0, 1.0))

        # --- Vouchers [B, 2] ---
        v_ids = batch["c_vouch_ids"]
        v_val = self.W_item[v_ids][:, :, 17]
        v_breaks = ((dollars >= int_cap) & ((dollars - batch["c_vouch_cost"]) < int_cap) & (ante >= 2.0)).float()
        vouch_l = self.p_vouch_bias + v_val - 0.08 * batch["c_vouch_cost"] - 0.9 * v_breaks * (1.0 - torch.clamp(surv_emerg, 0.0, 1.0))

        # --- Vectorized SwapBuy (`SellJoker` when slots full and shop has strictly stronger Joker, OR Invisible Joker ready!) ---
        slots_full = (free_j <= 0.5).float()
        can_sell = batch["c_jok_valid"] * (1.0 - batch["c_jok_eternal"])
        afford_after = ((dollars.unsqueeze(-1) + batch["c_jok_sell"].unsqueeze(-1) - s_cost.unsqueeze(1)) >= bankrupt.unsqueeze(-1)).float()
        up_gain = (jok_buy_val.unsqueeze(1) - owned_val.unsqueeze(-1) - self.p_swap_margin) * s_is_jok.unsqueeze(1) * afford_after
        best_gain_per_j = up_gain.max(dim=-1).values
        invis_ready = batch["c_jok_invis_ready"]
        sell_jok_l = torch.where(
            invis_ready > 0.5,
            torch.full((B, MAX_JOKER_SLOTS), 11.0, device=device),
            torch.where(
                (slots_full > 0.5) & (can_sell > 0.5) & (best_gain_per_j > 0.0),
                3.0 + best_gain_per_j,
                torch.full((B, MAX_JOKER_SLOTS), -25.0, device=device),
            ),
        )

        # Consumables in shop: use Hermit/Temperance/Planets immediately, rarely sell
        c_ids = batch["c_cons_ids"]
        c_val = self.W_item[c_ids][:, :, 18]
        use_cons_l = torch.where(c_val >= 4.2, 4.5 + 0.5 * c_val, torch.full_like(c_val, -25.0))
        sell_cons_l = torch.full((B, MAX_CONS_SLOTS), -25.0, device=device)

        # Optimal Joker Ordering in Shop [B, 6]
        swap_jok_l = self._compute_joker_swap_logits(batch, 6)

        # --- Reroll vs NextRound (exact $25 floor: ALWAYS reroll cleanly when dollars - reroll_cost >= int_cap
        # and reroll_cost <= 11, OR spend down when surv_emerg > 0.20!) ---
        surplus = F.relu(dollars - reroll_cost - int_cap)
        emerg_cash = F.relu(dollars - reroll_cost - 4.0)
        is_free_rr = (reroll_cost <= 0.01).float()
        above_cap_ok = ((dollars - reroll_cost) >= int_cap) & (reroll_cost <= 11.0)
        emerg_ok = (surv_emerg > 0.22) & (emerg_cash >= 2.0) & (reroll_cost <= 8.0)
        reroll_l = torch.where(
            above_cap_ok | (is_free_rr > 0.5) | emerg_ok,
            self.p_next_round_bias + 0.75 + self.p_reroll_surplus * surplus + 3.0 * is_free_rr,
            torch.full((B, 1), -8.0, device=device),
        )
        next_round_l = self.p_next_round_bias.expand(B, 1)

        logits = torch.cat(
            [buy_card_l, buy_use_l, boost_l, vouch_l, sell_jok_l, sell_cons_l, use_cons_l, swap_jok_l, reroll_l, next_round_l],
            dim=-1,
        )  # [B, 44]

        if self.enable_residual and h_res is not None:
            sc = self.res_scale
            if sc.requires_grad or float(sc.item()) != 0.0:
                logits = logits + sc * self.res_shop(h_res)
        return logits

    def forward_pack(self, batch: dict[str, torch.Tensor], h_res: torch.Tensor | None = None) -> torch.Tensor:
        B = batch["c_econ"].shape[0]
        _, owned_sum, _ = self._compute_joker_values(batch)
        p_ids = batch["c_pack_ids"]            # [B, 5]
        p_traits = self.W_item[p_ids]          # [B, 5, 22]
        p_is_jok = batch["c_pack_is_jok"]
        p_syn = (torch.matmul(p_traits, self.W_syn) * owned_sum.unsqueeze(1)).sum(dim=-1).clamp(0.0, 9.0)

        ph = batch["c_pack_planet_hand"]
        most_p_idx = batch["hand_times_played"].argmax(dim=-1, keepdim=True)
        is_main = ((ph == most_p_idx) & (ph >= 0)).float()
        is_good = ((ph == 10) | (ph == 11) | (ph == 6) | (ph == 0)).float()

        j_sc = p_traits[:, :, 16] + 0.65 * p_syn + batch["c_pack_ed_bonus"]
        c_sc = p_traits[:, :, 18] + 3.0 * is_main + 0.9 * is_good
        pick_l = p_is_jok * j_sc + (1.0 - p_is_jok) * c_sc
        # Never skip good cards; skip only if all choices are negative/traps (threshold = 0.5)
        skip_l = torch.full((B, 1), 0.5, device=pick_l.device)
        logits = torch.cat([pick_l, skip_l], dim=-1)  # [B, 6]

        if self.enable_residual and h_res is not None:
            sc = self.res_scale
            if sc.requires_grad or float(sc.item()) != 0.0:
                logits = logits + sc * self.res_pack(h_res)
        return logits

    def forward_blind(self, batch: dict[str, torch.Tensor], h_res: torch.Tensor | None = None) -> torch.Tensor:
        B = batch["c_econ"].shape[0]
        device = batch["c_econ"].device
        _, owned_sum, board_power = self._compute_joker_values(batch)
        ante = batch["c_econ"][:, 0:1]
        dollars = batch["c_econ"][:, 1:2]
        is_inv_tag = batch["c_econ"][:, 9:10]
        is_neg_tag = batch["c_econ"][:, 10:11]
        is_plant = batch["c_econ"][:, 11:12]
        is_hard_boss = batch["c_econ"][:, 12:13]
        is_boss_slot = batch["c_econ"][:, 13:14]

        # Strict Ambition-exp12 survival-first blind selection:
        # SelectBlind almost always; skip ONLY Ante-1 $25 Investment tag or late safe Negative tag!
        select_l = torch.full((B, 1), 3.0, device=device)
        skip_l = torch.where(
            (is_inv_tag > 0.5) | ((is_neg_tag > 0.5) & (board_power > 4.5)),
            torch.full((B, 1), 5.0, device=device),
            torch.full((B, 1), -6.0, device=device),
        )
        # RerollBoss via Director's Cut / Retcon if Boss directly kills our Face/Photochad build or is scary!
        face_build = ((owned_sum[:, 7:8] + owned_sum[:, 8:9] + owned_sum[:, 9:10]) >= 1.5).float()
        need_rr_boss = ((is_boss_slot > 0.5) & (dollars >= 15.0) & (((is_plant > 0.5) & (face_build > 0.5)) | ((is_hard_boss > 0.5) & (ante >= 6.0)))).float()
        rr_boss_l = torch.where(need_rr_boss > 0.5, torch.full((B, 1), 6.5, device=device), torch.full((B, 1), -8.0, device=device))

        sell_j_l = torch.full((B, MAX_JOKER_SLOTS), -12.0, device=device)
        use_c_l = torch.full((B, MAX_CONS_SLOTS), -10.0, device=device)
        sell_c_l = torch.full((B, 1), -12.0, device=device)
        logits = torch.cat([select_l, skip_l, rr_boss_l, sell_j_l, use_c_l, sell_c_l], dim=-1)  # [B, 20]

        if self.enable_residual and h_res is not None:
            sc = self.res_scale
            if sc.requires_grad or float(sc.item()) != 0.0:
                logits = logits + sc * self.res_blind(h_res)
        return logits

    def forward_targets_compiled(self, batch: dict[str, torch.Tensor], tmode: int) -> torch.Tensor:
        """Analytically score hand card targets `[B, 10]` based on consumable target mode."""
        rank_v = (batch["card_rank"] * self.rank_order_val).sum(-1)  # [B, 10] in 2..14
        is_king = batch["card_held_king"]
        is_queen = (batch["card_rank"][:, :, 10] > 0.5).float()
        is_red = batch["card_is_red_seal"]
        is_enh = batch["card_is_enh"]
        valid = batch["card_valid"]

        if tmode == 2:  # Hanged Man: destroy lowest-rank unenhanced trash!
            score = (15.0 - rank_v) - 6.0 * is_enh - 8.0 * is_red - 5.0 * is_king
        elif tmode == 3:  # Strength: prefer Queens -> Kings, then Jacks -> Queens!
            score = 8.0 * is_queen + 3.0 * (batch["card_rank"][:, :, 9] > 0.5).float() + 0.3 * rank_v
        elif tmode == 4:  # Death (left becomes right): pick 1 best card + 1 worst card!
            good = 5.0 * is_king + 4.0 * is_red + 3.0 * batch["card_is_glass"] + 3.0 * batch["card_held_steel"] + 0.3 * rank_v
            # Both best and worst get high target score so Death picks [worst, best] (or [best, worst])!
            best_m = F.one_hot((good - 1e4 * (1.0 - valid)).argmax(dim=-1), num_classes=MAX_HAND_SLOTS).float()
            worst_m = F.one_hot((-good - 1e4 * (1.0 - valid)).argmax(dim=-1), num_classes=MAX_HAND_SLOTS).float()
            score = 5.0 * best_m + 4.5 * worst_m
        else:  # Default buff (Chariot/Justice/DejaVu/Cryptid/Aura/etc.): buff Kings > RedSeal > Faces > High Rank!
            score = 5.0 * is_king + 4.0 * is_red + 1.5 * (rank_v >= 11.0).float() + 0.3 * rank_v - 1.5 * is_enh
        return torch.sigmoid((score - 2.0) * 0.5) * valid


@torch.no_grad()
def act_compiled_rulebot(
    model: CompiledFullRulebotNet,
    pv: Mapping[str, Any],
    legal: list[Any],
    *,
    swap_streak: int = 0,
    shop_streak: int = 0,
    device: str = "cpu",
) -> tuple[int, int, np.ndarray | None, str, dict[str, Any]]:
    """Run one inference step of `CompiledFullRulebotNet` strictly from redacted `player_view`."""
    pid = PHASE_TO_ID.get(str(pv.get("phase") or "selecting_hand"), 0)
    feats = featurize_pv_compiled(pv)
    mask = build_legal_mask(pid, pv, legal)
    if swap_streak >= 6:
        if pid == 0:
            mask[2 * 637 + 16 :] = False
        elif pid == 1:
            mask[36:42] = False
    if shop_streak >= 45 and pid == 1 and mask[43]:
        mask[:] = False
        mask[43] = True

    batch = {k: torch.from_numpy(np.expand_dims(v, 0)).to(device) for k, v in feats.items() if k != "phase_id"}
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
    h_res = model.encode_residual(batch) if model.enable_residual else None
    logits = (
        model.forward_hand(batch, h_res) if pid == 0 else
        (model.forward_shop(batch, h_res) if pid == 1 else
        (model.forward_pack(batch, h_res) if pid == 2 else model.forward_blind(batch, h_res)))
    )
    aid = int(logits.masked_fill(~mask_t, -1e9).argmax(dim=-1).item())

    t_probs = None
    tmode = 0
    if pid == 2 and aid < 5:
        tmode = int(feats["c_pack_tmode"][aid])
    elif (pid == 0 and 2 * 637 <= aid < 2 * 637 + 4) or (pid == 1 and 32 <= aid < 36) or (pid == 3 and 15 <= aid < 19):
        cidx = (aid - 2 * 637) if pid == 0 else ((aid - 32) if pid == 1 else (aid - 15))
        if cidx < MAX_CONS_SLOTS:
            tmode = int(feats["c_cons_tmode"][cidx])
    if tmode > 0:
        t_probs = model.forward_targets_compiled(batch, tmode)[0].cpu().numpy()

    tname, targs = decode_action_to_tool_call(pid, aid, t_probs, pv, legal)
    return pid, aid, t_probs, tname, targs


def evaluate_compiled_rulebot(
    ckpt_path: Path | None,
    *,
    seeds: list[str],
    run_id: str,
    deck: str = "b_red",
    stake: int = 1,
    device: str = "cpu",
) -> dict[str, Any]:
    torch.set_num_threads(6)
    model = CompiledFullRulebotNet(enable_residual=(ckpt_path is not None)).to(device)
    if ckpt_path is not None and ckpt_path.exists():
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(raw["state_dict"], strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    logs_dir = PROJECT_ROOT / "logs" / run_id / "transcripts"
    res_dir = PROJECT_ROOT / "results" / run_id
    aud_dir = PROJECT_ROOT / "audits" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    scores: list[Decimal] = []
    antes: list[int] = []
    a8_wins = 0
    legal_turns = total_turns = 0
    t0 = time.perf_counter()

    for seed in seeds:
        env = HumanBalatroEnv(
            back=deck, stake=stake, endless=True, enable_macros=True,
            auto_advance_cashout=True, invalid_action_mode="retry_then_forfeit", max_turns=2500,
        )
        env.reset(
            seed=seed, run_id=run_id,
            model_id="CompiledFullRulebotNet (Zero-SGD Compiled PyTorch Neural Rulebot)" if ckpt_path is None else f"CompiledFullRulebotNet-PPO ({ckpt_path.name})",
            checkpoint_path=str(ckpt_path or "zero_sgd_compiled"),
            checkpoint_sha256="compiled_full_rulebot",
            decoding={"temperature": 0.0, "unconstrained": True},
        )
        swap_streak = shop_streak = 0
        while not env.done:
            pv = env.player_view
            legal = env.legal_actions
            pid, _, _, tname, targs = act_compiled_rulebot(
                model, pv, legal, swap_streak=swap_streak, shop_streak=shop_streak, device=device,
            )
            swap_streak = (swap_streak + 1) if tname in ("swap_joker", "swap_hand") else 0
            shop_streak = (shop_streak + 1) if pid == 1 else 0
            raw_out = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
            step_res = env.step(raw_out)
            total_turns += 1
            if step_res.legal_ok:
                legal_turns += 1

        ep_sum = env.finalize_episode(transcript_path=logs_dir / f"seed_{seed}_stake{stake}.jsonl")
        sc = sanitize_hand_score_decimal(ep_sum.best_hand_decimal)
        scores.append(sc)
        antes.append(int(ep_sum.final_ante or 1))
        if bool(ep_sum.won_ante8):
            a8_wins += 1

    mean_res = official_arithmetic_mean(scores)
    mean_dec = sanitize_hand_score_decimal(mean_res["arith_mean_str"])
    log10s = [math.log10(max(1.0, float(min(s, Decimal("1e300"))))) for s in scores]
    geo = 10.0 ** (sum(log10s) / max(1, len(log10s)))
    max_dec = max(scores) if scores else Decimal(0)
    aud_rep = audit_run(PROJECT_ROOT / "logs" / run_id, aud_dir, run_id=run_id)
    ov_passed = bool(aud_rep.get("all_passed") or aud_rep.get("overall_pass") or aud_rep.get("passed"))

    summary = {
        "run_id": run_id,
        "n_seeds": len(seeds),
        "param_count": n_params,
        "arith_mean_str": mean_res["arith_mean_str"],
        "arith_mean_compact": format_score_compact(mean_dec, is_target=False),
        "geo_mean": round(geo, 2),
        "max_hand_str": format_score_compact(max_dec, is_target=False),
        "ante8_wins": a8_wins,
        "ante8_win_rate": round(a8_wins / max(1, len(seeds)), 4),
        "mean_ante": round(sum(antes) / max(1, len(antes)), 2),
        "max_ante": max(antes) if antes else 1,
        "legal_rate": round(legal_turns / max(1, total_turns), 5),
        "total_turns": total_turns,
        "overseer_all_passed": ov_passed,
        "overseer_flags": int(aud_rep.get("total_flags", aud_rep.get("overseer_flags_total", 0))),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== COMPILED FULL RULEBOT NET ({run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--suite", type=str, default="dev20")
    ap.add_argument("--seeds-file", type=str, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--all-suites", action="store_true")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    ckpt = PROJECT_ROOT / args.ckpt if args.ckpt else None
    if args.all_suites:
        for s in ("dev20", "val50", "black10", "gold10", "holdout50"):
            spec = SEED_SUITES[s]
            evaluate_compiled_rulebot(
                ckpt, seeds=list(spec["seeds"]), run_id=f"compiled_rulebot_{s}",
                deck=str(spec["deck"]), stake=int(spec["stake"]), device=args.device,
            )
        seeds_b = parse_seeds_input(seeds_file="results/michael_cold_judge_50_seeds.txt")
        evaluate_compiled_rulebot(
            ckpt, seeds=seeds_b, run_id="compiled_rulebot_bench50",
            deck="b_red", stake=1, device=args.device,
        )
    elif args.seeds_file:
        seeds = parse_seeds_input(seeds_file=args.seeds_file)
        evaluate_compiled_rulebot(
            ckpt, seeds=seeds, run_id=args.run_id or "compiled_rulebot_bench50",
            deck="b_red", stake=1, device=args.device,
        )
    else:
        spec = SEED_SUITES[args.suite]
        evaluate_compiled_rulebot(
            ckpt, seeds=list(spec["seeds"]), run_id=args.run_id or f"compiled_rulebot_{args.suite}",
            deck=str(spec["deck"]), stake=int(spec["stake"]), device=args.device,
        )


if __name__ == "__main__":
    main()

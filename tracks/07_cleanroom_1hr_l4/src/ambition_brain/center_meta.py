"""Static public Balatro card metadata table for all 299 centers (100% Arena-legal).

Built directly from `jackdaw.engine.data.load("centers")` plus canonical Balatro public
card-text categories (xMult, scaling, +Mult, +Chips, economy, retrigger, copycat,
suit/hand-type synergies). Stored as a fixed constant buffer inside the neural network
so the Entity-Transformer generalizes immediately across rare Jokers, Planets, Tarots,
Spectrals, Vouchers, and Booster Packs without waiting millions of steps to memorize
each center_id from scratch.
"""

from __future__ import annotations

import math
import numpy as np
from jackdaw.engine.data import load
from jackdaw.env.observation import center_key_id

NUM_CENTER_SLOTS = 305

_HAND_ORDER = [
    "Flush Five", "Flush House", "Five of a Kind", "Straight Flush",
    "Four of a Kind", "Full House", "Flush", "Straight",
    "Three of a Kind", "Two Pair", "Pair", "High Card",
]
_HAND_TO_IDX = {h: i for i, h in enumerate(_HAND_ORDER)}

_SET_ORDER = ["Joker", "Planet", "Tarot", "Spectral", "Voucher", "Booster"]
_SET_TO_IDX = {s: i for i, s in enumerate(_SET_ORDER)}

_PACK_KINDS = ["Arcana", "Buffoon", "Celestial", "Spectral", "Standard"]
_PACK_TO_IDX = {k: i for i, k in enumerate(_PACK_KINDS)}

# Canonical public Balatro Joker mechanic tags (from printed card text)
_XMULT_JOKERS = {
    "j_acrobat", "j_ancient", "j_baron", "j_baseball", "j_blackboard",
    "j_bloodstone", "j_campfire", "j_caino", "j_card_sharp", "j_cavendish",
    "j_constellation", "j_drivers_license", "j_duo", "j_family", "j_flower_pot",
    "j_glass", "j_hit_the_road", "j_hologram", "j_idol", "j_loyalty_card",
    "j_lucky_cat", "j_madness", "j_obelisk", "j_order", "j_photograph",
    "j_ramen", "j_seeing_double", "j_steel_joker", "j_stencil", "j_throwback",
    "j_tribe", "j_triboulet", "j_trio", "j_vampire", "j_yorick",
}
_SCALING_XMULT = {
    "j_campfire", "j_caino", "j_constellation", "j_glass", "j_hit_the_road",
    "j_hologram", "j_lucky_cat", "j_madness", "j_obelisk", "j_steel_joker",
    "j_throwback", "j_vampire", "j_yorick",
}
_SCALING_MULT = {
    "j_ceremonial", "j_flash", "j_fortune_teller", "j_green_joker", "j_trousers",
    "j_red_card", "j_ride_the_bus", "j_supernova", "j_swashbuckler", "j_abstract",
    "j_bootstraps", "j_erosion",
}
_SCALING_CHIPS = {
    "j_bull", "j_castle", "j_ice_cream", "j_runner", "j_square", "j_stone",
    "j_wee", "j_blue_joker",
}
_RETRIGGER_JOKERS = {
    "j_dusk", "j_hack", "j_hanging_chad", "j_mime", "j_selzer",
    "j_sock_and_buskin",
}
_COPYCAT_JOKERS = {"j_blueprint", "j_brainstorm", "j_invisible"}
_ECON_JOKERS = {
    "j_business", "j_cloud_9", "j_delayed_grat", "j_egg", "j_faceless",
    "j_gift", "j_golden", "j_mail", "j_matador", "j_midas_mask",
    "j_reserved_parking", "j_rocket", "j_rough_gem", "j_satellite",
    "j_to_the_moon", "j_todo_list", "j_trading", "j_ticket", "j_chaos",
    "j_credit_card", "j_diet_cola", "j_egg", "j_bull", "j_bootstraps",
}
_UTILITY_GEN_JOKERS = {
    "j_cartomancer", "j_dna", "j_8_ball", "j_hallucination", "j_marble",
    "j_perkeo", "j_riff_raff", "j_seance", "j_sixth_sense", "j_space",
    "j_superposition", "j_vagabond", "j_astronomer", "j_burnt", "j_certificate",
    "j_chicot", "j_luchador", "j_mr_bones", "j_oops", "j_shortcut",
    "j_four_fingers", "j_smeared", "j_splash", "j_pareidolia", "j_ring_master",
    "j_juggler", "j_troubadour", "j_turtle_bean", "j_drunkard", "j_merry_andy",
    "j_burglar", "j_stuntman",
}
_FLAT_MULT_JOKERS = {
    "j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker",
    "j_gluttenous_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
    "j_half", "j_mystic_summit", "j_misprint", "j_raised_fist", "j_fibonacci",
    "j_even_steven", "j_scholar", "j_walkie_talkie", "j_smiley", "j_onyx_agate",
    "j_shoot_the_moon", "j_gros_michel", "j_popcorn", "j_onyx_agate", "j_abstract",
    "j_swashbuckler", "j_onyx_agate",
}
_FLAT_CHIPS_JOKERS = {
    "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty", "j_banner",
    "j_scary_face", "j_odd_todd", "j_scholar", "j_walkie_talkie", "j_hiker",
    "j_arrowhead", "j_stuntman", "j_blue_joker", "j_ice_cream", "j_bull",
}

CENTER_META_DIM = 42


def build_center_meta_table() -> np.ndarray:
    """Returns float32 array of shape (NUM_CENTER_SLOTS, CENTER_META_DIM)."""
    table = np.zeros((NUM_CENTER_SLOTS, CENTER_META_DIM), dtype=np.float32)
    centers = load("centers")

    for key, c in centers.items():
        cid = center_key_id(key)
        if cid <= 0 or cid >= NUM_CENTER_SLOTS:
            continue
        row = table[cid]
        cfg = c.get("config") if isinstance(c.get("config"), dict) else {}

        # [0..6): set one-hot (Joker, Planet, Tarot, Spectral, Voucher, Booster)
        s = c.get("set")
        if s in _SET_TO_IDX:
            row[_SET_TO_IDX[s]] = 1.0

        # [6..10): rarity one-hot (1=Common, 2=Uncommon, 3=Rare, 4=Legendary)
        rar = c.get("rarity")
        if isinstance(rar, int) and 1 <= rar <= 4:
            row[6 + (rar - 1)] = 1.0

        # [10]: normalized base cost
        cost = float(c.get("cost", 0) or 0)
        row[10] = math.log2(cost + 1.0) / 5.0

        # [11]: blueprint_compat
        row[11] = 1.0 if c.get("blueprint_compat") else 0.0

        # [12..24): target poker hand type one-hot (12 hands â€” connects Planets & Type Jokers!)
        ht = cfg.get("hand_type") or cfg.get("type")
        if isinstance(ht, str) and ht in _HAND_TO_IDX:
            row[12 + _HAND_TO_IDX[ht]] = 1.0

        # [24..29): Booster pack kind one-hot (Arcana, Buffoon, Celestial, Spectral, Standard)
        kind = c.get("kind")
        if kind in _PACK_TO_IDX:
            row[24 + _PACK_TO_IDX[kind]] = 1.0

        # [29..32): printed numeric config proxies (chips, mult, xmult)
        chips_v = float(cfg.get("t_chips", 0) or cfg.get("chips", 0) or cfg.get("bonus", 0) or 0)
        mult_v = float(cfg.get("t_mult", 0) or cfg.get("mult", 0) or 0)
        xm_v = float(cfg.get("Xmult", 0) or cfg.get("x_mult", 0) or cfg.get("h_x_mult", 0) or 0)
        row[29] = math.log2(max(chips_v, 0.0) + 1.0) / 8.0
        row[30] = math.log2(max(mult_v, 0.0) + 1.0) / 6.0
        row[31] = math.log2(max(xm_v, 1.0)) / 3.0 if xm_v > 1.0 else 0.0

        # [32..42): 10 canonical mechanic tags across Jokers, Enhancements, Tarots, Spectrals & Vouchers
        row[32] = 1.0 if (
            key in _XMULT_JOKERS
            or key in {"m_glass", "m_steel", "c_justice", "c_chariot", "c_hex", "v_observatory"}
        ) else 0.0
        row[33] = 1.0 if key in _SCALING_XMULT else 0.0
        row[34] = 1.0 if (key in _SCALING_MULT or key in {"c_black_hole"}) else 0.0
        row[35] = 1.0 if (key in _SCALING_CHIPS or key in {"c_black_hole"}) else 0.0
        row[36] = 1.0 if (
            key in _FLAT_MULT_JOKERS
            or mult_v > 0
            or key in {"m_mult", "m_lucky", "c_empress", "c_magician"}
        ) else 0.0
        row[37] = 1.0 if (
            key in _FLAT_CHIPS_JOKERS
            or chips_v > 0
            or key in {"m_bonus", "m_stone", "c_heirophant", "c_tower"}
        ) else 0.0
        row[38] = 1.0 if (key in _RETRIGGER_JOKERS or key in {"c_deja_vu"}) else 0.0
        row[39] = 1.0 if (key in _COPYCAT_JOKERS or key in {"c_death", "c_ankh", "c_cryptid", "c_fool"}) else 0.0
        row[40] = 1.0 if (
            key in _ECON_JOKERS
            or key in {
                "c_hermit", "c_temperance", "c_immolate", "c_devil", "c_talisman",
                "m_gold", "v_seed_money", "v_money_tree", "v_clearance_sale",
                "v_liquidation", "v_reroll_surplus", "v_reroll_glut",
            }
        ) else 0.0
        row[41] = 1.0 if (
            key in _UTILITY_GEN_JOKERS
            or cfg.get("mod_conv")
            or cfg.get("suit_conv")
            or key in {
                "c_soul", "c_ectoplasm", "c_aura", "c_wraith", "c_trance", "c_medium",
                "c_hanged_man", "c_strength", "c_emperor", "c_high_priestess", "c_judgement",
                "v_grabber", "v_nacho_tong", "v_antimatter", "v_overstock_norm",
                "v_overstock_plus", "v_telescope", "v_directors_cut", "v_retcon",
                "v_paint_brush", "v_palette", "v_wasteful", "v_recyclomancy",
            }
        ) else 0.0

    return table


if __name__ == "__main__":
    tbl = build_center_meta_table()
    print("center_meta_table shape:", tbl.shape, "non-zero rows:", int((tbl.sum(axis=1) > 0).sum()))
    for k in ["j_duo", "j_hologram", "j_blueprint", "j_golden", "c_jupiter", "p_buffoon_normal_1"]:
        cid = center_key_id(k)
        print(f"  {k:20s} cid={cid:3d} tags[32:42]={tbl[cid, 32:42].astype(int).tolist()}")

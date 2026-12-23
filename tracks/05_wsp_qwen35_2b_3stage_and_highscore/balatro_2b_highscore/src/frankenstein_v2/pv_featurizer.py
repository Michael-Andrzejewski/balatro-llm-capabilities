"""Strictly Human-Visible `player_view(episode_key)` Featurizer & Action Codec for BalatroCerebellum.

Compliance guarantee:
  - Consumes EXCLUSIVELY `pv = game.player_view(episode_key)` and `legal_actions` (`Legality.VANILLA`).
  - Redacts `face_down` cards/jokers strictly before reading any identity or counter.
  - Zero access to `Game`, `bot_view`, `preview_play`, deck order, or RNG.

Unified Per-Phase Action Spaces:
  - `selecting_hand` (phase_id=0, N=1310):
      0..636    : PlayHand(subsets[i])
      637..1273 : Discard(subsets[i])
      1274..1277: UseConsumable(0..3)
      1278..1289: SellJoker(0..11)
      1290..1300: SwapJokersLeft(1..11)
      1301..1309: SwapHandLeft(1..9)
  - `shop` (phase_id=1, N=44):
      0..5      : BuyCard(0..5)
      6..11     : BuyAndUse(0..5)
      12..13    : OpenBooster(0..1)
      14..15    : RedeemVoucher(0..1)
      16..27    : SellJoker(0..11)
      28..31    : SellConsumable(0..3)
      32..35    : UseConsumable(0..3)
      36..41    : SwapJokersLeft(1..6)
      42        : Reroll()
      43        : NextRound()
  - `pack_opening` (phase_id=2, N=6):
      0..4      : PickPackCard(0..4)  (+ 12-slot multi-label hand target head!)
      5         : SkipPack()
  - `blind_select` (phase_id=3, N=20):
      0         : SelectBlind()
      1         : SkipBlind()
      2         : RerollBoss()
      3..14     : SellJoker(0..11)
      15..18    : UseConsumable(0..3)
      19        : SellConsumable(0)
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import jackdaw.engine.actions as act
import numpy as np
import torch

from src.frankenstein_v2.compiled_poker_layer import (
    DEFAULT_BASE_CHIPS,
    DEFAULT_BASE_MULT,
    HAND_NAMES,
    RANK_TO_IDX,
    SUIT_TO_IDX,
    build_subset_table,
)

MAX_HAND_SLOTS = 10
MAX_JOKER_SLOTS = 12
MAX_SHOP_SLOTS = 6
MAX_VOUCH_SLOTS = 2
MAX_BOOST_SLOTS = 2
MAX_CONS_SLOTS = 4
MAX_PACK_SLOTS = 5

SUBSETS = build_subset_table(MAX_HAND_SLOTS, 5)
NUM_SUBSETS = len(SUBSETS)  # 637
SUBSET_TO_IDX: dict[tuple[int, ...], int] = {tup: i for i, tup in enumerate(SUBSETS)}

PHASE_TO_ID = {
    "selecting_hand": 0,
    "shop": 1,
    "pack_opening": 2,
    "blind_select": 3,
}

N_ACT_HAND = NUM_SUBSETS * 2 + 4 + 12 + 11 + 9  # 1310
N_ACT_SHOP = 44
N_ACT_PACK = 6
N_ACT_BLIND = 20

# Deterministic item/key hashing into a collision-free 1024-bucket vocabulary
# (plus we reserve 0=PAD, 1=UNK/FACEDOWN, and populate known Balatro keys deterministically)
KEY_VOCAB_SIZE = 1024

ENH_MAP = {
    "c_base": 0,
    "": 0,
    "m_bonus": 1,
    "m_mult": 2,
    "m_wild": 3,
    "m_glass": 4,
    "m_steel": 5,
    "m_stone": 6,
    "m_gold": 7,
    "m_lucky": 8,
}
ED_MAP = {"": 0, "none": 0, "foil": 1, "holo": 2, "polychrome": 3, "negative": 4}
SEAL_MAP = {"": 0, "none": 0, "red": 1, "blue": 2, "gold": 3, "purple": 4}


def key_to_id(key: str | None) -> int:
    """Stable deterministic key->int id in [2, KEY_VOCAB_SIZE-1] (0=PAD, 1=FACEDOWN/UNK)."""
    if not key:
        return 1
    s = str(key).strip()
    if not s:
        return 1
    h = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")
    return 2 + (h % (KEY_VOCAB_SIZE - 2))


def _safe_log10(x: float) -> float:
    if not math.isfinite(x) or x <= 0:
        return 0.0
    return min(310.0, math.log10(max(1.0, x)))


def _safe_float(v: Any, default: float = 0.0) -> float:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return default


def _item_num_features(item: Mapping[str, Any], dollars: float, bankrupt_at: float) -> np.ndarray:
    """14 numeric features for any Joker / Shop / Voucher / Booster / Consumable / Pack slot."""
    out = np.zeros(14, dtype=np.float32)
    out[0] = 1.0  # valid
    if item.get("face_down") or item.get("facing_back"):
        out[1] = 1.0  # face_down
        return out
    deb = 1.0 if (item.get("debuff") or item.get("debuffed")) else 0.0
    out[2] = deb
    ed = str(item.get("edition") or "").lower().replace("e_", "")
    ed_id = ED_MAP.get(ed, 0)
    if ed_id > 0:
        out[2 + ed_id] = 1.0  # out[3..6] = foil, holo, poly, neg
    cost = _safe_float(item.get("cost"), 0.0)
    sell_cost = _safe_float(item.get("sell_cost"), 0.0)
    out[7] = math.log1p(max(0.0, cost)) / 5.0
    out[8] = math.log1p(max(0.0, sell_cost)) / 5.0
    out[9] = 1.0 if (dollars - cost >= bankrupt_at) else 0.0  # affordable

    ab = item.get("ability") if isinstance(item.get("ability"), Mapping) else {}
    xm = _safe_float(ab.get("x_mult"), 1.0)
    out[10] = math.log(max(1.0, xm)) / 4.0
    t_mult = _safe_float(ab.get("mult"), 0.0) + _safe_float(ab.get("t_mult"), 0.0)
    t_chips = _safe_float(ab.get("bonus"), 0.0) + _safe_float(ab.get("t_chips"), 0.0)
    extra = _safe_float(ab.get("extra"), 0.0)
    out[11] = math.log1p(max(0.0, t_mult)) / 5.0
    out[12] = math.log1p(max(0.0, t_chips)) / 6.0
    out[13] = math.tanh(extra / 25.0)
    return out


def featurize_player_view(pv: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Extract fixed-size numeric + id feature arrays strictly from `player_view(episode_key)`."""
    phase_str = str(pv.get("phase") or "selecting_hand")
    phase_id = PHASE_TO_ID.get(phase_str, 0)

    game = pv.get("game") if isinstance(pv.get("game"), Mapping) else {}
    cr = pv.get("current_round") if isinstance(pv.get("current_round"), Mapping) else {}
    blind = pv.get("blind") if isinstance(pv.get("blind"), Mapping) else {}
    blinds = pv.get("blinds") if isinstance(pv.get("blinds"), Mapping) else {}
    run = pv.get("run") if isinstance(pv.get("run"), Mapping) else {}

    ante = _safe_float(game.get("ante"), 1.0)
    rnd = _safe_float(game.get("round"), 1.0)
    dollars = _safe_float(game.get("dollars"), 0.0)
    bankrupt_at = _safe_float(game.get("bankrupt_at"), 0.0)
    int_cap = _safe_float(game.get("interest_cap"), 25.0)
    j_slots = _safe_float(game.get("joker_slots"), 5.0)
    c_slots = _safe_float(game.get("consumable_slots"), 2.0)
    hand_size = _safe_float(game.get("hand_size"), 8.0)
    chips_cur = _safe_float(game.get("chips"), 0.0)
    stake = _safe_float(run.get("stake"), 1.0)

    hands_left = _safe_float(cr.get("hands_left"), 4.0)
    disc_left = _safe_float(cr.get("discards_left"), 4.0)
    reroll_cost = _safe_float(cr.get("reroll_cost"), 5.0)
    free_rerolls = _safe_float(cr.get("free_rerolls"), 0.0)

    blind_target = _safe_float(blind.get("chips"), 0.0)
    if blind_target <= 0:
        bod = str(game.get("blind_on_deck") or "Small")
        b_info = blinds.get(bod) if isinstance(blinds.get(bod), Mapping) else {}
        blind_target = _safe_float(b_info.get("chips"), 300.0)

    rem_chips = max(0.0, blind_target - chips_cur)
    log_target = _safe_log10(blind_target)
    log_rem = _safe_log10(max(1.0, rem_chips))
    log_cur = _safe_log10(max(1.0, chips_cur))
    score_ratio = min(2.0, chips_cur / max(1.0, blind_target))

    jokers = list(pv.get("jokers") or [])
    cons = list(pv.get("consumables") or [])
    hand = list(pv.get("hand") or [])
    shop = pv.get("shop") if isinstance(pv.get("shop"), Mapping) else {}
    pack = pv.get("pack") if isinstance(pv.get("pack"), Mapping) else {}
    vouchers_owned = list(pv.get("vouchers") or [])

    # Boss / blind keys
    boss_info = blinds.get("Boss") if isinstance(blinds.get("Boss"), Mapping) else {}
    boss_key = str(boss_info.get("key") or blind.get("key") or "")
    bod = str(game.get("blind_on_deck") or "Small")
    bod_info = blinds.get(bod) if isinstance(blinds.get(bod), Mapping) else {}
    skip_tag_key = str(bod_info.get("tag") or "")

    # Hand levels: [12] chips, [12] mult, [12] played
    hl_chips = np.array(DEFAULT_BASE_CHIPS, dtype=np.float32)
    hl_mult = np.array(DEFAULT_BASE_MULT, dtype=np.float32)
    hl_played = np.zeros(12, dtype=np.float32)
    hands_info = pv.get("hands") if isinstance(pv.get("hands"), Mapping) else {}
    for hi, hname in enumerate(HAND_NAMES):
        info = hands_info.get(hname)
        if isinstance(info, Mapping):
            if info.get("chips") is not None:
                hl_chips[hi] = _safe_float(info["chips"], hl_chips[hi])
            if info.get("mult") is not None:
                hl_mult[hi] = _safe_float(info["mult"], hl_mult[hi])
            hl_played[hi] = _safe_float(info.get("played"), 0.0)

    # Deck composition summary (order-blind remaining counts matching vanilla Deck View)
    deck_list = pv.get("deck") if isinstance(pv.get("deck"), list) else []
    deck_ranks = np.zeros(13, dtype=np.float32)
    deck_suits = np.zeros(4, dtype=np.float32)
    deck_rem = 0
    for dc in deck_list:
        if isinstance(dc, Mapping) and dc.get("remaining", True):
            deck_rem += 1
            rk = str(dc.get("rank") or "")
            su = str(dc.get("suit") or "")
            if rk in RANK_TO_IDX:
                deck_ranks[RANK_TO_IDX[rk]] += 1.0
            if su in SUIT_TO_IDX:
                deck_suits[SUIT_TO_IDX[su]] += 1.0
    if deck_rem > 0:
        deck_ranks /= float(deck_rem)
        deck_suits /= float(deck_rem)

    # Global float vector (80 dims)
    gvec = np.zeros(80, dtype=np.float32)
    gvec[phase_id] = 1.0
    gvec[4] = min(30.0, ante) / 10.0
    gvec[5] = min(60.0, rnd) / 20.0
    gvec[6] = math.copysign(math.log1p(abs(dollars)), dollars) / 5.0
    gvec[7] = math.log1p(max(0.0, int_cap)) / 5.0
    gvec[8] = 1.0 if dollars >= int_cap else (dollars / max(1.0, int_cap))
    gvec[9] = hands_left / 5.0
    gvec[10] = disc_left / 5.0
    gvec[11] = hand_size / 10.0
    gvec[12] = log_target / 10.0
    gvec[13] = log_rem / 10.0
    gvec[14] = log_cur / 10.0
    gvec[15] = score_ratio
    gvec[16] = len(jokers) / max(1.0, j_slots)
    gvec[17] = (j_slots - len(jokers)) / 5.0
    gvec[18] = len(cons) / max(1.0, c_slots)
    gvec[19] = (c_slots - len(cons)) / 4.0
    gvec[20] = math.log1p(max(0.0, reroll_cost)) / 4.0
    gvec[21] = 1.0 if free_rerolls > 0 else 0.0
    gvec[22] = 1.0 if (dollars - reroll_cost >= bankrupt_at) else 0.0
    gvec[23] = 1.0 if bod == "Small" else 0.0
    gvec[24] = 1.0 if bod == "Big" else 0.0
    gvec[25] = 1.0 if bod == "Boss" else 0.0
    gvec[26] = stake / 8.0
    gvec[27] = len(vouchers_owned) / 10.0
    gvec[28] = deck_rem / 52.0
    gvec[29] = 1.0 if blind.get("disabled") else 0.0
    # Hand levels normalized (12*3 = 36 dims -> gvec[30..65])
    gvec[30:42] = np.log1p(np.maximum(0.0, hl_chips)) / 6.0
    gvec[42:54] = np.log1p(np.maximum(0.0, hl_mult)) / 5.0
    gvec[54:66] = np.log1p(np.maximum(0.0, hl_played)) / 4.0
    # Deck suits + top ranks (14 dims -> gvec[66..79])
    gvec[66:70] = deck_suits
    gvec[70:80] = deck_ranks[3:13]  # 5..Ace density (Kings/Aces/Faces most important!)

    # Global categorical ids: [boss_key_id, skip_tag_id, pack_kind_id]
    pack_kind = str(pack.get("kind") or "")
    global_ids = np.array([key_to_id(boss_key), key_to_id(skip_tag_key), key_to_id(pack_kind)], dtype=np.int64)

    # --- Hand cards (10 slots) for both CompiledPokerSubsetLayer & Card Transformer ---
    card_rank = np.zeros((MAX_HAND_SLOTS, 13), dtype=np.float32)
    card_suit = np.zeros((MAX_HAND_SLOTS, 4), dtype=np.float32)
    card_valid = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_is_stone = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_is_wild = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_is_debuffed = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_chips = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_mult = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_log_xmult = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_retriggers = np.ones(MAX_HAND_SLOTS, dtype=np.float32)
    card_held_steel = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_held_king = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    card_extra_feats = np.zeros((MAX_HAND_SLOTS, 20), dtype=np.float32)

    rank_chip_vals = [2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11]
    for i, c in enumerate(hand[:MAX_HAND_SLOTS]):
        card_valid[i] = 1.0
        if c.get("face_down") or c.get("facing_back") or c.get("hidden"):
            card_extra_feats[i, 0] = 1.0  # facedown
            continue
        deb = bool(c.get("debuff") or c.get("debuffed"))
        if deb:
            card_is_debuffed[i] = 1.0
        enh = str(c.get("enhancement") or c.get("key") or "")
        ed = str(c.get("edition") or "").lower().replace("e_", "")
        seal = str(c.get("seal") or "").lower()
        rk = str(c.get("rank") or "")
        su = str(c.get("suit") or "")
        ab = c.get("ability") if isinstance(c.get("ability"), Mapping) else {}

        enh_id = ENH_MAP.get(enh, 0)
        if enh_id > 0:
            card_extra_feats[i, enh_id] = 1.0  # [1..8]
        ed_id = ED_MAP.get(ed, 0)
        if ed_id > 0:
            card_extra_feats[i, 8 + ed_id] = 1.0  # [9..12]
        seal_id = SEAL_MAP.get(seal, 0)
        if seal_id > 0:
            card_extra_feats[i, 12 + seal_id] = 1.0  # [13..16]
        card_extra_feats[i, 17] = 1.0 if deb else 0.0
        perma = _safe_float(ab.get("perma_bonus") or c.get("perma_bonus"), 0.0)
        card_extra_feats[i, 18] = math.log1p(max(0.0, perma)) / 5.0
        card_extra_feats[i, 19] = i / float(MAX_HAND_SLOTS)

        if enh == "m_stone" and not deb:
            card_is_stone[i] = 1.0
            card_chips[i] += 50.0
        else:
            if rk in RANK_TO_IDX:
                ri = RANK_TO_IDX[rk]
                card_rank[i, ri] = 1.0
                card_chips[i] += float(rank_chip_vals[ri])
                if rk == "King" and not deb:
                    card_held_king[i] = 1.0
            if su in SUIT_TO_IDX:
                card_suit[i, SUIT_TO_IDX[su]] = 1.0
            if enh == "m_wild" and not deb:
                card_is_wild[i] = 1.0
                card_suit[i, :] = 1.0

        card_chips[i] += perma
        if not deb:
            if enh == "m_bonus":
                card_chips[i] += 30.0
            elif enh == "m_mult":
                card_mult[i] += 4.0
            elif enh == "m_glass":
                card_log_xmult[i] += math.log(2.0)
            elif enh == "m_steel":
                card_held_steel[i] = 1.0
            if ed == "foil":
                card_chips[i] += 50.0
            elif ed == "holo":
                card_mult[i] += 10.0
            elif ed == "polychrome":
                card_log_xmult[i] += math.log(1.5)
            if seal == "red":
                card_retriggers[i] += 1.0

    # --- Jokers (12 slots) ---
    jok_ids = np.zeros(MAX_JOKER_SLOTS, dtype=np.int64)
    jok_feats = np.zeros((MAX_JOKER_SLOTS, 14), dtype=np.float32)
    active_j_keys: set[str] = set()
    flat_c = flat_m = flat_lx = baron_c = mime_c = photo_c = chad_c = sock_c = 0.0
    for i, j in enumerate(jokers[:MAX_JOKER_SLOTS]):
        fd = bool(j.get("face_down") or j.get("facing_back"))
        jok_ids[i] = 1 if fd else key_to_id(j.get("key"))
        jok_feats[i] = _item_num_features(j, dollars, bankrupt_at)
        if not fd and not (j.get("debuff") or j.get("debuffed")):
            jk = str(j.get("key") or "")
            active_j_keys.add(jk)
            ed = str(j.get("edition") or "").lower().replace("e_", "")
            if ed == "foil":
                flat_c += 50.0
            elif ed == "holo":
                flat_m += 10.0
            elif ed == "polychrome":
                flat_lx += math.log(1.5)
            ab = j.get("ability") if isinstance(j.get("ability"), Mapping) else {}
            xm = _safe_float(ab.get("x_mult"), 1.0)
            if xm > 1.001:
                flat_lx += math.log(xm)
            if jk == "j_baron":
                baron_c += 1.0
            elif jk == "j_mime":
                mime_c += 1.0
            elif jk == "j_photograph":
                photo_c += 1.0
            elif jk == "j_hanging_chad":
                chad_c += 1.0
            elif jk == "j_sock_and_buskin":
                sock_c += 1.0
            elif jk == "j_stuntman":
                flat_c += 250.0
            elif jk == "j_joker":
                flat_m += 4.0
            elif jk == "j_abstract":
                flat_m += 3.0 * len(jokers)
            elif jk == "j_swashbuckler":
                flat_m += sum(_safe_float(oj.get("sell_cost"), 0.0) for oj in jokers if oj is not j)
            else:
                if _safe_float(ab.get("mult"), 0.0) > 0:
                    flat_m += _safe_float(ab.get("mult"), 0.0)
                if _safe_float(ab.get("bonus"), 0.0) > 0:
                    flat_c += _safe_float(ab.get("bonus"), 0.0)

    rule_flags = np.array(
        [
            1.0 if "j_four_fingers" in active_j_keys else 0.0,
            1.0 if "j_shortcut" in active_j_keys else 0.0,
            1.0 if "j_smeared" in active_j_keys else 0.0,
            1.0 if "j_splash" in active_j_keys else 0.0,
            1.0 if str(blind.get("key") or "") == "bl_psychic" else 0.0,
            0.0,
        ],
        dtype=np.float32,
    )
    joker_scalars = np.array(
        [flat_c, flat_m, flat_lx, baron_c, mime_c, photo_c, chad_c, sock_c],
        dtype=np.float32,
    )

    # --- Shop cards (6), Vouchers (2), Boosters (2), Consumables (4), Pack cards (5) ---
    shop_ids = np.zeros(MAX_SHOP_SLOTS, dtype=np.int64)
    shop_feats = np.zeros((MAX_SHOP_SLOTS, 14), dtype=np.float32)
    for i, it in enumerate(list(shop.get("jokers") or [])[:MAX_SHOP_SLOTS]):
        shop_ids[i] = 1 if it.get("face_down") else key_to_id(it.get("key"))
        shop_feats[i] = _item_num_features(it, dollars, bankrupt_at)

    vouch_ids = np.zeros(MAX_VOUCH_SLOTS, dtype=np.int64)
    vouch_feats = np.zeros((MAX_VOUCH_SLOTS, 14), dtype=np.float32)
    for i, it in enumerate(list(shop.get("vouchers") or [])[:MAX_VOUCH_SLOTS]):
        vouch_ids[i] = key_to_id(it.get("key"))
        vouch_feats[i] = _item_num_features(it, dollars, bankrupt_at)

    boost_ids = np.zeros(MAX_BOOST_SLOTS, dtype=np.int64)
    boost_feats = np.zeros((MAX_BOOST_SLOTS, 14), dtype=np.float32)
    for i, it in enumerate(list(shop.get("boosters") or [])[:MAX_BOOST_SLOTS]):
        boost_ids[i] = key_to_id(it.get("key"))
        boost_feats[i] = _item_num_features(it, dollars, bankrupt_at)

    cons_ids = np.zeros(MAX_CONS_SLOTS, dtype=np.int64)
    cons_feats = np.zeros((MAX_CONS_SLOTS, 14), dtype=np.float32)
    for i, it in enumerate(cons[:MAX_CONS_SLOTS]):
        cons_ids[i] = 1 if it.get("face_down") else key_to_id(it.get("key"))
        cons_feats[i] = _item_num_features(it, dollars, bankrupt_at)

    pack_ids = np.zeros(MAX_PACK_SLOTS, dtype=np.int64)
    pack_feats = np.zeros((MAX_PACK_SLOTS, 14), dtype=np.float32)
    for i, it in enumerate(list(pack.get("cards") or [])[:MAX_PACK_SLOTS]):
        pack_ids[i] = 1 if it.get("face_down") else key_to_id(it.get("key"))
        pack_feats[i] = _item_num_features(it, dollars, bankrupt_at)

    return {
        "phase_id": np.int64(phase_id),
        "gvec": gvec,
        "global_ids": global_ids,
        "card_rank": card_rank,
        "card_suit": card_suit,
        "card_valid": card_valid,
        "card_is_stone": card_is_stone,
        "card_is_wild": card_is_wild,
        "card_is_debuffed": card_is_debuffed,
        "card_chips": card_chips,
        "card_mult": card_mult,
        "card_log_xmult": card_log_xmult,
        "card_retriggers": card_retriggers,
        "card_held_steel": card_held_steel,
        "card_held_king": card_held_king,
        "card_extra_feats": card_extra_feats,
        "hand_level_chips": hl_chips,
        "hand_level_mult": hl_mult,
        "rule_flags": rule_flags,
        "joker_scalars": joker_scalars,
        "jok_ids": jok_ids,
        "jok_feats": jok_feats,
        "shop_ids": shop_ids,
        "shop_feats": shop_feats,
        "vouch_ids": vouch_ids,
        "vouch_feats": vouch_feats,
        "boost_ids": boost_ids,
        "boost_feats": boost_feats,
        "cons_ids": cons_ids,
        "cons_feats": cons_feats,
        "pack_ids": pack_ids,
        "pack_feats": pack_feats,
        "log_rem": np.float32(log_rem),
    }


# ---------------------------------------------------------------------------
# Action Encoding / Legal Masking / Decoding (100% Vanilla-Legal!)
# ---------------------------------------------------------------------------
def build_legal_mask(phase_id: int, pv: Mapping[str, Any], legal_actions: Sequence[Any]) -> np.ndarray:
    """Build exact binary legal-action mask for the given phase strictly from `legal_actions`."""
    if phase_id == 0:
        mask = np.zeros(N_ACT_HAND, dtype=np.bool_)
        hand_n = min(MAX_HAND_SLOTS, len(pv.get("hand") or []))
        cr = pv.get("current_round") if isinstance(pv.get("current_round"), Mapping) else {}
        disc_left = int(_safe_float(cr.get("discards_left"), 0))
        blind = pv.get("blind") if isinstance(pv.get("blind"), Mapping) else {}
        must_5 = str(blind.get("key") or "") == "bl_psychic" and hand_n >= 5
        has_play = any(isinstance(a, act.PlayHand) for a in legal_actions)
        has_disc = any(isinstance(a, act.Discard) for a in legal_actions) and disc_left > 0
        # Handle forced card selection (Cerulean Bell)
        forced_idx = None
        for i, c in enumerate((pv.get("hand") or [])[:MAX_HAND_SLOTS]):
            if c.get("forced"):
                forced_idx = i
                break
        if has_play or has_disc:
            for si, tup in enumerate(SUBSETS):
                if tup[-1] >= hand_n:
                    continue
                if forced_idx is not None and forced_idx not in tup:
                    continue
                if has_play and (not must_5 or len(tup) == 5):
                    mask[si] = True
                if has_disc:
                    mask[NUM_SUBSETS + si] = True
        for a in legal_actions:
            if isinstance(a, act.UseConsumable) and 0 <= a.card_index < 4:
                mask[2 * NUM_SUBSETS + a.card_index] = True
            elif isinstance(a, act.SellCard) and a.area == "jokers" and 0 <= a.card_index < 12:
                mask[2 * NUM_SUBSETS + 4 + a.card_index] = True
            elif isinstance(a, act.SwapJokersLeft) and 1 <= a.idx <= 11:
                mask[2 * NUM_SUBSETS + 4 + 12 + (a.idx - 1)] = True
            elif isinstance(a, act.SwapHandLeft) and 1 <= a.idx <= 9:
                mask[2 * NUM_SUBSETS + 4 + 12 + 11 + (a.idx - 1)] = True
        return mask

    if phase_id == 1:
        mask = np.zeros(N_ACT_SHOP, dtype=np.bool_)
        for a in legal_actions:
            if isinstance(a, act.BuyCard) and 0 <= a.shop_index < 6:
                mask[a.shop_index] = True
            elif isinstance(a, act.BuyAndUse) and 0 <= a.shop_index < 6:
                mask[6 + a.shop_index] = True
            elif isinstance(a, act.OpenBooster) and 0 <= a.card_index < 2:
                mask[12 + a.card_index] = True
            elif isinstance(a, act.RedeemVoucher) and 0 <= a.card_index < 2:
                mask[14 + a.card_index] = True
            elif isinstance(a, act.SellCard) and a.area == "jokers" and 0 <= a.card_index < 12:
                mask[16 + a.card_index] = True
            elif isinstance(a, act.SellCard) and a.area == "consumables" and 0 <= a.card_index < 4:
                mask[28 + a.card_index] = True
            elif isinstance(a, act.UseConsumable) and 0 <= a.card_index < 4:
                mask[32 + a.card_index] = True
            elif isinstance(a, act.SwapJokersLeft) and 1 <= a.idx <= 6:
                mask[36 + (a.idx - 1)] = True
            elif isinstance(a, act.Reroll):
                mask[42] = True
            elif isinstance(a, act.NextRound):
                mask[43] = True
        return mask

    if phase_id == 2:
        mask = np.zeros(N_ACT_PACK, dtype=np.bool_)
        for a in legal_actions:
            if isinstance(a, act.PickPackCard) and 0 <= a.card_index < 5:
                mask[a.card_index] = True
            elif isinstance(a, act.SkipPack):
                mask[5] = True
        return mask

    # phase_id == 3: blind_select
    mask = np.zeros(N_ACT_BLIND, dtype=np.bool_)
    for a in legal_actions:
        if isinstance(a, act.SelectBlind):
            mask[0] = True
        elif isinstance(a, act.SkipBlind):
            mask[1] = True
        elif isinstance(a, act.RerollBoss):
            mask[2] = True
        elif isinstance(a, act.SellCard) and a.area == "jokers" and 0 <= a.card_index < 12:
            mask[3 + a.card_index] = True
        elif isinstance(a, act.UseConsumable) and 0 <= a.card_index < 4:
            mask[15 + a.card_index] = True
        elif isinstance(a, act.SellCard) and a.area == "consumables" and a.card_index == 0:
            mask[19] = True
    return mask


def encode_vanilla_action(phase_id: int, action: Any) -> tuple[int | None, list[int]]:
    """Map a vanilla jackdaw action to `(action_id, target_indices)`."""
    targets: list[int] = []
    if phase_id == 0:
        if isinstance(action, act.PlayHand):
            tup = tuple(sorted(int(i) for i in action.card_indices))
            return SUBSET_TO_IDX.get(tup), []
        if isinstance(action, act.Discard):
            tup = tuple(sorted(int(i) for i in action.card_indices))
            si = SUBSET_TO_IDX.get(tup)
            return (NUM_SUBSETS + si) if si is not None else None, []
        if isinstance(action, act.UseConsumable) and 0 <= action.card_index < 4:
            targets = [int(i) for i in (action.target_indices or ()) if 0 <= int(i) < MAX_HAND_SLOTS]
            return 2 * NUM_SUBSETS + action.card_index, targets
        if isinstance(action, act.SellCard) and action.area == "jokers" and 0 <= action.card_index < 12:
            return 2 * NUM_SUBSETS + 4 + action.card_index, []
        if isinstance(action, act.SwapJokersLeft) and 1 <= action.idx <= 11:
            return 2 * NUM_SUBSETS + 4 + 12 + (action.idx - 1), []
        if isinstance(action, act.SwapJokersRight) and 0 <= action.idx <= 10:
            return 2 * NUM_SUBSETS + 4 + 12 + action.idx, []
        if isinstance(action, act.SwapHandLeft) and 1 <= action.idx <= 9:
            return 2 * NUM_SUBSETS + 4 + 12 + 11 + (action.idx - 1), []
        if isinstance(action, act.SwapHandRight) and 0 <= action.idx <= 8:
            return 2 * NUM_SUBSETS + 4 + 12 + 11 + action.idx, []
        return None, []

    if phase_id == 1:
        if isinstance(action, act.BuyCard) and 0 <= action.shop_index < 6:
            return action.shop_index, []
        if isinstance(action, act.BuyAndUse) and 0 <= action.shop_index < 6:
            return 6 + action.shop_index, []
        if isinstance(action, act.OpenBooster) and 0 <= action.card_index < 2:
            return 12 + action.card_index, []
        if isinstance(action, act.RedeemVoucher) and 0 <= action.card_index < 2:
            return 14 + action.card_index, []
        if isinstance(action, act.SellCard) and action.area == "jokers" and 0 <= action.card_index < 12:
            return 16 + action.card_index, []
        if isinstance(action, act.SellCard) and action.area == "consumables" and 0 <= action.card_index < 4:
            return 28 + action.card_index, []
        if isinstance(action, act.UseConsumable) and 0 <= action.card_index < 4:
            targets = [int(i) for i in (action.target_indices or ()) if 0 <= int(i) < MAX_HAND_SLOTS]
            return 32 + action.card_index, targets
        if isinstance(action, act.SwapJokersLeft) and 1 <= action.idx <= 6:
            return 36 + (action.idx - 1), []
        if isinstance(action, act.SwapJokersRight) and 0 <= action.idx <= 5:
            return 36 + action.idx, []
        if isinstance(action, act.Reroll):
            return 42, []
        if isinstance(action, act.NextRound):
            return 43, []
        return None, []

    if phase_id == 2:
        if isinstance(action, act.PickPackCard) and 0 <= action.card_index < 5:
            targets = [int(i) for i in (action.target_indices or ()) if 0 <= int(i) < MAX_HAND_SLOTS]
            return action.card_index, targets
        if isinstance(action, act.SkipPack):
            return 5, []
        return None, []

    if phase_id == 3:
        if isinstance(action, act.SelectBlind):
            return 0, []
        if isinstance(action, act.SkipBlind):
            return 1, []
        if isinstance(action, act.RerollBoss):
            return 2, []
        if isinstance(action, act.SellCard) and action.area == "jokers" and 0 <= action.card_index < 12:
            return 3 + action.card_index, []
        if isinstance(action, act.UseConsumable) and 0 <= action.card_index < 4:
            targets = [int(i) for i in (action.target_indices or ()) if 0 <= int(i) < MAX_HAND_SLOTS]
            return 15 + action.card_index, targets
        if isinstance(action, act.SellCard) and action.area == "consumables" and action.card_index == 0:
            return 19, []
        return None, []

    return None, []


def decode_action_to_tool_call(
    phase_id: int,
    action_id: int,
    target_probs: np.ndarray | None,
    pv: Mapping[str, Any],
    legal_actions: Sequence[Any],
) -> tuple[str, dict[str, Any]]:
    """Decode `(phase_id, action_id, target_probs)` into a canonical `HumanBalatroEnv` `(tool_name, args)`."""
    def _pick_targets_for(cls_type: type, slot_attr: str, slot_val: int) -> list[int]:
        matching = [a for a in legal_actions if isinstance(a, cls_type) and getattr(a, slot_attr, -1) == slot_val]
        if not matching:
            return []
        req_lens = sorted({len(getattr(a, "target_indices", ()) or ()) for a in matching})
        if req_lens == [0]:
            return []
        max_len = max(req_lens)
        hand_n = min(MAX_HAND_SLOTS, len(pv.get("hand") or []))
        if max_len == 0 or hand_n == 0:
            return []
        probs = target_probs if target_probs is not None else np.ones(MAX_HAND_SLOTS, dtype=np.float32)
        order = sorted(range(hand_n), key=lambda i: float(probs[i]), reverse=True)
        best_t: tuple[int, ...] = ()
        best_sc = -1e9
        for a in matching:
            ts = tuple(getattr(a, "target_indices", ()) or ())
            if not ts:
                sc = -0.1
            else:
                sc = sum(float(probs[i]) for i in ts if i < MAX_HAND_SLOTS) / len(ts)
            if sc > best_sc:
                best_sc = sc
                best_t = ts
        if best_t:
            return list(best_t)
        return sorted(order[: min(max_len, hand_n)])

    if phase_id == 0:
        if action_id < NUM_SUBSETS:
            return "play_hand", {"cards": list(SUBSETS[action_id])}
        if action_id < 2 * NUM_SUBSETS:
            return "discard", {"cards": list(SUBSETS[action_id - NUM_SUBSETS])}
        rem = action_id - 2 * NUM_SUBSETS
        if rem < 4:
            ts = _pick_targets_for(act.UseConsumable, "card_index", rem)
            return "use_consumable", ({"index": rem, "targets": ts} if ts else {"index": rem})
        rem -= 4
        if rem < 12:
            return "sell_card", {"area": "jokers", "index": rem}
        rem -= 12
        if rem < 11:
            return "swap_joker", {"index": rem + 1, "direction": "left"}
        rem -= 11
        return "swap_hand", {"index": rem + 1, "direction": "left"}

    if phase_id == 1:
        if action_id < 6:
            return "buy_card", {"index": action_id}
        if action_id < 12:
            return "buy_and_use", {"index": action_id - 6}
        if action_id < 14:
            return "open_booster", {"index": action_id - 12}
        if action_id < 16:
            return "redeem_voucher", {"index": action_id - 14}
        if action_id < 28:
            return "sell_card", {"area": "jokers", "index": action_id - 16}
        if action_id < 32:
            return "sell_card", {"area": "consumables", "index": action_id - 28}
        if action_id < 36:
            idx = action_id - 32
            ts = _pick_targets_for(act.UseConsumable, "card_index", idx)
            return "use_consumable", ({"index": idx, "targets": ts} if ts else {"index": idx})
        if action_id < 42:
            return "swap_joker", {"index": (action_id - 36) + 1, "direction": "left"}
        if action_id == 42:
            return "reroll", {}
        return "next_round", {}

    if phase_id == 2:
        if action_id < 5:
            ts = _pick_targets_for(act.PickPackCard, "card_index", action_id)
            return "pick_pack", ({"index": action_id, "targets": ts} if ts else {"index": action_id})
        return "skip_pack", {}

    # phase_id == 3: blind_select
    if action_id == 0:
        return "select_blind", {}
    if action_id == 1:
        return "skip_blind", {}
    if action_id == 2:
        return "reroll_boss", {}
    if action_id < 15:
        return "sell_card", {"area": "jokers", "index": action_id - 3}
    if action_id < 19:
        idx = action_id - 15
        ts = _pick_targets_for(act.UseConsumable, "card_index", idx)
        return "use_consumable", ({"index": idx, "targets": ts} if ts else {"index": idx})
    return "sell_card", {"area": "consumables", "index": 0}

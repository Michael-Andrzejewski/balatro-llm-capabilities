"""Ultra-fast Pure-RL Entity-Transformer + Action-Conditioned Scoring Policy for Balatro (v5).

Upgrades in v5 (100% backward-compatible with v1..v4 checkpoints + lossless warm-start!):
  - Exact `round_played` (12 binary flags of poker hand types played this round) + exact
    public Boss-Blind rule mechanics (`The Eye`, `The Mouth`, `The Psychic`, `The Flint`)
    and `Card Sharp` (X3 Mult on repeat hand) inside `DenseBmmSubsetFeaturizer`!
  - Forbidden hands on The Eye / The Mouth / The Psychic automatically zero out `tot_est`
    and `will_clear` even on Step 0 of warm-starting!
  - `load_weights_flexible` supports lossless zero-initialized expansion when warm-starting
    v5 directly from a trained v4 checkpoint!

100% Arena-legal: zero simulator lookahead, zero hidden information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ambition_brain.center_meta import CENTER_META_DIM, NUM_CENTER_SLOTS, build_center_meta_table

NUM_ACTION_TYPES = 23
NUM_ACTION_TYPES_V8 = 24  # adds action_type 23 = atomic SwapBuyJoker(sell_j, buy_s)
SWAP_BUY_ACTION_TYPE = 23
DECK_FEAT_DIM = 18
NUM_CENTER_KEYS = NUM_CENTER_SLOTS  # 305
NUM_BLIND_KEYS = 32

# Exact BLIND_KEY_TO_ID indices (verified from jackdaw.engine.data.load("blinds"))
BLIND_ID_EYE = 4
BLIND_ID_FLINT = 11
BLIND_ID_MOUTH = 18
BLIND_ID_NEEDLE = 19
BLIND_ID_PLANT = 22
BLIND_ID_PSYCHIC = 23

# Exact center_key_id indices (verified live from jackdaw.env.observation.center_key_id)
CENTER_ID_BARON = 82
CENTER_ID_BLUEPRINT = 87
CENTER_ID_BRAINSTORM = 89
CENTER_ID_BURGLAR = 91
CENTER_ID_CAMPFIRE = 95
CENTER_ID_CARD_SHARP = 96
CENTER_ID_CAVENDISH = 99
CENTER_ID_CHAOS = 102
CENTER_ID_CLOUD_9 = 105
CENTER_ID_CONSTELLATION = 106
CENTER_ID_DNA = 113
CENTER_ID_DUSK = 118
CENTER_ID_EGG = 119
CENTER_ID_GIFT = 129
CENTER_ID_GLASS_JOKER = 130
CENTER_ID_GOLDEN = 132
CENTER_ID_HACK = 136
CENTER_ID_HANGING_CHAD = 139
CENTER_ID_HOLOGRAM = 142
CENTER_ID_IDOL = 144
CENTER_ID_INVISIBLE = 145
CENTER_ID_LUCKY_CAT = 151
CENTER_ID_MAIL = 155
CENTER_ID_MIME = 160
CENTER_ID_OBELISK = 164
CENTER_ID_PERKEO = 170
CENTER_ID_PHOTOGRAPH = 171
CENTER_ID_RED_CARD = 175
CENTER_ID_RIDE_THE_BUS = 177
CENTER_ID_ROCKET = 180
CENTER_ID_SOCK_BUSKIN = 195
CENTER_ID_SQUARE = 198
CENTER_ID_STEEL_JOKER = 199
CENTER_ID_TICKET = 207
CENTER_ID_TRADING = 210
CENTER_ID_TRIBOULET = 212
CENTER_ID_TROUBADOUR = 214
CENTER_ID_VAMPIRE = 218
CENTER_ID_WEE = 220

# Endless deck-fixing Tarots/Spectrals (Chariot, Death, Deja Vu, Hanged Man, Justice, Strength)
ENDLESS_DECKFIX_CIDS = (22, 24, 25, 35, 44, 59)

# DrSpectred v9 verified lookup tables (all IDs verified live against jackdaw 1.3.0)
# Premium deck-fix & econ consumables: Chariot(22), Cryptid(23), Death(24), DejaVu(25), Devil(26),
# Ectoplasm(28), Fool(33), HangedMan(35), Hermit(37), Immolate(40), Justice(44), Medium(48),
# Strength(59), Temperance(62), Trance(64)
DRSPECTRED_PREMIUM_CONS: dict[int, float] = {
    22: 0.85,  # c_chariot (Steel)
    23: 1.00,  # c_cryptid
    24: 1.00,  # c_death
    25: 1.00,  # c_deja_vu (Red Seal)
    26: 0.75,  # c_devil (Gold)
    28: 0.85,  # c_ectoplasm
    33: 0.85,  # c_fool
    35: 0.95,  # c_hanged_man
    37: 0.95,  # c_hermit
    40: 1.00,  # c_immolate
    44: 0.90,  # c_justice (Glass)
    48: 0.95,  # c_medium (Purple Seal)
    59: 0.75,  # c_strength
    62: 0.90,  # c_temperance
    64: 0.95,  # c_trance (Blue Seal)
}
CENTER_ID_WHEEL_OF_FORTUNE = 67

# DrSpectred S/A-tier Voucher center_key_id -> static shop valuation signal
DRSPECTRED_VOUCHER_CID_VAL: dict[int, float] = {
    268: 1.00,  # v_antimatter
    269: 0.55,  # v_blank
    270: 0.85,  # v_clearance_sale
    271: 0.55,  # v_crystal_ball
    272: 0.80,  # v_directors_cut
    274: 0.90,  # v_grabber
    275: 0.55,  # v_hieroglyph
    278: 0.90,  # v_liquidation
    280: 0.90,  # v_money_tree
    281: 0.95,  # v_nacho_tong
    282: 0.55,  # v_observatory
    283: 0.80,  # v_omen_globe
    284: 0.85,  # v_overstock_norm
    285: 0.95,  # v_overstock_plus
    286: 0.90,  # v_paint_brush
    287: 1.00,  # v_palette
    289: -0.35,  # v_planet_merchant (Endless trap)
    290: -0.45,  # v_planet_tycoon (Endless trap)
    291: 0.65,  # v_recyclomancy
    292: 0.90,  # v_reroll_glut
    293: 0.85,  # v_reroll_surplus
    294: 1.00,  # v_retcon
    295: 0.85,  # v_seed_money
    296: 0.60,  # v_tarot_merchant
    297: 0.65,  # v_tarot_tycoon
    298: 0.55,  # v_telescope
    299: 0.65,  # v_wasteful
}

# Exact 32-element PBRS weights matching global_obs[90:122] (verified live alphabetical v_antimatter..v_wasteful)
VOUCHER_OBS_PBRS_WEIGHTS: tuple[float, ...] = (
    1.20,  # 0: v_antimatter
    0.45,  # 1: v_blank
    0.75,  # 2: v_clearance_sale
    0.45,  # 3: v_crystal_ball
    0.70,  # 4: v_directors_cut
    0.15,  # 5: v_glow_up
    0.85,  # 6: v_grabber
    0.45,  # 7: v_hieroglyph
    0.10,  # 8: v_hone
    0.10,  # 9: v_illusion
    0.85,  # 10: v_liquidation
    -0.30, # 11: v_magic_trick (deck bloat trap!)
    0.85,  # 12: v_money_tree
    0.90,  # 13: v_nacho_tong
    0.45,  # 14: v_observatory
    0.70,  # 15: v_omen_globe
    0.80,  # 16: v_overstock_norm
    0.90,  # 17: v_overstock_plus
    0.85,  # 18: v_paint_brush
    1.00,  # 19: v_palette
    0.25,  # 20: v_petroglyph
    -0.45, # 21: v_planet_merchant (Endless trap!)
    -0.55, # 22: v_planet_tycoon (Endless trap!)
    0.55,  # 23: v_recyclomancy
    0.85,  # 24: v_reroll_glut
    0.75,  # 25: v_reroll_surplus
    1.10,  # 26: v_retcon
    0.75,  # 27: v_seed_money
    0.50,  # 28: v_tarot_merchant
    0.55,  # 29: v_tarot_tycoon
    0.45,  # 30: v_telescope
    0.55,  # 31: v_wasteful
)

# DrSpectred S/A-tier Joker PBRS & shop-signal weights (econ, scaling, xMult, copiers, Endless anchors)
DRSPECTRED_JOKER_TIER: dict[int, float] = {
    CENTER_ID_BLUEPRINT: 1.00,
    CENTER_ID_BRAINSTORM: 1.00,
    CENTER_ID_PERKEO: 1.00,
    CENTER_ID_TRIBOULET: 0.95,
    CENTER_ID_HOLOGRAM: 0.85,
    CENTER_ID_CONSTELLATION: 0.80,
    CENTER_ID_MAIL: 0.80,
    CENTER_ID_TRADING: 0.80,
    CENTER_ID_TICKET: 0.80,
    CENTER_ID_DNA: 0.80,
    CENTER_ID_INVISIBLE: 0.80,
    CENTER_ID_CAMPFIRE: 0.75,
    CENTER_ID_LUCKY_CAT: 0.75,
    CENTER_ID_HANGING_CHAD: 0.75,
    CENTER_ID_PHOTOGRAPH: 0.70,
    CENTER_ID_CAVENDISH: 0.85,
    CENTER_ID_BARON: 0.75,
    CENTER_ID_MIME: 0.70,
    CENTER_ID_IDOL: 0.65,
    CENTER_ID_SOCK_BUSKIN: 0.70,
    CENTER_ID_RED_CARD: 0.65,
    CENTER_ID_RIDE_THE_BUS: 0.65,
    CENTER_ID_WEE: 0.65,
    CENTER_ID_SQUARE: 0.55,
    CENTER_ID_BURGLAR: 0.60,
    CENTER_ID_OBELISK: 0.60,
    CENTER_ID_HACK: 0.55,
    CENTER_ID_DUSK: 0.55,
    CENTER_ID_STEEL_JOKER: 0.55,
    CENTER_ID_GLASS_JOKER: 0.55,
    CENTER_ID_VAMPIRE: 0.55,
    CENTER_ID_GOLDEN: 0.45,
    CENTER_ID_ROCKET: 0.55,
    CENTER_ID_CLOUD_9: 0.50,
    CENTER_ID_CHAOS: 0.50,
    CENTER_ID_EGG: 0.45,
    CENTER_ID_GIFT: 0.50,
}

OBS_GLOBAL_END = 235
OBS_HAND_END = 235 + 8 * 15      # 355
OBS_JOKER_END = 355 + 5 * 15     # 430
OBS_CONS_END = 430 + 2 * 7       # 444
OBS_SHOP_END = 444 + 10 * 9      # 534
OBS_PACK_END = 534 + 5 * 15      # 609
OBS_COUNTS_END = 609 + 5         # 614

_ACT_ENT_POOL = [
    0, 0, 0, 0, 0, 0, 0, 0,
    4,  # 8 BuyCard -> shop
    2,  # 9 SellJoker -> joker
    3,  # 10 SellConsumable -> consumable
    3,  # 11 UseConsumable -> consumable
    4,  # 12 RedeemVoucher -> shop
    4,  # 13 OpenBooster -> shop
    5,  # 14 PickPackCard -> pack
    2,  # 15 SwapJokersLeft -> joker
    2,  # 16 SwapJokersRight -> joker
    1,  # 17 SwapHandLeft -> hand
    1,  # 18 SwapHandRight -> hand
    0, 0, 0,
    4,  # 22 BuyAndUse -> shop
    2,  # 23 SwapBuyJoker -> owned joker slot to sell (shop slot in bits 0..11)
]
_POOL_OFFSET = [0, 1, 9, 14, 16, 26]
_POOL_MAX = [1, 8, 5, 2, 10, 5]


@dataclass
class ModelConfig:
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 3
    d_action: int = 96
    use_subset_poker_feats: bool = True
    use_held_card_pool: bool = True
    use_action_type_bias: bool = True
    use_type_subset_gate: bool = True
    use_pack_center_emb: bool = True
    use_boss_blind_emb: bool = True
    use_slot_pos_emb: bool = True
    use_joker_score_feats: bool = True
    use_center_meta: bool = True
    use_aux_score_head: bool = True
    use_round_state: bool = True
    use_swap_buy: bool = False
    use_endless_feats: bool = False
    use_shop_synergy_feats: bool = False
    use_drspectred_v9: bool = False
    use_stier_shop_prior: bool = False
    use_death_order_feats: bool = False
    use_death_pack_prior: bool = False
    deck_feat_dim: int = 10


def compute_lineup_synergy_torch(
    j_cid: torch.Tensor,
    j_val: torch.Tensor,
    j_xm: torch.Tensor,
    deck_feats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form, 100% Arena-legal public analytic Endless synergy estimator.

    Computes the deck-conditioned log2 synergy power of any 5-slot joker lineup,
    resolving multi-hop Blueprint (copies right) & Brainstorm (copies slot 0) chains.

    Returns:
        lineup_log2: (B,) clamped [0, 120]
        is_eff_copy: (B, 5) +1 if active Blueprint/Brainstorm copying a valid joker,
                     -1 if Blueprint/Brainstorm copying nothing, 0 otherwise
        eff_xm_log2: (B, 5) log2(effective x_mult of slot, including copied target)
    """
    B = j_cid.shape[0]
    device = j_cid.device
    jv_b = j_val > 0.5
    orig_is_copy = ((j_cid == CENTER_ID_BLUEPRINT) | (j_cid == CENTER_ID_BRAINSTORM)) & jv_b

    eff_cid = torch.where(jv_b, j_cid, torch.zeros_like(j_cid))
    eff_xm = torch.where(jv_b, j_xm.clamp(min=1.0, max=20.0), torch.ones_like(j_xm))
    not_slot0 = torch.arange(5, device=device).unsqueeze(0) > 0

    for _ in range(4):
        right_cid = torch.cat([eff_cid[:, 1:], torch.zeros_like(eff_cid[:, :1])], dim=1)
        right_xm = torch.cat([eff_xm[:, 1:], torch.ones_like(eff_xm[:, :1])], dim=1)
        right_v = torch.cat([jv_b[:, 1:], torch.zeros_like(jv_b[:, :1])], dim=1)
        is_bp = (eff_cid == CENTER_ID_BLUEPRINT) & jv_b
        eff_cid = torch.where(is_bp & right_v, right_cid, torch.where(is_bp, torch.zeros_like(eff_cid), eff_cid))
        eff_xm = torch.where(is_bp & right_v, right_xm, torch.where(is_bp, torch.ones_like(eff_xm), eff_xm))

        slot0_cid = eff_cid[:, 0:1].expand_as(eff_cid)
        slot0_xm = eff_xm[:, 0:1].expand_as(eff_xm)
        slot0_v = jv_b[:, 0:1].expand_as(jv_b)
        is_bs = (eff_cid == CENTER_ID_BRAINSTORM) & jv_b
        valid_bs = is_bs & slot0_v & not_slot0
        eff_cid = torch.where(valid_bs, slot0_cid, torch.where(is_bs, torch.zeros_like(eff_cid), eff_cid))
        eff_xm = torch.where(valid_bs, slot0_xm, torch.where(is_bs, torch.ones_like(eff_xm), eff_xm))

    # Any unresolved copycat cycle resolves to 0
    still_copy = (eff_cid == CENTER_ID_BLUEPRINT) | (eff_cid == CENTER_ID_BRAINSTORM)
    eff_cid = torch.where(still_copy, torch.zeros_like(eff_cid), eff_cid)
    eff_xm = torch.where(still_copy, torch.ones_like(eff_xm), eff_xm)

    active_copy = orig_is_copy & (eff_cid > 0)
    wasted_copy = orig_is_copy & (eff_cid == 0)
    is_eff_copy = active_copy.to(torch.float32) - wasted_copy.to(torch.float32)
    eff_xm_log2 = torch.log2(eff_xm.clamp(min=1.0))

    n_baron = ((eff_cid == CENTER_ID_BARON) & jv_b).to(torch.float32).sum(dim=1)
    n_mime = ((eff_cid == CENTER_ID_MIME) & jv_b).to(torch.float32).sum(dim=1)
    n_chad = ((eff_cid == CENTER_ID_HANGING_CHAD) & jv_b).to(torch.float32).sum(dim=1)
    n_photo = ((eff_cid == CENTER_ID_PHOTOGRAPH) & jv_b).to(torch.float32).sum(dim=1)
    n_sock = ((eff_cid == CENTER_ID_SOCK_BUSKIN) & jv_b).to(torch.float32).sum(dim=1)
    n_dusk = ((eff_cid == CENTER_ID_DUSK) & jv_b).to(torch.float32).sum(dim=1)
    n_trib = ((eff_cid == CENTER_ID_TRIBOULET) & jv_b).to(torch.float32).sum(dim=1)
    n_dna = ((eff_cid == CENTER_ID_DNA) & jv_b).to(torch.float32).sum(dim=1)
    n_steel_j = ((eff_cid == CENTER_ID_STEEL_JOKER) & jv_b).to(torch.float32).sum(dim=1)

    king_f = deck_feats[:, 0].clamp(0.0, 1.0)
    queen_f = deck_feats[:, 1].clamp(0.0, 1.0)
    red_f = deck_feats[:, 2].clamp(0.0, 1.0)
    steel_f = deck_feats[:, 3].clamp(0.0, 1.0)
    glass_f = deck_feats[:, 4].clamp(0.0, 1.0)
    face_f = deck_feats[:, 8].clamp(0.0, 1.0)

    # 1. Baron + Mime + Steel held-in-hand exponential engine
    exp_kings = 7.0 * king_f
    exp_steel = 7.0 * steel_f
    held_trigs = 1.0 + n_mime + red_f
    log2_baron = 0.5849625 * (n_baron * exp_kings * held_trigs + exp_steel * (n_mime + red_f))
    # DNA & Steel Joker synergy when holding Kings/Steel/Red Seals
    log2_deck_engine = n_dna * (1.2 * (king_f + red_f + steel_f + glass_f)) + n_steel_j * (2.0 * steel_f)

    # 2. Hanging Chad + Photograph + Sock & Buskin + Dusk + Triboulet + Glass engine
    face_p = (4.0 * face_f).clamp(max=1.0)
    kq_exp = (5.0 * (king_f + queen_f)).clamp(max=5.0)
    glass_exp = (5.0 * glass_f).clamp(max=5.0)
    retrig_first = 1.0 + 2.0 * n_chad + n_sock + 0.5 * n_dusk + red_f
    retrig_all = 1.0 + n_sock * face_p + 0.5 * n_dusk + red_f
    log2_photo = n_photo * face_p * retrig_first
    log2_trib = n_trib * (kq_exp * retrig_all + 2.0 * n_chad * kq_exp.clamp(max=1.0))
    log2_glass = glass_exp * retrig_all + 2.0 * n_chad * glass_exp.clamp(max=1.0)
    chad_base = 0.40 * n_chad

    # 3. Active Blueprint/Brainstorm copying live xMult jokers (plus modest base value when copying any valid joker)
    copy_xm_bonus = (eff_xm_log2 * active_copy.to(torch.float32)).sum(dim=1)
    copy_base = 0.55 * active_copy.to(torch.float32).sum(dim=1)

    lineup_log2 = (
        log2_baron + log2_deck_engine + log2_photo + log2_trib + log2_glass + chad_base + copy_xm_bonus + copy_base
    ).clamp(0.0, 120.0)
    return lineup_log2, is_eff_copy, eff_xm_log2


@torch.no_grad()
def compute_obs_synergy_potential(obs_flat: torch.Tensor, deck_feats: torch.Tensor) -> torch.Tensor:
    """Compute scalar lineup_log2_synergy (B,) directly from flat obs + deck_feats for PBRS."""
    B = obs_flat.shape[0]
    j = obs_flat[:, OBS_HAND_END:OBS_JOKER_END].view(B, 5, 15)
    ec = obs_flat[:, OBS_PACK_END:OBS_COUNTS_END]
    j_cnt = ec[:, 1:2].round().to(torch.long)
    j_val = (torch.arange(5, device=obs_flat.device).unsqueeze(0) < j_cnt).to(torch.float32)
    j_cid = (j[..., 0] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
    j_ed = (j[..., 2] * 4.0).round().clamp(0, 5).to(torch.long)
    j_xm = j[..., 11].clamp(min=1.0, max=20.0) * torch.where(j_ed == 3, 1.5, 1.0)
    syn, _, _ = compute_lineup_synergy_torch(j_cid, j_val, j_xm, deck_feats.float())
    return syn


@torch.no_grad()
def compute_shop_synergy_features(
    j_cid: torch.Tensor,
    j_val: torch.Tensor,
    j_xm: torch.Tensor,
    s_cid: torch.Tensor,
    s_val: torch.Tensor,
    deck_feats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-joker (B, 5, 4) and per-shop (B, 10, 3) analytic synergy features on GPU.

    Joker features: [base_syn/20, marginal_loss_if_sold/10, is_eff_copy, eff_xm_log2/3]
    Shop features:  [base_syn/20, marginal_gain_if_added/10, is_endless_deckfix_when_synergistic]
    """
    B = j_cid.shape[0]
    device = j_cid.device
    df = deck_feats.float()
    df_d = df.shape[-1]

    base_syn, is_eff_copy, eff_xm_log2 = compute_lineup_synergy_torch(j_cid, j_val, j_xm, df)

    # Batched drop-1 evaluation across all 5 joker slots -> (B * 5,)
    j_cid_5 = j_cid.unsqueeze(1).expand(B, 5, 5).reshape(B * 5, 5)
    j_xm_5 = j_xm.unsqueeze(1).expand(B, 5, 5).reshape(B * 5, 5)
    eye5 = torch.eye(5, device=device, dtype=torch.bool).unsqueeze(0)  # (1, 5, 5)
    j_val_5 = j_val.unsqueeze(1).expand(B, 5, 5).masked_fill(eye5, 0.0).reshape(B * 5, 5)
    df_5 = df.unsqueeze(1).expand(B, 5, df_d).reshape(B * 5, df_d)
    drop_syn, _, _ = compute_lineup_synergy_torch(j_cid_5, j_val_5, j_xm_5, df_5)
    drop_syn = drop_syn.view(B, 5)
    marg_loss = ((base_syn.unsqueeze(1) - drop_syn) * j_val).clamp(-5.0, 40.0)

    j_feats = torch.stack(
        [
            (base_syn.unsqueeze(1).expand(B, 5) / 20.0).clamp(0.0, 6.0) * j_val,
            marg_loss / 10.0,
            is_eff_copy,
            (eff_xm_log2 / 3.0).clamp(0.0, 2.0) * j_val,
        ],
        dim=-1,
    )

    # Batched add-1 evaluation across all 10 shop slots -> (B * 10,)
    # Replace first empty slot if any, else replace the lowest-marginal-loss held joker.
    # For Blueprint/Brainstorm shop items, test inserting at slot 0 (shifting right) so Blueprint
    # is evaluated at its true copycat potential rather than stuck in dead slot 4!
    has_empty = (j_val.sum(dim=1) < 4.5)  # (B,)
    empty_idx = (j_val < 0.5).to(torch.float32).argmax(dim=1)  # (B,)
    weak_score = torch.where(j_val > 0.5, marg_loss, torch.full_like(marg_loss, 1e6))
    weak_idx = weak_score.argmin(dim=1)  # (B,)
    rep_idx = torch.where(has_empty, empty_idx, weak_idx)  # (B,)

    j_cid_10 = j_cid.unsqueeze(1).expand(B, 10, 5).clone()
    j_val_10 = j_val.unsqueeze(1).expand(B, 10, 5).clone()
    j_xm_10 = j_xm.unsqueeze(1).expand(B, 10, 5).clone()

    b_ar = torch.arange(B, device=device).unsqueeze(1).expand(B, 10)
    s_ar = torch.arange(10, device=device).unsqueeze(0).expand(B, 10)
    r_ar = rep_idx.unsqueeze(1).expand(B, 10)

    # Standard insertion into rep_idx
    j_cid_10[b_ar, s_ar, r_ar] = s_cid
    j_val_10[b_ar, s_ar, r_ar] = torch.maximum(j_val_10[b_ar, s_ar, r_ar], s_val)
    j_xm_10[b_ar, s_ar, r_ar] = 1.0

    # If shop item is Blueprint, place it at slot 0 shifting slots 0..3 -> 1..4 so it copies slot 0!
    is_shop_bp = ((s_cid == CENTER_ID_BLUEPRINT) & (s_val > 0.5)).unsqueeze(-1)  # (B, 10, 1)
    # Build shifted lineup with weakest/empty removed (approximation: shift j[:, :4] right, put BP at 0)
    bp_cid = torch.cat([s_cid.unsqueeze(-1), j_cid.unsqueeze(1).expand(B, 10, 5)[:, :, :4]], dim=-1)
    bp_val = torch.cat([s_val.unsqueeze(-1), j_val.unsqueeze(1).expand(B, 10, 5)[:, :, :4]], dim=-1)
    bp_xm = torch.cat([torch.ones((B, 10, 1), device=device), j_xm.unsqueeze(1).expand(B, 10, 5)[:, :, :4]], dim=-1)
    j_cid_10 = torch.where(is_shop_bp, bp_cid, j_cid_10)
    j_val_10 = torch.where(is_shop_bp, bp_val, j_val_10)
    j_xm_10 = torch.where(is_shop_bp, bp_xm, j_xm_10)

    # If shop item is Brainstorm, place it at slot 4 (or rep_idx >= 1) so it copies slot 0!
    is_shop_bs = ((s_cid == CENTER_ID_BRAINSTORM) & (s_val > 0.5))  # (B, 10)
    if is_shop_bs.any():
        bs_slot = torch.where(r_ar == 0, torch.full_like(r_ar, 4), r_ar)
        bs_cid = j_cid.unsqueeze(1).expand(B, 10, 5).clone()
        bs_val = j_val.unsqueeze(1).expand(B, 10, 5).clone()
        bs_xm = j_xm.unsqueeze(1).expand(B, 10, 5).clone()
        bs_cid[b_ar, s_ar, bs_slot] = s_cid
        bs_val[b_ar, s_ar, bs_slot] = torch.maximum(bs_val[b_ar, s_ar, bs_slot], s_val)
        bs_xm[b_ar, s_ar, bs_slot] = 1.0
        j_cid_10 = torch.where(is_shop_bs.unsqueeze(-1), bs_cid, j_cid_10)
        j_val_10 = torch.where(is_shop_bs.unsqueeze(-1), bs_val, j_val_10)
        j_xm_10 = torch.where(is_shop_bs.unsqueeze(-1), bs_xm, j_xm_10)

    df_10 = df.unsqueeze(1).expand(B, 10, df_d).reshape(B * 10, df_d)
    add_syn, _, _ = compute_lineup_synergy_torch(
        j_cid_10.reshape(B * 10, 5),
        j_val_10.reshape(B * 10, 5),
        j_xm_10.reshape(B * 10, 5),
        df_10,
    )
    add_syn = add_syn.view(B, 10)
    marg_gain = ((add_syn - base_syn.unsqueeze(1)) * s_val).clamp(-5.0, 40.0)

    # Flag high-value Endless deck-fix Tarots/Spectrals (Chariot/Death/Deja Vu/Hanged Man/Justice/Strength)
    is_dfix = torch.zeros((B, 10), dtype=torch.bool, device=device)
    for cid_k in ENDLESS_DECKFIX_CIDS:
        is_dfix = is_dfix | (s_cid == cid_k)
    dfix_val = (is_dfix.to(torch.float32) * s_val) * (0.35 + 0.65 * (base_syn.unsqueeze(1) > 0.5).to(torch.float32))

    s_feats = torch.stack(
        [
            (base_syn.unsqueeze(1).expand(B, 10) / 20.0).clamp(0.0, 6.0) * s_val,
            marg_gain / 10.0,
            dfix_val,
        ],
        dim=-1,
    )
    return j_feats, s_feats


def _build_lut(mapping: dict[int, float], size: int = NUM_CENTER_KEYS) -> torch.Tensor:
    t = torch.zeros((size,), dtype=torch.float32)
    for k, v in mapping.items():
        if 0 <= k < size:
            t[k] = float(v)
    return t


_V9_JOKER_TIER_LUT = _build_lut(DRSPECTRED_JOKER_TIER)
_V9_VOUCHER_VAL_LUT = _build_lut(DRSPECTRED_VOUCHER_CID_VAL)
_V9_CONS_VAL_LUT = _build_lut(DRSPECTRED_PREMIUM_CONS)
_V9_VOUCHER_OBS_W = torch.tensor(VOUCHER_OBS_PBRS_WEIGHTS, dtype=torch.float32)


@torch.no_grad()
def compute_drspectred_potential_torch(
    obs_flat: torch.Tensor,
    deck_feats: torch.Tensor,
) -> torch.Tensor:
    """Comprehensive Ng-Harada-Russell PBRS strategic potential Phi(s) for Ambition v9.

    100% Arena-legal public state only. Combines four bounded, non-exploitable components:
      1) Endless/Combo Lineup Synergy (Baron-Mime-BP A*B balance, Idol-Sock, Photo-Chad-Glass, BP->xMult)
      2) Owned S/A-tier Vouchers (from global_obs[90:122] exact 32-bit binary vector)
      3) Permanent Deck Quality (Blue/Purple/Red/Gold Seals, Steel/Glass/Gold, Thinning<52, Rank concentration)
      4) DrSpectred S/A-tier Econ/Scaling/Copycat Joker Anchors (gentle ante-scaled bonus)
    """
    device = obs_flat.device
    B = obs_flat.shape[0]
    df = deck_feats.float()

    # 1. Endless / Combo Lineup Synergy (clamped [0, 75]) + Idol/Flush-Five deck engine
    base_syn = compute_obs_synergy_potential(obs_flat, df).clamp(0.0, 75.0)
    j = obs_flat[:, OBS_HAND_END:OBS_JOKER_END].view(B, 5, 15)
    ec = obs_flat[:, OBS_PACK_END:OBS_COUNTS_END]
    j_cnt = ec[:, 1:2].round().to(torch.long)
    j_val = (torch.arange(5, device=device).unsqueeze(0) < j_cnt).to(torch.float32)
    j_cid = (j[..., 0] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)

    # Idol + Sock/Hack Flush-Five synergy when deck concentrates into 1 rank + 1 suit
    max_rank_f = df[:, 7].clamp(0.0, 1.0)
    max_suit_f = df[:, 14].clamp(0.0, 1.0) if df.shape[1] >= 15 else torch.full_like(max_rank_f, 0.25)
    has_idol = ((j_cid == CENTER_ID_IDOL) & (j_val > 0.5)).to(torch.float32).sum(dim=1)
    idol_conc = ((max_rank_f - 0.25).clamp(min=0.0) * (max_suit_f - 0.30).clamp(min=0.0) * 4.0).clamp(0.0, 1.5)
    idol_syn = has_idol * idol_conc * 8.0
    phi_syn = 0.06 * (base_syn + idol_syn).clamp(0.0, 75.0)  # [0, 4.5]

    # 2. Owned Vouchers PBRS from global_obs[90:122] (cannot be sold -> 100% un-exploitable!)
    vw = _V9_VOUCHER_OBS_W.to(device)
    phi_vouchers = (obs_flat[:, 90:122].float() * vw.unsqueeze(0)).sum(dim=1).clamp(-0.5, 5.5)

    # 3. Permanent Deck Quality (Seals, Steel/Glass/Gold, Deck Thinning below 52, Rank/King concentration)
    deck_size = (df[:, 6].clamp(0.0, 3.0) * 60.0).clamp(min=1.0)
    kings_n = df[:, 0].clamp(0.0, 1.0) * deck_size
    red_n = df[:, 2].clamp(0.0, 1.0) * deck_size
    steel_n = df[:, 3].clamp(0.0, 1.0) * deck_size
    glass_n = df[:, 4].clamp(0.0, 1.0) * deck_size
    gold_n = df[:, 5].clamp(0.0, 1.0) * deck_size
    max_rc_n = df[:, 7].clamp(0.0, 1.0) * deck_size
    if df.shape[1] >= 15:
        blue_n = df[:, 10].clamp(0.0, 1.0) * deck_size
        purple_n = df[:, 11].clamp(0.0, 1.0) * deck_size
        gold_seal_n = df[:, 12].clamp(0.0, 1.0) * deck_size
    else:
        blue_n = torch.zeros_like(kings_n)
        purple_n = torch.zeros_like(kings_n)
        gold_seal_n = torch.zeros_like(kings_n)

    # 3. Permanent Deck Quality (Seals, Steel/Glass/Gold, Strong Thinning<52 & Anti-Bloat>52, King/Rank concentration)
    thin_bonus = 0.28 * (52.0 - deck_size).clamp(0.0, 25.0) - 0.25 * (deck_size - 52.0).clamp(0.0, 25.0)
    seal_bonus = (
        0.55 * blue_n.clamp(0.0, 6.0)
        + 0.55 * purple_n.clamp(0.0, 6.0)
        + 0.55 * red_n.clamp(0.0, 16.0)
        + 0.25 * gold_seal_n.clamp(0.0, 4.0)
    )
    enh_bonus = 0.28 * (steel_n + glass_n + gold_n).clamp(0.0, 20.0)
    conc_bonus = 0.22 * (max_rc_n - 4.0).clamp(0.0, 20.0) + 0.20 * (kings_n - 4.0).clamp(0.0, 20.0)
    phi_deck = (thin_bonus + seal_bonus + enh_bonus + conc_bonus).clamp(-3.5, 22.0)

    # 4. DrSpectred S/A-tier Joker Engine Anchors (matched to Voucher PBRS scale so Blueprint/Hologram/RedCard/Bus/Baron wake up!)
    # Baron/Mime/Idol ramp in from Ante 3+ (or when deck already has >5 Kings) so Ante 1-2 prioritizes immediate econ+scaling!
    j_lut = _V9_JOKER_TIER_LUT.to(device)
    ante_f = (obs_flat[:, 10].float() * 8.0).clamp(1.0, 25.0)
    ante_scale = torch.where(ante_f < 1.5, 0.70, 1.0)
    j_w = j_lut[j_cid] * j_val
    is_late_anchor = (j_cid == CENTER_ID_BARON) | (j_cid == CENTER_ID_MIME) | (j_cid == CENTER_ID_IDOL)
    late_ready = ((ante_f >= 2.5) | (kings_n >= 5.5)).unsqueeze(1)
    j_w = torch.where(is_late_anchor & (~late_ready), j_w * 0.25, j_w)
    is_ticket_j = j_cid == CENTER_ID_TICKET
    gold_ready = (gold_n >= 1.5).unsqueeze(1)
    j_w = torch.where(is_ticket_j & (~gold_ready), j_w * 0.20, j_w)
    j_tier_sum = j_w.sum(dim=1).clamp(0.0, 4.8)
    phi_jokers = 1.15 * ante_scale * j_tier_sum  # ~0.75-1.15 per S-tier joker (matches Vouchers!)

    return (phi_syn + phi_vouchers + phi_deck + phi_jokers).clamp(-4.0, 32.0)


@torch.no_grad()
def compute_drspectred_entity_extras(
    g: torch.Tensor,
    j_cid: torch.Tensor,
    j_val: torch.Tensor,
    s_cid: torch.Tensor,
    s_val: torch.Tensor,
    p_raw: torch.Tensor,
    p_cid: torch.Tensor,
    p_val: torch.Tensor,
    deck_feats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute lossless DrSpectred v9 extra features for Joker (+2), Shop (+3), and Pack (+3) tokens.

    Joker (+2): [joker_s_tier_val, idol_or_copy_synergy_flag]
    Shop  (+3): [voucher_tier_val, pack_value_signal, shop_joker_s_tier_val]
    Pack  (+3): [pack_seal_enh_val, pack_deckfix_val, pack_s_joker_val]
    """
    device = j_cid.device
    B = j_cid.shape[0]
    j_lut = _V9_JOKER_TIER_LUT.to(device)
    v_lut = _V9_VOUCHER_VAL_LUT.to(device)
    c_lut = _V9_CONS_VAL_LUT.to(device)

    # Joker (+2)
    j_tier = j_lut[j_cid] * j_val
    has_clean_core = (
        (j_cid == CENTER_ID_BLUEPRINT)
        | (j_cid == CENTER_ID_BRAINSTORM)
        | (j_cid == CENTER_ID_BARON)
        | (j_cid == CENTER_ID_MIME)
        | (j_cid == CENTER_ID_IDOL)
        | (j_cid == CENTER_ID_SOCK_BUSKIN)
    ) & (j_val > 0.5)
    j_core_f = has_clean_core.to(torch.float32)
    j_extra = torch.stack([j_tier, j_core_f], dim=-1)  # (B, 5, 2)

    # Shop (+3): Voucher tier, Booster Pack value, S-tier Joker signal
    v_val = v_lut[s_cid] * s_val
    is_buffoon = (s_cid >= 241) & (s_cid <= 244)
    is_arcana = (s_cid >= 233) & (s_cid <= 240)
    is_standard = (s_cid >= 257) & (s_cid <= 264)
    is_spectral = (s_cid >= 253) & (s_cid <= 256)
    is_celestial = (s_cid >= 245) & (s_cid <= 252)
    ante_f = (g[:, 10:11].float() * 8.0).clamp(1.0, 25.0)
    is_early = (ante_f <= 2.5).to(torch.float32)
    pack_val = (
        is_buffoon.to(torch.float32) * (0.65 + 0.35 * is_early)
        + is_arcana.to(torch.float32) * 0.85
        + is_spectral.to(torch.float32) * 0.90
        + is_standard.to(torch.float32) * 0.75
        + is_celestial.to(torch.float32) * 0.55
    ) * s_val
    s_jtier = j_lut[s_cid] * s_val
    s_extra = torch.stack([v_val, pack_val, s_jtier], dim=-1)  # (B, 10, 3)

    # Pack (+3): Standard-pack Seal/Enh quality vs plain c_base bloat, Deck-fix Tarot/Spectral quality, S-tier Joker
    p_enh = (p_raw[..., 3] * 8.0).round().clamp(0, 8).to(torch.long)
    p_ed = (p_raw[..., 4] * 4.0).round().clamp(0, 4).to(torch.long)
    p_seal = (p_raw[..., 5] * 4.0).round().clamp(0, 4).to(torch.long)
    p_rank = (p_raw[..., 0] * 14.0).round().clamp(0, 14).to(torch.long)
    is_playing_pack = (p_rank > 0) & (p_val > 0.5)
    has_seal_p = (p_seal > 0).to(torch.float32)
    # Blue(3)/Purple(4)/Red(2) seals are top priority; Gold(1) strong; Steel(5)/Glass(4)/Gold(7) strong; plain c_base penalized!
    seal_score = (
        (p_seal == 2).to(torch.float32) * 1.00
        + (p_seal == 3).to(torch.float32) * 0.95
        + (p_seal == 4).to(torch.float32) * 0.95
        + (p_seal == 1).to(torch.float32) * 0.60
    )
    enh_score = (
        ((p_enh == 4) | (p_enh == 5) | (p_enh == 7)).to(torch.float32) * 0.45
        + (p_ed > 0).to(torch.float32) * 0.35
    )
    is_plain_bloat = is_playing_pack & (p_seal == 0) & (p_enh == 0) & (p_ed == 0)
    p_seal_enh = torch.where(
        is_playing_pack,
        torch.where(is_plain_bloat, torch.full_like(seal_score, -0.35), (seal_score + enh_score).clamp(0.0, 1.5)),
        torch.zeros_like(seal_score),
    )

    # Penalize Wheel of Fortune if holding clean Endless core jokers (blocks Ectoplasm!)
    has_any_core = has_clean_core.any(dim=1, keepdim=True)
    p_cons = c_lut[p_cid] * p_val
    is_wheel = (p_cid == CENTER_ID_WHEEL_OF_FORTUNE) & (p_val > 0.5)
    p_cons = torch.where(is_wheel & has_any_core, torch.full_like(p_cons, -0.50), p_cons)

    p_jtier = j_lut[p_cid] * p_val
    p_extra = torch.stack([p_seal_enh, p_cons, p_jtier], dim=-1)  # (B, 5, 3)
    return j_extra, s_extra, p_extra


class FastSDPATransformerBlock(nn.Module):
    """Pre-LN Transformer block using PyTorch native Flash/cuDNN SDPA."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x + self.out_proj(attn.transpose(1, 2).reshape(B, L, D))
        x = x + self.ffn(self.norm2(x))
        return x


class DenseBmmSubsetFeaturizer(nn.Module):
    """Zero-sync GPU-vectorized exact Balatro poker-hand, held-card, joker & boss-rule featurizer."""

    BASE_DIM = 46
    JOKER_EXTRA_DIM = 4
    ROUND_EXTRA_DIM = 3
    ENDLESS_EXTRA_DIM = 10
    V9_EXTRA_DIM = 6
    DEATH_EXTRA_DIM = 3

    def __init__(
        self,
        use_joker_score_feats: bool = True,
        use_round_state: bool = True,
        use_endless_feats: bool = False,
        use_drspectred_v9: bool = False,
        use_death_order_feats: bool = False,
    ) -> None:
        super().__init__()
        self.use_joker_score_feats = use_joker_score_feats
        self.use_round_state = use_round_state
        self.use_endless_feats = use_endless_feats
        self.use_drspectred_v9 = use_drspectred_v9
        self.use_death_order_feats = use_death_order_feats
        self.out_dim = (
            self.BASE_DIM
            + (self.JOKER_EXTRA_DIM if use_joker_score_feats else 0)
            + (self.ROUND_EXTRA_DIM if use_round_state else 0)
            + (self.ENDLESS_EXTRA_DIM if use_endless_feats else 0)
            + (self.V9_EXTRA_DIM if use_drspectred_v9 else 0)
            + (self.DEATH_EXTRA_DIM if use_death_order_feats else 0)
        )
        self.register_buffer("bit_shifts", torch.arange(8, dtype=torch.int32), persistent=False)
        self.register_buffer("pos_desc", torch.arange(8, 0, -1, dtype=torch.float32), persistent=False)
        self.register_buffer("pos_asc", torch.arange(1, 9, dtype=torch.float32), persistent=False)
        templates = torch.zeros((14, 10), dtype=torch.float32)
        for s in range(10):
            templates[s : s + 5, s] = 1.0
        self.register_buffer("straight_templates", templates, persistent=False)

    @torch.no_grad()
    def forward(
        self,
        hand_card: torch.Tensor,
        joker: torch.Tensor,
        global_obs: torch.Tensor,
        entity_counts: torch.Tensor,
        card_bits: torch.Tensor,
        round_played: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, A = card_bits.shape
        device = hand_card.device

        idx8 = torch.arange(8, device=device).unsqueeze(0)
        hand_valid = (idx8 < entity_counts[:, 0:1].round()).to(torch.float32)

        has_sel = (card_bits > 0).to(torch.float32)
        sel_mask = ((card_bits.unsqueeze(-1) >> self.bit_shifts) & 1).to(torch.float32)
        sel_mask = sel_mask * hand_valid.unsqueeze(1)
        held_mask = (hand_valid.unsqueeze(1) - sel_mask) * has_sel.unsqueeze(-1)

        rank_id = (hand_card[..., 0] * 14.0).round().clamp(0, 14).to(torch.long)
        suit_id = (hand_card[..., 1] * 3.0).round().clamp(0, 3).to(torch.long)
        card_chips = hand_card[..., 2] * 11.0
        enh_id = (hand_card[..., 3] * 8.0).round().clamp(0, 8).to(torch.long)
        ed_id = (hand_card[..., 4] * 4.0).round().clamp(0, 4).to(torch.long)
        seal_id = (hand_card[..., 5] * 4.0).round().clamp(0, 4).to(torch.long)
        debuffed = (hand_card[..., 6] > 0.5).to(torch.float32)
        face_down = (hand_card[..., 7] > 0.5).to(torch.float32)
        is_face = (hand_card[..., 8] > 0.5).to(torch.float32)
        bonus_log = hand_card[..., 10]
        in_best = hand_card[..., 13]

        is_stone = (enh_id == 6).to(torch.float32)
        is_wild = ((enh_id == 3) & (debuffed < 0.5) & (face_down < 0.5)).to(torch.float32)
        has_rank = ((rank_id >= 2) & (face_down < 0.5) & (is_stone < 0.5)).to(torch.float32)

        rank_oh = F.one_hot((rank_id - 2).clamp(0, 12), num_classes=13).to(torch.float32) * has_rank.unsqueeze(-1)
        suit_oh = F.one_hot(suit_id, num_classes=4).to(torch.float32) * has_rank.unsqueeze(-1)
        suit_oh = torch.maximum(suit_oh, is_wild.unsqueeze(-1).expand(-1, -1, 4))

        active_card = (1.0 - debuffed) * (1.0 - face_down)
        est_card_chips = active_card * (
            card_chips
            + is_stone * 50.0
            + (enh_id == 1).to(torch.float32) * 30.0
            + (ed_id == 1).to(torch.float32) * 50.0
            + (torch.pow(2.0, bonus_log.clamp(0.0, 10.0)) - 1.0)
        )
        est_card_mult = active_card * (
            (enh_id == 2).to(torch.float32) * 4.0 + (ed_id == 2).to(torch.float32) * 10.0
        )
        card_scalars = torch.stack(
            [
                est_card_chips,
                est_card_mult,
                active_card * (enh_id == 4).to(torch.float32),
                active_card * (ed_id == 3).to(torch.float32),
                active_card * (enh_id == 5).to(torch.float32),
            ],
            dim=-1,
        )
        card_flags = torch.stack(
            [
                torch.ones_like(debuffed),
                rank_id.to(torch.float32) / 14.0,
                is_face,
                debuffed,
                face_down,
                in_best,
                (enh_id > 0).to(torch.float32),
                (ed_id > 0).to(torch.float32),
                (seal_id > 0).to(torch.float32),
                (enh_id == 7).to(torch.float32),
                (seal_id == 3).to(torch.float32),
                (seal_id == 4).to(torch.float32),
            ],
            dim=-1,
        )
        card_table = torch.cat([rank_oh, suit_oh, card_scalars, card_flags], dim=-1)

        sel_agg = torch.bmm(sel_mask, card_table)
        held_agg = torch.bmm(held_mask, card_table)

        sel_rank_cnt = sel_agg[..., 0:13]
        sel_suit_cnt = sel_agg[..., 13:17]
        sel_chips_sum = sel_agg[..., 17]
        sel_mult_add = sel_agg[..., 18]
        sel_glass = sel_agg[..., 19]
        sel_poly = sel_agg[..., 20]
        sel_flags = sel_agg[..., 22:34] * 0.2
        sel_count = sel_agg[..., 22]

        held_rank_cnt = held_agg[..., 0:13]
        held_suit_cnt = held_agg[..., 13:17]
        held_steel = held_agg[..., 21]
        held_flags_sub = held_agg[..., [22, 24, 28, 31, 32]] * 0.2

        max_of_kind = sel_rank_cnt.max(dim=-1).values
        num_pairs = (sel_rank_cnt == 2).to(torch.float32).sum(dim=-1)
        is_flush = sel_suit_cnt.max(dim=-1).values >= 4.5

        p13 = (sel_rank_cnt > 0.5).to(torch.float32)
        p14 = torch.cat([p13[..., 12:13], p13], dim=-1)
        is_straight = torch.matmul(p14, self.straight_templates).max(dim=-1).values >= 4.5

        has_5 = max_of_kind >= 4.5
        has_4 = (max_of_kind >= 3.5) & (~has_5)
        has_3 = (max_of_kind >= 2.5) & (max_of_kind < 3.5)
        has_fh = has_3 & (num_pairs >= 0.5)
        has_2p = (max_of_kind < 2.5) & (num_pairs >= 1.5)
        has_1p = (max_of_kind >= 1.5) & (max_of_kind < 2.5) & (num_pairs < 1.5)

        ht0 = has_5 & is_flush
        ht1 = (~ht0) & has_fh & is_flush
        ht2 = (~ht0) & (~ht1) & has_5
        rem = ~(ht0 | ht1 | ht2)
        ht3 = rem & is_straight & is_flush
        rem = rem & (~ht3)
        ht4 = rem & has_4
        rem = rem & (~ht4)
        ht5 = rem & has_fh
        rem = rem & (~ht5)
        ht6 = rem & is_flush
        rem = rem & (~ht6)
        ht7 = rem & is_straight
        rem = rem & (~ht7)
        ht8 = rem & has_3
        rem = rem & (~ht8)
        ht9 = rem & has_2p
        rem = rem & (~ht9)
        ht10 = rem & has_1p
        ht11 = (rem & (~ht10)) & (card_bits > 0)

        hand_oh = torch.stack(
            [ht0, ht1, ht2, ht3, ht4, ht5, ht6, ht7, ht8, ht9, ht10, ht11], dim=-1
        ).to(torch.float32) * has_sel.unsqueeze(-1)

        hl = global_obs[:, 30:90].view(B, 12, 5)[:, :, :4]
        sel_hl = torch.bmm(hand_oh, hl)
        base_chips = (torch.pow(2.0, sel_hl[..., 1].clamp(0.0, 20.0)) - 1.0).clamp(min=0.0)
        base_mult = (torch.pow(2.0, sel_hl[..., 2].clamp(0.0, 20.0)) - 1.0).clamp(min=0.0)

        # Round-state & public Boss-Blind rule flags (The Eye, The Mouth, The Psychic, The Flint, Card Sharp)
        boss_forbids = torch.zeros((B, A), dtype=torch.float32, device=device)
        hand_played_round = torch.zeros((B, A), dtype=torch.float32, device=device)
        card_sharp_active = torch.zeros((B, A), dtype=torch.float32, device=device)

        if self.use_round_state:
            # obs[6:10] = [None, Small, Big, Boss] -> obs[9] is Boss Blind!
            in_boss = (global_obs[:, 1] > 0.5) & (global_obs[:, 9] > 0.5)
            boss_id = (global_obs[:, 26] * 30.0).round().to(torch.long)
            is_flint = (in_boss & (boss_id == BLIND_ID_FLINT)).unsqueeze(1)
            base_chips = torch.where(is_flint, base_chips * 0.5, base_chips)
            base_mult = torch.where(is_flint, base_mult * 0.5, base_mult)

            if round_played is not None:
                rp = round_played.to(torch.float32)  # (B, 12)
                hand_played_round = torch.bmm(hand_oh, rp.unsqueeze(-1)).squeeze(-1) * has_sel
                any_played = (rp.sum(dim=-1, keepdim=True) > 0.5)  # (B, 1)
                is_eye = (in_boss & (boss_id == BLIND_ID_EYE)).unsqueeze(1)
                is_mouth = (in_boss & (boss_id == BLIND_ID_MOUTH)).unsqueeze(1)
                is_psychic = (in_boss & (boss_id == BLIND_ID_PSYCHIC)).unsqueeze(1)
                forbid_bool = (
                    (is_eye & (hand_played_round > 0.5))
                    | (is_mouth & any_played & (hand_played_round < 0.5))
                    | (is_psychic & (sel_count < 4.5))
                )
                boss_forbids = forbid_bool.to(torch.float32) * has_sel

        xmult = torch.pow(2.0, sel_glass) * torch.pow(1.5, sel_poly + held_steel)
        est_score = ((base_chips + sel_chips_sum) * (base_mult + sel_mult_add) * xmult).clamp(min=0.0)
        est_score = est_score * (1.0 - boss_forbids)
        log_est_score = torch.log2(est_score + 1.0) * has_sel
        best_log_score = global_obs[:, 225:226]
        blind_log_target = global_obs[:, 18:19].clamp(min=1.0)
        score_vs_best = (log_est_score - best_log_score) * has_sel * 0.25
        score_vs_blind = (log_est_score / blind_log_target).clamp(0.0, 2.0) * has_sel

        held_max_suit = held_suit_cnt.max(dim=-1).values * 0.2
        held_max_rank = held_rank_cnt.max(dim=-1).values * 0.2
        held_num_pairs = (held_rank_cnt >= 1.5).to(torch.float32).sum(dim=-1) / 3.0
        hp13 = (held_rank_cnt > 0.5).to(torch.float32)
        hp14 = torch.cat([hp13[..., 12:13], hp13], dim=-1)
        held_straight_prox = torch.matmul(hp14, self.straight_templates).max(dim=-1).values * 0.2
        held_kings = held_rank_cnt[..., 11] * 0.25
        held_queens = held_rank_cnt[..., 10] * 0.25

        extra_parts = [
            log_est_score / 15.0,
            score_vs_best,
            score_vs_blind,
            sel_glass * 0.2,
            sel_poly * 0.2,
            held_steel * 0.2,
            held_max_suit,
            held_max_rank,
            held_num_pairs,
            held_straight_prox,
            held_kings,
            held_queens,
            has_sel,
        ]

        if self.use_joker_score_feats:
            idx5 = torch.arange(5, device=device).unsqueeze(0)
            j_valid = ((idx5 < entity_counts[:, 1:2].round()) & (joker[..., 8] < 0.5)).to(torch.float32)
            j_cid = (joker[..., 0] * 299.0).round().to(torch.long)
            j_ed = (joker[..., 2] * 4.0).round().clamp(0, 4).to(torch.long)
            j_chips = ((torch.pow(2.0, joker[..., 12].clamp(0.0, 12.0)) - 1.0) + (j_ed == 1).to(torch.float32) * 50.0) * j_valid
            j_mult = ((torch.pow(2.0, joker[..., 10].clamp(0.0, 12.0)) - 1.0) + (j_ed == 2).to(torch.float32) * 10.0) * j_valid
            j_xm_each = torch.where(
                j_valid > 0.5,
                joker[..., 11].clamp(min=1.0, max=20.0) * torch.where(j_ed == 3, 1.5, 1.0),
                torch.ones_like(j_valid),
            )
            j_chips_sum = j_chips.sum(dim=1, keepdim=True)
            j_mult_sum = j_mult.sum(dim=1, keepdim=True)
            j_xmult_prod = j_xm_each.prod(dim=1, keepdim=True).clamp(min=1.0, max=1e5)

            if self.use_round_state:
                has_cs = ((j_cid == CENTER_ID_CARD_SHARP) & (j_valid > 0.5)).any(dim=1, keepdim=True)
                card_sharp_active = (has_cs & (hand_played_round > 0.5)).to(torch.float32) * has_sel
                cs_mult = torch.where(card_sharp_active > 0.5, 3.0, 1.0)
            else:
                cs_mult = 1.0

            tot_est = (
                (base_chips + sel_chips_sum + j_chips_sum)
                * (base_mult + sel_mult_add + j_mult_sum)
                * xmult
                * j_xmult_prod
                * cs_mult
            ).clamp(min=0.0) * (1.0 - boss_forbids)
            log_tot_est = torch.log2(tot_est + 1.0) * has_sel

            log2_baron = torch.zeros((B, A), dtype=torch.float32, device=device)
            log2_play_retrig = torch.zeros((B, A), dtype=torch.float32, device=device)
            if self.use_endless_feats:
                # Resolve Blueprint (copies right neighbor) & Brainstorm (copies slot 0) chains
                eff_cid = j_cid.clone()
                jv_b = j_valid > 0.5
                for _ in range(4):
                    right_cid = torch.cat([eff_cid[:, 1:], torch.zeros_like(eff_cid[:, :1])], dim=1)
                    right_v = torch.cat([jv_b[:, 1:], torch.zeros_like(jv_b[:, :1])], dim=1)
                    is_bp = (eff_cid == CENTER_ID_BLUEPRINT) & jv_b & right_v
                    eff_cid = torch.where(is_bp, right_cid, eff_cid)
                    slot0_cid = eff_cid[:, 0:1].expand_as(eff_cid)
                    slot0_v = jv_b[:, 0:1].expand_as(jv_b)
                    not_slot0 = torch.arange(5, device=device).unsqueeze(0) > 0
                    is_bs = (eff_cid == CENTER_ID_BRAINSTORM) & jv_b & slot0_v & not_slot0
                    eff_cid = torch.where(is_bs, slot0_cid, eff_cid)

                n_baron = ((eff_cid == CENTER_ID_BARON) & jv_b).to(torch.float32).sum(dim=1, keepdim=True)
                n_mime = ((eff_cid == CENTER_ID_MIME) & jv_b).to(torch.float32).sum(dim=1, keepdim=True)
                n_chad = ((eff_cid == CENTER_ID_HANGING_CHAD) & jv_b).to(torch.float32).sum(dim=1, keepdim=True)
                n_photo = ((eff_cid == CENTER_ID_PHOTOGRAPH) & jv_b).to(torch.float32).sum(dim=1, keepdim=True)
                n_sock = ((eff_cid == CENTER_ID_SOCK_BUSKIN) & jv_b).to(torch.float32).sum(dim=1, keepdim=True)
                n_dusk = ((eff_cid == CENTER_ID_DUSK) & jv_b).to(torch.float32).sum(dim=1, keepdim=True)
                n_trib = ((eff_cid == CENTER_ID_TRIBOULET) & jv_b).to(torch.float32).sum(dim=1, keepdim=True)

                is_king_c = (rank_id == 13).to(torch.float32) * active_card
                is_queen_c = (rank_id == 12).to(torch.float32) * active_card
                is_red_seal_c = (seal_id == 2).to(torch.float32) * active_card
                is_steel_c = (enh_id == 5).to(torch.float32) * active_card
                is_glass_c = (enh_id == 4).to(torch.float32) * active_card

                # Held triggers: base 1 + n_mime + red_seal (for Baron & Steel)
                # Penalize playing extra cards from hand slots 8..11 (when hand_size > 8 via Troubadour/Paint Brush)
                extra_sel_hi = (
                    ((card_bits >> 8) & 1)
                    + ((card_bits >> 9) & 1)
                    + ((card_bits >> 10) & 1)
                    + ((card_bits >> 11) & 1)
                ).to(torch.float32)
                held_extra_t = n_mime + is_red_seal_c  # (B, 8)
                held_tot_t = 1.0 + held_extra_t
                held_king_trigs = (
                    torch.bmm(held_mask, (is_king_c * held_tot_t).unsqueeze(-1)).squeeze(-1)
                    - extra_sel_hi * (1.0 + n_mime) * 0.5
                ).clamp(min=0.0)
                held_steel_extra = torch.bmm(held_mask, (is_steel_c * held_extra_t).unsqueeze(-1)).squeeze(-1)
                log2_baron = 0.5849625 * n_baron * held_king_trigs
                log2_steel_extra = 0.5849625 * held_steel_extra

                # Played triggers via zero-allocation bmm + gather (no (B, A, 8) intermediates!)
                is_last_hand = (global_obs[:, 14:15] <= 0.26).to(torch.float32)  # (B, 1)
                is_face_act = is_face * active_card  # (B, 8)
                static_play_extra = is_red_seal_c + n_sock * is_face_act + n_dusk * is_last_hand  # (B, 8)
                kq_act = (is_king_c + is_queen_c).clamp(max=1.0)  # (B, 8)

                # Pack static per-card played contributions into ONE (B, 8, 2) bmm!
                play_static_tbl = torch.stack(
                    [is_glass_c * static_play_extra, kq_act * (1.0 + static_play_extra)], dim=-1
                )
                play_static_agg = torch.bmm(sel_mask, play_static_tbl)  # (B, A, 2)

                # First selected card index (B, A) via weighted argmax â€” zero (B, A, 8) alloc!
                first_idx = (sel_mask * self.pos_desc).argmax(dim=-1)  # (B, A)
                chad_bonus = 2.0 * n_chad  # (B, 1)
                first_is_glass = torch.gather(is_glass_c, 1, first_idx) * has_sel
                first_is_kq = torch.gather(kq_act, 1, first_idx) * has_sel
                log2_glass_extra = play_static_agg[..., 0] + chad_bonus * first_is_glass
                log2_trib = n_trib * (play_static_agg[..., 1] + chad_bonus * first_is_kq)

                # First selected face card for Photograph (exact +2*n_chad if first face IS first selected!)
                face_sel_w = sel_mask * (is_face_act * self.pos_desc).unsqueeze(1)
                first_face_idx = face_sel_w.argmax(dim=-1)  # (B, A)
                has_face_sel = (face_sel_w.amax(dim=-1) > 0.5).to(torch.float32)
                ff_extra = torch.gather(static_play_extra, 1, first_face_idx)
                ff_is_first = (first_face_idx == first_idx).to(torch.float32)
                log2_photo = n_photo * has_face_sel * (1.0 + ff_extra + chad_bonus * ff_is_first)

                log2_play_retrig = log2_glass_extra + log2_photo + log2_trib
                log2_endless_xm = (log2_baron + log2_steel_extra + log2_play_retrig).clamp(0.0, 400.0) * (
                    1.0 - boss_forbids
                ) * has_sel
                log_tot_est = log_tot_est + log2_endless_xm

            # Exact remaining blind chips in log2 space (overflow-safe up to 1e308 / naneinf!)
            blind_log2 = global_obs[:, 18:19].clamp(min=0.0, max=1024.0)
            rem_frac = (1.0 - global_obs[:, 19:20].clamp(0.0, 0.999999)).clamp(min=1e-6)
            log_rem_chips = (blind_log2 + torch.log2(rem_frac)).clamp(min=0.0)

            margin_rem = ((log_tot_est - log_rem_chips) * 0.25).clamp(-3.0, 3.0) * has_sel
            will_clear = (log_tot_est >= log_rem_chips - 1e-4).to(torch.float32) * has_sel * (1.0 - boss_forbids)
            log_jxm = (torch.log2(j_xmult_prod).expand(B, A) * 0.2) * has_sel
            extra_parts.extend([(log_tot_est / 20.0).clamp(0.0, 20.0), margin_rem, will_clear, log_jxm])

        if self.use_round_state:
            extra_parts.extend([hand_played_round, boss_forbids, card_sharp_active])

        if self.use_endless_feats:
            # Consumable-targeting & Endless retrigger awareness (10 dims)
            is_king_raw = (rank_id == 13).to(torch.float32)
            is_queen_raw = (rank_id == 12).to(torch.float32)
            is_red_raw = (seal_id == 2).to(torch.float32)
            is_steel_raw = (enh_id == 5).to(torch.float32)
            is_glass_gold_raw = ((enh_id == 4) | (enh_id == 7)).to(torch.float32)
            is_junk_raw = ((enh_id == 0) & (seal_id == 0) & (ed_id == 0) & (rank_id < 12)).to(torch.float32)

            target_tbl = torch.stack(
                [is_king_raw, is_queen_raw, is_red_raw, is_steel_raw, is_glass_gold_raw, is_junk_raw], dim=-1
            )
            sel_tgt = torch.bmm(sel_mask, target_tbl) * 0.2  # (B, A, 6)

            # Death targeting polarity via zero-allocation argmax + gather!
            card_val = (
                2.5 * is_red_raw
                + 1.8 * is_steel_raw
                + 1.6 * (enh_id == 4).to(torch.float32)
                + 1.0 * (enh_id == 7).to(torch.float32)
                + 1.2 * is_king_raw
                + 0.7 * is_queen_raw
                + 0.8 * (ed_id > 0).to(torch.float32)
            )
            first_i = (sel_mask * self.pos_desc).argmax(dim=-1)
            last_i = (sel_mask * self.pos_asc).argmax(dim=-1)
            is_pair_sel = ((sel_count > 1.5) & (sel_count < 2.5)).to(torch.float32)
            death_pol = ((torch.gather(card_val, 1, last_i) - torch.gather(card_val, 1, first_i)) * 0.25).clamp(-2.0, 2.0) * is_pair_sel

            held_rs_kings = torch.bmm(held_mask, (is_king_raw * is_red_raw).unsqueeze(-1)).squeeze(-1) * 0.2
            extra_parts.extend(
                [
                    sel_tgt[..., 0],
                    sel_tgt[..., 1],
                    sel_tgt[..., 2],
                    sel_tgt[..., 3],
                    sel_tgt[..., 4],
                    sel_tgt[..., 5],
                    death_pol,
                    (log2_baron / 40.0).clamp(0.0, 10.0),
                    (log2_play_retrig / 20.0).clamp(0.0, 10.0),
                    held_rs_kings,
                ]
            )

        if self.use_drspectred_v9:
            # 6 high-signal DrSpectred / [AUTHOR] value-digging & Tarot-targeting features:
            # [sel_purple_seal, held_blue_gold, sel_gold_seal, dig_value, hanged_man_qual, enhance_tgt_qual]
            is_gold_seal = (seal_id == 1).to(torch.float32) * hand_valid
            is_blue_seal = (seal_id == 3).to(torch.float32) * hand_valid
            is_purple_seal = (seal_id == 4).to(torch.float32) * hand_valid
            is_gold_enh = (enh_id == 7).to(torch.float32) * hand_valid
            is_val_keep = (
                ((rank_id == 13) | (seal_id == 2) | (seal_id == 3) | (enh_id == 4) | (enh_id == 5) | (enh_id == 7))
                .to(torch.float32)
                * hand_valid
            )
            is_pure_junk = (
                ((enh_id == 0) & (seal_id == 0) & (ed_id == 0) & (rank_id < 12) & (rank_id > 0))
                .to(torch.float32)
                * hand_valid
            )
            is_enh_tgt = (
                (((rank_id == 13) | (rank_id == 12) | (seal_id == 2)) & (enh_id == 0)).to(torch.float32)
                - ((enh_id == 4) | (enh_id == 5)).to(torch.float32)
            ) * hand_valid
            v9_sel_tbl = torch.stack([is_purple_seal, is_gold_seal, is_pure_junk, is_enh_tgt], dim=-1)
            v9_sel = torch.bmm(sel_mask, v9_sel_tbl)  # (B, A, 4)
            v9_held_tbl = torch.stack([(is_blue_seal + is_gold_enh).clamp(max=1.0), is_val_keep], dim=-1)
            v9_held = torch.bmm(held_mask, v9_held_tbl)  # (B, A, 2)

            sel_purple = v9_sel[..., 0] * 0.5
            held_blue_gold = v9_held[..., 0] * 0.33
            sel_gold_s = v9_sel[..., 1] * 0.5
            # Digging / value-farming hand: spare hands > 1, playing/discarding pure junk while KEEPING high-value cards!
            spare_hands = (global_obs[:, 14:15] > 0.26).to(torch.float32)
            dig_val = (v9_sel[..., 2] * 0.2 * (0.4 + 0.6 * (v9_held[..., 1] > 0.5).to(torch.float32))) * spare_hands
            hanged_qual = (v9_sel[..., 2] / sel_count.clamp(min=1.0)) * ((sel_count >= 1.5) & (sel_count <= 2.5)).to(torch.float32)
            enh_qual = (v9_sel[..., 3] / sel_count.clamp(min=1.0)) * ((sel_count >= 0.5) & (sel_count <= 2.5)).to(torch.float32)
            extra_parts.extend([sel_purple, held_blue_gold, sel_gold_s, dig_val, hanged_qual, enh_qual])

        if self.use_death_order_feats:
            # Asymmetric left-vs-right selected card quality for exact `Death` (left -> right) & Hanging Chad ordering
            card_qual = (
                0.45 * (rank_id == 13).to(torch.float32)
                + 0.20 * (rank_id == 12).to(torch.float32)
                + 0.50 * (seal_id == 2).to(torch.float32)
                + 0.35 * ((seal_id == 3) | (seal_id == 4)).to(torch.float32)
                + 0.20 * (seal_id == 1).to(torch.float32)
                + 0.45 * ((enh_id == 5) | (enh_id == 4)).to(torch.float32)
                + 0.25 * ((enh_id == 7) | (enh_id == 6)).to(torch.float32)
                + 0.30 * (ed_id > 0).to(torch.float32)
            ) * hand_valid / 1.8
            card_qual = card_qual.clamp(0.0, 1.0)
            left_idx = (sel_mask * self.pos_desc).argmax(dim=-1)
            right_idx = (sel_mask * self.pos_asc).argmax(dim=-1)
            left_val = torch.gather(card_qual, 1, left_idx) * has_sel
            right_val = torch.gather(card_qual, 1, right_idx) * has_sel
            is_pair_sel = ((sel_count >= 1.5) & (sel_count <= 2.5)).to(torch.float32)
            death_gain = (right_val - left_val) * is_pair_sel
            extra_parts.extend([left_val, right_val, death_gain])

        extra = torch.stack(extra_parts, dim=-1)
        sub_feats = torch.cat([hand_oh, sel_hl, sel_flags, held_flags_sub, extra], dim=-1)
        sub_feats = sub_feats * has_sel.unsqueeze(-1)
        return sub_feats, sel_mask, held_mask


class BalatroEntityActionNet(nn.Module):
    """Fast Entity-Transformer + Dense-BMM Action-Conditioned Scoring Policy (v5)."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        D = self.cfg.d_model
        Da = self.cfg.d_action

        self.register_buffer("act_ent_pool", torch.tensor(_ACT_ENT_POOL, dtype=torch.long), persistent=False)
        self.register_buffer("pool_offset", torch.tensor(_POOL_OFFSET, dtype=torch.long), persistent=False)
        self.register_buffer("pool_max", torch.tensor(_POOL_MAX, dtype=torch.long), persistent=False)

        if self.cfg.use_center_meta:
            meta_np = build_center_meta_table()
            self.register_buffer("center_meta", torch.from_numpy(meta_np), persistent=False)
            meta_d = CENTER_META_DIM
        else:
            self.center_meta = None
            meta_d = 0

        self.center_emb = nn.Embedding(NUM_CENTER_KEYS, 32)
        self.blind_emb = nn.Embedding(NUM_BLIND_KEYS, 16) if self.cfg.use_boss_blind_emb else None
        self.rank_emb = nn.Embedding(16, 12)
        self.suit_emb = nn.Embedding(5, 6)
        self.enh_emb = nn.Embedding(10, 8)
        self.ed_emb = nn.Embedding(6, 6)
        self.seal_emb = nn.Embedding(6, 6)
        self.num_action_types = NUM_ACTION_TYPES_V8 if self.cfg.use_swap_buy else NUM_ACTION_TYPES
        self.ent_type_emb = nn.Embedding(6, D)
        self.slot_pos_emb = nn.Embedding(10, D) if self.cfg.use_slot_pos_emb else None
        self.round_played_proj = nn.Linear(12, D, bias=False) if self.cfg.use_round_state else None
        df_dim = self.cfg.deck_feat_dim if self.cfg.use_endless_feats else 0
        self.deck_proj = nn.Linear(df_dim, D, bias=False) if self.cfg.use_endless_feats else None

        g_in = 235 + (16 if self.cfg.use_boss_blind_emb else 0)
        self.global_proj = nn.Sequential(
            nn.Linear(g_in, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        j_syn_d = (4 if self.cfg.use_shop_synergy_feats else 0) + (2 if self.cfg.use_drspectred_v9 else 0)
        s_syn_d = (3 if self.cfg.use_shop_synergy_feats else 0) + (3 if self.cfg.use_drspectred_v9 else 0)
        p_syn_d = 3 if self.cfg.use_drspectred_v9 else 0
        self.hand_proj = nn.Sequential(nn.Linear(15 + 38, D), nn.LayerNorm(D), nn.GELU())
        self.joker_proj = nn.Sequential(nn.Linear(15 + 38 + meta_d + j_syn_d, D), nn.LayerNorm(D), nn.GELU())
        self.cons_proj = nn.Sequential(nn.Linear(7 + 32 + meta_d, D), nn.LayerNorm(D), nn.GELU())
        self.shop_proj = nn.Sequential(nn.Linear(9 + 38 + meta_d + s_syn_d, D), nn.LayerNorm(D), nn.GELU())
        p_in = 15 + 38 + ((32 + meta_d) if self.cfg.use_pack_center_emb else 0) + p_syn_d
        self.pack_proj = nn.Sequential(nn.Linear(p_in, D), nn.LayerNorm(D), nn.GELU())

        self.blocks = nn.ModuleList(
            [FastSDPATransformerBlock(D, self.cfg.n_heads) for _ in range(self.cfg.n_layers)]
        )
        self.post_norm = nn.LayerNorm(D)

        self.value_head = nn.Sequential(
            nn.Linear(D * 4, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
        )

        self.subset_featurizer = DenseBmmSubsetFeaturizer(
            use_joker_score_feats=self.cfg.use_joker_score_feats,
            use_round_state=self.cfg.use_round_state,
            use_endless_feats=self.cfg.use_endless_feats,
            use_drspectred_v9=self.cfg.use_drspectred_v9,
            use_death_order_feats=self.cfg.use_death_order_feats,
        )

        n_at = self.num_action_types
        self.act_type_emb = nn.Embedding(n_at, Da)
        self.g_to_act = nn.Linear(D, Da)
        self.ent_to_act = nn.Linear(D, Da)
        self.swap_buy_to_act = nn.Linear(D, Da) if self.cfg.use_swap_buy else None
        self.sel_to_act = nn.Linear(D, Da)
        self.held_to_act = nn.Linear(D, Da) if self.cfg.use_held_card_pool else None
        self.sub_to_act = (
            nn.Linear(self.subset_featurizer.out_dim, Da)
            if self.cfg.use_subset_poker_feats
            else None
        )
        if self.cfg.use_type_subset_gate:
            self.type_sel_gate = nn.Embedding(n_at, Da)
            self.type_held_gate = nn.Embedding(n_at, Da) if self.cfg.use_held_card_pool else None
            self.type_sub_gate = nn.Embedding(n_at, Da) if self.cfg.use_subset_poker_feats else None
        else:
            self.type_sel_gate = None
            self.type_held_gate = None
            self.type_sub_gate = None

        self.act_hidden = nn.Sequential(
            nn.GELU(),
            nn.Linear(Da, Da // 2),
            nn.GELU(),
        )
        self.act_out = nn.Linear(Da // 2, 1)
        self.act_type_bias = nn.Embedding(n_at, 1) if self.cfg.use_action_type_bias else None
        self.stier_shop_prior = nn.Parameter(torch.zeros(2)) if self.cfg.use_stier_shop_prior else None
        self.death_pack_prior = nn.Parameter(torch.zeros(1)) if self.cfg.use_death_pack_prior else None
        self.aux_play_head = nn.Linear(Da // 2, 2) if self.cfg.use_aux_score_head else None

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.orthogonal_(self.act_out.weight, gain=0.05)
        if self.aux_play_head is not None:
            nn.init.orthogonal_(self.aux_play_head.weight, gain=0.5)
        if self.act_type_bias is not None:
            nn.init.zeros_(self.act_type_bias.weight)
        if self.stier_shop_prior is not None:
            nn.init.zeros_(self.stier_shop_prior)
        if self.death_pack_prior is not None:
            nn.init.zeros_(self.death_pack_prior)
        if self.round_played_proj is not None:
            nn.init.zeros_(self.round_played_proj.weight)
        if self.deck_proj is not None:
            nn.init.zeros_(self.deck_proj.weight)
        if self.swap_buy_to_act is not None:
            nn.init.zeros_(self.swap_buy_to_act.weight)
            nn.init.zeros_(self.swap_buy_to_act.bias)
        for gate in (self.type_sel_gate, self.type_held_gate, self.type_sub_gate):
            if gate is not None:
                nn.init.ones_(gate.weight)

    def load_weights_flexible(self, src_sd: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
        """Lossless warm-start from older checkpoints: expands new cols AND new action-type rows."""
        sd = dict(src_sd)
        if "act_mlp.1.weight" in sd and "act_hidden.1.weight" not in sd:
            sd["act_hidden.1.weight"] = sd.pop("act_mlp.1.weight")
            sd["act_hidden.1.bias"] = sd.pop("act_mlp.1.bias")
            sd["act_out.weight"] = sd.pop("act_mlp.3.weight")
            sd["act_out.bias"] = sd.pop("act_mlp.3.bias")

        cur = self.state_dict()
        expanded = []
        for k, v in list(sd.items()):
            if k in cur and cur[k].shape != v.shape:
                if v.ndim == 2 and cur[k].shape[0] == v.shape[0] and cur[k].shape[1] > v.shape[1]:
                    new_w = torch.zeros_like(cur[k])
                    new_w[:, : v.shape[1]] = v
                    sd[k] = new_w
                    expanded.append(f"{k}:{tuple(v.shape)}->{tuple(cur[k].shape)}")
                elif v.ndim == 2 and cur[k].shape[1] == v.shape[1] and cur[k].shape[0] > v.shape[0]:
                    # Row expansion for action-type embeddings/gates/biases (23 -> 24 SwapBuyJoker)
                    new_w = cur[k].clone()
                    new_w[: v.shape[0]] = v
                    if k == "act_type_emb.weight" and v.shape[0] >= 10:
                        new_w[SWAP_BUY_ACTION_TYPE] = 0.5 * (v[8] + v[9])
                    elif k == "act_type_bias.weight" and v.shape[0] >= 10:
                        new_w[SWAP_BUY_ACTION_TYPE] = 0.5 * (v[8] + v[9]) - 0.5
                    sd[k] = new_w
                    expanded.append(f"{k}:{tuple(v.shape)}->{tuple(cur[k].shape)}")
                else:
                    del sd[k]
        res = self.load_state_dict(sd, strict=False)
        return list(res.missing_keys), expanded

    @staticmethod
    def unpack_obs(obs_flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        obs_flat = torch.nan_to_num(obs_flat, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 1024.0)
        B = obs_flat.shape[0]
        g = obs_flat[:, :OBS_GLOBAL_END]
        h = obs_flat[:, OBS_GLOBAL_END:OBS_HAND_END].view(B, 8, 15)
        j = obs_flat[:, OBS_HAND_END:OBS_JOKER_END].view(B, 5, 15)
        c = obs_flat[:, OBS_JOKER_END:OBS_CONS_END].view(B, 2, 7)
        s = obs_flat[:, OBS_CONS_END:OBS_SHOP_END].view(B, 10, 9)
        p = obs_flat[:, OBS_SHOP_END:OBS_PACK_END].view(B, 5, 15)
        ec = obs_flat[:, OBS_PACK_END:OBS_COUNTS_END]
        return g, h, j, c, s, p, ec

    def _center_features(self, cid: torch.Tensor) -> torch.Tensor:
        emb = self.center_emb(cid)
        if self.center_meta is not None:
            return torch.cat([emb, self.center_meta[cid].to(emb.dtype)], dim=-1)
        return emb

    def _encode_playing_cards(
        self,
        x: torch.Tensor,
        proj: nn.Module,
        *,
        include_pack_center: bool = False,
        extra_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rank = (x[..., 0] * 14.0).round().clamp(0, 15).to(torch.long)
        suit = (x[..., 1] * 3.0).round().clamp(0, 4).to(torch.long)
        enh = (x[..., 3] * 8.0).round().clamp(0, 9).to(torch.long)
        ed = (x[..., 4] * 4.0).round().clamp(0, 5).to(torch.long)
        seal = (x[..., 5] * 4.0).round().clamp(0, 5).to(torch.long)
        parts = [x, self.rank_emb(rank), self.suit_emb(suit), self.enh_emb(enh), self.ed_emb(ed), self.seal_emb(seal)]
        if include_pack_center:
            p_cid = (x[..., 14] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
            parts.append(self._center_features(p_cid))
        if extra_feats is not None:
            parts.append(extra_feats.to(x.dtype))
        return proj(torch.cat(parts, dim=-1))

    def encode_state(
        self,
        obs_flat: torch.Tensor,
        round_played: torch.Tensor | None = None,
        deck_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g, h, j, c, s, p, ec = self.unpack_obs(obs_flat)
        B = g.shape[0]
        device = g.device

        if self.blind_emb is not None:
            bid = (g[:, 26] * 30.0).round().clamp(0, NUM_BLIND_KEYS - 1).to(torch.long)
            g_in = torch.cat([g, self.blind_emb(bid)], dim=-1)
        else:
            g_in = g
        g_tok = self.global_proj(g_in).unsqueeze(1)
        if self.round_played_proj is not None and round_played is not None:
            g_tok = g_tok + self.round_played_proj(round_played.to(g_tok.dtype)).unsqueeze(1)
        if self.deck_proj is not None and deck_feats is not None:
            df_d = self.cfg.deck_feat_dim
            if deck_feats.shape[-1] >= df_d:
                df_proj_in = deck_feats[:, :df_d]
            else:
                df_proj_in = F.pad(deck_feats, (0, df_d - deck_feats.shape[-1]))
            g_tok = g_tok + self.deck_proj(df_proj_in.to(g_tok.dtype)).unsqueeze(1)
        h_tok = self._encode_playing_cards(h, self.hand_proj)

        counts = ec.round().to(torch.long)
        j_cid = (j[..., 0] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
        j_ed = (j[..., 2] * 4.0).round().clamp(0, 5).to(torch.long)

        c_cid = (c[..., 0] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
        c_tok = self.cons_proj(torch.cat([c, self._center_features(c_cid)], dim=-1))

        s_cid = (s[..., 0] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
        s_ed = (s[..., 5] * 4.0).round().clamp(0, 5).to(torch.long)

        j_parts = [j, self._center_features(j_cid), self.ed_emb(j_ed)]
        s_parts = [s, self._center_features(s_cid), self.ed_emb(s_ed)]
        p_extra = None

        if self.cfg.use_shop_synergy_feats or self.cfg.use_drspectred_v9:
            j_val_f = (torch.arange(5, device=device).unsqueeze(0) < counts[:, 1:2]).to(torch.float32)
            s_val_f = (torch.arange(10, device=device).unsqueeze(0) < counts[:, 3:4]).to(torch.float32)
            df_in = (
                deck_feats
                if deck_feats is not None
                else torch.zeros((B, DECK_FEAT_DIM), dtype=torch.float32, device=device)
            )
            if self.cfg.use_shop_synergy_feats:
                j_xm_f = j[..., 11].clamp(min=1.0, max=20.0) * torch.where(j_ed == 3, 1.5, 1.0)
                j_syn, s_syn = compute_shop_synergy_features(j_cid, j_val_f, j_xm_f, s_cid, s_val_f, df_in)
                j_parts.append(j_syn.to(j.dtype))
                s_parts.append(s_syn.to(s.dtype))
            if self.cfg.use_drspectred_v9:
                p_val_f = (torch.arange(5, device=device).unsqueeze(0) < counts[:, 4:5]).to(torch.float32)
                p_cid_f = (p[..., 14] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
                j_ex, s_ex, p_extra = compute_drspectred_entity_extras(
                    g, j_cid, j_val_f, s_cid, s_val_f, p, p_cid_f, p_val_f, df_in
                )
                j_parts.append(j_ex.to(j.dtype))
                s_parts.append(s_ex.to(s.dtype))

        j_tok = self.joker_proj(torch.cat(j_parts, dim=-1))
        s_tok = self.shop_proj(torch.cat(s_parts, dim=-1))
        p_tok = self._encode_playing_cards(
            p, self.pack_proj, include_pack_center=self.cfg.use_pack_center_emb, extra_feats=p_extra
        )

        if self.slot_pos_emb is not None:
            pos = self.slot_pos_emb.weight
            h_tok = h_tok + pos[:8]
            j_tok = j_tok + pos[:5]
            c_tok = c_tok + pos[:2]
            s_tok = s_tok + pos[:10]
            p_tok = p_tok + pos[:5]

        et = self.ent_type_emb.weight
        tokens = torch.cat(
            [g_tok + et[0], h_tok + et[1], j_tok + et[2], c_tok + et[3], s_tok + et[4], p_tok + et[5]],
            dim=1,
        )

        pad_g = torch.zeros((B, 1), dtype=torch.bool, device=device)
        pad_h = torch.arange(8, device=device).unsqueeze(0) >= counts[:, 0:1]
        pad_j = torch.arange(5, device=device).unsqueeze(0) >= counts[:, 1:2]
        pad_c = torch.arange(2, device=device).unsqueeze(0) >= counts[:, 2:3]
        pad_s = torch.arange(10, device=device).unsqueeze(0) >= counts[:, 3:4]
        pad_p = torch.arange(5, device=device).unsqueeze(0) >= counts[:, 4:5]
        key_pad = torch.cat([pad_g, pad_h, pad_j, pad_c, pad_s, pad_p], dim=1)

        attn_bias = torch.zeros((B, 1, 1, 31), dtype=tokens.dtype, device=device)
        attn_bias.masked_fill_(key_pad.view(B, 1, 1, 31), float("-inf"))

        x = tokens
        for blk in self.blocks:
            x = blk(x, attn_bias)
        ctx = self.post_norm(x) * (~key_pad).to(x.dtype).unsqueeze(-1)
        g_ctx = ctx[:, 0]

        def _mmean(tok: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
            w = (~pad).to(tok.dtype).unsqueeze(-1)
            return tok.sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

        v_in = torch.cat(
            [g_ctx, _mmean(ctx[:, 1:9], pad_h), _mmean(ctx[:, 9:14], pad_j), _mmean(ctx[:, 16:26], pad_s)],
            dim=-1,
        )
        value = self.value_head(v_in).squeeze(-1)
        return ctx, g_ctx, value, g, h, j, ec

    @torch.no_grad()
    def _compute_s_stier_flag(
        self,
        obs_flat: torch.Tensor,
        g: torch.Tensor,
        ec: torch.Tensor,
        deck_feats: torch.Tensor | None,
    ) -> torch.Tensor:
        device = obs_flat.device
        B = obs_flat.shape[0]
        s = obs_flat[:, OBS_CONS_END:OBS_SHOP_END].view(B, 10, 9)
        s_cid = (s[..., 0] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
        s_cnt = ec[:, 3:4].round().to(torch.long)
        s_val = (torch.arange(10, device=device).unsqueeze(0) < s_cnt).to(torch.float32)
        j_lut = _V9_JOKER_TIER_LUT.to(device)
        is_stier_s = ((j_lut[s_cid] >= 0.55) & (s_val > 0.5)).to(torch.float32)
        ante_f = (g[:, 10].float() * 8.0).clamp(1.0, 25.0)
        df_tmp = (
            deck_feats.float()
            if deck_feats is not None
            else torch.zeros((B, DECK_FEAT_DIM), dtype=torch.float32, device=device)
        )
        dsize = (df_tmp[:, 6].clamp(0.0, 3.0) * 60.0).clamp(min=1.0)
        kings_n = df_tmp[:, 0].clamp(0.0, 1.0) * dsize
        gold_n = df_tmp[:, 5].clamp(0.0, 1.0) * dsize
        is_late_s = (s_cid == CENTER_ID_BARON) | (s_cid == CENTER_ID_MIME) | (s_cid == CENTER_ID_IDOL)
        late_ready = ((ante_f >= 2.5) | (kings_n >= 5.5)).unsqueeze(1)
        flag = torch.where(is_late_s & (~late_ready), is_stier_s * 0.15, is_stier_s)
        is_tkt_s = s_cid == CENTER_ID_TICKET
        gold_ready = (gold_n >= 1.5).unsqueeze(1)
        return torch.where(is_tkt_s & (~gold_ready), flag * 0.20, flag)

    def forward(
        self,
        obs_flat: torch.Tensor,
        act_packed: torch.Tensor,
        chosen_act: torch.Tensor | None = None,
        round_played: torch.Tensor | None = None,
        deck_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        B, A = act_packed.shape
        ctx, g_ctx, value, g, h, j, ec = self.encode_state(
            obs_flat, round_played=round_played, deck_feats=deck_feats
        )
        s_stier_flag = (
            self._compute_s_stier_flag(obs_flat, g, ec, deck_feats)
            if self.stier_shop_prior is not None
            else None
        )

        valid_mask = (act_packed >> 23) != 0
        atype = ((act_packed >> 17) & 0x3F).to(torch.long).clamp(0, self.num_action_types - 1)
        aent = (((act_packed >> 12) & 0x1F) - 1).to(torch.long)
        is_swap_buy = atype == SWAP_BUY_ACTION_TYPE
        raw_low = act_packed & 0xFFF
        acard = torch.where(is_swap_buy, torch.zeros_like(raw_low), raw_low)

        h_act = self.act_type_emb(atype) + self.g_to_act(g_ctx).unsqueeze(1)

        pool = self.act_ent_pool[atype]
        p_off = self.pool_offset[pool]
        p_max = self.pool_max[pool]
        valid_ent = (pool > 0) & (aent >= 0) & (aent < p_max)
        tok_idx = torch.where(valid_ent, p_off + aent.clamp(min=0), torch.zeros_like(p_off))
        ent_proj = self.ent_to_act(ctx)
        Da = ent_proj.shape[-1]
        ent_feat = torch.gather(ent_proj, 1, tok_idx.unsqueeze(-1).expand(B, A, Da))
        h_act = h_act + ent_feat * valid_ent.to(h_act.dtype).unsqueeze(-1)

        # Atomic SwapBuyJoker(sell_j, buy_s): also attend directly to shop token `buy_s`!
        if self.swap_buy_to_act is not None:
            buy_idx = (raw_low - 1).clamp(min=0, max=9).to(torch.long)
            valid_buy = is_swap_buy & (raw_low >= 1) & (raw_low <= 10)
            shop_proj = self.swap_buy_to_act(ctx[:, 16:26])  # (B, 10, Da)
            buy_feat = torch.gather(shop_proj, 1, buy_idx.unsqueeze(-1).expand(B, A, Da))
            h_act = h_act + buy_feat * valid_buy.to(h_act.dtype).unsqueeze(-1)

        sub_feats, sel_mask, held_mask = self.subset_featurizer(
            h, j, g, ec, acard, round_played=round_played
        )
        sel_pool = torch.bmm(sel_mask.to(h_act.dtype), self.sel_to_act(ctx[:, 1:9]))
        if self.type_sel_gate is not None:
            sel_pool = sel_pool * self.type_sel_gate(atype).to(h_act.dtype)
        h_act = h_act + sel_pool

        if self.held_to_act is not None:
            held_pool = torch.bmm(held_mask.to(h_act.dtype), self.held_to_act(ctx[:, 1:9]))
            if self.type_held_gate is not None:
                held_pool = held_pool * self.type_held_gate(atype).to(h_act.dtype)
            h_act = h_act + held_pool

        if self.sub_to_act is not None:
            sf = self.sub_to_act(sub_feats.to(h_act.dtype))
            if self.type_sub_gate is not None:
                sf = sf * self.type_sub_gate(atype).to(h_act.dtype)
            h_act = h_act + sf

        h_pen = self.act_hidden(h_act)
        logits = self.act_out(h_pen).squeeze(-1)
        if self.act_type_bias is not None:
            logits = logits + self.act_type_bias(atype).squeeze(-1)
        if self.stier_shop_prior is not None and s_stier_flag is not None:
            is_buy = (atype == 8) & (aent >= 0) & (aent < 10)
            buy_slot = aent.clamp(min=0, max=9)
            buy_flag = torch.gather(s_stier_flag, 1, buy_slot) * is_buy.to(torch.float32)
            swap_slot = (raw_low - 1).clamp(min=0, max=9).to(torch.long)
            valid_swap = is_swap_buy & (raw_low >= 1) & (raw_low <= 10)
            swap_flag = torch.gather(s_stier_flag, 1, swap_slot) * valid_swap.to(torch.float32)
            logits = logits + self.stier_shop_prior[0] * buy_flag + self.stier_shop_prior[1] * swap_flag
        if self.death_pack_prior is not None and self.cfg.use_death_order_feats:
            p_raw = obs_flat[:, OBS_SHOP_END:OBS_PACK_END].view(B, 5, 15)
            p_cid = (p_raw[..., 14] * 299.0).round().clamp(0, NUM_CENTER_KEYS - 1).to(torch.long)
            is_death_slot = (p_cid == 24).to(torch.float32)  # 24 = c_death
            is_pick_p = (atype == 14) & (aent >= 0) & (aent < 5)
            pick_death = torch.gather(is_death_slot, 1, aent.clamp(min=0, max=4)) * is_pick_p.to(torch.float32)
            # sub_feats[..., -1] is death_gain = (right_val - left_val) * is_pair_sel in [-1, +1]
            d_gain = (sub_feats[..., -1].float() - 0.12).clamp(min=0.0)
            logits = logits + self.death_pack_prior[0] * pick_death * (d_gain * 2.0).clamp(max=1.0)
        logits = logits.float().masked_fill(~valid_mask, -1e9)

        if chosen_act is not None and self.aux_play_head is not None:
            b_ar = torch.arange(B, device=obs_flat.device)
            h_chosen = h_pen[b_ar, chosen_act]
            aux_preds = self.aux_play_head(h_chosen).float()
            return logits, value.float(), aux_preds

        return logits, value.float()

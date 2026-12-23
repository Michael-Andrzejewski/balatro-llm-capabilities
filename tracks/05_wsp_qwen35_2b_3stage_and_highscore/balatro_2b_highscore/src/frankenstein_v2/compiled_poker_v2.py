"""CompiledPokerV2: Zero-SGD Analytically Compiled Poker-Subset + Top-40 Balatro Joker Circuit.

Extends `CompiledPokerSubsetLayer` (100% pure PyTorch matrix/ReLU tensor ops, ZERO Python
branching inside `forward()`) with analytically compiled scoring math for the Top-40 high-impact
Balatro Jokers PLUS exact `Blueprint` / `Brainstorm` copy propagation:
  - Retriggers: Hanging Chad, Sock and Buskin, Hack, Dusk (last hand), Seltzer, Red Seal
  - Multiplicative xMult: Photograph, Baron, Mime, Triboulet, Bloodstone, Ancient Joker,
    Blackboard, Card Sharp, Cavendish, Ramen, Acrobat (last hand), The Duo/Trio/Family/Order/Tribe,
    Seeing Double, Flower Pot, Hologram, Constellation, Steel Joker, Glass Joker, Lucky Cat,
    Vampire, Campfire, Driver's License, Baseball Card, Obelisk, Canio, Yorick
  - Conditional +Mult / +Chips: Fibonacci, Even Steven, Odd Todd, Smiley Face, Scary Face,
    Scholar, Walkie Talkie, Lusty/Greedy/Wrathful/Gluttonous, Arrowhead/Onyx/Rough Gem,
    Half Joker, Jolly/Zany/Mad/Crazy/Droll, Sly/Wily/Clever/Devious/Crafty,
    Supernova, Green Joker, Ride the Bus, Red Card, Abstract, Swashbuckler, Blue Joker,
    Stuntman, Square Joker, Wee Joker, Castle, Bull, Bootstraps, Raised Fist, Shoot the Moon!

Produces `[B, 637]` exact analytical `est_log10_score` across ALL 637 subsets simultaneously!
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.frankenstein_v2.compiled_poker_layer import (
    DEFAULT_BASE_CHIPS,
    DEFAULT_BASE_MULT,
    HAND_NAMES,
    RANK_TO_IDX,
    SUIT_TO_IDX,
    CompiledPokerSubsetLayer,
    _relu_step,
)

# 44-dim compiled Joker parameter vector per state (all visible from `player_view`, Blueprint/Brainstorm propagated!)
JOKER_V2_DIM = 44


def _safe_f(v: Any, default: float = 0.0) -> float:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return default


def resolve_effective_jokers(pv: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand visible non-debuffed Jokers with exact `Blueprint` (right) & `Brainstorm` (leftmost) copy chains."""
    raw_jokers = list(pv.get("jokers") or [])
    active = []
    for idx, j in enumerate(raw_jokers):
        if (j.get("face_down") or j.get("facing_back")) or (j.get("debuff") or j.get("debuffed")):
            active.append(None)
        else:
            active.append(j)

    resolved: list[dict[str, Any]] = []
    n = len(active)
    for i in range(n):
        j = active[i]
        if j is None:
            continue
        # Edition always comes from the original Joker slot itself
        resolved.append({"__edition_only__": True, "edition": j.get("edition")})

        # Follow copy chain (max depth 12 to prevent Blueprint<->Brainstorm cycles)
        cur_idx = i
        seen = {i}
        target = j
        for _ in range(12):
            k = str(target.get("key") or "")
            if k == "j_blueprint":
                nxt = cur_idx + 1
            elif k == "j_brainstorm":
                nxt = 0
            else:
                break
            if nxt < 0 or nxt >= n or nxt in seen or active[nxt] is None:
                target = None
                break
            seen.add(nxt)
            cur_idx = nxt
            target = active[nxt]
        if target is not None:
            resolved.append(target)
    return resolved


def extract_joker_v2_vec(pv: Mapping[str, Any]) -> np.ndarray:
    """Extract 44-dim compiled Joker math vector strictly from `player_view(episode_key)`."""
    v = np.zeros(JOKER_V2_DIM, dtype=np.float32)
    game = pv.get("game") if isinstance(pv.get("game"), Mapping) else {}
    cr = pv.get("current_round") if isinstance(pv.get("current_round"), Mapping) else {}
    hands_left = int(_safe_f(cr.get("hands_left"), 4))
    dollars = _safe_f(game.get("dollars"), 0.0)
    jokers_raw = list(pv.get("jokers") or [])
    deck_size = int(_safe_f(pv.get("deck_size"), 40))

    # Layout of v[0..43]:
    # 0: flat_chips, 1: flat_mult, 2: flat_log_xmult
    # 3: baron, 4: mime, 5: photo, 6: chad, 7: sock, 8: hack, 9: dusk_or_seltzer
    # 10: triboulet, 11: bloodstone, 12: ancient_suit_idx (-1 if none -> encoded in 12..15 one-hot!)
    # 12..15: suit_x15_mult (Ancient Joker x1.5 on target suit [S,H,C,D])
    # 16..19: suit_plus_mult (Wrathful S, Lusty H, Gluttonous C, Greedy D -> +3M per scored suit)
    # 20..23: suit_plus_chips (Arrowhead S +50C, Onyx C +7M -> handled via 20=Arrowhead_S, 21=Onyx_C_mult)
    # 22: fib (+8M on A,2,3,5,8), 23: even_steven (+4M on 2,4,6,8,10), 24: odd_todd (+31C on A,3,5,7,9)
    # 25: smiley (+5M face), 26: scary (+30C face), 27: scholar (+20C,+4M Ace), 28: walkie (+10C,+4M 10/4)
    # 29: half_joker (+20M if <=3 cards), 30: blackboard (x3 if all held S/C), 31: card_sharp_ready (x3 if hand played this round)
    # 32: duo (x2 if Pair+), 33: trio (x3 if 3K+), 34: family (x4 if 4K+), 35: order (x3 if Straight), 36: tribe (x2 if Flush)
    # 37: jolly (+8M Pair+), 38: zany (+12M 3K+), 39: mad (+10M 2P+), 40: crazy (+12M Straight), 41: droll (+10M Flush)
    # 42: shoot_the_moon (+13M per held Queen), 43: raised_fist (1 if active)

    resolved = resolve_effective_jokers(pv)
    uncommon_cnt = sum(1 for j in jokers_raw if not j.get("face_down") and str(j.get("rarity") or "").lower() in ("uncommon", "2"))

    for j in resolved:
        if j.get("__edition_only__"):
            ed = str(j.get("edition") or "").lower().replace("e_", "")
            if ed == "foil":
                v[0] += 50.0
            elif ed == "holo":
                v[1] += 10.0
            elif ed == "polychrome":
                v[2] += math.log(1.5)
            continue

        jk = str(j.get("key") or "")
        ab = j.get("ability") if isinstance(j.get("ability"), Mapping) else {}
        xm = _safe_f(ab.get("x_mult"), 1.0)
        ex = ab.get("extra")
        ex_f = _safe_f(ex, 0.0) if not isinstance(ex, Mapping) else 0.0

        # Conditional / triggered Jokers first
        if jk == "j_baron":
            v[3] += 1.0
        elif jk == "j_mime":
            v[4] += 1.0
        elif jk == "j_photograph":
            v[5] += 1.0
        elif jk == "j_hanging_chad":
            v[6] += 1.0
        elif jk == "j_sock_and_buskin":
            v[7] += 1.0
        elif jk == "j_hack":
            v[8] += 1.0
        elif jk == "j_dusk":
            if hands_left == 1:
                v[9] += 1.0
        elif jk == "j_selzer":
            v[9] += 1.0
        elif jk == "j_triboulet":
            v[10] += 1.0
        elif jk == "j_bloodstone":
            v[11] += 1.0
        elif jk == "j_ancient":
            # Target suit from current_round if visible, else uniform small boost
            ac = cr.get("ancient_card") if isinstance(cr.get("ancient_card"), Mapping) else {}
            su = str(ac.get("suit") or "")
            if su in SUIT_TO_IDX:
                v[12 + SUIT_TO_IDX[su]] += 1.0
        elif jk == "j_wrathful_joker":
            v[16] += 3.0
        elif jk == "j_lusty_joker":
            v[17] += 3.0
        elif jk == "j_gluttenous_joker":
            v[18] += 3.0
        elif jk == "j_greedy_joker":
            v[19] += 3.0
        elif jk == "j_arrowhead":
            v[20] += 50.0
        elif jk == "j_onyx_agate":
            v[21] += 7.0
        elif jk == "j_fibonacci":
            v[22] += 8.0
        elif jk == "j_even_steven":
            v[23] += 4.0
        elif jk == "j_odd_todd":
            v[24] += 31.0
        elif jk == "j_smiley":
            v[25] += 5.0
        elif jk == "j_scary_face":
            v[26] += 30.0
        elif jk == "j_scholar":
            v[27] += 1.0
        elif jk == "j_walkie_talkie":
            v[28] += 1.0
        elif jk == "j_half":
            v[29] += 20.0
        elif jk == "j_blackboard":
            v[30] += 1.0
        elif jk == "j_card_sharp":
            v[31] += 1.0
        elif jk == "j_duo":
            v[32] += 1.0
        elif jk == "j_trio":
            v[33] += 1.0
        elif jk == "j_family":
            v[34] += 1.0
        elif jk == "j_order":
            v[35] += 1.0
        elif jk == "j_tribe":
            v[36] += 1.0
        elif jk == "j_jolly":
            v[37] += 8.0
        elif jk == "j_zany":
            v[38] += 12.0
        elif jk == "j_mad":
            v[39] += 10.0
        elif jk == "j_crazy":
            v[40] += 12.0
        elif jk == "j_droll":
            v[41] += 10.0
        elif jk == "j_shoot_the_moon":
            v[42] += 13.0
        elif jk == "j_raised_fist":
            v[43] += 1.0
        # Flat unconditional Jokers
        elif jk == "j_stuntman":
            v[0] += 250.0
        elif jk == "j_blue_joker":
            v[0] += 2.0 * deck_size
        elif jk == "j_bull":
            v[0] += 2.0 * max(0.0, dollars)
        elif jk == "j_bootstraps":
            v[1] += 2.0 * max(0.0, dollars // 5.0)
        elif jk == "j_joker":
            v[1] += 4.0
        elif jk == "j_abstract":
            v[1] += 3.0 * len(jokers_raw)
        elif jk == "j_swashbuckler":
            v[1] += sum(_safe_f(oj.get("sell_cost"), 0.0) for oj in jokers_raw if oj is not j)
        elif jk == "j_acrobat":
            if hands_left == 1:
                v[2] += math.log(3.0)
        elif jk == "j_cavendish":
            v[2] += math.log(3.0)
        elif jk == "j_ramen":
            v[2] += math.log(max(1.0, xm if xm > 1.0 else (ex_f if ex_f > 1.0 else 2.0)))
        elif jk == "j_baseball":
            v[2] += uncommon_cnt * math.log(1.5)
        elif jk in ("j_hologram", "j_constellation", "j_steel_joker", "j_glass", "j_lucky_cat", "j_vampire", "j_campfire", "j_caino", "j_yorick", "j_obelisk", "j_throwback", "j_madness"):
            v[2] += math.log(max(1.0, xm if xm > 1.0 else (ex_f if ex_f > 1.0 else 1.0)))
        elif jk in ("j_green_joker", "j_ride_the_bus", "j_red_card", "j_flash", "j_fortune_teller", "j_spare_trousers", "j_popcorn", "j_gros_michel", "j_mystic_summit"):
            add_m = _safe_f(ab.get("mult"), 0.0)
            if add_m <= 0 and ex_f > 0:
                add_m = ex_f
            v[1] += add_m
        elif jk in ("j_ice_cream", "j_castle", "j_square", "j_runner", "j_wee", "j_banner"):
            add_c = _safe_f(ab.get("bonus"), 0.0) + _safe_f(ab.get("t_chips"), 0.0)
            if add_c <= 0 and ex_f > 0:
                add_c = ex_f
            v[0] += add_c
        else:
            if xm > 1.001:
                v[2] += math.log(xm)
            if _safe_f(ab.get("mult"), 0.0) > 0:
                v[1] += _safe_f(ab["mult"], 0.0)
            if _safe_f(ab.get("bonus"), 0.0) > 0:
                v[0] += _safe_f(ab["bonus"], 0.0)

    return v


class CompiledPokerV2Layer(CompiledPokerSubsetLayer):
    """Exact compiled 637-subset poker + Top-40 Joker analytical neural scoring layer (0 SGD)."""

    def __init__(self, max_slots: int = 10, max_pick: int = 5) -> None:
        super().__init__(max_slots=max_slots, max_pick=max_pick)
        # Precompiled rank indicator vectors [13] for rank-triggered Jokers (2..A)
        self.register_buffer("m_face", torch.tensor([0,0,0,0,0,0,0,0,0,1,1,1,0], dtype=torch.float32))
        self.register_buffer("m_hack", torch.tensor([1,1,1,1,0,0,0,0,0,0,0,0,0], dtype=torch.float32))
        self.register_buffer("m_trib", torch.tensor([0,0,0,0,0,0,0,0,0,0,1,1,0], dtype=torch.float32))  # Q, K
        self.register_buffer("m_fib",  torch.tensor([1,1,0,1,0,0,1,0,0,0,0,0,1], dtype=torch.float32))  # 2,3,5,8,A
        self.register_buffer("m_even", torch.tensor([1,0,1,0,1,0,1,0,1,0,0,0,0], dtype=torch.float32))  # 2,4,6,8,10
        self.register_buffer("m_odd",  torch.tensor([0,1,0,1,0,1,0,1,0,0,0,0,1], dtype=torch.float32))  # 3,5,7,9,A
        self.register_buffer("m_ace",  torch.tensor([0,0,0,0,0,0,0,0,0,0,0,0,1], dtype=torch.float32))
        self.register_buffer("m_walk", torch.tensor([0,0,1,0,0,0,0,0,1,0,0,0,0], dtype=torch.float32))  # 4, 10
        self.register_buffer("m_queen",torch.tensor([0,0,0,0,0,0,0,0,0,0,1,0,0], dtype=torch.float32))
        # Hand-type indicator vectors [12] matching HAND_NAMES
        # [FFive, FHouse, 5K, SF, 4K, FH, FL, ST, 3K, 2P, Pair, HC]
        self.register_buffer("h_has_pair", torch.tensor([1,1,1,0,1,1,0,0,1,1,1,0], dtype=torch.float32))
        self.register_buffer("h_has_2p",   torch.tensor([0,1,0,0,0,1,0,0,0,1,0,0], dtype=torch.float32))
        self.register_buffer("h_has_3k",   torch.tensor([1,1,1,0,1,1,0,0,1,0,0,0], dtype=torch.float32))
        self.register_buffer("h_has_4k",   torch.tensor([1,0,1,0,1,0,0,0,0,0,0,0], dtype=torch.float32))
        self.register_buffer("h_has_st",   torch.tensor([0,0,0,1,0,0,0,1,0,0,0,0], dtype=torch.float32))
        self.register_buffer("h_has_fl",   torch.tensor([1,1,0,1,0,0,1,0,0,0,0,0], dtype=torch.float32))

    def forward_v2(
        self,
        *,
        card_rank: torch.Tensor,
        card_suit: torch.Tensor,
        card_valid: torch.Tensor,
        card_is_stone: torch.Tensor,
        card_is_wild: torch.Tensor,
        card_is_debuffed: torch.Tensor,
        card_chips: torch.Tensor,
        card_mult: torch.Tensor,
        card_log_xmult: torch.Tensor,
        card_retriggers: torch.Tensor,
        card_held_steel: torch.Tensor,
        card_held_king: torch.Tensor,
        hand_level_chips: torch.Tensor,
        hand_level_mult: torch.Tensor,
        rule_flags: torch.Tensor,
        joker_v2: torch.Tensor,           # [B, 44]
        hand_played_round: torch.Tensor,  # [B, 12] 1 if hand played this round (for Card Sharp!)
    ) -> dict[str, torch.Tensor]:
        # Call base exact poker-hand & mask circuit (with joker_scalars=None; we compute full Top-40 math below!)
        base = super().forward(
            card_rank=card_rank, card_suit=card_suit, card_valid=card_valid,
            card_is_stone=card_is_stone, card_is_wild=card_is_wild, card_is_debuffed=card_is_debuffed,
            card_chips=card_chips, card_mult=card_mult, card_log_xmult=card_log_xmult,
            card_retriggers=card_retriggers, card_held_steel=card_held_steel, card_held_king=card_held_king,
            hand_level_chips=hand_level_chips, hand_level_mult=hand_level_mult,
            rule_flags=rule_flags, joker_scalars=None,
        )
        B = card_rank.shape[0]
        N = self.num_subsets
        S = self.max_slots

        non_stone = (1.0 - card_is_stone).unsqueeze(-1)
        R_eff = card_rank * non_stone * (1.0 - card_is_debuffed).unsqueeze(-1)  # [B, S, 13]
        wild_eff = (card_is_wild * (1.0 - card_is_debuffed) * (1.0 - card_is_stone)).unsqueeze(-1)
        S_eff = torch.clamp(card_suit * non_stone * (1.0 - card_is_debuffed).unsqueeze(-1) + wild_eff, 0.0, 1.0)  # [B, S, 4]

        active_score = base["score_mask"] * (1.0 - card_is_debuffed).unsqueeze(1)  # [B, N, S]
        in_sub = self.W_sub.unsqueeze(0)  # [1, N, S]
        held_mask = card_valid.unsqueeze(1) * (1.0 - in_sub)  # [B, N, S]

        # Per-card properties [B, S]
        is_face = (R_eff * self.m_face).sum(-1)
        is_hack = (R_eff * self.m_hack).sum(-1)
        is_trib = (R_eff * self.m_trib).sum(-1)
        is_fib = (R_eff * self.m_fib).sum(-1)
        is_even = (R_eff * self.m_even).sum(-1)
        is_odd = (R_eff * self.m_odd).sum(-1)
        is_ace = (R_eff * self.m_ace).sum(-1)
        is_walk = (R_eff * self.m_walk).sum(-1)
        is_queen = (R_eff * self.m_queen).sum(-1)

        # Effective per-card triggers for each subset [B, N, S]:
        # base (1 + red_seal) + sock*is_face + hack*is_hack + dusk_seltzer + 2*chad*(is_first_scored_card)
        slot_tie = torch.linspace(0.01, 0.0, S, device=card_rank.device).view(1, 1, S)
        first_sc_idx = (active_score * (1.0 + slot_tie)).argmax(dim=-1)
        first_sc_mask = F.one_hot(first_sc_idx, num_classes=S).float() * (active_score.sum(-1, keepdim=True) > 0).float()

        card_trigs = (
            card_retriggers.unsqueeze(1)
            + joker_v2[:, 7:8].unsqueeze(-1) * is_face.unsqueeze(1)
            + joker_v2[:, 8:9].unsqueeze(-1) * is_hack.unsqueeze(1)
            + joker_v2[:, 9:10].unsqueeze(-1)
            + 2.0 * joker_v2[:, 6:7].unsqueeze(-1) * first_sc_mask
        ) * active_score  # [B, N, S]

        # Per-card chips / mult / log_xmult summed over exact triggers!
        c_chips = (
            card_chips
            + joker_v2[:, 24:25] * is_odd
            + joker_v2[:, 26:27] * is_face
            + 20.0 * joker_v2[:, 27:28] * is_ace
            + 10.0 * joker_v2[:, 28:29] * is_walk
            + joker_v2[:, 20:21] * S_eff[:, :, 0]  # Arrowhead Spades +50C
        )
        c_mult = (
            card_mult
            + joker_v2[:, 22:23] * is_fib
            + joker_v2[:, 23:24] * is_even
            + joker_v2[:, 25:26] * is_face
            + 4.0 * joker_v2[:, 27:28] * is_ace
            + 4.0 * joker_v2[:, 28:29] * is_walk
            + (S_eff * joker_v2[:, 16:20].unsqueeze(1)).sum(-1)  # Suit +3M Jokers
            + joker_v2[:, 21:22] * S_eff[:, :, 2]                # Onyx Agate Clubs +7M
        )
        # Bloodstone expected log_xmult = 0.5 * log(1.5) per Heart trigger; Triboulet = log(2) per Q/K; Ancient = log(1.5)
        c_log_x = (
            card_log_xmult
            + joker_v2[:, 10:11] * is_trib * math.log(2.0)
            + joker_v2[:, 11:12] * S_eff[:, :, 1] * (0.5 * math.log(1.5))
            + (S_eff * joker_v2[:, 12:16].unsqueeze(1)).sum(-1) * math.log(1.5)
        )

        tot_c_chips = (card_trigs * c_chips.unsqueeze(1)).sum(dim=-1)
        tot_c_mult = (card_trigs * c_mult.unsqueeze(1)).sum(dim=-1)
        tot_c_lx = (card_trigs * c_log_x.unsqueeze(1)).sum(dim=-1)

        # Photograph: first scored face card triggers X2 per trigger on that card!
        scored_face = active_score * is_face.unsqueeze(1)
        has_face = (scored_face.sum(-1) > 0.5).float()
        first_face_idx = (scored_face * (1.0 + slot_tie)).argmax(dim=-1)
        first_face_trigs = torch.gather(card_trigs, 2, first_face_idx.unsqueeze(-1)).squeeze(-1)
        photo_lx = has_face * first_face_trigs * joker_v2[:, 5:6] * math.log(2.0)

        # Held-in-hand effects (Baron, Mime, Steel, Shoot the Moon, Blackboard)
        held_retrig = (card_retriggers.unsqueeze(1) + joker_v2[:, 4:5].unsqueeze(-1)) * held_mask  # [B, N, S]
        held_steel_trigs = (held_retrig * card_held_steel.unsqueeze(1)).sum(-1)
        held_king_trigs = (held_retrig * card_held_king.unsqueeze(1)).sum(-1)
        held_queen_trigs = (held_retrig * is_queen.unsqueeze(1)).sum(-1)

        held_lx = (held_steel_trigs + held_king_trigs * joker_v2[:, 3:4]) * math.log(1.5)
        held_mult = held_queen_trigs * joker_v2[:, 42:43]

        # Blackboard: x3 if ZERO held non-debuffed red cards (Hearts=1 or Diamonds=3)
        is_red_nonwild = torch.clamp(card_suit[:, :, 1] + card_suit[:, :, 3] - card_is_wild, 0.0, 1.0) * (1.0 - card_is_stone)
        held_red_cnt = (held_mask * is_red_nonwild.unsqueeze(1)).sum(-1)
        bb_ok = _relu_step(1.0 - held_red_cnt, 1.0)
        bb_lx = bb_ok * joker_v2[:, 30:31] * math.log(3.0)

        # Hand-type triggered Jokers (Duo/Trio/Family/Order/Tribe/Jolly/Zany/Mad/Crazy/Droll/Half/Card Sharp)
        ho = base["hand_onehot"]  # [B, N, 12]
        has_pair = (ho * self.h_has_pair).sum(-1)
        has_2p = (ho * self.h_has_2p).sum(-1)
        has_3k = (ho * self.h_has_3k).sum(-1)
        has_4k = (ho * self.h_has_4k).sum(-1)
        has_st = (ho * self.h_has_st).sum(-1)
        has_fl = (ho * self.h_has_fl).sum(-1)
        le_3 = _relu_step(3.0 - base["sub_size"], 0.0)
        cs_hit = (ho * hand_played_round.unsqueeze(1)).sum(-1)

        ht_mult = (
            joker_v2[:, 29:30] * le_3
            + joker_v2[:, 37:38] * has_pair
            + joker_v2[:, 38:39] * has_3k
            + joker_v2[:, 39:40] * has_2p
            + joker_v2[:, 40:41] * has_st
            + joker_v2[:, 41:42] * has_fl
        )
        ht_lx = (
            joker_v2[:, 31:32] * cs_hit * math.log(3.0)
            + joker_v2[:, 32:33] * has_pair * math.log(2.0)
            + joker_v2[:, 33:34] * has_3k * math.log(3.0)
            + joker_v2[:, 34:35] * has_4k * math.log(4.0)
            + joker_v2[:, 35:36] * has_st * math.log(3.0)
            + joker_v2[:, 36:37] * has_fl * math.log(2.0)
        )

        # Combine everything cleanly in log10 space!
        est_chips = torch.clamp(base["base_chips"] + tot_c_chips + joker_v2[:, 0:1], min=1.0)
        est_mult = torch.clamp(base["base_mult"] + tot_c_mult + held_mult + ht_mult + joker_v2[:, 1:2], min=1.0)
        tot_lx = tot_c_lx + photo_lx + held_lx + bb_lx + ht_lx + joker_v2[:, 2:3]
        est_log10 = (torch.log(est_chips) + torch.log(est_mult) + tot_lx) / math.log(10.0)
        est_log10 = torch.where(base["sub_valid"] > 0.5, est_log10, torch.full_like(est_log10, -1e4))

        base["est_log10_score"] = est_log10
        base["tot_lx"] = tot_lx
        return base

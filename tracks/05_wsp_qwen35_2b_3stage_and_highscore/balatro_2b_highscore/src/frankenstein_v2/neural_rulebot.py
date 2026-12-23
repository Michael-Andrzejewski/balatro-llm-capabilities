"""BalatroCerebellum-3M: Compact Neural Rulebot with Analytically Compiled Poker-Subset Circuit.

Combines:
  1. Zero-SGD `CompiledPokerSubsetLayer` (100.00% exact 637-subset poker hand & base score math)
  2. Permutation/Order-aware Joker & Hand Card Set-Transformers (`d=192`, 2 layers, 4 heads)
  3. Factored 637-Subset Play Scorer + 637-Subset Kept-Draw Discard Scorer
  4. Slot-Conditioned Shop, Voucher, Booster, Pack, Consumable, Blind-Select, Swap, and Card-Target Heads

Total size: ~2.6M parameters (<0.15% of Qwen3.5-2B) so `Qwen3.5-2B + BalatroCerebellum` stays
strictly <= 1.885B (<2.0B). Consumes EXCLUSIVELY human-visible `player_view(episode_key)` features.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.frankenstein_v2.compiled_poker_layer import CompiledPokerSubsetLayer, _relu_step
from src.frankenstein_v2.pv_featurizer import (
    KEY_VOCAB_SIZE,
    MAX_BOOST_SLOTS,
    MAX_CONS_SLOTS,
    MAX_HAND_SLOTS,
    MAX_JOKER_SLOTS,
    MAX_PACK_SLOTS,
    MAX_SHOP_SLOTS,
    MAX_VOUCH_SLOTS,
    N_ACT_BLIND,
    N_ACT_HAND,
    N_ACT_PACK,
    N_ACT_SHOP,
    NUM_SUBSETS,
)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over slot dim=1 where `mask: [B, S]` is 1."""
    m = mask.unsqueeze(-1)
    denom = m.sum(dim=1).clamp_min(1.0)
    return (x * m).sum(dim=1) / denom


class BalatroCerebellum(nn.Module):
    """~2.6M-parameter Neural Rulebot integrating exact compiled poker math with learned Balatro strategy."""

    def __init__(self, d_model: int = 192, d_ctx: int = 256, nhead: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ctx = int(d_ctx)

        # 0. Zero-SGD analytically compiled poker-subset layer
        self.poker_layer = CompiledPokerSubsetLayer(max_slots=MAX_HAND_SLOTS, max_pick=5)

        # 1. Shared item/key embedding (Jokers, Tarots, Planets, Spectrals, Vouchers, Boosters, Bosses, Tags)
        self.key_emb = nn.Embedding(KEY_VOCAB_SIZE, 64, padding_idx=0)

        # 2. Joker sequence encoder (order-aware via slot positional embedding!)
        self.jok_pos_emb = nn.Embedding(MAX_JOKER_SLOTS, 16)
        self.jok_in = nn.Sequential(
            nn.Linear(64 + 14 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        jok_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.jok_tf = nn.TransformerEncoder(jok_layer, num_layers=2, enable_nested_tensor=False)

        # 3. Hand card sequence encoder (order-aware via slot positional embedding!)
        self.card_pos_emb = nn.Embedding(MAX_HAND_SLOTS, 16)
        self.card_in = nn.Sequential(
            nn.Linear(13 + 4 + 20 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        card_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.card_tf = nn.TransformerEncoder(card_layer, num_layers=2, enable_nested_tensor=False)

        # 4. Unified Shop / Voucher / Booster / Consumable / Pack slot encoder
        self.area_emb = nn.Embedding(5, 16)  # 0=shop, 1=vouch, 2=boost, 3=cons, 4=pack
        self.item_in = nn.Sequential(
            nn.Linear(64 + 14 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # 5. Global context fusion -> ctx [B, d_ctx]
        # Inputs: gvec(80) + 3*64 global_ids + p_jok(d) + p_card(d) + p_shop(d) + p_cons(d) + p_pack(d)
        ctx_in_dim = 80 + 3 * 64 + 5 * d_model
        self.ctx_net = nn.Sequential(
            nn.Linear(ctx_in_dim, d_ctx * 2),
            nn.LayerNorm(d_ctx * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ctx * 2, d_ctx),
            nn.LayerNorm(d_ctx),
            nn.SiLU(),
        )

        # 6A. Factored 637-Subset PLAY Scorer
        # Sub-level compiled features (21 dims):
        #   hand_onehot(12), est_log10/10(1), score_gap/5(1), is_lethal(1), rel_to_best/5(1),
        #   sub_size/5(1), held_steel/5(1), held_king/5(1), add_log_x/4(1), base_mult_log/5(1)
        self.play_sub_proj = nn.Linear(21, d_model)
        self.play_played_card_proj = nn.Linear(d_model, d_model)
        self.play_held_card_proj = nn.Linear(d_model, d_model)
        self.play_ctx_proj = nn.Linear(d_ctx, d_model)
        self.play_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

        # 6B. Factored 637-Subset DISCARD Scorer
        # Discard-level compiled kept/discarded features (14 dims):
        #   disc_size/5, kept_size/10, kept_max_suit/5, kept_is_4flush, kept_is_5flush,
        #   kept_max_rank/4, kept_num_pairs/3, kept_is_3k, kept_kings/5, kept_steel/5,
        #   disc_kings/5, disc_steel/5, best_play_gap/5, best_play_lethal
        self.disc_sub_proj = nn.Linear(14, d_model)
        self.disc_card_proj = nn.Linear(d_model, d_model)
        self.disc_kept_proj = nn.Linear(d_model, d_model)
        self.disc_ctx_proj = nn.Linear(d_ctx, d_model)
        self.disc_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

        # 6C. Utility slot heads shared across phases
        def _slot_scorer() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d_model + d_ctx, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, 1),
            )

        def _pair_scorer() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(2 * d_model + d_ctx, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, 1),
            )

        # selecting_hand utility heads
        self.hand_use_cons_head = _slot_scorer()
        self.hand_sell_jok_head = _slot_scorer()
        self.hand_swap_jok_head = _pair_scorer()
        self.hand_swap_card_head = _pair_scorer()

        # shop heads
        self.shop_buy_head = _slot_scorer()
        self.shop_buy_use_head = _slot_scorer()
        self.shop_boost_head = _slot_scorer()
        self.shop_vouch_head = _slot_scorer()
        self.shop_sell_jok_head = _slot_scorer()
        self.shop_sell_cons_head = _slot_scorer()
        self.shop_use_cons_head = _slot_scorer()
        self.shop_swap_jok_head = _pair_scorer()
        self.shop_global_head = nn.Sequential(
            nn.Linear(d_ctx, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, 2),  # [reroll, next_round]
        )

        # pack_opening heads
        self.pack_pick_head = _slot_scorer()
        self.pack_skip_head = nn.Sequential(
            nn.Linear(d_ctx, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

        # blind_select heads
        self.blind_global_head = nn.Sequential(
            nn.Linear(d_ctx, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),  # [select_blind, skip_blind, reroll_boss]
        )
        self.blind_sell_jok_head = _slot_scorer()
        self.blind_use_cons_head = _slot_scorer()
        self.blind_sell_cons0_head = _slot_scorer()

        # Shared 10-slot hand-card target head (for targeted Tarots/Spectrals in packs & consumables!)
        self.target_head = nn.Sequential(
            nn.Linear(d_model + d_ctx + 64, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def _encode_items(self, ids: torch.Tensor, feats: torch.Tensor, area_idx: int) -> torch.Tensor:
        B, S = ids.shape
        e_key = self.key_emb(ids)  # [B, S, 64]
        e_area = self.area_emb(torch.full((B, S), area_idx, dtype=torch.long, device=ids.device))
        return self.item_in(torch.cat([e_key, feats, e_area], dim=-1))

    def encode_state(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        B = batch["gvec"].shape[0]
        dev = batch["gvec"].device

        # Jokers
        j_pos = self.jok_pos_emb(torch.arange(MAX_JOKER_SLOTS, device=dev).unsqueeze(0).expand(B, -1))
        j_valid = batch["jok_feats"][:, :, 0]  # [B, 12]
        h_jok = self.jok_in(torch.cat([self.key_emb(batch["jok_ids"]), batch["jok_feats"], j_pos], dim=-1))
        h_jok = self.jok_tf(h_jok)
        p_jok = _masked_mean(h_jok, j_valid)

        # Hand cards
        c_pos = self.card_pos_emb(torch.arange(MAX_HAND_SLOTS, device=dev).unsqueeze(0).expand(B, -1))
        c_valid = batch["card_valid"]  # [B, 10]
        c_in = torch.cat([batch["card_rank"], batch["card_suit"], batch["card_extra_feats"], c_pos], dim=-1)
        h_card = self.card_in(c_in)
        h_card = self.card_tf(h_card)
        p_card = _masked_mean(h_card, c_valid)

        # Shop / Voucher / Booster / Consumable / Pack
        h_shop = self._encode_items(batch["shop_ids"], batch["shop_feats"], 0)
        h_vouch = self._encode_items(batch["vouch_ids"], batch["vouch_feats"], 1)
        h_boost = self._encode_items(batch["boost_ids"], batch["boost_feats"], 2)
        h_cons = self._encode_items(batch["cons_ids"], batch["cons_feats"], 3)
        h_pack = self._encode_items(batch["pack_ids"], batch["pack_feats"], 4)

        p_shop = _masked_mean(h_shop, batch["shop_feats"][:, :, 0])
        p_cons = _masked_mean(h_cons, batch["cons_feats"][:, :, 0])
        p_pack = _masked_mean(h_pack, batch["pack_feats"][:, :, 0])

        g_ids_emb = self.key_emb(batch["global_ids"]).reshape(B, -1)  # [B, 192]
        ctx = self.ctx_net(torch.cat([batch["gvec"], g_ids_emb, p_jok, p_card, p_shop, p_cons, p_pack], dim=-1))

        return {
            "ctx": ctx,
            "h_jok": h_jok,
            "h_card": h_card,
            "h_shop": h_shop,
            "h_vouch": h_vouch,
            "h_boost": h_boost,
            "h_cons": h_cons,
            "h_pack": h_pack,
        }

    def forward_hand(self, batch: dict[str, torch.Tensor], enc: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute `[B, 1310]` action logits for `selecting_hand` using `CompiledPokerSubsetLayer`."""
        ctx = enc["ctx"]
        h_card = enc["h_card"]
        h_jok = enc["h_jok"]
        h_cons = enc["h_cons"]
        B = ctx.shape[0]
        W_sub = self.poker_layer.W_sub  # [637, 10]

        # 1. Exact compiled poker math across all 637 subsets!
        pk = self.poker_layer(
            card_rank=batch["card_rank"],
            card_suit=batch["card_suit"],
            card_valid=batch["card_valid"],
            card_is_stone=batch["card_is_stone"],
            card_is_wild=batch["card_is_wild"],
            card_is_debuffed=batch["card_is_debuffed"],
            card_chips=batch["card_chips"],
            card_mult=batch["card_mult"],
            card_log_xmult=batch["card_log_xmult"],
            card_retriggers=batch["card_retriggers"],
            card_held_steel=batch["card_held_steel"],
            card_held_king=batch["card_held_king"],
            hand_level_chips=batch["hand_level_chips"],
            hand_level_mult=batch["hand_level_mult"],
            rule_flags=batch["rule_flags"],
            joker_scalars=batch["joker_scalars"],
        )

        est = pk["est_log10_score"]  # [B, 637]
        best_est = est.max(dim=-1, keepdim=True).values.clamp(min=-20.0)
        log_rem = batch["log_rem"].unsqueeze(-1)  # [B, 1]
        score_gap = (est - log_rem).clamp(-20.0, 20.0)
        is_lethal = torch.sigmoid(8.0 * score_gap)
        rel_best = (est - best_est).clamp(-20.0, 0.0)
        sub_size = pk["sub_size"].clamp_min(1.0)
        held_size = (batch["card_valid"].sum(dim=-1, keepdim=True) - pk["sub_size"]).clamp_min(1.0)

        play_sub_feats = torch.cat(
            [
                pk["hand_onehot"],                                         # 12
                est.clamp(-20.0, 310.0).unsqueeze(-1) / 10.0,              # 1
                score_gap.unsqueeze(-1) / 5.0,                             # 1
                is_lethal.unsqueeze(-1),                                   # 1
                rel_best.unsqueeze(-1) / 5.0,                              # 1
                (pk["sub_size"] / 5.0).unsqueeze(-1),                      # 1
                (pk["held_steel_cnt"] / 5.0).unsqueeze(-1),                # 1
                (pk["held_king_cnt"] / 5.0).unsqueeze(-1),                 # 1
                (pk["add_log_x"] / 4.0).unsqueeze(-1),                     # 1
                (torch.log1p(pk["base_mult"].clamp_min(0.0)) / 5.0).unsqueeze(-1),  # 1
            ],
            dim=-1,
        )  # [B, 637, 21]

        # Factored card pooling: project h_card [B, 10, d] BEFORE expanding to 637!
        c_valid_m = batch["card_valid"].unsqueeze(-1)  # [B, 10, 1]
        hc_play_p = self.play_played_card_proj(h_card) * c_valid_m  # [B, 10, d]
        hc_held_p = self.play_held_card_proj(h_card) * c_valid_m    # [B, 10, d]
        tot_held_p = hc_held_p.sum(dim=1, keepdim=True)             # [B, 1, d]

        play_pool = torch.einsum("ns,bsd->bnd", W_sub, hc_play_p) / sub_size.unsqueeze(-1)
        held_pool = (tot_held_p - torch.einsum("ns,bsd->bnd", W_sub, hc_held_p)) / held_size.unsqueeze(-1)
        play_h = self.play_sub_proj(play_sub_feats) + play_pool + held_pool + self.play_ctx_proj(ctx).unsqueeze(1)
        play_logits = self.play_head(play_h).squeeze(-1)  # [B, 637]

        # 2. Factored 637-Subset DISCARD Scorer (with exact kept-hand draw stats!)
        non_stone = (1.0 - batch["card_is_stone"]).unsqueeze(-1)
        R_eff = batch["card_rank"] * non_stone
        wild_eff = (batch["card_is_wild"] * (1.0 - batch["card_is_debuffed"]) * (1.0 - batch["card_is_stone"])).unsqueeze(-1)
        S_eff = torch.clamp(batch["card_suit"] * non_stone + wild_eff, 0.0, 1.0)

        tot_R = R_eff.sum(dim=1, keepdim=True)  # [B, 1, 13]
        tot_S = S_eff.sum(dim=1, keepdim=True)  # [B, 1, 4]
        kept_R = (tot_R - torch.einsum("ns,bsr->bnr", W_sub, R_eff)).clamp_min(0.0)
        kept_S = (tot_S - torch.einsum("ns,bsu->bnu", W_sub, S_eff)).clamp_min(0.0)

        kept_max_suit = kept_S.max(dim=-1).values
        kept_is_4flush = _relu_step(kept_max_suit, 4.0)
        kept_is_5flush = _relu_step(kept_max_suit, 5.0)
        kept_max_rank = kept_R.max(dim=-1).values
        kept_num_pairs = _relu_step(kept_R, 2.0).sum(dim=-1)
        kept_is_3k = _relu_step(kept_max_rank, 3.0)

        disc_kings = torch.matmul(batch["card_held_king"], W_sub.T)
        disc_steel = torch.matmul(batch["card_held_steel"], W_sub.T)
        best_gap = (best_est - log_rem).clamp(-20.0, 20.0).expand(B, NUM_SUBSETS)
        best_lethal = torch.sigmoid(8.0 * best_gap)

        disc_sub_feats = torch.stack(
            [
                pk["sub_size"] / 5.0,
                held_size / 10.0,
                kept_max_suit / 5.0,
                kept_is_4flush,
                kept_is_5flush,
                kept_max_rank / 4.0,
                kept_num_pairs / 3.0,
                kept_is_3k,
                pk["held_king_cnt"] / 5.0,
                pk["held_steel_cnt"] / 5.0,
                disc_kings / 5.0,
                disc_steel / 5.0,
                best_gap / 5.0,
                best_lethal,
            ],
            dim=-1,
        )  # [B, 637, 14]

        hc_disc_p = self.disc_card_proj(h_card) * c_valid_m
        hc_kept_p = self.disc_kept_proj(h_card) * c_valid_m
        tot_kept_p = hc_kept_p.sum(dim=1, keepdim=True)
        disc_pool = torch.einsum("ns,bsd->bnd", W_sub, hc_disc_p) / sub_size.unsqueeze(-1)
        kept_pool = (tot_kept_p - torch.einsum("ns,bsd->bnd", W_sub, hc_kept_p)) / held_size.unsqueeze(-1)
        disc_h = self.disc_sub_proj(disc_sub_feats) + disc_pool + kept_pool + self.disc_ctx_proj(ctx).unsqueeze(1)
        disc_logits = self.disc_head(disc_h).squeeze(-1)  # [B, 637]

        # 3. Utility heads in selecting_hand (4 + 12 + 11 + 9 = 36)
        ctx_c = ctx.unsqueeze(1).expand(B, MAX_CONS_SLOTS, -1)
        use_cons_l = self.hand_use_cons_head(torch.cat([h_cons, ctx_c], dim=-1)).squeeze(-1)  # [B, 4]

        ctx_j = ctx.unsqueeze(1).expand(B, MAX_JOKER_SLOTS, -1)
        sell_jok_l = self.hand_sell_jok_head(torch.cat([h_jok, ctx_j], dim=-1)).squeeze(-1)  # [B, 12]

        # SwapJokersLeft(1..11): pair (h_jok[i], h_jok[i-1])
        ctx_sj = ctx.unsqueeze(1).expand(B, MAX_JOKER_SLOTS - 1, -1)
        swap_jok_l = self.hand_swap_jok_head(torch.cat([h_jok[:, 1:], h_jok[:, :-1], ctx_sj], dim=-1)).squeeze(-1)  # [B, 11]

        # SwapHandLeft(1..9): pair (h_card[i], h_card[i-1])
        ctx_sc = ctx.unsqueeze(1).expand(B, MAX_HAND_SLOTS - 1, -1)
        swap_card_l = self.hand_swap_card_head(torch.cat([h_card[:, 1:], h_card[:, :-1], ctx_sc], dim=-1)).squeeze(-1)  # [B, 9]

        return torch.cat([play_logits, disc_logits, use_cons_l, sell_jok_l, swap_jok_l, swap_card_l], dim=-1)

    def forward_shop(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute `[B, 44]` action logits for `shop`."""
        ctx = enc["ctx"]
        B = ctx.shape[0]
        h_shop, h_vouch, h_boost, h_jok, h_cons = (
            enc["h_shop"], enc["h_vouch"], enc["h_boost"], enc["h_jok"], enc["h_cons"],
        )
        buy_l = self.shop_buy_head(torch.cat([h_shop, ctx.unsqueeze(1).expand(B, MAX_SHOP_SLOTS, -1)], dim=-1)).squeeze(-1)
        buy_u_l = self.shop_buy_use_head(torch.cat([h_shop, ctx.unsqueeze(1).expand(B, MAX_SHOP_SLOTS, -1)], dim=-1)).squeeze(-1)
        boost_l = self.shop_boost_head(torch.cat([h_boost, ctx.unsqueeze(1).expand(B, MAX_BOOST_SLOTS, -1)], dim=-1)).squeeze(-1)
        vouch_l = self.shop_vouch_head(torch.cat([h_vouch, ctx.unsqueeze(1).expand(B, MAX_VOUCH_SLOTS, -1)], dim=-1)).squeeze(-1)
        sell_j_l = self.shop_sell_jok_head(torch.cat([h_jok, ctx.unsqueeze(1).expand(B, MAX_JOKER_SLOTS, -1)], dim=-1)).squeeze(-1)
        sell_c_l = self.shop_sell_cons_head(torch.cat([h_cons, ctx.unsqueeze(1).expand(B, MAX_CONS_SLOTS, -1)], dim=-1)).squeeze(-1)
        use_c_l = self.shop_use_cons_head(torch.cat([h_cons, ctx.unsqueeze(1).expand(B, MAX_CONS_SLOTS, -1)], dim=-1)).squeeze(-1)
        swap_j_l = self.shop_swap_jok_head(
            torch.cat([h_jok[:, 1:7], h_jok[:, 0:6], ctx.unsqueeze(1).expand(B, 6, -1)], dim=-1)
        ).squeeze(-1)
        glob_l = self.shop_global_head(ctx)  # [B, 2]
        return torch.cat([buy_l, buy_u_l, boost_l, vouch_l, sell_j_l, sell_c_l, use_c_l, swap_j_l, glob_l], dim=-1)

    def forward_pack(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute `[B, 6]` action logits for `pack_opening`."""
        ctx = enc["ctx"]
        B = ctx.shape[0]
        h_pack = enc["h_pack"]
        pick_l = self.pack_pick_head(torch.cat([h_pack, ctx.unsqueeze(1).expand(B, MAX_PACK_SLOTS, -1)], dim=-1)).squeeze(-1)
        skip_l = self.pack_skip_head(ctx)  # [B, 1]
        return torch.cat([pick_l, skip_l], dim=-1)

    def forward_blind(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute `[B, 20]` action logits for `blind_select`."""
        ctx = enc["ctx"]
        B = ctx.shape[0]
        h_jok, h_cons = enc["h_jok"], enc["h_cons"]
        glob_l = self.blind_global_head(ctx)  # [B, 3]
        sell_j_l = self.blind_sell_jok_head(torch.cat([h_jok, ctx.unsqueeze(1).expand(B, MAX_JOKER_SLOTS, -1)], dim=-1)).squeeze(-1)
        use_c_l = self.blind_use_cons_head(torch.cat([h_cons, ctx.unsqueeze(1).expand(B, MAX_CONS_SLOTS, -1)], dim=-1)).squeeze(-1)
        sell_c0_l = self.blind_sell_cons0_head(torch.cat([h_cons[:, 0], ctx], dim=-1))  # [B, 1]
        return torch.cat([glob_l, sell_j_l, use_c_l, sell_c0_l], dim=-1)

    def forward_targets(self, enc: dict[str, torch.Tensor], item_key_id: torch.Tensor) -> torch.Tensor:
        """Compute `[B, 10]` per-hand-card target selection logits conditioned on the used Tarot/Spectral key."""
        ctx = enc["ctx"]
        h_card = enc["h_card"]
        B = ctx.shape[0]
        e_item = self.key_emb(item_key_id).unsqueeze(1).expand(B, MAX_HAND_SLOTS, -1)  # [B, 10, 64]
        ctx_e = ctx.unsqueeze(1).expand(B, MAX_HAND_SLOTS, -1)
        return self.target_head(torch.cat([h_card, ctx_e, e_item], dim=-1)).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

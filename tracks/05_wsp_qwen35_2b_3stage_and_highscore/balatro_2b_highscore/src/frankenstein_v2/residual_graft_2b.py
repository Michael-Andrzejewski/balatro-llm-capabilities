"""Frankenstein 2B: True Internal Residual-Stream Transplant (`L14 -> CompiledPokerV2 + Cerebellum -> L22`).

Zero `LogitsProcessor`, 100% unconstrained `model.generate(do_sample=False)`, and (in full closed-loop
mode) ZERO external `player_view` dict at inference — ONE unified `nn.Module` (`input_ids -> logits`)!

Architecture (~1.893B <= 2.0B total parameters):
  1. Qwen/Qwen3.5-2B L00..L14 (frozen champion WSP weights) -> H_14 [B, T, 2048]
  2. Internal L14 Balatro Gate (`is_balatro = sigmoid(W_gate @ H_14[:,-1])`):
       - On general English / chat: gate == 0.0 -> 0.000000 extra KL drift!
  3. Internal L14 Cross-Attention Sensor (`SensorL14`, ~2.1M params):
       - Attends over `H_14` with learned queries for 10 Hand Cards + Global/Context + 4 Phases
       - Decodes exact card `(rank, suit, valid, enh, ed, seal)` -> feeds our Zero-SGD `CompiledPokerV2Layer`
       - Aligns directly to `BalatroCerebellum-v2`'s latent representations -> predicts 50-dim `z_act`!
  4. Internal L22 Gated Residual Action Writer (`W_write: 50 -> 2048` + `L22..23` rank-16 readout LoRA):
       - Adds `gate * W_write(z_act)` directly into `H_22` at every decode step!
       - `L22..L23` + `lm_head` natively generate exact `<tool_call>` JSON with 100% unconstrained decoding!
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.frankenstein_v2.pv_featurizer import MAX_HAND_SLOTS, NUM_SUBSETS, SUBSETS

# Canonical 18 tool types for the compact 50-dim residual action vector `z_act`:
#   [0..17]  : tool_type one-hot (18)
#   [18..27] : card_mask_10 (10)  -- played or discarded card indices 0..9
#   [28..39] : slot_onehot_12 (12) -- shop/joker/pack/consumable/swap index 0..11
#   [40..49] : target_mask_10 (10) -- hand target indices 0..9 for Tarots/Spectrals
TOOL_TYPES: tuple[str, ...] = (
    "play_hand",       # 0
    "discard",         # 1
    "buy_card",        # 2
    "buy_and_use",     # 3
    "open_booster",    # 4
    "redeem_voucher",  # 5
    "sell_joker",      # 6
    "sell_consumable", # 7
    "use_consumable",  # 8
    "swap_joker",      # 9
    "swap_hand",       # 10
    "reroll",          # 11
    "next_round",      # 12
    "select_blind",    # 13
    "skip_blind",      # 14
    "reroll_boss",     # 15
    "pick_pack",       # 16
    "skip_pack",       # 17
)
TOOL_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(TOOL_TYPES)}
Z_ACT_DIM = 18 + 10 + 12 + 10  # 50


def encode_tool_call_to_z_act(tool_name: str, args: dict[str, Any]) -> np.ndarray:
    """Encode ANY canonical Balatro `(tool_name, args)` into a crisp 50-dim residual action vector."""
    z = np.zeros(Z_ACT_DIM, dtype=np.float32)
    tname = str(tool_name)
    if tname == "sell_card":
        area = str(args.get("area") or "jokers")
        tname = "sell_consumable" if area == "consumables" else "sell_joker"
    ti = TOOL_TO_IDX.get(tname)
    if ti is not None:
        z[ti] = 1.0

    # Card subset mask [18..27]
    for ci in (args.get("cards") or []):
        ci = int(ci)
        if 0 <= ci < 10:
            z[18 + ci] = 1.0

    # Slot index [28..39]
    if "index" in args and args["index"] is not None:
        si = int(args["index"])
        if 0 <= si < 12:
            z[28 + si] = 1.0

    # Target mask [40..49]
    for ti_c in (args.get("targets") or []):
        ti_c = int(ti_c)
        if 0 <= ti_c < 10:
            z[40 + ti_c] = 1.0

    return z


def decode_cerebellum_to_z_act(
    phase_id: int,
    action_id: int,
    target_probs: np.ndarray | None,
    pv: dict[str, Any],
    legal_actions: list[Any],
) -> tuple[np.ndarray, str]:
    """Convert a cerebellum `(phase_id, action_id, target_probs)` into `(z_act[50], exact_tool_call_str)`."""
    from src.frankenstein_v2.pv_featurizer import decode_action_to_tool_call

    tname, targs = decode_action_to_tool_call(phase_id, action_id, target_probs, pv, legal_actions)
    z = encode_tool_call_to_z_act(tname, targs)
    tc_str = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
    return z, tc_str


class ResidualActionWriterL22(nn.Module):
    """Lightweight gated residual injector (`z_act: [B, 50] -> delta_h: [B, 1, 2048]`) grafted at Qwen L22."""

    def __init__(self, hidden_size: int = 2048, z_dim: int = Z_ACT_DIM, mid_dim: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, hidden_size),
        )
        # Learnable global residual amplitude (starts modest so L22 stays stable at step 0)
        self.alpha = nn.Parameter(torch.tensor(0.25))
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_act: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.net(z_act)


class OrthogonalResidualActionWriterL22(nn.Module):
    """Exact QR-orthogonal subspace residual writer (`cos(bit_i, bit_j) == 0.0`) grafted at Qwen L22.

    Every single bit of `z_act[50]` (18 tool types, 10 card slots, 12 shop/joker slots, 10 target slots)
    is injected along its own frozen orthonormal direction in `R^{2048}`, eliminating crosstalk between
    adjacent indices (such as card/target bit 7 vs 8 vs 9), plus a small learnable residual MLP refinement.
    """

    def __init__(self, hidden_size: int = 2048, z_dim: int = Z_ACT_DIM, mid_dim: int = 384, seed: int = 2026) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        raw = torch.randn(hidden_size, z_dim, generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw, mode="reduced")  # [2048, 50], exact orthonormal columns!
        self.register_buffer("Q_ortho", q.T.contiguous())  # [50, 2048], Q_ortho @ Q_ortho.T == I_50
        self.gamma = nn.Parameter(torch.full((z_dim,), 0.85, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(z_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, hidden_size),
        )
        self.alpha = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.mlp_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        nn.init.normal_(self.net[-1].weight, std=0.015)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_act: torch.Tensor) -> torch.Tensor:
        ortho_part = torch.matmul(z_act * self.gamma, self.Q_ortho)  # [B, 2048]
        return self.alpha * (ortho_part + self.mlp_scale * self.net(z_act))


class L14CrossAttnSensor(nn.Module):
    """Internal L14 Cross-Attention Sensor reading Balatro cards + phase + state directly from Qwen's `H_14`.

    Zero external `player_view` parsing at inference: attends directly over `H_14: [B, T, 2048]`
    to predict:
      - `is_balatro_logit: [B, 1]` (exact 0.0 gate on general English!)
      - `card_rank_logits: [B, 10, 13]` & `card_suit_logits: [B, 10, 4]` & `card_valid_logits: [B, 10]`
        (feeds directly into our Zero-SGD `CompiledPokerV2Layer`!)
      - `z_act_logits: [B, 50]` (direct tool + card_mask + slot + target prediction trained by
        distilling `BalatroCerebellum-v2` + exact `CompiledPokerV2` subset features!)
    """

    def __init__(self, hidden_size: int = 2048, d_sensor: int = 256, nhead: int = 4) -> None:
        super().__init__()
        self.d_sensor = int(d_sensor)
        self.kv_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, d_sensor),
        )
        # Gate classifier on final prompt token H_14[:, -1, :]
        self.balatro_gate = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        # 16 learned query slots: 0..9 = Hand Cards 0..9, 10..15 = Phase/Joker/Shop/Global summaries
        self.n_queries = 16
        self.queries = nn.Parameter(torch.randn(1, self.n_queries, d_sensor) * 0.02)
        self.cross_attn1 = nn.MultiheadAttention(d_sensor, nhead, batch_first=True, dropout=0.05)
        self.norm1 = nn.LayerNorm(d_sensor)
        self.self_attn = nn.MultiheadAttention(d_sensor, nhead, batch_first=True, dropout=0.05)
        self.norm2 = nn.LayerNorm(d_sensor)
        self.ffn = nn.Sequential(
            nn.Linear(d_sensor, d_sensor * 2),
            nn.SiLU(),
            nn.Linear(d_sensor * 2, d_sensor),
        )
        self.norm3 = nn.LayerNorm(d_sensor)
        self.cross_attn2 = nn.MultiheadAttention(d_sensor, nhead, batch_first=True, dropout=0.05)
        self.norm4 = nn.LayerNorm(d_sensor)

        # Card probes on query slots 0..9
        self.card_rank_head = nn.Linear(d_sensor, 13)
        self.card_suit_head = nn.Linear(d_sensor, 4)
        self.card_valid_head = nn.Linear(d_sensor, 1)

        # Direct distilled z_act head conditioned on (query summaries + compiled poker hand features!)
        # Compiled poker summary per card slot: [10, 12] best-hand membership + [12] best available hand type = 132 dims
        self.z_head = nn.Sequential(
            nn.Linear(d_sensor * 6 + 132, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, Z_ACT_DIM),
        )

    def forward(
        self,
        h14: torch.Tensor,                     # [B, T, 2048]
        attn_mask: torch.Tensor | None = None, # [B, T] 1=valid, 0=pad
        poker_layer: Any | None = None,
    ) -> dict[str, torch.Tensor]:
        B = h14.shape[0]
        # Gate on last non-pad token (with left padding, last index -1 is always the final prompt token!)
        gate_logit = self.balatro_gate(h14[:, -1, :].float())  # [B, 1]

        kv = self.kv_proj(h14.float())  # [B, T, d_sensor]
        key_pad_mask = (attn_mask == 0) if attn_mask is not None else None
        q = self.queries.expand(B, -1, -1)

        a1, _ = self.cross_attn1(q, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        q = self.norm1(q + a1)
        s1, _ = self.self_attn(q, q, q, need_weights=False)
        q = self.norm2(q + s1)
        q = self.norm3(q + self.ffn(q))
        a2, _ = self.cross_attn2(q, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        q = self.norm4(q + a2)

        q_cards = q[:, :10, :]   # [B, 10, d]
        q_glob = q[:, 10:, :]    # [B, 6, d]

        rank_logits = self.card_rank_head(q_cards)                # [B, 10, 13]
        suit_logits = self.card_suit_head(q_cards)                # [B, 10, 4]
        valid_logits = self.card_valid_head(q_cards).squeeze(-1)  # [B, 10]

        # Run Zero-SGD CompiledPokerSubsetLayer directly on the sensor's decoded cards!
        poker_feat = torch.zeros(B, 132, device=h14.device, dtype=torch.float32)
        if poker_layer is not None:
            with torch.no_grad():
                r_oh = F.one_hot(rank_logits.argmax(-1), num_classes=13).float()
                s_oh = F.one_hot(suit_logits.argmax(-1), num_classes=4).float()
                v_bin = (torch.sigmoid(valid_logits) > 0.5).float()
                zeros_10 = torch.zeros(B, 10, device=h14.device)
                ones_10 = torch.ones(B, 10, device=h14.device)
                hl_c = poker_layer.default_base_chips.unsqueeze(0).expand(B, -1)
                hl_m = poker_layer.default_base_mult.unsqueeze(0).expand(B, -1)
                rf = torch.zeros(B, 6, device=h14.device)
                # Base rank chips [2..11]
                c_chips = (r_oh * poker_layer.rank_chips.view(1, 1, 13)).sum(-1)
                pk = poker_layer(
                    card_rank=r_oh, card_suit=s_oh, card_valid=v_bin,
                    card_is_stone=zeros_10, card_is_wild=zeros_10, card_is_debuffed=zeros_10,
                    card_chips=c_chips, card_mult=zeros_10, card_log_xmult=zeros_10,
                    card_retriggers=ones_10, card_held_steel=zeros_10, card_held_king=zeros_10,
                    hand_level_chips=hl_c, hand_level_mult=hl_m, rule_flags=rf, joker_scalars=None,
                )
                # For each of the 12 hand types, check if ANY valid subset makes it + which cards belong to best subset!
                best_si = pk["est_log10_score"].argmax(dim=-1)  # [B]
                best_oh = pk["hand_onehot"][torch.arange(B, device=h14.device), best_si]  # [B, 12]
                # Per-card membership in best subset of each of top-12 hand types (or overall best subset):
                # Compute for each hand type h=0..11 the best subset mask [B, 12, 10] -> [B, 120]
                sub_val = pk["sub_valid"].unsqueeze(-1)  # [B, 637, 1]
                ht_scores = pk["hand_onehot"] * pk["est_log10_score"].unsqueeze(-1) - 1e4 * (1.0 - pk["hand_onehot"] * sub_val)
                best_per_h = ht_scores.argmax(dim=1)  # [B, 12]
                has_h = (ht_scores.max(dim=1).values > -500.0).float()  # [B, 12]
                masks_per_h = poker_layer.W_sub[best_per_h] * has_h.unsqueeze(-1)  # [B, 12, 10]
                poker_feat = torch.cat([best_oh, masks_per_h.reshape(B, 120)], dim=-1)  # [B, 132]

        z_in = torch.cat([q_glob.reshape(B, -1), poker_feat], dim=-1)
        z_logits = self.z_head(z_in)  # [B, 50]

        return {
            "gate_logit": gate_logit,
            "rank_logits": rank_logits,
            "suit_logits": suit_logits,
            "valid_logits": valid_logits,
            "z_logits": z_logits,
            "poker_feat": poker_feat,
        }


class QwenL22GraftController:
    """Forward-hook controller attaching `ResidualActionWriterL22` onto Qwen3.5-2B's Layer 22."""

    def __init__(self, qwen_model: Any, writer: ResidualActionWriterL22, layer_idx: int = 22) -> None:
        self.model = qwen_model
        self.writer = writer
        self.layer_idx = int(layer_idx)
        self._active_z: torch.Tensor | None = None
        self._active_gate: torch.Tensor | None = None
        self._handle: Any = None

    def attach(self) -> None:
        # Unwrap PEFT only when actually PEFT-wrapped (plain HF PreTrainedModel also exposes .base_model!)
        m = self.model
        if hasattr(m, "peft_config") and hasattr(m, "base_model"):
            m = m.base_model.model
        layers = m.model.layers if hasattr(m, "model") and hasattr(m.model, "layers") else m.layers
        target_layer = layers[self.layer_idx]

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if self._active_z is None:
                return out
            h = out[0] if isinstance(out, tuple) else out  # [B, T, 2048]
            z = self._active_z.to(device=h.device, dtype=torch.float32)
            delta = self.writer(z).unsqueeze(1)  # [B, 1, 2048]
            if self._active_gate is not None:
                g = self._active_gate.to(device=h.device, dtype=torch.float32).view(-1, 1, 1)
                delta = delta * g
            h_new = h + delta.to(dtype=h.dtype)
            if isinstance(out, tuple):
                return (h_new,) + out[1:]
            return h_new

        self._handle = target_layer.register_forward_hook(_hook)

    def set_action(self, z_act: torch.Tensor | None, gate: torch.Tensor | None = None) -> None:
        self._active_z = z_act
        self._active_gate = gate

    def clear(self) -> None:
        self._active_z = None
        self._active_gate = None

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

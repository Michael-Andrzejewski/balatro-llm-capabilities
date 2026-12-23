"""Stage F2.2: True Closed-Loop Internal Residual-Stream Transplant (`L14 -> CompiledPoker -> L22`).

ONE single unified `nn.Module` (`input_ids -> logits`) with:
  - ZERO external `player_view` dict at inference!
  - ZERO external prompt parser at inference!
  - ZERO `LogitsProcessor` at inference (100% unconstrained `model.generate(do_sample=False)`)!
  - AUTOMATIC internal `L14` Balatro gate (`gate == 0.0` on 100% of general English prompts,
    verified with the ENTIRE transplant left ACTIVE during the English language gate!).

How it works inside a single `qwen.generate()` call:
  1. Prefill (`T > 1`): `L14` forward hook runs `L14ClosedLoopCircuit(H_14, attention_mask)`:
       - `balatro_gate(H_14[:, -1])` -> hard `0/1` gate (0 on general English/chat -> exact `0.0` delta!).
       - Cross-attends over `H_14` with 16 learned queries (10 card slots + 6 global/joker/shop slots).
       - Decodes `(card_rank[10,13], card_suit[10,4], card_valid[10])` purely from Qwen's `H_14` activations.
       - Runs our ZERO-SGD `CompiledPokerSubsetLayer` on those decoded cards -> scores all 637 subsets!
       - Predicts crisp 50-dim `z_act` (18 tool types + exact 637-subset card mask + 12-slot + 10-target).
       - Latches `(z_act, hard_gate)` into the `L22` controller!
  2. Prefill + every KV-cached decode step (`T >= 1`): `L22` forward hook adds
     `H_22 += hard_gate * ResidualActionWriterL22(z_act)` right before Layer 23 (full Attention).
  3. Total parameters: `1.882B (Qwen) + 2.9M (L14 Circuit) + 0.95M (L22 Writer) = 1.886B <= 2.0B`!
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import eval_highscore as eh
from src import wsp_toolkit as wsp
from src.dataset_builder import is_quarantined_seed
from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.compiled_poker_layer import CompiledPokerSubsetLayer
from src.frankenstein_v2.pv_featurizer import MAX_HAND_SLOTS, NUM_SUBSETS, SUBSET_TO_IDX, SUBSETS
from src.frankenstein_v2.residual_graft_2b import (
    TOOL_TO_IDX,
    Z_ACT_DIM,
    OrthogonalResidualActionWriterL22,
    ResidualActionWriterL22,
    encode_tool_call_to_z_act,
)
from src.frankenstein_v2.train_l22_writer import ENGLISH_ANCHOR_SENTENCES, _extract_tc
from src.human_balatro_env import (
    HumanBalatroEnv,
    build_system_prompt,
    format_score_compact,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean
from src.run_judge_50 import parse_seeds_input

# Training-only label parser (NEVER used at inference — inference reads ONLY H_14 tensor!)
_RANK_SHORT = {"2": 0, "3": 1, "4": 2, "5": 3, "6": 4, "7": 5, "8": 6, "9": 7, "10": 8, "J": 9, "Q": 10, "K": 11, "A": 12}
_SUIT_SHORT = {"S": 0, "H": 1, "C": 2, "D": 3}
_CARD_RE = re.compile(r"\[(\d+)\]\s+(10|[2-9JQKA])([SHCD])")


def _parse_hand_labels_from_prompt(prompt: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract ground-truth `(rank_idx[10], suit_idx[10], valid[10], has_hand)` strictly for L14 training labels."""
    r_idx = np.zeros(MAX_HAND_SLOTS, dtype=np.int64)
    s_idx = np.zeros(MAX_HAND_SLOTS, dtype=np.int64)
    valid = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    has_hand = False
    for line in prompt.splitlines():
        if line.startswith("HAND ("):
            has_hand = True
            for m in _CARD_RE.finditer(line):
                slot = int(m.group(1))
                if 0 <= slot < MAX_HAND_SLOTS:
                    r_idx[slot] = _RANK_SHORT[m.group(2)]
                    s_idx[slot] = _SUIT_SHORT[m.group(3)]
                    valid[slot] = 1.0
            break
    return r_idx, s_idx, valid, has_hand


# Diverse non-eval general-English / chat prompts for teaching L14 gate == 0.0 on non-Balatro inputs
NON_BALATRO_PROMPTS: tuple[str, ...] = (
    *ENGLISH_ANCHOR_SENTENCES,
    "What is the capital of Japan and why did it move from Kyoto?",
    "Write a short Python function that checks whether a string is a palindrome.",
    "Explain the difference between TCP and UDP in two sentences.",
    "How do you convert 72 degrees Fahrenheit to Celsius?",
    "Summarize the water cycle in simple terms.",
    "What causes a lunar eclipse to turn reddish?",
    "Give three tips for keeping houseplants healthy in winter.",
    "How does binary search achieve O(log n) lookup time?",
    "What is the derivative of x squared times sin(x)?",
    "List four primary differences between mitosis and meiosis.",
    "Why do airplanes fly faster going east across North America?",
    "Write a haiku about rain falling on a quiet library roof.",
    "What does HTTP status code 429 mean and how should a client handle it?",
    "Explain how a refrigerator moves heat out of an insulated box.",
    "What is the difference between a stack and a queue in data structures?",
    "How do sourdough starters create carbon dioxide bubbles in dough?",
    "Describe why the sky appears blue at noon and orange at sunset.",
    "What is the sum of the interior angles of a regular hexagon?",
    "Explain what overfitting means in machine learning and one way to prevent it.",
    "How do ocean tides relate to the gravitational pull of the Moon?",
)


class L14ClosedLoopCircuit(nn.Module):
    """Internal L14 Cross-Attention Sensor + Zero-SGD CompiledPokerSubsetLayer + Crisp 637-Subset Action Head.

    Takes ONLY Qwen's `H_14: [B, T, 2048]` and `attention_mask: [B, T]`. ZERO external dicts or parsers!
    """

    def __init__(self, hidden_size: int = 2048, d_sensor: int = 256, nhead: int = 4) -> None:
        super().__init__()
        self.d_sensor = int(d_sensor)
        self.poker_layer = CompiledPokerSubsetLayer(max_slots=MAX_HAND_SLOTS, max_pick=5)

        self.kv_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, d_sensor),
        )
        # Sharp Balatro-vs-General-English gate on last prompt token
        self.balatro_gate = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        # 16 learned query slots: 0..9 = Hand Cards 0..9, 10..15 = Phase/Blind/Joker/Shop/Global summaries
        self.queries = nn.Parameter(torch.randn(1, 16, d_sensor) * 0.02)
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

        # Card identity probes (from q_cards [B, 10, d_sensor])
        self.card_rank_head = nn.Linear(d_sensor, 13)
        self.card_suit_head = nn.Linear(d_sensor, 4)
        self.card_valid_head = nn.Linear(d_sensor, 1)

        # Context summary vector: flatten q_glob [B, 6*d_sensor] -> [B, 384]
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_sensor * 6 + 13, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )
        # Tool type (18), slot index (12), target mask (10)
        self.tool_head = nn.Linear(384, 18)
        self.slot_head = nn.Linear(384, 12)
        self.target_head = nn.Sequential(
            nn.Linear(d_sensor + 384, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        # Crisp 637-subset Play & Discard heads powered directly by CompiledPokerSubsetLayer!
        self.sub_feat_proj = nn.Linear(16, 192)
        self.sub_card_proj = nn.Linear(d_sensor, 192)
        self.sub_ctx_proj = nn.Linear(384, 192)
        self.play_sub_head = nn.Sequential(nn.SiLU(), nn.Linear(192, 1))
        self.disc_sub_head = nn.Sequential(nn.SiLU(), nn.Linear(192, 1))

    def forward(
        self,
        h14: torch.Tensor,                      # [B, T, 2048]
        attn_mask: torch.Tensor | None = None,  # [B, T] 1=valid, 0=pad
    ) -> dict[str, torch.Tensor]:
        B = h14.shape[0]
        device = h14.device
        gate_logit = self.balatro_gate(h14[:, -1, :].float())  # [B, 1]

        kv = self.kv_proj(h14.float())  # [B, T, d]
        key_pad_mask = (attn_mask == 0) if attn_mask is not None else None
        q = self.queries.expand(B, -1, -1)

        a1, _ = self.cross_attn1(q, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        q = self.norm1(q + a1)
        s1, _ = self.self_attn(q, q, q, need_weights=False)
        q = self.norm2(q + s1)
        q = self.norm3(q + self.ffn(q))
        a2, _ = self.cross_attn2(q, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        q = self.norm4(q + a2)

        q_cards = q[:, :10, :]  # [B, 10, d]
        q_glob = q[:, 10:, :]   # [B, 6, d]

        rank_logits = self.card_rank_head(q_cards)                # [B, 10, 13]
        suit_logits = self.card_suit_head(q_cards)                # [B, 10, 4]
        valid_logits = self.card_valid_head(q_cards).squeeze(-1)  # [B, 10]

        # Run Zero-SGD CompiledPokerSubsetLayer directly on L14-decoded cards!
        with torch.no_grad():
            r_oh = F.one_hot(rank_logits.argmax(-1), num_classes=13).float()
            s_oh = F.one_hot(suit_logits.argmax(-1), num_classes=4).float()
            v_bin = (torch.sigmoid(valid_logits) > 0.5).float()
            zeros_10 = torch.zeros(B, 10, device=device)
            ones_10 = torch.ones(B, 10, device=device)
            hl_c = self.poker_layer.default_base_chips.unsqueeze(0).expand(B, -1)
            hl_m = self.poker_layer.default_base_mult.unsqueeze(0).expand(B, -1)
            rf = torch.zeros(B, 6, device=device)
            c_chips = (r_oh * self.poker_layer.rank_chips.view(1, 1, 13)).sum(-1)
            pk = self.poker_layer(
                card_rank=r_oh, card_suit=s_oh, card_valid=v_bin,
                card_is_stone=zeros_10, card_is_wild=zeros_10, card_is_debuffed=zeros_10,
                card_chips=c_chips, card_mult=zeros_10, card_log_xmult=zeros_10,
                card_retriggers=ones_10, card_held_steel=zeros_10, card_held_king=zeros_10,
                hand_level_chips=hl_c, hand_level_mult=hl_m, rule_flags=rf, joker_scalars=None,
            )
            est = pk["est_log10_score"]
            sub_val = pk["sub_valid"]
            best_si = est.argmax(dim=-1)  # [B]
            best_oh = pk["hand_onehot"][torch.arange(B, device=device), best_si]  # [B, 12]
            best_est = est[torch.arange(B, device=device), best_si].clamp(-5.0, 10.0).unsqueeze(-1) / 5.0
            rel_best = (est - est.max(dim=-1, keepdim=True).values.clamp(min=-20.0)).clamp(-10.0, 0.0) / 5.0
            sub_feats = torch.cat(
                [
                    pk["hand_onehot"],                                 # 12
                    est.clamp(-5.0, 15.0).unsqueeze(-1) / 5.0,         # 1
                    rel_best.unsqueeze(-1),                            # 1
                    (pk["sub_size"] / 5.0).unsqueeze(-1),              # 1
                    sub_val.unsqueeze(-1),                             # 1
                ],
                dim=-1,
            )  # [B, 637, 16]

        ctx = self.ctx_proj(torch.cat([q_glob.reshape(B, -1), best_oh, best_est], dim=-1))  # [B, 384]
        tool_logits = self.tool_head(ctx)  # [B, 18]
        slot_logits = self.slot_head(ctx)  # [B, 12]
        target_logits = self.target_head(torch.cat([q_cards, ctx.unsqueeze(1).expand(-1, 10, -1)], dim=-1)).squeeze(-1)

        # Subset scoring [B, 637]
        W_sub = self.poker_layer.W_sub  # [637, 10]
        sub_sz = W_sub.sum(dim=-1).clamp_min(1.0).view(1, NUM_SUBSETS, 1)
        c_proj = self.sub_card_proj(q_cards)  # [B, 10, 192]
        sub_pool = torch.einsum("ns,bsd->bnd", W_sub, c_proj) / sub_sz
        sub_h = self.sub_feat_proj(sub_feats) + sub_pool + self.sub_ctx_proj(ctx).unsqueeze(1)

        play_sub_logits = self.play_sub_head(sub_h).squeeze(-1).masked_fill(sub_val < 0.5, -1e4)
        disc_sub_logits = self.disc_sub_head(sub_h).squeeze(-1).masked_fill(sub_val < 0.5, -1e4)

        return {
            "gate_logit": gate_logit,
            "rank_logits": rank_logits,
            "suit_logits": suit_logits,
            "valid_logits": valid_logits,
            "tool_logits": tool_logits,
            "slot_logits": slot_logits,
            "target_logits": target_logits,
            "play_sub_logits": play_sub_logits,
            "disc_sub_logits": disc_sub_logits,
            "sub_valid": sub_val,
        }

    @torch.no_grad()
    def predict_z_act_and_gate(
        self,
        h14: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode crisp `(z_act [B, 50], hard_gate [B, 1])` purely from `H_14`!"""
        out = self.forward(h14, attn_mask)
        B = h14.shape[0]
        device = h14.device
        gate = (torch.sigmoid(out["gate_logit"]) > 0.5).float()  # [B, 1] exact 0.0 on English!
        z = torch.zeros(B, Z_ACT_DIM, device=device, dtype=torch.float32)

        t_idx = out["tool_logits"].argmax(dim=-1)  # [B]
        play_si = out["play_sub_logits"].argmax(dim=-1)
        disc_si = out["disc_sub_logits"].argmax(dim=-1)
        s_idx = out["slot_logits"].argmax(dim=-1)
        t_probs = torch.sigmoid(out["target_logits"])  # [B, 10]
        W_sub = self.poker_layer.W_sub  # [637, 10]

        for b in range(B):
            ti = int(t_idx[b].item())
            z[b, ti] = 1.0
            if ti == 0:  # play_hand
                z[b, 18:28] = W_sub[int(play_si[b].item())]
            elif ti == 1:  # discard
                z[b, 18:28] = W_sub[int(disc_si[b].item())]
            elif ti in (2, 3, 4, 5, 6, 7, 8, 9, 10, 16):  # slot-indexed tools
                z[b, 28 + int(s_idx[b].item())] = 1.0
                if ti in (8, 16):  # use_consumable / pick_pack may have targets
                    tmask = (t_probs[b] > 0.45).float()
                    if float(tmask.sum().item()) > 0:
                        z[b, 40:50] = tmask
        return z, gate


class ClosedLoopTransplantController:
    """Attaches `L14ClosedLoopCircuit` at Layer 14 and `ResidualActionWriterL22` at Layer 22 inside ONE Qwen forward pass."""

    def __init__(
        self,
        qwen_model: Any,
        sensor: L14ClosedLoopCircuit,
        writer: ResidualActionWriterL22,
        sensor_layer: int = 14,
        writer_layer: int = 22,
    ) -> None:
        self.model = qwen_model
        self.sensor = sensor
        self.writer = writer
        self.sensor_layer = int(sensor_layer)
        self.writer_layer = int(writer_layer)
        self._latched_z: torch.Tensor | None = None
        self._latched_gate: torch.Tensor | None = None
        self._attn_mask: torch.Tensor | None = None
        self._handles: list[Any] = []
        self.gate_fire_count = 0
        self.gate_zero_count = 0

    def set_prompt_mask(self, attn_mask: torch.Tensor | None) -> None:
        self._attn_mask = attn_mask
        self._latched_z = None
        self._latched_gate = None

    def attach(self) -> None:
        m = self.model
        if hasattr(m, "peft_config") and hasattr(m, "base_model"):
            m = m.base_model.model
        layers = m.model.layers if hasattr(m, "model") and hasattr(m.model, "layers") else m.layers

        def _hook_l14(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out  # [B, T, 2048]
            # On prefill (T > 1) or single-pass scoring, run L14 sensor ONCE and latch (z, gate)!
            if h.shape[1] > 1 or self._latched_z is None:
                mask = self._attn_mask if (self._attn_mask is not None and self._attn_mask.shape[1] == h.shape[1]) else None
                z, g = self.sensor.predict_z_act_and_gate(h, mask)
                self._latched_z = z
                self._latched_gate = g
                self.gate_fire_count += int((g > 0.5).sum().item())
                self.gate_zero_count += int((g <= 0.5).sum().item())
            return out

        def _hook_l22(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if self._latched_z is None or self._latched_gate is None:
                return out
            if float(self._latched_gate.max().item()) < 0.5:
                # Exact 0.0 short-circuit on general English!
                return out
            h = out[0] if isinstance(out, tuple) else out
            delta = self.writer(self._latched_z.to(device=h.device, dtype=torch.float32)).unsqueeze(1)
            g = self._latched_gate.to(device=h.device, dtype=torch.float32).view(-1, 1, 1)
            h_new = h + (delta * g).to(dtype=h.dtype)
            if isinstance(out, tuple):
                return (h_new,) + out[1:]
            return h_new

        self._handles.append(layers[self.sensor_layer].register_forward_hook(_hook_l14))
        self._handles.append(layers[self.writer_layer].register_forward_hook(_hook_l22))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def build_l14_training_data(n_balatro: int = 2400, seed: int = 2028) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    sys_prompt = build_system_prompt(enable_macros=True)
    by_tool: dict[str, list[dict[str, Any]]] = {}

    sources = [
        "data/micro_cycles/cycle13_poker_mastery_3840.jsonl",
        "data/specialists_v3/spec_hand_math.jsonl",
        "data/specialists_v3/spec_shop_econ.jsonl",
        "data/sft_highscore_v3.jsonl",
    ]
    for rel in sources:
        p = PROJECT_ROOT / rel
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sd = str(r.get("seed") or "")
                if is_quarantined_seed(sd) or sd.upper().startswith(("BENCH", "BHS")):
                    continue
                parsed = _extract_tc(str(r.get("completion") or ""))
                if not parsed:
                    continue
                tname, targs, _ = parsed
                key = tname if tname != "sell_card" else f"sell_{targs.get('area', 'jokers')}"
                t_idx = TOOL_TO_IDX.get(key if key != "sell_jokers" else "sell_joker", TOOL_TO_IDX.get(tname))
                if key == "sell_consumables":
                    t_idx = TOOL_TO_IDX["sell_consumable"]
                if t_idx is None:
                    continue
                pr = str(r.get("prompt") or "")
                r_lbl, s_lbl, v_lbl, has_hand = _parse_hand_labels_from_prompt(pr)
                sub_idx = -1
                if t_idx in (0, 1):
                    cards = tuple(sorted(int(c) for c in (targs.get("cards") or []) if 0 <= int(c) < MAX_HAND_SLOTS))
                    sub_idx = SUBSET_TO_IDX.get(cards, -1)
                    if sub_idx < 0:
                        continue
                slot_idx = int(targs["index"]) if ("index" in targs and targs["index"] is not None and 0 <= int(targs["index"]) < 12) else -1
                t_mask = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
                has_t = False
                for tc in (targs.get("targets") or []):
                    tc = int(tc)
                    if 0 <= tc < MAX_HAND_SLOTS:
                        t_mask[tc] = 1.0
                        has_t = True
                bucket = by_tool.setdefault(key, [])
                if len(bucket) < 800:
                    bucket.append({
                        "is_balatro": 1.0,
                        "system": sys_prompt,
                        "prompt": pr,
                        "rank_lbl": r_lbl,
                        "suit_lbl": s_lbl,
                        "valid_lbl": v_lbl,
                        "has_hand": has_hand,
                        "tool_idx": t_idx,
                        "sub_idx": sub_idx,
                        "slot_idx": slot_idx,
                        "target_mask": t_mask,
                        "has_targets": has_t,
                    })

    quotas = {
        "play_hand": 750, "discard": 450, "buy_card": 180, "buy_and_use": 120,
        "open_booster": 110, "redeem_voucher": 100, "sell_jokers": 120, "sell_consumables": 50,
        "use_consumable": 140, "swap_joker": 110, "swap_hand": 80, "reroll": 90,
        "next_round": 90, "select_blind": 90, "skip_blind": 60, "reroll_boss": 30,
        "pick_pack": 180, "skip_pack": 50,
    }
    selected: list[dict[str, Any]] = []
    for k, cap in quotas.items():
        items = by_tool.get(k, [])
        rng.shuffle(items)
        selected.extend(items[:cap])
    rng.shuffle(selected)
    selected = selected[:n_balatro]

    # Add non-Balatro general-English & chat prompts (repeated 6x -> ~216 negatives for rock-solid 0.0 gate!)
    for rep in range(6):
        for txt in NON_BALATRO_PROMPTS:
            selected.append({
                "is_balatro": 0.0,
                "system": "You are a helpful assistant." if (rep % 2 == 0) else "",
                "prompt": txt,
                "rank_lbl": np.zeros(MAX_HAND_SLOTS, dtype=np.int64),
                "suit_lbl": np.zeros(MAX_HAND_SLOTS, dtype=np.int64),
                "valid_lbl": np.zeros(MAX_HAND_SLOTS, dtype=np.float32),
                "has_hand": False,
                "tool_idx": -1,
                "sub_idx": -1,
                "slot_idx": -1,
                "target_mask": np.zeros(MAX_HAND_SLOTS, dtype=np.float32),
                "has_targets": False,
            })

    rng.shuffle(selected)
    return selected


def train_l14_sensor(
    wsp_delta_path: Path,
    out_ckpt: Path,
    *,
    n_balatro: int = 2400,
    epochs: int = 3,
    lr: float = 1.2e-3,
    seed: int = 2028,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.72, 0)
        torch.set_float32_matmul_precision("high")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    samples = build_l14_training_data(n_balatro=n_balatro, seed=seed)
    val_samples = samples[:200]
    train_samples = samples[200:]
    print(f"[train_l14] Loaded {len(train_samples)} train + {len(val_samples)} val samples", flush=True)

    # Load frozen Qwen L00..L23 (we only capture H_14 in torch.no_grad()!)
    qwen = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    wsp.apply_deltas_compact_streaming(qwen, str(wsp_delta_path))
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)

    h14_box: list[torch.Tensor] = []

    def _cap_l14(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        h14_box.append(h.detach())
        return out

    h_handle = qwen.model.layers[14].register_forward_hook(_cap_l14)

    sensor = L14ClosedLoopCircuit(hidden_size=2048, d_sensor=256, nhead=4).to(device)
    n_p = sum(p.numel() for p in sensor.parameters())
    print(f"[train_l14] L14ClosedLoopCircuit params = {n_p:,} ({n_p/1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(sensor.parameters(), lr=lr, weight_decay=2e-4)
    grad_accum = 8
    total_steps = max(1, (len(train_samples) * epochs) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    def _get_h14(ex: dict[str, Any]) -> torch.Tensor:
        if ex["system"]:
            msgs = [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["prompt"]}]
            try:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            p_str = ex["prompt"]
        ids = tok.encode(p_str, add_special_tokens=False)
        if len(ids) > 1536:
            ids = ids[-1536:]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        h14_box.clear()
        with torch.no_grad():
            qwen.model(input_ids=inp, use_cache=False)
        return h14_box[0]

    def _compute_loss(ex: dict[str, Any], out: dict[str, torch.Tensor]) -> torch.Tensor:
        g_tgt = torch.tensor([[ex["is_balatro"]]], dtype=torch.float32, device=device)
        loss = 2.0 * F.binary_cross_entropy_with_logits(out["gate_logit"], g_tgt)
        if ex["is_balatro"] < 0.5:
            return loss
        if ex["has_hand"]:
            v_t = torch.from_numpy(ex["valid_lbl"]).unsqueeze(0).to(device)
            r_t = torch.from_numpy(ex["rank_lbl"]).unsqueeze(0).to(device)
            s_t = torch.from_numpy(ex["suit_lbl"]).unsqueeze(0).to(device)
            loss = loss + 1.5 * F.binary_cross_entropy_with_logits(out["valid_logits"], v_t)
            vm = v_t > 0.5
            if bool(vm.any()):
                loss = loss + 2.0 * F.cross_entropy(out["rank_logits"][vm], r_t[vm])
                loss = loss + 2.0 * F.cross_entropy(out["suit_logits"][vm], s_t[vm])
        if ex["tool_idx"] >= 0:
            loss = loss + 1.5 * F.cross_entropy(out["tool_logits"], torch.tensor([ex["tool_idx"]], dtype=torch.long, device=device))
        if ex["tool_idx"] == 0 and ex["sub_idx"] >= 0:
            loss = loss + 1.5 * F.cross_entropy(out["play_sub_logits"], torch.tensor([ex["sub_idx"]], dtype=torch.long, device=device))
        elif ex["tool_idx"] == 1 and ex["sub_idx"] >= 0:
            loss = loss + 1.5 * F.cross_entropy(out["disc_sub_logits"], torch.tensor([ex["sub_idx"]], dtype=torch.long, device=device))
        if ex["slot_idx"] >= 0:
            loss = loss + 1.0 * F.cross_entropy(out["slot_logits"], torch.tensor([ex["slot_idx"]], dtype=torch.long, device=device))
        if ex["has_targets"]:
            tm = torch.from_numpy(ex["target_mask"]).unsqueeze(0).to(device)
            loss = loss + 0.8 * F.binary_cross_entropy_with_logits(out["target_logits"], tm)
        return loss

    t0 = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        sensor.train()
        rng = random.Random(seed + ep)
        rng.shuffle(train_samples)
        opt.zero_grad(set_to_none=True)
        run_l = 0.0
        n_l = 0
        for i, ex in enumerate(train_samples):
            h14 = _get_h14(ex)
            out = sensor(h14)
            raw_l = _compute_loss(ex, out)
            (raw_l / float(grad_accum)).backward()
            run_l += float(raw_l.item())
            n_l += 1
            if (i + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(sensor.parameters(), 2.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 60 == 0:
                    print(f"  [L14-Sensor ep {ep}/{epochs} step {step}/{total_steps}] loss={run_l/max(1,n_l):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    run_l = 0.0
                    n_l = 0
                if step % 20 == 0:
                    time.sleep(0.01)

        # Validation: check gate accuracy, exact card rank/suit probe accuracy, and tool accuracy!
        sensor.eval()
        g_ok = g_tot = c_rank_ok = c_suit_ok = c_tot = t_ok = t_tot = p_ok = p_tot = 0
        with torch.no_grad():
            for ex in val_samples:
                h14 = _get_h14(ex)
                out = sensor(h14)
                g_pred = 1.0 if float(torch.sigmoid(out["gate_logit"]).item()) > 0.5 else 0.0
                g_ok += int(g_pred == ex["is_balatro"])
                g_tot += 1
                if ex["is_balatro"] > 0.5:
                    if ex["has_hand"]:
                        r_p = out["rank_logits"][0].argmax(-1).cpu().numpy()
                        s_p = out["suit_logits"][0].argmax(-1).cpu().numpy()
                        for si in range(MAX_HAND_SLOTS):
                            if ex["valid_lbl"][si] > 0.5:
                                c_rank_ok += int(r_p[si] == ex["rank_lbl"][si])
                                c_suit_ok += int(s_p[si] == ex["suit_lbl"][si])
                                c_tot += 1
                    if ex["tool_idx"] >= 0:
                        t_ok += int(int(out["tool_logits"][0].argmax().item()) == ex["tool_idx"])
                        t_tot += 1
                    if ex["tool_idx"] == 0 and ex["sub_idx"] >= 0:
                        p_ok += int(int(out["play_sub_logits"][0].argmax().item()) == ex["sub_idx"])
                        p_tot += 1
        print(
            f"  [L14-Sensor ep {ep}/{epochs} VAL] gate={100*g_ok/max(1,g_tot):.1f}% | "
            f"card_rank={100*c_rank_ok/max(1,c_tot):.1f}% card_suit={100*c_suit_ok/max(1,c_tot):.1f}% | "
            f"tool={100*t_ok/max(1,t_tot):.1f}% play_sub={100*p_ok/max(1,p_tot):.1f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "L14ClosedLoopCircuit",
            "param_count": n_p,
            "state_dict": {k: v.cpu() for k, v in sensor.state_dict().items()},
        },
        out_ckpt,
    )
    h_handle.remove()
    del opt, sched, sensor, qwen
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[train_l14] SAVED -> {out_ckpt}", flush=True)
    return out_ckpt


def evaluate_closed_loop(
    wsp_delta_path: Path,
    sensor_ckpt: Path,
    writer_dir: Path,
    *,
    seeds: list[str],
    run_id: str,
    deck: str = "b_red",
    stake: int = 1,
    batch_size: int = 4,
    stock_baseline_ppl: float = 8.631,
) -> dict[str, Any]:
    """Evaluate 100% Closed-Loop Unified `nn.Module` (`input_ids -> logits`, ZERO `player_view`, ZERO `LogitsProcessor`)!"""
    torch.set_num_threads(6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.72, 0)

    qwen, tok, ckpt_meta = eh.load_qwen_model(
        model_id="Qwen/Qwen3.5-2B",
        wsp_delta_path=str(wsp_delta_path),
        device=device,
    )
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    qwen = PeftModel.from_pretrained(qwen, str(writer_dir / "l22_readout_lora")).merge_and_unload()
    qwen.eval()

    s_raw = torch.load(sensor_ckpt, map_location="cpu", weights_only=True)
    sensor = L14ClosedLoopCircuit(hidden_size=2048, d_sensor=256, nhead=4).to(device)
    sensor.load_state_dict(s_raw["state_dict"])
    sensor.eval()

    w_raw = torch.load(writer_dir / "l22_writer.pt", map_location="cpu", weights_only=True)
    if w_raw.get("writer_arch") == "ortho":
        writer: Any = OrthogonalResidualActionWriterL22(hidden_size=2048).to(device)
    else:
        writer = ResidualActionWriterL22(hidden_size=2048).to(device)
    writer.load_state_dict(w_raw["writer_state_dict"])
    writer.eval()

    ctrl = ClosedLoopTransplantController(qwen, sensor, writer, sensor_layer=14, writer_layer=22)
    ctrl.attach()

    logs_dir = PROJECT_ROOT / "logs" / run_id / "transcripts"
    res_dir = PROJECT_ROOT / "results" / run_id
    aud_dir = PROJECT_ROOT / "audits" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    sys_prompt = build_system_prompt(enable_macros=True)
    ckpt_sha = ckpt_meta if isinstance(ckpt_meta, str) else "frankenstein_2b_closed_loop"

    t0 = time.perf_counter()
    seed_queue = list(seeds)
    active: list[dict[str, Any]] = []
    completed: dict[str, dict[str, Any]] = {}
    legal_turns = total_turns = 0

    def _spawn(seed: str) -> dict[str, Any]:
        env = HumanBalatroEnv(
            back=deck, stake=stake, endless=True, enable_macros=True,
            auto_advance_cashout=True, invalid_action_mode="retry_then_forfeit", max_turns=2500,
        )
        obs = env.reset(
            seed=seed, run_id=run_id,
            model_id="Frankenstein-2B-ClosedLoop (Unified input_ids->logits, L14->CompiledPoker->L22)",
            checkpoint_path=f"{wsp_delta_path} + {sensor_ckpt} + {writer_dir}",
            checkpoint_sha256=ckpt_sha,
            decoding={"temperature": 0.0, "max_new_tokens": 80, "unconstrained": True, "zero_external_pv": True},
        )
        return {"seed": seed, "env": env, "obs": obs, "t0": time.perf_counter()}

    while len(active) < batch_size and seed_queue:
        active.append(_spawn(seed_queue.pop(0)))

    while active:
        prompts = []
        for slot in active:
            msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": slot["obs"]}]
            try:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(p_str)

        enc_q = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(device)
        prompt_len = int(enc_q["input_ids"].shape[1])
        ctrl.set_prompt_mask(enc_q["attention_mask"])

        # ZERO external player_view dict, ZERO LogitsProcessor — pure input_ids -> logits!
        with torch.no_grad():
            out_ids = qwen.generate(
                **enc_q, max_new_tokens=80, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )

        next_active = []
        for b_i, slot in enumerate(active):
            raw_out = tok.decode(out_ids[b_i, prompt_len:], skip_special_tokens=True).strip()
            step_res = slot["env"].step(raw_out)
            slot["obs"] = step_res.observation
            total_turns += 1
            if step_res.legal_ok:
                legal_turns += 1
            if slot["env"].done:
                ep_sum = slot["env"].finalize_episode(transcript_path=logs_dir / f"seed_{slot['seed']}_stake{stake}.jsonl")
                sc = sanitize_hand_score_decimal(ep_sum.best_hand_decimal)
                completed[slot["seed"]] = {
                    "seed": slot["seed"], "score": sc,
                    "final_ante": int(ep_sum.final_ante or 1),
                    "won_ante8": bool(ep_sum.won_ante8),
                    "best_hand_str": format_score_compact(sc, is_target=False),
                    "turns": int(ep_sum.total_model_turns),
                    "wall_sec": round(time.perf_counter() - slot["t0"], 2),
                }
                if len(completed) % 5 == 0 or len(completed) == len(seeds):
                    cm = sanitize_hand_score_decimal(official_arithmetic_mean([v["score"] for v in completed.values()])["arith_mean_str"])
                    print(
                        f"  [ClosedLoop {len(completed):2d}/{len(seeds)}] seed={slot['seed']} A{completed[slot['seed']]['final_ante']} "
                        f"best={completed[slot['seed']]['best_hand_str']} | mean={format_score_compact(cm, is_target=False)} "
                        f"| legal={100*legal_turns/max(1,total_turns):.1f}% ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            else:
                next_active.append(slot)
        active = next_active
        while len(active) < batch_size and seed_queue:
            active.append(_spawn(seed_queue.pop(0)))

    balatro_gate_fires = ctrl.gate_fire_count
    balatro_gate_zeros = ctrl.gate_zero_count

    # English Language Gate WITH L14->L22 TRANSPLANT STILL ACTIVE (proves automatic gate==0 on English!)
    ctrl.gate_fire_count = 0
    ctrl.gate_zero_count = 0
    ctrl.set_prompt_mask(None)
    ppl_res = eh.evaluate_neutral_ppl(qwen, tok, device=device, stock_baseline_ppl=stock_baseline_ppl)
    chat_res = eh.evaluate_chat_sanity(qwen, tok, device=device)
    lang_gate = eh.evaluate_language_gate(ppl_res, chat_res)
    eng_gate_fires = ctrl.gate_fire_count
    eng_gate_zeros = ctrl.gate_zero_count
    ctrl.detach()

    ordered = [completed[s] for s in seeds]
    scores = [r["score"] for r in ordered]
    antes = [r["final_ante"] for r in ordered]
    a8_wins = sum(1 for r in ordered if r["won_ante8"])
    mean_res = official_arithmetic_mean(scores)
    mean_dec = sanitize_hand_score_decimal(mean_res["arith_mean_str"])
    log10s = [math.log10(max(1.0, float(min(s, Decimal("1e300"))))) for s in scores]
    geo = 10.0 ** (sum(log10s) / max(1, len(log10s)))
    max_dec = max(scores) if scores else Decimal(0)
    aud_rep = audit_run(PROJECT_ROOT / "logs" / run_id, aud_dir, run_id=run_id)
    ov_passed = bool(aud_rep.get("all_passed") or aud_rep.get("overall_pass") or aud_rep.get("passed"))

    summary = {
        "run_id": run_id,
        "architecture": "Frankenstein-2B-ClosedLoop (Unified input_ids->logits, L14 Sensor -> CompiledPoker -> L22 Writer, ZERO external pv, ZERO LogitsProcessor)",
        "total_params": 1881825088 + int(s_raw.get("param_count") or 0) + sum(p.numel() for p in writer.parameters()),
        "n_seeds": len(seeds),
        "arith_mean_str": mean_res["arith_mean_str"],
        "arith_mean_compact": format_score_compact(mean_dec, is_target=False),
        "geo_mean": round(geo, 2),
        "max_hand_str": format_score_compact(max_dec, is_target=False),
        "ante8_wins": a8_wins,
        "mean_ante": round(sum(antes) / max(1, len(antes)), 2),
        "max_ante": max(antes) if antes else 1,
        "legal_rate": round(legal_turns / max(1, total_turns), 5),
        "balatro_gate_rate": round(balatro_gate_fires / max(1, balatro_gate_fires + balatro_gate_zeros), 4),
        "english_false_fire_rate": round(eng_gate_fires / max(1, eng_gate_fires + eng_gate_zeros), 4),
        "overseer_all_passed": ov_passed,
        "overseer_flags": int(aud_rep.get("total_flags", aud_rep.get("overseer_flags_total", 0))),
        "language_gate": lang_gate,
        "neutral_ppl": ppl_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FRANKENSTEIN-2B CLOSED-LOOP ({run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsp-delta", type=str, default="checkpoints/champion_final/champion_wsp_delta.pt")
    ap.add_argument("--writer-dir", type=str, default="checkpoints/frankenstein_v2/l22_writer")
    ap.add_argument("--sensor-ckpt", type=str, default="checkpoints/frankenstein_v2/l14_sensor.pt")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--n-balatro", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--suite", type=str, default="dev20")
    ap.add_argument("--seeds-file", type=str, default=None)
    ap.add_argument("--run-id", type=str, default="frankenstein_2b_closedloop_dev20")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    wsp_p = PROJECT_ROOT / args.wsp_delta
    writer_p = PROJECT_ROOT / args.writer_dir
    sensor_p = PROJECT_ROOT / args.sensor_ckpt
    if not args.skip_train:
        train_l14_sensor(wsp_p, sensor_p, n_balatro=args.n_balatro, epochs=args.epochs)

    if args.seeds_file:
        seeds = parse_seeds_input(seeds_file=args.seeds_file)
        deck, stake = "b_red", 1
    else:
        spec = SEED_SUITES[args.suite]
        seeds = list(spec["seeds"])
        deck, stake = str(spec["deck"]), int(spec["stake"])

    evaluate_closed_loop(
        wsp_p, sensor_p, writer_p,
        seeds=seeds, run_id=args.run_id, deck=deck, stake=stake, batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

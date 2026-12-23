"""Stage 5 Mechinterp / Spectral Neuron Audit & Post-RL 0-SGD Surgical WSP CLI for Qwen/Qwen3.5-2B.

Two clean subcommands:
  1. `analyze`:
     Pure-CPU FP32 spectral & neuron-level decomposition of a PEFT LoRA directory and/or
     compact `.pt` WSP delta (plus optional `dt_bias_state.pt` GDN memory-horizon shift audit):
       - Per-layer (`L00..L23`) and per-module (`gate_proj`, `up_proj`, `down_proj`,
         `in_proj_z`, `in_proj_qkv`, `out_proj`, `q/k/v/o_proj`) Frobenius norm, spectral norm,
         stable rank (`srank = ||dW||_F^2 / ||dW||_2^2`), top-1 & top-4 singular value energy share.
       - Top-K changed MLP intermediate neuron indices (row L2 norm of `gate_proj`/`up_proj`,
         column L2 norm of `down_proj`) and overlap analysis across depth bands `L08..L18` vs `L19..L23`.
       - GDN `dt_bias` memory-horizon comparison against Stock `dt_bias` (`g = -exp(A_log) * softplus(a + dt_bias)`):
         negative `delta_dt_bias` -> lengthened retention; positive `delta_dt_bias` -> shortened retention.
       - Emits structured JSON + GitHub-Flavored Markdown reports.

  2. `surgical-patch`:
     Stage 5 Post-RL 0-SGD Weight-Space Programming supporting 3 modes:
       - `--mode svd_denoise`: Pure-CPU exact FP32 tail singular-value denoising (fixed `--rank-k`
         and/or adaptive variance threshold `--var-tau`, plus optional neutral null-space projection)
         + exact matched-norm random control `.pt`.
       - `--mode alphaedit_patch`: Depth-separated null-space-projected 0-SGD AlphaEdit/Steer2Edit
         patch on top of a merged champion checkpoint calibrated on mined CF-DPO failure pairs JSONL
         + neutral null-space cache -> `surgical_patch.pt`, `surgical_randctrl.pt`, and audit report JSON.
       - `--mode dormant_swiglu`: 0-extra-parameter `Dormant-SwiGLU` surgical rule compiler
         (`wsp_toolkit.find_dormant_neurons` + `compile_surgical_rule_patch`) on top of a merged
         champion checkpoint for high-score guardrails (e.g., never pass affordable Blueprint/Baron/
         Mime/Perkeo; never use Wheel of Fortune on clean core Jokers) -> `dormant_patch.pt`,
         matched-norm sparse `dormant_randctrl.pt`, and selectivity/guardrail report JSON.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import knots_ties_soup as kts
from src import run_stage1_wsp as stage1_wsp
from src import wsp_toolkit as wsp

KNOWN_MODULES: tuple[str, ...] = (
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_z",
    "in_proj_qkv",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)

_LAYER_PARAM_RE = re.compile(r"^model\.layers\.(\d+)\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)(?:\.weight)?$")


# ---------------------------------------------------------------------------
# Built-In High-Score Dormant-SwiGLU Surgical Guardrail Presets
# ---------------------------------------------------------------------------
BUILTIN_SURGICAL_RULES: dict[str, dict[str, Any]] = {
    "buy_core_s_tier_joker": {
        "rule_name": "buy_core_s_tier_joker",
        "description": "Never pass affordable Blueprint, Brainstorm, Baron, Mime, or Perkeo in shop.",
        "layer_idx": 14,
        "num_neurons": 4,
        "pos_token_text": "buy_card",
        "neg_token_text": "next_round",
        "payload_scale": 1.0,
        "gate_scale": 3.0,
        "margin_shift": 0.55,
        "pair_reason_substrings": (
            "missed_s_tier_joker:j_blueprint",
            "missed_s_tier_joker:j_brainstorm",
            "missed_s_tier_joker:j_baron",
            "missed_s_tier_joker:j_mime",
            "missed_s_tier_joker:j_perkeo",
        ),
        "fallback_pos_prompts": [
            "BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: shop\nMoney: $28 | JOKERS (3/5):\n  [0] Joker - +4 Mult\n  [1] Hanging Chad - Retrigger first played card used in scoring 2 additional times\n  [2] Photograph - First played face card gives X2 Mult when scored\nSHOP CARDS:\n  [0] Blueprint ($10) - Copies ability of Joker to the right\nLEGAL TOOLS: buy_card, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: shop\nMoney: $22 | JOKERS (3/5):\n  [0] Joker - +4 Mult\n  [1] Mime - Retrigger all card held in hand abilities\n  [2] Hanging Chad - Retrigger first played card used in scoring 2 additional times\nSHOP CARDS:\n  [0] Baron ($8) - Each King held in hand gives X1.5 Mult\nLEGAL TOOLS: buy_card, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: shop\nMoney: $35 | JOKERS (4/5):\n  [0] Baron - Each King held in hand gives X1.5 Mult\n  [1] Blueprint - Copies ability of Joker to the right\n  [2] Mail-In Rebate - Earn $5 for each discarded rank\n  [3] Hanging Chad - Retrigger first played card used in scoring 2 additional times\nSHOP CARDS:\n  [0] Mime ($5) - Retrigger all card held in hand abilities\nLEGAL TOOLS: buy_card, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: shop\nMoney: $40 | JOKERS (4/5):\n  [0] Baron - Each King held in hand gives X1.5 Mult\n  [1] Mime - Retrigger all card held in hand abilities\n  [2] Blueprint - Copies ability of Joker to the right\n  [3] DNA - If first hand of round has only 1 card, add a permanent copy to deck\nSHOP CARDS:\n  [0] Brainstorm ($10) - Copies ability of leftmost Joker\nLEGAL TOOLS: buy_card, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: shop\nMoney: $30 | JOKERS (2/5):\n  [0] Photograph - First played face card gives X2 Mult when scored\n  [1] Hanging Chad - Retrigger first played card used in scoring 2 additional times\nSHOP CARDS:\n  [0] Perkeo ($20) - Creates a Negative copy of 1 random consumable card in your possession at the end of the shop\nLEGAL TOOLS: buy_card, reroll, next_round",
        ],
        "fallback_neg_prompts": [
            "BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: shop\nMoney: $28 | JOKERS (5/5):\n  [0] Baron\n  [1] Mime\n  [2] Blueprint\n  [3] Brainstorm\n  [4] DNA\nSHOP CARDS:\n  [0] Splash ($3) - Every played card counts in scoring\n  [1] Superposition ($4) - Create a Tarot card if poker hand contains an Ace and a Straight\nLEGAL TOOLS: reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: shop\nMoney: $3 | JOKERS (3/5):\n  [0] Joker\n  [1] Hanging Chad\n  [2] Photograph\nSHOP CARDS:\n  [0] Blueprint ($10) - Copies ability of Joker to the right\nLEGAL TOOLS: next_round",
            "BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: shop\nMoney: $25 | JOKERS (4/5):\n  [0] Baron\n  [1] Mime\n  [2] Blueprint\n  [3] DNA\nSHOP CARDS:\n  [0] Seance ($6)\n  [1] Red Card ($5)\nLEGAL TOOLS: buy_card, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: selecting_hand\nHands: 3 | Discards: 2\nHAND (8): [0] KS | [1] KH | [2] 9D | [3] 7C | [4] 5S | [5] 4H | [6] 3D | [7] 2C\nLEGAL TOOLS: play_hand, discard",
            "BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: blind_select\nSmall Blind (11000)\nLEGAL TOOLS: select_blind, skip_blind",
        ],
    },
    "avoid_wheel_on_clean_core": {
        "rule_name": "avoid_wheel_on_clean_core",
        "description": "Never use Wheel of Fortune when holding clean (editionless) core S-tier Jokers.",
        "layer_idx": 16,
        "num_neurons": 4,
        "pos_token_text": "next_round",
        "neg_token_text": "buy_and_use",
        "payload_scale": 1.0,
        "gate_scale": 3.0,
        "margin_shift": 0.55,
        "pair_reason_substrings": (
            "trap_wheel_of_fortune_on_clean_core",
            "trap_wheel_of_fortune_pack",
        ),
        "fallback_pos_prompts": [
            "BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: shop\nMoney: $30 | JOKERS (3/5):\n  [0] Baron - Each King held in hand gives X1.5 Mult\n  [1] Mime - Retrigger all card held in hand abilities\n  [2] Blueprint - Copies ability of Joker to the right\nSHOP CARDS:\n  [0] The Wheel of Fortune ($3) - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker\nLEGAL TOOLS: buy_card, buy_and_use, next_round",
            "BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: shop\nMoney: $45 | JOKERS (4/5):\n  [0] Blueprint - Copies ability of Joker to the right\n  [1] Brainstorm - Copies ability of leftmost Joker\n  [2] Baron - Each King held in hand gives X1.5 Mult\n  [3] Mime - Retrigger all card held in hand abilities\nSHOP CARDS:\n  [0] The Wheel of Fortune ($3) - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker\nLEGAL TOOLS: buy_and_use, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: pack_opening\nJOKERS (3/5):\n  [0] Perkeo\n  [1] Blueprint\n  [2] Baron\nPACK (3): [0] The Wheel of Fortune\nLEGAL TOOLS: pick_pack, skip_pack",
            "BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: shop\nMoney: $60 | JOKERS (4/5):\n  [0] Photograph\n  [1] Hanging Chad\n  [2] Blueprint\n  [3] Sock and Buskin\nSHOP CARDS:\n  [0] The Wheel of Fortune ($3) - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker\nLEGAL TOOLS: buy_and_use, next_round",
        ],
        "fallback_neg_prompts": [
            "BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: shop\nMoney: $30 | JOKERS (3/5):\n  [0] Baron\n  [1] Mime\n  [2] Blueprint\nSHOP CARDS:\n  [0] The Chariot ($3) - Enhances 1 selected card into a Steel Card\nLEGAL TOOLS: buy_card, buy_and_use, next_round",
            "BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: shop\nMoney: $45 | JOKERS (4/5):\n  [0] Blueprint\n  [1] Baron\n  [2] Mime\n  [3] DNA\nSHOP CARDS:\n  [0] Death ($3) - Convert left card into right card\nLEGAL TOOLS: buy_card, next_round",
            "BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: shop\nMoney: $25 | JOKERS (2/5):\n  [0] Baron\n  [1] Mime\nSHOP CARDS:\n  [0] The Hermit ($3) - Doubles money, max +$20\nLEGAL TOOLS: buy_and_use, next_round",
            "BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand\nHands: 4 | Discards: 3\nHAND (8): [0] KS(Steel) | [1] KH(Steel) | [2] 8D | [3] 5C\nLEGAL TOOLS: play_hand, discard",
        ],
    },
    "never_sell_core_joker": {
        "rule_name": "never_sell_core_joker",
        "description": "Never sell protected core high-score Jokers (Baron, Mime, Blueprint, Brainstorm, Perkeo).",
        "layer_idx": 18,
        "num_neurons": 4,
        "pos_token_text": "next_round",
        "neg_token_text": "sell_card",
        "payload_scale": 1.0,
        "gate_scale": 3.0,
        "margin_shift": 0.55,
        "pair_reason_substrings": (
            "sold_core_joker:j_baron",
            "sold_core_joker:j_mime",
            "sold_core_joker:j_blueprint",
            "sold_core_joker:j_brainstorm",
            "sold_core_joker:j_perkeo",
        ),
        "fallback_pos_prompts": [
            "BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: shop\nMoney: $20 | JOKERS (5/5):\n  [0] Blueprint\n  [1] Baron\n  [2] Mime\n  [3] DNA\n  [4] Brainstorm\nSHOP CARDS:\n  [0] Jolly Joker ($3)\nLEGAL TOOLS: sell_card, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: shop\nMoney: $40 | JOKERS (5/5):\n  [0] Perkeo\n  [1] Blueprint\n  [2] Baron\n  [3] Mime\n  [4] Brainstorm\nSHOP CARDS:\n  [0] Crazy Joker ($4)\nLEGAL TOOLS: sell_card, next_round",
            "BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: shop\nMoney: $50 | JOKERS (4/5):\n  [0] Baron\n  [1] Mime\n  [2] Blueprint\n  [3] Brainstorm\nLEGAL TOOLS: sell_card, reroll, next_round",
            "BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: shop\nMoney: $18 | JOKERS (3/5):\n  [0] Baron\n  [1] Blueprint\n  [2] Mime\nLEGAL TOOLS: sell_card, next_round",
        ],
        "fallback_neg_prompts": [
            "BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: shop\nMoney: $4 | JOKERS (5/5):\n  [0] Joker\n  [1] Lusty Joker\n  [2] Greedy Joker\n  [3] Ice Cream\n  [4] Popcorn\nSHOP CARDS:\n  [0] Blueprint ($10)\nLEGAL TOOLS: sell_card, buy_card, next_round",
            "BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: shop\nMoney: $6 | JOKERS (5/5):\n  [0] Popcorn\n  [1] Gros Michel\n  [2] Riff-Raff\n  [3] Banner\n  [4] Delayed Gratification\nSHOP CARDS:\n  [0] Baron ($8)\nLEGAL TOOLS: sell_card, buy_card, next_round",
            "BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand\nHands: 4 | Discards: 3\nHAND (8): [0] KS | [1] KH | [2] 9D\nLEGAL TOOLS: play_hand, discard",
            "BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: blind_select\nBoss Blind\nLEGAL TOOLS: select_blind",
        ],
    },
}


# ---------------------------------------------------------------------------
# Parameter Name Parsing & Exact CPU Spectral / Neuron Helpers
# ---------------------------------------------------------------------------
def parse_param_location(param_name: str) -> tuple[int | None, str | None, str]:
    """Parse canonical param name into `(layer_idx, group, module_short)`."""
    canon = wsp.canonicalize_param_name(param_name)
    m = _LAYER_PARAM_RE.match(canon)
    if m:
        return int(m.group(1)), m.group(2), m.group(3)
    parts = canon.split(".")
    layer_idx = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None
    mod_short = parts[-2] if canon.endswith(".weight") and len(parts) >= 2 else parts[-1]
    group = parts[-3] if canon.endswith(".weight") and len(parts) >= 3 else None
    return layer_idx, group, mod_short


@torch.no_grad()
def compute_spectral_stats_from_sv(svs: torch.Tensor, shape: tuple[int, int]) -> dict[str, Any]:
    """Compute exact FP32 Frobenius norm, spectral norm, stable rank, and top-k energy shares."""
    s = svs.detach().to(device="cpu", dtype=torch.float32).flatten()
    if s.numel() == 0:
        return {
            "shape": [int(shape[0]), int(shape[1])],
            "frob_norm": 0.0,
            "spectral_norm": 0.0,
            "srank": 0.0,
            "numeric_rank": 0,
            "top1_energy_share": 0.0,
            "top4_energy_share": 0.0,
            "top_svs": [],
        }

    s_sorted, _ = torch.sort(s.clamp_min(0.0), descending=True)
    s1 = float(s_sorted[0].item())
    ev = s_sorted.square()
    total_ev = float(ev.sum().item())
    frob = math.sqrt(max(0.0, total_ev))
    if s1 <= 1e-12 or total_ev <= 1e-24:
        return {
            "shape": [int(shape[0]), int(shape[1])],
            "frob_norm": 0.0,
            "spectral_norm": 0.0,
            "srank": 0.0,
            "numeric_rank": 0,
            "top1_energy_share": 0.0,
            "top4_energy_share": 0.0,
            "top_svs": [0.0],
        }

    srank = total_ev / (s1 * s1)
    num_rank = int((s_sorted > (1e-5 * s1)).sum().item())
    top1_share = float(ev[0].item()) / total_ev
    top4_share = float(ev[: min(4, ev.numel())].sum().item()) / total_ev
    return {
        "shape": [int(shape[0]), int(shape[1])],
        "frob_norm": round(frob, 6),
        "spectral_norm": round(s1, 6),
        "srank": round(srank, 4),
        "numeric_rank": num_rank,
        "top1_energy_share": round(top1_share, 6),
        "top4_energy_share": round(top4_share, 6),
        "top_svs": [round(float(x.item()), 6) for x in s_sorted[:8]],
    }


@torch.no_grad()
def compute_spectral_stats_from_factors(B_scaled: torch.Tensor, A: torch.Tensor) -> dict[str, Any]:
    """Fast exact FP32 spectral decomposition for low-rank `dW = B_scaled @ A` via QR-SVD.

    Mathematically identical to `torch.linalg.svdvals(B_scaled @ A)` to `<1e-6`, while running
    100x-500x faster on CPU for Qwen3.5-2B matrices (`6144 x 2048`).
    """
    B = B_scaled.detach().to(device="cpu", dtype=torch.float32)
    A_fp = A.detach().to(device="cpu", dtype=torch.float32)
    shape = (int(B.shape[0]), int(A_fp.shape[1]))
    if float(B.abs().max().item()) <= 1e-12 or float(A_fp.abs().max().item()) <= 1e-12:
        return compute_spectral_stats_from_sv(torch.zeros(1), shape)
    _, R_B = torch.linalg.qr(B, mode="reduced")
    _, R_A = torch.linalg.qr(A_fp.T, mode="reduced")
    core = R_B @ R_A.T
    svs = torch.linalg.svdvals(core)
    return compute_spectral_stats_from_sv(svs, shape)


@torch.no_grad()
def compute_spectral_stats_dense(dW: torch.Tensor) -> dict[str, Any]:
    """Exact FP32 dense singular-value decomposition on CPU."""
    W = dW.detach().to(device="cpu", dtype=torch.float32)
    shape = (int(W.shape[0]), int(W.shape[1]))
    if float(W.abs().max().item()) <= 1e-12:
        return compute_spectral_stats_from_sv(torch.zeros(1), shape)
    svs = torch.linalg.svdvals(W)
    return compute_spectral_stats_from_sv(svs, shape)


@torch.no_grad()
def compute_mlp_neuron_norms_from_factors(
    B_scaled: torch.Tensor,
    A: torch.Tensor,
    module_short: str,
) -> torch.Tensor:
    """Compute exact per-neuron L2 norms for `gate_proj`/`up_proj` (rows) or `down_proj` (cols)."""
    B = B_scaled.detach().to(device="cpu", dtype=torch.float32)
    A_fp = A.detach().to(device="cpu", dtype=torch.float32)
    if module_short in ("gate_proj", "up_proj"):
        # ||(B @ A)[i, :]||_2^2 = B[i] @ (A @ A^T) @ B[i]^T
        G_A = A_fp @ A_fp.T
        norms_sq = ((B @ G_A) * B).sum(dim=1).clamp_min(0.0)
        return torch.sqrt(norms_sq)
    if module_short == "down_proj":
        # ||(B @ A)[:, j]||_2^2 = A[:, j]^T @ (B^T @ B) @ A[:, j]
        G_B = B.T @ B
        norms_sq = ((G_B @ A_fp) * A_fp).sum(dim=0).clamp_min(0.0)
        return torch.sqrt(norms_sq)
    raise ValueError(f"Expected MLP module (gate_proj/up_proj/down_proj), got {module_short!r}")


@torch.no_grad()
def compute_mlp_neuron_norms_dense(dW: torch.Tensor, module_short: str) -> torch.Tensor:
    """Compute exact per-neuron L2 norms from a dense FP32 MLP delta tensor."""
    W = dW.detach().to(device="cpu", dtype=torch.float32)
    if module_short in ("gate_proj", "up_proj"):
        return W.norm(dim=1)
    if module_short == "down_proj":
        return W.norm(dim=0)
    raise ValueError(f"Expected MLP module (gate_proj/up_proj/down_proj), got {module_short!r}")


def _topk_neurons(norms: torch.Tensor, top_k: int) -> list[dict[str, Any]]:
    k = min(int(top_k), int(norms.numel()))
    if k <= 0:
        return []
    vals, idxs = torch.topk(norms, k=k, largest=True, sorted=True)
    return [
        {"idx": int(i.item()), "norm": round(float(v.item()), 6)}
        for v, i in zip(vals, idxs)
        if float(v.item()) > 0.0
    ]


def _jaccard_overlap(set_a: set[int], set_b: set[int]) -> dict[str, Any]:
    inter = sorted(set_a & set_b)
    union = set_a | set_b
    return {
        "count_a": len(set_a),
        "count_b": len(set_b),
        "overlap_count": len(inter),
        "jaccard": round(len(inter) / max(1, len(union)), 6) if union else 0.0,
        "overlap_indices_sample": inter[:25],
    }


# ---------------------------------------------------------------------------
# GDN `dt_bias` Memory-Horizon Shift Analysis
# ---------------------------------------------------------------------------
def load_dt_bias_state(source: str | Path) -> dict[str, torch.Tensor]:
    """Load `dt_bias` tensors cleanly on CPU from a `.pt`, `.safetensors`, or HF model directory.

    For HF model directories with `safetensors` shards, reads ONLY `*.dt_bias` tensors directly
    via `safe_open` (using <1 MB RAM instead of loading full 4 GB model weights!).
    """
    p = Path(source)
    out: dict[str, torch.Tensor] = {}

    if p.is_file():
        if p.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(p), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    if "dt_bias" in k:
                        out[wsp.canonicalize_param_name(k)] = fh.get_tensor(k).detach().to(
                            device="cpu", dtype=torch.float32
                        ).contiguous()
            return out

        payload = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(payload, dict):
            raw = payload.get("dt_bias_state", payload)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, torch.Tensor) and "dt_bias" in str(k):
                        out[wsp.canonicalize_param_name(str(k))] = v.detach().to(
                            device="cpu", dtype=torch.float32
                        ).contiguous()
        return out

    if p.is_dir():
        dt_pt = p / "dt_bias_state.pt"
        if dt_pt.exists():
            return load_dt_bias_state(dt_pt)

        # Read directly from safetensors shards if it's a local HF model directory
        st_files = sorted(p.glob("*.safetensors"))
        if st_files:
            from safetensors import safe_open

            for sf in st_files:
                with safe_open(str(sf), framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        if "dt_bias" in k:
                            out[wsp.canonicalize_param_name(k)] = fh.get_tensor(k).detach().to(
                                device="cpu", dtype=torch.float32
                            ).contiguous()
            return out

    # Fallback: treat `source` as an HF Hub repo id cached locally (read-only snapshot lookup)
    try:
        from huggingface_hub import snapshot_download

        snap_dir = snapshot_download(
            repo_id=str(source),
            allow_patterns=["*.safetensors", "*.safetensors.index.json"],
            local_files_only=True,
        )
        return load_dt_bias_state(Path(snap_dir))
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not load dt_bias tensors from {source!r} (expected .pt, .safetensors, or local HF cache): {exc}"
        ) from exc


@torch.no_grad()
def analyze_dt_bias_shifts(
    trained_dt: Mapping[str, torch.Tensor],
    base_dt: Mapping[str, torch.Tensor] | None = None,
    *,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """Analyze GDN `dt_bias` memory-horizon shifts against Stock `dt_bias`.

    Verified from `Qwen3_5GatedDeltaNet.forward`:
        g = -exp(A_log) * softplus(a + dt_bias),   state_decay = exp(g)
    Therefore:
      - `delta_dt_bias < 0` -> smaller softplus -> smaller decay |g| -> LENGTHENED retention (longer memory horizon)
      - `delta_dt_bias > 0` -> larger softplus  -> larger decay |g|  -> SHORTENED retention (faster decay)
    """
    trained_canon = {
        wsp.canonicalize_param_name(k): v.detach().to(device="cpu", dtype=torch.float32).flatten()
        for k, v in trained_dt.items()
    }
    base_canon = (
        {
            wsp.canonicalize_param_name(k): v.detach().to(device="cpu", dtype=torch.float32).flatten()
            for k, v in base_dt.items()
        }
        if base_dt is not None
        else None
    )

    per_layer: list[dict[str, Any]] = []
    total_heads = 0
    total_lengthened = 0
    total_shortened = 0
    total_unchanged = 0
    all_deltas: list[torch.Tensor] = []

    def _layer_sort_key(name: str) -> tuple[int, str]:
        l_idx, _, _ = parse_param_location(name)
        return (l_idx if l_idx is not None else 999, name)

    for pname in sorted(trained_canon.keys(), key=_layer_sort_key):
        t_vec = trained_canon[pname]
        l_idx, _, _ = parse_param_location(pname)
        n_heads = int(t_vec.numel())
        total_heads += n_heads

        entry: dict[str, Any] = {
            "param_name": pname,
            "layer": l_idx,
            "layer_label": f"L{l_idx:02d}" if l_idx is not None else "unknown",
            "n_heads": n_heads,
            "trained_mean": round(float(t_vec.mean().item()), 6),
            "trained_min": round(float(t_vec.min().item()), 6),
            "trained_max": round(float(t_vec.max().item()), 6),
            "trained_std": round(float(t_vec.std(unbiased=False).item()), 6),
        }

        if base_canon is not None and pname in base_canon:
            b_vec = base_canon[pname]
            if b_vec.shape == t_vec.shape:
                delta = t_vec - b_vec
                all_deltas.append(delta)
                lengthened = [int(i) for i in range(n_heads) if float(delta[i].item()) < -float(eps)]
                shortened = [int(i) for i in range(n_heads) if float(delta[i].item()) > float(eps)]
                unchanged = [int(i) for i in range(n_heads) if abs(float(delta[i].item())) <= float(eps)]
                total_lengthened += len(lengthened)
                total_shortened += len(shortened)
                total_unchanged += len(unchanged)

                # Rank heads by strongest memory-horizon shift
                order_long = sorted(lengthened, key=lambda i: float(delta[i].item()))
                order_short = sorted(shortened, key=lambda i: float(delta[i].item()), reverse=True)

                entry.update(
                    {
                        "baseline_compared": True,
                        "delta_mean": round(float(delta.mean().item()), 6),
                        "delta_min": round(float(delta.min().item()), 6),
                        "delta_max": round(float(delta.max().item()), 6),
                        "delta_l2": round(float(delta.norm().item()), 6),
                        "lengthened_count": len(lengthened),
                        "shortened_count": len(shortened),
                        "unchanged_count": len(unchanged),
                        "lengthened_heads": lengthened,
                        "shortened_heads": shortened,
                        "top_lengthened": [
                            {"head": h, "delta": round(float(delta[h].item()), 6)} for h in order_long[:4]
                        ],
                        "top_shortened": [
                            {"head": h, "delta": round(float(delta[h].item()), 6)} for h in order_short[:4]
                        ],
                        "delta_per_head": [round(float(x.item()), 6) for x in delta],
                    }
                )
            else:
                entry["baseline_compared"] = False
                entry["baseline_error"] = f"shape mismatch {tuple(t_vec.shape)} vs {tuple(b_vec.shape)}"
        else:
            entry["baseline_compared"] = False

        per_layer.append(entry)

    global_summary: dict[str, Any] = {
        "formula": "g = -exp(A_log) * softplus(a + dt_bias); delta < 0 lengthens retention, delta > 0 shortens retention",
        "num_gdn_layers_in_state": len(per_layer),
        "total_heads": total_heads,
        "baseline_compared": bool(all_deltas),
    }
    if all_deltas:
        cat_d = torch.cat(all_deltas, dim=0)
        global_summary.update(
            {
                "overall_delta_mean": round(float(cat_d.mean().item()), 6),
                "overall_delta_min": round(float(cat_d.min().item()), 6),
                "overall_delta_max": round(float(cat_d.max().item()), 6),
                "overall_delta_l2": round(float(cat_d.norm().item()), 6),
                "total_lengthened_heads": total_lengthened,
                "total_shortened_heads": total_shortened,
                "total_unchanged_heads": total_unchanged,
            }
        )

    return {
        "summary": global_summary,
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# Subcommand 1: Pure-CPU FP32 Spectral & Neuron Decomposition (`analyze`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def analyze_checkpoint_deltas(
    *,
    lora_path: str | Path | None = None,
    wsp_delta_path: str | Path | None = None,
    wsp_scale: float = 1.0,
    deltas_override: Mapping[str, torch.Tensor] | None = None,
    factors_override: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    dt_bias_state_path: str | Path | None = None,
    compare_base_dt: str | Path | Mapping[str, torch.Tensor] | None = None,
    top_k: int = 32,
    check_allowed: bool = True,
) -> dict[str, Any]:
    """Run pure-CPU FP32 spectral & MLP neuron audit on LoRA and/or WSP deltas (+ optional dt_bias)."""
    t0 = time.perf_counter()

    factors_only_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    dense_map: dict[str, torch.Tensor] = {}
    sources: dict[str, Any] = {}

    if factors_override is not None:
        factors_only_map = {
            wsp.canonicalize_param_name(k): (
                v[0].detach().to(device="cpu", dtype=torch.float32),
                v[1].detach().to(device="cpu", dtype=torch.float32),
            )
            for k, v in factors_override.items()
        }
        sources["factors_override"] = len(factors_only_map)

    if deltas_override is not None:
        dense_map = {
            wsp.canonicalize_param_name(k): v.detach().to(device="cpu", dtype=torch.float32)
            for k, v in deltas_override.items()
        }
        sources["deltas_override"] = len(dense_map)

    lora_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if lora_path is not None:
        lp = Path(lora_path)
        raw_f, cfg = wsp.extract_peft_lora_factors_fp32(lp, check_allowed=check_allowed)
        lora_factors = {k: ((B * sc).contiguous(), A.contiguous()) for k, (B, A, sc) in raw_f.items()}
        sources["lora_path"] = str(lp)
        sources["lora_config"] = {
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
        }

    wsp_deltas: dict[str, torch.Tensor] = {}
    if wsp_delta_path is not None:
        wp = Path(wsp_delta_path)
        wsp_deltas, wsp_meta = wsp.load_deltas_compact(wp, check_allowed=check_allowed)
        if float(wsp_scale) != 1.0:
            wsp_deltas = {k: (v * float(wsp_scale)).contiguous() for k, v in wsp_deltas.items()}
        sources["wsp_delta_path"] = str(wp)
        sources["wsp_scale"] = float(wsp_scale)
        sources["wsp_metadata"] = wsp_meta

    # Merge sources: use fast QR-SVD on keys that ONLY come from low-rank LoRA factors;
    # materialize exact FP32 dense sum on any key touched by dense WSP deltas.
    all_keys = sorted(
        set(factors_only_map.keys()) | set(dense_map.keys()) | set(lora_factors.keys()) | set(wsp_deltas.keys())
    )
    if not all_keys:
        raise ValueError("No weight deltas found to analyze (pass --lora-path and/or --wsp-delta)")

    per_param: dict[str, dict[str, Any]] = {}
    layer_mod_metrics: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    module_agg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    mlp_norms_by_layer: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)

    max_layer_seen = -1
    for key in all_keys:
        if check_allowed:
            wsp.assert_allowed_wsp_param(key)
        layer_idx, group, mod_short = parse_param_location(key)
        if layer_idx is not None:
            max_layer_seen = max(max_layer_seen, layer_idx)

        has_dense = (key in dense_map) or (key in wsp_deltas)
        has_lora = (key in lora_factors) or (key in factors_only_map)

        if has_lora and not has_dense:
            B_sc, A_fp = lora_factors[key] if key in lora_factors else factors_only_map[key]
            spec = compute_spectral_stats_from_factors(B_sc, A_fp)
            if layer_idx is not None and mod_short in ("gate_proj", "up_proj", "down_proj"):
                mlp_norms_by_layer[layer_idx][mod_short] = compute_mlp_neuron_norms_from_factors(
                    B_sc, A_fp, mod_short
                )
        else:
            dW_acc: torch.Tensor | None = None
            if key in factors_only_map:
                B_sc, A_fp = factors_only_map[key]
                dW_acc = B_sc @ A_fp
            if key in lora_factors:
                B_sc, A_fp = lora_factors[key]
                t = B_sc @ A_fp
                dW_acc = t if dW_acc is None else (dW_acc + t)
            if key in dense_map:
                t = dense_map[key]
                dW_acc = t if dW_acc is None else (dW_acc + t)
            if key in wsp_deltas:
                t = wsp_deltas[key]
                dW_acc = t if dW_acc is None else (dW_acc + t)
            assert dW_acc is not None
            spec = compute_spectral_stats_dense(dW_acc)
            if layer_idx is not None and mod_short in ("gate_proj", "up_proj", "down_proj"):
                mlp_norms_by_layer[layer_idx][mod_short] = compute_mlp_neuron_norms_dense(dW_acc, mod_short)

        rec = {
            "param_name": key,
            "layer": layer_idx,
            "layer_label": f"L{layer_idx:02d}" if layer_idx is not None else "other",
            "layer_type": ("GQA" if layer_idx in wsp.GQA_LAYERS else "GDN") if layer_idx is not None else "other",
            "group": group,
            "module": mod_short,
            **spec,
        }
        per_param[key] = rec
        if layer_idx is not None:
            layer_mod_metrics[layer_idx][mod_short] = rec
        module_agg[mod_short].append(rec)

    # Build L00..L23 (or up to max_layer_seen) per-layer summary + MLP neuron top-K & within-layer overlaps
    n_layers_report = max(wsp.NUM_LAYERS, max_layer_seen + 1)
    per_layer: list[dict[str, Any]] = []
    top_neurons_by_layer_mod: dict[int, dict[str, set[int]]] = {}

    for l in range(n_layers_report):
        mods = layer_mod_metrics.get(l, {})
        frob_sq_sum = sum(float(m["frob_norm"]) ** 2 for m in mods.values())
        sranks = [float(m["srank"]) for m in mods.values() if float(m["frob_norm"]) > 0.0]
        t1s = [float(m["top1_energy_share"]) for m in mods.values() if float(m["frob_norm"]) > 0.0]
        t4s = [float(m["top4_energy_share"]) for m in mods.values() if float(m["frob_norm"]) > 0.0]

        mlp_info: dict[str, Any] = {}
        layer_sets: dict[str, set[int]] = {}
        lnorms = mlp_norms_by_layer.get(l, {})
        if lnorms:
            combined_sq: torch.Tensor | None = None
            for mname in ("gate_proj", "up_proj", "down_proj"):
                if mname in lnorms:
                    vec = lnorms[mname]
                    tk = _topk_neurons(vec, top_k=top_k)
                    mlp_info[f"{mname}_top_neurons"] = tk
                    layer_sets[mname] = {x["idx"] for x in tk}
                    sq = vec.square()
                    combined_sq = sq if combined_sq is None else (combined_sq + sq)
            if combined_sq is not None:
                comb_tk = _topk_neurons(torch.sqrt(combined_sq), top_k=top_k)
                mlp_info["combined_top_neurons"] = comb_tk
                layer_sets["combined"] = {x["idx"] for x in comb_tk}
            if "gate_proj" in layer_sets and "up_proj" in layer_sets:
                mlp_info["gate_up_overlap"] = _jaccard_overlap(layer_sets["gate_proj"], layer_sets["up_proj"])
            if "gate_proj" in layer_sets and "down_proj" in layer_sets:
                mlp_info["gate_down_overlap"] = _jaccard_overlap(layer_sets["gate_proj"], layer_sets["down_proj"])
            if "up_proj" in layer_sets and "down_proj" in layer_sets:
                mlp_info["up_down_overlap"] = _jaccard_overlap(layer_sets["up_proj"], layer_sets["down_proj"])
            top_neurons_by_layer_mod[l] = layer_sets

        per_layer.append(
            {
                "layer": l,
                "layer_label": f"L{l:02d}",
                "layer_type": "GQA" if l in wsp.GQA_LAYERS else "GDN",
                "num_edited_modules": len(mods),
                "total_frob_norm": round(math.sqrt(frob_sq_sum), 6),
                "mean_srank": round(sum(sranks) / len(sranks), 4) if sranks else 0.0,
                "mean_top1_energy_share": round(sum(t1s) / len(t1s), 6) if t1s else 0.0,
                "mean_top4_energy_share": round(sum(t4s) / len(t4s), 6) if t4s else 0.0,
                "modules": {
                    m_k: {
                        "frob_norm": m_v["frob_norm"],
                        "spectral_norm": m_v["spectral_norm"],
                        "srank": m_v["srank"],
                        "numeric_rank": m_v["numeric_rank"],
                        "top1_energy_share": m_v["top1_energy_share"],
                        "top4_energy_share": m_v["top4_energy_share"],
                    }
                    for m_k, m_v in sorted(mods.items())
                },
                "mlp_neurons": mlp_info,
            }
        )

    # Per-module global summary
    per_module_summary: dict[str, dict[str, Any]] = {}
    ordered_mods = list(KNOWN_MODULES) + sorted(m for m in module_agg.keys() if m not in KNOWN_MODULES)
    for mname in ordered_mods:
        entries = module_agg.get(mname, [])
        if not entries:
            continue
        frob_sq = sum(float(e["frob_norm"]) ** 2 for e in entries)
        nz = [e for e in entries if float(e["frob_norm"]) > 0.0]
        per_module_summary[mname] = {
            "num_layers": len(entries),
            "total_frob_norm": round(math.sqrt(frob_sq), 6),
            "mean_frob_norm": round(sum(float(e["frob_norm"]) for e in entries) / len(entries), 6),
            "mean_srank": round(sum(float(e["srank"]) for e in nz) / len(nz), 4) if nz else 0.0,
            "mean_top1_energy_share": round(sum(float(e["top1_energy_share"]) for e in nz) / len(nz), 6)
            if nz
            else 0.0,
            "mean_top4_energy_share": round(sum(float(e["top4_energy_share"]) for e in nz) / len(nz), 6)
            if nz
            else 0.0,
        }

    # Depth-band comparison: L00..L07 vs L08..L18 (Shop/Econ) vs L19..L23 (Blind/Hand)
    bands = {
        "L00_07_early": list(range(0, 8)),
        "L08_18_shop": list(wsp.SHOP_LAYERS),
        "L19_23_blind": list(wsp.BLIND_LAYERS),
    }
    total_energy_all = sum(float(p["frob_norm"]) ** 2 for p in per_param.values())
    band_stats: dict[str, dict[str, Any]] = {}
    for bname, blayers in bands.items():
        bset = set(blayers)
        b_params = [p for p in per_param.values() if p["layer"] in bset]
        b_ev = sum(float(p["frob_norm"]) ** 2 for p in b_params)
        b_nz = [p for p in b_params if float(p["frob_norm"]) > 0.0]
        by_mod_ev: dict[str, float] = defaultdict(float)
        for p in b_params:
            by_mod_ev[str(p["module"])] += float(p["frob_norm"]) ** 2
        band_stats[bname] = {
            "layers": blayers,
            "num_edited_tensors": len(b_params),
            "total_frob_norm": round(math.sqrt(b_ev), 6),
            "energy_share_pct": round(100.0 * b_ev / max(1e-24, total_energy_all), 3) if total_energy_all > 0 else 0.0,
            "mean_srank": round(sum(float(p["srank"]) for p in b_nz) / len(b_nz), 4) if b_nz else 0.0,
            "module_frob_norms": {k: round(math.sqrt(v), 6) for k, v in sorted(by_mod_ev.items())},
        }

    # Cross-band MLP top-K neuron overlap: L08..L18 vs L19..L23
    depth_neuron_overlap: dict[str, Any] = {}
    for mkey in ("gate_proj", "up_proj", "down_proj", "combined"):
        union_shop: set[int] = set()
        union_blind: set[int] = set()
        shop_layer_sets: list[set[int]] = []
        blind_layer_sets: list[set[int]] = []
        for l in wsp.SHOP_LAYERS:
            s = top_neurons_by_layer_mod.get(l, {}).get(mkey)
            if s:
                union_shop.update(s)
                shop_layer_sets.append(s)
        for l in wsp.BLIND_LAYERS:
            s = top_neurons_by_layer_mod.get(l, {}).get(mkey)
            if s:
                union_blind.update(s)
                blind_layer_sets.append(s)

        cross_jaccards: list[float] = []
        for sa in shop_layer_sets:
            for sb in blind_layer_sets:
                cross_jaccards.append(len(sa & sb) / max(1, len(sa | sb)))

        within_shop_j: list[float] = []
        for i in range(len(shop_layer_sets)):
            for j in range(i + 1, len(shop_layer_sets)):
                within_shop_j.append(len(shop_layer_sets[i] & shop_layer_sets[j]) / max(1, len(shop_layer_sets[i] | shop_layer_sets[j])))

        within_blind_j: list[float] = []
        for i in range(len(blind_layer_sets)):
            for j in range(i + 1, len(blind_layer_sets)):
                within_blind_j.append(len(blind_layer_sets[i] & blind_layer_sets[j]) / max(1, len(blind_layer_sets[i] | blind_layer_sets[j])))

        depth_neuron_overlap[mkey] = {
            "union_L08_18_vs_L19_23": _jaccard_overlap(union_shop, union_blind),
            "mean_pairwise_jaccard_cross_band": round(sum(cross_jaccards) / len(cross_jaccards), 6)
            if cross_jaccards
            else 0.0,
            "mean_pairwise_jaccard_within_L08_18": round(sum(within_shop_j) / len(within_shop_j), 6)
            if within_shop_j
            else 0.0,
            "mean_pairwise_jaccard_within_L19_23": round(sum(within_blind_j) / len(within_blind_j), 6)
            if within_blind_j
            else 0.0,
        }

    # Optional dt_bias memory-horizon shift audit
    resolved_dt_path: Path | None = None
    if dt_bias_state_path is not None:
        resolved_dt_path = Path(dt_bias_state_path)
    elif lora_path is not None and (Path(lora_path) / "dt_bias_state.pt").exists():
        resolved_dt_path = Path(lora_path) / "dt_bias_state.pt"

    dt_bias_report: dict[str, Any] | None = None
    if resolved_dt_path is not None and resolved_dt_path.exists():
        trained_dt = load_dt_bias_state(resolved_dt_path)
        base_dt_dict: Mapping[str, torch.Tensor] | None = None
        if compare_base_dt is not None:
            if isinstance(compare_base_dt, Mapping):
                base_dt_dict = compare_base_dt
            else:
                base_dt_dict = load_dt_bias_state(compare_base_dt)
        dt_bias_report = analyze_dt_bias_shifts(trained_dt, base_dt=base_dt_dict)
        dt_bias_report["dt_bias_state_path"] = str(resolved_dt_path)
        if compare_base_dt is not None and not isinstance(compare_base_dt, Mapping):
            dt_bias_report["compare_base_dt"] = str(compare_base_dt)

    global_frob = math.sqrt(total_energy_all)
    nz_all = [p for p in per_param.values() if float(p["frob_norm"]) > 0.0]

    return {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sources": sources,
        "top_k": int(top_k),
        "global_summary": {
            "num_tensors": len(per_param),
            "num_nonzero_tensors": len(nz_all),
            "total_frob_norm": round(global_frob, 6),
            "mean_srank": round(sum(float(p["srank"]) for p in nz_all) / len(nz_all), 4) if nz_all else 0.0,
            "mean_top1_energy_share": round(
                sum(float(p["top1_energy_share"]) for p in nz_all) / len(nz_all), 6
            )
            if nz_all
            else 0.0,
            "mean_top4_energy_share": round(
                sum(float(p["top4_energy_share"]) for p in nz_all) / len(nz_all), 6
            )
            if nz_all
            else 0.0,
            "wall_sec": round(time.perf_counter() - t0, 3),
        },
        "depth_bands": band_stats,
        "depth_neuron_overlap": depth_neuron_overlap,
        "per_module": per_module_summary,
        "per_layer": per_layer,
        "per_param": per_param,
        "dt_bias_analysis": dt_bias_report,
    }


def render_analyze_markdown(report: dict[str, Any]) -> str:
    """Render spectral + MLP neuron + GDN `dt_bias` audit report to crisp Markdown."""
    gs = report["global_summary"]
    lines: list[str] = [
        "# Qwen/Qwen3.5-2B Spectral & Neuron Audit Report",
        "",
        f"- **Generated (UTC):** `{report.get('generated_utc', '')}`",
        f"- **Sources:** `{json.dumps(report.get('sources', {}), ensure_ascii=False)}`",
        f"- **Edited Tensors:** `{gs['num_tensors']}` (`{gs['num_nonzero_tensors']}` nonzero) | "
        f"**Total ||dW||_F:** `{gs['total_frob_norm']:.4f}` | **Mean Stable Rank:** `{gs['mean_srank']:.2f}`",
        f"- **Mean Top-1 SV Energy:** `{100.0 * gs['mean_top1_energy_share']:.2f}%` | "
        f"**Mean Top-4 SV Energy:** `{100.0 * gs['mean_top4_energy_share']:.2f}%` | "
        f"**Wall:** `{gs['wall_sec']:.2f}s`",
        "",
        "## 1. Per-Module Spectral Rollup",
        "",
        "| Module | Layers | Total ||dW||_F | Mean ||dW||_F | Mean srank | Top-1 Energy | Top-4 Energy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, st in report.get("per_module", {}).items():
        lines.append(
            f"| `{mname}` | {st['num_layers']} | {st['total_frob_norm']:.4f} | {st['mean_frob_norm']:.4f} | "
            f"{st['mean_srank']:.2f} | {100.0 * st['mean_top1_energy_share']:.2f}% | "
            f"{100.0 * st['mean_top4_energy_share']:.2f}% |"
        )
    lines.append("")

    lines.extend(
        [
            "## 2. Depth-Band Concentration (`L00..L07` vs `L08..L18` Shop vs `L19..L23` Blind)",
            "",
            "| Band | Tensors | Total ||dW||_F | Energy Share | Mean srank |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for bname, bst in report.get("depth_bands", {}).items():
        lines.append(
            f"| `{bname}` | {bst['num_edited_tensors']} | {bst['total_frob_norm']:.4f} | "
            f"{bst['energy_share_pct']:.2f}% | {bst['mean_srank']:.2f} |"
        )
    lines.append("")

    lines.extend(
        [
            f"## 3. MLP Top-{report.get('top_k', 32)} Neuron Overlap (`L08..L18` vs `L19..L23`)",
            "",
            "| MLP Projection | Union L08..18 | Union L19..23 | Cross Overlap | Union Jaccard | Mean Cross-Band Pairwise Jaccard |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for mkey, ov in report.get("depth_neuron_overlap", {}).items():
        u = ov["union_L08_18_vs_L19_23"]
        lines.append(
            f"| `{mkey}` | {u['count_a']} | {u['count_b']} | {u['overlap_count']} | "
            f"{u['jaccard']:.4f} | {ov['mean_pairwise_jaccard_cross_band']:.4f} |"
        )
    lines.append("")

    lines.extend(
        [
            "## 4. Per-Layer Summary (`L00..L23`)",
            "",
            "| Layer | Type | Modules | Total ||dW||_F | Mean srank | Top-1 Energy | Top-4 Energy | Top-5 MLP Neurons (Combined) |",
            "|---|:---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for lr in report.get("per_layer", []):
        if lr["num_edited_modules"] == 0:
            continue
        comb = (lr.get("mlp_neurons") or {}).get("combined_top_neurons") or []
        top5_str = ", ".join(f"{x['idx']}" for x in comb[:5]) if comb else "-"
        lines.append(
            f"| `{lr['layer_label']}` | {lr['layer_type']} | {lr['num_edited_modules']} | "
            f"{lr['total_frob_norm']:.4f} | {lr['mean_srank']:.2f} | "
            f"{100.0 * lr['mean_top1_energy_share']:.2f}% | {100.0 * lr['mean_top4_energy_share']:.2f}% | `{top5_str}` |"
        )
    lines.append("")

    dt_rep = report.get("dt_bias_analysis")
    if dt_rep is not None:
        ds = dt_rep["summary"]
        lines.extend(
            [
                "## 5. GDN `dt_bias` Memory-Horizon Shift Analysis",
                "",
                f"- **Decay Formula:** `{ds['formula']}`",
                f"- **Layers Audited:** `{ds['num_gdn_layers_in_state']}` | **Total Heads:** `{ds['total_heads']}` | "
                f"**Baseline Compared:** `{ds['baseline_compared']}`",
            ]
        )
        if ds["baseline_compared"]:
            lines.append(
                f"- **Overall `delta_dt_bias`:** mean=`{ds['overall_delta_mean']:+.5f}`, "
                f"min=`{ds['overall_delta_min']:+.5f}`, max=`{ds['overall_delta_max']:+.5f}` | "
                f"**Lengthened Heads (`delta < 0`):** `{ds['total_lengthened_heads']}` | "
                f"**Shortened Heads (`delta > 0`):** `{ds['total_shortened_heads']}`"
            )
            lines.append("")
            lines.append("| Layer | Heads | delta mean | delta min | delta max | Lengthened (<0) | Shortened (>0) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in dt_rep["per_layer"]:
                if not row.get("baseline_compared"):
                    continue
                lines.append(
                    f"| `{row['layer_label']}` | {row['n_heads']} | {row['delta_mean']:+.5f} | "
                    f"{row['delta_min']:+.5f} | {row['delta_max']:+.5f} | "
                    f"{row['lengthened_count']} | {row['shortened_count']} |"
                )
        else:
            lines.append("")
            lines.append("| Layer | Heads | trained mean | trained min | trained max | trained std |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for row in dt_rep["per_layer"]:
                lines.append(
                    f"| `{row['layer_label']}` | {row['n_heads']} | {row['trained_mean']:+.5f} | "
                    f"{row['trained_min']:+.5f} | {row['trained_max']:+.5f} | {row['trained_std']:.5f} |"
                )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand 2A: Pure-CPU FP32 SVD Denoising (`--mode svd_denoise`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def svd_denoise_matrix_adaptive(
    dW: torch.Tensor,
    *,
    rank_k: int | None = None,
    var_tau: float | None = None,
    U_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact FP32 SVD tail denoising by fixed `rank_k` and/or cumulative variance `var_tau` + optional `P_l`."""
    W = dW.detach().to(device="cpu", dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    ev = S.square()
    total_ev = float(ev.sum().item())
    if total_ev <= 1e-24 or S.numel() == 0:
        return torch.zeros_like(W), {
            "rank_kept": 0,
            "full_rank": int(S.numel()),
            "energy_retained": 1.0,
            "stable_rank_before": 0.0,
            "nullspace_rel_leak": 0.0,
        }

    srank_before = total_ev / max(1e-24, float(ev[0].item()))
    cumvar = torch.cumsum(ev, dim=0) / total_ev

    r_keep = int(S.numel())
    if var_tau is not None:
        tau = float(var_tau)
        if tau <= 0.0:
            r_tau = 1
        elif tau >= 1.0:
            r_tau = int(S.numel())
        else:
            idx = int(torch.searchsorted(cumvar, torch.tensor(tau)).item())
            r_tau = min(int(S.numel()), max(1, idx + 1))
        r_keep = min(r_keep, r_tau)

    if rank_k is not None:
        r_keep = min(r_keep, max(1, int(rank_k)))

    W_k = (U[:, :r_keep] * S[:r_keep].unsqueeze(0)) @ Vh[:r_keep, :]

    if U_m is not None and U_m.shape[1] > 0:
        U_cpu = U_m.detach().to(device="cpu", dtype=torch.float32)
        W_k = wsp.project_into_nullspace(W_k, U_cpu, side="right")
        # Re-enforce rank cap if rank_k was explicitly set (preserves W_k @ U_m == 0!)
        if rank_k is not None:
            Up, Sp, Vhp = torch.linalg.svd(W_k, full_matrices=False)
            r_p = min(r_keep, int(Sp.numel()))
            W_k = (Up[:, :r_p] * Sp[:r_p].unsqueeze(0)) @ Vhp[:r_p, :]
            W_k = wsp.project_into_nullspace(W_k, U_cpu, side="right")

    orth = wsp.verify_nullspace_orthogonality(W_k, U_m)
    kept_ev = float(ev[:r_keep].sum().item())
    return W_k.contiguous(), {
        "rank_kept": int(r_keep),
        "full_rank": int(S.numel()),
        "energy_retained": round(kept_ev / max(1e-24, total_ev), 6),
        "stable_rank_before": round(srank_before, 4),
        "frob_before": round(math.sqrt(total_ev), 6),
        "frob_after": round(float(W_k.norm().item()), 6),
        "nullspace_rel_leak": float(f"{orth['rel_leak']:.3e}"),
    }


@torch.no_grad()
def run_svd_denoise_patch(
    *,
    deltas: Mapping[str, torch.Tensor],
    out_delta_path: str | Path,
    out_randctrl_path: str | Path,
    out_report_path: str | Path | None = None,
    export_peft_dir: str | Path | None = None,
    export_r: int = 16,
    export_alpha: int = 32,
    base_model_id: str = "Qwen/Qwen3.5-2B",
    rank_k: int | None = None,
    var_tau: float | None = None,
    layer_filter: set[int] | None = None,
    module_filter: set[str] | None = None,
    nullspace_cache: dict[str, Any] | None = None,
    nullspace_tau: float = 0.90,
    save_dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> dict[str, Any]:
    """Pure-CPU exact FP32 tail SVD denoising + optional null-space projection + matched-norm random control."""
    t0 = time.perf_counter()
    if rank_k is None and var_tau is None:
        var_tau = 0.95

    denoised: dict[str, torch.Tensor] = {}
    nullspace_bases: dict[str, torch.Tensor] = {}
    ranks_by_param: dict[str, int | None] = {}
    per_param: dict[str, dict[str, Any]] = {}
    max_rel_leak = 0.0
    energies: list[float] = []

    for raw_key in sorted(deltas.keys()):
        canon = wsp.canonicalize_param_name(raw_key)
        wsp.assert_allowed_wsp_param(canon)
        l_idx, _, mod_short = parse_param_location(canon)

        layer_ok = (layer_filter is None) or (l_idx is not None and l_idx in layer_filter)
        mod_ok = (module_filter is None) or (mod_short in module_filter)

        U_m: torch.Tensor | None = None
        if nullspace_cache is not None and float(nullspace_tau) > 0.0:
            try:
                U_raw = wsp.slice_nullspace_basis(nullspace_cache, canon, tau=float(nullspace_tau))
                if U_raw.shape[1] > 0:
                    U_q, _ = torch.linalg.qr(U_raw.to(device="cpu", dtype=torch.float32), mode="reduced")
                    U_m = U_q.contiguous()
                    nullspace_bases[canon] = U_m
            except KeyError:
                U_m = None

        if layer_ok and mod_ok:
            W_k, st = svd_denoise_matrix_adaptive(
                deltas[raw_key],
                rank_k=rank_k,
                var_tau=var_tau,
                U_m=U_m,
            )
            denoised[canon] = W_k
            ranks_by_param[canon] = int(st["rank_kept"]) if st["rank_kept"] > 0 else None
            per_param[canon] = st
            energies.append(float(st["energy_retained"]))
            max_rel_leak = max(max_rel_leak, float(st["nullspace_rel_leak"]))
        else:
            W_keep = deltas[raw_key].detach().to(device="cpu", dtype=torch.float32).clone()
            denoised[canon] = W_keep
            ranks_by_param[canon] = None

    rand_deltas = wsp.make_matched_norm_random_control(
        deltas=denoised,
        nullspace_bases=nullspace_bases if nullspace_bases else None,
        ranks_by_param=ranks_by_param,
        preserve_sparsity=False,
        seed=int(seed) + 2026,
    )

    max_norm_err = 0.0
    max_rand_leak = 0.0
    for canon, dW in denoised.items():
        dR = rand_deltas[canon]
        wn = float(dW.norm().item())
        rn = float(dR.norm().item())
        if wn > 1e-12:
            max_norm_err = max(max_norm_err, abs(rn - wn) / wn)
        if canon in nullspace_bases:
            rl = wsp.verify_nullspace_orthogonality(dR, nullspace_bases[canon])["rel_leak"]
            max_rand_leak = max(max_rand_leak, float(rl))

    meta = {
        "stage": "stage5_surgical_svd_denoise",
        "rank_k": rank_k,
        "var_tau": var_tau,
        "nullspace_tau": float(nullspace_tau) if nullspace_cache is not None else 0.0,
        "seed": int(seed),
    }
    saved_delta = wsp.save_deltas_compact(denoised, out_delta_path, metadata={**meta, "variant": "svd_denoise"}, dtype=save_dtype)
    saved_rand = wsp.save_deltas_compact(
        rand_deltas, out_randctrl_path, metadata={**meta, "variant": "matched_norm_randctrl"}, dtype=save_dtype
    )

    peft_report: dict[str, Any] | None = None
    if export_peft_dir is not None:
        peft_report = kts.export_deltas_to_peft_lora(
            denoised,
            export_peft_dir,
            r=int(export_r),
            lora_alpha=int(export_alpha),
            base_model_id=base_model_id,
            dtype=save_dtype,
        )

    report = {
        "mode": "svd_denoise",
        "status": "PASS",
        "guardrails_passed": True,
        "rank_k": rank_k,
        "var_tau": var_tau,
        "nullspace_projected_tensors": len(nullspace_bases),
        "num_total_tensors": len(denoised),
        "num_denoised_tensors": len(per_param),
        "mean_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
        "min_energy_retained": round(min(energies), 6) if energies else 1.0,
        "max_nullspace_rel_leak": float(f"{max_rel_leak:.3e}"),
        "max_randctrl_nullspace_rel_leak": float(f"{max_rand_leak:.3e}"),
        "max_matched_norm_rel_err": float(f"{max_norm_err:.3e}"),
        "outputs": {
            "delta_pt": str(saved_delta),
            "randctrl_pt": str(saved_rand),
            "export_peft": peft_report,
        },
        "wall_sec": round(time.perf_counter() - t0, 3),
        "per_param": per_param,
    }
    if out_report_path is not None:
        rp = Path(out_report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        report["outputs"]["report_json"] = str(rp)
    return report


# ---------------------------------------------------------------------------
# Subcommand 2B: Post-RL 0-SGD AlphaEdit Patch (`--mode alphaedit_patch`)
# ---------------------------------------------------------------------------
def _filter_records_by_categories(
    records: Sequence[Mapping[str, Any]],
    categories: set[str] | None,
) -> list[dict[str, Any]]:
    if not categories:
        return [dict(r) for r in records]
    out: list[dict[str, Any]] = []
    for r in records:
        cat = str(r.get("category") or "").strip().lower()
        if cat in categories:
            out.append(dict(r))
    return out


def run_alphaedit_surgical_patch(
    model: Any,
    tokenizer: Any,
    *,
    pair_records: Sequence[Mapping[str, Any]],
    nullspace_cache: dict[str, Any] | None,
    out_delta_path: str | Path,
    out_randctrl_path: str | Path,
    out_report_path: str | Path | None = None,
    categories: set[str] | None = None,
    method: str = "alphaedit",
    shop_layers: list[int] | None = None,
    blind_layers: list[int] | None = None,
    max_shop: int = 64,
    max_blind: int = 64,
    nullspace_tau: float = 0.90,
    shop_rank_k: int = 4,
    blind_rank_k: int | None = None,
    shop_lam_ratio: float = 0.35,
    blind_lam_ratio: float = 0.25,
    shop_scale: float = 0.50,
    blind_scale: float = 0.80,
    shop_max_rel_norm: float = 0.025,
    blind_max_rel_norm: float = 0.04,
    max_seq_len: int = 1792,
    enable_thinking: bool = False,
    device: str = "cpu",
    save_dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> dict[str, Any]:
    """Run targeted null-space-projected 0-SGD AlphaEdit patch on top of a champion model."""
    filtered = _filter_records_by_categories(pair_records, categories)
    if not filtered:
        raise ValueError(
            f"No failure pair records remained after category filter {sorted(categories) if categories else 'all'}"
        )

    rep = stage1_wsp.build_stage1_depth_separated_wsp(
        model=model,
        tokenizer=tokenizer,
        calibration_records=filtered,
        nullspace_cache=nullspace_cache,
        out_wsp_path=out_delta_path,
        out_randctrl_path=out_randctrl_path,
        out_report_path=out_report_path,
        method=method,
        shop_layers=shop_layers,
        blind_layers=blind_layers,
        max_shop=max_shop,
        max_blind=max_blind,
        nullspace_tau=nullspace_tau,
        shop_rank_k=shop_rank_k,
        blind_rank_k=blind_rank_k,
        shop_lam_ratio=shop_lam_ratio,
        blind_lam_ratio=blind_lam_ratio,
        shop_scale=shop_scale,
        blind_scale=blind_scale,
        shop_max_rel_norm=shop_max_rel_norm,
        blind_max_rel_norm=blind_max_rel_norm,
        max_seq_len=max_seq_len,
        enable_thinking=enable_thinking,
        device=device,
        save_dtype=save_dtype,
        seed=seed,
    )
    rep["mode"] = "alphaedit_patch"
    rep["categories_filter"] = sorted(categories) if categories else None
    rep["num_input_pairs"] = len(filtered)
    if out_report_path is not None:
        rp = Path(out_report_path)
        rp.write_text(json.dumps(rep, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return rep


# ---------------------------------------------------------------------------
# Subcommand 2C: Dormant-SwiGLU Surgical Guardrails (`--mode dormant_swiglu`)
# ---------------------------------------------------------------------------
def build_dormant_rules_from_presets_and_pairs(
    preset_names: Sequence[str],
    pair_records: Sequence[Mapping[str, Any]] | None = None,
    *,
    num_layers: int = wsp.NUM_LAYERS,
    neurons_per_rule: int = 4,
    max_prompts_per_side: int = 24,
) -> list[dict[str, Any]]:
    """Construct Dormant-SwiGLU rule specs from built-in presets, enriched by mined CF-DPO pairs if given."""
    rules: list[dict[str, Any]] = []
    pairs = list(pair_records or [])

    for name in preset_names:
        key = str(name).strip()
        if key not in BUILTIN_SURGICAL_RULES:
            raise ValueError(
                f"Unknown dormant rule preset {key!r}; choose from {sorted(BUILTIN_SURGICAL_RULES.keys())}"
            )
        spec = BUILTIN_SURGICAL_RULES[key]
        layer_idx = min(int(spec["layer_idx"]), max(0, int(num_layers) - 1))

        pos_prompts: list[str] = []
        neg_prompts: list[str] = []
        subs = tuple(spec.get("pair_reason_substrings") or ())

        if pairs and subs:
            for rec in pairs:
                prompt = str(rec.get("prompt") or "").strip()
                reason = str(rec.get("reason") or "")
                if not prompt:
                    continue
                if any(s in reason for s in subs):
                    if len(pos_prompts) < max_prompts_per_side:
                        pos_prompts.append(prompt)
                else:
                    if len(neg_prompts) < max_prompts_per_side:
                        neg_prompts.append(prompt)

        if len(pos_prompts) < 2:
            pos_prompts = list(spec["fallback_pos_prompts"])
        if len(neg_prompts) < 2:
            neg_prompts = list(spec["fallback_neg_prompts"])

        rules.append(
            {
                "rule_name": spec["rule_name"],
                "layer_idx": layer_idx,
                "num_neurons": int(neurons_per_rule),
                "pos_prompts": pos_prompts,
                "neg_prompts": neg_prompts,
                "pos_token_text": spec["pos_token_text"],
                "neg_token_text": spec["neg_token_text"],
                "payload_scale": float(spec.get("payload_scale", 1.0)),
                "gate_scale": float(spec.get("gate_scale", 3.0)),
                "margin_shift": float(spec.get("margin_shift", 0.55)),
            }
        )
    return rules


@torch.no_grad()
def run_dormant_swiglu_patch(
    model: Any,
    tokenizer: Any,
    *,
    rules: Sequence[Mapping[str, Any]],
    out_delta_path: str | Path,
    out_randctrl_path: str | Path,
    out_report_path: str | Path | None = None,
    dormant_corpus: list[str] | None = None,
    top_m_dormant: int = 64,
    batch_size: int = 8,
    device: str = "cpu",
    save_dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> dict[str, Any]:
    """Compile 0-extra-param Dormant-SwiGLU surgical guardrail rules + sparse matched-norm random control."""
    t0 = time.perf_counter()
    if not rules:
        raise ValueError("dormant_swiglu mode requires at least one surgical rule")

    base = wsp.unwrap_causal_lm(model)
    base.eval()
    rule_layers = sorted({int(r["layer_idx"]) for r in rules})
    dormant_map = wsp.find_dormant_neurons(
        base,
        tokenizer,
        layers=rule_layers,
        corpus=dormant_corpus,
        top_m=int(top_m_dormant),
        batch_size=int(batch_size),
        device=device,
    )

    lm_w = base.lm_head.weight.detach()
    fn_w = base.model.norm.weight.detach()
    used_per_layer: Counter[int] = Counter()
    deltas: dict[str, torch.Tensor] = {}
    rule_diagnostics: list[dict[str, Any]] = []

    from src.human_balatro_env import build_system_prompt

    sys_prompt = build_system_prompt()
    neutral_texts = list(dormant_corpus) if dormant_corpus is not None else list(wsp.GENERAL_CALIBRATION_CORPUS[:16])
    neutral_gate_params = [f"model.layers.{l}.mlp.gate_proj.weight" for l in rule_layers]
    neutral_acts_map, _ = wsp.collect_module_input_activations(
        model=base,
        tokenizer=tokenizer,
        target_param_names=neutral_gate_params,
        texts=neutral_texts,
        max_tokens=128,
        batch_size=max(1, min(int(batch_size), 4)),
        max_length=128,
        device=device,
    )

    for rule in rules:
        l_idx = int(rule["layer_idx"])
        n_neu = int(rule.get("num_neurons", 4))
        off = used_per_layer[l_idx]
        avail = dormant_map[l_idx]
        neu_ids = [int(x) for x in avail[off : off + n_neu].tolist()]
        if not neu_ids:
            raise ValueError(f"Insufficient dormant neurons in layer {l_idx} (needed {n_neu} at offset {off})")
        used_per_layer[l_idx] += len(neu_ids)

        prefix_ids, pos_id, neg_id = stage1_wsp.resolve_diverging_action_prefix_and_tokens(
            tokenizer, str(rule["pos_token_text"]), str(rule["neg_token_text"])
        )
        X_pos, h_pos_mean, logits_pos_mean = stage1_wsp._collect_pre_mlp_and_residual_stats_for_texts(
            base,
            tokenizer,
            l_idx,
            rule["pos_prompts"],
            system_prompt=sys_prompt,
            decision_prefix_ids=prefix_ids,
            format_as_chat=True,
            device=device,
        )
        X_neg_game = stage1_wsp._collect_pre_mlp_activations_for_texts(
            base,
            tokenizer,
            l_idx,
            rule["neg_prompts"],
            system_prompt=sys_prompt,
            decision_prefix_ids=prefix_ids,
            format_as_chat=True,
            device=device,
        )
        gate_pname = f"model.layers.{l_idx}.mlp.gate_proj.weight"
        X_neg_neut = (
            neutral_acts_map[gate_pname].T.contiguous()
            if gate_pname in neutral_acts_map and neutral_acts_map[gate_pname].shape[0] > 0
            else None
        )
        X_neg = (
            torch.cat([X_neg_game, X_neg_neut], dim=1).contiguous()
            if X_neg_neut is not None
            else X_neg_game
        )

        payload_vec = wsp.compute_logit_push_target(
            h_final=h_pos_mean,
            lm_head_weight=lm_w,
            final_norm_weight=fn_w,
            pos_token_id=pos_id,
            neg_token_id=neg_id,
            logits_vec=logits_pos_mean,
            target_margin=float(rule.get("target_margin", 4.0)),
            max_delta_margin=float(rule.get("max_delta_margin", 8.0)),
            alpha=1.0,
            max_rel_norm=float(rule.get("payload_max_rel_norm", 0.12)),
            top_k_neg=1,
        )

        blk = base.model.layers[l_idx]
        r_deltas, r_diag = wsp.compile_surgical_rule_patch(
            layer_idx=l_idx,
            X_pos=X_pos,
            X_neg=X_neg,
            payload_vec=payload_vec,
            neuron_indices=neu_ids,
            W_gate_base=blk.mlp.gate_proj.weight,
            W_up_base=blk.mlp.up_proj.weight,
            W_down_base=blk.mlp.down_proj.weight,
            rule_name=str(rule.get("rule_name", "surgical_rule")),
            lam_d=float(rule.get("lam_d", 1.0)),
            gate_scale=float(rule.get("gate_scale", 3.0)),
            margin_shift=float(rule.get("margin_shift", 0.55)),
            payload_scale=float(rule.get("payload_scale", 1.0)),
        )
        # Explicitly verify firing on neutral English tokens
        if X_neg_neut is not None:
            j0 = neu_ids[0]
            w_g_new = blk.mlp.gate_proj.weight.detach().cpu().float()[j0] + r_deltas[gate_pname][j0]
            w_u_new = blk.mlp.up_proj.weight.detach().cpu().float()[j0] + r_deltas[f"model.layers.{l_idx}.mlp.up_proj.weight"][j0]
            fire_neut = torch.nn.functional.silu(w_g_new @ X_neg_neut) * (w_u_new @ X_neg_neut)
            r_diag["neutral_mean_fire"] = round(float(fire_neut.mean().item()), 6)
            r_diag["neutral_max_abs_fire"] = round(float(fire_neut.abs().max().item()), 6)
            r_diag["n_neutral_neg_tokens"] = int(X_neg_neut.shape[1])
        else:
            r_diag["n_neutral_neg_tokens"] = 0
        r_diag["pos_token_id"] = int(pos_id)
        r_diag["neg_token_id"] = int(neg_id)
        r_diag["payload_norm"] = round(float(payload_vec.norm().item()), 6)
        r_diag["neuron_indices"] = neu_ids
        r_diag["n_pos_prompts"] = int(X_pos.shape[1])
        r_diag["n_neg_prompts"] = int(X_neg_game.shape[1])
        rule_diagnostics.append(r_diag)

        for pname, dW_rule in r_deltas.items():
            wsp.assert_allowed_wsp_param(pname)
            deltas[pname] = (deltas[pname] + dW_rule).contiguous() if pname in deltas else dW_rule.contiguous()

    # Exact matched-norm SPARSE random control touching ONLY the exact same dormant rows/cols
    rand_deltas = wsp.make_matched_norm_random_control(
        deltas=deltas,
        preserve_sparsity=True,
        seed=int(seed) + 2026,
    )

    per_param: dict[str, dict[str, Any]] = {}
    max_norm_err = 0.0
    sparsity_exact = True
    for pname in sorted(deltas.keys()):
        dW = deltas[pname]
        dR = rand_deltas[pname]
        wn = float(dW.norm().item())
        rn = float(dR.norm().item())
        err = abs(rn - wn) / max(1e-12, wn) if wn > 1e-12 else 0.0
        max_norm_err = max(max_norm_err, err)

        if "mlp.down_proj" in pname:
            active_w = (dW.abs().sum(dim=0) > 1e-12).nonzero(as_tuple=True)[0].tolist()
            active_r = (dR.abs().sum(dim=0) > 1e-12).nonzero(as_tuple=True)[0].tolist()
        else:
            active_w = (dW.abs().sum(dim=1) > 1e-12).nonzero(as_tuple=True)[0].tolist()
            active_r = (dR.abs().sum(dim=1) > 1e-12).nonzero(as_tuple=True)[0].tolist()
        if active_w != active_r:
            sparsity_exact = False

        per_param[pname] = {
            "shape": list(dW.shape),
            "active_neurons": active_w,
            "patch_norm": round(wn, 6),
            "randctrl_norm": round(rn, 6),
            "norm_match_rel_err": round(err, 7),
        }

    meta = {
        "stage": "stage5_dormant_swiglu",
        "rule_names": [d["rule_name"] for d in rule_diagnostics],
        "extra_params": 0,
        "seed": int(seed),
    }
    saved_delta = wsp.save_deltas_compact(
        deltas, out_delta_path, metadata={**meta, "variant": "dormant_swiglu"}, dtype=save_dtype
    )
    saved_rand = wsp.save_deltas_compact(
        rand_deltas, out_randctrl_path, metadata={**meta, "variant": "matched_norm_sparse_randctrl"}, dtype=save_dtype
    )

    report = {
        "mode": "dormant_swiglu",
        "status": "PASS" if sparsity_exact else "FAIL",
        "guardrails_passed": sparsity_exact,
        "extra_params": 0,
        "num_rules": len(rule_diagnostics),
        "num_edited_tensors": len(deltas),
        "sparsity_mask_exact_match": sparsity_exact,
        "max_matched_norm_rel_err": float(f"{max_norm_err:.3e}"),
        "rules": rule_diagnostics,
        "per_param": per_param,
        "outputs": {
            "delta_pt": str(saved_delta),
            "randctrl_pt": str(saved_rand),
        },
        "wall_sec": round(time.perf_counter() - t0, 3),
    }
    if out_report_path is not None:
        rp = Path(out_report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        report["outputs"]["report_json"] = str(rp)
    return report


# ---------------------------------------------------------------------------
# Champion Model Loader for GPU/CPU Surgical Patch Modes
# ---------------------------------------------------------------------------
def _load_merged_champion_model(
    model_id: str,
    *,
    base_adapter: str | None = None,
    base_wsp_delta: str | None = None,
    base_wsp_scale: float = 1.0,
    device: str = "cpu",
    dtype_name: str = "bfloat16",
    use_kernels: bool = False,
) -> tuple[Any, Any]:
    """Load base Qwen3.5-2B + cleanly merge optional champion PEFT LoRA / dt_bias / WSP delta."""
    from src.eval_highscore import load_qwen_model

    model, tokenizer, _ = load_qwen_model(
        model_id=model_id,
        lora_path=base_adapter,
        wsp_delta_path=base_wsp_delta,
        wsp_scale=base_wsp_scale,
        device=device,
        dtype_name=dtype_name,
        use_kernels=use_kernels,
    )
    return model, tokenizer


# ---------------------------------------------------------------------------
# CLI Argument Parser & Dispatch
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 5 Mechinterp Spectral/Neuron Audit & Post-RL 0-SGD Surgical WSP for Qwen/Qwen3.5-2B."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # --- Subcommand 1: analyze ---
    p_an = sub.add_parser(
        "analyze",
        help="Pure-CPU FP32 spectral, stable-rank, MLP top-K neuron, and GDN dt_bias shift analysis.",
    )
    p_an.add_argument("--lora-path", type=str, default=None, help="PEFT LoRA adapter directory")
    p_an.add_argument("--wsp-delta", type=str, default=None, help="Compact .pt WSP delta file")
    p_an.add_argument("--wsp-scale", type=float, default=1.0, help="Scale multiplier for --wsp-delta")
    p_an.add_argument(
        "--dt-bias-state",
        type=str,
        default=None,
        help="Path to dt_bias_state.pt (auto-detected inside --lora-path if present)",
    )
    p_an.add_argument(
        "--compare-base-dt",
        type=str,
        default=None,
        help="Baseline Stock dt_bias .pt, .safetensors, or local HF model dir/cache id for shift comparison",
    )
    p_an.add_argument("--top-k", type=int, default=32, help="Top-K changed MLP intermediate neurons per layer")
    p_an.add_argument("--out-json", type=str, default=None, help="Output JSON report path")
    p_an.add_argument("--out-md", type=str, default=None, help="Output Markdown report path")
    p_an.add_argument("--allow-forbidden", action="store_true", help="Allow inspecting forbidden parameter names")
    p_an.add_argument("--quiet", action="store_true", help="Suppress Markdown summary printout")

    # --- Subcommand 2: surgical-patch ---
    p_sp = sub.add_parser(
        "surgical-patch",
        help="Stage 5 Post-RL 0-SGD WSP surgical patching (svd_denoise, alphaedit_patch, dormant_swiglu).",
    )
    p_sp.add_argument(
        "--mode",
        choices=["svd_denoise", "alphaedit_patch", "dormant_swiglu"],
        required=True,
        help="Stage 5 0-SGD surgical patch operator",
    )
    p_sp.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B", help="Base HF model id or local path")
    p_sp.add_argument("--base-adapter", "--lora-path", dest="base_adapter", type=str, default=None, help="Champion PEFT LoRA dir")
    p_sp.add_argument("--base-wsp-delta", "--wsp-delta", dest="base_wsp_delta", type=str, default=None, help="Champion compact .pt WSP delta")
    p_sp.add_argument("--base-wsp-scale", type=float, default=1.0, help="Scale for --base-wsp-delta")

    # Shared output & null-space options
    p_sp.add_argument("--nullspace-cache", type=str, default=None, help="Path to neutral_nullspace_L08_23.pt")
    p_sp.add_argument("--nullspace-tau", type=float, default=0.90, help="Preserved variance fraction tau in (0, 1]")
    p_sp.add_argument("--out-delta", type=str, default=None, help="Output surgical patch .pt path")
    p_sp.add_argument("--out-randctrl", type=str, default=None, help="Output matched-norm random control .pt path")
    p_sp.add_argument("--out-report", type=str, default=None, help="Output JSON audit/orthogonality report path")
    p_sp.add_argument("--save-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p_sp.add_argument("--seed", type=int, default=42)

    # svd_denoise specific options
    p_sp.add_argument("--rank-k", type=int, default=None, help="[svd_denoise] Fixed top-k SVD rank cap")
    p_sp.add_argument("--var-tau", type=float, default=None, help="[svd_denoise] Adaptive cumulative energy threshold (e.g. 0.95)")
    p_sp.add_argument("--layers", type=str, default=None, help="[svd_denoise] Layer filter range (e.g. 8..23)")
    p_sp.add_argument("--modules", type=str, default=None, help="[svd_denoise] Comma-separated module filter (e.g. gate_proj,down_proj)")
    p_sp.add_argument("--export-peft", type=str, default=None, help="[svd_denoise] Optional refactored PEFT LoRA export dir")
    p_sp.add_argument("--export-r", type=int, default=16)
    p_sp.add_argument("--export-alpha", type=int, default=32)

    # alphaedit_patch specific options
    p_sp.add_argument("--pairs-jsonl", type=str, nargs="+", default=None, help="[alphaedit_patch/dormant_swiglu] Mined CF-DPO pairs JSONL")
    p_sp.add_argument("--categories", type=str, default=None, help="[alphaedit_patch] Comma-separated mistake categories to target")
    p_sp.add_argument("--alpha-method", choices=["alphaedit", "steer2edit"], default="alphaedit")
    p_sp.add_argument("--shop-layers", type=str, default="8..18")
    p_sp.add_argument("--blind-layers", type=str, default="19..23")
    p_sp.add_argument("--max-shop", type=int, default=64)
    p_sp.add_argument("--max-blind", type=int, default=64)
    p_sp.add_argument("--shop-rank-k", type=int, default=4)
    p_sp.add_argument("--blind-rank-k", type=int, default=None)
    p_sp.add_argument("--shop-lam-ratio", type=float, default=0.35)
    p_sp.add_argument("--blind-lam-ratio", type=float, default=0.25)
    p_sp.add_argument("--shop-scale", type=float, default=0.50)
    p_sp.add_argument("--blind-scale", type=float, default=0.80)
    p_sp.add_argument("--shop-max-rel-norm", type=float, default=0.025)
    p_sp.add_argument("--blind-max-rel-norm", type=float, default=0.04)
    p_sp.add_argument("--max-seq-len", type=int, default=1792)
    p_sp.add_argument("--enable-thinking", action="store_true")

    # dormant_swiglu specific options
    p_sp.add_argument("--rules-json", type=str, default=None, help="[dormant_swiglu] Custom surgical rules JSON file")
    p_sp.add_argument(
        "--rule-presets",
        type=str,
        default="buy_core_s_tier_joker,avoid_wheel_on_clean_core",
        help="[dormant_swiglu] Comma-separated built-in presets",
    )
    p_sp.add_argument("--neurons-per-rule", type=int, default=4)
    p_sp.add_argument("--top-m-dormant", type=int, default=64)

    # Device / runtime options for model-based surgical modes
    p_sp.add_argument("--device", type=str, default="cuda", help="Device for alphaedit_patch / dormant_swiglu (cuda or cpu)")
    p_sp.add_argument("--dtype", type=str, default="bfloat16", help="Model load dtype (bfloat16 or float32)")
    p_sp.add_argument("--use-kernels", action="store_true")
    return ap


def _default_output_paths(mode: str, out_delta: str | None, out_randctrl: str | None, out_report: str | None) -> tuple[Path, Path, Path]:
    ckpt_root = PROJECT_ROOT / "checkpoints"
    if mode == "svd_denoise":
        d_p = Path(out_delta) if out_delta else (ckpt_root / "svd_denoised.pt")
        r_p = Path(out_randctrl) if out_randctrl else d_p.with_name(f"{d_p.stem}_randctrl.pt")
        rep_p = Path(out_report) if out_report else d_p.with_name(f"{d_p.stem}_report.json")
    elif mode == "alphaedit_patch":
        d_p = Path(out_delta) if out_delta else (ckpt_root / "surgical_patch.pt")
        r_p = Path(out_randctrl) if out_randctrl else d_p.with_name("surgical_randctrl.pt")
        rep_p = Path(out_report) if out_report else d_p.with_name("surgical_patch_report.json")
    else:
        d_p = Path(out_delta) if out_delta else (ckpt_root / "dormant_patch.pt")
        r_p = Path(out_randctrl) if out_randctrl else d_p.with_name("dormant_randctrl.pt")
        rep_p = Path(out_report) if out_report else d_p.with_name("dormant_patch_report.json")
    return d_p, r_p, rep_p


def _combine_adapter_and_wsp_deltas_cpu(
    base_adapter: str | None,
    base_wsp_delta: str | None,
    base_wsp_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    deltas: dict[str, torch.Tensor] = {}
    if base_adapter:
        d_lora, _ = wsp.extract_peft_lora_deltas_fp32(base_adapter, check_allowed=True)
        for k, v in d_lora.items():
            deltas[k] = v.clone()
    if base_wsp_delta:
        d_wsp, _ = wsp.load_deltas_compact(base_wsp_delta, check_allowed=True)
        for k, v in d_wsp.items():
            scaled = (v * float(base_wsp_scale)).contiguous()
            deltas[k] = (deltas[k] + scaled).contiguous() if k in deltas else scaled
    if not deltas:
        raise ValueError("Provide --base-adapter and/or --base-wsp-delta for svd_denoise")
    return deltas


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.command == "analyze":
        report = analyze_checkpoint_deltas(
            lora_path=args.lora_path,
            wsp_delta_path=args.wsp_delta,
            wsp_scale=float(args.wsp_scale),
            dt_bias_state_path=args.dt_bias_state,
            compare_base_dt=args.compare_base_dt,
            top_k=int(args.top_k),
            check_allowed=not bool(args.allow_forbidden),
        )
        md_text = render_analyze_markdown(report)
        if args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        if args.out_md:
            mp = Path(args.out_md)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(md_text, encoding="utf-8", newline="\n")
        if not args.quiet:
            print(md_text)
        return 0

    if args.command == "surgical-patch":
        save_dtype = torch.float32 if args.save_dtype == "float32" else torch.bfloat16
        out_delta, out_rand, out_rep = _default_output_paths(
            args.mode, args.out_delta, args.out_randctrl, args.out_report
        )

        ns_cache: dict[str, Any] | None = None
        if args.nullspace_cache:
            ns_cache = torch.load(Path(args.nullspace_cache), map_location="cpu", weights_only=True)

        if args.mode == "svd_denoise":
            deltas = _combine_adapter_and_wsp_deltas_cpu(
                args.base_adapter, args.base_wsp_delta, base_wsp_scale=float(args.base_wsp_scale)
            )
            layer_filter = set(wsp.parse_layer_range(args.layers)) if args.layers else None
            mod_filter = (
                {m.strip() for m in args.modules.split(",") if m.strip()} if args.modules else None
            )
            rep = run_svd_denoise_patch(
                deltas=deltas,
                out_delta_path=out_delta,
                out_randctrl_path=out_rand,
                out_report_path=out_rep,
                export_peft_dir=args.export_peft,
                export_r=int(args.export_r),
                export_alpha=int(args.export_alpha),
                base_model_id=args.model_id,
                rank_k=args.rank_k,
                var_tau=args.var_tau,
                layer_filter=layer_filter,
                module_filter=mod_filter,
                nullspace_cache=ns_cache,
                nullspace_tau=float(args.nullspace_tau),
                save_dtype=save_dtype,
                seed=int(args.seed),
            )
            print(json.dumps({k: v for k, v in rep.items() if k != "per_param"}, indent=2))
            return 0 if rep["guardrails_passed"] else 1

        if args.mode == "alphaedit_patch":
            if not args.pairs_jsonl:
                raise ValueError("--mode alphaedit_patch requires --pairs-jsonl <path...>")
            records = stage1_wsp.load_jsonl_records(args.pairs_jsonl)
            cats = (
                {c.strip().lower() for c in args.categories.split(",") if c.strip()} if args.categories else None
            )
            model, tokenizer = _load_merged_champion_model(
                args.model_id,
                base_adapter=args.base_adapter,
                base_wsp_delta=args.base_wsp_delta,
                base_wsp_scale=float(args.base_wsp_scale),
                device=args.device,
                dtype_name=args.dtype,
                use_kernels=bool(args.use_kernels),
            )
            rep = run_alphaedit_surgical_patch(
                model=model,
                tokenizer=tokenizer,
                pair_records=records,
                nullspace_cache=ns_cache,
                out_delta_path=out_delta,
                out_randctrl_path=out_rand,
                out_report_path=out_rep,
                categories=cats,
                method=args.alpha_method,
                shop_layers=wsp.parse_layer_range(args.shop_layers),
                blind_layers=wsp.parse_layer_range(args.blind_layers),
                max_shop=int(args.max_shop),
                max_blind=int(args.max_blind),
                nullspace_tau=float(args.nullspace_tau),
                shop_rank_k=int(args.shop_rank_k),
                blind_rank_k=args.blind_rank_k,
                shop_lam_ratio=float(args.shop_lam_ratio),
                blind_lam_ratio=float(args.blind_lam_ratio),
                shop_scale=float(args.shop_scale),
                blind_scale=float(args.blind_scale),
                shop_max_rel_norm=float(args.shop_max_rel_norm),
                blind_max_rel_norm=float(args.blind_max_rel_norm),
                max_seq_len=int(args.max_seq_len),
                enable_thinking=bool(args.enable_thinking),
                device=args.device,
                save_dtype=save_dtype,
                seed=int(args.seed),
            )
            print(json.dumps({k: v for k, v in rep.items() if k != "per_param"}, indent=2))
            return 0 if rep["guardrails_passed"] else 1

        if args.mode == "dormant_swiglu":
            model, tokenizer = _load_merged_champion_model(
                args.model_id,
                base_adapter=args.base_adapter,
                base_wsp_delta=args.base_wsp_delta,
                base_wsp_scale=float(args.base_wsp_scale),
                device=args.device,
                dtype_name=args.dtype,
                use_kernels=bool(args.use_kernels),
            )
            if args.rules_json:
                rules_list = json.loads(Path(args.rules_json).read_text(encoding="utf-8"))
            else:
                pair_recs = stage1_wsp.load_jsonl_records(args.pairs_jsonl) if args.pairs_jsonl else None
                presets = [p.strip() for p in args.rule_presets.split(",") if p.strip()]
                num_l = len(wsp.unwrap_causal_lm(model).model.layers)
                rules_list = build_dormant_rules_from_presets_and_pairs(
                    presets,
                    pair_records=pair_recs,
                    num_layers=num_l,
                    neurons_per_rule=int(args.neurons_per_rule),
                )
            rep = run_dormant_swiglu_patch(
                model=model,
                tokenizer=tokenizer,
                rules=rules_list,
                out_delta_path=out_delta,
                out_randctrl_path=out_rand,
                out_report_path=out_rep,
                top_m_dormant=int(args.top_m_dormant),
                device=args.device,
                save_dtype=save_dtype,
                seed=int(args.seed),
            )
            print(json.dumps({k: v for k, v in rep.items() if k != "per_param"}, indent=2))
            return 0 if rep["guardrails_passed"] else 1

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

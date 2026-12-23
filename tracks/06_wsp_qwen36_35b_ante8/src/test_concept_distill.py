"""Method 2A: 0-SGD Upstream Concept-State Distillation (`L24..L35`) via Oracle-Hinted Multi-Seed Twins.

Strictly 0-SGD (closed-form FP64 OLS inside P_eng into `L24..L35 shared_expert.down_proj`).
Uses hinted prompts ONLY on disjoint `TRAIN` seeds (`TRN001..TRN016`) to extract Qwen3.6-35B-A3B's
own native latent direction `delta_h = h_hint - h_base` for general Balatro concepts:
  - Concept A (Shop xMult/Scaling Priority): hinting "Buy scaling/XMult Joker or open Buffoon Pack if slots open"
  - Concept B (Poker Hand Scan): hinting "Scan all 8 cards [0..7] for highest poker hand (4oK/FH/Flush/Trips/Two Pair)"
Never uses hints at eval time — compiles the pure weight update and tests on UNHINTED `VAL` seeds!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from src.call_worker import call
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.state_harvester import harvest_seed_states

CACHE_DIR = Path("/content/wsp_work/cache")
CKPT_DIR = Path("/content/wsp_work/checkpoints/concept_v1")
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def compile_layer_concept_delta(
    *,
    layer_idx: int,
    pos_keys: list[torch.Tensor],    # shared_act_dec[L] [512] on unhinted TRAIN prompts
    pos_dh: list[torch.Tensor],      # target delta_h [2048] = h_hint - h_base (post-L residual)
    neg_keys: list[torch.Tensor],    # shared_act_dec[L] [512] on other-phase + English prompts
    U_eng: torch.Tensor | None = None,
    lam_pos: float = 16.0,
    lam_neg: float = 400.0,
    lam_ridge: float = 4.0,
    scale: float = 0.65,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve dW [2048, 512] inside P_eng so dW @ k_pos ~= scale * dh and dW @ k_neg ~= 0."""
    if U_eng is not None:
        U = U_eng.float()
        def _pe(X: torch.Tensor) -> torch.Tensor:
            return X - (X @ U) @ U.T
    else:
        def _pe(X: torch.Tensor) -> torch.Tensor:
            return X

    sp = math.sqrt(lam_pos)
    rows_A = [k.float() * sp for k in pos_keys]
    rows_B = [(dh.float() * float(scale)) * sp for dh in pos_dh]
    if neg_keys:
        sn = math.sqrt(lam_neg / float(len(neg_keys)))
        for k in neg_keys:
            rows_A.append(k.float() * sn)
            rows_B.append(torch.zeros_like(pos_dh[0].float()))

    A = _pe(torch.stack(rows_A, dim=0)).double()
    B = torch.stack(rows_B, dim=0).double()
    G = A @ A.T + float(lam_ridge) * torch.eye(A.shape[0], dtype=torch.float64)
    alpha = torch.linalg.solve(G, B)
    dW = (alpha.T @ A).float().contiguous()

    # Check cosine alignment between predicted dW @ k_pos and true target dh
    cos_vals = []
    for k, dh in zip(pos_keys, pos_dh):
        pred = dW @ k.float()
        c = float(torch.dot(pred, dh.float()) / (pred.norm() * dh.float().norm() + 1e-8))
        cos_vals.append(c)
    neg_norms = [float((dW @ k.float()).norm().item()) for k in neg_keys]
    meta = {
        "layer": layer_idx,
        "frob": round(float(dW.norm().item()), 5),
        "mean_pos_cos": round(sum(cos_vals) / max(1, len(cos_vals)), 3),
        "max_neg_norm": round(max(neg_norms, default=0.0), 5),
    }
    return dW, meta

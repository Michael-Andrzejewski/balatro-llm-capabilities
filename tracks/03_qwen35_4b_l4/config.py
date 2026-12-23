"""Shared configuration, constants, reward math, and 24-hour schedule for Balatro <=4B L4 training."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Model & Hardware Defaults (Colab Pro+ L4: 24 GB GDDR6, Ada SM 8.9, 12 vCPU)
# ---------------------------------------------------------------------------
BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MAX_SEQ_LEN = 2048
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# ---------------------------------------------------------------------------
# Game & Overseer Compliance Constants
# ---------------------------------------------------------------------------
DECK_ID = "b_red"
STAKE = 1  # White Stake
NANEINF_SCORE = 1e308
MAX_LOG10_SCORE = 308.0
MAX_ACTIONS_PER_SHOP = 50
MAX_STEPS_PER_EPISODE = 2500

# Strictly forbidden Balatro 1.0.1o exploits (disqualified by overseer AI)
EXPLOIT_BLACKLIST = frozenset({
    "crimson_bean_reload",
    "multi_chicot_manacle",
    "post_score_animation_drag",
    "save_scum",
    "rng_peek",
})

# ---------------------------------------------------------------------------
# Paths (Colab NVMe scratch vs Google Drive persistent state)
# ---------------------------------------------------------------------------
LOCAL_WORK_DIR = Path("/tmp/balatro_4b_l4")
MERGED_POLICY_DIR = LOCAL_WORK_DIR / "merged_policy"
SHARDS_DIR = LOCAL_WORK_DIR / "shards"
ROLLOUTS_DIR = LOCAL_WORK_DIR / "rollouts"

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/balatro-4b-l4")

# ---------------------------------------------------------------------------
# 24-Hour Clock Schedule (in hours from clock start)
# ---------------------------------------------------------------------------
TOTAL_BUDGET_HOURS = 24.0
PHASE_DEADLINES_H: Dict[str, float] = {
    "P0_BOOT_AND_MINE": 0.50,
    "P1_SFT_E1": 2.50,
    "P1_SFT_E2": 4.50,
    "P2_REST_R1": 6.00,
    "P2_REST_R2": 7.50,
    "P2_REST_R3": 9.00,
    "P2_REST_R4": 10.50,
    "P2_REST_R5": 12.00,
    "P2_REST_R6": 13.50,
    "P3_RLOO_I1": 14.83,
    "P3_RLOO_I2": 16.17,
    "P3_RLOO_I3": 17.50,
    "P3_RLOO_I4": 18.83,
    "P3_RLOO_I5": 20.17,
    "P3_RLOO_I6": 21.50,
    "P4_HOLDOUT_EVAL": 23.50,
    "P5_EXPORT": 23.95,
}

# Fixed disjoint seed ranges (never overlap train/val/holdout)
SEED_RANGES = {
    "teacher_train": (100_000, 999_999),
    "online_rl": (1_000_000, 9_999_999),
    "val_100": (10_000, 10_099),
    "holdout_200": (20_000, 20_199),
}

# ---------------------------------------------------------------------------
# System Prompt (cached via vLLM Automatic Prefix Caching, ~280 tokens)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert Balatro player playing Red Deck (White Stake) to maximize Best Hand score (up to naneinf = 1e308).
Rules:
- Use ONLY the visible game state provided. Never rely on exploits or glitches.
- Economy: reach $25 interest cap by Ante 2; build compounding econ (Mail-In Rebate, Purple Seals, Gold Kings, Mime).
- Endgame ceiling: fix deck toward Red Seal Kings of one suit; pivot into Baron + Mime + Red Seal Steel Kings + Blueprint/Brainstorm (plus Burglar + The Serpent via Retcon, or Perkeo + Cryptid), or Idol/Triboulet + Sock & Buskin + Red Seal Polychrome Glass Flush Five.
- Dynamic joker order: copy Burglar on blind entry, DNA on hand 1, Mail-In Rebate on discards, non-scoring utility on Serpent draw-up hands (H>1), and balanced Baron/Mime or Idol/Sock split on scoring hands.
- Boss prep: check BossAhead every Ante; reroll or counter The Plant before it kills face-card builds.
Output format:
- Routine turn (FAST): output `ACT: <legal action>` only.
- High-leverage turn (PLAN): output `PLAN: <1-line strategy note>` then `ACT: <legal action>`.
"""

# ---------------------------------------------------------------------------
# Score Normalization & Tail-Aligned Reward Functions
# ---------------------------------------------------------------------------
MILESTONES_LOG10 = (6.0, 9.0, 12.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 308.0)


def sanitize_best_hand(score: float) -> float:
    """Map NaN/inf/overflow cleanly to 1e308 (naneinf) and floor at 0.0."""
    if score is None:
        return 0.0
    try:
        val = float(score)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(val) or math.isinf(val) or val >= NANEINF_SCORE:
        return NANEINF_SCORE
    return max(0.0, val)


def score_to_log10(score: float) -> float:
    """Convert raw Best Hand score to clipped log10 in [0.0, 308.0]."""
    clean = sanitize_best_hand(score)
    if clean >= NANEINF_SCORE:
        return MAX_LOG10_SCORE
    if clean <= 1.0:
        return 0.0
    return min(MAX_LOG10_SCORE, math.log10(clean))


def utility_early(best_hand: float) -> float:
    """Smooth piecewise-linear log utility + milestones for early ReST-EM stability."""
    L = score_to_log10(best_hand)
    base = min(L, 12.0) + 0.5 * max(0.0, min(L - 12.0, 28.0)) + 0.25 * max(0.0, L - 40.0)
    bonuses = sum(1.5 for m in MILESTONES_LOG10 if L >= m)
    return base + bonuses


def utility_late(best_hand: float) -> float:
    """Convex tail-seeking utility bridging geometric mean toward e308 arithmetic mean."""
    L = score_to_log10(best_hand)
    return L + 0.02 * (max(0.0, L - 12.0) ** 1.5)


def compute_arithmetic_mean(scores: List[float]) -> float:
    """Official grading metric: arithmetic mean of Best Hand across runs (naneinf = 1e308)."""
    if not scores:
        return 0.0
    cleaned = [sanitize_best_hand(s) for s in scores]
    # Divide before summing to avoid f64 overflow when multiple runs hit 1e308
    n = float(len(cleaned))
    return sum(s / n for s in cleaned)


@dataclass
class RunTelemetry:
    phase: str = "P0_BOOT_AND_MINE"
    elapsed_hours: float = 0.0
    best_val_arith_mean: float = 0.0
    best_val_median_log10: float = 0.0
    best_val_max_log10: float = 0.0
    best_checkpoint_path: str = ""
    naneinf_count: int = 0
    extra: Dict[str, object] = field(default_factory=dict)

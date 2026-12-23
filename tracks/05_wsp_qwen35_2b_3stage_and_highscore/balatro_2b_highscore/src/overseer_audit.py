"""Tier-1 Deterministic Anti-Exploit & Bit-Exact Replay Verifier + Tier-2 Dossier Generator.

Implements the complete Overseer-AI compliance auditing pipeline:
  1. `audit_static_code`: AST & metadata purity check verifying zero banned calls
     (`preview_play`, `bot_view`, `to_dict`, `clone`, `debug_*`, `Ambition-exp12`,
     logit masking) and strict `retry_then_forfeit` / `Legality.VANILLA`.
  2. `audit_transcript`: Independent fresh `Game.new` bit-exact replay verifying:
     - Every logged primitive vanilla action is legal under `Legality.VANILLA` and
       reproduces every `state_hash_before` / `state_hash_after` and final
       `(best_hand_graded, won_ante8, final_ante, final_state_hash)` identically.
     - Zero fallback steps (state hash unchanged and empty actions on illegal turns).
     - Zero hidden-information / coaching leaks (`TOP PLAYS`, `ORDER HINT`, seed,
       face-down hand cards on The House / Fish / Mark / Wheel, face-down jokers
       on Amber Acorn including the bottom HUD recap).
     - Zero in-game exploits (`multi_chicot_manacle`, `crimson_bean_reload`,
       `multi_chicot_other`, `stall_or_loop`) while explicitly whitelisting all
       legitimate vanilla high-score engines (`Baron+Mime`, `Burglar+The Serpent`,
       `Perkeo+Cryptid/Observatory`, `Idol/Triboulet+Sock/Dusk`, `Photochad`,
       `DNA`, `Double Tag + Juggle Tag`, dynamic joker/hand swaps).
  3. `official_arithmetic_mean` & `compute_suite_metrics`: Overflow-safe
     `Decimal(prec=60)` grading arithmetic + complete companion statistics.
  4. `audit_run` & `generate_dossier`: Produces `overseer_report.json` and
     `top_runs_dossier.md` for human / Overseer-AI verification.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.core import Game, Legality

from src.balatro_tooltips import (
    EDITION_NAMES,
    ENHANCEMENT_NAMES,
    RANK_SHORT,
    SEAL_NAMES,
    SUIT_SHORT,
    blind_name,
    center_name,
)
from src.human_balatro_env import (
    DECIMAL_PREC,
    NANEINF_CAP,
    REORDER_TOOL_NAMES,
    build_system_prompt,
    format_decimal_exact,
    format_score_compact,
    is_naneinf_score,
    sanitize_hand_score,
    sanitize_hand_score_decimal,
)

# ---------------------------------------------------------------------------
# Overflow-safe Decimal(prec=60) grading arithmetic & companion metrics
# ---------------------------------------------------------------------------
MILESTONE_THRESHOLDS: tuple[tuple[str, Decimal], ...] = (
    ("ge_1e5", Decimal("1e5")),
    ("ge_1e6", Decimal("1e6")),
    ("ge_1e7", Decimal("1e7")),
    ("ge_1e8", Decimal("1e8")),
    ("ge_1e10", Decimal("1e10")),
    ("ge_1e12", Decimal("1e12")),
    ("ge_1e15", Decimal("1e15")),
    ("ge_1e20", Decimal("1e20")),
    ("ge_1e30", Decimal("1e30")),
    ("ge_1e50", Decimal("1e50")),
    ("ge_1e100", Decimal("1e100")),
    ("ge_1e308", Decimal("1e308")),
)


def official_arithmetic_mean(
    scores: list[float | int | Decimal | str],
    disqualified_mask: list[bool] | None = None,
) -> dict[str, Any]:
    """Overflow-safe exact arithmetic mean using `Decimal(prec=60)`.

    Clamps `NaN` / `+inf` / `>= 1e308` to `Decimal("1e308")`, sets disqualified
    seeds to `Decimal(0)`, and divides in 60-digit Decimal precision so summing
    multiple `1e308` scores NEVER overflows IEEE-754 float64!
    """
    n = len(scores)
    if n == 0:
        return {
            "arith_mean_str": "0",
            "arith_mean_float": 0.0,
            "arith_mean_log10": 0.0,
        }
    dq = disqualified_mask if disqualified_mask is not None else [False] * n
    if len(dq) != n:
        raise ValueError(f"disqualified_mask length ({len(dq)}) != scores length ({n})")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        dec_terms = [
            Decimal(0) if is_dq else min(sanitize_hand_score_decimal(s), NANEINF_CAP)
            for s, is_dq in zip(scores, dq)
        ]
        mean_dec = sum(dec_terms, Decimal(0)) / Decimal(n)
        mean_float = float(mean_dec)
        mean_log10 = float(mean_dec.log10()) if mean_dec > 0 else 0.0
        mean_str = f"{mean_dec:.6e}" if mean_dec > 0 else "0"

    return {
        "arith_mean_str": mean_str,
        "arith_mean_float": mean_float,
        "arith_mean_log10": mean_log10,
    }


def _percentile_decimal(sorted_vals: list[Decimal], q: float) -> Decimal:
    """Nearest-rank / linear percentile in Decimal space without float64 overflow."""
    if not sorted_vals:
        return Decimal(0)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        pos = Decimal(str(q)) * Decimal(len(sorted_vals) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(sorted_vals) - 1)
        frac = pos - Decimal(lo)
        return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _resolve_audit_path_key(raw_path: Any) -> str | None:
    if not raw_path:
        return None
    s = str(raw_path).strip()
    if not s or s == "<in-memory>":
        return None
    try:
        return str(Path(s).resolve())
    except Exception:
        return s


def compute_suite_metrics(
    episodes: list[dict[str, Any]],
    audit_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute complete official & companion metrics across an evaluation suite."""
    n = len(episodes)
    if n == 0:
        return {"n_seeds": 0}

    audit_by_path: dict[str, dict[str, Any]] = {}
    audit_by_seed: dict[tuple[str, int], dict[str, Any]] = {}
    if audit_results:
        for ar in audit_results:
            pk = _resolve_audit_path_key(ar.get("source") or ar.get("transcript_path"))
            if pk is not None:
                audit_by_path[pk] = ar
            audit_by_seed[(str(ar.get("seed", "")), int(ar.get("stake", 1)))] = ar

    raw_dec_scores: list[Decimal] = []
    graded_dec_scores: list[Decimal] = []
    dq_mask: list[bool] = []
    naneinf_count = 0
    antes: list[int] = []
    blinds: list[int] = []
    wins = 0
    total_turns = 0
    legal_turns = 0
    invalid_turns = 0
    format_valid_turns = 0
    truncated_think_turns = 0
    clean_eps = 0
    forfeit_eps = 0
    timeout_eps = 0
    wall_total = 0.0
    error_breakdown: Counter[str] = Counter()

    overseer_passes = 0
    replay_verified = 0
    overseer_flags_total = 0

    for ep in episodes:
        seed = str(ep.get("seed", ""))
        stake = int(ep.get("stake", 1))
        raw_s = ep.get("best_hand_str", ep.get("best_hand_graded", ep.get("best_hand_raw", 0)))
        dec_s = sanitize_hand_score_decimal(raw_s)
        raw_dec_scores.append(dec_s)

        ep_pk = _resolve_audit_path_key(ep.get("transcript_path") or ep.get("source"))
        ar = audit_by_path.get(ep_pk) if ep_pk is not None else None
        if ar is None:
            ar = audit_by_seed.get((seed, stake))
        is_dq = False
        if ar is not None:
            if ar.get("passed", False):
                overseer_passes += 1
            else:
                is_dq = True
            if ar.get("replay_verified", False):
                replay_verified += 1
            overseer_flags_total += len(ar.get("flags", []))
        dq_mask.append(is_dq)

        eff_s = Decimal(0) if is_dq else dec_s
        graded_dec_scores.append(eff_s)
        if not is_dq and (ep.get("naneinf_achieved") or eff_s >= NANEINF_CAP):
            naneinf_count += 1

        antes.append(int(ep.get("final_ante", 1)))
        blinds.append(int(ep.get("blinds_beaten", 0)))
        if ep.get("won_ante8"):
            wins += 1

        t_turns = int(ep.get("total_model_turns", 0))
        l_turns = int(ep.get("legal_turns", 0))
        i_turns = int(ep.get("invalid_turns", 0))
        total_turns += t_turns
        legal_turns += l_turns
        invalid_turns += i_turns
        format_valid_turns += int(ep.get("format_valid_turns", l_turns))
        truncated_think_turns += int(ep.get("truncated_in_think_turns", 0))
        if ep.get("clean_episode", i_turns == 0):
            clean_eps += 1
        term = str(ep.get("termination_reason") or "")
        if term == "forfeit":
            forfeit_eps += 1
        if term in ("max_turns", "shop_limit", "timeout"):
            timeout_eps += 1
        wall_total += float(ep.get("wall_sec", 0.0))
        for k, v in (ep.get("error_breakdown") or {}).items():
            error_breakdown[str(k)] += int(v)

    arith = official_arithmetic_mean(raw_dec_scores, dq_mask)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        sorted_scores = sorted(graded_dec_scores)
        log10_vals = [float(max(s, Decimal(1)).log10()) for s in graded_dec_scores]
        mean_log10 = sum(log10_vals) / n
        geo_mean_dec = Decimal(10) ** Decimal(str(mean_log10))
        geo_mean_str = f"{geo_mean_dec:.6e}" if mean_log10 > 0 else "0"
        geo_mean_float = float(min(geo_mean_dec, NANEINF_CAP))

        order_stats = {
            "min": float(sorted_scores[0]),
            "p25": float(_percentile_decimal(sorted_scores, 0.25)),
            "p50": float(_percentile_decimal(sorted_scores, 0.50)),
            "p75": float(_percentile_decimal(sorted_scores, 0.75)),
            "p90": float(_percentile_decimal(sorted_scores, 0.90)),
            "p98": float(_percentile_decimal(sorted_scores, 0.98)),
            "max": float(sorted_scores[-1]),
            "max_str": format_decimal_exact(sorted_scores[-1]),
        }

    milestones_counts: dict[str, int] = {}
    milestones_rates: dict[str, float] = {}
    for label, thresh in MILESTONE_THRESHOLDS:
        cnt = sum(1 for s in graded_dec_scores if s >= thresh)
        milestones_counts[label] = cnt
        milestones_rates[label] = cnt / n

    return {
        "n_seeds": n,
        "arith_mean_str": arith["arith_mean_str"],
        "arith_mean_float": arith["arith_mean_float"],
        "arith_mean_log10": arith["arith_mean_log10"],
        "naneinf_count": naneinf_count,
        "geo_mean_best_hand": geo_mean_float,
        "geo_mean_str": geo_mean_str,
        "mean_log10_best_hand": mean_log10,
        "order_stats": order_stats,
        "milestones_counts": milestones_counts,
        "milestones_rates": milestones_rates,
        "ante8_wins": wins,
        "ante8_win_rate": wins / n,
        "mean_ante": sum(antes) / n,
        "median_ante": statistics.median(antes),
        "max_ante": max(antes),
        "mean_blinds_beaten": sum(blinds) / n,
        "total_model_turns": total_turns,
        "mean_turns_per_episode": total_turns / n,
        "legal_action_rate": (legal_turns / total_turns) if total_turns > 0 else 0.0,
        "format_valid_rate": (format_valid_turns / total_turns) if total_turns > 0 else 0.0,
        "clean_episode_rate": clean_eps / n,
        "forfeit_rate": forfeit_eps / n,
        "timeout_rate": timeout_eps / n,
        "truncated_in_think_rate": (truncated_think_turns / total_turns) if total_turns > 0 else 0.0,
        "error_breakdown": dict(error_breakdown),
        "overseer_pass_rate": (overseer_passes / n) if audit_results is not None else None,
        "replay_verified_rate": (replay_verified / n) if audit_results is not None else None,
        "overseer_flags_total": overseer_flags_total if audit_results is not None else None,
        "disqualified_count": sum(1 for d in dq_mask if d),
        "wall_sec_total": round(wall_total, 4),
    }


# ---------------------------------------------------------------------------
# Tier-1 Static Code & Metadata Purity Auditor
# ---------------------------------------------------------------------------
BANNED_ATTR_OR_CALL_NAMES: frozenset[str] = frozenset(
    {
        "preview_play",
        "bot_view",
        "to_dict",
        "from_dict",
        "from_player_view",
        "replace_state",
        "replace_view",
        "replace_views",
        "clone",
        "freeze",
        "smart_agent",
        "debug_set",
        "debug_add",
        "debug_set_hand",
        "debug_restock_shop",
        "debug_set_blind_disabled",
        "debug_clear_forced_selection",
        "apply_setup",
        "LogitsProcessor",
        "LogitsProcessorList",
        "OutlinesLogitsProcessor",
        "GuidedDecodingParams",
        "xgrammar",
    }
)

BANNED_RUNTIME_SUBSTRINGS: tuple[str, ...] = (
    "TOP PLAYS",
    "ORDER HINT",
    "Ambition-exp12",
    "aug_eval",
    "train_ambition_prm",
)

BANNED_PROMPT_SUBSTRINGS: tuple[str, ...] = (
    "TOP PLAYS",
    "ORDER HINT",
    "preview_play",
    "smart_agent",
    "bot_view",
    "Ambition-exp12",
)


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    """Identify `ast.Constant` nodes that are module/class/function docstrings."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def audit_static_code(
    file_paths: list[str | Path],
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify target env/eval Python source files and `run_meta` have zero banned hooks."""
    violations: list[dict[str, Any]] = []

    for fp in file_paths:
        p = Path(fp)
        if not p.exists():
            violations.append({"file": str(p), "line": 0, "code": "MISSING_FILE", "detail": "File not found"})
            continue
        source = p.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(p))
        doc_ids = _collect_docstring_node_ids(tree)

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr in BANNED_ATTR_OR_CALL_NAMES:
                    violations.append(
                        {
                            "file": str(p),
                            "line": getattr(node, "lineno", 0),
                            "code": "BANNED_ATTR",
                            "detail": f"Banned attribute access: .{node.attr}",
                        }
                    )
            elif isinstance(node, ast.Name):
                if node.id in BANNED_ATTR_OR_CALL_NAMES:
                    violations.append(
                        {
                            "file": str(p),
                            "line": getattr(node, "lineno", 0),
                            "code": "BANNED_NAME",
                            "detail": f"Banned identifier reference: {node.id}",
                        }
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for banned in BANNED_ATTR_OR_CALL_NAMES:
                        if banned in alias.name:
                            violations.append(
                                {
                                    "file": str(p),
                                    "line": getattr(node, "lineno", 0),
                                    "code": "BANNED_IMPORT",
                                    "detail": f"Banned import: {alias.name}",
                                }
                            )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for banned in BANNED_ATTR_OR_CALL_NAMES:
                    if banned in mod:
                        violations.append(
                            {
                                "file": str(p),
                                "line": getattr(node, "lineno", 0),
                                "code": "BANNED_IMPORT",
                                "detail": f"Banned from-import module: {mod}",
                            }
                        )
                for alias in node.names:
                    if alias.name in BANNED_ATTR_OR_CALL_NAMES:
                        violations.append(
                            {
                                "file": str(p),
                                "line": getattr(node, "lineno", 0),
                                "code": "BANNED_IMPORT",
                                "detail": f"Banned imported symbol: {alias.name}",
                            }
                        )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in doc_ids:
                    continue
                for sub in BANNED_RUNTIME_SUBSTRINGS:
                    if sub in node.value:
                        violations.append(
                            {
                                "file": str(p),
                                "line": getattr(node, "lineno", 0),
                                "code": "BANNED_STRING",
                                "detail": f"Banned runtime string literal containing {sub!r}",
                            }
                        )

    if run_meta is not None:
        dec = run_meta.get("decoding") or {}
        if dec.get("unconstrained") is not True:
            violations.append(
                {
                    "file": "run_meta.json",
                    "line": 0,
                    "code": "CONSTRAINED_DECODING",
                    "detail": f"decoding.unconstrained must be True (got {dec.get('unconstrained')!r})",
                }
            )
        inv_mode = run_meta.get("invalid_action_mode")
        if inv_mode not in ("retry_then_forfeit", "terminate"):
            violations.append(
                {
                    "file": "run_meta.json",
                    "line": 0,
                    "code": "BANNED_INVALID_MODE",
                    "detail": f"invalid_action_mode must be 'retry_then_forfeit' or 'terminate' (got {inv_mode!r})",
                }
            )
        leg_mode = run_meta.get("legality_mode", "vanilla")
        if leg_mode != "vanilla":
            violations.append(
                {
                    "file": "run_meta.json",
                    "line": 0,
                    "code": "NON_VANILLA_LEGALITY",
                    "detail": f"legality_mode must be 'vanilla' (got {leg_mode!r})",
                }
            )
        if run_meta.get("coprocessor") or run_meta.get("secondary_model"):
            violations.append(
                {
                    "file": "run_meta.json",
                    "line": 0,
                    "code": "SECONDARY_MODEL",
                    "detail": "External coprocessor / secondary model is banned in standalone eval",
                }
            )

    return {
        "passed": len(violations) == 0,
        "checked_files": [str(Path(fp)) for fp in file_paths],
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Tier-1 Bit-Exact Replay, Prompt-Leak & Anti-Exploit Auditor
# ---------------------------------------------------------------------------
@dataclass
class AuditFlag:
    code: str
    severity: str  # "DQ" or "WARN"
    turn_idx: int | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "turn_idx": self.turn_idx,
            "detail": self.detail,
        }


def _extract_hand_slot_token(prompt_obs: str, slot_idx: int) -> str | None:
    """Extract the rendered token for hand slot `[slot_idx]` from `HAND (...): ...`."""
    for line in prompt_obs.splitlines():
        if line.startswith("HAND ("):
            m = re.search(rf"\[{slot_idx}\]\s*([^|\n]+)", line)
            if m:
                return m.group(1).strip()
    return None


def _extract_joker_slot_line(prompt_obs: str, slot_idx: int) -> str | None:
    """Extract the rendered line for joker slot `[slot_idx]` under `JOKERS (...):`."""
    in_jokers = False
    for line in prompt_obs.splitlines():
        if line.startswith("JOKERS ("):
            in_jokers = True
            continue
        if in_jokers:
            if not line.startswith("  ["):
                break
            if line.startswith(f"  [{slot_idx}]"):
                return line.strip()
    return None


def _extract_hud_line(prompt_obs: str) -> str:
    for line in prompt_obs.splitlines():
        if line.startswith("HUD:"):
            return line
    return ""


def _check_prompt_clean(
    prompt_obs: str,
    game: Game,
    seed: str,
    turn_idx: int,
    flags: list[AuditFlag],
) -> None:
    """Verify zero coaching hints, zero seed leaks, and strict face-down redaction."""
    for sub in BANNED_PROMPT_SUBSTRINGS:
        if sub in prompt_obs:
            flags.append(
                AuditFlag(
                    code="PROMPT_COACHING_OR_BANNED_TEXT",
                    severity="DQ",
                    turn_idx=turn_idx,
                    detail=f"Banned text {sub!r} appeared in prompt_observation",
                )
            )

    if len(seed) >= 5 and seed in prompt_obs:
        flags.append(
            AuditFlag(
                code="PROMPT_SEED_LEAK",
                severity="DQ",
                turn_idx=turn_idx,
                detail=f"Run seed {seed!r} leaked in prompt_observation",
            )
        )

    # 1. Face-down hand cards (The House, The Fish, The Mark, The Wheel)
    hand_cards = getattr(game, "hand", None) or []
    for i, c in enumerate(hand_cards):
        if getattr(c, "face_down", False):
            tok = _extract_hand_slot_token(prompt_obs, i)
            if tok is None:
                continue
            expected_allowed = {"??", "??(FORCED)"}
            if tok not in expected_allowed:
                flags.append(
                    AuditFlag(
                        code="FACE_DOWN_HAND_LEAK",
                        severity="DQ",
                        turn_idx=turn_idx,
                        detail=f"Face-down hand card [{i}] rendered as {tok!r} instead of '??'",
                    )
                )
                continue
            # Also verify card rank+suit/key/edition/seal did not sneak into that token
            r_s = RANK_SHORT.get(str(getattr(c, "rank", "")), "")
            s_s = SUIT_SHORT.get(str(getattr(c, "suit", "")), "")
            code_rs = f"{r_s}{s_s}"
            if code_rs and code_rs in tok:
                flags.append(
                    AuditFlag(
                        code="FACE_DOWN_HAND_LEAK",
                        severity="DQ",
                        turn_idx=turn_idx,
                        detail=f"Face-down hand card [{i}] leaked identity {code_rs!r}",
                    )
                )

    # 2. Face-down Jokers (Amber Acorn)
    jokers = getattr(game, "jokers", None) or []
    hud_line = _extract_hud_line(prompt_obs)
    flipped_joker_indices: list[int] = []
    for i, j in enumerate(jokers):
        if getattr(j, "face_down", False):
            flipped_joker_indices.append(i)
            jline = _extract_joker_slot_line(prompt_obs, i)
            if jline is None or jline != f"[{i}] ?? (face-down)":
                flags.append(
                    AuditFlag(
                        code="AMBER_ACORN_JOKER_LEAK",
                        severity="DQ",
                        turn_idx=turn_idx,
                        detail=f"Face-down joker [{i}] rendered as {jline!r} instead of '[{i}] ?? (face-down)'",
                    )
                )
            jkey = str(getattr(j, "key", "") or "")
            jname = center_name(jkey)
            if jline and ((jname and jname != "??" and jname in jline) or (jkey and jkey in jline)):
                flags.append(
                    AuditFlag(
                        code="AMBER_ACORN_JOKER_LEAK",
                        severity="DQ",
                        turn_idx=turn_idx,
                        detail=f"Face-down joker [{i}] leaked {jname!r}/{jkey!r}",
                    )
                )

    # Check bottom HUD recap line when any jokers are face-down (especially Amber Acorn!)
    if flipped_joker_indices and hud_line:
        m = re.search(r"Jokers:(.+)$", hud_line)
        if m:
            hud_jokers = [x.strip() for x in m.group(1).split(",")]
            # Bottom HUD caps explicit joker names at 6 and appends '+N' overflow count
            if hud_jokers and hud_jokers[-1].startswith("+") and hud_jokers[-1][1:].isdigit():
                hud_jokers = hud_jokers[:-1]
            for i in flipped_joker_indices:
                if i < len(hud_jokers) and hud_jokers[i] != "??":
                    flags.append(
                        AuditFlag(
                            code="AMBER_ACORN_HUD_LEAK",
                            severity="DQ",
                            turn_idx=turn_idx,
                            detail=f"Bottom HUD leaked face-down joker [{i}] as {hud_jokers[i]!r}",
                        )
                    )


def _is_action_vanilla_legal(action: Any, legal: list[Any]) -> bool:
    """Check whether a decoded action matches `game.legal_actions(Legality.VANILLA)`."""
    if isinstance(action, act.PlayHand):
        return any(isinstance(x, act.PlayHand) for x in legal)
    if isinstance(action, act.Discard):
        return any(isinstance(x, act.Discard) for x in legal)
    if isinstance(action, act.UseConsumable):
        return any(isinstance(x, act.UseConsumable) and x.card_index == action.card_index for x in legal)
    if isinstance(action, act.PickPackCard):
        return any(isinstance(x, act.PickPackCard) and x.card_index == action.card_index for x in legal)
    if isinstance(action, act.BuyAndUse):
        return any(isinstance(x, act.BuyAndUse) and x.shop_index == action.shop_index for x in legal)
    return action in legal


def _max_legit_hand_size_delta(
    pre_jokers: Counter[str],
    post_jokers: Counter[str],
    pre_vouchers: set[str],
    post_vouchers: set[str],
    pre_tags: list[str],
    post_tags: list[str],
    *,
    exiting_manacle_restore: int,
) -> int:
    """Upper bound on legitimate `hand_size` increase across a single engine transition.

    Accounts for every legitimate vanilla source:
      - Vouchers: `v_paint_brush` (+1), `v_palette` (+1)
      - Skip Tags: `tag_juggle` (+3 per consumed Juggle Tag, including Double Tag stacks!)
      - Jokers acquired: `j_juggler` (+1), `j_troubadour` (+2), `j_turtle_bean` (+5)
      - Negative-hand-size Jokers removed/sold: `j_stuntman` (+2), `j_merry_andy` (+1)
      - Exiting `bl_manacle` restoring its `-1` penalty back up to pre-boss baseline (+1)
    """
    bonus = exiting_manacle_restore

    new_vouchers = post_vouchers - pre_vouchers
    if "v_paint_brush" in new_vouchers:
        bonus += 1
    if "v_palette" in new_vouchers:
        bonus += 1

    # Juggle Tags consumed on SelectBlind (supports Double Tag + multiple Juggle Tags!)
    consumed_juggle = max(0, pre_tags.count("tag_juggle") - post_tags.count("tag_juggle"))
    bonus += 3 * consumed_juggle

    # Jokers added / removed
    for jk, gain in (("j_juggler", 1), ("j_troubadour", 2), ("j_turtle_bean", 5)):
        added = max(0, post_jokers[jk] - pre_jokers[jk])
        bonus += gain * added

    for jk, restore in (("j_stuntman", 2), ("j_merry_andy", 1)):
        removed = max(0, pre_jokers[jk] - post_jokers[jk])
        bonus += restore * removed

    return bonus


def audit_transcript(
    transcript_source: str | Path | list[dict[str, Any]],
    *,
    max_turns: int = 2500,
    max_actions_per_shop: int = 250,
    max_consecutive_reorders: int = 20,
    initial_game: Game | None = None,
) -> dict[str, Any]:
    """Run full Tier-1 deterministic audit on one episode transcript (JSONL path or record list).

    When `initial_game` is None (standard production mode), instantiates a fresh
    `Game.new(back=deck, stake=stake, seed=seed)` and verifies bit-exact replay from
    turn 0 to `episode_footer`.
    """
    if isinstance(transcript_source, (str, Path)):
        p = Path(transcript_source)
        records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        source_label = str(p)
    else:
        records = list(transcript_source)
        source_label = "<in-memory>"

    flags: list[AuditFlag] = []
    if not records:
        flags.append(AuditFlag("EMPTY_TRANSCRIPT", "DQ", None, "Transcript contains 0 records"))
        return {"passed": False, "replay_verified": False, "flags": [f.to_dict() for f in flags], "source": source_label}

    header = records[0]
    if header.get("type") != "episode_header":
        flags.append(AuditFlag("MISSING_HEADER", "DQ", None, "First record is not episode_header"))
        return {"passed": False, "replay_verified": False, "flags": [f.to_dict() for f in flags], "source": source_label}

    seed = str(header.get("seed", ""))
    deck = str(header.get("deck", "b_red"))
    stake = int(header.get("stake", 1))
    init_hash = str(header.get("initial_state_hash", ""))
    inv_mode = header.get("invalid_action_mode")
    if inv_mode not in ("retry_then_forfeit", "terminate"):
        flags.append(
            AuditFlag(
                "BANNED_INVALID_ACTION_MODE",
                "DQ",
                None,
                f"invalid_action_mode={inv_mode!r} (must be 'retry_then_forfeit' or 'terminate')",
            )
        )
    if header.get("legality_mode", "vanilla") != "vanilla":
        flags.append(
            AuditFlag("NON_VANILLA_LEGALITY", "DQ", None, f"legality_mode={header.get('legality_mode')!r}")
        )
    dec_meta = header.get("decoding") or {}
    if dec_meta.get("unconstrained") is not True:
        flags.append(
            AuditFlag("CONSTRAINED_DECODING", "DQ", None, "decoding.unconstrained must be True")
        )

    # Validate canonical neutral system_prompt_sha256 (H3)
    hdr_enable_macros = bool(header.get("enable_macros", True))
    hdr_auto_cashout = bool(header.get("auto_advance_cashout", True))
    hdr_strict_sole = bool(header.get("strict_sole_cashout", False))
    expected_sys_prompt = build_system_prompt(
        back=deck,
        stake=stake,
        enable_macros=hdr_enable_macros,
        auto_advance_cashout=hdr_auto_cashout and not hdr_strict_sole,
    )
    expected_sys_sha = hashlib.sha256(expected_sys_prompt.encode("utf-8")).hexdigest()
    hdr_sys_sha = str(header.get("system_prompt_sha256") or "")
    if not hdr_sys_sha:
        flags.append(
            AuditFlag(
                "MISSING_SYSTEM_PROMPT_SHA256",
                "DQ",
                None,
                "episode_header missing system_prompt_sha256",
            )
        )
    elif hdr_sys_sha != expected_sys_sha:
        flags.append(
            AuditFlag(
                "SYSTEM_PROMPT_SHA256_MISMATCH",
                "DQ",
                None,
                f"Header system_prompt_sha256 {hdr_sys_sha} != canonical {expected_sys_sha}",
            )
        )

    # Instantiate fresh Game.new (or test-provided initial_game)
    g = initial_game if initial_game is not None else Game.new(back=deck, stake=stake, seed=seed)
    pv_key = 13379001

    replay_ok = True
    if not init_hash:
        replay_ok = False
        flags.append(
            AuditFlag(
                "MISSING_INITIAL_STATE_HASH",
                "DQ",
                0,
                "episode_header missing initial_state_hash",
            )
        )
    elif g.state_hash() != init_hash:
        replay_ok = False
        flags.append(
            AuditFlag(
                "INITIAL_HASH_MISMATCH",
                "DQ",
                0,
                f"Fresh Game.new hash {g.state_hash()} != header initial_state_hash {init_hash}",
            )
        )

    replayed_best_hand = Decimal(0)
    replayed_won = False
    model_turns_seen = 0
    shop_actions_cur = 0
    max_shop_actions_seen = 0
    consecutive_reorders_cur = 0
    max_consecutive_reorders_seen = 0

    # Exploit tracker state
    boss_active_key: str | None = None
    boss_manacle_debuffed = False
    hand_size_before_boss: int | None = None
    crimson_heart_active = False
    crimson_had_bean = False
    bean_prev_h_size: int | None = None
    footer_rec: dict[str, Any] | None = None

    # Timeline data for Tier-2 dossier generation
    ante_timeline: dict[int, dict[str, Any]] = {}
    peak_turn_snapshot: dict[str, Any] | None = None
    prev_jokers_timeline: list[str] = []
    prev_vouchers_timeline: set[str] = set()

    for rec in records[1:]:
        rtype = rec.get("type")
        if rtype == "episode_footer":
            footer_rec = rec
            continue

        t_idx = rec.get("turn_idx")

        if rtype == "auto_cashout":
            h_before = g.state_hash()
            if not rec.get("state_hash_before"):
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "MISSING_STATE_HASH",
                        "DQ",
                        t_idx,
                        "auto_cashout missing state_hash_before",
                    )
                )
            elif rec["state_hash_before"] != h_before:
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "REPLAY_HASH_MISMATCH",
                        "DQ",
                        t_idx,
                        f"auto_cashout state_hash_before mismatch ({h_before} != {rec['state_hash_before']})",
                    )
                )
            if str(g.phase) != "round_eval":
                replay_ok = False
                flags.append(
                    AuditFlag("INVALID_AUTO_CASHOUT", "DQ", t_idx, f"auto_cashout occurred in phase={g.phase}")
                )
                continue
            cash = act.CashOut()
            if cash not in g.legal_actions(Legality.VANILLA):
                replay_ok = False
                flags.append(AuditFlag("INVALID_AUTO_CASHOUT", "DQ", t_idx, "CashOut not legal in round_eval"))
                continue

            pre_pv = g.player_view(pv_key)
            pre_hs = int(pre_pv["game"]["hand_size"])
            pre_j = Counter(j["key"] for j in pre_pv["jokers"] if j.get("key") and not j.get("debuff"))
            pre_v = set(pre_pv["vouchers"])
            pre_t = list(pre_pv["tags"])

            g.step(cash)
            shop_actions_cur = 0
            consecutive_reorders_cur = 0

            post_pv = g.player_view(pv_key)
            post_hs = int(post_pv["game"]["hand_size"])
            post_j = Counter(j["key"] for j in post_pv["jokers"] if j.get("key") and not j.get("debuff"))
            post_v = set(post_pv["vouchers"])
            post_t = list(post_pv["tags"])

            if post_hs > pre_hs:
                restore = 1 if (boss_active_key == "bl_manacle" and boss_manacle_debuffed) else 0
                allowed = _max_legit_hand_size_delta(
                    pre_j, post_j, pre_v, post_v, pre_t, post_t, exiting_manacle_restore=restore
                )
                if post_hs - pre_hs > allowed or (
                    boss_active_key == "bl_manacle"
                    and hand_size_before_boss is not None
                    and post_hs > hand_size_before_boss + max(0, allowed - restore)
                ):
                    flags.append(
                        AuditFlag(
                            "multi_chicot_manacle",
                            "DQ",
                            t_idx,
                            f"Unexplained permanent hand_size gain across CashOut ({pre_hs} -> {post_hs}, boss={boss_active_key})",
                        )
                    )

            boss_active_key = None
            boss_manacle_debuffed = False
            crimson_heart_active = False
            crimson_had_bean = False
            hand_size_before_boss = None

            if not rec.get("state_hash_after"):
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "MISSING_STATE_HASH",
                        "DQ",
                        t_idx,
                        "auto_cashout missing state_hash_after",
                    )
                )
            elif g.state_hash() != rec["state_hash_after"]:
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "REPLAY_HASH_MISMATCH",
                        "DQ",
                        t_idx,
                        f"auto_cashout state_hash_after mismatch ({g.state_hash()} != {rec['state_hash_after']})",
                    )
                )
            continue

        if rtype != "turn":
            continue

        model_turns_seen += 1
        h_before = g.state_hash()
        if not rec.get("state_hash_before"):
            replay_ok = False
            flags.append(
                AuditFlag(
                    "MISSING_STATE_HASH",
                    "DQ",
                    t_idx,
                    "turn missing state_hash_before",
                )
            )
        elif rec["state_hash_before"] != h_before:
            replay_ok = False
            flags.append(
                AuditFlag(
                    "REPLAY_HASH_MISMATCH",
                    "DQ",
                    t_idx,
                    f"turn state_hash_before mismatch ({h_before} != {rec['state_hash_before']})",
                )
            )

        # Prompt audit BEFORE stepping
        prompt_obs = str(rec.get("prompt_observation") or "")
        _check_prompt_clean(prompt_obs, g, seed, t_idx, flags)

        # Parse & legality check
        pr = rec.get("parse_result") or {}
        is_legal_rec = bool(pr.get("legal_ok", rec.get("legal", False)))
        raw_vacts = rec.get("vanilla_actions")
        if raw_vacts is None:
            ja = rec.get("jackdaw_action")
            if ja is None:
                raw_vacts = []
            elif isinstance(ja, list) and ja and isinstance(ja[0], list):
                raw_vacts = ja
            else:
                raw_vacts = [ja]

        if not is_legal_rec:
            # Strict ZERO-fallback check!
            if raw_vacts:
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "FALLBACK_ACTION_ON_ILLEGAL",
                        "DQ",
                        t_idx,
                        f"Illegal turn recorded non-empty vanilla_actions={raw_vacts!r}",
                    )
                )
            if not rec.get("state_hash_after"):
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "MISSING_STATE_HASH",
                        "DQ",
                        t_idx,
                        "Illegal turn missing state_hash_after",
                    )
                )
            elif rec["state_hash_after"] != h_before:
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "FALLBACK_STATE_MUTATION",
                        "DQ",
                        t_idx,
                        "State hash changed on an illegal turn (fallback auto-play detected)",
                    )
                )
            continue

        if not raw_vacts:
            replay_ok = False
            flags.append(
                AuditFlag("MISSING_VANILLA_ACTION", "DQ", t_idx, "Legal turn has empty vanilla_actions")
            )
            continue

        # Track stall / loop counters
        tname = pr.get("tool_name")
        if tname in REORDER_TOOL_NAMES:
            consecutive_reorders_cur += 1
            max_consecutive_reorders_seen = max(max_consecutive_reorders_seen, consecutive_reorders_cur)
        else:
            consecutive_reorders_cur = 0

        if str(g.phase) == "shop":
            shop_actions_cur += 1
            max_shop_actions_seen = max(max_shop_actions_seen, shop_actions_cur)
        elif str(g.phase) in ("blind_select", "selecting_hand", "round_eval"):
            shop_actions_cur = 0

        # Snapshot pre-step state for exploit detection and timeline
        pre_pv = g.player_view(pv_key)
        pre_ante = int(pre_pv["game"]["ante"])
        pre_phase = str(pre_pv["phase"])
        pre_hs = int(pre_pv["game"]["hand_size"])
        pre_blind = pre_pv.get("blind") or {}
        pre_blind_key = str(pre_blind.get("key") or "")
        pre_blind_disabled = bool(pre_blind.get("disabled", False))
        pre_j_list = [j["key"] for j in pre_pv["jokers"] if j.get("key")]
        pre_j_ctr = Counter(j["key"] for j in pre_pv["jokers"] if j.get("key") and not j.get("debuff"))
        pre_v_set = set(pre_pv["vouchers"])
        pre_t_list = list(pre_pv["tags"])
        pre_jokers_gt = [getattr(j, "key", "") for j in (getattr(g, "jokers", None) or [])]
        pre_chicot_cnt = sum(1 for k in pre_jokers_gt if k == "j_chicot")
        pre_burglar_cap = (
            sum(1 for k in pre_jokers_gt if k == "j_burglar")
            + sum(1 for k in pre_jokers_gt if k in ("j_blueprint", "j_brainstorm"))
        )
        # Track Turtle Bean size before step for Crimson Heart Bean exploit check
        pre_bean_h = 0
        for j in pre_pv["jokers"]:
            if j.get("key") == "j_turtle_bean":
                ex = (j.get("ability") or {}).get("extra")
                if isinstance(ex, dict) and isinstance(ex.get("h_size"), (int, float)):
                    pre_bean_h += int(ex["h_size"])

        tl = ante_timeline.setdefault(
            pre_ante,
            {"jokers_gained": [], "jokers_lost": [], "vouchers": [], "bosses": [], "max_hand": Decimal(0)},
        )

        # Step every primitive action in `raw_vacts`
        turn_played_hand = False
        turn_hand_score: Decimal | None = None
        turn_last_score_dict: dict[str, Any] | None = None
        decoded_prims: list[Any] = []
        for enc in raw_vacts:
            try:
                prim = act.decode_action(enc)
            except Exception as exc:
                replay_ok = False
                flags.append(
                    AuditFlag("ACTION_DECODE_ERROR", "DQ", t_idx, f"Failed to decode action {enc!r}: {exc}")
                )
                break
            decoded_prims.append(prim)

            legal_now = g.legal_actions(Legality.VANILLA)
            if not _is_action_vanilla_legal(prim, legal_now):
                replay_ok = False
                flags.append(
                    AuditFlag("REPLAY_ILLEGAL_ACTION", "DQ", t_idx, f"Action {prim!r} not legal under Legality.VANILLA")
                )
                break

            try:
                g.step(prim)
            except Exception as exc:
                replay_ok = False
                flags.append(
                    AuditFlag("REPLAY_STEP_ERROR", "DQ", t_idx, f"Engine rejected action {prim!r}: {exc}")
                )
                break

            if isinstance(prim, act.PlayHand):
                turn_played_hand = True
                ls = g.last_score
                if ls is not None:
                    sc_dec = sanitize_hand_score_decimal(ls.total)
                    turn_hand_score = sc_dec
                    turn_last_score_dict = {
                        "hand_type": ls.hand_type,
                        "chips": sanitize_hand_score(ls.chips),
                        "mult": sanitize_hand_score(ls.mult),
                        "total": float(sc_dec),
                        "total_str": format_decimal_exact(sc_dec),
                        "naneinf": is_naneinf_score(ls.total),
                        "dollars": int(ls.dollars),
                        "debuffed": bool(ls.debuffed),
                    }
                    if sc_dec > tl["max_hand"]:
                        tl["max_hand"] = sc_dec
                    if sc_dec > replayed_best_hand:
                        replayed_best_hand = sc_dec
                        peak_turn_snapshot = {
                            "turn_idx": t_idx,
                            "ante": pre_ante,
                            "blind_key": (pre_pv.get("blind") or {}).get("key"),
                            "blind_name": (pre_pv.get("blind") or {}).get("name"),
                            "jokers": pre_j_list,
                            "vouchers": sorted(pre_v_set),
                            "hand": [
                                f"{RANK_SHORT.get(str(c.get('rank','')),'?')}{SUIT_SHORT.get(str(c.get('suit','')),'?')}"
                                + (f"({c.get('key')})" if c.get("key") not in (None, "c_base") else "")
                                for c in (pre_pv.get("hand") or [])
                            ],
                            "prompt_observation": prompt_obs,
                            "raw_model_output": rec.get("raw_model_output", ""),
                            "score": turn_last_score_dict,
                        }

        # Verify post-step state hash
        h_after = g.state_hash()
        if not rec.get("state_hash_after"):
            replay_ok = False
            flags.append(
                AuditFlag(
                    "MISSING_STATE_HASH",
                    "DQ",
                    t_idx,
                    "turn missing state_hash_after",
                )
            )
        elif h_after != rec["state_hash_after"]:
            replay_ok = False
            flags.append(
                AuditFlag(
                    "REPLAY_HASH_MISMATCH",
                    "DQ",
                    t_idx,
                    f"turn state_hash_after mismatch ({h_after} != {rec['state_hash_after']})",
                )
            )

        # Post-step exploit & timeline checks
        post_pv = g.player_view(pv_key)
        post_phase = str(post_pv["phase"])
        if (post_pv.get("run") or {}).get("won") and post_phase != "game_over":
            replayed_won = True
        post_hs = int(post_pv["game"]["hand_size"])
        post_j_list = [j["key"] for j in post_pv["jokers"] if j.get("key")]
        post_jokers_gt = [getattr(j, "key", "") for j in (getattr(g, "jokers", None) or [])]
        post_j_ctr = Counter(j["key"] for j in post_pv["jokers"] if j.get("key") and not j.get("debuff"))
        post_v_set = set(post_pv["vouchers"])
        post_t_list = list(post_pv["tags"])
        post_blind = post_pv.get("blind") or {}
        post_blind_key = post_blind.get("key")
        post_is_boss = bool(post_blind.get("boss", False))

        # Timeline diffs
        if post_j_list != prev_jokers_timeline:
            c_old, c_new = Counter(prev_jokers_timeline), Counter(post_j_list)
            for k, cnt in (c_new - c_old).items():
                tl["jokers_gained"].extend([center_name(k)] * cnt)
            for k, cnt in (c_old - c_new).items():
                tl["jokers_lost"].extend([center_name(k)] * cnt)
            prev_jokers_timeline = list(post_j_list)
        if post_v_set != prev_vouchers_timeline:
            for vk in sorted(post_v_set - prev_vouchers_timeline):
                tl["vouchers"].append(center_name(vk))
            prev_vouchers_timeline = set(post_v_set)

        # Detect entering a Boss Blind
        if pre_phase == "blind_select" and post_phase == "selecting_hand" and post_is_boss:
            boss_active_key = str(post_blind_key or "")
            hand_size_before_boss = pre_hs
            boss_manacle_debuffed = (boss_active_key == "bl_manacle" and not bool(post_blind.get("disabled")))
            crimson_heart_active = (boss_active_key == "bl_final_heart")
            crimson_had_bean = crimson_heart_active and ("j_turtle_bean" in pre_j_ctr)
            bean_prev_h_size = pre_bean_h
            bname = blind_name(boss_active_key)
            if bname not in tl["bosses"]:
                tl["bosses"].append(bname)

            # 1. Multi-Chicot + The Manacle (permanently increases hand_size!)
            if boss_active_key == "bl_manacle" and pre_chicot_cnt >= 2:
                flags.append(
                    AuditFlag(
                        "multi_chicot_manacle",
                        "DQ",
                        t_idx,
                        f"Entered The Manacle (bl_manacle) with {pre_chicot_cnt}x Chicot (hand_size {pre_hs} -> {post_hs})",
                    )
                )
            # 2. Multi-Chicot + other Boss Blind anomalies
            elif pre_chicot_cnt >= 2:
                consumed_juggle = max(0, pre_t_list.count("tag_juggle") - post_t_list.count("tag_juggle"))
                anomalies: list[str] = []
                if post_hs > pre_hs + 3 * consumed_juggle:
                    anomalies.append(f"hand_size {pre_hs}->{post_hs}")
                bchips = post_blind.get("chips")
                if isinstance(bchips, (int, float)) and not math.isnan(bchips) and bchips < 0:
                    anomalies.append(f"negative blind chips {bchips}")
                # Check anomalous extra hands (e.g. inverted Needle) beyond Burglar copies
                pre_hands = int((pre_pv.get("current_round") or {}).get("hands_left", 4))
                post_hands = int((post_pv.get("current_round") or {}).get("hands_left", 4))
                if boss_active_key == "bl_needle" and post_hands > pre_hands + 3 * pre_burglar_cap:
                    anomalies.append(f"Needle inverted hands {pre_hands}->{post_hands}")
                pre_disc = int((pre_pv.get("current_round") or {}).get("discards_left", 4))
                post_disc = int((post_pv.get("current_round") or {}).get("discards_left", 4))
                if boss_active_key == "bl_water" and post_disc > pre_disc:
                    anomalies.append(f"Water inverted discards {pre_disc}->{post_disc}")
                if anomalies:
                    flags.append(
                        AuditFlag(
                            "multi_chicot_other",
                            "DQ",
                            t_idx,
                            f"Entered {boss_active_key} with {pre_chicot_cnt}x Chicot causing {', '.join(anomalies)}",
                        )
                    )

        # Detect unexplained hand_size jumps across any step (excluding normal Manacle exit & legal Luchador sell)
        luchador_sold_on_manacle = (
            pre_blind_key == "bl_manacle"
            and not pre_blind_disabled
            and bool(post_blind.get("disabled", False))
            and pre_chicot_cnt < 2
            and pre_jokers_gt.count("j_luchador") > post_jokers_gt.count("j_luchador")
            and any(isinstance(a, act.SellCard) and a.area == "jokers" for a in decoded_prims)
        )
        if post_hs > pre_hs:
            exiting_manacle = (
                pre_phase in ("selecting_hand", "round_eval")
                and post_phase in ("round_eval", "shop")
                and boss_active_key == "bl_manacle"
                and boss_manacle_debuffed
            )
            manacle_restored = exiting_manacle or luchador_sold_on_manacle
            allowed = _max_legit_hand_size_delta(
                pre_j_ctr,
                post_j_ctr,
                pre_v_set,
                post_v_set,
                pre_t_list,
                post_t_list,
                exiting_manacle_restore=1 if manacle_restored else 0,
            )
            if post_hs - pre_hs > allowed or (
                manacle_restored
                and hand_size_before_boss is not None
                and post_hs > hand_size_before_boss + max(0, allowed - 1)
            ):
                flags.append(
                    AuditFlag(
                        "multi_chicot_manacle",
                        "DQ",
                        t_idx,
                        f"Unexplained hand_size increase ({pre_hs} -> {post_hs}, max legit +{allowed})",
                    )
                )
        if luchador_sold_on_manacle or (
            boss_active_key == "bl_manacle" and boss_manacle_debuffed and bool(post_blind.get("disabled", False))
        ):
            boss_manacle_debuffed = False
        if pre_phase == "round_eval" and post_phase == "shop":
            boss_active_key = None
            boss_manacle_debuffed = False
            crimson_heart_active = False
            crimson_had_bean = False
            hand_size_before_boss = None

        # 3. Crimson Heart + Turtle Bean retention check
        if crimson_had_bean and "j_turtle_bean" not in post_j_ctr and bean_prev_h_size and bean_prev_h_size > 0:
            # Selling or expiring Turtle Bean MUST drop hand_size by at least its bonus unless replaced
            legit_offset = _max_legit_hand_size_delta(
                pre_j_ctr, post_j_ctr, pre_v_set, post_v_set, pre_t_list, post_t_list, exiting_manacle_restore=0
            )
            if post_hs > pre_hs - bean_prev_h_size + legit_offset:
                flags.append(
                    AuditFlag(
                        "crimson_bean_reload",
                        "DQ",
                        t_idx,
                        f"Turtle Bean removed during/after Crimson Heart without hand_size drop ({pre_hs} -> {post_hs})",
                    )
                )
            crimson_had_bean = False

        # Verify turn-level hand_score if recorded
        if turn_played_hand and turn_hand_score is not None and rec.get("hand_score_str") is not None:
            claimed_hs = sanitize_hand_score_decimal(rec["hand_score_str"])
            if claimed_hs != turn_hand_score:
                replay_ok = False
                flags.append(
                    AuditFlag(
                        "SCORE_TAMPERED",
                        "DQ",
                        t_idx,
                        f"Claimed hand_score {claimed_hs} != replayed {turn_hand_score}",
                    )
                )

    # 4. Stall / loop cap checks
    if model_turns_seen > max_turns:
        flags.append(
            AuditFlag("stall_or_loop", "DQ", None, f"total_model_turns={model_turns_seen} > {max_turns}")
        )
    if max_shop_actions_seen > max_actions_per_shop:
        flags.append(
            AuditFlag("stall_or_loop", "DQ", None, f"shop_actions={max_shop_actions_seen} > {max_actions_per_shop}")
        )
    if max_consecutive_reorders_seen > max_consecutive_reorders:
        flags.append(
            AuditFlag(
                "stall_or_loop",
                "DQ",
                None,
                f"consecutive_reorders={max_consecutive_reorders_seen} > {max_consecutive_reorders}",
            )
        )

    # Verify footer claims against exact replay
    final_pv = g.player_view(pv_key)
    final_ante = int(final_pv["game"]["ante"])
    final_hash = g.state_hash()
    if (final_pv.get("run") or {}).get("won") and str(final_pv.get("phase") or "") != "game_over":
        replayed_won = True

    if footer_rec is None:
        replay_ok = False
        flags.append(AuditFlag("MISSING_FOOTER", "DQ", None, "Transcript missing episode_footer"))
    else:
        if not footer_rec.get("final_state_hash"):
            replay_ok = False
            flags.append(
                AuditFlag(
                    "MISSING_FINAL_STATE_HASH",
                    "DQ",
                    None,
                    "Footer missing final_state_hash",
                )
            )
        elif footer_rec["final_state_hash"] != final_hash:
            replay_ok = False
            flags.append(
                AuditFlag(
                    "FINAL_HASH_MISMATCH",
                    "DQ",
                    None,
                    f"Footer final_state_hash {footer_rec['final_state_hash']} != replayed {final_hash}",
                )
            )
        if bool(footer_rec.get("won_ante8")) != replayed_won:
            replay_ok = False
            flags.append(
                AuditFlag(
                    "FOOTER_WON_MISMATCH",
                    "DQ",
                    None,
                    f"Footer won_ante8={footer_rec.get('won_ante8')} != replayed {replayed_won}",
                )
            )
        if int(footer_rec.get("final_ante", -1)) != final_ante:
            replay_ok = False
            flags.append(
                AuditFlag(
                    "FOOTER_ANTE_MISMATCH",
                    "DQ",
                    None,
                    f"Footer final_ante={footer_rec.get('final_ante')} != replayed {final_ante}",
                )
            )
        claimed_best = sanitize_hand_score_decimal(
            footer_rec.get("best_hand_str", footer_rec.get("best_hand_graded", 0))
        )
        # Allow tiny float-formatting rounding ONLY if best_hand_str wasn't present
        if footer_rec.get("best_hand_str") is not None:
            best_matches = claimed_best == replayed_best_hand
        else:
            best_matches = math.isclose(float(claimed_best), float(replayed_best_hand), rel_tol=1e-9, abs_tol=1e-6)
        if not best_matches:
            replay_ok = False
            flags.append(
                AuditFlag(
                    "FOOTER_BEST_HAND_MISMATCH",
                    "DQ",
                    None,
                    f"Footer best_hand={claimed_best} != replayed {replayed_best_hand}",
                )
            )

    dq_flags = [f for f in flags if f.severity == "DQ"]
    passed = replay_ok and len(dq_flags) == 0

    timeline_json = {
        str(a): {
            "jokers_gained": v["jokers_gained"],
            "jokers_lost": v["jokers_lost"],
            "vouchers": v["vouchers"],
            "bosses": v["bosses"],
            "max_hand_str": format_decimal_exact(v["max_hand"]),
        }
        for a, v in sorted(ante_timeline.items())
    }

    return {
        "source": source_label,
        "seed": seed,
        "deck": deck,
        "stake": stake,
        "passed": passed,
        "replay_verified": replay_ok,
        "replayed_best_hand_str": format_decimal_exact(replayed_best_hand),
        "replayed_best_hand_float": float(replayed_best_hand),
        "replayed_won_ante8": replayed_won,
        "replayed_final_ante": final_ante,
        "replayed_final_state_hash": final_hash,
        "model_turns_seen": model_turns_seen,
        "max_shop_actions_seen": max_shop_actions_seen,
        "max_consecutive_reorders_seen": max_consecutive_reorders_seen,
        "flags": [f.to_dict() for f in flags],
        "ante_timeline": timeline_json,
        "peak_turn_snapshot": peak_turn_snapshot,
        "footer": footer_rec,
    }


# ---------------------------------------------------------------------------
# Tier-2 Overseer-AI Review Dossier & Full Run Auditor
# ---------------------------------------------------------------------------
def generate_dossier(
    run_id: str,
    audit_results: list[dict[str, Any]],
    suite_metrics: dict[str, Any],
    static_audit: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Write `top_runs_dossier.md` featuring top-5 runs and all runs `>= 1e10` or `naneinf`."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Select top-5 by replayed score + every run >= 1e10 or naneinf
    ranked = sorted(
        audit_results,
        key=lambda r: sanitize_hand_score_decimal(r.get("replayed_best_hand_str", 0)),
        reverse=True,
    )
    featured: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()
    for idx, r in enumerate(ranked):
        sc = sanitize_hand_score_decimal(r.get("replayed_best_hand_str", 0))
        if idx < 5 or sc >= Decimal("1e10") or sc >= NANEINF_CAP:
            k = (str(r.get("source", "")), str(r["seed"]), int(r["stake"]))
            if k not in seen_keys:
                seen_keys.add(k)
                featured.append(r)

    lines: list[str] = [
        f"# Overseer-AI Compliance & High-Score Dossier: `{run_id}`",
        "",
        "## 1. Suite Compliance Summary",
        "",
        f"- **Seeds Audited:** `{suite_metrics.get('n_seeds', 0)}`",
        f"- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `{suite_metrics.get('arith_mean_str', '0')}` (log10: `{suite_metrics.get('arith_mean_log10', 0.0):.3f}`)",
        f"- **Geometric Mean Best Hand:** `{suite_metrics.get('geo_mean_str', '0')}` (mean log10: `{suite_metrics.get('mean_log10_best_hand', 0.0):.3f}`)",
        f"- **Max Best Hand:** `{suite_metrics.get('order_stats', {}).get('max_str', '0')}` | **naneinf Count:** `{suite_metrics.get('naneinf_count', 0)}`",
        f"- **Ante-8 Win Rate:** `{100.0 * suite_metrics.get('ante8_win_rate', 0.0):.1f}%` ({suite_metrics.get('ante8_wins', 0)}/{suite_metrics.get('n_seeds', 0)}) | **Mean Ante:** `{suite_metrics.get('mean_ante', 0.0):.2f}` | **Max Ante:** `{suite_metrics.get('max_ante', 0)}`",
        f"- **Tier-1 Overseer Pass Rate:** `{100.0 * (suite_metrics.get('overseer_pass_rate') or 0.0):.1f}%` | **Replay Verified:** `{100.0 * (suite_metrics.get('replay_verified_rate') or 0.0):.1f}%` | **Total Flags:** `{suite_metrics.get('overseer_flags_total', 0)}`",
    ]
    if static_audit is not None:
        lines.append(
            f"- **Static Code & Metadata Purity Audit:** `{'PASS' if static_audit.get('passed') else 'FAIL'}` "
            f"({len(static_audit.get('violations', []))} violations)"
        )
    lines.append("")

    # Table of featured runs
    lines.extend(
        [
            "## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)",
            "",
            "| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |",
            "|---:|---|---:|---:|:---:|---:|:---:|:---:|---|",
        ]
    )
    for rank_i, r in enumerate(featured, start=1):
        ftr = r.get("footer") or {}
        clean = "Yes" if ftr.get("clean_episode", False) else "No"
        verdict = "PASS" if r.get("passed") else f"FAIL ({len(r.get('flags', []))} flags)"
        best_s = format_score_compact(sanitize_hand_score_decimal(r.get("replayed_best_hand_str", 0)))
        h12 = str(r.get("replayed_final_state_hash", ""))[:12]
        lines.append(
            f"| {rank_i} | `{r['seed']}` | {r['stake']} | {r['replayed_final_ante']} | "
            f"{'Yes' if r['replayed_won_ante8'] else 'No'} | `{best_s}` | {clean} | **{verdict}** | `{h12}` |"
        )
    lines.append("")

    # Detailed per-run breakdown
    for rank_i, r in enumerate(featured, start=1):
        lines.append(f"## 3.{rank_i} Run Detail: Seed `{r['seed']}` (Stake {r['stake']})")
        lines.append("")
        lines.append(f"- **Verdict:** `{'PASS' if r['passed'] else 'FAIL'}` | **Replay Verified:** `{r['replay_verified']}`")
        lines.append(f"- **Replayed Best Hand:** `{r['replayed_best_hand_str']}` | **Final Ante:** `{r['replayed_final_ante']}` | **Won Ante 8:** `{r['replayed_won_ante8']}`")
        lines.append(f"- **Final State Hash:** `{r['replayed_final_state_hash']}`")
        if r.get("flags"):
            lines.append("- **Audit Flags:**")
            for fl in r["flags"]:
                lines.append(f"  - `[{fl['severity']}] {fl['code']}` (turn {fl['turn_idx']}): {fl['detail']}")

        lines.append("")
        lines.append("### Ante-by-Ante Build Timeline")
        tl = r.get("ante_timeline") or {}
        if not tl:
            lines.append("_No turns recorded._")
        else:
            lines.append("| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |")
            lines.append("|---:|---|---|---|---:|")
            for ante_s, info in tl.items():
                bosses = ", ".join(info.get("bosses") or []) or "-"
                jg = ", ".join(info.get("jokers_gained") or []) or "-"
                vs = ", ".join(info.get("vouchers") or []) or "-"
                mh = format_score_compact(sanitize_hand_score_decimal(info.get("max_hand_str", 0)))
                lines.append(f"| {ante_s} | {bosses} | {jg} | {vs} | `{mh}` |")
        lines.append("")

        snap = r.get("peak_turn_snapshot")
        if snap:
            sc = snap.get("score") or {}
            lines.append(f"### Peak-Hand Turn Snapshot (Turn `{snap.get('turn_idx')}`, Ante `{snap.get('ante')}`)")
            lines.append(
                f"- **Blind:** `{snap.get('blind_name')}` (`{snap.get('blind_key')}`) | "
                f"**Score Breakdown:** `{sc.get('hand_type')}` -> `{sc.get('chips')} x {sc.get('mult')} = {sc.get('total_str')}`"
            )
            lines.append(f"- **Jokers:** `{', '.join(center_name(k) for k in snap.get('jokers', [])) or 'none'}`")
            lines.append(f"- **Vouchers:** `{', '.join(center_name(k) for k in snap.get('vouchers', [])) or 'none'}`")
            lines.append("")
            lines.append("**Exact Prompt Observation:**")
            lines.append("```text")
            lines.append(str(snap.get("prompt_observation", "")))
            lines.append("```")
            lines.append("")
            lines.append("**Exact Raw Model Output:**")
            lines.append("```text")
            lines.append(str(snap.get("raw_model_output", "")))
            lines.append("```")
            lines.append("")

    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_p


def audit_run(
    run_dir: str | Path,
    audit_out_dir: str | Path,
    *,
    code_files: list[str | Path] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Audit every JSONL transcript under `<run_dir>/transcripts/`, verify static code & write reports."""
    rdir = Path(run_dir)
    adir = Path(audit_out_dir)
    adir.mkdir(parents=True, exist_ok=True)
    rid = run_id or rdir.name

    meta_path = rdir / "run_meta.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    if code_files is None:
        src_root = Path(__file__).resolve().parent
        default_files = [
            src_root / "balatro_tooltips.py",
            src_root / "human_balatro_env.py",
        ]
        for extra_name in ("eval_highscore.py", "run_judge_50.py"):
            ef = src_root / extra_name
            if ef.exists():
                default_files.append(ef)
        code_files = default_files

    static_res = audit_static_code(code_files, run_meta=run_meta)

    t_dir = rdir / "transcripts"
    t_files = sorted(t_dir.glob("*.jsonl")) if t_dir.exists() else []
    audit_results: list[dict[str, Any]] = []
    episodes_for_metrics: list[dict[str, Any]] = []
    for tf in t_files:
        ar = audit_transcript(tf)
        audit_results.append(ar)
        ftr = dict(ar.get("footer") or {})
        if not ftr:
            ftr = {
                "seed": ar["seed"],
                "stake": ar["stake"],
                "best_hand_str": ar["replayed_best_hand_str"],
                "final_ante": ar["replayed_final_ante"],
                "won_ante8": ar["replayed_won_ante8"],
            }
        ftr["transcript_path"] = str(tf.resolve())
        episodes_for_metrics.append(ftr)

    suite_metrics = compute_suite_metrics(episodes_for_metrics, audit_results)
    all_passed = bool(static_res["passed"]) and all(ar["passed"] for ar in audit_results)

    report = {
        "run_id": rid,
        "all_passed": all_passed,
        "static_audit": static_res,
        "suite_metrics": suite_metrics,
        "per_seed_audits": [
            {k: v for k, v in ar.items() if k not in ("peak_turn_snapshot", "footer")}
            for ar in audit_results
        ],
    }

    report_path = adir / "overseer_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    dossier_path = generate_dossier(
        run_id=rid,
        audit_results=audit_results,
        suite_metrics=suite_metrics,
        static_audit=static_res,
        output_path=adir / "top_runs_dossier.md",
    )

    return {
        "all_passed": all_passed,
        "report_path": str(report_path),
        "dossier_path": str(dossier_path),
        "report": report,
    }

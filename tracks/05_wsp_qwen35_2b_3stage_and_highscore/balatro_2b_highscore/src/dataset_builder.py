"""Tail-Seeking High-Score SFT & Specialist Dataset Builder for Qwen/Qwen3.5-2B Balatro.

Reads episode transcript JSONLs produced by `HumanBalatroEnv` (teacher harvests,
`eval_highscore.py`, or `selfplay_rest_em.py`), enforces strict seed quarantine
against evaluation suites (`BHS7*`, `BHS8*`, `BHS9*`), filters to clean legal
turns, applies arithmetic-mean tail-seeking weights and `(phase, ante_band)`
stratification, and exports:

  1. Main anchor SFT dataset (`--out-main`, compatible with `src/train_lora_local.py`).
  2. Depth-separated specialist slices (`--out-specialists-dir`):
       - `spec_shop_econ.jsonl`
       - `spec_endless_exec.jsonl`
       - `spec_hand_math.jsonl`
  3. Preserved Ante 1-8 survival prompts (`--out-survival-prompts`,
     default `<out-main-dir>/preserved_survival_prompts.json`) for building
     `cache/anchor_nullspace.pt` via `wsp_toolkit.build_or_load_nullspace_cache`.
  4. Detailed summary JSON (printed to stdout and optionally saved via `--out-summary`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.human_balatro_env import (
    NANEINF_CAP,
    VALID_MACRO_TOOLS,
    VALID_PRIMITIVE_TOOLS,
    build_system_prompt,
    format_decimal_exact,
    is_naneinf_score,
    sanitize_hand_score_decimal,
    strip_thinking_segments,
)
from src.overseer_audit import audit_transcript

# ---------------------------------------------------------------------------
# Quarantine, Tool Formatting & Domain Knowledge Constants
# ---------------------------------------------------------------------------
QUARANTINED_SEED_PREFIXES: tuple[str, ...] = ("BHS7", "BHS8", "BHS9")

ALL_VALID_TOOLS: frozenset[str] = VALID_PRIMITIVE_TOOLS | VALID_MACRO_TOOLS
REORDER_TOOLS: frozenset[str] = frozenset(
    {"swap_joker", "swap_hand", "reorder_jokers", "reorder_hand"}
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

ANTE_BANDS: tuple[str, ...] = ("A1-3", "A4-8", "A9-14", "A15+")
PHASE_ORDER: tuple[str, ...] = ("selecting_hand", "shop", "pack_opening", "blind_select", "round_eval")

DEFAULT_PHASE_SHARES: dict[str, float] = {
    "selecting_hand": 0.40,
    "shop": 0.34,
    "pack_opening": 0.14,
    "blind_select": 0.11,
    "round_eval": 0.01,
}

DEFAULT_ANTE_SHARES: dict[str, float] = {
    "A1-3": 0.22,
    "A4-8": 0.33,
    "A9-14": 0.27,
    "A15+": 0.18,
}

# S-tier scaling, retrigger, copier, and econ pivot Jokers (vanilla display names)
PIVOT_JOKER_NAMES: tuple[str, ...] = (
    "Blueprint",
    "Brainstorm",
    "Baron",
    "Mime",
    "Perkeo",
    "Triboulet",
    "The Idol",
    "Photograph",
    "Hanging Chad",
    "Sock and Buskin",
    "Dusk",
    "Burglar",
    "DNA",
    "Invisible Joker",
    "Showman",
    "Mail-In Rebate",
    "Golden Ticket",
    "Trading Card",
    "Reserved Parking",
    "Cloud 9",
    "Rocket",
    "To the Moon",
    "Diet Cola",
    "Bloodstone",
    "Oops! All 6s",
    "Ancient Joker",
    "Turtle Bean",
    "Sixth Sense",
    "Constellation",
    "Hologram",
    "Yorick",
    "Canio",
    "Chicot",
    "Luchador",
    "Steel Joker",
    "Glass Joker",
    "Hack",
    "Seltzer",
    "Vampire",
    "Egg",
    "Gift Card",
    "Troubadour",
    "Juggler",
    "Golden Joker",
    "Satellite",
    "Business Card",
    "Cavendish",
    "Card Sharp",
    "Baseball Card",
)

# High-value Vouchers (vanilla display names)
PIVOT_VOUCHER_NAMES: tuple[str, ...] = (
    "Director's Cut",
    "Retcon",
    "Blank",
    "Antimatter",
    "Overstock",
    "Overstock Plus",
    "Clearance Sale",
    "Liquidation",
    "Reroll Surplus",
    "Reroll Glut",
    "Seed Money",
    "Money Tree",
    "Grabber",
    "Nacho Tong",
    "Wasteful",
    "Recyclomancy",
    "Paint Brush",
    "Palette",
    "Observatory",
    "Telescope",
    "Omen Globe",
    "Crystal Ball",
    "Tarot Merchant",
    "Tarot Tycoon",
    "Hieroglyph",
    "Petroglyph",
)

# Deck-fixing & high-value econ Tarots / Spectrals
DECK_FIX_CONSUMABLE_NAMES: tuple[str, ...] = (
    "Death",
    "The Hanged Man",
    "The Chariot",
    "The Devil",
    "Justice",
    "Strength",
    "The Fool",
    "Cryptid",
    "Deja Vu",
    "Trance",
    "Talisman",
    "Medium",
    "Ectoplasm",
    "Immolate",
    "Aura",
    "Ankh",
    "Hex",
    "The Soul",
    "Wraith",
    "Ouija",
    "Sigil",
    "Familiar",
    "Grim",
    "Incantation",
)

ECON_CONSUMABLE_NAMES: tuple[str, ...] = (
    "The Hermit",
    "Temperance",
    "The Emperor",
    "The High Priestess",
    "Judgement",
)

PIVOT_CONSUMABLE_NAMES: tuple[str, ...] = DECK_FIX_CONSUMABLE_NAMES + ECON_CONSUMABLE_NAMES

ENDLESS_ENGINE_MARKERS: tuple[str, ...] = (
    "Blueprint",
    "Brainstorm",
    "Baron",
    "Mime",
    "Photograph",
    "Hanging Chad",
    "Perkeo",
    "The Serpent",
    "Burglar",
    "Triboulet",
    "The Idol",
    "Sock and Buskin",
    "Dusk",
    "DNA",
    "Cryptid",
    "Observatory",
    "Retcon",
    "RedSeal",
    "Steel",
    "Glass",
)


def is_quarantined_seed(seed: str | None) -> bool:
    """Return True if `seed` belongs to a quarantined evaluation suite (`BHS7*`, `BHS8*`, `BHS9*`)."""
    if not seed:
        return False
    norm = str(seed).strip().upper()
    return norm.startswith(QUARANTINED_SEED_PREFIXES)


def format_tool_call(tool_name: str, arguments: Mapping[str, Any] | None = None) -> str:
    """Format canonical `<tool_call>` JSON matching `human_balatro_env.parse_tool_call`."""
    args_dict = dict(arguments) if isinstance(arguments, Mapping) else {}
    payload = json.dumps(
        {"name": str(tool_name), "arguments": args_dict},
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return f"<tool_call>\n{payload}\n</tool_call>"


def ante_to_band(ante: int) -> str:
    if ante <= 3:
        return "A1-3"
    if ante <= 8:
        return "A4-8"
    if ante <= 14:
        return "A9-14"
    return "A15+"


def classify_score_tier(
    best_hand_dec: Decimal,
    *,
    naneinf_achieved: bool = False,
    won_ante8: bool = False,
) -> str:
    if naneinf_achieved or best_hand_dec >= NANEINF_CAP:
        return "naneinf"
    if best_hand_dec >= Decimal("1e20"):
        return "ge_1e20"
    if best_hand_dec >= Decimal("1e12"):
        return "ge_1e12"
    if best_hand_dec >= Decimal("1e8"):
        return "ge_1e8"
    if best_hand_dec >= Decimal("1e6"):
        return "ge_1e6"
    if won_ante8:
        return "won_a8"
    return "sub_a8"


def decimal_log10(d: Decimal) -> float:
    if d <= 0:
        return 0.0
    if d >= NANEINF_CAP:
        return 308.0
    try:
        return float(d.log10())
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Episode Parsing & Loading (Single-Episode Dir OR Merged JSONLs)
# ---------------------------------------------------------------------------
@dataclass
class ParsedEpisode:
    source_path: str
    seed: str
    deck: str
    stake: int
    enable_macros: bool
    auto_advance_cashout: bool
    strict_sole_cashout: bool
    header: dict[str, Any]
    footer: dict[str, Any] | None
    turns: list[dict[str, Any]]
    all_records: list[dict[str, Any]]
    best_hand_decimal: Decimal
    best_hand_log10: float
    naneinf_achieved: bool
    won_ante8: bool
    final_ante: int
    clean_episode: bool
    termination_reason: str
    archetype: str


def discover_transcript_files(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand files and directories into sorted unique `.jsonl` transcript paths."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and rp.is_file():
            seen.add(rp)
            found.append(rp)

    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            _add(p)
        elif p.is_dir():
            tx_sub = p / "transcripts"
            if tx_sub.is_dir():
                for jf in sorted(tx_sub.glob("*.jsonl")):
                    _add(jf)
            direct = sorted(p.glob("*.jsonl"))
            for jf in direct:
                _add(jf)
            if not direct and not tx_sub.is_dir():
                for jf in sorted(p.rglob("*.jsonl")):
                    _add(jf)
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")

    return found


def extract_owned_sections_text(
    prompt_obs: str,
    *,
    include_consumables: bool = False,
) -> str:
    """Extract ONLY owned board sections (`JOKERS (...)`, `VOUCHERS (...)`, `ACTIVE BLIND:`,
    and optionally `CONSUMABLES (...)`) from a `HumanBalatroEnv` prompt observation.

    Strictly excludes unbought `SHOP CARDS:`, `SHOP VOUCHERS:`, `SHOP BOOSTERS:`, `PACK (`,
    `UPCOMING BOSS:`, and `DECK MODS:` sections so archetype and endless-marker classification
    never suffer substring false positives on shop/pack offers.
    """
    owned_lines: list[str] = []
    in_indented = False
    for line in str(prompt_obs).splitlines():
        if line.startswith("JOKERS ("):
            owned_lines.append(line)
            in_indented = True
            continue
        if include_consumables and line.startswith("CONSUMABLES ("):
            owned_lines.append(line)
            in_indented = True
            continue
        if in_indented:
            if line.startswith("  ["):
                owned_lines.append(line)
                continue
            in_indented = False
        if line.startswith("VOUCHERS (") or line.startswith("ACTIVE BLIND:"):
            owned_lines.append(line)
    return "\n".join(owned_lines)


def infer_archetype_from_turns(
    turns: Sequence[Mapping[str, Any]],
    header: Mapping[str, Any] | None = None,
    footer: Mapping[str, Any] | None = None,
) -> str:
    """Infer high-score Balatro build archetype from explicit metadata or owned prompt sections ONLY."""
    for src in (footer, header):
        if isinstance(src, Mapping):
            arch = src.get("final_archetype") or src.get("archetype")
            if arch:
                return str(arch)

    # Scan owned sections of late-episode observations (never unbought SHOP CARDS / PACK!)
    if not turns:
        return "ECON_SURVIVAL"

    sample_turns = list(turns[-40:])
    if len(turns) > 40:
        step = max(1, (len(turns) - 40) // 20)
        sample_turns.extend(turns[:-40:step])

    blob = "\n".join(
        extract_owned_sections_text(str(t.get("prompt_observation") or ""), include_consumables=True)
        for t in sample_turns
    )
    has_perkeo = "Perkeo" in blob
    has_cryptid = "Cryptid" in blob or "Observatory" in blob
    has_baron = "Baron" in blob
    has_mime = "Mime" in blob
    has_serpent = "The Serpent" in blob or ("Burglar" in blob and "Retcon" in blob)
    has_idol = "The Idol" in blob
    has_trib = "Triboulet" in blob
    has_photo = "Photograph" in blob
    has_chad = "Hanging Chad" in blob
    has_bloodstone = "Bloodstone" in blob
    has_oops = "Oops! All 6s" in blob
    has_ancient = "Ancient Joker" in blob
    has_retrig = any(
        k in blob for k in ("Blueprint", "Brainstorm", "Sock and Buskin", "Dusk", "Hack", "Seltzer")
    )

    if has_perkeo and has_cryptid:
        return "PERKEO_NANEINF"
    if has_perkeo:
        return "PERKEO"
    if has_baron and has_mime and has_serpent:
        return "BARON_MIME_SERPENT"
    if has_baron and (has_mime or "Steel" in blob):
        return "BARON_MIME"
    if has_idol or has_trib:
        return "IDOL_TRIBOULET"
    if has_photo and has_chad:
        return "PHOTOCHAD"
    if has_bloodstone and has_oops:
        return "BLOODSTONE_OOPS"
    if has_ancient and has_retrig:
        return "ANCIENT_RETRIGGER"
    if has_retrig:
        return "RETRIGGER_SCALING"
    return "ECON_SURVIVAL"


def _build_parsed_episode(
    source_path: str,
    header: dict[str, Any],
    all_records: list[dict[str, Any]],
) -> ParsedEpisode:
    turns = [r for r in all_records if r.get("type") == "turn" or ("prompt_observation" in r and r.get("type") is None)]
    footer: dict[str, Any] | None = None
    for r in reversed(all_records):
        if r.get("type") == "episode_footer":
            footer = r
            break

    seed = str(
        header.get("seed")
        or (footer.get("seed") if footer else None)
        or (turns[0].get("seed") if turns else "")
        or ""
    )
    deck = str(header.get("deck") or (footer.get("deck") if footer else None) or "b_red")
    stake = int(header.get("stake") or (footer.get("stake") if footer else None) or 1)
    enable_macros = bool(header.get("enable_macros", True))
    auto_advance_cashout = bool(header.get("auto_advance_cashout", True))
    strict_sole_cashout = bool(header.get("strict_sole_cashout", False))

    best_dec = Decimal(0)
    naneinf = False
    if footer is not None:
        raw_best = footer.get("best_hand_str", footer.get("best_hand_graded", footer.get("best_hand_raw", 0)))
        best_dec = sanitize_hand_score_decimal(raw_best)
        naneinf = bool(footer.get("naneinf_achieved", False)) or is_naneinf_score(raw_best)
    else:
        for t in turns:
            cand = t.get("best_hand_score_str", t.get("best_hand_score", t.get("hand_score_str", 0)))
            d = sanitize_hand_score_decimal(cand)
            if d > best_dec:
                best_dec = d
            if is_naneinf_score(cand):
                naneinf = True

    invalid_turns = (
        int(footer.get("invalid_turns", 0))
        if footer is not None
        else sum(1 for t in turns if not _is_turn_legal_and_clean(t))
    )
    term_reason = str(footer.get("termination_reason", "unknown")) if footer is not None else "partial"
    clean_ep = (
        bool(footer.get("clean_episode", invalid_turns == 0)) and term_reason != "forfeit"
        if footer is not None
        else (invalid_turns == 0)
    )
    final_ante = (
        int(footer.get("final_ante", 1))
        if footer is not None
        else (max((int(t.get("ante", 1)) for t in turns), default=1))
    )
    won_ante8 = bool(footer.get("won_ante8", final_ante >= 9)) if footer is not None else (final_ante >= 9)
    archetype = infer_archetype_from_turns(turns, header=header, footer=footer)

    return ParsedEpisode(
        source_path=source_path,
        seed=seed,
        deck=deck,
        stake=stake,
        enable_macros=enable_macros,
        auto_advance_cashout=auto_advance_cashout,
        strict_sole_cashout=strict_sole_cashout,
        header=header,
        footer=footer,
        turns=turns,
        all_records=all_records,
        best_hand_decimal=best_dec,
        best_hand_log10=decimal_log10(best_dec),
        naneinf_achieved=naneinf,
        won_ante8=won_ante8,
        final_ante=final_ante,
        clean_episode=clean_ep,
        termination_reason=term_reason,
        archetype=archetype,
    )


def parse_episodes_from_jsonl(path: str | Path) -> list[ParsedEpisode]:
    """Parse one JSONL file containing either one episode or multiple merged episodes."""
    p = Path(path)
    episodes: list[ParsedEpisode] = []
    cur_header: dict[str, Any] | None = None
    cur_records: list[dict[str, Any]] = []
    headerless_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            s = raw_line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {p}:{line_no}: {exc}") from exc
            if not isinstance(rec, dict):
                continue

            rtype = rec.get("type")
            if rtype == "episode_header":
                if cur_header is not None and cur_records:
                    episodes.append(_build_parsed_episode(str(p), cur_header, cur_records))
                cur_header = rec
                cur_records = [rec]
            elif cur_header is not None:
                cur_records.append(rec)
                if rtype == "episode_footer":
                    episodes.append(_build_parsed_episode(str(p), cur_header, cur_records))
                    cur_header = None
                    cur_records = []
            else:
                # Headerless flat turn records (fallback support)
                seed_k = str(rec.get("seed") or p.stem)
                stake_k = int(rec.get("stake") or 1)
                headerless_groups[(seed_k, stake_k)].append(rec)

    if cur_header is not None and cur_records:
        episodes.append(_build_parsed_episode(str(p), cur_header, cur_records))

    for (seed_k, stake_k), grp in headerless_groups.items():
        synth_header = {"type": "episode_header", "seed": seed_k, "deck": str(grp[0].get("deck", "b_red")), "stake": stake_k}
        episodes.append(_build_parsed_episode(str(p), synth_header, grp))

    return episodes


# ---------------------------------------------------------------------------
# Turn Validation, Action Extraction & Observation Inspection
# ---------------------------------------------------------------------------
def extract_tool_from_turn(turn: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Extract canonical `(tool_name, arguments)` from a `HumanBalatroEnv` turn record."""
    pt = turn.get("parsed_tool")
    if isinstance(pt, Mapping) and pt.get("name"):
        name = str(pt["name"]).strip()
        args = pt.get("arguments")
        if name in ALL_VALID_TOOLS and isinstance(args, Mapping):
            return name, dict(args)

    pr = turn.get("parse_result")
    if isinstance(pr, Mapping) and pr.get("tool_name"):
        name = str(pr["tool_name"]).strip()
        args = pr.get("arguments")
        if name in ALL_VALID_TOOLS and isinstance(args, Mapping):
            return name, dict(args)

    raw = str(turn.get("raw_model_output") or turn.get("completion") or "")
    if not raw:
        return None
    cleaned, _ = strip_thinking_segments(raw)
    matches = _TOOL_CALL_RE.findall(cleaned)
    if not matches:
        return None
    try:
        obj = json.loads(matches[-1].strip())
    except Exception:
        return None
    if not isinstance(obj, dict) or not obj.get("name"):
        return None
    name = str(obj["name"]).strip()
    args = obj.get("arguments", {})
    if args is None:
        args = {}
    if name in ALL_VALID_TOOLS and isinstance(args, dict):
        return name, args
    return None


def _is_turn_legal_and_clean(turn: Mapping[str, Any]) -> bool:
    """Verify turn is strictly legal, properly parsed, and free of retry error prompts."""
    if turn.get("legal") is not True:
        return False
    if "parse_ok" in turn and turn.get("parse_ok") is not True:
        return False
    pr = turn.get("parse_result")
    if isinstance(pr, Mapping):
        if not pr.get("format_ok", False):
            return False
        if not pr.get("tool_exists", True):
            return False
        if not pr.get("legal_ok", False):
            return False
    if int(turn.get("retry_idx", 0) or 0) != 0:
        return False
    prompt = str(turn.get("prompt_observation") or turn.get("prompt") or "")
    if not prompt or "ERROR: Invalid action" in prompt:
        return False
    return extract_tool_from_turn(turn) is not None


def _extract_indexed_section_line(prompt_obs: str, section_prefix: str, idx: int) -> str:
    """Extract rendered item line `  [idx] ...` under a named `HumanBalatroEnv` prompt section."""
    in_sec = False
    target_prefix = f"  [{idx}]"
    for line in prompt_obs.splitlines():
        if line.startswith(section_prefix):
            in_sec = True
            continue
        if in_sec:
            if not line.startswith("  ["):
                break
            if line.startswith(target_prefix):
                return line.strip()
    return ""


def _selected_item_line(prompt_obs: str, tool_name: str, args: Mapping[str, Any]) -> str:
    idx = args.get("index")
    if not isinstance(idx, int) or isinstance(idx, bool):
        return ""
    if tool_name in ("buy_card", "buy_and_use"):
        return _extract_indexed_section_line(prompt_obs, "SHOP CARDS:", idx)
    if tool_name == "redeem_voucher":
        return _extract_indexed_section_line(prompt_obs, "SHOP VOUCHERS:", idx)
    if tool_name == "open_booster":
        return _extract_indexed_section_line(prompt_obs, "SHOP BOOSTERS:", idx)
    if tool_name == "pick_pack":
        return _extract_indexed_section_line(prompt_obs, "PACK (", idx)
    if tool_name == "use_consumable":
        return _extract_indexed_section_line(prompt_obs, "CONSUMABLES (", idx)
    return ""


def classify_turn_features(
    prompt_obs: str,
    phase: str,
    tool_name: str,
    args: Mapping[str, Any],
    blind_key: str | None,
) -> dict[str, bool]:
    """Compute high-leverage Balatro turn flags strictly from human-visible observation + action."""
    is_reorder = tool_name in REORDER_TOOLS
    item_line = _selected_item_line(prompt_obs, tool_name, args)

    is_pivot_shop = False
    if phase in ("shop", "pack_opening"):
        if tool_name == "redeem_voucher" and any(v in item_line for v in PIVOT_VOUCHER_NAMES):
            is_pivot_shop = True
        elif tool_name in ("buy_card", "buy_and_use", "pick_pack"):
            if any(j in item_line for j in PIVOT_JOKER_NAMES) or any(c in item_line for c in PIVOT_CONSUMABLE_NAMES):
                is_pivot_shop = True
        elif tool_name == "open_booster":
            if any(k in item_line for k in ("Spectral", "Arcana", "Buffoon", "Celestial", "Mega", "Jumbo")):
                is_pivot_shop = True
        elif tool_name == "use_consumable":
            if any(c in item_line for c in PIVOT_CONSUMABLE_NAMES):
                is_pivot_shop = True

    is_deck_fix = False
    if tool_name in ("use_consumable", "buy_and_use", "pick_pack"):
        has_targets = bool(args.get("targets"))
        if has_targets or any(c in item_line for c in DECK_FIX_CONSUMABLE_NAMES):
            is_deck_fix = True

    is_boss_blind = False
    if phase == "selecting_hand":
        if blind_key and blind_key not in ("bl_small", "bl_big"):
            is_boss_blind = True
        elif "ACTIVE BLIND:" in prompt_obs and "ACTIVE BLIND: Small Blind" not in prompt_obs and "ACTIVE BLIND: Big Blind" not in prompt_obs:
            is_boss_blind = True

    owned_blob = extract_owned_sections_text(prompt_obs, include_consumables=False)
    has_endless_markers = any(m in owned_blob for m in ENDLESS_ENGINE_MARKERS)

    return {
        "is_pivot_shop": is_pivot_shop,
        "is_reorder": is_reorder,
        "is_deck_fix": is_deck_fix,
        "is_boss_blind": is_boss_blind,
        "has_endless_markers": has_endless_markers,
    }


def compute_turn_weight(
    *,
    score_tier: str,
    ante_band: str,
    stake: int,
    phase: str,
    tool_name: str,
    is_pivot_shop: bool,
    is_reorder: bool,
    is_deck_fix: bool,
    is_boss_blind: bool,
    min_weight: float = 0.1,
    max_weight: float = 6.0,
) -> float:
    """Compute arithmetic-mean tail-seeking training weight for one clean turn."""
    tier_mult = {
        "naneinf": 3.5,
        "ge_1e20": 2.8,
        "ge_1e12": 2.2,
        "ge_1e8": 1.7,
        "ge_1e6": 1.35,
        "won_a8": 1.0,
        "sub_a8": 0.70,
    }.get(score_tier, 0.85)

    ante_mult = {
        "A1-3": 0.85,
        "A4-8": 1.00,
        "A9-14": 1.25,
        "A15+": 1.45,
    }.get(ante_band, 1.0)

    w = tier_mult * ante_mult
    if is_pivot_shop:
        w *= 1.45
    if is_reorder:
        w *= 1.35
    if is_deck_fix:
        w *= 1.25
    if stake > 1:
        w *= 1.30 if stake >= 5 else 1.15
    if is_boss_blind or tool_name == "reroll_boss":
        w *= 1.15
    if ante_band == "A1-3" and tool_name in ("select_blind", "next_round") and not is_pivot_shop:
        w *= 0.75

    return round(max(float(min_weight), min(float(max_weight), w)), 4)


# ---------------------------------------------------------------------------
# Record Conversion & Stratified Tail-Seeking Sampling
# ---------------------------------------------------------------------------
def _extract_think_body_from_raw(raw_text: str) -> str | None:
    """Extract clean thinking text before `</think>` from a raw model output, if present."""
    if not raw_text or "</think>" not in raw_text:
        return None
    before = raw_text.split("</think>", 1)[0]
    if "<think>" in before:
        before = before.split("<think>")[-1]
    body = before.strip()
    return body or None


def episode_to_sft_records(
    ep: ParsedEpisode,
    *,
    min_weight: float = 0.1,
    max_weight: float = 6.0,
    preserve_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Convert all clean legal turns of one `ParsedEpisode` into `train_lora_local.py` records."""
    sys_prompt = build_system_prompt(
        back=ep.deck,
        stake=ep.stake,
        enable_macros=ep.enable_macros,
        auto_advance_cashout=ep.auto_advance_cashout and not ep.strict_sole_cashout,
    )
    score_tier = classify_score_tier(
        ep.best_hand_decimal,
        naneinf_achieved=ep.naneinf_achieved,
        won_ante8=ep.won_ante8,
    )
    best_str = format_decimal_exact(ep.best_hand_decimal)
    out: list[dict[str, Any]] = []

    for turn in ep.turns:
        if not _is_turn_legal_and_clean(turn):
            continue
        parsed = extract_tool_from_turn(turn)
        if parsed is None:
            continue
        tool_name, args = parsed
        prompt_obs = str(turn.get("prompt_observation") or turn.get("prompt") or "")
        phase = str(turn.get("phase") or "unknown")
        ante = int(turn.get("ante", 1) or 1)
        band = ante_to_band(ante)
        dollars = int(turn.get("dollars", 0) or 0)
        hands_left = int(turn.get("hands_left", 0) or 0)
        discards_left = int(turn.get("discards_left", 0) or 0)
        blind_key = turn.get("blind_key")
        feats = classify_turn_features(prompt_obs, phase, tool_name, args, blind_key)

        weight = compute_turn_weight(
            score_tier=score_tier,
            ante_band=band,
            stake=ep.stake,
            phase=phase,
            tool_name=tool_name,
            is_pivot_shop=feats["is_pivot_shop"],
            is_reorder=feats["is_reorder"],
            is_deck_fix=feats["is_deck_fix"],
            is_boss_blind=feats["is_boss_blind"],
            min_weight=min_weight,
            max_weight=max_weight,
        )

        tool_call_str = format_tool_call(tool_name, args)
        completion_str = tool_call_str
        if preserve_thinking:
            raw_out = str(turn.get("raw_model_output") or turn.get("completion") or "")
            think_body = _extract_think_body_from_raw(raw_out)
            if think_body:
                completion_str = f"{think_body}\n</think>\n\n{tool_call_str}"
            elif "</think>" in raw_out:
                completion_str = f"\n</think>\n\n{tool_call_str}"

        out.append(
            {
                "system": sys_prompt,
                "prompt": prompt_obs,
                "completion": completion_str,
                "weight": weight,
                "seed": ep.seed,
                "deck": ep.deck,
                "stake": ep.stake,
                "phase": phase,
                "ante": ante,
                "ante_band": band,
                "turn_idx": int(turn.get("turn_idx", 0) or 0),
                "tool_name": tool_name,
                "dollars": dollars,
                "hands_left": hands_left,
                "discards_left": discards_left,
                "best_hand_log10": round(ep.best_hand_log10, 4),
                "best_hand_str": best_str,
                "score_tier": score_tier,
                "archetype": ep.archetype,
                "won_ante8": ep.won_ante8,
                "is_pivot_shop": feats["is_pivot_shop"],
                "is_reorder": feats["is_reorder"],
                "is_deck_fix": feats["is_deck_fix"],
                "is_boss_blind": feats["is_boss_blind"],
                "has_endless_markers": feats["has_endless_markers"],
            }
        )
    return out


def _weighted_sample_without_replacement(
    items: Sequence[dict[str, Any]],
    k: int,
    rng: random.Random,
    *,
    priority_tiers: frozenset[str] = frozenset({"naneinf", "ge_1e20"}),
) -> list[dict[str, Any]]:
    """Deterministic weighted sampling without replacement (Efraimidis-Spirakis + tail priority)."""
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)

    # Softly avoid drowning a bucket in bare next_round / select_blind when non-trivial turns exist
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, rec in enumerate(items):
        w = max(0.05, float(rec.get("weight", 1.0)))
        if rec.get("score_tier") in priority_tiers:
            w *= 2.5
        if rec.get("tool_name") in ("next_round", "select_blind") and not rec.get("is_pivot_shop"):
            w *= 0.65
        u = max(1e-12, rng.random())
        # Efraimidis-Spirakis key in log space: log(u) / w (larger = higher priority)
        key = math.log(u) / w
        scored.append((key, idx, rec))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[2] for x in scored[:k]]


def _allocate_waterfill_quotas(
    buckets: Mapping[Any, list[dict[str, Any]]],
    target_weights: Mapping[Any, float],
    max_total: int,
) -> dict[Any, int]:
    """Allocate integer quotas summing to `min(max_total, total_items)` without starving surplus cells."""
    total_avail = sum(len(v) for v in buckets.values())
    goal = min(max(0, int(max_total)), total_avail)
    alloc: dict[Any, int] = {k: 0 for k in buckets}
    if goal == 0:
        return alloc
    if goal == total_avail:
        return {k: len(v) for k, v in buckets.items()}

    remaining = goal
    active = {k for k, v in buckets.items() if len(v) > 0}

    for _ in range(32):
        if remaining <= 0 or not active:
            break
        w_sum = sum(max(1e-6, float(target_weights.get(k, 1.0))) for k in active)
        progressed = False
        new_active: set[Any] = set()
        for k in sorted(active, key=str):
            cap_left = len(buckets[k]) - alloc[k]
            if cap_left <= 0:
                continue
            share = int(math.floor(remaining * max(1e-6, float(target_weights.get(k, 1.0))) / w_sum))
            take = min(cap_left, share)
            if take > 0:
                alloc[k] += take
                remaining -= take
                progressed = True
            if len(buckets[k]) - alloc[k] > 0:
                new_active.add(k)
        active = new_active
        if not progressed:
            break

    # Distribute rounding remainder one-by-one by highest target weight with capacity left
    if remaining > 0 and active:
        order = sorted(
            active,
            key=lambda k: (float(target_weights.get(k, 1.0)), len(buckets[k]) - alloc[k]),
            reverse=True,
        )
        i = 0
        while remaining > 0 and order:
            k = order[i % len(order)]
            if alloc[k] < len(buckets[k]):
                alloc[k] += 1
                remaining -= 1
                i += 1
            else:
                order = [x for x in order if alloc[x] < len(buckets[x])]
                i = 0

    return alloc


def stratified_sample_turns(
    records: Sequence[dict[str, Any]],
    *,
    max_turns: int,
    seed: int = 42,
    phase_shares: Mapping[str, float] = DEFAULT_PHASE_SHARES,
    ante_shares: Mapping[str, float] = DEFAULT_ANTE_SHARES,
) -> list[dict[str, Any]]:
    """Stratify turns across `(phase, ante_band)` with tail-seeking weighted sampling."""
    if max_turns <= 0 or not records:
        return []
    if len(records) <= max_turns:
        rng = random.Random(seed)
        out = list(records)
        rng.shuffle(out)
        return out

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[(str(rec.get("phase", "unknown")), str(rec.get("ante_band", "A1-3")))].append(rec)

    cell_weights: dict[tuple[str, str], float] = {}
    for ph, band in buckets:
        pw = float(phase_shares.get(ph, 0.05))
        aw = float(ante_shares.get(band, 0.15))
        cell_weights[(ph, band)] = pw * aw

    quotas = _allocate_waterfill_quotas(buckets, cell_weights, max_turns)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        q = quotas.get(key, 0)
        if q > 0:
            selected.extend(_weighted_sample_without_replacement(buckets[key], q, rng))

    rng.shuffle(selected)
    return selected


# ---------------------------------------------------------------------------
# Specialist Slice Builders & Preserved Survival Prompts
# ---------------------------------------------------------------------------
def build_specialist_slices(
    all_records: Sequence[dict[str, Any]],
    *,
    max_spec_turns: int = 5000,
    seed: int = 42,
    min_weight: float = 0.1,
    max_weight: float = 6.0,
) -> dict[str, list[dict[str, Any]]]:
    """Construct the 3 depth-separated specialist slices (`shop_econ`, `endless_exec`, `hand_math`)."""
    shop_econ_pool: list[dict[str, Any]] = []
    endless_exec_pool: list[dict[str, Any]] = []
    hand_math_pool: list[dict[str, Any]] = []

    def _clone_with_weight(rec: Mapping[str, Any], mult: float, slice_name: str) -> dict[str, Any]:
        c = dict(rec)
        w = max(min_weight, min(max_weight, float(rec.get("weight", 1.0)) * mult))
        c["weight"] = round(w, 4)
        c["specialist_slice"] = slice_name
        return c

    for rec in all_records:
        phase = str(rec.get("phase", ""))
        ante = int(rec.get("ante", 1) or 1)
        dollars = int(rec.get("dollars", 0) or 0)
        tool = str(rec.get("tool_name", ""))
        hands_left = int(rec.get("hands_left", 0) or 0)
        is_pivot = bool(rec.get("is_pivot_shop", False))
        is_reorder = bool(rec.get("is_reorder", False))
        is_deck_fix = bool(rec.get("is_deck_fix", False))
        is_boss = bool(rec.get("is_boss_blind", False))
        has_endless = bool(rec.get("has_endless_markers", False))

        # 1. spec_shop_econ: shop + pack_opening + blind_select econ/voucher/pivot turns
        if phase in ("shop", "pack_opening", "blind_select"):
            mult = 1.0
            if is_pivot:
                mult *= 1.35
            if dollars >= 150:
                mult *= 1.35
            elif dollars >= 50:
                mult *= 1.20
            if tool in ("redeem_voucher", "buy_card", "buy_and_use", "open_booster", "pick_pack", "reroll_boss", "skip_blind"):
                mult *= 1.15
            elif tool in ("select_blind", "next_round") and not is_pivot:
                mult *= 0.70
            shop_econ_pool.append(_clone_with_weight(rec, mult, "spec_shop_econ"))

        # 2. spec_endless_exec: Ante 7+ turns, retrigger/engine/reorder/deck-fixing turns
        if ante >= 7 or is_reorder or is_deck_fix or has_endless:
            mult = 1.0
            if ante >= 12:
                mult *= 1.40
            elif ante >= 9:
                mult *= 1.25
            elif ante >= 7:
                mult *= 1.10
            if is_reorder:
                mult *= 1.35
            if is_deck_fix:
                mult *= 1.25
            if has_endless:
                mult *= 1.15
            endless_exec_pool.append(_clone_with_weight(rec, mult, "spec_endless_exec"))

        # 3. spec_hand_math: selecting_hand play/discard/reorder turns across all Antes & Boss Blinds
        if phase == "selecting_hand":
            mult = 1.0
            if is_boss:
                mult *= 1.25
            if hands_left <= 2:
                mult *= 1.20
            if is_reorder:
                mult *= 1.25
            hand_math_pool.append(_clone_with_weight(rec, mult, "spec_hand_math"))

    shop_phase_shares = {"shop": 0.55, "pack_opening": 0.25, "blind_select": 0.20}
    endless_ante_shares = {"A1-3": 0.08, "A4-8": 0.24, "A9-14": 0.38, "A15+": 0.30}
    hand_phase_shares = {"selecting_hand": 1.0}

    return {
        "spec_shop_econ": stratified_sample_turns(
            shop_econ_pool,
            max_turns=max_spec_turns,
            seed=seed + 101,
            phase_shares=shop_phase_shares,
        ),
        "spec_endless_exec": stratified_sample_turns(
            endless_exec_pool,
            max_turns=max_spec_turns,
            seed=seed + 202,
            ante_shares=endless_ante_shares,
        ),
        "spec_hand_math": stratified_sample_turns(
            hand_math_pool,
            max_turns=max_spec_turns,
            seed=seed + 303,
            phase_shares=hand_phase_shares,
        ),
    }


def extract_preserved_survival_prompts(
    records: Sequence[dict[str, Any]],
    *,
    count: int = 200,
    seed: int = 42,
) -> list[str]:
    """Select ~`count` diverse, deduplicated Ante 1-8 survival prompts for `anchor_nullspace.pt`."""
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    seen_hashes: set[str] = set()

    for rec in records:
        ante = int(rec.get("ante", 1) or 1)
        if not (1 <= ante <= 8):
            continue
        prompt = str(rec.get("prompt") or "").strip()
        if not prompt or "ERROR: Invalid action" in prompt:
            continue
        h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        phase = str(rec.get("phase") or "selecting_hand")
        buckets[(phase, ante)].append(rec)

    if not buckets:
        return []

    cell_weights: dict[tuple[str, int], float] = {}
    for ph, ante in buckets:
        pw = float(DEFAULT_PHASE_SHARES.get(ph, 0.05))
        cell_weights[(ph, ante)] = pw / 8.0

    quotas = _allocate_waterfill_quotas(buckets, cell_weights, count)
    rng = random.Random(seed + 777)
    prompts: list[str] = []
    for key in sorted(buckets.keys()):
        q = quotas.get(key, 0)
        if q <= 0:
            continue
        pool = list(buckets[key])
        rng.shuffle(pool)
        # Prefer diverse seeds within each (phase, ante) bucket
        by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            by_seed[str(r.get("seed", ""))].append(r)
        seed_keys = list(by_seed.keys())
        rng.shuffle(seed_keys)
        picked = 0
        idx = 0
        while picked < q and seed_keys:
            sk = seed_keys[idx % len(seed_keys)]
            if by_seed[sk]:
                prompts.append(str(by_seed[sk].pop()["prompt"]))
                picked += 1
                idx += 1
            else:
                seed_keys = [s for s in seed_keys if by_seed[s]]
                idx = 0

    rng.shuffle(prompts)
    return prompts[:count]


# ---------------------------------------------------------------------------
# Summary & Export Orchestrator
# ---------------------------------------------------------------------------
def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute detailed distribution statistics for a dataset slice."""
    n = len(records)
    if n == 0:
        return {
            "num_turns": 0,
            "unique_seeds": 0,
            "by_phase": {},
            "by_ante_band": {},
            "by_stake": {},
            "by_score_tier": {},
            "by_archetype": {},
            "by_action": {},
            "pivot_shop_turns": 0,
            "reorder_turns": 0,
            "deck_fix_turns": 0,
            "weight_stats": {"min": 0.0, "mean": 0.0, "max": 0.0},
        }
    weights = [float(r.get("weight", 1.0)) for r in records]
    return {
        "num_turns": n,
        "unique_seeds": len({(str(r.get("seed", "")), int(r.get("stake", 1))) for r in records}),
        "by_phase": dict(Counter(str(r.get("phase", "unknown")) for r in records)),
        "by_ante_band": dict(Counter(str(r.get("ante_band", "unknown")) for r in records)),
        "by_stake": {str(k): v for k, v in sorted(Counter(int(r.get("stake", 1)) for r in records).items())},
        "by_score_tier": dict(Counter(str(r.get("score_tier", "unknown")) for r in records)),
        "by_archetype": dict(Counter(str(r.get("archetype", "unknown")) for r in records)),
        "by_action": dict(Counter(str(r.get("tool_name", "unknown")) for r in records).most_common()),
        "pivot_shop_turns": sum(1 for r in records if r.get("is_pivot_shop")),
        "reorder_turns": sum(1 for r in records if r.get("is_reorder")),
        "deck_fix_turns": sum(1 for r in records if r.get("is_deck_fix")),
        "weight_stats": {
            "min": round(min(weights), 4),
            "mean": round(sum(weights) / n, 4),
            "max": round(max(weights), 4),
        },
    }


def write_jsonl(records: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, allow_nan=False, ensure_ascii=False) + "\n")
    return p


def _sample_with_select_blind_cap(
    records: Sequence[dict[str, Any]],
    *,
    max_turns: int,
    seed: int = 42,
    max_select_blind_share: float | None = None,
) -> list[dict[str, Any]]:
    """Run stratified sampling while optionally capping boilerplate `select_blind` share."""
    if max_select_blind_share is None or not records or max_turns <= 0:
        return stratified_sample_turns(records, max_turns=max_turns, seed=seed)

    share = max(0.0, min(1.0, float(max_select_blind_share)))
    if share >= 1.0:
        return stratified_sample_turns(records, max_turns=max_turns, seed=seed)

    sb_records = [r for r in records if str(r.get("tool_name", "")) == "select_blind"]
    non_sb_records = [r for r in records if str(r.get("tool_name", "")) != "select_blind"]

    if not non_sb_records:
        return [] if share <= 0.0 else stratified_sample_turns(sb_records, max_turns=max_turns, seed=seed)

    sb_cap_total = int(math.floor(share * int(max_turns)))
    if len(non_sb_records) + min(len(sb_records), sb_cap_total) >= int(max_turns):
        sb_quota = min(len(sb_records), sb_cap_total)
        non_sb_quota = max(0, int(max_turns) - sb_quota)
    else:
        non_sb_quota = len(non_sb_records)
        sb_cap_ratio = int(math.floor(non_sb_quota * share / max(1e-8, 1.0 - share)))
        sb_quota = min(len(sb_records), sb_cap_total, sb_cap_ratio)

    selected_non_sb = stratified_sample_turns(non_sb_records, max_turns=non_sb_quota, seed=seed)
    selected_sb = (
        stratified_sample_turns(sb_records, max_turns=sb_quota, seed=seed + 17)
        if sb_quota > 0
        else []
    )
    combined = list(selected_non_sb) + list(selected_sb)
    rng = random.Random(int(seed) + 31)
    rng.shuffle(combined)
    return combined


def build_datasets(
    inputs: Sequence[str | Path],
    *,
    out_main: str | Path,
    out_specialists_dir: str | Path | None = None,
    out_survival_prompts: str | Path | None = None,
    out_summary: str | Path | None = None,
    max_turns: int = 14000,
    max_spec_turns: int = 5000,
    num_survival_prompts: int = 200,
    allow_eval_seeds: bool = False,
    fail_on_quarantine: bool = False,
    verify_overseer: bool = False,
    require_clean_episode: bool = True,
    filter_white_winners: bool = False,
    min_high_stake_ante: int = 4,
    max_select_blind_share: float | None = None,
    min_weight: float = 0.1,
    max_weight: float = 6.0,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end dataset builder returning the full summary dictionary."""
    files = discover_transcript_files(inputs)
    episodes_loaded = 0
    quarantined_rejected: list[str] = []
    dirty_rejected = 0
    overseer_rejected = 0
    low_quality_rejected = 0
    episodes_kept = 0
    all_clean_records: list[dict[str, Any]] = []

    for jf in files:
        for ep in parse_episodes_from_jsonl(jf):
            episodes_loaded += 1
            if is_quarantined_seed(ep.seed) and not allow_eval_seeds:
                quarantined_rejected.append(ep.seed)
                if fail_on_quarantine:
                    raise ValueError(
                        f"Quarantined eval seed {ep.seed!r} encountered in {jf} "
                        "(pass --allow-eval-seeds only for diagnostic tests)"
                    )
                continue

            if require_clean_episode and not ep.clean_episode:
                dirty_rejected += 1
                continue

            if filter_white_winners:
                if ep.stake == 1:
                    ep_qualifies = (
                        ep.won_ante8
                        or ep.best_hand_decimal >= Decimal("5e4")
                        or ep.final_ante >= 7
                    )
                else:
                    ep_qualifies = (
                        ep.won_ante8
                        or ep.best_hand_decimal >= Decimal("5e4")
                        or ep.final_ante >= int(min_high_stake_ante)
                    )
                if not ep_qualifies:
                    low_quality_rejected += 1
                    continue

            if verify_overseer:
                audit_res = audit_transcript(ep.all_records)
                if not audit_res.get("passed", False):
                    overseer_rejected += 1
                    continue

            ep_recs = episode_to_sft_records(ep, min_weight=min_weight, max_weight=max_weight)
            if ep_recs:
                episodes_kept += 1
                all_clean_records.extend(ep_recs)

    main_records = _sample_with_select_blind_cap(
        all_clean_records,
        max_turns=int(max_turns),
        seed=int(seed),
        max_select_blind_share=max_select_blind_share,
    )
    main_path = write_jsonl(main_records, out_main)

    specialists_summary: dict[str, Any] = {}
    specialist_paths: dict[str, str] = {}
    if out_specialists_dir is not None:
        sdir = Path(out_specialists_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        slices = build_specialist_slices(
            all_clean_records,
            max_spec_turns=int(max_spec_turns),
            seed=int(seed),
            min_weight=min_weight,
            max_weight=max_weight,
        )
        for sname, srecs in slices.items():
            sp = write_jsonl(srecs, sdir / f"{sname}.jsonl")
            specialist_paths[sname] = str(sp)
            specialists_summary[sname] = summarize_records(srecs)

    survival_path_out: str | None = None
    survival_prompts: list[str] = []
    if out_survival_prompts is not None:
        survival_prompts = extract_preserved_survival_prompts(
            all_clean_records,
            count=int(num_survival_prompts),
            seed=int(seed),
        )
        sp_path = Path(out_survival_prompts)
        sp_path.parent.mkdir(parents=True, exist_ok=True)
        sp_path.write_text(
            json.dumps(survival_prompts, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        survival_path_out = str(sp_path)

    summary = {
        "inputs": [str(x) for x in inputs],
        "files_scanned": len(files),
        "episodes_loaded": episodes_loaded,
        "episodes_kept": episodes_kept,
        "quarantined_episodes_rejected": len(quarantined_rejected),
        "quarantined_seeds_sample": quarantined_rejected[:20],
        "dirty_episodes_rejected": dirty_rejected,
        "low_quality_episodes_rejected": low_quality_rejected,
        "overseer_failed_episodes_rejected": overseer_rejected,
        "total_clean_turns_available": len(all_clean_records),
        "outputs": {
            "main_jsonl": str(main_path),
            "specialists": specialist_paths,
            "preserved_survival_prompts": survival_path_out,
        },
        "main_dataset": summarize_records(main_records),
        "specialists": specialists_summary,
        "preserved_survival_prompts_count": len(survival_prompts),
    }

    if out_summary is not None:
        sum_p = Path(out_summary)
        sum_p.parent.mkdir(parents=True, exist_ok=True)
        sum_p.write_text(
            json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build tail-seeking SFT, specialist slices, and anchor survival prompts from Balatro transcripts."
    )
    ap.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        required=True,
        help="One or more transcript directories or .jsonl files (single-episode or merged)",
    )
    ap.add_argument("--out-main", type=str, required=True, help="Main stratified SFT JSONL output path")
    ap.add_argument(
        "--out-specialists-dir",
        type=str,
        default=None,
        help="Optional directory for spec_shop_econ.jsonl, spec_endless_exec.jsonl, spec_hand_math.jsonl",
    )
    ap.add_argument(
        "--out-survival-prompts",
        type=str,
        default=None,
        help="Output path for preserved_survival_prompts.json (defaults to <out-main-dir>/preserved_survival_prompts.json)",
    )
    ap.add_argument("--no-survival-prompts", action="store_true", help="Skip writing preserved_survival_prompts.json")
    ap.add_argument("--out-summary", type=str, default=None, help="Optional path to save summary JSON")
    ap.add_argument("--max-turns", type=int, default=14000, help="Max turns for main anchor dataset")
    ap.add_argument("--max-spec-turns", type=int, default=5000, help="Max turns per specialist slice")
    ap.add_argument("--num-survival-prompts", type=int, default=200, help="Number of Ante 1-8 survival prompts")
    ap.add_argument("--allow-eval-seeds", action="store_true", help="Diagnostic override: allow BHS7/8/9 seeds")
    ap.add_argument("--fail-on-quarantine", action="store_true", help="Raise error instead of skipping BHS7/8/9 seeds")
    ap.add_argument("--verify-overseer", action="store_true", help="Run overseer_audit.audit_transcript on every episode")
    ap.add_argument("--allow-dirty-episodes", action="store_true", help="Keep legal turns even from episodes with invalid turns")
    ap.add_argument(
        "--filter-white-winners",
        action="store_true",
        help="Keep White Stake episodes only if won_ante8 or best_hand>=5e4 or final_ante>=7 (high-stake keeps final_ante>=--min-high-stake-ante)",
    )
    ap.add_argument(
        "--min-high-stake-ante",
        type=int,
        default=4,
        help="Minimum final_ante for stake>1 episodes when --filter-white-winners is enabled (default: 4)",
    )
    ap.add_argument(
        "--max-select-blind-share",
        type=float,
        default=None,
        help="Optional cap on boilerplate select_blind share in main dataset (e.g. 0.05)",
    )
    ap.add_argument("--min-weight", type=float, default=0.1)
    ap.add_argument("--max-weight", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    surv_out: Path | None = None
    if not args.no_survival_prompts:
        surv_out = (
            Path(args.out_survival_prompts)
            if args.out_survival_prompts
            else (Path(args.out_main).parent / "preserved_survival_prompts.json")
        )
    summary_out = (
        Path(args.out_summary)
        if args.out_summary
        else Path(args.out_main).with_suffix(".summary.json")
    )

    summary = build_datasets(
        inputs=args.inputs,
        out_main=args.out_main,
        out_specialists_dir=args.out_specialists_dir,
        out_survival_prompts=surv_out,
        out_summary=summary_out,
        max_turns=int(args.max_turns),
        max_spec_turns=int(args.max_spec_turns),
        num_survival_prompts=int(args.num_survival_prompts),
        allow_eval_seeds=bool(args.allow_eval_seeds),
        fail_on_quarantine=bool(args.fail_on_quarantine),
        verify_overseer=bool(args.verify_overseer),
        require_clean_episode=not bool(args.allow_dirty_episodes),
        filter_white_winners=bool(args.filter_white_winners),
        min_high_stake_ante=int(args.min_high_stake_ante),
        max_select_blind_share=args.max_select_blind_share,
        min_weight=float(args.min_weight),
        max_weight=float(args.max_weight),
        seed=int(args.seed),
    )
    print(json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

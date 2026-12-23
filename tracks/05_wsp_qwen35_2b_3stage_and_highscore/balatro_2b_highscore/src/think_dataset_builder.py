"""Deterministic Ultra-Compact Thinking-Trace Dataset Builder for Qwen/Qwen3.5-2B Balatro.

Augments SFT JSONL files (from `src/dataset_builder.py`) or CF-DPO preference-pair JSONL
files (`chosen_action` / `rejected_action` from `src/mine_cfdpo_pairs.py`) with crisp,
deterministic, strictly human-visible 15-40 token reasoning traces matching Qwen3.5-2B's
exact `enable_thinking=True` chat-template format.

Exact Qwen3.5-2B `enable_thinking=True` Chat-Template Contract:
  - `apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)`
    appends `<|im_start|>assistant\\n<think>\\n` to the prompt!
  - Therefore every completion starts INSIDE `<think>\\n` (NO leading `<think>` tag) and
    uses Qwen3.5's native closing separator `\\n</think>\\n\\n` immediately before `<tool_call>`:
        `{rationale}\\n</think>\\n\\n<tool_call>\\n{"name":"...","arguments":{...}}\\n</tool_call>`

STRICT COMPLIANCE INVARIANT:
  - Computes EVERY rationale EXCLUSIVELY by parsing `rec["prompt"]` (the human-visible
    `player_view` text rendered by `HumanBalatroEnv`) and the tool call `(name, arguments)`.
  - NEVER imports `jackdaw`, NEVER touches engine state, NEVER reads record-level hidden
    metadata (`archetype`, etc.), and NEVER leaks face-down `??` card or Amber Acorn joker
    identities!
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.human_balatro_env import strip_thinking_segments

# ---------------------------------------------------------------------------
# Constants (Pure Public Vanilla Balatro Rules & Display Names)
# ---------------------------------------------------------------------------
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

RANK_VALUES: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}
VALUE_TO_RANK: dict[int, str] = {v: k for k, v in RANK_VALUES.items()}
FACE_RANKS: frozenset[str] = frozenset({"K", "Q", "J"})
SUITS: tuple[str, ...] = ("S", "H", "C", "D")

HAND_RANK_ORDER: dict[str, int] = {
    "High Card": 0,
    "Pair": 1,
    "Two Pair": 2,
    "Three of a Kind": 3,
    "Straight": 4,
    "Flush": 5,
    "Full House": 6,
    "Four of a Kind": 7,
    "Straight Flush": 8,
    "Five of a Kind": 9,
    "Flush House": 10,
    "Flush Five": 11,
}

S_TIER_JOKERS: frozenset[str] = frozenset(
    {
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
        "Oops! All 6s",
        "Yorick",
        "Canio",
        "Chicot",
        "Bloodstone",
        "Cavendish",
    }
)

ECON_JOKERS: frozenset[str] = frozenset(
    {
        "Mail-In Rebate",
        "Golden Ticket",
        "Trading Card",
        "Reserved Parking",
        "Cloud 9",
        "Rocket",
        "To the Moon",
        "Golden Joker",
        "Satellite",
        "Business Card",
        "Egg",
        "Gift Card",
        "Chaos the Clown",
        "Delayed Gratification",
        "Faceless Joker",
        "Midas Mask",
        "Rough Gem",
        "To Do List",
        "Diet Cola",
    }
)

XMULT_JOKERS: frozenset[str] = frozenset(
    {
        "Baron",
        "Triboulet",
        "The Idol",
        "Photograph",
        "Cavendish",
        "Constellation",
        "Hologram",
        "Yorick",
        "Canio",
        "Card Sharp",
        "Blackboard",
        "Acrobat",
        "Steel Joker",
        "Glass Joker",
        "Baseball Card",
        "Bloodstone",
        "Ancient Joker",
        "The Duo",
        "The Trio",
        "The Family",
        "The Order",
        "The Tribe",
        "Driver's License",
        "Campfire",
        "Lucky Cat",
        "Vampire",
        "Hit the Road",
        "Flower Pot",
        "Seeing Double",
        "Ramen",
        "Obelisk",
        "Loyalty Card",
        "Madness",
        "Throwback",
        "Joker Stencil",
        "Glass",
    }
)

COPIER_JOKERS: frozenset[str] = frozenset({"Blueprint", "Brainstorm"})
RETRIGGER_JOKERS: frozenset[str] = frozenset(
    {"Mime", "Hanging Chad", "Sock and Buskin", "Dusk", "Hack", "Seltzer"}
)

PLANET_TO_HAND: dict[str, str] = {
    "Pluto": "High Card",
    "Mercury": "Pair",
    "Uranus": "Two Pair",
    "Venus": "3oK",
    "Saturn": "Straight",
    "Jupiter": "Flush",
    "Earth": "Full House",
    "Mars": "4oK",
    "Neptune": "Str Flush",
    "Planet X": "5oK",
    "Ceres": "Flush House",
    "Eris": "Flush Five",
}

DECK_FIX_CONSUMABLES: frozenset[str] = frozenset(
    {
        "Death",
        "The Hanged Man",
        "The Chariot",
        "The Devil",
        "Justice",
        "Strength",
        "Cryptid",
        "Deja Vu",
        "Trance",
        "Talisman",
        "Medium",
        "Ectoplasm",
        "Immolate",
        "Aura",
    }
)

ECON_CONSUMABLES: frozenset[str] = frozenset(
    {"The Hermit", "Temperance", "The Fool", "The Emperor", "The High Priestess", "Judgement"}
)

BOSS_SHORT_RULES: dict[str, str] = {
    "The Plant": "debuffs faces",
    "The Mark": "faces facedown",
    "The House": "hand1 facedown",
    "The Fish": "draws facedown",
    "The Wheel": "1/7 facedown",
    "The Psychic": "must play 5",
    "The Needle": "1 hand only",
    "The Mouth": "1 hand type",
    "The Eye": "no repeat hand",
    "The Flint": "halves base",
    "The Water": "0 discards",
    "The Wall": "4x chips",
    "Violet Vessel": "6x chips",
    "The Serpent": "always draw 3",
    "The Manacle": "-1 hand size",
    "The Arm": "-1 hand lv",
    "The Ox": "most-played $0",
    "The Pillar": "played debuffed",
    "The Hook": "discards 2",
    "The Tooth": "-$1/card",
    "The Club": "debuffs C",
    "The Goad": "debuffs S",
    "The Head": "debuffs H",
    "The Window": "debuffs D",
    "Amber Acorn": "flips jokers",
    "Cerulean Bell": "1 forced card",
    "Crimson Heart": "disables 1 joker",
    "Verdant Leaf": "sell 1 joker",
}


# ---------------------------------------------------------------------------
# Parsed Pure-Visible Prompt Data Structures
# ---------------------------------------------------------------------------
@dataclass
class ParsedCard:
    idx: int
    raw: str
    face_down: bool = False
    is_stone: bool = False
    rank: str | None = None
    suit: str | None = None
    tags: tuple[str, ...] = ()
    debuff: bool = False
    forced: bool = False

    @property
    def rank_val(self) -> int:
        return RANK_VALUES.get(self.rank or "", 0)

    @property
    def is_face(self) -> bool:
        return (not self.face_down) and (self.rank in FACE_RANKS)

    @property
    def is_wild(self) -> bool:
        return (not self.face_down) and (not self.debuff) and ("Wild" in self.tags)

    @property
    def is_steel(self) -> bool:
        return (not self.face_down) and ("Steel" in self.tags)

    @property
    def is_gold(self) -> bool:
        return (not self.face_down) and ("Gold" in self.tags)

    @property
    def is_glass(self) -> bool:
        return (not self.face_down) and ("Glass" in self.tags)

    @property
    def has_red_seal(self) -> bool:
        return (not self.face_down) and ("RedSeal" in self.tags)

    @property
    def has_purple_seal(self) -> bool:
        return (not self.face_down) and ("PurpleSeal" in self.tags)

    @property
    def has_gold_seal(self) -> bool:
        return (not self.face_down) and ("GoldSeal" in self.tags)

    def short_label(self) -> str:
        if self.face_down:
            return "??"
        base = "Stone" if self.is_stone else f"{self.rank or '?'}{self.suit or '?'}"
        key_tags = [t for t in self.tags if t in ("Steel", "Glass", "Gold", "RedSeal", "PurpleSeal", "Poly", "Wild")]
        if key_tags:
            return f"{base}({','.join(key_tags[:2])})"
        return base

    def tiny_label(self) -> str:
        if self.face_down:
            return "??"
        if self.is_stone:
            return "St"
        return f"{self.rank or '?'}{self.suit or '?'}"


@dataclass
class ParsedJoker:
    idx: int
    name: str
    face_down: bool = False
    tags: tuple[str, ...] = ()
    live: str = ""
    sell: int | None = None
    debuff: bool = False


@dataclass
class ParsedItem:
    idx: int
    name: str
    cost: int | None = None
    tags: tuple[str, ...] = ()
    tooltip: str = ""
    face_down: bool = False
    raw: str = ""


@dataclass
class ParsedBlindSlot:
    slot: str
    state: str
    name: str
    target_str: str
    skip_tag: str = ""
    rule: str = ""
    selected: bool = False


@dataclass
class VisibleState:
    phase: str = "unknown"
    ante: int = 1
    dollars: int = 0
    interest_cap: int = 25
    hands_left: int = 0
    discards_left: int = 0
    hand_size: int = 8
    score_str: str = "0"
    target_str: str = ""
    score_num: float | None = None
    target_num: float | None = None
    reroll_cost: int | None = None
    free_rerolls: int = 0
    active_blind_name: str = ""
    active_blind_rule: str = ""
    active_blind_disabled: bool = False
    upcoming_boss_name: str = ""
    upcoming_boss_rule: str = ""
    blinds: list[ParsedBlindSlot] = field(default_factory=list)
    vouchers: list[str] = field(default_factory=list)
    jokers: list[ParsedJoker] = field(default_factory=list)
    joker_slots: int = 5
    consumables: list[ParsedItem] = field(default_factory=list)
    consumable_slots: int = 2
    last_tarot_planet: str = ""
    hand: list[ParsedCard] = field(default_factory=list)
    shop_cards: list[ParsedItem] = field(default_factory=list)
    shop_vouchers: list[ParsedItem] = field(default_factory=list)
    shop_boosters: list[ParsedItem] = field(default_factory=list)
    pack_kind: str = ""
    pack_picks_left: int = 1
    pack_cards: list[ParsedItem] = field(default_factory=list)
    most_played_hand: str = ""

    def visible_joker_names(self) -> list[str]:
        return [j.name for j in self.jokers if not j.face_down and not j.debuff]

    def has_joker(self, name: str) -> bool:
        return any((not j.face_down) and (not j.debuff) and j.name == name for j in self.jokers)

    def has_any_face_down_joker(self) -> bool:
        return any(j.face_down for j in self.jokers)

    def joker_target(self, name: str) -> str:
        for j in self.jokers:
            if not j.face_down and not j.debuff and j.name == name and "target:" in j.live:
                m = re.search(r"target:([^\s,)]+)", j.live)
                if m:
                    return m.group(1)
        return ""

    def has_voucher(self, name: str) -> bool:
        return any(v == name for v in self.vouchers)


# ---------------------------------------------------------------------------
# Pure Human-Visible Prompt Parser (ZERO Hidden Data!)
# ---------------------------------------------------------------------------
def _parse_compact_number(raw: str) -> float | None:
    s = str(raw).strip()
    if not s or s == "-":
        return None
    sl = s.lower()
    if "nan" in sl or "inf" in sl:
        return float("inf")
    s_clean = s.replace(",", "")
    try:
        return float(s_clean)
    except ValueError:
        return None


def _fmt_short_chips(val: float | None, fallback: str = "?") -> str:
    if val is None:
        return fallback or "?"
    if math.isnan(val) or math.isinf(val):
        return "nan"
    if val <= 0:
        return "0"
    if val < 10_000:
        iv = int(round(val))
        return str(iv)
    if val < 1_000_000:
        k = val / 1_000.0
        return f"{int(round(k))}k" if abs(k - round(k)) < 0.05 else f"{k:.1f}k"
    if val < 10_000_000:
        m = val / 1_000_000.0
        return f"{m:.1f}M"
    s = f"{val:.1e}".replace("e+", "e")
    s = re.sub(r"e0+(\d+)", r"e\1", s)
    return s.replace(".0e", "e")


def _parse_playing_card_token(idx: int, raw_tok: str) -> ParsedCard:
    tok = raw_tok.strip()
    if tok.startswith("??"):
        return ParsedCard(
            idx=idx,
            raw=tok,
            face_down=True,
            forced=("FORCED" in tok),
        )

    tags: list[str] = []
    base = tok
    m = re.match(r"^([^\(]+?)(?:\(([^)]+)\))?$", tok)
    if m:
        base = m.group(1).strip()
        if m.group(2):
            tags = [t.strip() for t in m.group(2).split(",") if t.strip()]

    debuff = "DEBUFF" in tags
    forced = "FORCED" in tags

    if base == "Stone":
        return ParsedCard(
            idx=idx,
            raw=tok,
            face_down=False,
            is_stone=True,
            rank=None,
            suit=None,
            tags=tuple(tags),
            debuff=debuff,
            forced=forced,
        )

    m_rs = re.match(r"^(10|[AKQJ2-9])([SHCD])$", base)
    if m_rs:
        return ParsedCard(
            idx=idx,
            raw=tok,
            face_down=False,
            is_stone=False,
            rank=m_rs.group(1),
            suit=m_rs.group(2),
            tags=tuple(tags),
            debuff=debuff,
            forced=forced,
        )

    return ParsedCard(
        idx=idx,
        raw=tok,
        face_down=False,
        is_stone=False,
        rank=None,
        suit=None,
        tags=tuple(tags),
        debuff=debuff,
        forced=forced,
    )


def _parse_joker_line(idx: int, body: str) -> ParsedJoker:
    s = body.strip()
    if s.startswith("??"):
        return ParsedJoker(idx=idx, name="??", face_down=True)

    sell: int | None = None
    m_sell = re.search(r"\[sell:\$(-?\d+)\]\s*$", s)
    if m_sell:
        sell = int(m_sell.group(1))
        s = s[: m_sell.start()].strip()

    # Strip description after " - "
    head = s.split(" - ", 1)[0].strip()

    live = ""
    m_live = re.search(r"\(([^)]+)\)\s*$", head)
    if m_live:
        live = m_live.group(1).strip()
        head = head[: m_live.start()].strip()

    tags: tuple[str, ...] = ()
    m_tags = re.search(r"\[([^\]]+)\]\s*$", head)
    if m_tags:
        tags = tuple(t.strip() for t in m_tags.group(1).split() if t.strip())
        head = head[: m_tags.start()].strip()

    return ParsedJoker(
        idx=idx,
        name=head,
        face_down=False,
        tags=tags,
        live=live,
        sell=sell,
        debuff=("DEBUFF" in tags),
    )


def _parse_indexed_item_line(idx: int, body: str) -> ParsedItem:
    s = body.strip()
    if s.startswith("??"):
        return ParsedItem(idx=idx, name="??", face_down=True, raw=s)

    # Remove trailing [sell:$X]
    s_nosell = re.sub(r"\s*\[sell:\$-?\d+\]\s*$", "", s)
    if " - " in s_nosell:
        head, tip = s_nosell.split(" - ", 1)
    else:
        head, tip = s_nosell, ""
    head = head.strip()
    tip = tip.strip()

    cost: int | None = None
    m_cost = re.search(r"\s\$(-?\d+)\s*$", head)
    if m_cost:
        cost = int(m_cost.group(1))
        head = head[: m_cost.start()].strip()

    tags: tuple[str, ...] = ()
    m_tags = re.search(r"\[([^\]]+)\]\s*$", head)
    if m_tags:
        tags = tuple(t.strip() for t in m_tags.group(1).split() if t.strip())
        head = head[: m_tags.start()].strip()

    return ParsedItem(
        idx=idx,
        name=head,
        cost=cost,
        tags=tags,
        tooltip=tip,
        face_down=False,
        raw=s,
    )


def parse_visible_prompt(prompt_text: str) -> VisibleState:
    """Parse a `HumanBalatroEnv` prompt string strictly from visible text."""
    st = VisibleState()
    lines = str(prompt_text).splitlines()
    section: str | None = None

    for line in lines:
        if line.startswith("BALATRO |"):
            m_ante = re.search(r"Ante\s+(\d+)", line)
            if m_ante:
                st.ante = int(m_ante.group(1))
            m_ph = re.search(r"PHASE:\s*([a-z_]+)", line)
            if m_ph:
                st.phase = m_ph.group(1)
            section = None
            continue

        if line.startswith("Money:"):
            m_dol = re.search(r"Money:\s*\$(-?\d+)", line)
            if m_dol:
                st.dollars = int(m_dol.group(1))
            m_cap = re.search(r"cap:\$(\d+)", line)
            if m_cap:
                st.interest_cap = int(m_cap.group(1))
            m_h = re.search(r"Hands:\s*(\d+)", line)
            if m_h:
                st.hands_left = int(m_h.group(1))
            m_d = re.search(r"Discards:\s*(\d+)", line)
            if m_d:
                st.discards_left = int(m_d.group(1))
            m_hs = re.search(r"HandSize:\s*(\d+)", line)
            if m_hs:
                st.hand_size = int(m_hs.group(1))
            m_sc = re.search(r"Score:\s*([^/|]+?)/([^|]+)", line)
            if m_sc:
                st.score_str = m_sc.group(1).strip()
                st.target_str = m_sc.group(2).strip()
                st.score_num = _parse_compact_number(st.score_str)
                st.target_num = _parse_compact_number(st.target_str)
            m_rr = re.search(r"Reroll:\s*\$(\d+)(?:\(free:(\d+)\))?", line)
            if m_rr:
                st.reroll_cost = int(m_rr.group(1))
                st.free_rerolls = int(m_rr.group(2)) if m_rr.group(2) else 0
            section = None
            continue

        if line.startswith("BLINDS:"):
            section = "blinds"
            continue

        if line.startswith("ACTIVE BLIND:"):
            rest = line[len("ACTIVE BLIND:") :].strip()
            m_ab = re.match(r"^([^(]+?)\s*\(([^)]+)\)(?::\s*(.*))?$", rest)
            if m_ab:
                st.active_blind_name = m_ab.group(1).strip()
                if not st.target_str:
                    st.target_str = m_ab.group(2).strip()
                    st.target_num = _parse_compact_number(st.target_str)
                rule_tail = (m_ab.group(3) or "").strip()
                st.active_blind_disabled = "DISABLED" in rule_tail
                st.active_blind_rule = rule_tail
            else:
                st.active_blind_name = rest
            section = None
            continue

        if line.startswith("UPCOMING BOSS:"):
            rest = line[len("UPCOMING BOSS:") :].strip()
            m_ub = re.match(r"^([^(]+?)\s*\(([^)]+)\)(?::\s*(.*))?$", rest)
            if m_ub:
                st.upcoming_boss_name = m_ub.group(1).strip()
                st.upcoming_boss_rule = (m_ub.group(3) or "").strip()
            section = None
            continue

        if line.startswith("VOUCHERS ("):
            after = line.split("):", 1)[1].strip() if "):" in line else ""
            # Voucher entries look like `Name (desc), Name2 (desc)`
            # Extract names cleanly by tracking parenthesis depth
            v_names: list[str] = []
            buf: list[str] = []
            depth = 0
            for ch in after:
                if ch == "(":
                    depth += 1
                    buf.append(ch)
                elif ch == ")":
                    depth = max(0, depth - 1)
                    buf.append(ch)
                elif ch == "," and depth == 0:
                    entry = "".join(buf).strip()
                    if entry:
                        v_names.append(entry.split(" (", 1)[0].strip())
                    buf = []
                else:
                    buf.append(ch)
            last_entry = "".join(buf).strip()
            if last_entry:
                v_names.append(last_entry.split(" (", 1)[0].strip())
            st.vouchers = v_names
            section = None
            continue

        if line.startswith("JOKERS ("):
            m_js = re.search(r"JOKERS\s*\(\d+/(\d+)\)", line)
            if m_js:
                st.joker_slots = int(m_js.group(1))
            section = "jokers"
            continue

        if line.startswith("CONSUMABLES ("):
            m_cs = re.search(r"CONSUMABLES\s*\(\d+/(\d+)\)", line)
            if m_cs:
                st.consumable_slots = int(m_cs.group(1))
            m_ltp = re.search(r"LastTarot/Planet:\s*([^:]+)", line)
            if m_ltp:
                st.last_tarot_planet = m_ltp.group(1).strip()
            section = "consumables"
            continue

        if line.startswith("HAND ("):
            after = line.split("):", 1)[1].strip() if "):" in line else ""
            cards: list[ParsedCard] = []
            for seg in after.split("|"):
                seg = seg.strip()
                m_c = re.match(r"^\[(\d+)\]\s*(.+)$", seg)
                if m_c:
                    cards.append(_parse_playing_card_token(int(m_c.group(1)), m_c.group(2)))
            st.hand = cards
            section = None
            continue

        if line.startswith("SHOP CARDS:"):
            section = "shop_cards"
            continue
        if line.startswith("SHOP VOUCHERS:"):
            section = "shop_vouchers"
            continue
        if line.startswith("SHOP BOOSTERS:"):
            section = "shop_boosters"
            continue

        if line.startswith("PACK ("):
            m_pk = re.match(r"^PACK\s*\(([^,]+),\s*picks_left=(\d+)\):", line)
            if m_pk:
                st.pack_kind = m_pk.group(1).strip()
                st.pack_picks_left = int(m_pk.group(2))
            section = "pack_cards"
            continue

        if line.startswith("HAND LEVELS:"):
            m_mp = re.search(r"MostPlayed:([^\n|]+)", line)
            if m_mp:
                st.most_played_hand = m_mp.group(1).strip()
            section = None
            continue

        if line.startswith("HUD:"):
            # Fallback fill for minimal synthetic prompts
            if st.phase == "unknown":
                m_hp = re.match(r"^HUD:\s*([a-z_]+)", line)
                if m_hp:
                    st.phase = m_hp.group(1)
            m_ha = re.search(r"\|\s*A(\d+)\s*\|", line)
            if m_ha and st.ante == 1:
                st.ante = int(m_ha.group(1))
            m_hd = re.search(r"\|\s*\$(-?\d+)\s*\|", line)
            if m_hd and st.dollars == 0:
                st.dollars = int(m_hd.group(1))
            section = None
            continue

        if section == "blinds" and (line.startswith(" *") or line.startswith("  ")):
            sel = line.startswith(" *")
            m_b = re.match(
                r"^\s*\*?(Small|Big|Boss)\s*\[([^\]]+)\]:\s*([^(]+?)\s*\(([^)]+)\)(.*)$",
                line,
            )
            if m_b:
                tail = m_b.group(5).strip()
                skip_tag = ""
                rule = ""
                m_st = re.search(r"SkipTag:\s*([^(]+?)(?:\s*\(|$)", tail)
                if m_st:
                    skip_tag = m_st.group(1).strip()
                elif tail.startswith(":"):
                    rule = tail[1:].strip()
                st.blinds.append(
                    ParsedBlindSlot(
                        slot=m_b.group(1),
                        state=m_b.group(2).strip(),
                        name=m_b.group(3).strip(),
                        target_str=m_b.group(4).strip(),
                        skip_tag=skip_tag,
                        rule=rule,
                        selected=sel or m_b.group(2).strip() == "Select",
                    )
                )
            else:
                section = None
            continue

        if section in ("jokers", "consumables", "shop_cards", "shop_vouchers", "shop_boosters", "pack_cards"):
            m_idx = re.match(r"^\s+\[(\d+)\]\s*(.+)$", line)
            if m_idx:
                i = int(m_idx.group(1))
                body = m_idx.group(2)
                if section == "jokers":
                    st.jokers.append(_parse_joker_line(i, body))
                elif section == "consumables":
                    st.consumables.append(_parse_indexed_item_line(i, body))
                elif section == "shop_cards":
                    st.shop_cards.append(_parse_indexed_item_line(i, body))
                elif section == "shop_vouchers":
                    st.shop_vouchers.append(_parse_indexed_item_line(i, body))
                elif section == "shop_boosters":
                    st.shop_boosters.append(_parse_indexed_item_line(i, body))
                elif section == "pack_cards":
                    st.pack_cards.append(_parse_indexed_item_line(i, body))
                continue
            section = None

    return st


# ---------------------------------------------------------------------------
# Exact Vanilla Balatro Poker-Hand Classifier (Strictly Visible Cards Only)
# ---------------------------------------------------------------------------
def _effective_suits(card: ParsedCard, smeared: bool) -> tuple[str, ...]:
    if card.face_down or card.is_stone or not card.suit:
        return ()
    if card.is_wild:
        return ("B", "R") if smeared else SUITS
    if smeared:
        return ("B",) if card.suit in ("S", "C") else ("R",)
    return (card.suit,)


def _check_flush(cards: Sequence[ParsedCard], need: int, smeared: bool) -> str | None:
    non_stone = [c for c in cards if not c.face_down and not c.is_stone]
    if len(non_stone) < need:
        return None
    target_suits = ("B", "R") if smeared else SUITS
    best_suit: str | None = None
    best_cnt = 0
    for s in target_suits:
        cnt = sum(1 for c in non_stone if s in _effective_suits(c, smeared))
        if cnt >= need and cnt > best_cnt:
            best_cnt = cnt
            best_suit = s
    if best_suit is None:
        return None
    if smeared:
        return "S/C" if best_suit == "B" else "H/D"
    return best_suit


def _find_straight_ranks(vals: Sequence[int], need: int, shortcut: bool) -> tuple[int, int] | None:
    """Return `(high_val, low_val)` of best straight of length >= `need`, or None."""
    uniq = sorted(set(v for v in vals if v > 0), reverse=True)
    if len(uniq) < need:
        return None
    # Include Ace as 1 for wheel straights (A-2-3-4-5)
    ext = list(uniq)
    if 14 in uniq:
        ext.append(1)

    max_gap = 2 if shortcut else 1
    # Check longest descending run
    best: tuple[int, int] | None = None
    run: list[int] = [ext[0]]
    for v in ext[1:]:
        diff = run[-1] - v
        if 1 <= diff <= max_gap:
            run.append(v)
        else:
            if len(run) >= need:
                cand = (run[0], run[need - 1])
                if best is None or cand[0] > best[0]:
                    best = cand
            run = [v]
    if len(run) >= need:
        cand = (run[0], run[need - 1])
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def classify_played_hand(
    played_cards: Sequence[ParsedCard],
    *,
    four_fingers: bool = False,
    shortcut: bool = False,
    smeared: bool = False,
) -> tuple[str, str]:
    """Return `(hand_type, concise_pattern)` strictly from visible `played_cards`.

    Returns `("facedown", "")` immediately if ANY played card is face-down `??`.
    """
    if not played_cards:
        return "High Card", ""
    if any(c.face_down for c in played_cards):
        return "facedown", ""

    non_stone = [c for c in played_cards if not c.is_stone and c.rank]
    if not non_stone:
        return "High Card", "Stone"

    flush_need = 4 if four_fingers else 5
    straight_need = 4 if four_fingers else 5

    rank_counts = Counter(c.rank for c in non_stone if c.rank)
    ordered_groups = sorted(
        rank_counts.items(),
        key=lambda kv: (kv[1], RANK_VALUES.get(kv[0], 0)),
        reverse=True,
    )
    top_rank, top_cnt = ordered_groups[0]
    sec_rank, sec_cnt = ordered_groups[1] if len(ordered_groups) > 1 else ("", 0)

    flush_suit = _check_flush(non_stone, flush_need, smeared)
    straight_span = _find_straight_ranks([c.rank_val for c in non_stone], straight_need, shortcut)

    # Exact vanilla Balatro hierarchy
    if top_cnt >= 5:
        if flush_suit is not None:
            return "Flush Five", f"{top_rank}s {flush_suit}"
        return "Five of a Kind", f"{top_rank}s"
    if top_cnt == 3 and sec_cnt == 2:
        if flush_suit is not None:
            return "Flush House", f"{top_rank}s+{sec_rank}s {flush_suit}"
        return "Full House", f"{top_rank}s+{sec_rank}s"
    if flush_suit is not None and straight_span is not None:
        hi = VALUE_TO_RANK.get(straight_span[0], str(straight_span[0]))
        lo = "A" if straight_span[1] == 1 else VALUE_TO_RANK.get(straight_span[1], str(straight_span[1]))
        return "Straight Flush", f"{hi}-{lo} {flush_suit}"
    if top_cnt >= 4:
        return "Four of a Kind", f"{top_rank}s"
    if flush_suit is not None:
        return "Flush", flush_suit
    if straight_span is not None:
        hi = VALUE_TO_RANK.get(straight_span[0], str(straight_span[0]))
        lo = "A" if straight_span[1] == 1 else VALUE_TO_RANK.get(straight_span[1], str(straight_span[1]))
        return "Straight", f"{hi}-{lo}"
    if top_cnt == 3:
        return "Three of a Kind", f"{top_rank}s"
    if top_cnt == 2 and sec_cnt == 2:
        return "Two Pair", f"{top_rank}s+{sec_rank}s"
    if top_cnt == 2:
        return "Pair", f"{top_rank}s"
    return "High Card", top_rank


def find_best_visible_hand(
    cards: Sequence[ParsedCard],
    *,
    four_fingers: bool = False,
    shortcut: bool = False,
    smeared: bool = False,
) -> tuple[str, str, list[int]]:
    """Find best visible playable poker hand `(hand_type, short_pattern, indices)` in `cards`."""
    vis = [c for c in cards if not c.face_down and not c.is_stone and c.rank]
    if not vis:
        if any(not c.face_down and c.is_stone for c in cards):
            st_idxs = [c.idx for c in cards if not c.face_down and c.is_stone][:1]
            return "High Card", "Stone", st_idxs
        return "facedown", "", []

    flush_need = 4 if four_fingers else 5
    straight_need = 4 if four_fingers else 5

    by_rank: dict[str, list[ParsedCard]] = {}
    for c in vis:
        assert c.rank is not None
        by_rank.setdefault(c.rank, []).append(c)

    rank_groups = sorted(
        by_rank.items(),
        key=lambda kv: (len(kv[1]), RANK_VALUES.get(kv[0], 0)),
        reverse=True,
    )

    candidates: list[tuple[int, int, str, str, list[int]]] = []

    def _add(ht: str, pat: str, idxs: list[int], tiebreak: int = 0) -> None:
        candidates.append((HAND_RANK_ORDER[ht], tiebreak, ht, pat, sorted(idxs)))

    # 1. Rank-multiplicity hands (5oK, 4oK, Full House, 3oK, Two Pair, Pair, High Card)
    r0, c0 = rank_groups[0]
    if len(c0) >= 5:
        idxs5 = [c.idx for c in c0[:5]]
        fl = _check_flush(c0[:5], 5, smeared)
        if fl:
            _add("Flush Five", f"{r0}s", idxs5, RANK_VALUES[r0])
        else:
            _add("Five of a Kind", f"{r0}s", idxs5, RANK_VALUES[r0])
    if len(c0) >= 4:
        _add("Four of a Kind", f"{r0}s", [c.idx for c in c0[:4]], RANK_VALUES[r0])
    if len(c0) >= 3 and len(rank_groups) >= 2 and len(rank_groups[1][1]) >= 2:
        r1, c1 = rank_groups[1]
        fh_cards = c0[:3] + c1[:2]
        fl = _check_flush(fh_cards, 5, smeared)
        if fl:
            _add("Flush House", f"{r0}s+{r1}s", [c.idx for c in fh_cards], RANK_VALUES[r0])
        else:
            _add("Full House", f"{r0}s+{r1}s", [c.idx for c in fh_cards], RANK_VALUES[r0])
    if len(c0) >= 3:
        _add("Three of a Kind", f"{r0}s", [c.idx for c in c0[:3]], RANK_VALUES[r0])
    if len(c0) >= 2 and len(rank_groups) >= 2 and len(rank_groups[1][1]) >= 2:
        r1, c1 = rank_groups[1]
        _add("Two Pair", f"{r0}s+{r1}s", [c.idx for c in (c0[:2] + c1[:2])], RANK_VALUES[r0])
    if len(c0) >= 2:
        _add("Pair", f"{r0}s", [c.idx for c in c0[:2]], RANK_VALUES[r0])
    top_hi = max(vis, key=lambda c: c.rank_val)
    _add("High Card", top_hi.rank or "?", [top_hi.idx], top_hi.rank_val)

    # 2. Flush & Straight Flush
    target_suits = ("B", "R") if smeared else SUITS
    for s in target_suits:
        s_cards = sorted(
            [c for c in vis if s in _effective_suits(c, smeared)],
            key=lambda c: c.rank_val,
            reverse=True,
        )
        if len(s_cards) >= flush_need:
            s_lbl = ("S/C" if s == "B" else "H/D") if smeared else s
            _add("Flush", s_lbl, [c.idx for c in s_cards[:5]], s_cards[0].rank_val)
            sf_span = _find_straight_ranks([c.rank_val for c in s_cards], straight_need, shortcut)
            if sf_span is not None:
                hi_r = VALUE_TO_RANK.get(sf_span[0], str(sf_span[0]))
                lo_r = "A" if sf_span[1] == 1 else VALUE_TO_RANK.get(sf_span[1], str(sf_span[1]))
                _add("Straight Flush", f"{hi_r}-{lo_r} {s_lbl}", [c.idx for c in s_cards[:5]], sf_span[0])

    # 3. Straight
    st_span = _find_straight_ranks([c.rank_val for c in vis], straight_need, shortcut)
    if st_span is not None:
        hi_v, lo_v = st_span
        picked: list[int] = []
        used_vals: set[int] = set()
        for c in sorted(vis, key=lambda x: x.rank_val, reverse=True):
            v = c.rank_val
            eff_v = 1 if (lo_v == 1 and v == 14) else v
            if lo_v <= eff_v <= hi_v and eff_v not in used_vals:
                picked.append(c.idx)
                used_vals.add(eff_v)
                if len(picked) == straight_need:
                    break
        hi_r = VALUE_TO_RANK.get(hi_v, str(hi_v))
        lo_r = "A" if lo_v == 1 else VALUE_TO_RANK.get(lo_v, str(lo_v))
        _add("Straight", f"{hi_r}-{lo_r}", picked, hi_v)

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, ht, pat, idxs = candidates[0]
    return ht, pat, idxs


def _find_draw_in_kept(
    kept: Sequence[ParsedCard],
    *,
    smeared: bool = False,
) -> tuple[str, list[int]] | None:
    """Detect a 4-card Flush draw or 4-card Straight draw in kept visible cards."""
    vis = [c for c in kept if not c.face_down and not c.is_stone and c.rank]
    if len(vis) < 4:
        return None
    target_suits = ("B", "R") if smeared else SUITS
    for s in target_suits:
        sc = [c for c in vis if s in _effective_suits(c, smeared)]
        if len(sc) == 4:
            s_lbl = ("S/C" if s == "B" else "H/D") if smeared else s
            return f"4-{s_lbl} draw", [c.idx for c in sc]
    # 4-card open/gutshot straight draw (4 distinct ranks within span <= 4)
    by_val: dict[int, int] = {}
    for c in vis:
        by_val.setdefault(c.rank_val, c.idx)
        if c.rank_val == 14:
            by_val.setdefault(1, c.idx)
    vals = sorted(by_val.keys(), reverse=True)
    for i in range(len(vals) - 3):
        win = vals[i : i + 4]
        if win[0] - win[3] <= 4:
            return "4-Straight draw", sorted(by_val[v] for v in win)
    return None


def _short_hand_name(ht: str) -> str:
    return {
        "Two Pair": "2P",
        "Three of a Kind": "3oK",
        "Four of a Kind": "4oK",
        "Five of a Kind": "5oK",
        "Straight Flush": "Str Flush",
        "Flush House": "Flush House",
        "Flush Five": "Flush Five",
    }.get(ht, ht)


def _fmt_idx_list(idxs: Sequence[int]) -> str:
    return "[" + ",".join(str(i) for i in idxs) + "]"


# ---------------------------------------------------------------------------
# Phase-Specific Compact Rationale Builders
# ---------------------------------------------------------------------------
def _visible_hand_groups(st: VisibleState) -> str:
    """Compact visible-only hand grouping (suits >=4, ranks >=2, 5-card straights) BEFORE deciding hand."""
    vis = [c for c in st.hand if not c.face_down and c.rank and c.suit]
    if not vis:
        return ""
    parts: list[str] = []
    # Suit counts >= 4
    by_suit: dict[str, list[int]] = {}
    for c in vis:
        by_suit.setdefault(c.suit, []).append(c.idx)
    top_suit = max(by_suit.items(), key=lambda kv: len(kv[1]), default=None)
    if top_suit and len(top_suit[1]) >= 4:
        parts.append(f"{len(top_suit[1])}{top_suit[0]}{_fmt_idx_list(top_suit[1][:5])}")
    # Rank groups >= 2
    by_rank: dict[str, list[int]] = {}
    for c in vis:
        by_rank.setdefault(c.rank, []).append(c.idx)
    _rval = {"A": 14, "K": 13, "Q": 12, "J": 11, "10": 10, "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2}
    rgroups = sorted(
        [(r, idxs) for r, idxs in by_rank.items() if len(idxs) >= 2],
        key=lambda kv: (-len(kv[1]), -_rval.get(kv[0], 0)),
    )
    for r, idxs in rgroups[:2]:
        parts.append(f"{len(idxs)}x{r}{_fmt_idx_list(idxs[:5])}")
    # Visible 5-card straight check
    val_to_idx: dict[int, int] = {}
    for c in vis:
        val_to_idx.setdefault(c.rank_val, c.idx)
        if c.rank_val == 14:
            val_to_idx.setdefault(1, c.idx)
    for hi in range(14, 4, -1):
        if all((hi - k) in val_to_idx for k in range(5)):
            s_idxs = sorted(val_to_idx[hi - k] for k in range(5))
            parts.append(f"Str{_fmt_idx_list(s_idxs)}")
            break
    return ("Scan:" + ",".join(parts) + ". ") if parts else ""


def _need_prefix(st: VisibleState) -> str:
    if st.target_num is not None:
        if math.isinf(st.target_num) or math.isnan(st.target_num):
            rem_str = "nan"
        else:
            sc = st.score_num if (st.score_num is not None and math.isfinite(st.score_num)) else 0.0
            rem = max(0.0, st.target_num - sc)
            rem_str = _fmt_short_chips(rem, fallback=st.target_str or "?")
    elif st.target_str:
        rem_str = st.target_str
    else:
        rem_str = "?"
    d_tag = "D:0 (play only)." if st.discards_left == 0 else f"D:{st.discards_left}."
    return f"Need {rem_str} H:{st.hands_left} {d_tag}"


def _rationale_play_hand(st: VisibleState, args: Mapping[str, Any]) -> str:
    cards_idx = [int(i) for i in (args.get("cards") or []) if isinstance(i, int) and not isinstance(i, bool)]
    idx_map = {c.idx: c for c in st.hand}
    played = [idx_map[i] for i in cards_idx if i in idx_map]
    played_set = set(cards_idx)
    held = [c for c in st.hand if c.idx not in played_set]

    four_f = st.has_joker("Four Fingers")
    shortcut = st.has_joker("Shortcut")
    smeared = st.has_joker("Smeared Joker")
    ht, pat = classify_played_hand(played, four_fingers=four_f, shortcut=shortcut, smeared=smeared)

    prefix = _need_prefix(st)
    scan = _visible_hand_groups(st)
    if scan:
        prefix = f"{prefix} {scan}".rstrip()
    idx_s = _fmt_idx_list(cards_idx)

    # Strictly protect face-down cards (The House / The Mark / The Fish / The Wheel)
    if ht == "facedown":
        fd_cnt = sum(1 for c in played if c.face_down)
        vis_part = ",".join(c.tiny_label() for c in played if not c.face_down)
        if vis_part:
            detail = f"Facedown({fd_cnt}??+{vis_part})"
        else:
            detail = f"Facedown({fd_cnt}??)"
        if st.active_blind_name == "The Serpent" and not st.active_blind_disabled and st.hands_left > 1:
            detail = f"Serpent dig; {detail}"
        return f"{prefix} {detail} -> play_hand {idx_s}"

    # Detect key visible synergies (NEVER leaks Amber Acorn ?? jokers!)
    syn_notes: list[str] = []
    has_baron = st.has_joker("Baron")
    has_mime = st.has_joker("Mime")
    has_photo = st.has_joker("Photograph")
    has_chad = st.has_joker("Hanging Chad")
    has_trib = st.has_joker("Triboulet")
    has_idol = st.has_joker("The Idol")
    has_dna = st.has_joker("DNA")
    has_bp = st.has_joker("Blueprint")
    has_bs = st.has_joker("Brainstorm")

    held_kings = [c for c in held if not c.face_down and c.rank == "K"]
    held_steel_k = [c for c in held_kings if c.is_steel]
    held_steel_any = [c for c in held if not c.face_down and c.is_steel]

    if has_dna and len(played) == 1 and (st.score_num or 0.0) == 0.0:
        syn_notes.append(f"DNA copy {played[0].short_label()}")
    elif st.active_blind_name == "The Serpent" and not st.active_blind_disabled and st.hands_left > 1 and len(played) == 1:
        syn_notes.append("Serpent dig")
    elif st.has_joker("Sixth Sense") and len(played) == 1 and played[0].rank == "6" and (st.score_num or 0.0) == 0.0:
        syn_notes.append("Sixth Sense 6")

    if has_baron and held_kings:
        bm = "Baron+Mime" if has_mime else "Baron"
        if held_steel_k:
            syn_notes.append(f"{bm} hold {len(held_steel_k)} Steel K")
        else:
            syn_notes.append(f"{bm} hold {len(held_kings)} K")
    elif has_mime and len(held_steel_any) >= 2:
        syn_notes.append(f"Mime hold {len(held_steel_any)} Steel")

    if has_trib and any(c.rank in ("K", "Q") for c in played):
        syn_notes.append("Triboulet K/Q")
    elif has_idol:
        tgt = st.joker_target("The Idol")
        if tgt and any(c.tiny_label() == tgt for c in played):
            syn_notes.append(f"Idol {tgt}")
    elif has_photo and any(c.is_face for c in played):
        first_face = next((c for c in played if c.is_face), None)
        if has_chad and played and played[0].is_face:
            syn_notes.append(f"Photo+Chad [{played[0].idx}]")
        elif (has_bp or has_bs) and first_face is not None:
            syn_notes.append(f"Photo copy [{first_face.idx}]")
        elif first_face is not None:
            syn_notes.append(f"Photo face [{first_face.idx}]")

    if not syn_notes:
        if st.has_joker("Half Joker") and len(played) <= 3:
            syn_notes.append("Half<=3")
        elif st.has_joker("Square Joker") and len(played) == 4:
            syn_notes.append("Square 4c")
        elif st.has_joker("Card Sharp") and (st.score_num or 0.0) > 0:
            syn_notes.append("Card Sharp")
        elif st.has_joker("Ride the Bus") and not any(c.is_face for c in played):
            syn_notes.append("Bus safe")
        elif st.has_joker("Blackboard") and held and all((not c.face_down) and c.suit in ("S", "C") for c in held):
            syn_notes.append("Blackboard S/C")
        elif st.active_blind_name == "The Psychic" and not st.active_blind_disabled and len(played) == 5:
            syn_notes.append("Psychic 5c")

    # Build concise hand description without duplicating card index lists or Scan prefix
    ht_desc = f"{ht} {pat}".strip() if pat else ht
    if syn_notes:
        body = f"{syn_notes[0]}; {ht_desc}"
    elif ht == "Flush" and len(played) <= 5:
        ranks_lbl = ",".join((c.rank or "St") for c in played)
        body = f"{ht_desc} ({ranks_lbl})"
    elif ht in ("Pair", "High Card") and len(played) <= 2:
        cards_lbl = ",".join(c.tiny_label() for c in played)
        body = f"{ht_desc} ({cards_lbl})"
    else:
        body = ht_desc

    return f"{prefix} {body} -> play_hand {idx_s}"


def _rationale_discard(st: VisibleState, args: Mapping[str, Any]) -> str:
    cards_idx = [int(i) for i in (args.get("cards") or []) if isinstance(i, int) and not isinstance(i, bool)]
    idx_map = {c.idx: c for c in st.hand}
    discarded = [idx_map[i] for i in cards_idx if i in idx_map]
    disc_set = set(cards_idx)
    kept = [c for c in st.hand if c.idx not in disc_set]

    four_f = st.has_joker("Four Fingers")
    shortcut = st.has_joker("Shortcut")
    smeared = st.has_joker("Smeared Joker")

    prefix = _need_prefix(st)
    scan = _visible_hand_groups(st)
    if scan:
        prefix = f"{prefix} {scan}".rstrip()
    idx_s = _fmt_idx_list(cards_idx)

    # Check special discard triggers strictly from visible Jokers/Seals
    mail_tgt = st.joker_target("Mail-In Rebate")
    if mail_tgt and any((not c.face_down) and c.rank == mail_tgt for c in discarded):
        return f"{prefix} Mail-In Rebate {mail_tgt} econ -> discard {idx_s}"
    if st.has_joker("Trading Card") and len(discarded) == 1:
        lbl = discarded[0].tiny_label()
        return f"{prefix} Trading Card cut {lbl} -> discard {idx_s}"
    if any(c.has_purple_seal for c in discarded):
        return f"{prefix} Trigger PurpleSeal Tarot -> discard {idx_s}"
    if st.has_joker("Burnt Joker") and discarded and not any(c.face_down for c in discarded):
        d_ht, _ = classify_played_hand(discarded, four_fingers=four_f, shortcut=shortcut, smeared=smeared)
        if st.discards_left >= 1 and d_ht != "High Card":
            return f"{prefix} Burnt lv {d_ht} -> discard {idx_s}"

    # Baron / Triboulet / Idol king-or-face digging
    if st.has_joker("Baron"):
        kept_k = [c for c in kept if not c.face_down and c.rank == "K"]
        disc_has_k = any((not c.face_down) and c.rank == "K" for c in discarded)
        if not disc_has_k and (kept_k or len(discarded) >= 3):
            keep_note = f"keep {len(kept_k)}K, " if kept_k else ""
            return f"{prefix} Baron dig Kings; {keep_note}discard non-K {idx_s}"

    if st.has_joker("Triboulet"):
        kept_kq = [c for c in kept if not c.face_down and c.rank in ("K", "Q")]
        disc_has_kq = any((not c.face_down) and c.rank in ("K", "Q") for c in discarded)
        if not disc_has_kq and kept_kq:
            return f"{prefix} Triboulet keep {len(kept_kq)} K/Q; dig -> discard {idx_s}"

    # Check draws in kept visible cards (4-card Flush or 4-card Straight)
    draw = _find_draw_in_kept(kept, smeared=smeared)
    if draw is not None:
        draw_lbl, draw_idxs = draw
        return f"{prefix} {draw_lbl} {_fmt_idx_list(draw_idxs)}; discard {idx_s}"

    # Contrast best visible playable hand vs what is kept!
    best_ht, best_pat, best_idxs = find_best_visible_hand(
        st.hand, four_fingers=four_f, shortcut=shortcut, smeared=smeared
    )
    kept_ht, kept_pat, kept_idxs = find_best_visible_hand(
        kept, four_fingers=four_f, shortcut=shortcut, smeared=smeared
    )

    if best_ht == "facedown":
        return f"{prefix} Facedown hand -> discard {idx_s}"

    best_short = f"{_short_hand_name(best_ht)} {best_pat}".strip() if best_pat else _short_hand_name(best_ht)
    if kept_ht not in ("High Card", "facedown"):
        kept_short = f"{_short_hand_name(kept_ht)} {kept_pat}".strip() if kept_pat else _short_hand_name(kept_ht)
        if kept_idxs == best_idxs:
            return f"{prefix} Best {best_short}; keep, discard {idx_s}"
        return f"{prefix} Best {best_short}; keep {kept_short}, discard {idx_s}"

    # Kept Steel / Gold / Glass / RedSeal cards?
    kept_spec = [c for c in kept if c.is_steel or c.is_gold or c.is_glass or c.has_red_seal]
    if kept_spec:
        k_lbl = ",".join(c.tiny_label() for c in kept_spec[:2])
        return f"{prefix} Best {best_short}; keep {k_lbl}, discard {idx_s}"

    return f"{prefix} Best {best_short}; dig -> discard {idx_s}"


def _rationale_reorder_jokers(st: VisibleState, tool_name: str, args: Mapping[str, Any]) -> str:
    n = len(st.jokers)
    if st.has_any_face_down_joker():
        if tool_name == "reorder_jokers":
            ord_s = _fmt_idx_list(args.get("order") or [])
            return f"Amber Acorn (?? jokers); test order -> reorder_jokers {ord_s}"
        idx = args.get("index", 0)
        d = args.get("direction", "right")
        return f"Amber Acorn (?? jokers); test swap -> swap_joker {idx} {d}"

    cur_order = list(range(n))
    if tool_name == "reorder_jokers":
        new_order = [int(i) for i in (args.get("order") or []) if isinstance(i, int)]
        act_str = (
            f"reorder_jokers {_fmt_idx_list(new_order)}"
            if len(new_order) <= 7
            else "reorder_jokers"
        )
    else:
        idx = int(args.get("index", 0))
        direction = str(args.get("direction", "right"))
        new_order = list(cur_order)
        if direction == "left" and 0 < idx < n:
            new_order[idx - 1], new_order[idx] = new_order[idx], new_order[idx - 1]
        elif direction == "right" and 0 <= idx < n - 1:
            new_order[idx], new_order[idx + 1] = new_order[idx + 1], new_order[idx]
        act_str = f"swap_joker {idx} {direction}"

    if len(new_order) != n or any(i < 0 or i >= n for i in new_order):
        return f"Optimize joker order -> {act_str}"

    new_names = [st.jokers[i].name for i in new_order]
    reasons: list[str] = []

    for pos, nm in enumerate(new_names):
        if nm == "Blueprint" and pos + 1 < len(new_names):
            reasons.append(f"Blueprint->{new_names[pos + 1]}")
        elif nm == "Brainstorm" and len(new_names) > 0 and new_names[0] != "Brainstorm":
            reasons.append(f"Brainstorm->{new_names[0]}")

    # Deduplicate reasons preserving order
    uniq_reasons: list[str] = []
    for r in reasons:
        if r not in uniq_reasons:
            uniq_reasons.append(r)

    if not uniq_reasons:
        has_xmult = any(nm in XMULT_JOKERS for nm in new_names)
        if "Photograph" in new_names and "Hanging Chad" in new_names:
            uniq_reasons.append("Photo+Chad sync")
        elif "Baron" in new_names and "Mime" in new_names:
            uniq_reasons.append("Baron+Mime sync")
        elif has_xmult:
            uniq_reasons.append("xMult right")
        else:
            uniq_reasons.append("align joker triggers")

    reason_s = ", ".join(uniq_reasons[:2])
    return f"{reason_s} -> {act_str}"


def _rationale_reorder_hand(st: VisibleState, tool_name: str, args: Mapping[str, Any]) -> str:
    n = len(st.hand)
    if tool_name == "reorder_hand":
        new_order = [int(i) for i in (args.get("order") or []) if isinstance(i, int)]
        act_str = (
            f"reorder_hand {_fmt_idx_list(new_order)}"
            if len(new_order) <= 8
            else "reorder_hand"
        )
    else:
        idx = int(args.get("index", 0))
        direction = str(args.get("direction", "right"))
        new_order = list(range(n))
        if direction == "left" and 0 < idx < n:
            new_order[idx - 1], new_order[idx] = new_order[idx], new_order[idx - 1]
        elif direction == "right" and 0 <= idx < n - 1:
            new_order[idx], new_order[idx + 1] = new_order[idx + 1], new_order[idx]
        act_str = f"swap_hand {idx} {direction}"

    if len(new_order) != n or any(i < 0 or i >= n for i in new_order):
        return f"Align hand order -> {act_str}"

    # Check if Death is in consumables or pack (Death converts LEFT -> RIGHT!)
    has_death = any(c.name == "Death" for c in st.consumables) or any(c.name == "Death" for c in st.pack_cards)
    if has_death:
        # Find first index that changed position
        changed = [pos for pos, orig in enumerate(new_order) if pos != orig]
        if changed:
            left_c = st.hand[new_order[changed[0]]].short_label()
            right_c = st.hand[new_order[changed[-1]]].short_label()
            return f"Death setup ({left_c} left->{right_c} right) -> {act_str}"
        return f"Death setup: target left->right -> {act_str}"

    new_first = st.hand[new_order[0]]
    old_first = st.hand[0]
    if new_first.idx != old_first.idx:
        has_p = st.has_joker("Photograph")
        has_c = st.has_joker("Hanging Chad")
        if (has_p or has_c) and (new_first.is_face or new_first.is_glass or new_first.has_red_seal):
            pc_lbl = "Photo+Chad" if (has_p and has_c) else ("Photo" if has_p else "Chad")
            return f"Move {new_first.short_label()} left for {pc_lbl} -> {act_str}"
        if new_first.is_glass or new_first.has_red_seal:
            return f"Move {new_first.short_label()} left to trigger first -> {act_str}"

    # Check if Steel/Gold moved right
    moved_right = [
        st.hand[orig]
        for new_pos, orig in enumerate(new_order)
        if new_pos > orig and (st.hand[orig].is_steel or st.hand[orig].is_gold)
    ]
    if moved_right:
        return f"Move {moved_right[0].short_label()} right -> {act_str}"

    # Generic concise hand ordering explanation
    moved = [orig for new_pos, orig in enumerate(new_order) if new_pos != orig]
    if moved:
        lbl = st.hand[moved[0]].short_label()
        return f"Position {lbl} for scoring order -> {act_str}"
    return f"Align hand order -> {act_str}"


def _format_targets_cards(st: VisibleState, targets: Sequence[int]) -> str:
    idx_map = {c.idx: c for c in st.hand}
    parts: list[str] = []
    for t in targets[:3]:
        c = idx_map.get(t)
        parts.append(f"[{t}]{c.tiny_label()}" if c is not None else f"[{t}]")
    return ",".join(parts)


def _describe_consumable_use(st: VisibleState, name: str, targets: list[int]) -> str:
    idx_map = {c.idx: c for c in st.hand}
    if name == "Death" and len(targets) == 2:
        lo, hi = sorted(targets)
        c_lo = idx_map[lo].tiny_label() if lo in idx_map else "?"
        c_hi = idx_map[hi].short_label() if hi in idx_map else "?"
        return f"Death [{lo}]{c_lo}->[{hi}]{c_hi}"
    if name == "The Hanged Man" and targets:
        return f"Hanged Man cut {_format_targets_cards(st, targets)}"
    if name == "The Chariot" and targets:
        return f"Chariot Steel {_format_targets_cards(st, targets)}"
    if name == "Justice" and targets:
        return f"Justice Glass {_format_targets_cards(st, targets)}"
    if name == "The Devil" and targets:
        return f"Devil Gold {_format_targets_cards(st, targets)}"
    if name == "Strength" and targets:
        return f"Strength +1 {_format_targets_cards(st, targets)}"
    if name == "Cryptid" and targets:
        return f"Cryptid x2 {_format_targets_cards(st, targets)}"
    if name in ("Deja Vu", "Trance", "Talisman", "Medium") and targets:
        return f"{name} seal {_format_targets_cards(st, targets)}"
    if name in PLANET_TO_HAND:
        return f"{name} lv {PLANET_TO_HAND[name]}"
    if name == "The Hermit":
        return f"Hermit double ${st.dollars}"
    if name == "Temperance":
        return "Temperance joker econ"
    if name == "The Fool" and st.last_tarot_planet:
        return f"Fool copy {st.last_tarot_planet}"
    if targets:
        return f"{name} on {_format_targets_cards(st, targets)}"
    return name


def _rationale_use_consumable(st: VisibleState, args: Mapping[str, Any]) -> str:
    idx = int(args.get("index", 0))
    targets = [int(i) for i in (args.get("targets") or []) if isinstance(i, int) and not isinstance(i, bool)]
    item = next((c for c in st.consumables if c.idx == idx), None)
    name = item.name if item is not None else f"consumable[{idx}]"
    desc = _describe_consumable_use(st, name, targets)
    tgt_s = f" {_fmt_idx_list(targets)}" if targets else ""
    return f"A{st.ante} ${st.dollars}; {desc} -> use_consumable {idx}{tgt_s}"


def _classify_shop_card_role(item: ParsedItem) -> str:
    if item.face_down:
        return "facedown"
    nm = item.name
    if nm in S_TIER_JOKERS:
        return "S-tier"
    if nm in ECON_JOKERS or nm in ECON_CONSUMABLES:
        return "econ"
    if nm in XMULT_JOKERS:
        return "xMult"
    if nm in RETRIGGER_JOKERS:
        return "retrigger"
    if nm in DECK_FIX_CONSUMABLES:
        return "deck-fix"
    if nm in PLANET_TO_HAND:
        return f"lv {PLANET_TO_HAND[nm]}"
    if "Mult" in item.tooltip:
        return "mult"
    if "Chips" in item.tooltip:
        return "chips"
    return "utility"


def _rationale_shop(st: VisibleState, tool_name: str, args: Mapping[str, Any]) -> str:
    j_cnt = len(st.jokers)
    hdr = f"A{st.ante} ${st.dollars} J:{j_cnt}/{st.joker_slots};"

    if tool_name == "buy_card":
        idx = int(args.get("index", 0))
        item = next((c for c in st.shop_cards if c.idx == idx), None)
        if item is None:
            return f"{hdr} buy shop[{idx}] -> buy_card {idx}"
        role = _classify_shop_card_role(item)
        chk = f"A{st.ante} ${st.dollars}>=${item.cost} J:{j_cnt}/{st.joker_slots};" if item.cost is not None else hdr
        ed = f" [{item.tags[0]}]" if item.tags and item.tags[0] in ("Neg", "Poly", "Holo", "Foil") else ""
        return f"{chk} buy {role} {item.name}{ed} -> buy_card {idx}"

    if tool_name == "buy_and_use":
        idx = int(args.get("index", 0))
        targets = [int(i) for i in (args.get("targets") or []) if isinstance(i, int) and not isinstance(i, bool)]
        item = next((c for c in st.shop_cards if c.idx == idx), None)
        if item is None:
            return f"{hdr} buy+use shop[{idx}] -> buy_and_use {idx}"
        role = _classify_shop_card_role(item)
        chk = f"A{st.ante} ${st.dollars}>=${item.cost};" if item.cost is not None else f"A{st.ante} ${st.dollars};"
        tgt_s = f" {_fmt_idx_list(targets)}" if targets else ""
        return f"{chk} buy+use {item.name} ({role}) -> buy_and_use {idx}{tgt_s}"

    if tool_name == "redeem_voucher":
        idx = int(args.get("index", 0))
        item = next((v for v in st.shop_vouchers if v.idx == idx), None)
        if item is None:
            return f"A{st.ante} ${st.dollars}; redeem voucher[{idx}] -> redeem_voucher {idx}"
        chk = f"A{st.ante} ${st.dollars}>=${item.cost};" if item.cost is not None else f"A{st.ante} ${st.dollars};"
        return f"{chk} redeem {item.name} -> redeem_voucher {idx}"

    if tool_name == "open_booster":
        idx = int(args.get("index", 0))
        item = next((b for b in st.shop_boosters if b.idx == idx), None)
        if item is None:
            return f"A{st.ante} ${st.dollars}; open booster[{idx}] -> open_booster {idx}"
        chk = f"A{st.ante} ${st.dollars}>=${item.cost};" if item.cost is not None else f"A{st.ante} ${st.dollars};"
        return f"{chk} open {item.name} -> open_booster {idx}"

    if tool_name == "reroll":
        if st.free_rerolls > 0:
            return f"A{st.ante} ${st.dollars}; free reroll -> reroll"
        chk = f"A{st.ante} ${st.dollars}>=${st.reroll_cost};" if st.reroll_cost is not None else f"A{st.ante} ${st.dollars};"
        reason = "hunt scaling/econ" if st.ante >= 4 else "find early power"
        return f"{chk} reroll to {reason} -> reroll"

    if tool_name == "next_round":
        if st.dollars < 5:
            return f"A{st.ante} ${st.dollars} low cash; leave shop -> next_round"
        if st.dollars <= st.interest_cap + 5:
            return f"A{st.ante} ${st.dollars}; save interest -> next_round"
        return f"A{st.ante} ${st.dollars}; shop done, bank ${st.dollars} -> next_round"

    return f"{hdr} {tool_name} -> {tool_name}"


def _rationale_sell_card(st: VisibleState, args: Mapping[str, Any]) -> str:
    area = str(args.get("area") or "jokers")
    idx = int(args.get("index", 0))
    if area == "jokers":
        j = next((x for x in st.jokers if x.idx == idx), None)
        nm = "??" if (j is None or j.face_down) else j.name
        sell_s = f" (+${j.sell})" if (j and j.sell is not None) else ""
        if st.active_blind_name == "Verdant Leaf" and not st.active_blind_disabled:
            return f"Verdant Leaf: sell {nm}{sell_s} to clear debuff -> sell_card jokers {idx}"
        if nm == "Luchador" and st.phase == "selecting_hand" and st.active_blind_name not in ("Small Blind", "Big Blind", ""):
            return f"Sell Luchador to disable {st.active_blind_name} -> sell_card jokers {idx}"
        if nm == "Invisible Joker":
            return f"Sell Invisible Joker to copy -> sell_card jokers {idx}"
        if nm == "Diet Cola":
            return f"Sell Diet Cola for Double Tag -> sell_card jokers {idx}"
        return f"A{st.ante} ${st.dollars} J:{len(st.jokers)}/{st.joker_slots}; sell {nm}{sell_s} for slot/econ -> sell_card jokers {idx}"

    c = next((x for x in st.consumables if x.idx == idx), None)
    nm = "??" if (c is None or c.face_down) else c.name
    return f"A{st.ante} ${st.dollars}; sell {nm} for slot/econ -> sell_card consumables {idx}"


def _rationale_pack(st: VisibleState, tool_name: str, args: Mapping[str, Any]) -> str:
    kind = st.pack_kind or "Pack"
    if tool_name == "skip_pack":
        if st.has_joker("Red Card"):
            return f"A{st.ante} {kind}: skip for Red Card +3M -> skip_pack"
        return f"A{st.ante} {kind}: skip low-value pack -> skip_pack"

    idx = int(args.get("index", 0))
    targets = [int(i) for i in (args.get("targets") or []) if isinstance(i, int) and not isinstance(i, bool)]
    item = next((c for c in st.pack_cards if c.idx == idx), None)
    nm = item.name if item is not None else f"card[{idx}]"
    tgt_s = f" {_fmt_idx_list(targets)}" if targets else ""

    if kind == "Celestial" or nm in PLANET_TO_HAND:
        hand_lbl = PLANET_TO_HAND.get(nm, "")
        suffix = f" {hand_lbl}" if hand_lbl else ""
        return f"Celestial: {nm}{suffix} -> pick_pack {idx}"
    if kind == "Buffoon":
        role = _classify_shop_card_role(item) if item is not None else ""
        role_s = f" ({role})" if role and role != "utility" else ""
        return f"Buffoon: take {nm}{role_s} -> pick_pack {idx}"
    if kind == "Standard":
        return f"Standard: add {nm} -> pick_pack {idx}"

    desc = _describe_consumable_use(st, nm, targets)
    return f"{kind}: {desc} -> pick_pack {idx}{tgt_s}"


def _rationale_blind_select(st: VisibleState, tool_name: str, args: Mapping[str, Any]) -> str:
    cur_slot = next((b for b in st.blinds if b.selected), None)
    boss_slot = next((b for b in st.blinds if b.slot == "Boss"), None)

    if tool_name == "reroll_boss":
        bname = (boss_slot.name if boss_slot else "") or st.upcoming_boss_name or "Boss"
        short_r = BOSS_SHORT_RULES.get(bname, "")
        v_note = "Retcon" if st.has_voucher("Retcon") else ("Director's Cut" if st.has_voucher("Director's Cut") else "reroll")
        r_part = f" ({short_r})" if short_r else ""
        return f"A{st.ante} Boss {bname}{r_part} + {v_note} -> reroll_boss"

    if tool_name == "skip_blind":
        slot_s = cur_slot.slot if cur_slot else "Blind"
        tag_s = cur_slot.skip_tag if (cur_slot and cur_slot.skip_tag) else "Skip Tag"
        return f"A{st.ante} {slot_s}: skip for {tag_s} -> skip_blind"

    if tool_name == "select_blind":
        if cur_slot is not None:
            if cur_slot.slot == "Boss":
                return f"A{st.ante} Boss {cur_slot.name} ({cur_slot.target_str}) -> select_blind"
            return f"A{st.ante} {cur_slot.slot} ({cur_slot.target_str}) -> select_blind"
        return f"A{st.ante} enter blind -> select_blind"

    return f"A{st.ante} {tool_name} -> {tool_name}"


# ---------------------------------------------------------------------------
# Unified Pure-Visible Rationale & Completion Builder
# ---------------------------------------------------------------------------
def _sanitize_rationale(text: str, max_chars: int = 128) -> str:
    """Ensure rationale is single-line, tag-free, and strictly compact."""
    s = re.sub(r"\s+", " ", str(text)).strip()
    # Never allow control tags inside rationale text
    for bad in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
        s = s.replace(bad, "")
    if len(s) <= max_chars:
        return s
    # Preserve trailing ` -> ...` action summary if trimming is ever needed
    if " -> " in s:
        head, tail = s.rsplit(" -> ", 1)
        budget = max(24, max_chars - len(tail) - 4)
        if len(head) > budget:
            head = head[:budget].rstrip(" ,;.")
        return f"{head} -> {tail}"
    return s[:max_chars].rstrip(" ,;.")


def build_rationale(
    prompt_text: str,
    tool_name: str,
    args: Mapping[str, Any] | None = None,
    *,
    max_chars: int = 128,
) -> str:
    """Deterministically generate a crisp, 100% human-visible rationale from `prompt_text` + action."""
    st = parse_visible_prompt(prompt_text)
    a = dict(args) if isinstance(args, Mapping) else {}
    t = str(tool_name).strip()

    if t == "play_hand":
        raw = _rationale_play_hand(st, a)
    elif t == "discard":
        raw = _rationale_discard(st, a)
    elif t in ("reorder_jokers", "swap_joker"):
        raw = _rationale_reorder_jokers(st, t, a)
    elif t in ("reorder_hand", "swap_hand"):
        raw = _rationale_reorder_hand(st, t, a)
    elif t == "use_consumable":
        raw = _rationale_use_consumable(st, a)
    elif t == "sell_card":
        raw = _rationale_sell_card(st, a)
    elif t in ("buy_card", "buy_and_use", "redeem_voucher", "open_booster", "reroll", "next_round"):
        raw = _rationale_shop(st, t, a)
    elif t in ("pick_pack", "skip_pack"):
        raw = _rationale_pack(st, t, a)
    elif t in ("select_blind", "skip_blind", "reroll_boss"):
        raw = _rationale_blind_select(st, t, a)
    elif t == "cash_out":
        raw = f"A{st.ante} round clear -> cash_out"
    elif t == "sort_hand":
        by = str(a.get("by", a.get("mode", "rank")))
        raw = f"Sort hand by {by} -> sort_hand {by}"
    else:
        raw = f"A{st.ante} {st.phase} -> {t}"

    return _sanitize_rationale(raw, max_chars=max_chars)


def parse_tool_call_json(raw_completion: str) -> tuple[str, dict[str, Any], str] | None:
    """Extract `(tool_name, arguments, canonical_tool_call_str)` from any SFT/CF-DPO completion."""
    if not raw_completion:
        return None
    cleaned, _ = strip_thinking_segments(raw_completion)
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
    if not isinstance(args, dict):
        return None
    payload = json.dumps({"name": name, "arguments": args}, separators=(",", ":"), ensure_ascii=False)
    canon_tc = f"<tool_call>\n{payload}\n</tool_call>"
    return name, args, canon_tc


def format_thinking_completion(rationale: str, tool_call_str: str) -> str:
    """Format completion in Qwen3.5-2B's exact `enable_thinking=True` post-prompt layout.

    Because `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)`
    already appends `<|im_start|>assistant\\n<think>\\n` to the prompt, the assistant
    completion begins immediately with `{rationale}` and closes with `\\n</think>\\n\\n{tool_call}`.
    """
    clean_r = _sanitize_rationale(rationale, max_chars=256)
    return f"{clean_r}\n</think>\n\n{tool_call_str.strip()}"


def augment_completion_text(
    prompt_text: str,
    raw_completion: str,
    *,
    max_chars: int = 128,
    preserve_existing_think: bool = False,
) -> tuple[str, str | None, bool]:
    """Augment one completion string; returns `(new_completion, rationale_or_none, augmented)`."""
    if preserve_existing_think and "</think>" in raw_completion:
        return raw_completion, None, False
    parsed = parse_tool_call_json(raw_completion)
    if parsed is None:
        return raw_completion, None, False
    t_name, t_args, canon_tc = parsed
    rationale = build_rationale(prompt_text, t_name, t_args, max_chars=max_chars)
    return format_thinking_completion(rationale, canon_tc), rationale, True


def _extract_prompt_from_record(rec: Mapping[str, Any]) -> str:
    for k in ("prompt", "prompt_observation", "prompt_text"):
        v = rec.get(k)
        if v is not None:
            return str(v)
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, Mapping) and m.get("role") == "user":
                return str(m.get("content") or "")
    return ""


def augment_record(
    rec: Mapping[str, Any],
    *,
    schema: str = "auto",
    max_chars: int = 128,
    preserve_existing_think: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Augment an SFT record or CF-DPO preference pair record deterministically.

    Returns `(new_record, info_dict)`.
    """
    out = dict(rec)
    prompt_text = _extract_prompt_from_record(rec)
    is_cfdpo = (
        schema == "cfdpo"
        or (
            schema == "auto"
            and any(k in rec for k in ("chosen_action", "chosen", "chosen_completion"))
            and any(k in rec for k in ("rejected_action", "rejected", "rejected_completion"))
        )
    )

    if is_cfdpo:
        c_key = next((k for k in ("chosen_action", "chosen", "chosen_completion") if k in rec), "chosen_action")
        r_key = next((k for k in ("rejected_action", "rejected", "rejected_completion") if k in rec), "rejected_action")
        c_new, c_rat, c_ok = augment_completion_text(
            prompt_text,
            str(rec.get(c_key) or ""),
            max_chars=max_chars,
            preserve_existing_think=preserve_existing_think,
        )
        r_new, r_rat, r_ok = augment_completion_text(
            prompt_text,
            str(rec.get(r_key) or ""),
            max_chars=max_chars,
            preserve_existing_think=preserve_existing_think,
        )
        out[c_key] = c_new
        out[r_key] = r_new
        return out, {
            "schema": "cfdpo",
            "augmented": c_ok,
            "rejected_augmented": r_ok,
            "rationale": c_rat,
            "rejected_rationale": r_rat,
        }

    # SFT schema (`completion` or `messages`)
    if "messages" in rec and isinstance(rec["messages"], list) and rec["messages"]:
        msgs = [dict(m) for m in rec["messages"]]
        if msgs[-1].get("role") == "assistant":
            new_c, rat, ok = augment_completion_text(
                prompt_text,
                str(msgs[-1].get("content") or ""),
                max_chars=max_chars,
                preserve_existing_think=preserve_existing_think,
            )
            msgs[-1]["content"] = new_c
            out["messages"] = msgs
            if "completion" in out:
                out["completion"] = new_c
            return out, {"schema": "sft_messages", "augmented": ok, "rationale": rat}

    comp_key = next((k for k in ("completion", "raw_model_output", "target_tool_call") if k in rec), "completion")
    new_c, rat, ok = augment_completion_text(
        prompt_text,
        str(rec.get(comp_key) or ""),
        max_chars=max_chars,
        preserve_existing_think=preserve_existing_think,
    )
    out[comp_key] = new_c
    return out, {"schema": "sft", "augmented": ok, "rationale": rat}


# ---------------------------------------------------------------------------
# File / Batch Processing & Optional Tokenizer Length Audit
# ---------------------------------------------------------------------------
def _percentile(sorted_vals: Sequence[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) + (float(sorted_vals[hi]) - float(sorted_vals[lo])) * frac


def augment_jsonl_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    schema: str = "auto",
    max_chars: int = 128,
    preserve_existing_think: bool = False,
    tokenizer: Any = None,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Augment an entire SFT or CF-DPO JSONL file with compact thinking traces."""
    in_p = Path(input_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n_total = 0
    n_augmented = 0
    n_skipped = 0
    schemas_seen: Counter[str] = Counter()
    think_char_lens: list[int] = []
    think_tok_lens: list[int] = []
    comp_tok_lens: list[int] = []

    with in_p.open("r", encoding="utf-8") as fin, out_p.open("w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            if max_records is not None and n_total >= int(max_records):
                break
            rec = json.loads(s)
            new_rec, info = augment_record(
                rec,
                schema=schema,
                max_chars=max_chars,
                preserve_existing_think=preserve_existing_think,
            )
            fout.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
            n_total += 1
            schemas_seen[info["schema"]] += 1
            if info["augmented"]:
                n_augmented += 1
                rat = info.get("rationale") or ""
                think_char_lens.append(len(rat))
                if tokenizer is not None:
                    think_tok_lens.append(len(tokenizer.encode(rat, add_special_tokens=False)))
                    comp_field = (
                        new_rec.get("chosen_action", new_rec.get("chosen", ""))
                        if info["schema"] == "cfdpo"
                        else new_rec.get("completion", "")
                    )
                    # Include +1 for EOS token (`<|im_end|>`)
                    comp_tok_lens.append(len(tokenizer.encode(str(comp_field), add_special_tokens=False)) + 1)
            else:
                n_skipped += 1

    think_char_lens.sort()
    stats: dict[str, Any] = {
        "input": str(in_p),
        "output": str(out_p),
        "records_total": n_total,
        "records_augmented": n_augmented,
        "records_skipped": n_skipped,
        "schemas": dict(schemas_seen),
        "think_chars": {
            "min": think_char_lens[0] if think_char_lens else 0,
            "p50": round(_percentile(think_char_lens, 0.50), 1),
            "p90": round(_percentile(think_char_lens, 0.90), 1),
            "p99": round(_percentile(think_char_lens, 0.99), 1),
            "max": think_char_lens[-1] if think_char_lens else 0,
        },
    }
    if think_tok_lens:
        think_tok_lens.sort()
        comp_tok_lens.sort()
        stats["think_tokens"] = {
            "min": think_tok_lens[0],
            "mean": round(sum(think_tok_lens) / len(think_tok_lens), 2),
            "p50": round(_percentile(think_tok_lens, 0.50), 1),
            "p90": round(_percentile(think_tok_lens, 0.90), 1),
            "p99": round(_percentile(think_tok_lens, 0.99), 1),
            "max": think_tok_lens[-1],
        }
        stats["total_comp_tokens_with_eos"] = {
            "min": comp_tok_lens[0],
            "mean": round(sum(comp_tok_lens) / len(comp_tok_lens), 2),
            "p50": round(_percentile(comp_tok_lens, 0.50), 1),
            "p90": round(_percentile(comp_tok_lens, 0.90), 1),
            "p99": round(_percentile(comp_tok_lens, 0.99), 1),
            "max": comp_tok_lens[-1],
        }
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Augment Balatro SFT or CF-DPO JSONLs with compact Qwen3.5 enable_thinking=True traces."
    )
    ap.add_argument("--input", type=str, default=None, help="Single input JSONL path")
    ap.add_argument("--output", type=str, default=None, help="Single output JSONL path (used with --input)")
    ap.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        default=None,
        help="One or more input JSONL paths or globs (used with --out-dir)",
    )
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory for batch mode (--inputs)")
    ap.add_argument("--suffix", type=str, default="", help="Optional filename stem suffix in batch mode (e.g. _think)")
    ap.add_argument("--schema", choices=["auto", "sft", "cfdpo"], default="auto")
    ap.add_argument("--max-chars", type=int, default=128, help="Hard character cap on rationale length")
    ap.add_argument(
        "--preserve-existing-think",
        action="store_true",
        help="Keep existing `</think>` completions untouched instead of regenerating deterministically",
    )
    ap.add_argument("--max-records", type=int, default=None, help="Optional cap per file for quick testing")
    ap.add_argument("--verify-tokenizer", action="store_true", help="Compute exact Qwen3.5 token length percentiles")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--stats-out", type=str, default=None, help="Optional path to save summary stats JSON")
    return ap


def _expand_inputs(raw_inputs: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for item in raw_inputs:
        matches = glob.glob(item)
        cands = [Path(m) for m in sorted(matches)] if matches else [Path(item)]
        for c in cands:
            if c.is_dir():
                for jf in sorted(c.glob("*.jsonl")):
                    rp = jf.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        paths.append(jf)
            else:
                rp = c.resolve()
                if rp not in seen:
                    seen.add(rp)
                    paths.append(c)
    return paths


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    tokenizer = None
    if args.verify_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    results: list[dict[str, Any]] = []
    if args.input:
        if not args.output:
            raise ValueError("--output is required when using --input")
        res = augment_jsonl_file(
            args.input,
            args.output,
            schema=args.schema,
            max_chars=int(args.max_chars),
            preserve_existing_think=bool(args.preserve_existing_think),
            tokenizer=tokenizer,
            max_records=args.max_records,
        )
        results.append(res)
    elif args.inputs:
        if not args.out_dir:
            raise ValueError("--out-dir is required when using --inputs")
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for in_p in _expand_inputs(args.inputs):
            out_name = f"{in_p.stem}{args.suffix}{in_p.suffix}" if args.suffix else in_p.name
            res = augment_jsonl_file(
                in_p,
                out_dir / out_name,
                schema=args.schema,
                max_chars=int(args.max_chars),
                preserve_existing_think=bool(args.preserve_existing_think),
                tokenizer=tokenizer,
                max_records=args.max_records,
            )
            results.append(res)
    else:
        raise ValueError("Provide either --input <file> --output <file> or --inputs <files...> --out-dir <dir>")

    payload: dict[str, Any] = {"files": results}
    if args.stats_out:
        sp = Path(args.stats_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

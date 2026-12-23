"""Human-equivalent Jackdaw Balatro environment wrapper, compact ASCII formatter,
xgrammar-compatible Rust-regex legal action generator, and Overseer guardrails.

Strictly enforces human-visible state (`player_view()`) and legal UI actions.
Snapshots (`snapshot()` / `restore()`) are gated behind `allow_training_snapshots=True`
and raise `PermissionError` during evaluation or teacher data generation.
"""
from __future__ import annotations

import importlib
import inspect
import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import (
    DECK_ID,
    EXPLOIT_BLACKLIST,
    MAX_ACTIONS_PER_SHOP,
    MAX_STEPS_PER_EPISODE,
    NANEINF_SCORE,
    STAKE,
    sanitize_best_hand,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Mappings
# ---------------------------------------------------------------------------
SUIT_TO_ASCII = {
    "Spades": "S",
    "Hearts": "H",
    "Clubs": "C",
    "Diamonds": "D",
    "S": "S",
    "H": "H",
    "C": "C",
    "D": "D",
    "♠": "S",
    "♥": "H",
    "♣": "C",
    "♦": "D",
}

RANK_TO_ASCII = {
    "Ace": "A",
    "King": "K",
    "Queen": "Q",
    "Jack": "J",
    "10": "T",
    "Ten": "T",
    "T": "T",
    "9": "9",
    "8": "8",
    "7": "7",
    "6": "6",
    "5": "5",
    "4": "4",
    "3": "3",
    "2": "2",
    "A": "A",
    "K": "K",
    "Q": "Q",
    "J": "J",
}

RANK_ORDER = ("A", "K", "Q", "J", "T", "9", "8", "7", "6", "5", "4", "3", "2")
SUIT_ORDER = ("S", "H", "C", "D")

# Target-count metadata for Tarot / Spectral consumables that target hand cards
CONSUMABLE_TARGET_COUNTS: Dict[str, Tuple[int, int]] = {
    # (min_targets, max_targets)
    "The Magician": (1, 2),
    "The Empress": (1, 2),
    "The Hierophant": (1, 2),
    "The Lovers": (1, 1),
    "The Chariot": (1, 1),
    "Justice": (1, 1),
    "Strength": (1, 2),
    "The Hanged Man": (1, 2),
    "Death": (2, 2),
    "The Devil": (1, 1),
    "The Tower": (1, 1),
    "The Star": (1, 3),
    "The Moon": (1, 3),
    "The Sun": (1, 3),
    "The World": (1, 3),
    "Aura": (1, 1),
    "Deja Vu": (1, 1),
    "Talisman": (1, 1),
    "Trance": (1, 1),
    "Medium": (1, 1),
    "Cryptid": (1, 1),
}

# Canonical phase normalization from Jackdaw / Balatro state names
PHASE_ALIASES = {
    "BLIND_SELECT": "BLIND_SELECT",
    "SELECT_BLIND": "BLIND_SELECT",
    "SELECTING_HAND": "SELECTING_HAND",
    "PLAY_HAND": "SELECTING_HAND",
    "HAND": "SELECTING_HAND",
    "ROUND_EVAL": "ROUND_EVAL",
    "CASH_OUT": "ROUND_EVAL",
    "SHOP": "SHOP",
    "BOOSTER": "PACK_OPEN",
    "PACK": "PACK_OPEN",
    "PACK_OPEN": "PACK_OPEN",
    "TAROT_PACK": "PACK_OPEN",
    "PLANET_PACK": "PACK_OPEN",
    "SPECTRAL_PACK": "PACK_OPEN",
    "STANDARD_PACK": "PACK_OPEN",
    "BUFFOON_PACK": "PACK_OPEN",
    "SMODS_BOOSTER_OPENED": "PACK_OPEN",
    "GAME_OVER": "GAME_OVER",
    "LOSS": "GAME_OVER",
    "LOST": "GAME_OVER",
    "WIN": "WIN",
    "WON": "WIN",
}


# ---------------------------------------------------------------------------
# Public Dataclasses & Text Helpers
# ---------------------------------------------------------------------------
@dataclass
class StepResult:
    done: bool
    best_hand: float
    last_hand_score: float
    ante: int
    round_num: int
    phase: str
    won: bool = False
    overseer_flags: List[str] = field(default_factory=list)
    info: Dict[str, Any] = field(default_factory=dict)


def parse_action_text(raw_text: str) -> Tuple[str, str]:
    """Extract (plan_note, action_str) from model output (`PLAN: ...\\nACT: ...` or `ACT: ...`)."""
    if not raw_text:
        return "", ""
    text = raw_text.strip()
    plan_note = ""
    action_str = ""
    plan_match = re.search(r"PLAN:\s*([^\n]+)", text)
    if plan_match:
        plan_note = plan_match.group(1).strip()[:160]
    act_match = re.search(r"ACT:\s*([^\n]+)", text)
    if act_match:
        action_str = act_match.group(1).strip()
    else:
        # Fallback: take last non-empty line
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        action_str = lines[-1] if lines else ""
    return plan_note, action_str


def _fmt_score(val: float) -> str:
    clean = sanitize_best_hand(val)
    if clean >= NANEINF_SCORE:
        return "naneinf(1e308)"
    if clean >= 1e6:
        return f"{clean:.2e}".replace("+0", "").replace("+", "")
    if clean == int(clean):
        return f"{int(clean):,}"
    return f"{clean:,.0f}"


def _safe_get(obj: Any, *keys: str, default: Any = None) -> Any:
    """Safely fetch attribute or dict key trying multiple candidate names."""
    if obj is None:
        return default
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            val = obj[k]
            if val is not None:
                return val
        elif hasattr(obj, k):
            val = getattr(obj, k)
            if val is not None:
                return val
    return default


def _norm_rank(val: Any) -> str:
    if val is None:
        return "?"
    s = str(val).strip()
    return RANK_TO_ASCII.get(s, s[:1].upper() if s else "?")


def _norm_suit(val: Any) -> str:
    if val is None:
        return "?"
    s = str(val).strip()
    return SUIT_TO_ASCII.get(s, s[:1].upper() if s else "?")


def _norm_phase(raw: Any) -> str:
    if raw is None:
        return "GAME_OVER"
    s = str(raw).strip().upper()
    # Handle enum strings like "Phase.SELECTING_HAND" or "GameState.SHOP"
    if "." in s:
        s = s.split(".")[-1]
    if s in PHASE_ALIASES:
        return PHASE_ALIASES[s]
    if "PACK" in s or "BOOSTER" in s:
        return "PACK_OPEN"
    if "BLIND" in s:
        return "BLIND_SELECT"
    if "HAND" in s or "PLAY" in s:
        return "SELECTING_HAND"
    if "CASH" in s or "EVAL" in s:
        return "ROUND_EVAL"
    if "SHOP" in s:
        return "SHOP"
    if "OVER" in s or "LOSE" in s or "LOST" in s:
        return "GAME_OVER"
    return s


# ---------------------------------------------------------------------------
# Defensive Jackdaw Runtime Adapter
# ---------------------------------------------------------------------------
class _JackdawActionResolver:
    """Dynamically resolves Jackdaw action classes and constructor kwargs at runtime.

    Avoids hard failures if minor Jackdaw release versions rename an action class
    or parameter (e.g., `BuyCard` vs `BuyShopCard`, `indices` vs `cards`).
    """

    def __init__(self) -> None:
        self._actions_mod = None
        self._classes: Dict[str, Any] = {}
        for mod_name in ("jackdaw.engine.actions", "jackdaw.core.actions", "jackdaw.actions"):
            try:
                self._actions_mod = importlib.import_module(mod_name)
                break
            except ImportError:
                continue
        if self._actions_mod is not None:
            for name in dir(self._actions_mod):
                obj = getattr(self._actions_mod, name)
                if inspect.isclass(obj):
                    self._classes[name.lower()] = obj

    def available_class_names(self) -> List[str]:
        return sorted(self._classes.keys())

    def find_class(self, *candidates: str) -> Optional[Any]:
        for name in candidates:
            cls = self._classes.get(name.lower())
            if cls is not None:
                return cls
        return None

    def build(self, candidates: Sequence[str], **kwargs: Any) -> Any:
        cls = self.find_class(*candidates)
        if cls is None:
            raise RuntimeError(
                f"Jackdaw action class not found among {candidates}. "
                f"Available: {self.available_class_names()[:30]}"
            )
        sig = inspect.signature(cls)
        params = list(sig.parameters.values())
        if not params or not kwargs:
            return cls()

        # Match kwargs to actual parameter names, allowing common aliases
        alias_map: Dict[str, Tuple[str, ...]] = {
            "cards": ("cards", "indices", "card_indices", "hand_indices"),
            "targets": ("targets", "target_indices", "cards", "hand_indices"),
            "index": ("index", "idx", "slot", "card_index", "joker_index", "pack_index", "voucher_index"),
            "src": ("src", "from_idx", "from_index", "a", "i", "index_a"),
            "dst": ("dst", "to_idx", "to_index", "b", "j", "index_b"),
            "order": ("order", "permutation", "indices"),
        }
        bound: Dict[str, Any] = {}
        param_names = [p.name for p in params if p.name != "self"]
        for k, v in kwargs.items():
            if v is None:
                continue
            if k in param_names:
                bound[k] = v
                continue
            for alias in alias_map.get(k, ()):
                if alias in param_names and alias not in bound:
                    bound[alias] = v
                    break

        try:
            return cls(**bound)
        except TypeError:
            # Fallback to positional arguments in declared order
            vals = [v for v in kwargs.values() if v is not None]
            return cls(*vals[: len(param_names)])


class _JackdawBackend:
    """Thin defensive wrapper around `jackdaw.core.Game` (preferred) or `BalatroEnvironment`."""

    def __init__(self, seed: str, deck: str = DECK_ID, stake: int = STAKE) -> None:
        self.seed = str(seed)
        self.deck = deck
        self.stake = stake
        self.resolver = _JackdawActionResolver()
        self.game: Any = None
        self.env: Any = None
        self._init_engine()

    def _init_engine(self) -> None:
        # Prefer direct `jackdaw.core.Game` for clean Endless + record_scoring + snapshot control
        try:
            core_mod = importlib.import_module("jackdaw.core")
            game_cls = getattr(core_mod, "Game")
            sig = inspect.signature(game_cls.new)
            kwargs: Dict[str, Any] = {}
            if "stake" in sig.parameters:
                kwargs["stake"] = self.stake
            if "seed" in sig.parameters:
                kwargs["seed"] = self.seed
            if "end_on_win" in sig.parameters:
                kwargs["end_on_win"] = False
            self.game = game_cls.new(self.deck, **kwargs)
            if hasattr(self.game, "record_scoring"):
                self.game.record_scoring = True
            return
        except Exception:
            self.game = None

        # Fallback: `jackdaw.env.BalatroEnvironment(end_on_win=False)`
        env_mod = importlib.import_module("jackdaw.env")
        env_cls = getattr(env_mod, "BalatroEnvironment")
        self.env = env_cls(end_on_win=False)
        reset_sig = inspect.signature(self.env.reset)
        reset_kwargs: Dict[str, Any] = {}
        if "options" in reset_sig.parameters:
            reset_kwargs["options"] = {"deck": self.deck, "stake": self.stake, "seed": self.seed}
        self.env.reset(**reset_kwargs)
        # Try to grab underlying game handle if exposed
        self.game = _safe_get(self.env, "game", "_game", default=None)
        if self.game is None and hasattr(self.env, "adapter"):
            self.game = _safe_get(self.env.adapter, "game", "_game", default=None)
        if self.game is not None and hasattr(self.game, "record_scoring"):
            self.game.record_scoring = True

    def raw_player_view(self) -> Dict[str, Any]:
        if self.game is not None and hasattr(self.game, "player_view"):
            pv = self.game.player_view()
            return pv if isinstance(pv, dict) else _obj_to_dict(pv)
        if self.env is not None and hasattr(self.env, "player_view"):
            pv = self.env.player_view()
            return pv if isinstance(pv, dict) else _obj_to_dict(pv)
        raise RuntimeError("Neither jackdaw Game nor BalatroEnvironment exposes player_view().")

    def last_play_score(self) -> float:
        if self.game is None:
            return 0.0
        lp = _safe_get(self.game, "last_play", default=None)
        if lp is None:
            return 0.0
        score = _safe_get(lp, "score", "total", "total_chips", "chips", default=0.0)
        return sanitize_best_hand(score)

    def step_action(self, action_obj: Any) -> Any:
        if self.game is not None and hasattr(self.game, "step"):
            return self.game.step(action_obj)
        if self.env is not None and hasattr(self.env, "step"):
            return self.env.step(action_obj)
        raise RuntimeError("No step() method found on Jackdaw backend.")

    def to_snapshot(self) -> Dict[str, Any]:
        if self.game is not None and hasattr(self.game, "to_dict"):
            return self.game.to_dict()
        raise RuntimeError("Jackdaw backend does not expose game.to_dict() for snapshots.")

    def from_snapshot(self, snap: Dict[str, Any]) -> None:
        if self.game is not None and hasattr(self.game, "replace_state"):
            self.game.replace_state(snap)
            return
        core_mod = importlib.import_module("jackdaw.core")
        game_cls = getattr(core_mod, "Game")
        self.game = game_cls.from_dict(snap)
        if hasattr(self.game, "record_scoring"):
            self.game.record_scoring = True


def _obj_to_dict(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _obj_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_obj_to_dict(x) for x in obj]
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "__dict__"):
        return {k: _obj_to_dict(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


# ---------------------------------------------------------------------------
# Human-Equivalent Balatro Environment Wrapper
# ---------------------------------------------------------------------------
class HumanViewBalatroEnv:
    """Human-equivalent Balatro interface over Jackdaw.

    - Strictly exposes `player_view()` (no RNG peeking, no draw-pile order, face-down = `??`).
    - Provides compact ASCII observations (`format_observation`), concrete legal actions
      (`legal_actions`), and `xgrammar`-compatible Rust regexes (`legal_action_regex`).
    - Tracks `best_hand` with `naneinf -> 1e308` sanitization and enforces Overseer caps.
    """

    def __init__(
        self,
        seed: str,
        allow_training_snapshots: bool = False,
        deck: str = DECK_ID,
        stake: int = STAKE,
    ) -> None:
        self.seed = str(seed)
        self._allow_training_snapshots = bool(allow_training_snapshots)
        self.deck = deck
        self.stake = stake

        self._backend = _JackdawBackend(seed=self.seed, deck=self.deck, stake=self.stake)
        self.best_hand: float = 0.0
        self.won: bool = False
        self.steps: int = 0
        self.shop_actions: int = 0
        self.overseer_flags: List[str] = []
        self._last_phase: str = ""
        self._cached_view: Optional[Dict[str, Any]] = None
        self._refresh_view()

    # -----------------------------------------------------------------------
    # Snapshot Gate (Training-Only Shop Branching)
    # -----------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        if not self._allow_training_snapshots:
            if "rng_peek" not in self.overseer_flags:
                self.overseer_flags.append("rng_peek")
            raise PermissionError(
                "snapshot() is forbidden unless allow_training_snapshots=True (Overseer guardrail)."
            )
        return {
            "jackdaw_state": self._backend.to_snapshot(),
            "best_hand": self.best_hand,
            "won": self.won,
            "steps": self.steps,
            "shop_actions": self.shop_actions,
            "overseer_flags": list(self.overseer_flags),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        if not self._allow_training_snapshots:
            if "save_scum" not in self.overseer_flags:
                self.overseer_flags.append("save_scum")
            raise PermissionError(
                "restore() is forbidden unless allow_training_snapshots=True (Overseer guardrail)."
            )
        self._backend.from_snapshot(snap["jackdaw_state"])
        self.best_hand = sanitize_best_hand(snap.get("best_hand", 0.0))
        self.won = bool(snap.get("won", False))
        self.steps = int(snap.get("steps", 0))
        self.shop_actions = int(snap.get("shop_actions", 0))
        self.overseer_flags = list(snap.get("overseer_flags", []))
        self._refresh_view()

    # -----------------------------------------------------------------------
    # Player View Extraction & Normalization (Strictly Human-Visible)
    # -----------------------------------------------------------------------
    def _refresh_view(self) -> Dict[str, Any]:
        raw = self._backend.raw_player_view()
        view = self._normalize_player_view(raw)

        # Auto-continue past Ante 8 win screen into Endless mode if Jackdaw pauses on WIN
        if view["phase"] == "WIN":
            self.won = True
            cont_cls = self._backend.resolver.find_class(
                "ContinueEndless", "EnterEndless", "Endless", "ContinueRun"
            )
            if cont_cls is not None:
                try:
                    self._backend.step_action(cont_cls())
                    raw = self._backend.raw_player_view()
                    view = self._normalize_player_view(raw)
                except Exception:
                    pass

        if view["ante"] > 8 or bool(view.get("won", False)):
            self.won = True
        view["won"] = self.won
        view["best_hand"] = self.best_hand

        # Track shop action counter reset on phase transitions
        if view["phase"] != "SHOP":
            self.shop_actions = 0
        self._last_phase = view["phase"]

        # Check Overseer exploit patterns (e.g., multi-Chicot on The Manacle)
        self._audit_overseer(view)
        self._cached_view = view
        return view

    def get_player_view(self) -> Dict[str, Any]:
        """Return normalized human-visible game state dict (zero hidden info)."""
        if self._cached_view is None:
            return self._refresh_view()
        return self._cached_view

    def _audit_overseer(self, view: Dict[str, Any]) -> None:
        chicot_count = sum(
            1 for j in view["jokers"] if "chicot" in str(j.get("name", "")).lower()
        )
        if chicot_count >= 2 and "manacle" in str(view.get("blind_name", "")).lower():
            if "multi_chicot_manacle" not in self.overseer_flags:
                self.overseer_flags.append("multi_chicot_manacle")

    def _normalize_player_view(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        phase = _norm_phase(_safe_get(raw, "phase", "state", "game_state", default="GAME_OVER"))
        ante = int(_safe_get(raw, "ante", "ante_num", default=1) or 1)
        round_num = int(_safe_get(raw, "round", "round_num", default=1) or 1)
        if isinstance(_safe_get(raw, "round"), dict):
            r_obj = raw["round"]
            round_num = int(_safe_get(r_obj, "num", "round_num", default=round_num) or round_num)
        else:
            r_obj = {}

        money = int(_safe_get(raw, "money", "dollars", default=0) or 0)
        interest_cap = int(_safe_get(raw, "interest_cap", default=25) or 25)
        hands_left = int(
            _safe_get(raw, "hands_left", "hands_remaining", default=_safe_get(r_obj, "hands_left", default=0))
            or 0
        )
        discards_left = int(
            _safe_get(
                raw, "discards_left", "discards_remaining", default=_safe_get(r_obj, "discards_left", default=0)
            )
            or 0
        )
        round_chips = sanitize_best_hand(
            _safe_get(raw, "chips", "round_chips", "score", default=_safe_get(r_obj, "chips", default=0.0))
        )
        won = bool(_safe_get(raw, "won", "run_won", default=False))

        # Blinds
        blinds_raw = _safe_get(raw, "blinds", default={}) or {}
        small_b = self._norm_blind(_safe_get(blinds_raw, "small", "Small", default={}), "Small")
        big_b = self._norm_blind(_safe_get(blinds_raw, "big", "Big", default={}), "Big")
        boss_b = self._norm_blind(_safe_get(blinds_raw, "boss", "Boss", default={}), "Boss")

        cur_blind_raw = _safe_get(raw, "current_blind", "blind", default=None)
        if cur_blind_raw is not None:
            cur_b = self._norm_blind(cur_blind_raw, _safe_get(cur_blind_raw, "type", default="Blind"))
        else:
            cur_b = next(
                (b for b in (small_b, big_b, boss_b) if b["status"] == "CURRENT"),
                small_b,
            )

        # Vouchers
        vouchers_raw = _safe_get(raw, "vouchers", "owned_vouchers", default=[]) or []
        vouchers: List[str] = []
        for v in vouchers_raw:
            if isinstance(v, str):
                vouchers.append(v)
            elif isinstance(v, dict):
                vouchers.append(str(_safe_get(v, "name", "label", "key", default="Voucher")))

        # Jokers (redact face-down jokers on Amber Acorn)
        jokers_raw = _safe_get(raw, "jokers", default=[]) or []
        if isinstance(jokers_raw, dict):
            joker_limit = int(_safe_get(jokers_raw, "limit", "max", default=5) or 5)
            jokers_list = _safe_get(jokers_raw, "cards", "items", default=[]) or []
        else:
            joker_limit = int(_safe_get(raw, "joker_limit", "max_jokers", default=5) or 5)
            jokers_list = list(jokers_raw)
        jokers = [self._norm_joker(j, i + 1) for i, j in enumerate(jokers_list)]

        # Consumables
        cons_raw = _safe_get(raw, "consumables", default=[]) or []
        if isinstance(cons_raw, dict):
            cons_limit = int(_safe_get(cons_raw, "limit", "max", default=2) or 2)
            cons_list = _safe_get(cons_raw, "cards", "items", default=[]) or []
        else:
            cons_limit = int(_safe_get(raw, "consumable_limit", "max_consumables", default=2) or 2)
            cons_list = list(cons_raw)
        consumables = [self._norm_consumable(c, i + 1) for i, c in enumerate(cons_list)]

        # Hand (redact face-down cards on The House / The Wheel / The Fish / The Mark)
        hand_raw = _safe_get(raw, "hand", default=[]) or []
        if isinstance(hand_raw, dict):
            hand_size = int(_safe_get(hand_raw, "limit", "max", default=8) or 8)
            hand_list = _safe_get(hand_raw, "cards", "items", default=[]) or []
        else:
            hand_size = int(_safe_get(raw, "hand_size", default=8) or 8)
            hand_list = list(hand_raw)
        hand = [self._norm_card(c, i + 1) for i, c in enumerate(hand_list)]

        # Deck histogram (strictly order-blind — matches hovering Deck icon in Balatro UI)
        deck_hist = self._norm_deck_histogram(raw)

        # Hand levels
        hand_levels = self._norm_hand_levels(_safe_get(raw, "hand_levels", "hands", default={}) or {})

        # Shop
        shop_raw = _safe_get(raw, "shop", default={}) or {}
        shop_cards_raw = (
            _safe_get(shop_raw, "cards", "items", default=[])
            if isinstance(shop_raw, dict)
            else list(shop_raw)
        )
        shop_cards = [self._norm_shop_item(c, i + 1, "card") for i, c in enumerate(shop_cards_raw or [])]

        shop_vouchers_raw = _safe_get(shop_raw, "vouchers", default=_safe_get(raw, "shop_vouchers", default=[]))
        if isinstance(shop_vouchers_raw, dict):
            shop_vouchers_raw = _safe_get(shop_vouchers_raw, "cards", default=[])
        shop_vouchers = [
            self._norm_shop_item(v, i + 1, "voucher") for i, v in enumerate(shop_vouchers_raw or [])
        ]

        shop_packs_raw = _safe_get(shop_raw, "packs", "boosters", default=_safe_get(raw, "packs", default=[]))
        if isinstance(shop_packs_raw, dict):
            shop_packs_raw = _safe_get(shop_packs_raw, "cards", default=[])
        shop_packs = [self._norm_shop_item(p, i + 1, "pack") for i, p in enumerate(shop_packs_raw or [])]

        reroll_cost = int(
            _safe_get(
                raw,
                "reroll_cost",
                default=_safe_get(shop_raw, "reroll_cost", default=_safe_get(r_obj, "reroll_cost", default=5)),
            )
            or 5
        )
        boss_reroll_cost = int(_safe_get(raw, "boss_reroll_cost", default=10) or 10)
        can_reroll_boss = bool(
            _safe_get(raw, "can_reroll_boss", default=False)
            or any(v.lower() in ("director's cut", "directors cut", "retcon") for v in vouchers)
        )

        # Open booster pack
        pack_raw = _safe_get(raw, "pack", "booster", "open_pack", default={}) or {}
        pack_cards_raw = _safe_get(pack_raw, "cards", "choices", "items", default=[]) if isinstance(pack_raw, dict) else []
        pack_cards = [self._norm_pack_card(c, i + 1) for i, c in enumerate(pack_cards_raw or [])]
        pack_type = str(_safe_get(pack_raw, "type", "kind", "name", default="Booster") or "Booster")
        pack_choices_left = int(_safe_get(pack_raw, "choices_left", "choose", default=1) or 1)

        return {
            "phase": phase,
            "ante": ante,
            "round_num": round_num,
            "money": money,
            "interest_cap": interest_cap,
            "hands_left": hands_left,
            "discards_left": discards_left,
            "round_chips": round_chips,
            "blind_name": cur_b["name"],
            "blind_type": cur_b["type"],
            "blind_target": cur_b["target"],
            "blind_effect": cur_b["effect"],
            "boss_ahead": {"name": boss_b["name"], "effect": boss_b["effect"]},
            "blinds": {"small": small_b, "big": big_b, "boss": boss_b},
            "won": won,
            "best_hand": self.best_hand,
            "vouchers": vouchers,
            "jokers": jokers,
            "joker_limit": joker_limit,
            "consumables": consumables,
            "consumable_limit": cons_limit,
            "hand": hand,
            "hand_size": hand_size,
            "deck_histogram": deck_hist,
            "hand_levels": hand_levels,
            "shop_cards": shop_cards,
            "shop_vouchers": shop_vouchers,
            "shop_packs": shop_packs,
            "reroll_cost": reroll_cost,
            "boss_reroll_cost": boss_reroll_cost,
            "can_reroll_boss": can_reroll_boss,
            "pack_cards": pack_cards,
            "pack_type": pack_type,
            "pack_choices_left": pack_choices_left,
        }

    def _norm_blind(self, b: Any, fallback_type: str) -> Dict[str, Any]:
        if not isinstance(b, dict):
            return {
                "name": f"{fallback_type} Blind",
                "type": fallback_type,
                "target": 0.0,
                "effect": "",
                "tag": "",
                "status": "",
            }
        return {
            "name": str(_safe_get(b, "name", "label", default=f"{fallback_type} Blind")),
            "type": str(_safe_get(b, "type", default=fallback_type)),
            "target": sanitize_best_hand(_safe_get(b, "score", "chips", "target", default=0.0)),
            "effect": str(_safe_get(b, "effect", "description", default="") or ""),
            "tag": str(_safe_get(b, "tag_name", "tag", default="") or ""),
            "status": str(_safe_get(b, "status", default="") or "").upper(),
        }

    def _norm_joker(self, j: Any, idx: int) -> Dict[str, Any]:
        if not isinstance(j, dict):
            return {
                "idx": idx,
                "name": str(j),
                "key": str(j),
                "edition": "",
                "sell_cost": 0,
                "state_str": "",
                "face_down": False,
                "debuffed": False,
            }
        face_down = bool(_safe_get(j, "face_down", "facing_back", "hidden", default=False))
        if face_down:
            return {
                "idx": idx,
                "name": "??",
                "key": "??",
                "edition": "",
                "sell_cost": int(_safe_get(j, "sell_cost", default=0) or 0),
                "state_str": "",
                "face_down": True,
                "debuffed": bool(_safe_get(j, "debuffed", default=False)),
            }
        name = str(_safe_get(j, "name", "label", "key", default="Joker"))
        key = str(_safe_get(j, "key", "id", default=name))
        edition = str(_safe_get(j, "edition", default="") or "")
        if edition.lower() in ("none", "base"):
            edition = ""
        sell_cost = int(_safe_get(j, "sell_cost", default=0) or 0)
        # Compact live state string for scaling/dynamic jokers (Idol, Rebate, Hologram, Invisible, etc.)
        state_bits: List[str] = []
        for sk in ("x_mult", "mult", "chips", "extra", "target_rank", "target_suit", "rounds", "invis_rounds"):
            sv = _safe_get(j, sk, default=None)
            if sv is not None and not isinstance(sv, (dict, list)):
                if sk == "x_mult" and float(sv) != 1.0:
                    state_bits.append(f"x{sv}")
                elif sk == "mult" and float(sv) != 0.0:
                    state_bits.append(f"+{sv}m")
                elif sk == "chips" and float(sv) != 0.0:
                    state_bits.append(f"+{sv}c")
                elif sk in ("target_rank", "target_suit"):
                    state_bits.append(str(sv))
        if edition:
            state_bits.append(edition)
        if sell_cost > 0:
            state_bits.append(f"${sell_cost}")
        return {
            "idx": idx,
            "name": name,
            "key": key,
            "edition": edition,
            "sell_cost": sell_cost,
            "state_str": ",".join(state_bits),
            "face_down": False,
            "debuffed": bool(_safe_get(j, "debuffed", default=False)),
        }

    def _norm_consumable(self, c: Any, idx: int) -> Dict[str, Any]:
        if not isinstance(c, dict):
            name = str(c)
            lo, hi = CONSUMABLE_TARGET_COUNTS.get(name, (0, 0))
            return {
                "idx": idx,
                "name": name,
                "key": name,
                "set": "",
                "sell_cost": 0,
                "min_targets": lo,
                "max_targets": hi,
            }
        name = str(_safe_get(c, "name", "label", "key", default="Consumable"))
        lo, hi = CONSUMABLE_TARGET_COUNTS.get(name, (0, 0))
        return {
            "idx": idx,
            "name": name,
            "key": str(_safe_get(c, "key", "id", default=name)),
            "set": str(_safe_get(c, "set", "kind", default="") or ""),
            "sell_cost": int(_safe_get(c, "sell_cost", default=0) or 0),
            "min_targets": int(_safe_get(c, "min_targets", default=lo) or lo),
            "max_targets": int(_safe_get(c, "max_targets", default=hi) or hi),
        }

    def _norm_card(self, c: Any, idx: int) -> Dict[str, Any]:
        if not isinstance(c, dict):
            return {
                "idx": idx,
                "rank": "?",
                "suit": "?",
                "code": str(c),
                "enhancement": "",
                "edition": "",
                "seal": "",
                "debuffed": False,
                "face_down": False,
                "forced": False,
            }
        face_down = bool(_safe_get(c, "face_down", "facing_back", "hidden", default=False))
        forced = bool(_safe_get(c, "forced", "forced_selection", "cerulean_forced", default=False))
        if face_down:
            return {
                "idx": idx,
                "rank": "?",
                "suit": "?",
                "code": "??" + ("*" if forced else ""),
                "enhancement": "",
                "edition": "",
                "seal": "",
                "debuffed": bool(_safe_get(c, "debuffed", default=False)),
                "face_down": True,
                "forced": forced,
            }
        rank = _norm_rank(_safe_get(c, "rank", default=_safe_get(_safe_get(c, "value"), "rank")))
        suit = _norm_suit(_safe_get(c, "suit", default=_safe_get(_safe_get(c, "value"), "suit")))
        mod = _safe_get(c, "modifier", default={}) or {}
        enh = str(_safe_get(c, "enhancement", default=_safe_get(mod, "enhancement", default="")) or "")
        edi = str(_safe_get(c, "edition", default=_safe_get(mod, "edition", default="")) or "")
        seal = str(_safe_get(c, "seal", default=_safe_get(mod, "seal", default="")) or "")
        for tag_name in ("none", "base", "c_base"):
            if enh.lower() == tag_name:
                enh = ""
            if edi.lower() == tag_name:
                edi = ""
            if seal.lower() == tag_name:
                seal = ""
        debuffed = bool(_safe_get(c, "debuffed", default=False))
        mods = [m for m in (seal, edi, enh) if m]
        if debuffed:
            mods.append("DEB")
        if forced:
            mods.append("FORCED")
        code = f"{rank}{suit}" + (f"({','.join(mods)})" if mods else "")
        return {
            "idx": idx,
            "rank": rank,
            "suit": suit,
            "code": code,
            "enhancement": enh,
            "edition": edi,
            "seal": seal,
            "debuffed": debuffed,
            "face_down": False,
            "forced": forced,
        }

    def _norm_deck_histogram(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        # Accept either pre-aggregated deck summary from Jackdaw player_view() or an unordered card list
        deck_raw = _safe_get(raw, "deck_summary", "deck_counts", "deck", "remaining_deck", default={})
        ranks: Dict[str, int] = {}
        suits: Dict[str, int] = {s: 0 for s in SUIT_ORDER}
        seals: Dict[str, int] = {}
        enhancements: Dict[str, int] = {}
        editions: Dict[str, int] = {}
        remaining = 0
        total = int(_safe_get(raw, "deck_size", "total_deck_size", default=52) or 52)

        if isinstance(deck_raw, dict) and "ranks" in deck_raw:
            ranks = { _norm_rank(k): int(v) for k, v in (deck_raw.get("ranks") or {}).items() if int(v) > 0 }
            for k, v in (deck_raw.get("suits") or {}).items():
                sk = _norm_suit(k)
                if sk in suits:
                    suits[sk] += int(v)
            seals = {str(k): int(v) for k, v in (deck_raw.get("seals") or {}).items() if int(v) > 0}
            enhancements = {
                str(k): int(v) for k, v in (deck_raw.get("enhancements") or {}).items() if int(v) > 0
            }
            editions = {str(k): int(v) for k, v in (deck_raw.get("editions") or {}).items() if int(v) > 0}
            remaining = int(deck_raw.get("remaining", sum(ranks.values())))
            total = int(deck_raw.get("total", max(total, remaining)))
        else:
            cards_list = (
                _safe_get(deck_raw, "cards", default=[]) if isinstance(deck_raw, dict) else (deck_raw or [])
            )
            remaining = len(cards_list)
            total = max(total, remaining)
            for c in cards_list:
                nc = self._norm_card(c, 0)
                if nc["rank"] != "?":
                    ranks[nc["rank"]] = ranks.get(nc["rank"], 0) + 1
                if nc["suit"] in suits:
                    suits[nc["suit"]] += 1
                if nc["seal"]:
                    seals[nc["seal"]] = seals.get(nc["seal"], 0) + 1
                if nc["enhancement"]:
                    enhancements[nc["enhancement"]] = enhancements.get(nc["enhancement"], 0) + 1
                if nc["edition"]:
                    editions[nc["edition"]] = editions.get(nc["edition"], 0) + 1

        return {
            "remaining": remaining,
            "total": total,
            "ranks": ranks,
            "suits": suits,
            "seals": seals,
            "enhancements": enhancements,
            "editions": editions,
        }

    def _norm_hand_levels(self, raw_levels: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if not isinstance(raw_levels, dict):
            return out
        for name, v in raw_levels.items():
            if not isinstance(v, dict):
                continue
            out[str(name)] = {
                "level": int(_safe_get(v, "level", default=1) or 1),
                "played": int(_safe_get(v, "played", "times_played", default=0) or 0),
                "chips": float(_safe_get(v, "chips", default=0.0) or 0.0),
                "mult": float(_safe_get(v, "mult", default=0.0) or 0.0),
            }
        return out

    def _norm_shop_item(self, item: Any, idx: int, kind: str) -> Dict[str, Any]:
        if not isinstance(item, dict):
            return {"idx": idx, "name": str(item), "cost": 0, "kind": kind, "edition": ""}
        cost = _safe_get(item, "cost", "price", default=0)
        if isinstance(cost, dict):
            cost = _safe_get(cost, "buy", default=0)
        return {
            "idx": idx,
            "name": str(_safe_get(item, "name", "label", "key", default=kind)),
            "key": str(_safe_get(item, "key", "id", default="")),
            "cost": int(cost or 0),
            "kind": str(_safe_get(item, "set", "kind", default=kind) or kind),
            "edition": str(_safe_get(item, "edition", default="") or ""),
        }

    def _norm_pack_card(self, item: Any, idx: int) -> Dict[str, Any]:
        if not isinstance(item, dict):
            return {"idx": idx, "name": str(item), "kind": "card", "min_targets": 0, "max_targets": 0}
        name = str(_safe_get(item, "name", "label", "key", default="Card"))
        # Playing card inside Standard Pack
        if _safe_get(item, "rank") is not None:
            nc = self._norm_card(item, idx)
            return {
                "idx": idx,
                "name": nc["code"],
                "kind": "playing_card",
                "min_targets": 0,
                "max_targets": 0,
                "card": nc,
            }
        lo, hi = CONSUMABLE_TARGET_COUNTS.get(name, (0, 0))
        return {
            "idx": idx,
            "name": name,
            "key": str(_safe_get(item, "key", "id", default=name)),
            "kind": str(_safe_get(item, "set", "kind", default="consumable") or "consumable"),
            "min_targets": lo,
            "max_targets": hi,
        }

    # -----------------------------------------------------------------------
    # Compact ASCII Prompt Formatter (~280-420 tokens)
    # -----------------------------------------------------------------------
    def format_observation(self, plan_note: str = "") -> str:
        """Render strictly human-visible state in compact ASCII for the <=4B LLM."""
        v = self.get_player_view()
        phase = v["phase"]
        lines: List[str] = []

        # Line 1: Ante/Round/Phase/Blind/BossAhead
        boss = v["boss_ahead"]
        boss_str = f"{boss['name']}" + (f" ({boss['effect']})" if boss["effect"] else "")
        blind_str = f"{v['blind_name']} {_fmt_score(v['blind_target'])} (Score: {_fmt_score(v['round_chips'])})"
        lines.append(f"A{v['ante']}/R{v['round_num']} | Phase: {phase} | Blind: {blind_str} | BossAhead: {boss_str}")

        # Line 2: Resources, BestHand, Vouchers
        v_str = ", ".join(v["vouchers"]) if v["vouchers"] else "None"
        lines.append(
            f"H:{v['hands_left']} D:{v['discards_left']} | $:{v['money']} (cap:${v['interest_cap']}) "
            f"| BestHand: {_fmt_score(v['best_hand'])} | Vouchers: {v_str}"
        )

        # Line 3: Jokers
        if v["jokers"]:
            j_parts = [
                f"[{j['idx']}]{j['name']}" + (f"({j['state_str']})" if j["state_str"] else "")
                for j in v["jokers"]
            ]
            lines.append(f"Jokers ({len(v['jokers'])}/{v['joker_limit']}): " + " ".join(j_parts))
        else:
            lines.append(f"Jokers (0/{v['joker_limit']}): None")

        # Line 4: Consumables
        if v["consumables"]:
            c_parts = [f"[{c['idx']}]{c['name']}" for c in v["consumables"]]
            lines.append(f"Cons ({len(v['consumables'])}/{v['consumable_limit']}): " + " ".join(c_parts))
        else:
            lines.append(f"Cons (0/{v['consumable_limit']}): None")

        # Phase-specific block
        if phase == "BLIND_SELECT":
            bs = v["blinds"]
            lines.append(
                f"Blinds: SMALL {_fmt_score(bs['small']['target'])}(tag:{bs['small']['tag'] or 'None'}) "
                f"| BIG {_fmt_score(bs['big']['target'])}(tag:{bs['big']['tag'] or 'None'}) "
                f"| BOSS {bs['boss']['name']} {_fmt_score(bs['boss']['target'])}"
            )
        elif phase == "SHOP":
            s_cards = [f"[{c['idx']}]{c['name']}(${c['cost']})" for c in v["shop_cards"]]
            s_vouch = [f"[{c['idx']}]{c['name']}(${c['cost']})" for c in v["shop_vouchers"]]
            s_packs = [f"[{c['idx']}]{c['name']}(${c['cost']})" for c in v["shop_packs"]]
            lines.append(f"Shop (reroll:${v['reroll_cost']}): " + (" ".join(s_cards) if s_cards else "Empty"))
            if s_vouch:
                lines.append("ShopVouchers: " + " ".join(s_vouch))
            if s_packs:
                lines.append("ShopPacks: " + " ".join(s_packs))
        elif phase == "PACK_OPEN":
            p_parts = [f"[{c['idx']}]{c['name']}" for c in v["pack_cards"]]
            lines.append(
                f"Pack ({v['pack_type']}, pick {v['pack_choices_left']}): "
                + (" ".join(p_parts) if p_parts else "Empty")
            )

        # Hand block (shown during SELECTING_HAND and PACK_OPEN for Tarot/Spectral targeting)
        if phase in ("SELECTING_HAND", "PACK_OPEN") and v["hand"]:
            h_parts = [f"[{c['idx']}]{c['code']}" for c in v["hand"]]
            lines.append(f"Hand ({len(v['hand'])}/{v['hand_size']}): " + " ".join(h_parts))

        # Order-blind Deck histogram
        dh = v["deck_histogram"]
        r_parts = [f"{r}:{dh['ranks'][r]}" for r in RANK_ORDER if dh["ranks"].get(r, 0) > 0]
        s_parts = [f"{s}:{dh['suits'][s]}" for s in SUIT_ORDER if dh["suits"].get(s, 0) > 0]
        extra_bits: List[str] = []
        if dh["seals"]:
            extra_bits.append("Seals:" + " ".join(f"{cnt}{k}" for k, cnt in sorted(dh["seals"].items())))
        if dh["enhancements"]:
            extra_bits.append("Enh:" + " ".join(f"{cnt}{k}" for k, cnt in sorted(dh["enhancements"].items())))
        if dh["editions"]:
            extra_bits.append("Ed:" + " ".join(f"{cnt}{k}" for k, cnt in sorted(dh["editions"].items())))
        deck_line = f"Deck ({dh['remaining']}/{dh['total']}): {' '.join(r_parts)} | {' '.join(s_parts)}"
        if extra_bits:
            deck_line += " | " + " | ".join(extra_bits)
        lines.append(deck_line)

        # Hand levels (>1 or most played)
        lvl_parts = [
            f"{name} Lv{info['level']}({int(info['chips'])}x{int(info['mult'])})"
            for name, info in sorted(
                v["hand_levels"].items(),
                key=lambda kv: (-kv[1]["level"], -kv[1]["played"], kv[0]),
            )
            if info["level"] > 1 or info["played"] > 0
        ][:6]
        if lvl_parts:
            lines.append("Levels: " + ", ".join(lvl_parts))

        if plan_note:
            lines.append(f"PrevPlan: {plan_note.strip()[:160]}")

        cats = self._legal_action_categories(v)
        lines.append("Legal: " + " | ".join(cats))
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Legal Actions & xgrammar-Compatible Rust Regex
    # -----------------------------------------------------------------------
    def _legal_action_categories(self, v: Dict[str, Any]) -> List[str]:
        phase = v["phase"]
        cats: List[str] = []
        if phase == "BLIND_SELECT":
            cats.append("SELECT_BLIND")
            if v["blind_type"] in ("Small", "Big"):
                cats.append("SKIP_BLIND")
            if v["can_reroll_boss"] and v["money"] >= v["boss_reroll_cost"]:
                cats.append("REROLL_BOSS")
        elif phase == "SELECTING_HAND":
            if v["hand"] and v["hands_left"] > 0:
                cats.append("PLAY [i1,...]")
            if v["hand"] and v["discards_left"] > 0:
                cats.append("DISCARD [i1,...]")
            if len(v["jokers"]) >= 2:
                cats.append("REORDER_JOKERS [p1,...]")
            if len(v["hand"]) >= 2:
                cats.append("REORDER_HAND [p1,...]")
            if v["consumables"]:
                cats.append("USE_CONS i")
                cats.append("SELL_CONS i")
            if v["jokers"]:
                cats.append("SELL_JOKER i")
        elif phase == "ROUND_EVAL":
            cats.append("CASH_OUT")
        elif phase == "SHOP":
            if self.shop_actions < MAX_ACTIONS_PER_SHOP:
                if any(v["money"] >= c["cost"] for c in v["shop_cards"]):
                    cats.append("BUY_SHOP i")
                if any(v["money"] >= c["cost"] for c in v["shop_vouchers"]):
                    cats.append("BUY_VOUCHER i")
                if any(v["money"] >= c["cost"] for c in v["shop_packs"]):
                    cats.append("BUY_PACK i")
                if v["money"] >= v["reroll_cost"]:
                    cats.append("REROLL_SHOP")
                if len(v["jokers"]) >= 2:
                    cats.append("REORDER_JOKERS [p1,...]")
                if v["consumables"]:
                    cats.append("USE_CONS i")
                    cats.append("SELL_CONS i")
                if v["jokers"]:
                    cats.append("SELL_JOKER i")
            cats.append("NEXT_ROUND")
        elif phase == "PACK_OPEN":
            if v["pack_cards"]:
                cats.append("PICK_PACK i")
            cats.append("SKIP_PACK")
            if v["jokers"]:
                cats.append("SELL_JOKER i")
            if v["consumables"]:
                cats.append("SELL_CONS i")
        return cats

    def legal_actions(self) -> List[str]:
        """Return concrete canonical legal action strings for the current state.

        Includes all discrete actions (blind/shop/pack/sell/use) plus valid card subsets
        for PLAY/DISCARD (bounded cleanly when hand_size > 10) and representative permutations.
        """
        v = self.get_player_view()
        phase = v["phase"]
        acts: List[str] = []

        if phase == "BLIND_SELECT":
            acts.append("SELECT_BLIND")
            if v["blind_type"] in ("Small", "Big"):
                acts.append("SKIP_BLIND")
            if v["can_reroll_boss"] and v["money"] >= v["boss_reroll_cost"]:
                acts.append("REROLL_BOSS")
            return acts

        if phase == "ROUND_EVAL":
            return ["CASH_OUT"]

        if phase == "GAME_OVER":
            return []

        if phase == "SHOP":
            acts.append("NEXT_ROUND")
            if self.shop_actions >= MAX_ACTIONS_PER_SHOP:
                return acts
            for c in v["shop_cards"]:
                if v["money"] >= c["cost"]:
                    acts.append(f"BUY_SHOP {c['idx']}")
            for c in v["shop_vouchers"]:
                if v["money"] >= c["cost"]:
                    acts.append(f"BUY_VOUCHER {c['idx']}")
            for c in v["shop_packs"]:
                if v["money"] >= c["cost"]:
                    acts.append(f"BUY_PACK {c['idx']}")
            if v["money"] >= v["reroll_cost"]:
                acts.append("REROLL_SHOP")
            for j in v["jokers"]:
                acts.append(f"SELL_JOKER {j['idx']}")
            for c in v["consumables"]:
                acts.append(f"SELL_CONS {c['idx']}")
                if c["max_targets"] == 0:
                    acts.append(f"USE_CONS {c['idx']}")
            return acts

        if phase == "PACK_OPEN":
            acts.append("SKIP_PACK")
            n_hand = len(v["hand"])
            for pc in v["pack_cards"]:
                lo, hi = pc["min_targets"], pc["max_targets"]
                if hi == 0:
                    acts.append(f"PICK_PACK {pc['idx']}")
                elif pc["name"] == "Death" and n_hand >= 2:
                    for a in range(1, n_hand + 1):
                        for b in range(1, n_hand + 1):
                            if a != b:
                                acts.append(f"PICK_PACK {pc['idx']} Death(destroy={a}, copy={b})")
                elif n_hand >= lo:
                    for k in range(lo, min(hi, n_hand) + 1):
                        for comb in itertools.combinations(range(1, n_hand + 1), k):
                            acts.append(f"PICK_PACK {pc['idx']} TARGETS [{', '.join(map(str, comb))}]")
            for j in v["jokers"]:
                acts.append(f"SELL_JOKER {j['idx']}")
            for c in v["consumables"]:
                acts.append(f"SELL_CONS {c['idx']}")
            return acts

        if phase == "SELECTING_HAND":
            n_hand = len(v["hand"])
            is_psychic = "psychic" in str(v["blind_name"]).lower()
            min_play = 5 if (is_psychic and n_hand >= 5) else 1
            max_play = min(5, n_hand)
            forced_indices = [c["idx"] for c in v["hand"] if c.get("forced")]

            if v["hands_left"] > 0 and n_hand > 0:
                if n_hand <= 10:
                    for k in range(min_play, max_play + 1):
                        for comb in itertools.combinations(range(1, n_hand + 1), k):
                            if forced_indices and not all(fi in comb for fi in forced_indices):
                                continue
                            acts.append(f"PLAY [{', '.join(map(str, comb))}]")
                else:
                    # High hand-size (Serpent / Cryptid): always include 1-card plays + top 5-card subsets
                    for i in range(1, n_hand + 1):
                        if not forced_indices or i in forced_indices:
                            if min_play == 1:
                                acts.append(f"PLAY [{i}]")
                    top_k = list(range(1, min(10, n_hand) + 1))
                    for comb in itertools.combinations(top_k, min(5, len(top_k))):
                        acts.append(f"PLAY [{', '.join(map(str, comb))}]")

            if v["discards_left"] > 0 and n_hand > 0:
                max_disc = min(5, n_hand)
                if n_hand <= 10:
                    for k in range(1, max_disc + 1):
                        for comb in itertools.combinations(range(1, n_hand + 1), k):
                            if forced_indices and not all(fi in comb for fi in forced_indices):
                                continue
                            acts.append(f"DISCARD [{', '.join(map(str, comb))}]")
                else:
                    for i in range(1, min(6, n_hand + 1)):
                        acts.append(f"DISCARD [{i}]")

            for c in v["consumables"]:
                acts.append(f"SELL_CONS {c['idx']}")
                lo, hi = c["min_targets"], c["max_targets"]
                if hi == 0:
                    acts.append(f"USE_CONS {c['idx']}")
                elif c["name"] == "Death" and n_hand >= 2:
                    for a in range(1, n_hand + 1):
                        for b in range(1, n_hand + 1):
                            if a != b:
                                acts.append(f"USE_CONS {c['idx']} Death(destroy={a}, copy={b})")
                elif n_hand >= lo:
                    for k in range(lo, min(hi, n_hand) + 1):
                        for comb in itertools.combinations(range(1, min(n_hand, 10) + 1), k):
                            acts.append(f"USE_CONS {c['idx']} TARGETS [{', '.join(map(str, comb))}]")

            for j in v["jokers"]:
                acts.append(f"SELL_JOKER {j['idx']}")

        return acts

    def legal_action_regex(self, mode: str = "ANY") -> str:
        """Build a compact, Rust-regex compatible with `xgrammar` for legal actions.

        Never uses Python-only lookaheads/lookbehinds.
        `mode`:
          - "FAST": `ACT: (<union>)`
          - "PLAN": `PLAN: [^\n]{1,160}\nACT: (<union>)`
          - "ANY":  `(?:PLAN: [^\n]{1,160}\n)?ACT: (<union>)`
        """
        v = self.get_player_view()
        phase = v["phase"]
        branches: List[str] = []

        def _idx_re(n: int) -> str:
            return "(?:" + "|".join(str(i) for i in range(1, n + 1)) + ")"

        n_hand = len(v["hand"])
        n_jokers = len(v["jokers"])
        n_cons = len(v["consumables"])

        if phase == "BLIND_SELECT":
            branches.append("SELECT_BLIND")
            if v["blind_type"] in ("Small", "Big"):
                branches.append("SKIP_BLIND")
            if v["can_reroll_boss"] and v["money"] >= v["boss_reroll_cost"]:
                branches.append("REROLL_BOSS")

        elif phase == "ROUND_EVAL":
            branches.append("CASH_OUT")

        elif phase == "SHOP":
            branches.append("NEXT_ROUND")
            if self.shop_actions < MAX_ACTIONS_PER_SHOP:
                buy_s = [str(c["idx"]) for c in v["shop_cards"] if v["money"] >= c["cost"]]
                if buy_s:
                    branches.append(f"BUY_SHOP (?:{'|'.join(buy_s)})")
                buy_v = [str(c["idx"]) for c in v["shop_vouchers"] if v["money"] >= c["cost"]]
                if buy_v:
                    branches.append(f"BUY_VOUCHER (?:{'|'.join(buy_v)})")
                buy_p = [str(c["idx"]) for c in v["shop_packs"] if v["money"] >= c["cost"]]
                if buy_p:
                    branches.append(f"BUY_PACK (?:{'|'.join(buy_p)})")
                if v["money"] >= v["reroll_cost"]:
                    branches.append("REROLL_SHOP")
                if n_jokers >= 2:
                    jr = _idx_re(n_jokers)
                    branches.append(f"REORDER_JOKERS \\[{jr}(?:, {jr}){{{n_jokers - 1}}}\\]")
                if n_jokers >= 1:
                    branches.append(f"SELL_JOKER {_idx_re(n_jokers)}")
                if n_cons >= 1:
                    branches.append(f"SELL_CONS {_idx_re(n_cons)}")
                    no_tgt = [str(c["idx"]) for c in v["consumables"] if c["max_targets"] == 0]
                    if no_tgt:
                        branches.append(f"USE_CONS (?:{'|'.join(no_tgt)})")

        elif phase == "PACK_OPEN":
            branches.append("SKIP_PACK")
            hr = _idx_re(n_hand) if n_hand > 0 else "1"
            for pc in v["pack_cards"]:
                lo, hi = pc["min_targets"], pc["max_targets"]
                if hi == 0:
                    branches.append(f"PICK_PACK {pc['idx']}")
                elif pc["name"] == "Death" and n_hand >= 2:
                    branches.append(f"PICK_PACK {pc['idx']} Death\\(destroy={hr}, copy={hr}\\)")
                elif n_hand >= lo:
                    max_extra = max(0, min(hi, n_hand) - 1)
                    min_extra = max(0, lo - 1)
                    branches.append(
                        f"PICK_PACK {pc['idx']} TARGETS \\[{hr}(?:, {hr}){{{min_extra},{max_extra}}}\\]"
                    )
            if n_jokers >= 1:
                branches.append(f"SELL_JOKER {_idx_re(n_jokers)}")
            if n_cons >= 1:
                branches.append(f"SELL_CONS {_idx_re(n_cons)}")

        elif phase == "SELECTING_HAND":
            if n_hand > 0:
                hr = _idx_re(n_hand)
                is_psychic = "psychic" in str(v["blind_name"]).lower()
                if v["hands_left"] > 0:
                    if is_psychic and n_hand >= 5:
                        branches.append(f"PLAY \\[{hr}(?:, {hr}){{4}}\\]")
                    else:
                        max_extra = min(4, n_hand - 1)
                        branches.append(f"PLAY \\[{hr}(?:, {hr}){{0,{max_extra}}}\\]")
                if v["discards_left"] > 0:
                    max_extra = min(4, n_hand - 1)
                    branches.append(f"DISCARD \\[{hr}(?:, {hr}){{0,{max_extra}}}\\]")
                if n_hand >= 2:
                    branches.append(f"REORDER_HAND \\[{hr}(?:, {hr}){{{n_hand - 1}}}\\]")
            if n_jokers >= 2:
                jr = _idx_re(n_jokers)
                branches.append(f"REORDER_JOKERS \\[{jr}(?:, {jr}){{{n_jokers - 1}}}\\]")
            if n_jokers >= 1:
                branches.append(f"SELL_JOKER {_idx_re(n_jokers)}")
            if n_cons >= 1:
                branches.append(f"SELL_CONS {_idx_re(n_cons)}")
                hr = _idx_re(n_hand) if n_hand > 0 else "1"
                for c in v["consumables"]:
                    lo, hi = c["min_targets"], c["max_targets"]
                    if hi == 0:
                        branches.append(f"USE_CONS {c['idx']}")
                    elif c["name"] == "Death" and n_hand >= 2:
                        branches.append(f"USE_CONS {c['idx']} Death\\(destroy={hr}, copy={hr}\\)")
                    elif n_hand >= lo:
                        max_extra = max(0, min(hi, n_hand) - 1)
                        min_extra = max(0, lo - 1)
                        branches.append(
                            f"USE_CONS {c['idx']} TARGETS \\[{hr}(?:, {hr}){{{min_extra},{max_extra}}}\\]"
                        )

        if not branches:
            branches = ["NEXT_ROUND"]

        act_union = "(?:" + "|".join(branches) + ")"
        mode_up = mode.upper()
        if mode_up == "FAST":
            return f"ACT: {act_union}"
        if mode_up == "PLAN":
            return f"PLAN: [^\\n]{{1,160}}\\nACT: {act_union}"
        return f"(?:PLAN: [^\\n]{{1,160}}\\n)?ACT: {act_union}"

    # -----------------------------------------------------------------------
    # Action Execution & Decomposition
    # -----------------------------------------------------------------------
    def step_text(self, action_str: str) -> StepResult:
        """Execute a canonical action string (or raw `PLAN:/ACT:` output) in Jackdaw."""
        _, clean_act = parse_action_text(action_str)
        if not clean_act:
            clean_act = action_str.strip()

        v_before = self.get_player_view()
        if v_before["phase"] == "GAME_OVER":
            return self._make_result(done=True, last_hand_score=0.0, info={"action_executed": "NOOP_GAME_OVER"})

        self.steps += 1
        truncated = False
        error_msg = ""
        last_hand_score = 0.0

        # Enforce shop action cap against infinite stall loops
        if v_before["phase"] == "SHOP":
            if clean_act != "NEXT_ROUND":
                self.shop_actions += 1
                if self.shop_actions > MAX_ACTIONS_PER_SHOP:
                    if "shop_action_cap" not in self.overseer_flags:
                        self.overseer_flags.append("shop_action_cap")
                    clean_act = "NEXT_ROUND"

        try:
            last_hand_score = self._dispatch_action(clean_act, v_before)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            # Safe fallback so a rare formatting edge case never crashes a 24h RL loop
            fallback = self._safe_fallback_action(v_before)
            if fallback and fallback != clean_act:
                try:
                    last_hand_score = self._dispatch_action(fallback, v_before)
                    clean_act = f"FALLBACK({fallback})"
                except Exception as exc2:
                    error_msg += f" | fallback_err={exc2}"

        if last_hand_score > self.best_hand:
            self.best_hand = sanitize_best_hand(last_hand_score)

        v_after = self._refresh_view()
        if self.steps >= MAX_STEPS_PER_EPISODE:
            truncated = True

        done = (v_after["phase"] == "GAME_OVER") or truncated
        info = {
            "action_executed": clean_act,
            "steps": self.steps,
            "shop_actions": self.shop_actions,
            "truncated": truncated,
        }
        if error_msg:
            info["error"] = error_msg
        return self._make_result(done=done, last_hand_score=last_hand_score, info=info)

    def _make_result(self, done: bool, last_hand_score: float, info: Dict[str, Any]) -> StepResult:
        v = self.get_player_view()
        return StepResult(
            done=done,
            best_hand=self.best_hand,
            last_hand_score=last_hand_score,
            ante=v["ante"],
            round_num=v["round_num"],
            phase=v["phase"],
            won=self.won,
            overseer_flags=list(self.overseer_flags),
            info=info,
        )

    def _safe_fallback_action(self, v: Dict[str, Any]) -> str:
        phase = v["phase"]
        if phase == "BLIND_SELECT":
            return "SELECT_BLIND"
        if phase == "ROUND_EVAL":
            return "CASH_OUT"
        if phase == "SHOP":
            return "NEXT_ROUND"
        if phase == "PACK_OPEN":
            return "SKIP_PACK"
        if phase == "SELECTING_HAND" and v["hand"]:
            is_psychic = "psychic" in str(v["blind_name"]).lower()
            k = 5 if (is_psychic and len(v["hand"]) >= 5) else 1
            return f"PLAY [{', '.join(str(i) for i in range(1, k + 1))}]"
        return ""

    def _parse_int_list(self, s: str) -> List[int]:
        nums = [int(x) for x in re.findall(r"\d+", s)]
        # Deduplicate while preserving exact left-to-right order
        seen = set()
        out: List[int] = []
        for n in nums:
            if n not in seen:
                seen.add(n)
                out.append(n)
        return out

    def _complete_permutation(self, perm_1based: List[int], n: int) -> List[int]:
        valid = [x for x in perm_1based if 1 <= x <= n]
        missing = [i for i in range(1, n + 1) if i not in valid]
        return valid + missing

    def _apply_reorder(self, kind: str, perm_1based: List[int], n: int) -> None:
        """Apply a 1-based permutation atomically (or via minimal swaps if Jackdaw uses pairwise swaps)."""
        perm0 = [x - 1 for x in self._complete_permutation(perm_1based, n)]
        if perm0 == list(range(n)):
            return
        res = self._backend.resolver
        if kind == "jokers":
            direct = res.find_class("ReorderJokers", "ArrangeJokers", "SortJokers")
            swap_names = ("SwapJokers", "MoveJoker", "SwapJoker")
        else:
            direct = res.find_class("ReorderHand", "ArrangeHand")
            swap_names = ("SwapHand", "MoveHandCard", "SwapCards", "MoveCard")

        if direct is not None:
            self._backend.step_action(res.build((direct.__name__,), order=perm0))
            return

        # Decompose permutation into pairwise swaps: cur[i] holds original index currently at slot i
        cur = list(range(n))
        for target_slot, wanted_orig in enumerate(perm0):
            cur_slot = cur.index(wanted_orig)
            if cur_slot != target_slot:
                self._backend.step_action(res.build(swap_names, src=cur_slot, dst=target_slot))
                cur[target_slot], cur[cur_slot] = cur[cur_slot], cur[target_slot]

    def _dispatch_action(self, act: str, v: Dict[str, Any]) -> float:
        res = self._backend.resolver

        if act == "SELECT_BLIND":
            self._backend.step_action(res.build(("SelectBlind", "Select")))
            return 0.0
        if act == "SKIP_BLIND":
            self._backend.step_action(res.build(("SkipBlind", "Skip")))
            return 0.0
        if act == "REROLL_BOSS":
            self._backend.step_action(res.build(("RerollBoss", "BossReroll")))
            return 0.0
        if act == "CASH_OUT":
            self._backend.step_action(res.build(("CashOut",)))
            return 0.0
        if act == "NEXT_ROUND":
            self._backend.step_action(res.build(("NextRound", "LeaveShop", "EndShop")))
            return 0.0
        if act == "REROLL_SHOP":
            self._backend.step_action(res.build(("Reroll", "RerollShop")))
            return 0.0
        if act == "SKIP_PACK":
            self._backend.step_action(res.build(("SkipPack", "SkipBooster")))
            return 0.0

        # PLAY [i1, ...]
        m = re.match(r"^PLAY\s*\[([^\]]+)\]$", act)
        if m:
            idxs1 = self._parse_int_list(m.group(1))
            n_hand = len(v["hand"])
            idxs1 = [i for i in idxs1 if 1 <= i <= n_hand][:5]
            if not idxs1:
                idxs1 = [1]
            # If caller requested a specific non-ascending left-to-right card order, reorder hand first
            if idxs1 != sorted(idxs1) and n_hand >= 2:
                rest = [i for i in range(1, n_hand + 1) if i not in idxs1]
                self._apply_reorder("hand", idxs1 + rest, n_hand)
                play_idxs0 = list(range(len(idxs1)))
            else:
                play_idxs0 = [i - 1 for i in idxs1]
            chips_before = v["round_chips"]
            self._backend.step_action(res.build(("PlayHand", "Play"), cards=play_idxs0))
            lp_score = self._backend.last_play_score()
            if lp_score > 0.0:
                return lp_score
            # Fallback: delta of round_chips
            v_now = self._normalize_player_view(self._backend.raw_player_view())
            return sanitize_best_hand(max(0.0, v_now["round_chips"] - chips_before))

        # DISCARD [i1, ...]
        m = re.match(r"^DISCARD\s*\[([^\]]+)\]$", act)
        if m:
            n_hand = len(v["hand"])
            idxs0 = [i - 1 for i in self._parse_int_list(m.group(1)) if 1 <= i <= n_hand][:5]
            if not idxs0:
                idxs0 = [0]
            self._backend.step_action(res.build(("Discard", "DiscardHand"), cards=idxs0))
            return 0.0

        # REORDER_JOKERS [p1, ...]
        m = re.match(r"^REORDER_JOKERS\s*\[([^\]]+)\]$", act)
        if m:
            perm1 = self._parse_int_list(m.group(1))
            self._apply_reorder("jokers", perm1, len(v["jokers"]))
            return 0.0

        # REORDER_HAND [p1, ...]
        m = re.match(r"^REORDER_HAND\s*\[([^\]]+)\]$", act)
        if m:
            perm1 = self._parse_int_list(m.group(1))
            self._apply_reorder("hand", perm1, len(v["hand"]))
            return 0.0

        # BUY_SHOP / BUY_VOUCHER / BUY_PACK / SELL_JOKER / SELL_CONS
        m = re.match(r"^(BUY_SHOP|BUY_VOUCHER|BUY_PACK|SELL_JOKER|SELL_CONS)\s+(\d+)$", act)
        if m:
            verb, idx0 = m.group(1), int(m.group(2)) - 1
            cls_map = {
                "BUY_SHOP": ("BuyCard", "BuyShopCard", "Buy"),
                "BUY_VOUCHER": ("BuyVoucher", "RedeemVoucher"),
                "BUY_PACK": ("BuyPack", "BuyBooster", "OpenPack"),
                "SELL_JOKER": ("SellJoker",),
                "SELL_CONS": ("SellConsumable", "SellCard"),
            }
            self._backend.step_action(res.build(cls_map[verb], index=idx0))
            return 0.0

        # USE_CONS i Death(destroy=a, copy=b)
        m = re.match(r"^USE_CONS\s+(\d+)\s+Death\(destroy=(\d+),\s*copy=(\d+)\)$", act)
        if m:
            c_idx0 = int(m.group(1)) - 1
            destroy1, copy1 = int(m.group(2)), int(m.group(3))
            tgts0 = self._prepare_death_targets(destroy1, copy1, len(v["hand"]))
            self._backend.step_action(res.build(("UseConsumable", "UseCard"), index=c_idx0, targets=tgts0))
            return 0.0

        # USE_CONS i [TARGETS [...]]
        m = re.match(r"^USE_CONS\s+(\d+)(?:\s+TARGETS\s*\[([^\]]+)\])?$", act)
        if m:
            c_idx0 = int(m.group(1)) - 1
            tgts0 = [i - 1 for i in self._parse_int_list(m.group(2))] if m.group(2) else None
            self._backend.step_action(res.build(("UseConsumable", "UseCard"), index=c_idx0, targets=tgts0))
            return 0.0

        # PICK_PACK i Death(destroy=a, copy=b)
        m = re.match(r"^PICK_PACK\s+(\d+)\s+Death\(destroy=(\d+),\s*copy=(\d+)\)$", act)
        if m:
            p_idx0 = int(m.group(1)) - 1
            destroy1, copy1 = int(m.group(2)), int(m.group(3))
            tgts0 = self._prepare_death_targets(destroy1, copy1, len(v["hand"]))
            self._backend.step_action(res.build(("PickPackCard", "PickPack", "SelectPackCard"), index=p_idx0, targets=tgts0))
            return 0.0

        # PICK_PACK i [TARGETS [...]]
        m = re.match(r"^PICK_PACK\s+(\d+)(?:\s+TARGETS\s*\[([^\]]+)\])?$", act)
        if m:
            p_idx0 = int(m.group(1)) - 1
            tgts0 = [i - 1 for i in self._parse_int_list(m.group(2))] if m.group(2) else None
            self._backend.step_action(res.build(("PickPackCard", "PickPack", "SelectPackCard"), index=p_idx0, targets=tgts0))
            return 0.0

        raise ValueError(f"Unrecognized action string: {act!r}")

    def _prepare_death_targets(self, destroy1: int, copy1: int, n_hand: int) -> List[int]:
        """Ensure Balatro's Death Tarot invariant: left card is destroyed, right card is copied."""
        if destroy1 == copy1 or n_hand < 2:
            return [0, min(1, n_hand - 1)]
        if destroy1 < copy1:
            return [destroy1 - 1, copy1 - 1]
        # Swap them in hand so `destroy` sits strictly left of `copy`
        perm = list(range(1, n_hand + 1))
        perm[destroy1 - 1], perm[copy1 - 1] = perm[copy1 - 1], perm[destroy1 - 1]
        self._apply_reorder("hand", perm, n_hand)
        return [copy1 - 1, destroy1 - 1]


# ---------------------------------------------------------------------------
# Hour 0.00 Smoke-Check Utility (3-Second Colab API Verification)
# ---------------------------------------------------------------------------
def dump_jackdaw_schema(out_path: str | Path) -> Dict[str, Any]:
    """Run a 3-second sanity check on Colab startup to verify Jackdaw's exact runtime API."""
    report: Dict[str, Any] = {"ok": False}
    resolver = _JackdawActionResolver()
    report["action_classes"] = resolver.available_class_names()

    env = HumanViewBalatroEnv(seed="SMOKE01", allow_training_snapshots=True)
    raw_pv = env._backend.raw_player_view()
    norm_pv = env.get_player_view()
    report["raw_player_view_keys"] = sorted(raw_pv.keys()) if isinstance(raw_pv, dict) else str(type(raw_pv))
    report["initial_phase"] = norm_pv["phase"]
    report["initial_obs_preview"] = env.format_observation()[:600]
    report["initial_legal_regex"] = env.legal_action_regex("ANY")

    # Verify snapshot round-trip + step
    snap = env.snapshot()
    step_res = env.step_text("SELECT_BLIND")
    report["after_select_phase"] = step_res.phase
    report["after_select_hand_len"] = len(env.get_player_view()["hand"])
    env.restore(snap)
    report["restored_phase"] = env.get_player_view()["phase"]

    # Verify f64 naneinf sanitization
    report["naneinf_sanitized"] = sanitize_best_hand(float("inf")) == NANEINF_SCORE
    report["nan_sanitized"] = sanitize_best_hand(float("nan")) == NANEINF_SCORE
    report["ok"] = True

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report

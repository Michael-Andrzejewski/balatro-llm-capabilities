"""Focused Balatro Training Gyms (Ambition v10):
100% native Rust `jackdaw` environments sharing the EXACT observation space (614d obs + 18d deck_feats)
and action space (packed int32 actions incl. SwapBuyJoker) as real Balatro, collapsing the 200-step
credit-assignment horizon for Joker Synergies & Tarot/Spectral Deck-Fixing:

  - Mode A1 (`joker_1b`): 60 random Jokers (15 waves x 4 via free rerolls) -> 1 high-ceiling Blind -> log10(best_hand)
  - Mode A2 (`joker_2b`): 30 Jokers -> Blind 1 (must clear or reward=0!) -> 30 Jokers -> Blind 2 -> log10(blind2_best_hand)
  - Mode B1 (`tarot_1b`): Combo anchor -> 25-50 back-to-back Mega Arcana/Spectral packs (50-100 picks) -> 1 Blind -> log10(best_hand)
  - Mode B2 (`tarot_2b`): Combo anchor -> 20-25 Mega packs -> Blind 1 (must clear or reward=0!) -> 20-25 Mega packs -> Blind 2 -> log10(blind2_best_hand)
  - Mode C  (`shop_bridge`): 4-Joker real-$ shop + rerolls + shop Tarots + Arcana/Spectral packs across 4 escalating blinds
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

import numpy as np
from jackdaw import _core
from jackdaw.core import Game
from jackdaw.engine.actions import CashOut, NextRound, OpenBooster, PlayHand, SelectBlind
from jackdaw.env import BalatroGymnasiumEnv, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN

from src.ambition_brain.action_pack import (
    DECK_FEAT_DIM,
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    SnapshotAdapter,
    _pack_obs_dict_row,
    append_swap_buy_actions,
    compute_deck_feats,
    enrich_obs_row_from_game,
    pack_factored_table_row,
    read_hand_played_counts,
    read_last_hand_log10,
    step_env_with_swap_buy,
)

# High-synergy Joker pool used to enrich 1 slot on ~45% of A1/A2 rerolls so combos
# (PhotoChad, Baron+Mime+Blueprint, Idol+Sock+Glass, Hologram, etc.) appear densely alongside native rolls.
SYNERGY_JOKER_POOL: tuple[str, ...] = (
    "j_blueprint",
    "j_brainstorm",
    "j_baron",
    "j_mime",
    "j_photograph",
    "j_hanging_chad",
    "j_sock_and_buskin",
    "j_idol",
    "j_dna",
    "j_dusk",
    "j_hack",
    "j_triboulet",
    "j_glass",
    "j_steel_joker",
    "j_hologram",
    "j_constellation",
    "j_card_sharp",
    "j_cavendish",
    "j_drivers_license",
    "j_red_card",
    "j_ride_the_bus",
    "j_green_joker",
    "j_supernova",
    "j_stuntman",
    "j_smiley",
    "j_scary_face",
    "j_ancient",
    "j_bloodstone",
    "j_arrowhead",
    "j_onyx_agate",
    "j_baseball",
    "j_campfire",
    "j_lucky_cat",
    "j_mail",
    "j_trading",
    "j_ticket",
    "j_invisible",
    "j_burglar",
    "j_troubadour",
    "j_acrobat",
)

# Concentrated exponential combo pool for Mode D_combo (guarantees Blueprint/Brainstorm/Baron/Mime/Photo/Chad/Sock/Idol/Triboulet appear together!)
EXPONENTIAL_JOKER_POOL: tuple[str, ...] = (
    "j_blueprint",
    "j_brainstorm",
    "j_baron",
    "j_mime",
    "j_photograph",
    "j_hanging_chad",
    "j_sock_and_buskin",
    "j_triboulet",
    "j_idol",
    "j_dusk",
    "j_dna",
    "j_glass",
    "j_steel_joker",
    "j_cavendish",
    "j_hologram",
    "j_constellation",
    "j_invisible",
    "j_burglar",
)

# Combo anchor loadouts for Deck-Fixing Gyms (B1 / B2) with empirical base_l10 for zero-variance credit assignment
DECKFIX_ANCHORS: tuple[dict[str, Any], ...] = (
    {
        "name": "baron_mime_bp",
        "jokers": ["j_blueprint", "j_baron", "j_mime"],
        "hand_levels": {"High Card": (6, 65, 7), "Pair": (3, 40, 4)},
        "seed_kings": 2,
        "seed_faces": 0,
        "idol_king_spades": False,
        "base_l10": 2.9,
    },
    {
        "name": "photo_chad_sock_bp",
        "jokers": ["j_blueprint", "j_photograph", "j_hanging_chad", "j_sock_and_buskin"],
        "hand_levels": {"Pair": (5, 70, 6), "Four of a Kind": (4, 150, 16), "Flush Five": (3, 260, 22)},
        "seed_kings": 0,
        "seed_faces": 2,
        "idol_king_spades": False,
        "base_l10": 4.2,
    },
    {
        "name": "idol_sock_bp",
        "jokers": ["j_blueprint", "j_idol", "j_sock_and_buskin"],
        "hand_levels": {"Flush Five": (5, 360, 28), "Five of a Kind": (4, 225, 21), "Flush": (4, 80, 10)},
        "seed_kings": 2,
        "seed_faces": 0,
        "idol_king_spades": True,
        "base_l10": 3.0,
    },
    {
        "name": "baron_dna_mime",
        "jokers": ["j_dna", "j_baron", "j_mime"],
        "hand_levels": {"High Card": (6, 65, 7)},
        "seed_kings": 2,
        "seed_faces": 0,
        "idol_king_spades": False,
        "base_l10": 2.9,
    },
    {
        "name": "glass_sock_chad_bp",
        "jokers": ["j_blueprint", "j_sock_and_buskin", "j_hanging_chad", "j_glass"],
        "hand_levels": {"Five of a Kind": (4, 225, 21), "Four of a Kind": (4, 150, 16), "Pair": (4, 55, 5)},
        "seed_kings": 0,
        "seed_faces": 2,
        "idol_king_spades": False,
        "base_l10": 3.2,
    },
    {
        "name": "bp_chad_flex",
        "jokers": ["j_blueprint", "j_hanging_chad", "j_steel_joker"],
        "hand_levels": {"High Card": (5, 55, 6), "Pair": (5, 70, 6), "Flush": (4, 80, 10)},
        "seed_kings": 1,
        "seed_faces": 1,
        "idol_king_spades": False,
        "base_l10": 3.2,
    },
)

# Per-process caches (built once in ~5ms per worker)
_BASE_SHOP_JSON: str | None = None
_JOKER_TMPL_CACHE: dict[str, dict[str, Any]] = {}
_CONS_TMPL_CACHE: dict[str, dict[str, Any]] = {}
_BOOSTER_TMPL_CACHE: dict[str, dict[str, Any]] = {}


def _get_base_shop_dict() -> dict[str, Any]:
    global _BASE_SHOP_JSON
    if _BASE_SHOP_JSON is None:
        g = Game.new("b_red", 1, "GYMBASE1")
        g.debug_add("j_stuntman")
        g.step(SelectBlind())
        while g.phase.name == "SELECTING_HAND":
            g.step(PlayHand(list(range(min(5, len(g.hand))))))
        if g.phase.name == "ROUND_EVAL":
            g.step(CashOut())
        assert g.phase.name == "SHOP", f"Expected SHOP, got {g.phase.name}"
        d = json.loads(g._g.snapshot())
        d["areas"]["jokers"] = []
        d["areas"]["consumables"] = []
        _BASE_SHOP_JSON = json.dumps(d)
    return json.loads(_BASE_SHOP_JSON)


def _make_joker_dict(key: str, sort_id: int) -> dict[str, Any]:
    if key not in _JOKER_TMPL_CACHE:
        gt = Game.new("b_red", 1, "GYMJTMPL")
        gt.debug_add(key)
        td = json.loads(gt._g.snapshot())
        _JOKER_TMPL_CACHE[key] = td["areas"]["jokers"][-1]
    c = json.loads(json.dumps(_JOKER_TMPL_CACHE[key]))
    c["sort_id"] = sort_id
    return c


def _make_cons_dict(key: str, sort_id: int) -> dict[str, Any]:
    if key not in _CONS_TMPL_CACHE:
        gt = Game.new("b_red", 1, "GYMCTMPL")
        gt.debug_add(key)
        td = json.loads(gt._g.snapshot())
        _CONS_TMPL_CACHE[key] = td["areas"]["consumables"][-1]
    c = json.loads(json.dumps(_CONS_TMPL_CACHE[key]))
    c["sort_id"] = sort_id
    return c


def _make_booster_dict(key: str, sort_id: int, cost: int = 0) -> dict[str, Any]:
    if key not in _BOOSTER_TMPL_CACHE:
        base = _get_base_shop_dict()
        b = json.loads(json.dumps(base["areas"]["shop_booster"][0]))
        b["center"] = key
        if "mega" in key:
            b["ability"]["extra"] = 5 if "arcana" in key else 4
        elif "jumbo" in key:
            b["ability"]["extra"] = 5 if "arcana" in key else 4
        else:
            b["ability"]["extra"] = 3 if "arcana" in key else 2
        _BOOSTER_TMPL_CACHE[key] = b
    b = json.loads(json.dumps(_BOOSTER_TMPL_CACHE[key]))
    b["sort_id"] = sort_id
    b["costs"]["cost"] = cost
    b["costs"]["base_cost"] = cost
    return b


def _mutate_deck_preset(d: dict[str, Any], rng: random.Random, preset: str) -> None:
    """Optionally seed a semi-fixed deck in A1/A2 so context-dependent Joker combos shine."""
    deck = d["areas"]["deck"]
    if preset == "raw":
        return
    if preset == "kings_steel":
        # Clone exact Rust `base`+`front` from existing Kings in deck (100% schema-valid!)
        king_tmpls = [c for c in deck if c["base"]["value"] == "King"]
        non_k = [c for c in deck if c["base"]["value"] != "King"]
        rng.shuffle(non_k)
        for idx, c in enumerate(non_k[:8]):
            src = king_tmpls[idx % len(king_tmpls)]
            c["base"] = json.loads(json.dumps(src["base"]))
            c["front"] = json.loads(json.dumps(src["front"]))
        kings = [c for c in deck if c["base"]["value"] == "King"]
        rng.shuffle(kings)
        for c in kings[:5]:
            c["center"] = "m_steel"
        for c in kings[:3]:
            c["seal"] = "Red"
        rem = [c for c in deck if c["base"]["value"] != "King"]
        d["areas"]["deck"] = kings + rem[: max(12, len(rem) - 8)]
    elif preset == "faces_glass":
        faces = [c for c in deck if c["base"]["value"] in ("King", "Queen", "Jack")]
        rng.shuffle(faces)
        for c in faces[:6]:
            c["center"] = "m_glass"
        for c in faces[:3]:
            c["seal"] = "Red"
        others = [c for c in deck if c["base"]["value"] not in ("King", "Queen", "Jack")]
        d["areas"]["deck"] = faces + others[: max(16, len(others) - 8)]
    elif preset == "spade_kings":
        sk_tmpl = next(c for c in deck if c["base"]["value"] == "King" and c["base"]["suit"] == "Spades")
        non_sk = [c for c in deck if not (c["base"]["value"] == "King" and c["base"]["suit"] == "Spades")]
        rng.shuffle(non_sk)
        for c in non_sk[:11]:
            c["base"] = json.loads(json.dumps(sk_tmpl["base"]))
            c["front"] = json.loads(json.dumps(sk_tmpl["front"]))
        sks = [c for c in deck if c["base"]["value"] == "King" and c["base"]["suit"] == "Spades"]
        for c in sks[:4]:
            c["center"] = "m_glass"
        for c in sks[:2]:
            c["seal"] = "Red"
        rem = [c for c in deck if c not in sks]
        d["areas"]["deck"] = sks + rem[:16]
        d["current_round"]["idol_card"] = {"id": 13, "rank": "King", "suit": "Spades"}
        d["current_round"]["mail_card"] = {"id": 13, "rank": "King"}
    elif preset == "kings_steel_heavy":
        king_tmpls = [c for c in deck if c["base"]["value"] == "King"]
        non_k = [c for c in deck if c["base"]["value"] != "King"]
        rng.shuffle(non_k)
        for idx, c in enumerate(non_k[:8]):
            src = king_tmpls[idx % len(king_tmpls)]
            c["base"] = json.loads(json.dumps(src["base"]))
            c["front"] = json.loads(json.dumps(src["front"]))
        kings = [c for c in deck if c["base"]["value"] == "King"]
        rng.shuffle(kings)
        for c in kings[:7]:
            c["center"] = "m_steel"
        for c in kings[:4]:
            c["seal"] = "Red"
        rem = [c for c in deck if c["base"]["value"] != "King"]
        rng.shuffle(rem)
        d["areas"]["deck"] = kings + rem[:16]
    elif preset == "faces_glass_heavy":
        faces = [c for c in deck if c["base"]["value"] in ("King", "Queen", "Jack")]
        rng.shuffle(faces)
        for c in faces[:8]:
            c["center"] = "m_glass"
        for c in faces[:5]:
            c["seal"] = "Red"
        others = [c for c in deck if c["base"]["value"] not in ("King", "Queen", "Jack")]
        rng.shuffle(others)
        d["areas"]["deck"] = faces + others[:16]
    elif preset == "spade_kings_heavy":
        sk_tmpl = next(c for c in deck if c["base"]["value"] == "King" and c["base"]["suit"] == "Spades")
        non_sk = [c for c in deck if not (c["base"]["value"] == "King" and c["base"]["suit"] == "Spades")]
        rng.shuffle(non_sk)
        for c in non_sk[:13]:
            c["base"] = json.loads(json.dumps(sk_tmpl["base"]))
            c["front"] = json.loads(json.dumps(sk_tmpl["front"]))
        sks = [c for c in deck if c["base"]["value"] == "King" and c["base"]["suit"] == "Spades"]
        for c in sks[:7]:
            c["center"] = "m_glass"
        for c in sks[:4]:
            c["seal"] = "Red"
        rem = [c for c in deck if c not in sks]
        rng.shuffle(rem)
        d["areas"]["deck"] = sks + rem[:12]
        d["current_round"]["idol_card"] = {"id": 13, "rank": "King", "suit": "Spades"}
        d["current_round"]["mail_card"] = {"id": 13, "rank": "King"}


def _set_hand_levels(d: dict[str, Any], hand_levels: dict[str, tuple[int, int, int]]) -> None:
    for hname, (lvl, chips, mult) in hand_levels.items():
        if hname in d["hands"]:
            d["hands"][hname]["level"] = lvl
            d["hands"][hname]["chips"] = chips
            d["hands"][hname]["mult"] = mult


def _set_next_blind(d: dict[str, Any], ante: int, blind_slot: str = "Small") -> None:
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    d["game"]["blind_on_deck"] = blind_slot
    if blind_slot == "Small":
        d["round_resets"]["blind_states"] = {"Small": "Select", "Big": "Upcoming", "Boss": "Upcoming"}
    elif blind_slot == "Big":
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Select", "Boss": "Upcoming"}
    else:
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}


class FocusedGymEnv:
    """Native-Jackdaw Focused Curriculum Gym for Joker Synergy (A1/A2), Tarot Deck-Fixing (B1/B2),
    and Progressive Reroll+Shop-Tarot Bridging (C).

    Exposes `reset()`, `step(action_idx, packed_word)` and writes directly into standard
    `(obs_row, apack, rplay, deckf)` buffers identical to real Balatro!
    """

    def __init__(
        self,
        gym_stage: str = "stage1",
        seed: int = 0,
        tarot_packs_1b: int = 25,
        tarot_packs_2b: int = 18,
    ) -> None:
        self.gym_stage = gym_stage
        self.rng = random.Random(seed)
        self.tarot_packs_1b = tarot_packs_1b  # 25 Mega packs = 50 Tarot/Spectral choices!
        self.tarot_packs_2b = tarot_packs_2b  # 18+18 Mega packs = 72 Tarot/Spectral choices across 2 blinds!
        self.mode: str = "A1"
        self.env: BalatroGymnasiumEnv | None = None
        self.obs_dict: dict[str, np.ndarray] = {}
        self.k_prim: int = 1
        self.k_tot: int = 1
        self.cached_ante: int = -1
        self.cached_boss: float = 0.0
        self.rplay = np.zeros((12,), dtype=np.float32)
        self.rs_counts = np.zeros((12,), dtype=np.int32)
        self.obs_row = np.zeros((OBS_LEN,), dtype=np.float32)
        self.apack = np.zeros((MAX_PACK_ACTIONS,), dtype=np.int32)
        self.deckf = np.zeros((DECK_FEAT_DIM,), dtype=np.float32)

        # Episode state tracking
        self.blind_idx: int = 0          # 0 = before Blind 1, 1 = in/after Blind 1, 2 = in Blind 2...
        self.target_blinds: int = 1
        self.shop_steps: int = 0
        self.max_shop_steps: int = 40
        self.rerolls_used: int = 0
        self.max_rerolls: int = 14
        self.packs_done: int = 0
        self.packs_target: int = 0
        self.ep_steps: int = 0
        self.max_ep_steps: int = 260
        self.blind_best_l10: float = 0.0
        self.anchor_base_l10: float = 2.0
        self.b1_survived: bool = False
        self.last_score_delta: float = 0.0

    def _pick_mode(self) -> str:
        st = self.gym_stage
        if st == "stage1":
            return self.rng.choice(["A1", "B1"])
        if st == "stage2":
            return self.rng.choice(["A2", "B2"])
        if st == "stage3":
            return self.rng.choices(["A2", "B2", "C"], weights=[0.30, 0.35, 0.35], k=1)[0]
        if st == "v11":
            return self.rng.choices(["D_combo", "D_death", "C"], weights=[0.40, 0.40, 0.20], k=1)[0]
        if st == "mixed":
            return self.rng.choices(["A1", "B1", "A2", "B2", "C"], weights=[0.20, 0.25, 0.20, 0.20, 0.15], k=1)[0]
        if st in ("A1", "A2", "B1", "B2", "C", "D_combo", "D_death"):
            return st
        return self.rng.choice(["A1", "B1"])

    def _load_snap_into_env(self, d: dict[str, Any]) -> None:
        sjson = json.dumps(d)
        self.env = BalatroGymnasiumEnv(
            adapter_factory=lambda sj=sjson: SnapshotAdapter(lambda: sj),
            reward_fn=ShapedReward(loss=0.0),
            max_steps=500,
            end_on_win=False,
        )
        self.obs_dict, _ = self.env.reset()

    def _refresh_buffers(self) -> None:
        assert self.env is not None
        g = self.env.game
        _pack_obs_dict_row(self.obs_dict, self.obs_row)
        np.nan_to_num(self.obs_row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
        ca = int(round(float(self.obs_row[10]) * 8.0))
        if self.obs_row[2] > 0.5:
            self.cached_ante = -1
            enrich_obs_row_from_game(self.obs_row, lambda: self.env.game, cached_boss=self.cached_boss)
        elif ca != self.cached_ante:
            self.cached_boss = enrich_obs_row_from_game(self.obs_row, lambda: self.env.game, cached_boss=None)
            self.cached_ante = ca
        else:
            enrich_obs_row_from_game(self.obs_row, lambda: self.env.game, cached_boss=self.cached_boss)
        compute_deck_feats(g, self.deckf)
        self.apack.fill(0)
        self.k_prim = pack_factored_table_row(self.env._action_table, self.apack)
        if self.obs_row[3] > 0.5:
            self.k_tot = append_swap_buy_actions(g, self.obs_row, self.apack, self.k_prim)
        else:
            self.k_tot = self.k_prim

    def _populate_4joker_shop(
        self,
        d: dict[str, Any],
        free_rerolls: int,
        enrich_synergy: bool = True,
        dollars: int = 55,
        exp_pool: bool = False,
    ) -> None:
        d["game"]["dollars"] = dollars
        d["game"]["shop_joker_max"] = 4
        d["game"]["joker_rate"] = 100.0
        d["game"]["tarot_rate"] = 0.0
        d["game"]["planet_rate"] = 0.0
        d["game"]["playing_card_rate"] = 0.0
        d["current_round"]["free_rerolls"] = free_rerolls
        d["current_round"]["reroll_cost"] = 0 if free_rerolls > 0 else 9999
        d["areas"]["shop_vouchers"] = []
        d["areas"]["shop_booster"] = []

        owned = {c["center"] for c in d["areas"]["jokers"]}
        nxt = int(d["sim"]["next_sort_id"])
        src_pool = EXPONENTIAL_JOKER_POOL if exp_pool else SYNERGY_JOKER_POOL
        pool = [k for k in src_pool if k not in owned]
        self.rng.shuffle(pool)
        cur_sj = list(d["areas"]["shop_jokers"])
        while len(cur_sj) < 4 and pool:
            k = pool.pop()
            cur_sj.append(_make_joker_dict(k, nxt))
            nxt += 1
        if enrich_synergy and pool:
            n_inj = 2 if exp_pool else self.rng.choice([1, 2])
            for slot in range(min(n_inj, len(cur_sj))):
                if pool:
                    sid = cur_sj[slot]["sort_id"]
                    cur_sj[slot] = _make_joker_dict(pool.pop(), sid)
        d["areas"]["shop_jokers"] = cur_sj[:4]
        d["sim"]["next_sort_id"] = max(nxt, max((c["sort_id"] for c in cur_sj), default=nxt) + 1)

    def _inject_synergy_slot_after_reroll(self, exp_pool: bool = False) -> None:
        """Replace 1-2 shop slots with synergy/exponential jokers (preserving sort_id)."""
        assert self.env is not None
        if (not exp_pool) and self.rng.random() > 0.45:
            return
        d = json.loads(self.env.game._g.snapshot())
        sj = d["areas"]["shop_jokers"]
        if not sj:
            return
        owned = {c["center"] for c in d["areas"]["jokers"]} | {c["center"] for c in sj}
        src_pool = EXPONENTIAL_JOKER_POOL if exp_pool else SYNERGY_JOKER_POOL
        cands = [k for k in src_pool if k not in owned]
        if not cands:
            return
        self.rng.shuffle(cands)
        n_rep = min(2 if exp_pool else 1, len(sj), len(cands))
        for s_i in range(n_rep):
            sid = sj[s_i]["sort_id"]
            sj[s_i] = _make_joker_dict(cands[s_i], sid)
        d["areas"]["shop_vouchers"] = []
        d["areas"]["shop_booster"] = []
        self._load_snap_into_env(d)

    def _open_next_tarot_pack(self, game: Any | None = None) -> bool:
        """Open next Mega Arcana (78%) or Mega Spectral (22%) pack natively in Rust.
        Returns False if deck/hand is too small or packs_done >= packs_target.
        """
        assert self.env is not None
        if self.packs_done >= self.packs_target:
            return False
        g = game if game is not None else self.env.game
        if g.phase.name == "ROUND_EVAL":
            g.step(CashOut())
        if g.phase.name != "SHOP":
            return False
        if len(g.deck) <= 10:
            return False
        d = json.loads(g._g.snapshot())
        if int(d["game"].get("hand_size", 8)) <= 3:
            return False
        nxt = int(d["sim"]["next_sort_id"])
        # ~78% Mega Arcana (5 Tarots, pick 2), ~22% Mega Spectral (4 Spectrals, pick 2)
        if self.rng.random() < 0.78:
            pkey = self.rng.choice(["p_arcana_mega_1", "p_arcana_mega_2"])
        else:
            pkey = "p_spectral_mega_1"
        b = _make_booster_dict(pkey, nxt, cost=0)
        d["sim"]["next_sort_id"] = nxt + 1
        d["game"]["dollars"] = 200
        d["areas"]["shop_booster"] = [b]
        d["areas"]["shop_jokers"] = []
        d["areas"]["shop_vouchers"] = []
        g2 = Game(_core.Game.from_snapshot(json.dumps(d)))
        g2.step(OpenBooster(0))
        if g2.phase.name != "PACK_OPENING" or len(g2.hand) == 0:
            return False
        d2 = json.loads(g2._g.snapshot())
        if self.mode == "D_death" and pkey.startswith("p_arcana") and d2["areas"].get("pack_cards"):
            # Guarantee high-density Death / Hanged Man / Chariot / Justice in slot 0 of Mega Arcana!
            pc = d2["areas"]["pack_cards"]
            existing = {c["center"] for c in pc}
            pick_c = self.rng.choices(
                ["c_death", "c_hanged_man", "c_chariot", "c_justice", "c_strength"],
                weights=[0.48, 0.20, 0.14, 0.10, 0.08],
                k=1,
            )[0]
            if pick_c not in existing:
                sid = pc[0]["sort_id"]
                pc[0] = _make_cons_dict(pick_c, sid)
        self.packs_done += 1
        self._load_snap_into_env(d2)
        return True

    def _enter_blind_from_shop(self, ante: int, blind_slot: str = "Small") -> bool:
        """Cleanly exit SHOP and enter SELECTING_HAND for the specified Ante blind.
        Returns False if opening the blind immediately ends the game (e.g. hand_size <= 0).
        """
        assert self.env is not None
        g = self.env.game
        if g.phase.name == "SHOP":
            g.step(NextRound())
        d = json.loads(g._g.snapshot())
        _set_next_blind(d, ante=ante, blind_slot=blind_slot)
        g2 = Game(_core.Game.from_snapshot(json.dumps(d)))
        g2.step(SelectBlind())
        if g2.phase.name != "SELECTING_HAND":
            return False
        self._load_snap_into_env(json.loads(g2._g.snapshot()))
        self.rplay.fill(0.0)
        self.rs_counts = read_hand_played_counts(self.env.game)
        self.blind_best_l10 = 0.0
        return True

    def reset(self) -> None:
        self.mode = self._pick_mode()
        self.blind_idx = 0
        self.shop_steps = 0
        self.rerolls_used = 0
        self.packs_done = 0
        self.ep_steps = 0
        self.blind_best_l10 = 0.0
        self.anchor_base_l10 = 2.0
        self.b1_survived = False
        self.cached_ante = -1
        self.cached_boss = 0.0
        self.rplay.fill(0.0)

        # Fresh RNG seed per episode for diverse native rolls
        seed_str = f"GYM{self.rng.randint(100000, 999999)}"
        g0 = Game.new("b_red", 1, seed_str)
        g0.debug_add("j_stuntman")
        g0.step(SelectBlind())
        while g0.phase.name == "SELECTING_HAND":
            g0.step(PlayHand(list(range(min(5, len(g0.hand))))))
        if g0.phase.name == "ROUND_EVAL":
            g0.step(CashOut())
        d = json.loads(g0._g.snapshot())
        d["areas"]["jokers"] = []
        d["areas"]["consumables"] = []

        if self.mode == "A1":
            # 60 Jokers (initial 4 + 14 free rerolls x 4 = 60 Jokers) -> 1 high-ceiling Blind
            self.target_blinds = 1
            self.max_rerolls = 14
            self.max_shop_steps = 48
            self.max_ep_steps = 120
            preset = self.rng.choices(["raw", "kings_steel", "faces_glass", "spade_kings"], weights=[0.55, 0.18, 0.17, 0.10], k=1)[0]
            _mutate_deck_preset(d, self.rng, preset)
            _set_hand_levels(d, {"High Card": (3, 35, 4), "Pair": (3, 40, 4), "Flush": (3, 65, 8)})
            self._populate_4joker_shop(d, free_rerolls=self.max_rerolls, enrich_synergy=True)
            self._load_snap_into_env(d)

        elif self.mode == "A2":
            # 30 Jokers (initial 4 + 7 free rerolls = 32 Jokers) -> Blind 1 (must survive!) -> 30 Jokers -> Blind 2
            self.target_blinds = 2
            self.max_rerolls = 7
            self.max_shop_steps = 30
            self.max_ep_steps = 160
            preset = self.rng.choices(["raw", "kings_steel", "faces_glass"], weights=[0.60, 0.20, 0.20], k=1)[0]
            _mutate_deck_preset(d, self.rng, preset)
            _set_hand_levels(d, {"High Card": (2, 20, 2), "Pair": (2, 25, 3)})
            self._populate_4joker_shop(d, free_rerolls=self.max_rerolls, enrich_synergy=True)
            self._load_snap_into_env(d)

        elif self.mode == "D_combo":
            # Exponential Joker Combo Lab: semi-fixed King/Glass/Spade-King deck + dense exponential Joker pool!
            self.target_blinds = 2
            self.max_rerolls = 7
            self.max_shop_steps = 30
            self.max_ep_steps = 160
            preset = self.rng.choices(
                ["kings_steel_heavy", "faces_glass_heavy", "spade_kings_heavy"],
                weights=[0.35, 0.35, 0.30],
                k=1,
            )[0]
            _mutate_deck_preset(d, self.rng, preset)
            _set_hand_levels(d, {"High Card": (6, 65, 7), "Pair": (5, 70, 6), "Flush Five": (5, 360, 28), "Five of a Kind": (4, 225, 21)})
            self._populate_4joker_shop(d, free_rerolls=self.max_rerolls, enrich_synergy=True, dollars=65, exp_pool=True)
            self._load_snap_into_env(d)

        elif self.mode in ("B1", "B2", "D_death"):
            # Combo anchor + back-to-back Mega Arcana/Spectral packs!
            self.target_blinds = 1 if self.mode == "B1" else 2
            self.packs_target = self.tarot_packs_1b if self.mode == "B1" else (14 if self.mode == "D_death" else self.tarot_packs_2b)
            self.max_ep_steps = 180 if self.mode == "B1" else 280
            anchors = DECKFIX_ANCHORS[:3] if self.mode == "D_death" else DECKFIX_ANCHORS
            anchor = self.rng.choice(anchors)
            self.anchor_base_l10 = float(anchor.get("base_l10", 3.0))
            nxt = int(d["sim"]["next_sort_id"])
            j_list = []
            for jk in anchor["jokers"]:
                j_list.append(_make_joker_dict(jk, nxt))
                nxt += 1
            d["areas"]["jokers"] = j_list
            d["sim"]["next_sort_id"] = nxt
            _set_hand_levels(d, anchor["hand_levels"])
            if anchor["idol_king_spades"]:
                d["current_round"]["idol_card"] = {"id": 13, "rank": "King", "suit": "Spades"}
                d["current_round"]["mail_card"] = {"id": 13, "rank": "King"}
            n_seed = 3 if self.mode == "D_death" else 2
            keep_junk = 22 if self.mode == "D_death" else 38
            if anchor["seed_kings"] > 0:
                kings = [c for c in d["areas"]["deck"] if c["base"]["value"] == "King"]
                if anchor["idol_king_spades"]:
                    kings.sort(key=lambda c: 0 if c["base"]["suit"] == "Spades" else 1)
                for c in kings[:n_seed]:
                    c["center"] = "m_glass" if anchor["idol_king_spades"] else "m_steel"
                    c["seal"] = "Red"
                non_k = [c for c in d["areas"]["deck"] if c["base"]["value"] != "King"]
                self.rng.shuffle(non_k)
                d["areas"]["deck"] = kings + non_k[:keep_junk]
            elif anchor["seed_faces"] > 0:
                faces = [c for c in d["areas"]["deck"] if c["base"]["value"] in ("King", "Queen", "Jack")]
                self.rng.shuffle(faces)
                for c in faces[:n_seed]:
                    c["center"] = "m_glass"
                    c["seal"] = "Red"
                others = [c for c in d["areas"]["deck"] if c["base"]["value"] not in ("King", "Queen", "Jack")]
                self.rng.shuffle(others)
                d["areas"]["deck"] = faces + others[: min(keep_junk, 30)]
            self._load_snap_into_env(d)
            self._open_next_tarot_pack()

        else:  # Mode C: Progressive 4-Joker Real-$ Shop + Rerolls + Shop Tarots + Packs across 4 Blinds!
            self.target_blinds = 4
            self.max_shop_steps = 25
            self.max_ep_steps = 260
            d["game"]["dollars"] = 30
            d["game"]["shop_joker_max"] = 4
            d["game"]["joker_rate"] = 20.0
            d["game"]["tarot_rate"] = 10.0
            d["game"]["planet_rate"] = 4.0
            d["current_round"]["free_rerolls"] = 1
            # Put 1 Mega Arcana + 1 Normal Spectral/Buffoon in shop_booster
            nxt = int(d["sim"]["next_sort_id"])
            b1 = _make_booster_dict("p_arcana_mega_1", nxt, cost=6)
            b2 = _make_booster_dict(self.rng.choice(["p_spectral_normal_1", "p_arcana_jumbo_1"]), nxt + 1, cost=4)
            d["areas"]["shop_booster"] = [b1, b2]
            d["sim"]["next_sort_id"] = nxt + 2
            self._load_snap_into_env(d)

        self._refresh_buffers()

    def _b_score_rew(self) -> float:
        gain = max(0.0, self.blind_best_l10 - self.anchor_base_l10)
        abs_b = max(0.0, self.blind_best_l10 - 2.0)
        return 1.2 * gain + 0.25 * abs_b

    def step(self, action_idx: int, packed_word: int) -> tuple[float, bool, dict[str, Any]]:
        """Execute one agent action and handle Focused Gym phase transitions & exact rewards."""
        assert self.env is not None
        self.ep_steps += 1
        at = (packed_word >> 17) & 0x3F
        g_pre = self.env.game
        in_hand_pre = g_pre.phase.name == "SELECTING_HAND"
        in_shop_pre = g_pre.phase.name == "SHOP"
        in_pack_pre = g_pre.phase.name == "PACK_OPENING"

        # Execute native action (supports SwapBuyJoker!)
        self.obs_dict, _, term, trunc, info = step_env_with_swap_buy(
            self.env, action_idx, packed_word, self.k_prim
        )
        g = self.env.game
        phase = g.phase.name

        # Track hand score & round_played
        hand_l10 = 0.0
        if in_hand_pre and at == 0:  # PlayHand
            hand_l10 = read_last_hand_log10(g)
            if hand_l10 > self.blind_best_l10:
                self.blind_best_l10 = hand_l10
            cur_c = read_hand_played_counts(g)
            self.rplay = (cur_c > self.rs_counts).astype(np.float32)

        reward = 0.0
        done = False
        ep_info: dict[str, Any] = {
            "mode": self.mode,
            "hand_l10": hand_l10,
            "best_l10": self.blind_best_l10,
            "b1_survived": self.b1_survived,
        }

        # Tiny anti-stall cost on infinite free actions (SwapJokers/SwapHand/SortHand spam)
        if at in (15, 16, 17, 18, 19, 20):
            reward -= 0.025

        # === MODE A1, A2 & D_combo: Joker Synergy Draft ===
        if self.mode in ("A1", "A2", "D_combo"):
            is_exp = self.mode == "D_combo"
            if in_shop_pre:
                self.shop_steps += 1
                if at == 5:  # Reroll
                    self.rerolls_used += 1
                    self._inject_synergy_slot_after_reroll(exp_pool=is_exp)
                    if self.rerolls_used >= self.max_rerolls:
                        d_cap = json.loads(self.env.game._g.snapshot())
                        d_cap["current_round"]["free_rerolls"] = 0
                        d_cap["current_round"]["reroll_cost"] = 9999
                        self._load_snap_into_env(d_cap)
                if phase == "BLIND_SELECT" or self.shop_steps >= self.max_shop_steps:
                    if self.mode == "A1":
                        entered = self._enter_blind_from_shop(ante=16, blind_slot="Small")
                    else:
                        if self.blind_idx == 0:
                            entered = self._enter_blind_from_shop(ante=4 if is_exp else 3, blind_slot="Small")
                        else:
                            entered = self._enter_blind_from_shop(ante=22 if is_exp else 16, blind_slot="Small")
                    self.shop_steps = 0
                    self.rerolls_used = 0
                    if not entered:
                        reward = 0.0
                        done = True
            elif phase == "ROUND_EVAL":
                if self.mode == "A1":
                    reward += max(0.0, self.blind_best_l10 - 2.0)
                    done = True
                else:
                    if self.blind_idx == 0:
                        self.blind_idx = 1
                        self.b1_survived = True
                        g.step(CashOut())
                        d2 = json.loads(g._g.snapshot())
                        self._populate_4joker_shop(d2, free_rerolls=self.max_rerolls, enrich_synergy=True, dollars=65 if is_exp else 55, exp_pool=is_exp)
                        self._load_snap_into_env(d2)
                    else:
                        reward += max(0.0, self.blind_best_l10 - 2.0)
                        done = True
            elif phase == "GAME_OVER" or term or trunc:
                if self.mode == "A1":
                    reward += max(0.0, self.blind_best_l10 - 2.0)
                else:
                    if self.blind_idx == 0:
                        reward = 0.0
                    else:
                        reward += max(0.0, self.blind_best_l10 - 2.0)
                done = True

        # === MODE B1, B2 & D_death: Arcana/Spectral Deck-Fixing ===
        elif self.mode in ("B1", "B2", "D_death"):
            is_dd = self.mode == "D_death"
            if in_pack_pre and phase == "SHOP":
                opened = self._open_next_tarot_pack()
                if not opened:
                    if self.mode == "B1":
                        entered = self._enter_blind_from_shop(ante=18, blind_slot="Small")
                    else:
                        if self.blind_idx == 0:
                            entered = self._enter_blind_from_shop(ante=5 if is_dd else 3, blind_slot="Small")
                        else:
                            entered = self._enter_blind_from_shop(ante=22 if is_dd else 18, blind_slot="Small")
                    if not entered:
                        reward = 0.0
                        done = True
            elif phase == "ROUND_EVAL":
                if self.mode == "B1":
                    reward += self._b_score_rew()
                    done = True
                else:
                    if self.blind_idx == 0:
                        self.blind_idx = 1
                        self.b1_survived = True
                        self.packs_done = 0
                        g.step(CashOut())
                        opened = self._open_next_tarot_pack(game=g)
                        if not opened:
                            if not self._enter_blind_from_shop(ante=22 if is_dd else 18, blind_slot="Small"):
                                reward = 0.0
                                done = True
                    else:
                        reward += self._b_score_rew()
                        done = True
            elif phase == "GAME_OVER" or term or trunc:
                if self.mode == "B1":
                    reward += self._b_score_rew()
                else:
                    if self.blind_idx == 0:
                        reward = 0.0
                    else:
                        reward += self._b_score_rew()
                done = True

        # === MODE C: Progressive 4-Joker Real-$ Shop + Rerolls + Shop Tarots + Packs (4 Blinds) ===
        else:
            if in_shop_pre:
                self.shop_steps += 1
                if phase == "BLIND_SELECT" or self.shop_steps >= self.max_shop_steps:
                    target_ante = 2 + self.blind_idx  # Blinds at Ante 2, 3, 4, 5 (or final high-score Ante 6)
                    if self.blind_idx == self.target_blinds - 1:
                        target_ante = 14
                    entered = self._enter_blind_from_shop(ante=target_ante, blind_slot="Small")
                    self.shop_steps = 0
                    if not entered:
                        done = True
            elif phase == "ROUND_EVAL":
                self.blind_idx += 1
                self.b1_survived = True
                reward += 1.0
                if self.blind_idx >= self.target_blinds:
                    reward += max(0.0, self.blind_best_l10 - 2.0)
                    done = True
                else:
                    g.step(CashOut())
                    d_nxt = json.loads(g._g.snapshot())
                    d_nxt["game"]["shop_joker_max"] = 4
                    d_nxt["game"]["joker_rate"] = 20.0
                    d_nxt["game"]["tarot_rate"] = 10.0
                    d_nxt["game"]["dollars"] = int(d_nxt["game"]["dollars"]) + 10
                    nxt = int(d_nxt["sim"]["next_sort_id"])
                    b1 = _make_booster_dict("p_arcana_mega_1", nxt, cost=6)
                    b2 = _make_booster_dict("p_spectral_normal_1", nxt + 1, cost=4)
                    d_nxt["areas"]["shop_booster"] = [b1, b2]
                    d_nxt["sim"]["next_sort_id"] = nxt + 2
                    self._load_snap_into_env(d_nxt)
            elif phase == "GAME_OVER" or term or trunc:
                if self.blind_idx >= self.target_blinds - 1:
                    reward += max(0.0, self.blind_best_l10 - 2.0)
                done = True

        if not done and self.ep_steps >= self.max_ep_steps:
            done = True
            if self.mode in ("A1", "B1") or self.blind_idx >= 1:
                reward += max(0.0, self.blind_best_l10 - 2.0)

        ep_info["best_l10"] = self.blind_best_l10
        ep_info["b1_survived"] = self.b1_survived
        ep_info["done"] = done

        if not done:
            self._refresh_buffers()
            if self.k_tot <= 0:
                done = True
                if self.mode in ("A1", "B1") or self.blind_idx >= 1:
                    reward += max(0.0, self.blind_best_l10 - 2.0)
                ep_info["done"] = True
        return float(reward), done, ep_info

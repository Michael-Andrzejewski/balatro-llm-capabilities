"""Ultra-fast single-int32 action packing, atomic SwapBuyJoker (take-and-sell), full-deck
composition features, Endless Frontier Go-Explore snapshot curriculum, and async
double-buffered multi-process SharedMemory vectorized Balatro env (Ambition v8).

100% Arena-legal (zero hidden info, matches ArenaEnv(view=True).player_view()):
  - Accurate Boss Blind ID (cached per ante, invalidated on CashOut, direct on active Boss).
  - PackOpening center_key + edition enrichment.
  - Exact 12-dim `round_played` (Eye/Mouth/Card Sharp).
  - Exact 10-dim `deck_feats` (full-deck King/Queen/RedSeal/Steel/Glass/Gold/size composition).
  - Atomic `SwapBuyJoker(sell_j, buy_s)` macro-action (atype=23) when joker slots are full in
    Shop: executes `SellJoker(j)` then `BuyCard(s)` natively via Rust `step_factored`.
  - Endless Mode (`end_on_win=False`) + Endless Frontier Go-Explore archive (Antes 4..18+) +
    natural Combo-Seed Curriculum (`data/combo_seeds.json`).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import random
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np
from jackdaw import _core
from jackdaw.core import Game, IllegalActionError
from jackdaw.engine.data import load
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.game_interface import GamePhase, game_state
from jackdaw.env.game_spec import FactoredAction
from jackdaw.env.observation import center_key_id
from jackdaw.env.rust_gym import MAX_ACTIONS, OBS_LEN

MAX_PACK_ACTIONS = MAX_ACTIONS  # 500
VALID_BIT = 1 << 23
SWAP_BUY_ATYPE = 23
DECK_FEAT_DIM = 18

_SHOP_OFFSET = 444
_SHOP_WIDTH = 9
_PACK_OFFSET = 534
_PACK_WIDTH = 15

HAND_ORDER: tuple[str, ...] = (
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
)

_BLIND_KEYS = sorted(load("blinds").keys())
BLIND_KEY_TO_ID: dict[str, int] = {k: i + 1 for i, k in enumerate(_BLIND_KEYS)}

_EDITION_TO_ID: dict[str, float] = {
    "foil": 1.0 / 4.0,
    "holo": 2.0 / 4.0,
    "polychrome": 3.0 / 4.0,
    "negative": 4.0 / 4.0,
}

_OBS_DICT_KEYS = (
    "global",
    "hand_card",
    "joker",
    "consumable",
    "shop_item",
    "pack_card",
    "entity_counts",
)

_SNAP_BASE_WEIGHTS: dict[int, float] = {4: 0.15, 5: 0.30, 6: 0.30, 7: 0.25}


def read_hand_played_counts(game: Any) -> np.ndarray:
    """Read exact unclamped played counts for all 12 hands in global[30:90] order."""
    hl = game.hand_levels
    return np.array([int(hl[h].played) for h in HAND_ORDER], dtype=np.int32)


def compute_deck_feats(game: Any, out: np.ndarray) -> None:
    """Compute 18-dim full-deck + remaining draw-pile composition summary (100% Arena-legal).

    Indices 0..9 match v8 exactly; 10..17 add DrSpectred v9 Seal/Lucky/Suit & draw-pile counts:
      [0..9]:   king_f, queen_f, red_seal_f, steel_f, glass_f, gold_f, total/60, max_rank_f, face_f, enh_f
      [10..14]: blue_seal_f, purple_seal_f, gold_seal_f, lucky_f, max_suit_f
      [15..17]: draw_king_f, draw_seal_f, draw_enh_x_f (remaining draw pile `game.deck` only!)
    """
    kings = queens = red_seals = steels = glasses = golds = faces = enhanced = 0
    blue_seals = purple_seals = gold_seals = luckies = 0
    draw_total = draw_kings = draw_seals = draw_enh_x = 0
    rank_counts: dict[str, int] = {}
    suit_counts: dict[str, int] = {}
    total = 0

    for area_idx, area in enumerate((game.deck, game.hand, game.discard_pile)):
        is_draw = area_idx == 0
        for c in area:
            total += 1
            if is_draw:
                draw_total += 1
            r = c.rank
            if r:
                rank_counts[r] = rank_counts.get(r, 0) + 1
                if r == "King":
                    kings += 1
                    faces += 1
                    if is_draw:
                        draw_kings += 1
                elif r == "Queen":
                    queens += 1
                    faces += 1
                elif r == "Jack":
                    faces += 1
            st = c.suit
            if st:
                suit_counts[st] = suit_counts.get(st, 0) + 1
            k = c.key
            if k and k != "c_base":
                enhanced += 1
                if k == "m_steel":
                    steels += 1
                    if is_draw:
                        draw_enh_x += 1
                elif k == "m_glass":
                    glasses += 1
                    if is_draw:
                        draw_enh_x += 1
                elif k == "m_gold":
                    golds += 1
                    if is_draw:
                        draw_enh_x += 1
                elif k == "m_lucky":
                    luckies += 1
            sl = c.seal
            if sl:
                sls = str(sl).lower()
                if is_draw:
                    draw_seals += 1
                if sls == "red":
                    red_seals += 1
                elif sls == "blue":
                    blue_seals += 1
                elif sls == "purple":
                    purple_seals += 1
                elif sls == "gold":
                    gold_seals += 1

    inv = 1.0 / max(1, total)
    dinv = 1.0 / max(1, draw_total)
    max_rc = max(rank_counts.values()) if rank_counts else 0
    max_sc = max(suit_counts.values()) if suit_counts else 0
    out[0] = kings * inv
    out[1] = queens * inv
    out[2] = red_seals * inv
    out[3] = steels * inv
    out[4] = glasses * inv
    out[5] = golds * inv
    out[6] = min(total / 60.0, 3.0)
    out[7] = max_rc * inv
    out[8] = faces * inv
    out[9] = enhanced * inv
    if out.shape[0] >= 18:
        out[10] = blue_seals * inv
        out[11] = purple_seals * inv
        out[12] = gold_seals * inv
        out[13] = luckies * inv
        out[14] = max_sc * inv
        out[15] = draw_kings * dinv
        out[16] = draw_seals * dinv
        out[17] = draw_enh_x * dinv


def lookup_upcoming_boss_id(game: Any) -> float:
    """Return normalized current/upcoming Boss Blind ID (1..30 / 30.0) from player-view."""
    bk = game.blind.key or ""
    if bk and bk not in ("bl_small", "bl_big"):
        return BLIND_KEY_TO_ID.get(bk, 0) / 30.0
    pv = game.player_view(0)
    boss = (pv.get("blinds") or {}).get("Boss") or {}
    bkey = boss.get("key") or ""
    if bkey:
        return BLIND_KEY_TO_ID.get(bkey, 0) / 30.0
    return 0.0


def enrich_obs_row_from_game(
    obs_row: np.ndarray,
    game_fn: Any,
    *,
    cached_boss: float | None = None,
) -> float:
    """In-place Arena-legal enrichment of pack_card center_keys and Boss Blind ID."""
    in_pack = obs_row[4] > 0.5
    boss_val = cached_boss
    g = None

    if boss_val is None:
        g = game_fn()
        boss_val = lookup_upcoming_boss_id(g)
    obs_row[26] = boss_val

    if in_pack:
        if g is None:
            g = game_fn()
        pcards = g.pack_cards
        n = min(5, len(pcards))
        for k in range(n):
            c = pcards[k]
            base = _PACK_OFFSET + k * _PACK_WIDTH
            obs_row[base + 14] = center_key_id(c.key) / 299.0
            ed = c.edition
            if ed:
                obs_row[base + 4] = _EDITION_TO_ID.get(str(ed).lower(), obs_row[base + 4])
    return boss_val


def _pack_obs_dict_row(obs: dict[str, np.ndarray], out_row: np.ndarray) -> None:
    o = 0
    for k in _OBS_DICT_KEYS:
        arr = obs[k].reshape(-1)
        n = arr.shape[0]
        out_row[o : o + n] = arr
        o += n


def pack_action_table_row(
    tbl: list[tuple[int, int | None, list[int] | None]],
    out_row: np.ndarray,
) -> int:
    """Pack one env's raw Rust action_table into a single int32 array row in-place."""
    n = len(tbl)
    out_row[n:] = 0
    if n == 0:
        return 0
    packed: list[int] = []
    pa = packed.append
    vb = VALID_BIT
    for t, e, c in tbl:
        w = vb | (t << 17)
        if e is not None:
            w |= (e + 1) << 12
        if c is not None:
            lc = len(c)
            if lc == 5:
                w |= (1 << c[0]) | (1 << c[1]) | (1 << c[2]) | (1 << c[3]) | (1 << c[4])
            elif lc == 4:
                w |= (1 << c[0]) | (1 << c[1]) | (1 << c[2]) | (1 << c[3])
            elif lc == 3:
                w |= (1 << c[0]) | (1 << c[1]) | (1 << c[2])
            elif lc == 2:
                w |= (1 << c[0]) | (1 << c[1])
            elif lc == 1:
                w |= 1 << c[0]
            else:
                for idx in c:
                    if idx < 12:
                        w |= 1 << idx
        pa(w)
    out_row[:n] = packed
    return n


def pack_factored_table_row(tbl: list[Any], out_row: np.ndarray) -> int:
    """Pack one env's FactoredAction list into a single int32 array row in-place."""
    n = len(tbl)
    out_row[n:] = 0
    if n == 0:
        return 0
    packed: list[int] = []
    pa = packed.append
    vb = VALID_BIT
    for fa in tbl:
        w = vb | (int(fa.action_type) << 17)
        e = fa.entity_target
        if e is not None:
            w |= (e + 1) << 12
        c = fa.card_target
        if c is not None:
            lc = len(c)
            if lc == 5:
                w |= (1 << c[0]) | (1 << c[1]) | (1 << c[2]) | (1 << c[3]) | (1 << c[4])
            elif lc == 4:
                w |= (1 << c[0]) | (1 << c[1]) | (1 << c[2]) | (1 << c[3])
            elif lc == 3:
                w |= (1 << c[0]) | (1 << c[1]) | (1 << c[2])
            elif lc == 2:
                w |= (1 << c[0]) | (1 << c[1])
            elif lc == 1:
                w |= 1 << c[0]
            else:
                for idx in c:
                    if idx < 12:
                        w |= 1 << idx
        pa(w)
    out_row[:n] = packed
    return n


def append_swap_buy_actions(
    game: Any,
    obs_row: np.ndarray,
    out_row: np.ndarray,
    n_prim: int,
) -> int:
    """Append atomic SwapBuyJoker(sell_j, buy_s) actions when joker slots are full in Shop.

    Uses `obs_row[shop_s, has_slot] < 0.5` so Negative jokers / Antimatter / Ectoplasm
    are handled accurately with zero edge-case bugs.
    """
    if obs_row[3] < 0.5 or n_prim >= MAX_ACTIONS:
        return n_prim
    jokers = game.jokers
    n_j = min(len(jokers), 5)
    if n_j == 0:
        return n_prim
    shop_jokers = game.shop_jokers
    n_s = min(len(shop_jokers), 10)
    if n_s == 0:
        return n_prim

    dollars = int(game.dollars)
    n = n_prim
    base_word = VALID_BIT | (SWAP_BUY_ATYPE << 17)
    for s_idx in range(n_s):
        sc = shop_jokers[s_idx]
        skey = sc.key or ""
        if not skey.startswith("j_"):
            continue
        # Only add SwapBuyJoker when shop joker cannot currently fit in an open slot
        has_slot = obs_row[_SHOP_OFFSET + s_idx * _SHOP_WIDTH + 4] > 0.5
        if has_slot:
            continue
        ed = sc.edition
        if ed and str(ed).lower() == "negative":
            continue
        cost = int(sc.cost)
        for j_idx in range(n_j):
            jc = jokers[j_idx]
            if jc.eternal:
                continue
            if dollars + int(jc.sell_cost) >= cost:
                out_row[n] = base_word | ((j_idx + 1) << 12) | (s_idx + 1)
                n += 1
                if n >= MAX_ACTIONS:
                    return n
    return n


def step_env_with_swap_buy(
    env: BalatroGymnasiumEnv,
    a_idx: int,
    packed_word: int,
    n_prim: int,
) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
    """Step a BalatroGymnasiumEnv, executing atomic SwapBuyJoker(sell_j, buy_s) if chosen."""
    atype = (packed_word >> 17) & 0x3F
    if a_idx < n_prim or atype != SWAP_BUY_ATYPE:
        safe_idx = a_idx if (0 <= a_idx < max(1, n_prim)) else 0
        try:
            o, r, tm, tr, info = env.step(safe_idx)
        except (IndexError, IllegalActionError, ValueError):
            try:
                o, r, tm, tr, info = env.step(0)
            except (IndexError, IllegalActionError, ValueError):
                # Empty action table dead-end (e.g. 0 hand size): cleanly end episode for reset
                info = {
                    "balatro/ante_reached": int(getattr(env.game, "ante", 1)),
                    "balatro/rounds_beaten": int(getattr(env, "_episode_blinds_beaten", 0)),
                    "balatro/won": bool(getattr(env.game, "won", False)),
                }
                return {}, 0.0, True, False, info
        return o, float(r), bool(tm), bool(tr), info

    sell_j = ((packed_word >> 12) & 0x1F) - 1
    buy_s = (packed_word & 0xFFF) - 1
    o1, r1, tm1, tr1, inf1 = env.step_factored(
        FactoredAction(action_type=9, entity_target=sell_j, card_target=None)
    )
    if tm1 or tr1:
        return o1, float(r1), bool(tm1), bool(tr1), inf1
    try:
        o2, r2, tm2, tr2, inf2 = env.step_factored(
            FactoredAction(action_type=8, entity_target=buy_s, card_target=None)
        )
        return o2, float(r1) + float(r2), bool(tm2), bool(tr2), inf2
    except (IllegalActionError, ValueError, IndexError):
        return o1, float(r1), bool(tm1), bool(tr1), inf1


def read_last_hand_log10(game: Any) -> float:
    """Read safe log10(score) of the last played hand (handles huge Endless scores & inf)."""
    try:
        ls = game.last_score
        if ls is None:
            return 0.0
        tot = float(ls.total)
        if not math.isfinite(tot):
            return 308.0  # naneinf!
        if tot <= 1.0:
            return 0.0
        return math.log10(tot)
    except Exception:
        return 0.0


def make_reward_fn(reward_cfg: dict[str, Any] | None) -> ShapedReward:
    if not reward_cfg:
        return ShapedReward(loss=0.0)
    return ShapedReward(**reward_cfg)


class SnapshotAdapter:
    """Standalone adapter for BalatroGymnasiumEnv that resets from a Rust Game snapshot."""

    def __init__(self, snap_fn: Any) -> None:
        self._snap_fn = snap_fn
        self._game: Game | None = None

    def reset(
        self,
        back_key: str,
        stake: int,
        seed: str,
        *,
        challenge: dict[str, Any] | str | None = None,
    ) -> Any:
        snap = self._snap_fn()
        if snap is not None:
            self._game = Game(_core.Game.from_snapshot(snap))
            return game_state(self._game)
        challenge_id = challenge.get("id") if isinstance(challenge, dict) else challenge
        self._game = Game.new(back_key, stake, seed, challenge_id)
        return game_state(self._game)

    def step(self, action: Any) -> Any:
        assert self._game is not None
        self._game.step(action)
        return game_state(self._game)

    def get_legal_actions(self) -> list[Any]:
        assert self._game is not None
        return self._game.legal_actions()

    @property
    def game(self) -> Game:
        assert self._game is not None
        return self._game

    @property
    def done(self) -> bool:
        assert self._game is not None
        return self._game.phase == GamePhase.GAME_OVER

    @property
    def won(self) -> bool:
        assert self._game is not None
        return game_state(self._game).won


class ComboSeedAdapter(DirectAdapter):
    """Fast Rust _core.GymEnv wrapper with optional combo-seed curriculum reset."""

    pass


def _full_gym_worker_main(
    worker_id: int,
    conn: Any,
    n_envs: int,
    seed_base: int,
    max_steps: int,
    reward_cfg: dict[str, Any] | None,
    enrich_pv: bool,
    use_swap_buy: bool,
    use_deck_feats: bool,
    end_on_win: bool,
    combo_seeds: list[str] | None,
    combo_seed_prob: float,
    shm_names: dict[str, str],
    total_envs: int,
    offset: int,
    capture_snaps: bool,
    snap_min_ante: int,
    snap_max_ante: int,
) -> None:
    """Fast native Rust `_core.GymEnv` full-run worker supporting atomic SwapBuyJoker,
    Endless Mode (`end_on_win=False`), Combo-Seed Curriculum, and Frontier snapshot capture.
    """
    import os as _os, sys as _sys
    _os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _os.environ["OMP_NUM_THREADS"] = "1"
    if _sys.platform == "win32":
        try:
            import ctypes as _ct
            _ct.windll.kernel32.SetPriorityClass(_ct.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass
    shms = {k: shared_memory.SharedMemory(name=v) for k, v in shm_names.items()}
    try:
        obs_all = np.ndarray((total_envs, OBS_LEN), dtype=np.float32, buffer=shms["obs"].buf)
        apack_all = np.ndarray((total_envs, MAX_ACTIONS), dtype=np.int32, buffer=shms["apack"].buf)
        alen_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["alen"].buf)
        rplay_all = np.ndarray((total_envs, 12), dtype=np.float32, buffer=shms["rplay"].buf)
        deckf_all = np.ndarray((total_envs, DECK_FEAT_DIM), dtype=np.float32, buffer=shms["deckf"].buf)
        act_all = np.ndarray((total_envs,), dtype=np.int64, buffer=shms["act"].buf)
        rew_all = np.ndarray((total_envs,), dtype=np.float32, buffer=shms["rew"].buf)
        done_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["done"].buf)
        trunc_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["trunc"].buf)
        ep_ante_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["ep_ante"].buf)
        ep_blinds_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["ep_blinds"].buf)
        ep_won_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["ep_won"].buf)
        hand_l10_all = np.ndarray((total_envs,), dtype=np.float32, buffer=shms["hand_l10"].buf)

        sl = slice(offset, offset + n_envs)
        obs_out = obs_all[sl]
        apack_out = apack_all[sl]
        alen_out = alen_all[sl]
        rplay_out = rplay_all[sl]
        deckf_out = deckf_all[sl]
        act_in = act_all[sl]
        rew_out = rew_all[sl]
        done_out = done_all[sl]
        trunc_out = trunc_all[sl]
        ep_ante_out = ep_ante_all[sl]
        ep_blinds_out = ep_blinds_all[sl]
        ep_won_out = ep_won_all[sl]
        hand_l10_out = hand_l10_all[sl]

        rng = random.Random(seed_base + worker_id * 31_337)
        envs = [
            BalatroGymnasiumEnv(
                adapter_factory=DirectAdapter,
                reward_fn=make_reward_fn(reward_cfg),
                max_steps=max_steps,
                end_on_win=end_on_win,
                seed_prefix=f"wf{worker_id}_{i}",
                copy=False,
            )
            for i in range(n_envs)
        ]

        n_prim_arr = np.zeros((n_envs,), dtype=np.int32)
        cached_ante = np.full((n_envs,), -1, dtype=np.int32)
        cached_boss = np.zeros((n_envs,), dtype=np.float32)
        round_start_counts = np.zeros((n_envs, 12), dtype=np.int32)
        prev_snap_key = np.full((n_envs,), -1, dtype=np.int32)
        ep_counter = 0

        def _reset_one(i: int, init_seed: int | None = None) -> dict[str, np.ndarray]:
            nonlocal ep_counter
            ep_counter += 1
            e = envs[i]
            if combo_seeds and rng.random() < combo_seed_prob:
                # Reset Rust _core.GymEnv directly onto a natural combo-rich seed!
                cseed = combo_seeds[rng.randrange(len(combo_seeds))]
                rs = rng.getrandbits(64)
                e._n_actions = e._core.reset_into(
                    "b_red", 1, cseed, None, rs, e._obs_buffer, e._mask_bytes
                )
                e._episode_max_ante = 1
                e._episode_blinds_beaten = 0
                return e._obs_views
            o, _ = e.reset(seed=init_seed)
            return o

        def _write_row(
            i: int,
            prev_type: int,
            is_done: bool,
            snaps_out: list[tuple[int, str]],
        ) -> None:
            e = envs[i]
            row = obs_out[i]
            np.copyto(row, e._obs_buffer)
            np.nan_to_num(row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)

            g_cache = None

            def _get_g():
                nonlocal g_cache
                if g_cache is None:
                    g_cache = e.game
                return g_cache

            cur_a = int(round(float(row[10]) * 8.0))
            cur_r = int(round(float(row[11]) * 30.0))

            if enrich_pv:
                if row[2] > 0.5:
                    cached_ante[i] = -1
                    enrich_obs_row_from_game(row, _get_g, cached_boss=float(cached_boss[i]))
                elif cur_a != cached_ante[i] or is_done or prev_type == 21:
                    cached_boss[i] = enrich_obs_row_from_game(row, _get_g, cached_boss=None)
                    cached_ante[i] = cur_a
                else:
                    enrich_obs_row_from_game(row, _get_g, cached_boss=float(cached_boss[i]))

            if is_done:
                rplay_out[i].fill(0.0)
                round_start_counts[i].fill(0)
                prev_snap_key[i] = -1
            elif prev_type == 2:
                rplay_out[i].fill(0.0)
                round_start_counts[i] = read_hand_played_counts(_get_g())
            elif prev_type == 0 and row[1] > 0.5:
                cur_c = read_hand_played_counts(_get_g())
                rplay_out[i] = (cur_c > round_start_counts[i]).astype(np.float32)
            elif row[1] < 0.5:
                rplay_out[i].fill(0.0)

            if use_deck_feats and (is_done or prev_type in (-1, 0, 1, 2, 8, 11, 14, 22, SWAP_BUY_ATYPE)):
                compute_deck_feats(_get_g(), deckf_out[i])

            if capture_snaps and not is_done:
                cur_ph = 1 if row[0] > 0.5 else (2 if row[3] > 0.5 else 0)
                cur_key = cur_a * 200 + cur_r * 4 + cur_ph if cur_ph != 0 else -1
                if (
                    cur_ph != 0
                    and cur_key != int(prev_snap_key[i])
                    and snap_min_ante <= cur_a <= snap_max_ante
                    and len(snaps_out) < 2
                ):
                    snaps_out.append((cur_a, e._core.game().snapshot()))
                prev_snap_key[i] = cur_key

            n_p = pack_action_table_row(e._core.action_table(), apack_out[i])
            n_prim_arr[i] = n_p
            if use_swap_buy and row[3] > 0.5:
                n_tot = append_swap_buy_actions(_get_g(), row, apack_out[i], n_p)
            else:
                n_tot = n_p
            alen_out[i] = n_tot

        while True:
            msg = conn.recv()
            cmd = msg[0] if isinstance(msg, tuple) else msg
            if cmd == "reset":
                cached_ante.fill(-1)
                rplay_out.fill(0.0)
                deckf_out.fill(0.0)
                round_start_counts.fill(0)
                prev_snap_key.fill(-1)
                snaps: list[tuple[int, str]] = []
                for i in range(n_envs):
                    _reset_one(i, init_seed=seed_base + offset + i)
                    _write_row(i, -1, True, snaps)
                conn.send(snaps if snaps else None)
            elif cmd == "step":
                snaps = []
                for i, e in enumerate(envs):
                    a_idx = int(act_in[i])
                    pw = int(apack_out[i, a_idx])
                    pt = (pw >> 17) & 0x3F
                    _, r, tm, tr, info = step_env_with_swap_buy(e, a_idx, pw, int(n_prim_arr[i]))
                    rew_out[i] = r
                    hand_l10_out[i] = read_last_hand_log10(e.game) if pt == 0 else 0.0
                    done = tm or tr
                    done_out[i] = done
                    trunc_out[i] = tr
                    if done:
                        ep_ante_out[i] = int(info.get("balatro/ante_reached", 0))
                        ep_blinds_out[i] = int(info.get("balatro/rounds_beaten", 0))
                        ep_won_out[i] = bool(info.get("balatro/won", False))
                        _reset_one(i, init_seed=None)
                        cached_ante[i] = -1
                    else:
                        ep_ante_out[i] = 0
                        ep_blinds_out[i] = 0
                        ep_won_out[i] = False
                    _write_row(i, pt, done, snaps)
                conn.send(snaps if snaps else None)
            elif cmd == "close":
                for e in envs:
                    e.close()
                conn.send(True)
                break
    finally:
        for s in shms.values():
            s.close()


def _late_worker_main(
    worker_id: int,
    conn: Any,
    n_envs: int,
    seed_base: int,
    max_steps: int,
    reward_cfg: dict[str, Any] | None,
    enrich_pv: bool,
    use_swap_buy: bool,
    use_deck_feats: bool,
    end_on_win: bool,
    shm_names: dict[str, str],
    total_envs: int,
    offset: int,
    capture_endless_snaps: bool,
    snap_max_ante: int,
    archetype_snaps_path: str | None = None,
    archetype_prob: float = 0.0,
) -> None:
    """Go-Explore late-ante & Endless Frontier worker (ALSO streams higher Endless snapshots back!)."""
    shms = {k: shared_memory.SharedMemory(name=v) for k, v in shm_names.items()}
    try:
        obs_all = np.ndarray((total_envs, OBS_LEN), dtype=np.float32, buffer=shms["obs"].buf)
        apack_all = np.ndarray((total_envs, MAX_ACTIONS), dtype=np.int32, buffer=shms["apack"].buf)
        alen_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["alen"].buf)
        rplay_all = np.ndarray((total_envs, 12), dtype=np.float32, buffer=shms["rplay"].buf)
        deckf_all = np.ndarray((total_envs, DECK_FEAT_DIM), dtype=np.float32, buffer=shms["deckf"].buf)
        act_all = np.ndarray((total_envs,), dtype=np.int64, buffer=shms["act"].buf)
        rew_all = np.ndarray((total_envs,), dtype=np.float32, buffer=shms["rew"].buf)
        done_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["done"].buf)
        trunc_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["trunc"].buf)
        ep_ante_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["ep_ante"].buf)
        ep_blinds_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["ep_blinds"].buf)
        ep_won_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["ep_won"].buf)
        hand_l10_all = np.ndarray((total_envs,), dtype=np.float32, buffer=shms["hand_l10"].buf)

        sl = slice(offset, offset + n_envs)
        obs_out = obs_all[sl]
        apack_out = apack_all[sl]
        alen_out = alen_all[sl]
        rplay_out = rplay_all[sl]
        deckf_out = deckf_all[sl]
        act_in = act_all[sl]
        rew_out = rew_all[sl]
        done_out = done_all[sl]
        trunc_out = trunc_all[sl]
        ep_ante_out = ep_ante_all[sl]
        ep_blinds_out = ep_blinds_all[sl]
        ep_won_out = ep_won_all[sl]
        hand_l10_out = hand_l10_all[sl]

        rng = random.Random(seed_base + worker_id * 10_007)
        local_snaps: deque[str] = deque(maxlen=128)
        arch_snaps: list[str] = []
        if archetype_snaps_path and archetype_prob > 0.0:
            ap = Path(archetype_snaps_path)
            if ap.exists():
                arch_snaps = [str(item["snap"]) for item in json.loads(ap.read_text())]

        def _pick_snap() -> str | None:
            if arch_snaps and (not local_snaps or rng.random() < archetype_prob):
                return arch_snaps[rng.randrange(len(arch_snaps))]
            if not local_snaps:
                return None
            return local_snaps[rng.randrange(len(local_snaps))]

        envs = [
            BalatroGymnasiumEnv(
                adapter_factory=lambda: SnapshotAdapter(_pick_snap),
                reward_fn=make_reward_fn(reward_cfg),
                max_steps=max_steps,
                end_on_win=end_on_win,
                seed_prefix=f"wl{worker_id}_{i}",
            )
            for i in range(n_envs)
        ]

        n_prim_arr = np.zeros((n_envs,), dtype=np.int32)
        cached_ante = np.full((n_envs,), -1, dtype=np.int32)
        cached_boss = np.zeros((n_envs,), dtype=np.float32)
        round_start_counts = np.zeros((n_envs, 12), dtype=np.int32)
        prev_snap_key = np.full((n_envs,), -1, dtype=np.int32)

        def _write_row(
            i: int,
            obs_dict: dict[str, np.ndarray],
            prev_type: int,
            is_done: bool,
            snaps_out: list[tuple[int, str]],
        ) -> None:
            row = obs_out[i]
            _pack_obs_dict_row(obs_dict, row)
            np.nan_to_num(row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
            g = envs[i].game
            cur_a = int(round(float(row[10]) * 8.0))
            cur_r = int(round(float(row[11]) * 30.0))

            if enrich_pv:
                if row[2] > 0.5:
                    cached_ante[i] = -1
                    enrich_obs_row_from_game(row, lambda g=g: g, cached_boss=float(cached_boss[i]))
                elif cur_a != cached_ante[i] or is_done or prev_type == 21:
                    cached_boss[i] = enrich_obs_row_from_game(row, lambda g=g: g, cached_boss=None)
                    cached_ante[i] = cur_a
                else:
                    enrich_obs_row_from_game(row, lambda g=g: g, cached_boss=float(cached_boss[i]))

            if is_done:
                rplay_out[i].fill(0.0)
                round_start_counts[i].fill(0)
                prev_snap_key[i] = -1
            elif prev_type == 2:
                rplay_out[i].fill(0.0)
                round_start_counts[i] = read_hand_played_counts(g)
            elif prev_type == 0 and row[1] > 0.5:
                cur_c = read_hand_played_counts(g)
                rplay_out[i] = (cur_c > round_start_counts[i]).astype(np.float32)
            elif row[1] < 0.5:
                rplay_out[i].fill(0.0)

            if use_deck_feats and (is_done or prev_type in (-1, 0, 1, 2, 8, 11, 14, 22, SWAP_BUY_ATYPE)):
                compute_deck_feats(g, deckf_out[i])

            # Self-escalating Endless Frontier: late workers ALSO feed Ante >= 9 snapshots back!
            if capture_endless_snaps and not is_done and cur_a >= 9:
                cur_ph = 1 if row[0] > 0.5 else (2 if row[3] > 0.5 else 0)
                cur_key = cur_a * 200 + cur_r * 4 + cur_ph if cur_ph != 0 else -1
                if cur_ph != 0 and cur_key != int(prev_snap_key[i]) and len(snaps_out) < 1:
                    snaps_out.append((min(cur_a, snap_max_ante), g._g.snapshot()))
                prev_snap_key[i] = cur_key

            n_p = pack_factored_table_row(envs[i]._action_table, apack_out[i])
            n_prim_arr[i] = n_p
            if use_swap_buy and row[3] > 0.5:
                n_tot = append_swap_buy_actions(g, row, apack_out[i], n_p)
            else:
                n_tot = n_p
            alen_out[i] = n_tot

        while True:
            msg = conn.recv()
            cmd = msg[0] if isinstance(msg, tuple) else msg
            if cmd == "reset":
                cached_ante.fill(-1)
                rplay_out.fill(0.0)
                deckf_out.fill(0.0)
                round_start_counts.fill(0)
                prev_snap_key.fill(-1)
                snaps: list[tuple[int, str]] = []
                for i, e in enumerate(envs):
                    o, _ = e.reset(seed=seed_base + offset + i)
                    _write_row(i, o, -1, True, snaps)
                conn.send(None)
            elif cmd == "step":
                if isinstance(msg, tuple) and msg[1]:
                    for s in msg[1]:
                        local_snaps.append(s)

                snaps = []
                for i, e in enumerate(envs):
                    a_idx = int(act_in[i])
                    pw = int(apack_out[i, a_idx])
                    pt = (pw >> 17) & 0x3F
                    o, r, tm, tr, info = step_env_with_swap_buy(e, a_idx, pw, int(n_prim_arr[i]))
                    rew_out[i] = r
                    hand_l10_out[i] = read_last_hand_log10(e.game) if pt == 0 else 0.0
                    done = tm or tr
                    done_out[i] = done
                    trunc_out[i] = tr
                    if done:
                        ep_ante_out[i] = int(info.get("balatro/ante_reached", 0))
                        ep_blinds_out[i] = int(info.get("balatro/rounds_beaten", 0))
                        ep_won_out[i] = bool(info.get("balatro/won", False))
                        o, _ = e.reset()
                        cached_ante[i] = -1
                    else:
                        ep_ante_out[i] = 0
                        ep_blinds_out[i] = 0
                        ep_won_out[i] = False
                    _write_row(i, o, pt, done, snaps)
                conn.send(snaps if snaps else None)
            elif cmd == "close":
                for e in envs:
                    e.close()
                conn.send(True)
                break
    finally:
        for s in shms.values():
            s.close()


_GYM_MODE_TO_ID: dict[str, int] = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C": 5, "D_combo": 2, "D_death": 4}


def _focused_gym_worker_main(
    worker_id: int,
    conn: Any,
    n_envs: int,
    seed_base: int,
    gym_stage: str,
    tarot_packs_1b: int,
    tarot_packs_2b: int,
    shm_names: dict[str, str],
    total_envs: int,
    offset: int,
) -> None:
    """Dedicated worker running FocusedGyms (A1/A2 Joker Synergy, B1/B2 Tarot Deck-Fix, C Bridge)."""
    from src.ambition_brain.focused_gyms import FocusedGymEnv

    shms = {k: shared_memory.SharedMemory(name=v) for k, v in shm_names.items()}
    try:
        obs_all = np.ndarray((total_envs, OBS_LEN), dtype=np.float32, buffer=shms["obs"].buf)
        apack_all = np.ndarray((total_envs, MAX_ACTIONS), dtype=np.int32, buffer=shms["apack"].buf)
        alen_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["alen"].buf)
        rplay_all = np.ndarray((total_envs, 12), dtype=np.float32, buffer=shms["rplay"].buf)
        deckf_all = np.ndarray((total_envs, DECK_FEAT_DIM), dtype=np.float32, buffer=shms["deckf"].buf)
        act_all = np.ndarray((total_envs,), dtype=np.int64, buffer=shms["act"].buf)
        rew_all = np.ndarray((total_envs,), dtype=np.float32, buffer=shms["rew"].buf)
        done_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["done"].buf)
        trunc_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["trunc"].buf)
        ep_ante_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["ep_ante"].buf)
        ep_blinds_all = np.ndarray((total_envs,), dtype=np.int32, buffer=shms["ep_blinds"].buf)
        ep_won_all = np.ndarray((total_envs,), dtype=np.bool_, buffer=shms["ep_won"].buf)
        hand_l10_all = np.ndarray((total_envs,), dtype=np.float32, buffer=shms["hand_l10"].buf)

        sl = slice(offset, offset + n_envs)
        obs_out = obs_all[sl]
        apack_out = apack_all[sl]
        alen_out = alen_all[sl]
        rplay_out = rplay_all[sl]
        deckf_out = deckf_all[sl]
        act_in = act_all[sl]
        rew_out = rew_all[sl]
        done_out = done_all[sl]
        trunc_out = trunc_all[sl]
        ep_ante_out = ep_ante_all[sl]
        ep_blinds_out = ep_blinds_all[sl]
        ep_won_out = ep_won_all[sl]
        hand_l10_out = hand_l10_all[sl]

        gyms = [
            FocusedGymEnv(
                gym_stage=gym_stage,
                seed=seed_base + worker_id * 10007 + i * 97,
                tarot_packs_1b=tarot_packs_1b,
                tarot_packs_2b=tarot_packs_2b,
            )
            for i in range(n_envs)
        ]

        def _copy_out(i: int, g_env: FocusedGymEnv) -> None:
            obs_out[i] = g_env.obs_row
            apack_out[i].fill(0)
            apack_out[i, : g_env.k_tot] = g_env.apack[: g_env.k_tot]
            alen_out[i] = g_env.k_tot
            rplay_out[i] = g_env.rplay
            deckf_out[i] = g_env.deckf

        while True:
            msg = conn.recv()
            cmd = msg[0] if isinstance(msg, tuple) else msg
            if cmd == "reset":
                for i, g_env in enumerate(gyms):
                    g_env.reset()
                    _copy_out(i, g_env)
                conn.send(None)
            elif cmd == "step":
                for i, g_env in enumerate(gyms):
                    a_idx = int(act_in[i])
                    pw = int(apack_out[i, a_idx])
                    try:
                        r, done, info = g_env.step(a_idx, pw)
                    except Exception:
                        r, done, info = 0.0, True, {"mode": g_env.mode, "hand_l10": 0.0, "best_l10": 0.0, "b1_survived": False}
                    rew_out[i] = r
                    hand_l10_out[i] = float(info.get("hand_l10", 0.0))
                    done_out[i] = done
                    trunc_out[i] = False
                    if done:
                        # Encode best_l10*100 in ep_ante_out, mode_id in ep_blinds_out, b1_survived in ep_won_out
                        ep_ante_out[i] = int(round(float(info.get("best_l10", 0.0)) * 100.0))
                        ep_blinds_out[i] = _GYM_MODE_TO_ID.get(str(info.get("mode", "A1")), 1)
                        ep_won_out[i] = bool(info.get("b1_survived", False))
                        g_env.reset()
                    else:
                        ep_ante_out[i] = 0
                        ep_blinds_out[i] = 0
                        ep_won_out[i] = False
                    _copy_out(i, g_env)
                conn.send(None)
            elif cmd == "close":
                conn.send(True)
                break
    finally:
        for s in shms.values():
            s.close()


class ParallelBalatroVecEnv:
    """Multi-process SharedMemory vectorized Balatro env (Ambition v8)."""

    def __init__(
        self,
        num_envs: int = 256,
        num_workers: int = 8,
        env_threads_per_worker: int = 2,
        seed: int = 0,
        max_steps: int = 4000,
        reward_cfg: dict[str, Any] | None = None,
        enrich_pv: bool = True,
        late_ante_workers: int = 0,
        snap_min_ante: int = 4,
        snap_max_ante: int = 18,
        snap_pool_per_ante: int = 128,
        use_swap_buy: bool = False,
        use_deck_feats: bool = False,
        end_on_win: bool = True,
        combo_seeds_path: str | None = None,
        combo_seed_prob: float = 0.0,
        archetype_snaps_path: str | None = None,
        archetype_prob: float = 0.0,
        gym_workers: int = 0,
        gym_stage: str = "stage1",
        gym_tarot_packs_1b: int = 25,
        gym_tarot_packs_2b: int = 18,
    ) -> None:
        assert num_envs % num_workers == 0, "num_envs must be divisible by num_workers"
        assert 0 <= late_ante_workers + gym_workers < num_workers, "need at least 1 full-run worker"
        self.num_envs = num_envs
        self.num_workers = num_workers
        self.per_worker = num_envs // num_workers
        self.late_ante_workers = late_ante_workers
        self.gym_workers = gym_workers
        self.gym_stage = gym_stage
        self.snap_min_ante = snap_min_ante
        self.snap_max_ante = snap_max_ante
        self.end_on_win = end_on_win

        combo_seeds: list[str] | None = None
        if combo_seeds_path and combo_seed_prob > 0.0:
            p = Path(combo_seeds_path)
            if p.exists():
                combo_seeds = list(json.loads(p.read_text())["seeds"])

        half_w = max(1, num_workers // 2)
        late_h0 = late_ante_workers // 2
        late_h1 = late_ante_workers - late_h0
        gym_h0 = gym_workers // 2
        gym_h1 = gym_workers - gym_h0
        self.worker_is_late: list[bool] = []
        self.worker_is_gym: list[bool] = []
        for w in range(num_workers):
            if w < half_w:
                is_l = w >= half_w - late_h0
                is_g = (not is_l) and (w >= half_w - late_h0 - gym_h0)
            else:
                is_l = w >= num_workers - late_h1
                is_g = (not is_l) and (w >= num_workers - late_h1 - gym_h1)
            self.worker_is_late.append(is_l)
            self.worker_is_gym.append(is_g)

        self.is_late_env = np.zeros((num_envs,), dtype=np.bool_)
        self.is_gym_env = np.zeros((num_envs,), dtype=np.bool_)
        for w, (is_l, is_g) in enumerate(zip(self.worker_is_late, self.worker_is_gym)):
            if is_l:
                self.is_late_env[w * self.per_worker : (w + 1) * self.per_worker] = True
            if is_g:
                self.is_gym_env[w * self.per_worker : (w + 1) * self.per_worker] = True

        self._half_workers: tuple[list[int], list[int]] = (
            list(range(0, half_w)),
            list(range(half_w, num_workers)),
        )
        self._half_slices: tuple[slice, slice] = (
            slice(0, half_w * self.per_worker),
            slice(half_w * self.per_worker, num_envs),
        )

        self._snap_pools: dict[int, deque[str]] = {
            a: deque(maxlen=snap_pool_per_ante) for a in range(snap_min_ante, snap_max_ante + 1)
        }
        self._snap_rng = random.Random(seed + 99_991)
        self._snaps_captured_total = 0
        self._step_counter = 0

        specs = {
            "obs": ((num_envs, OBS_LEN), np.float32),
            "apack": ((num_envs, MAX_ACTIONS), np.int32),
            "alen": ((num_envs,), np.int32),
            "rplay": ((num_envs, 12), np.float32),
            "deckf": ((num_envs, DECK_FEAT_DIM), np.float32),
            "act": ((num_envs,), np.int64),
            "rew": ((num_envs,), np.float32),
            "done": ((num_envs,), np.bool_),
            "trunc": ((num_envs,), np.bool_),
            "ep_ante": ((num_envs,), np.int32),
            "ep_blinds": ((num_envs,), np.int32),
            "ep_won": ((num_envs,), np.bool_),
            "hand_l10": ((num_envs,), np.float32),
        }
        self._shms: dict[str, shared_memory.SharedMemory] = {}
        self._bufs: dict[str, np.ndarray] = {}
        shm_names: dict[str, str] = {}
        for k, (shape, dtype) in specs.items():
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            shm = shared_memory.SharedMemory(create=True, size=nbytes)
            self._shms[k] = shm
            self._bufs[k] = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            shm_names[k] = shm.name

        self.obs_flat = self._bufs["obs"]
        self.act_packed = self._bufs["apack"]
        self.act_len = self._bufs["alen"]
        self.round_played = self._bufs["rplay"]
        self.deck_feats = self._bufs["deckf"]
        self._act_in = self._bufs["act"]
        self.rewards = self._bufs["rew"]
        self.dones = self._bufs["done"]
        self.truncs = self._bufs["trunc"]
        self.ep_ante = self._bufs["ep_ante"]
        self.ep_blinds = self._bufs["ep_blinds"]
        self.ep_won = self._bufs["ep_won"]
        self.hand_log10 = self._bufs["hand_l10"]

        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        capture_snaps = late_ante_workers > 0
        for w in range(num_workers):
            parent_c, child_c = ctx.Pipe()
            if self.worker_is_gym[w]:
                p = ctx.Process(
                    target=_focused_gym_worker_main,
                    args=(
                        w,
                        child_c,
                        self.per_worker,
                        seed,
                        gym_stage,
                        gym_tarot_packs_1b,
                        gym_tarot_packs_2b,
                        shm_names,
                        num_envs,
                        w * self.per_worker,
                    ),
                    daemon=True,
                )
            elif self.worker_is_late[w]:
                p = ctx.Process(
                    target=_late_worker_main,
                    args=(
                        w,
                        child_c,
                        self.per_worker,
                        seed,
                        max_steps,
                        reward_cfg,
                        enrich_pv,
                        use_swap_buy,
                        use_deck_feats,
                        end_on_win,
                        shm_names,
                        num_envs,
                        w * self.per_worker,
                        not end_on_win,
                        snap_max_ante,
                        archetype_snaps_path,
                        archetype_prob,
                    ),
                    daemon=True,
                )
            else:
                p = ctx.Process(
                    target=_full_gym_worker_main,
                    args=(
                        w,
                        child_c,
                        self.per_worker,
                        seed,
                        max_steps,
                        reward_cfg,
                        enrich_pv,
                        use_swap_buy,
                        use_deck_feats,
                        end_on_win,
                        combo_seeds,
                        combo_seed_prob,
                        shm_names,
                        num_envs,
                        w * self.per_worker,
                        capture_snaps,
                        snap_min_ante,
                        snap_max_ante,
                    ),
                    daemon=True,
                )
            p.start()
            child_c.close()
            self._conns.append(parent_c)
            self._procs.append(p)
        self._closed = False

    def snap_pool_size(self) -> int:
        return sum(len(q) for q in self._snap_pools.values())

    def snap_pool_counts(self) -> dict[int, int]:
        return {a: len(q) for a, q in self._snap_pools.items() if len(q) > 0}

    def max_snap_ante(self) -> int:
        avail = [a for a, q in self._snap_pools.items() if len(q) > 0]
        return max(avail) if avail else 0

    def _sample_snaps_for_worker(self, k: int = 2) -> list[str] | None:
        base_avail = [a for a in range(self.snap_min_ante, min(8, self.snap_max_ante + 1)) if len(self._snap_pools.get(a, ())) > 0]
        endless_avail = [a for a in range(8, self.snap_max_ante + 1) if len(self._snap_pools.get(a, ())) > 0]
        if not base_avail and not endless_avail:
            return None
        out: list[str] = []
        for _ in range(k):
            # In Endless mode, sample 55% from Endless frontier (Ante 8+, weighted higher for frontier!)
            # and 45% from Ante 4-7 setup states (deck-fixing & SwapBuyJoker engine building).
            if endless_avail and (not base_avail or (not self.end_on_win and self._snap_rng.random() < 0.55)):
                # Higher antes on the Endless frontier get linearly higher weight!
                ew = [float(a - 6) for a in endless_avail]
                a = self._snap_rng.choices(endless_avail, weights=ew, k=1)[0]
            else:
                bw = [_SNAP_BASE_WEIGHTS.get(a, 0.25) for a in base_avail]
                a = self._snap_rng.choices(base_avail, weights=bw, k=1)[0]
            q = self._snap_pools[a]
            out.append(q[self._snap_rng.randrange(len(q))])
        return out

    def _ingest_snaps(self, res: Any) -> None:
        if not res:
            return
        for ante, snap in res:
            bucket = min(max(int(ante), self.snap_min_ante), self.snap_max_ante)
            if bucket in self._snap_pools:
                self._snap_pools[bucket].append(snap)
                self._snaps_captured_total += 1

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        for c in self._conns:
            c.send("reset")
        for c in self._conns:
            res = c.recv()
            if res is not None:
                self._ingest_snaps(res)
        return self.obs_flat, self.act_packed, self.act_len, self.round_played, self.deck_feats

    def start_step_half(self, half: int, actions_half: np.ndarray) -> None:
        sl = self._half_slices[half]
        self._act_in[sl] = actions_half
        push_now = self.late_ante_workers > 0 and (self._step_counter % 4 == 0)
        for w in self._half_workers[half]:
            if self.worker_is_late[w] and push_now:
                batch = self._sample_snaps_for_worker(k=2)
                self._conns[w].send(("step", batch))
            else:
                self._conns[w].send("step")
        if half == 1:
            self._step_counter += 1

    def finish_step_half(self, half: int) -> None:
        for w in self._half_workers[half]:
            res = self._conns[w].recv()
            if res is not None:
                self._ingest_snaps(res)

    def half_slice(self, half: int) -> slice:
        return self._half_slices[half]

    def step(self, actions: np.ndarray) -> tuple[Any, ...]:
        self._act_in[:] = actions
        push_now = self.late_ante_workers > 0 and (self._step_counter % 4 == 0)
        for w, c in enumerate(self._conns):
            if self.worker_is_late[w] and push_now:
                batch = self._sample_snaps_for_worker(k=2)
                c.send(("step", batch))
            else:
                c.send("step")
        self._step_counter += 1
        for c in self._conns:
            res = c.recv()
            if res is not None:
                self._ingest_snaps(res)
        return (
            self.obs_flat,
            self.act_packed,
            self.act_len,
            self.round_played,
            self.deck_feats,
            self.rewards,
            self.dones,
            self.truncs,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for c in self._conns:
            try:
                c.send("close")
            except Exception:
                pass
        for c in self._conns:
            try:
                c.recv()
            except Exception:
                pass
            c.close()
        for p in self._procs:
            p.join(timeout=5)
        for s in self._shms.values():
            try:
                s.close()
                s.unlink()
            except Exception:
                pass

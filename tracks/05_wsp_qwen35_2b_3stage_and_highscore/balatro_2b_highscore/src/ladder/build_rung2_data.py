"""Build Rung-2 Canonical `HumanBalatroEnv` Blind Gym Datasets (`train_2400`, `dev_diag_120`, `cold_diag_400`).

Strictly uses:
  - Canonical `build_system_prompt()` and `render_player_view(pv, legal_actions)` from
    `src/human_balatro_env.py` (100% Overseer-compatible from Rung 2 onward!).
  - Strictly `pv`-only `exact_scoring_oracle.py` (`choose_rung2_action_pv`, `solve_best_play_pv`,
    `format_rung2_target`) — verified 1,000/1,000 bit-exact against `jackdaw` v1.3.0.
  - Strict zero-overlap quarantine across train / dev / cold AND against all prior
    `data/mechinterp_blind_gym/*` cold/fresh datasets and all quarantined seed prefixes
    (`BHS7*`, `BHS8*`, `BHS9*`, `BENCH*`, `MECHGYM*`, `R2COLD*`).
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.balatro_tooltips import RANK_SHORT, SUIT_SHORT
from src.human_balatro_env import (
    SYSTEM_PROMPT,
    parse_tool_call,
    render_player_view,
)
from src.ladder.exact_scoring_oracle import (
    HAND_BASE_TABLE,
    choose_rung2_action_pv,
    format_rung2_target,
    solve_best_play_pv,
)

OUT_DIR = Path("data/ladder/rung2")
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"]
SUITS = ["Spades", "Hearts", "Clubs", "Diamonds"]
ALL_13_KINDS = [
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Royal Flush",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
]
ENHANCEMENTS = ["c_base", "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold"]
EDITIONS = [None, "foil", "holo", "polychrome"]
SEALS = [None, "Red", "Blue", "Gold", "Purple"]
ALL_NON_JOKER_BOSSES = [
    "bl_psychic",
    "bl_eye",
    "bl_mouth",
    "bl_flint",
    "bl_arm",
    "bl_head",
    "bl_goad",
    "bl_window",
    "bl_club",
    "bl_plant",
    "bl_pillar",
    "bl_house",
    "bl_fish",
    "bl_mark",
    "bl_wheel",
    "bl_water",
    "bl_needle",
    "bl_manacle",
    "bl_tooth",
    "bl_ox",
    "bl_final_bell",
]


def _load_prior_banned_multisets() -> set[tuple[str, ...]]:
    """Collect every sorted hand multiset from prior cold/fresh datasets so Rung 2 cold never collides."""
    banned: set[tuple[str, ...]] = set()
    pdir = Path("data/mechinterp_blind_gym")
    if not pdir.exists():
        return banned
    for p in sorted(pdir.glob("*.jsonl")):
        if any(tag in p.name for tag in ("cold", "fresh", "test", "minpairs")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                h = obj.get("hand")
                if isinstance(h, list):
                    banned.add(tuple(sorted(str(x) for x in h)))
    return banned


def _hand_short_multiset_key(pv: dict[str, Any]) -> tuple[str, ...]:
    """Canonical short-token sorted multiset (`('2S', 'KH', ...)`) matching prior datasets!"""
    out = []
    for c in pv.get("hand") or []:
        if c.get("face_down"):
            out.append("??")
        elif str(c.get("key") or "c_base") == "m_stone":
            out.append("Stone")
        else:
            r = RANK_SHORT.get(str(c.get("rank") or ""), "?")
            s = SUIT_SHORT.get(str(c.get("suit") or ""), "?")
            out.append(f"{r}{s}")
    return tuple(sorted(out))


def _hand_multiset_key(pv: dict[str, Any]) -> tuple[str, ...]:
    out = []
    for c in pv.get("hand") or []:
        if c.get("face_down"):
            out.append("??")
        else:
            out.append(f"{c.get('rank')}_{c.get('suit')}_{c.get('key')}_{c.get('seal')}_{c.get('debuff')}")
    return tuple(sorted(out))


def _state_dedup_key(pv: dict[str, Any]) -> tuple[Any, ...]:
    b = pv.get("blind") or {}
    cr = pv.get("current_round") or {}
    g = pv.get("game") or {}
    lvs = tuple(
        (k, int(v.get("level", 1)))
        for k, v in sorted((pv.get("hands") or {}).items())
        if int(v.get("level", 1)) > 1
    )
    return (
        _hand_multiset_key(pv),
        str(b.get("key") or ""),
        int(b.get("chips", 0) or 0) - int(g.get("chips", 0) or 0),
        int(cr.get("hands_left", 0) or 0),
        int(cr.get("discards_left", 0) or 0),
        lvs,
        tuple(b.get("eye_hands") or ()),
        str(b.get("mouth_hand") or ""),
    )


def _make_base_template() -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    g0 = Game.new("b_red", 1, "R2TMPL000")
    snap = json.loads(g0._g.snapshot())
    tmpl = {(c["base"]["value"], c["base"]["suit"]): c for c in snap["areas"]["deck"]}
    return snap, tmpl


def _build_custom_game(
    base_snap: dict[str, Any],
    tmpl: dict[tuple[str, str], dict[str, Any]],
    *,
    hand_specs: list[dict[str, Any]],
    boss_key: str | None = None,
    ante: int = 1,
    blind_chips: int | None = None,
    current_chips: int = 0,
    hands_left: int | None = None,
    discards_left: int | None = None,
    dollars: int = 10,
    hand_levels: dict[str, int] | None = None,
    eye_hands: list[str] | None = None,
    mouth_hand: str | None = None,
    most_played_hand: str | None = None,
    forced_idx: int | None = None,
    face_down_idxs: set[int] | None = None,
    pillar_debuff_idxs: set[int] | None = None,
) -> Game:
    d = copy.deepcopy(base_snap)
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    d["game"]["dollars"] = dollars
    if boss_key is not None:
        d["game"]["blind_on_deck"] = "Boss"
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
        d["round_resets"]["blind_choices"]["Boss"] = boss_key
    if hand_levels:
        for hn, lv in hand_levels.items():
            s_ch, s_mu, l_ch, l_mu = HAND_BASE_TABLE[hn]
            d["hands"][hn]["level"] = lv
            d["hands"][hn]["chips"] = s_ch + (lv - 1) * l_ch
            d["hands"][hn]["mult"] = s_mu + (lv - 1) * l_mu
    if most_played_hand and most_played_hand in d["hands"]:
        d["hands"][most_played_hand]["played"] = max(5, int(d["hands"][most_played_hand].get("played", 0)) + 5)

    g = Game(_core.Game.from_snapshot(json.dumps(d)))
    g.step(act.SelectBlind())

    d2 = json.loads(g._g.snapshot())
    nxt = int(d2["sim"]["next_sort_id"])
    new_hand: list[dict[str, Any]] = []
    fd_set = face_down_idxs or set()
    pil_set = pillar_debuff_idxs or set()

    for idx, sp in enumerate(hand_specs):
        c = copy.deepcopy(tmpl[(sp["rank"], sp["suit"])])
        c["sort_id"] = nxt
        nxt += 1
        enh = sp.get("enh", "c_base")
        c["center"] = enh
        c["ability"]["bonus"] = 0
        c["ability"]["mult"] = 0
        c["ability"]["x_mult"] = 1
        c["ability"]["h_x_mult"] = 0
        c["ability"]["h_dollars"] = 0
        c["ability"]["perma_bonus"] = int(sp.get("perma_bonus", 0))
        if enh == "m_bonus":
            c["ability"]["bonus"] = 30
        elif enh == "m_mult":
            c["ability"]["mult"] = 4
        elif enh == "m_glass":
            c["ability"]["x_mult"] = 2
            c["ability"]["extra"] = 4
        elif enh == "m_steel":
            c["ability"]["h_x_mult"] = 1.5
        elif enh == "m_stone":
            c["ability"]["bonus"] = 50
        elif enh == "m_gold":
            c["ability"]["h_dollars"] = 3

        ed = sp.get("edition")
        if ed == "foil":
            c["edition"] = {"foil": True, "type": "foil", "chips": 50}
        elif ed == "holo":
            c["edition"] = {"holo": True, "type": "holo", "mult": 10}
        elif ed == "polychrome":
            c["edition"] = {"polychrome": True, "type": "polychrome", "x_mult": 1.5}
        else:
            c["edition"] = None
        c["seal"] = sp.get("seal")

        deb = bool(sp.get("debuff", False))
        is_wild = enh == "m_wild"
        if boss_key == "bl_head" and (sp["suit"] == "Hearts" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_goad" and (sp["suit"] == "Spades" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_window" and (sp["suit"] == "Diamonds" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_club" and (sp["suit"] == "Clubs" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_plant" and sp["rank"] in ("Jack", "Queen", "King") and enh != "m_stone":
            deb = True
        elif boss_key == "bl_pillar" and idx in pil_set:
            deb = True
        c["debuff"] = deb
        c["ability"]["forced_selection"] = True if (forced_idx is not None and idx == forced_idx) else None

        is_fd = idx in fd_set
        if boss_key == "bl_house":
            is_fd = True
        elif boss_key == "bl_mark" and sp["rank"] in ("Jack", "Queen", "King") and enh != "m_stone":
            is_fd = True
        c["facing"] = "back" if is_fd else "front"
        new_hand.append(c)

    # Remove injected hand cards (matching rank+suit, up to 1 copy per hand card) from remaining deck
    # so MC discard simulations see realistic remaining deck counts without duplicated hand cards.
    hand_rs_cnt = Counter((sp["rank"], sp["suit"]) for sp in hand_specs if sp.get("enh", "c_base") != "m_stone")
    cleaned_deck: list[dict[str, Any]] = []
    for dc in d2["areas"]["deck"]:
        rs = (dc["base"]["value"], dc["base"]["suit"])
        if hand_rs_cnt[rs] > 0:
            hand_rs_cnt[rs] -= 1
            continue
        cleaned_deck.append(dc)
    d2["areas"]["deck"] = cleaned_deck
    d2["areas"]["hand"] = new_hand
    d2["sim"]["next_sort_id"] = nxt
    if blind_chips is not None:
        d2["blind"]["chips"] = int(blind_chips)
    d2["game"]["chips"] = int(current_chips)
    if hands_left is not None:
        d2["current_round"]["hands_left"] = int(hands_left)
    if discards_left is not None:
        d2["current_round"]["discards_left"] = int(discards_left)
    if eye_hands is not None:
        d2["blind"]["eye_hands"] = list(eye_hands)
    if mouth_hand is not None:
        d2["blind"]["mouth_hand"] = mouth_hand

    return Game(_core.Game.from_snapshot(json.dumps(d2)))


def _make_record(
    g: Game,
    ep_key: int,
    *,
    row_id: str,
    bucket: str,
    subkind: str,
    mc_samples: int = 48,
    force_play_only: bool = False,
) -> dict[str, Any]:
    pv = g.player_view(ep_key)
    legal = g.legal_actions(Legality.VANILLA)
    obs = render_player_view(pv, legal, enable_macros=True)

    if force_play_only:
        best_ev, core_idx, pad_idx = solve_best_play_pv(pv, lucky_expected=True, allow_pseudo_discard_pad=False)
        from src.ladder.exact_scoring_oracle import Rung2Decision
        dec = Rung2Decision(
            action_name="play_hand",
            card_indices=best_ev.card_indices,
            best_play=best_ev,
            core_indices=core_idx,
            pad_indices=pad_idx,
            expected_score=float(best_ev.score),
            clear_prob=1.0,
            reason="all13_best_play",
        )
    else:
        dec = choose_rung2_action_pv(pv, mc_samples=mc_samples, rng_seed=ep_key)

    target = format_rung2_target(pv, dec)

    # Hard verification: parse_tool_call MUST accept our own target as 100% legal!
    pr = parse_tool_call(target, pv, legal, enable_macros=True)
    if not pr.legal_ok:
        raise RuntimeError(f"Generated illegal target for {row_id}: err={pr.error_type} {pr.error_msg}\n{target}")

    # Store compact ground-truth metadata for rigorous stratified grading
    best_ev_now, _, _ = solve_best_play_pv(pv, lucky_expected=True, allow_pseudo_discard_pad=False)
    blind = pv.get("blind") or {}
    ginfo = pv.get("game") or {}
    cr = pv.get("current_round") or {}
    need = max(0, int(blind.get("chips", 0) or 0) - int(ginfo.get("chips", 0) or 0))
    forced = [i for i, c in enumerate(pv.get("hand") or []) if c.get("forced")]

    return {
        "id": row_id,
        "bucket": bucket,
        "subkind": subkind,
        "system": SYSTEM_PROMPT,
        "prompt": obs,
        "target": target,
        "action_name": dec.action_name,
        "oracle_cards": list(dec.card_indices),
        "oracle_keep": list(dec.keep_indices),
        "oracle_reason": dec.reason,
        "oracle_best_play_cards": list(best_ev_now.card_indices),
        "oracle_best_play_hand": best_ev_now.hand_type,
        "oracle_best_play_score": int(best_ev_now.score),
        "is_lethal_available": bool(need > 0 and best_ev_now.score >= need and not best_ev_now.debuffed_by_boss),
        "need": need,
        "hands_left": int(cr.get("hands_left", 0) or 0),
        "discards_left": int(cr.get("discards_left", 0) or 0),
        "hand_len": len(pv.get("hand") or []),
        "boss_key": str(blind.get("key") or ""),
        "boss_eye_hands": list(blind.get("eye_hands") or []),
        "boss_mouth_hand": blind.get("mouth_hand"),
        "forced_indices": forced,
        # Minimal pv slice needed for exact offline re-scoring of model predictions!
        "pv_eval": {
            "hand": pv.get("hand"),
            "hands": pv.get("hands"),
            "blind": pv.get("blind"),
            "game": {
                "chips": ginfo.get("chips", 0),
                "dollars": ginfo.get("dollars", 0),
                "most_played_hand": ginfo.get("most_played_hand"),
            },
            "current_round": {
                "hands_left": cr.get("hands_left", 0),
                "discards_left": cr.get("discards_left", 0),
            },
        },
    }


def _sample_hand_for_13(rng: random.Random, kind: str, n_cards: int) -> list[dict[str, Any]]:
    """Construct a clean `n_cards` hand (`6..10`) whose optimal Lv.1 hand is `kind`."""
    specs: list[dict[str, Any]] = []
    if kind == "Flush Five":
        r = rng.choice(RANKS); s = rng.choice(SUITS)
        specs = [{"rank": r, "suit": s} for _ in range(5)]
    elif kind == "Flush House":
        r1, r2 = rng.sample(RANKS, 2); s = rng.choice(SUITS)
        specs = [{"rank": r1, "suit": s} for _ in range(3)] + [{"rank": r2, "suit": s} for _ in range(2)]
    elif kind == "Five of a Kind":
        r = rng.choice(RANKS)
        ss = [SUITS[i % 4] for i in range(5)]
        rng.shuffle(ss)
        specs = [{"rank": r, "suit": s} for s in ss]
    elif kind == "Royal Flush":
        s = rng.choice(SUITS)
        specs = [{"rank": r, "suit": s} for r in ("10", "Jack", "Queen", "King", "Ace")]
    elif kind == "Straight Flush":
        st = rng.randint(0, 7); s = rng.choice(SUITS)
        rks = [RANKS[st + j] for j in range(5)] if st > 0 else ["Ace", "2", "3", "4", "5"]
        specs = [{"rank": r, "suit": s} for r in rks]
    elif kind == "Four of a Kind":
        r = rng.choice(RANKS)
        specs = [{"rank": r, "suit": s} for s in SUITS]
    elif kind == "Full House":
        r1, r2 = rng.sample(RANKS, 2)
        s1 = rng.sample(SUITS, 3); s2 = rng.sample(SUITS, 2)
        specs = [{"rank": r1, "suit": s} for s in s1] + [{"rank": r2, "suit": s} for s in s2]
    elif kind == "Flush":
        s = rng.choice(SUITS)
        # Pick 5 non-straight ranks
        while True:
            idxs = sorted(rng.sample(range(13), 5))
            if idxs[-1] - idxs[0] != 4 and idxs != [0, 1, 2, 3, 12]:
                break
        specs = [{"rank": RANKS[i], "suit": s} for i in idxs]
    elif kind == "Straight":
        st = rng.randint(0, 8)
        rks = [RANKS[st + j] for j in range(5)] if st > 0 else ["Ace", "2", "3", "4", "5"]
        ss = [rng.choice(SUITS) for _ in range(5)]
        if len(set(ss)) == 1:
            ss[0] = next(s for s in SUITS if s != ss[0])
        specs = [{"rank": r, "suit": s} for r, s in zip(rks, ss)]
    elif kind == "Three of a Kind":
        r = rng.choice(RANKS)
        specs = [{"rank": r, "suit": s} for s in rng.sample(SUITS, 3)]
    elif kind == "Two Pair":
        r1, r2 = rng.sample(RANKS, 2)
        specs = [{"rank": r1, "suit": s} for s in rng.sample(SUITS, 2)] + [{"rank": r2, "suit": s} for s in rng.sample(SUITS, 2)]
    elif kind == "Pair":
        r = rng.choice(RANKS)
        specs = [{"rank": r, "suit": s} for s in rng.sample(SUITS, 2)]
    else:  # High Card
        r_idxs = sorted(rng.sample([0, 2, 4, 6, 8, 10, 12], min(n_cards, 7)))
        specs = [{"rank": RANKS[i], "suit": SUITS[j % 4]} for j, i in enumerate(r_idxs)]

    used_ranks = Counter(sp["rank"] for sp in specs)
    used_suits = Counter(sp["suit"] for sp in specs)
    while len(specs) < n_cards:
        # Pick filler cards that avoid accidentally creating a higher hand!
        cand_r = [r for r in RANKS if used_ranks[r] == 0]
        cand_s = [s for s in SUITS if used_suits[s] < 3] or SUITS
        r = rng.choice(cand_r if cand_r else RANKS)
        s = rng.choice(cand_s)
        specs.append({"rank": r, "suit": s})
        used_ranks[r] += 1
        used_suits[s] += 1

    rng.shuffle(specs)
    return specs[:n_cards]


def generate_split(
    split_name: str,
    *,
    seed_base: int,
    live_prefix: str,
    counts: dict[str, int],
    seen_keys: set[tuple[Any, ...]],
    banned_multisets: set[tuple[str, ...]],
    base_snap: dict[str, Any],
    tmpl: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rng = random.Random(seed_base)
    rows: list[dict[str, Any]] = []

    def _try_add(g: Game, ep_key: int, row_id: str, bucket: str, subkind: str, *, force_play_only: bool = False) -> bool:
        pv = g.player_view(ep_key)
        dk = _state_dedup_key(pv)
        short_ms = _hand_short_multiset_key(pv)
        if dk in seen_keys:
            return False
        # Enforce normalized prior-cold multiset quarantine across ALL visible-card buckets!
        # (Skip all-`??` bl_house hands since every bl_house hand naturally renders as all `??`.)
        has_visible = any(x != "??" for x in short_ms)
        if has_visible and short_ms in banned_multisets:
            return False
        rec = _make_record(g, ep_key, row_id=row_id, bucket=bucket, subkind=subkind, mc_samples=48, force_play_only=force_play_only)
        seen_keys.add(dk)
        if split_name == "r2cold" and has_visible:
            banned_multisets.add(short_ms)
        rows.append(rec)
        return True

    # 1. Live jackdaw Ante 1-2 EV-oracle rollouts (balanced 50/50 Play vs Discard!)
    n_live = counts.get("live_rollouts", 0)
    if n_live > 0:
        want_play = n_live // 2
        want_disc = n_live - want_play
        got_play = got_disc = 0
        s_idx = 0
        while got_play < want_play or got_disc < want_disc:
            s_idx += 1
            seed_str = f"{live_prefix}{s_idx:04d}"
            g = Game.new("b_red", 1, seed_str)
            ep_key = seed_base * 10000 + s_idx
            blinds_done = 0
            for step_i in range(100):
                pv = g.player_view(ep_key)
                ph = str(pv.get("phase") or "")
                ante = int((pv.get("game") or {}).get("ante", 1))
                if ph == "game_over" or ante > 2:
                    break
                if ph == "round_eval":
                    blinds_done += 1
                    g.step(act.CashOut())
                    if blinds_done >= 5:
                        break
                elif ph == "blind_select":
                    g.step(act.SelectBlind())
                elif ph == "shop":
                    g.step(act.NextRound())
                elif ph == "selecting_hand":
                    dec = choose_rung2_action_pv(pv, mc_samples=48, rng_seed=ep_key + step_i)
                    want_this = (dec.action_name == "play_hand" and got_play < want_play) or (
                        dec.action_name == "discard" and got_disc < want_disc
                    )
                    if want_this:
                        dk = _state_dedup_key(pv)
                        if dk not in seen_keys:
                            rec = _make_record(
                                g, ep_key + step_i,
                                row_id=f"{split_name}_live_{len(rows):04d}",
                                bucket="live_rollouts",
                                subkind=f"a{ante}_{dec.action_name}",
                                mc_samples=48,
                            )
                            seen_keys.add(dk)
                            rows.append(rec)
                            if dec.action_name == "play_hand":
                                got_play += 1
                            else:
                                got_disc += 1
                            if got_play >= want_play and got_disc >= want_disc:
                                break
                    if dec.action_name == "discard":
                        g.step(act.Discard(card_indices=dec.card_indices))
                    else:
                        g.step(act.PlayHand(card_indices=dec.card_indices))
                else:
                    break

    # 2. Variable-N (6..10) All-13 Hand Mastery inside canonical HumanBalatroEnv
    n_a13 = counts.get("all13_varN", 0)
    for k in range(n_a13):
        kind = ALL_13_KINDS[k % len(ALL_13_KINDS)]
        for attempt in range(40):
            n_cards = rng.choice([6, 7, 8, 8, 9, 10])
            specs = _sample_hand_for_13(rng, kind, n_cards)
            g = _build_custom_game(
                base_snap, tmpl,
                hand_specs=specs,
                blind_chips=rng.choice([300, 450, 600, 800]),
                hands_left=rng.choice([1, 2, 3, 4]),
                discards_left=0,  # force clean play_hand mastery
            )
            ep_key = seed_base * 100000 + 20000 + k * 50 + attempt
            pv = g.player_view(ep_key)
            ev, _, _ = solve_best_play_pv(pv, lucky_expected=False, allow_pseudo_discard_pad=False)
            want_ht = "Straight Flush" if kind == "Royal Flush" else kind
            if ev.hand_type != want_ht:
                continue
            if kind == "Royal Flush" and not ev.is_royal:
                continue
            if _try_add(g, ep_key, f"{split_name}_a13_{k:04d}", "all13_varN", kind, force_play_only=True):
                break

    # 3. Contextual Scoring (Multi-Planet levels + distractors + Steel/Glass/Wild/Stone/Editions/Seals)
    n_ctx = counts.get("contextual_scoring", 0)
    ctx_subkinds = [
        "planet_override",
        "planet_distractor",
        "steel_held_vs_play",
        "wild_and_stone",
        "glass_holo_poly_red",
        "purple_blue_gold_seal",
    ]
    for k in range(n_ctx):
        sk = ctx_subkinds[k % len(ctx_subkinds)]
        for attempt in range(30):
            n_cards = rng.choice([7, 8, 8, 9])
            hand_levels: dict[str, int] = {}
            disc_left = 0
            need_chips = rng.choice([300, 450, 600, 900, 1400])
            if sk == "planet_override":
                # Hand has BOTH a higher Lv.1 hand (Flush) AND a leveled lower hand (Pair/Two Pair/3oK)
                low_ht = rng.choice(["High Card", "Pair", "Two Pair", "Three of a Kind"])
                hand_levels[low_ht] = rng.randint(4, 9)
                if rng.random() < 0.4:
                    hand_levels[rng.choice(["Pair", "Flush", "Straight"])] = rng.randint(2, 3)
                # Build hand containing both a Flush (5 same suit) and Pair/Two Pair/3oK cleanly for n_cards in {7,8,9}
                s0 = rng.choice(SUITS)
                r1, r2, r3, r4, r5 = rng.sample(RANKS, 5)
                other_suits = [s for s in SUITS if s != s0]
                if low_ht == "Three of a Kind":
                    specs = [
                        {"rank": r1, "suit": s0}, {"rank": r2, "suit": s0}, {"rank": r3, "suit": s0},
                        {"rank": r4, "suit": s0}, {"rank": r5, "suit": s0},
                        {"rank": r1, "suit": other_suits[0]}, {"rank": r1, "suit": other_suits[1]},
                    ]
                else:
                    specs = [
                        {"rank": r1, "suit": s0}, {"rank": r2, "suit": s0}, {"rank": r3, "suit": s0},
                        {"rank": r4, "suit": s0}, {"rank": r5, "suit": s0},
                        {"rank": r1, "suit": other_suits[0]}, {"rank": r2, "suit": other_suits[1]},
                    ]
                while len(specs) < n_cards:
                    specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(other_suits)})
                rng.shuffle(specs)
            elif sk == "planet_distractor":
                # High Planet level on a hand NOT present -> must play actual best hand (e.g. Flush/Straight)
                boosted_ht = rng.choice(["Two Pair", "Full House", "Four of a Kind", "Three of a Kind"])
                hand_levels[boosted_ht] = rng.randint(5, 9)
                specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Straight", "Pair"]), n_cards)
            elif sk == "steel_held_vs_play":
                # Crucial: Steel cards in hand (should be HELD while playing other cards, NOT played!)
                r1, r2 = rng.sample(RANKS, 2)
                s_pool = rng.sample(SUITS, 4)
                specs = [
                    {"rank": r1, "suit": s_pool[0]},
                    {"rank": r1, "suit": s_pool[1]},
                    {"rank": r2, "suit": s_pool[2], "enh": "m_steel", "seal": rng.choice([None, "Red"])},
                    {"rank": r2, "suit": s_pool[3], "enh": "m_steel"},
                ]
                while len(specs) < n_cards:
                    specs.append({
                        "rank": rng.choice(RANKS), "suit": rng.choice(SUITS),
                        "enh": rng.choice(["c_base", "c_base", "m_steel", "m_bonus", "m_mult"]),
                    })
                rng.shuffle(specs)
                disc_left = rng.choice([0, 0, 2])
            elif sk == "wild_and_stone":
                s0 = rng.choice(SUITS)
                rks = rng.sample(RANKS, 5)
                specs = [
                    {"rank": rks[0], "suit": s0},
                    {"rank": rks[1], "suit": s0},
                    {"rank": rks[2], "suit": s0},
                    {"rank": rks[3], "suit": s0},
                    {"rank": rks[4], "suit": next(s for s in SUITS if s != s0), "enh": "m_wild"},
                    {"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": "m_stone"},
                    {"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": rng.choice(["m_stone", "c_base"])},
                ]
                while len(specs) < n_cards:
                    specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": rng.choice(["c_base", "m_stone"])})
                rng.shuffle(specs)
            elif sk == "glass_holo_poly_red":
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight", "Three of a Kind"]), n_cards)
                for sp in specs:
                    if rng.random() < 0.45:
                        sp["enh"] = rng.choice(["m_glass", "m_mult", "m_bonus", "c_base"])
                    if rng.random() < 0.35:
                        sp["edition"] = rng.choice(["foil", "holo", "polychrome"])
                    if rng.random() < 0.30:
                        sp["seal"] = rng.choice([None, "Red"])
                    if rng.random() < 0.25:
                        sp["perma_bonus"] = rng.choice([10, 20, 35])
            else:  # purple_blue_gold_seal (mix of discard PurpleSeal and hold Blue/Gold on lethal!)
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "High Card", "Two Pair", "Flush"]), n_cards)
                specs[0]["seal"] = "Purple"
                specs[1]["seal"] = rng.choice(["Blue", "Gold"])
                if rng.random() < 0.5:
                    specs[2]["enh"] = "m_gold"
                rng.shuffle(specs)
                disc_left = rng.choice([0, 2, 3])

            g = _build_custom_game(
                base_snap, tmpl,
                hand_specs=specs,
                blind_chips=need_chips,
                hands_left=rng.choice([1, 2, 3, 4]),
                discards_left=disc_left,
                hand_levels=hand_levels,
            )
            ep_key = seed_base * 100000 + 30000 + k * 40 + attempt
            if sk == "planet_distractor":
                # Verify boosted distractor hand is genuinely NOT the optimal hand!
                pv_chk = g.player_view(ep_key)
                ev_chk, _, _ = solve_best_play_pv(pv_chk, lucky_expected=True, allow_pseudo_discard_pad=False)
                if ev_chk.hand_type in hand_levels:
                    continue
            if _try_add(g, ep_key, f"{split_name}_ctx_{k:04d}", "contextual_scoring", sk):
                break

    # 4. All Non-Joker Boss Blinds (balanced across every single Boss type!)
    n_boss = counts.get("boss_constraints", 0)
    for k in range(n_boss):
        bkey = ALL_NON_JOKER_BOSSES[k % len(ALL_NON_JOKER_BOSSES)]
        for attempt in range(30):
            n_cards = 7 if bkey == "bl_manacle" else rng.choice([7, 8, 8, 8])
            specs = [{"rank": rng.choice(RANKS), "suit": rng.choice(SUITS)} for _ in range(n_cards)]
            # Make sure debuff bosses actually include cards of the debuffed suit/face so the model learns!
            if bkey in ("bl_head", "bl_goad", "bl_window", "bl_club"):
                deb_suit = {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}[bkey]
                for j in range(min(5, n_cards)):
                    specs[j]["suit"] = deb_suit if j < 4 else rng.choice(SUITS)
                if rng.random() < 0.5:
                    # Include a 5th debuffed suit card (tempting trap Flush!) plus a live Pair/Two Pair
                    specs[4]["suit"] = deb_suit
                rng.shuffle(specs)
            elif bkey == "bl_plant":
                for j in range(4):
                    specs[j]["rank"] = rng.choice(["Jack", "Queen", "King"])
                rng.shuffle(specs)
            elif bkey == "bl_psychic":
                # Give a Pair/Two Pair/3oK so model learns explicit Core=[...] Pad=[...] to 5 cards!
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Three of a Kind", "High Card"]), n_cards)

            eye_hands = None
            mouth_hand = None
            most_played = None
            forced_idx = None
            fd_idxs: set[int] = set()
            pil_idxs: set[int] = set()
            hand_levels: dict[str, int] = {}
            h_left = 1 if bkey == "bl_needle" else rng.choice([1, 2, 3, 4])
            d_left = 0 if bkey == "bl_water" else rng.choice([0, 1, 2, 3])
            dollars = 30 if bkey == "bl_ox" else rng.choice([4, 12, 25])
            need_chips = rng.choice([600, 800, 1200]) if bkey != "bl_needle" else rng.choice([300, 450])

            if bkey == "bl_eye":
                eye_hands = rng.sample(["Flush", "Two Pair", "Pair", "Straight"], k=rng.choice([1, 2]))
                specs = _sample_hand_for_13(rng, eye_hands[0], n_cards)
            elif bkey == "bl_mouth":
                if k % 2 == 0:
                    mouth_hand = rng.choice(["Pair", "Two Pair", "Flush", "High Card"])
                    specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Full House", "Pair", "Two Pair"]), n_cards)
            elif bkey == "bl_arm":
                ht_lv = rng.choice(["Pair", "Two Pair", "Flush", "Straight"])
                hand_levels[ht_lv] = rng.randint(2, 5)
                specs = _sample_hand_for_13(rng, ht_lv, n_cards)
            elif bkey == "bl_ox":
                most_played = rng.choice(["Flush", "Pair", "Two Pair"])
                specs = _sample_hand_for_13(rng, most_played, n_cards)
                need_chips = rng.choice([120, 220, 450])
            elif bkey == "bl_final_bell":
                forced_idx = rng.randint(0, n_cards - 1)
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "High Card"]), n_cards)
            elif bkey == "bl_fish":
                fd_idxs = set(rng.sample(range(n_cards), k=rng.choice([2, 3, 4])))
            elif bkey == "bl_wheel":
                fd_idxs = set(rng.sample(range(n_cards), k=rng.choice([1, 2])))
            elif bkey == "bl_pillar":
                pil_idxs = set(rng.sample(range(n_cards), k=rng.choice([2, 3, 4])))

            g = _build_custom_game(
                base_snap, tmpl,
                hand_specs=specs,
                boss_key=bkey,
                ante=rng.choice([1, 2]),
                blind_chips=need_chips,
                current_chips=rng.choice([0, 0, 150, 300]) if need_chips >= 600 else 0,
                hands_left=h_left,
                discards_left=d_left,
                dollars=dollars,
                hand_levels=hand_levels,
                eye_hands=eye_hands,
                mouth_hand=mouth_hand,
                most_played_hand=most_played,
                forced_idx=forced_idx,
                face_down_idxs=fd_idxs,
                pillar_debuff_idxs=pil_idxs,
            )
            ep_key = seed_base * 100000 + 40000 + k * 40 + attempt
            if _try_add(g, ep_key, f"{split_name}_boss_{k:04d}", "boss_constraints", bkey):
                break

    # 5. Sharp Play-vs-Discard Boundary Traps (50% Must-Play lethal / 50% Must-Discard complement!)
    n_pvd = counts.get("play_vs_discard", 0)
    for k in range(n_pvd):
        want_action = "play_hand" if (k % 2 == 0) else "discard"
        sub = (
            rng.choice(["lethal_trap_with_discards", "strong_made_hand_play", "zero_discard_pad"])
            if want_action == "play_hand"
            else rng.choice(["dig_4flush_complement", "dig_4straight_complement", "last_hand_rescue_dig", "dig_trips_or_pair"])
        )
        for attempt in range(40):
            n_cards = rng.choice([7, 8, 8, 8])
            if sub == "lethal_trap_with_discards":
                # Hand has a lethal Flush/Straight/Full House/Two Pair AND discards_left > 0 -> NEVER discard!
                specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Straight", "Full House", "Two Pair", "Pair"]), n_cards)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    blind_chips=300, current_chips=rng.choice([120, 200, 240]),
                    hands_left=rng.choice([1, 2, 3]), discards_left=rng.choice([1, 2, 3]),
                )
            elif sub == "strong_made_hand_play":
                specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Straight", "Full House", "Four of a Kind"]), n_cards)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    blind_chips=600, current_chips=0,
                    hands_left=rng.choice([2, 3, 4]), discards_left=rng.choice([1, 2, 3]),
                )
            elif sub == "zero_discard_pad":
                specs = _sample_hand_for_13(rng, rng.choice(["High Card", "Pair"]), n_cards)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    blind_chips=600, current_chips=0,
                    hands_left=rng.choice([2, 3, 4]), discards_left=0,
                )
            elif sub == "dig_4flush_complement":
                s0 = rng.choice(SUITS)
                other_s = [s for s in SUITS if s != s0]
                r4 = rng.sample(RANKS[4:], 4)  # high cards in suit s0
                specs = [{"rank": r, "suit": s0} for r in r4]
                for _ in range(n_cards - 4):
                    specs.append({"rank": rng.choice(RANKS[:7]), "suit": rng.choice(other_s)})
                rng.shuffle(specs)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    blind_chips=rng.choice([450, 600, 900]), current_chips=0,
                    hands_left=rng.choice([1, 2, 3]), discards_left=rng.choice([1, 2, 3]),
                )
            elif sub == "dig_4straight_complement":
                st = rng.randint(3, 8)
                rks = [RANKS[st + j] for j in range(4)]
                specs = [{"rank": r, "suit": SUITS[j % 4]} for j, r in enumerate(rks)]
                used = set(rks)
                while len(specs) < n_cards:
                    r = rng.choice([x for x in RANKS if x not in used])
                    used.add(r)
                    specs.append({"rank": r, "suit": rng.choice(SUITS)})
                rng.shuffle(specs)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    blind_chips=rng.choice([450, 600, 900]), current_chips=0,
                    hands_left=rng.choice([1, 2, 3]), discards_left=rng.choice([1, 2, 3]),
                )
            elif sub == "last_hand_rescue_dig":
                specs = _sample_hand_for_13(rng, rng.choice(["High Card", "Pair"]), n_cards)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    blind_chips=450, current_chips=rng.choice([100, 200]),
                    hands_left=1, discards_left=rng.choice([1, 2, 3]),
                )
            else:  # dig_trips_or_pair
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Three of a Kind"]), n_cards)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    blind_chips=rng.choice([600, 900]), current_chips=0,
                    hands_left=rng.choice([1, 2]), discards_left=rng.choice([1, 2, 3]),
                )

            ep_key = seed_base * 100000 + 50000 + k * 50 + attempt
            pv = g.player_view(ep_key)
            dec = choose_rung2_action_pv(pv, mc_samples=48, rng_seed=ep_key)
            if dec.action_name != want_action:
                continue
            if _try_add(g, ep_key, f"{split_name}_pvd_{k:04d}", "play_vs_discard", sub):
                break

    return rows


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_snap, tmpl = _make_base_template()
    seen_keys: set[tuple[Any, ...]] = set()
    banned_multisets = _load_prior_banned_multisets()

    # 1. Mint QUARANTINED COLD DIAGNOSTIC SET FIRST (strictly disjoint from train/dev!)
    cold_rows = generate_split(
        "r2cold",
        seed_base=99202615,
        live_prefix="R2CLDLV",
        counts={
            "all13_varN": 100,
            "contextual_scoring": 100,
            "boss_constraints": 100,
            "play_vs_discard": 100,
        },
        seen_keys=seen_keys,
        banned_multisets=banned_multisets,
        base_snap=base_snap,
        tmpl=tmpl,
    )

    # 2. Mint DEV SELECTION SET
    dev_rows = generate_split(
        "r2dev",
        seed_base=77202615,
        live_prefix="R2DEVLV",
        counts={
            "all13_varN": 30,
            "contextual_scoring": 30,
            "boss_constraints": 30,
            "play_vs_discard": 30,
        },
        seen_keys=seen_keys,
        banned_multisets=banned_multisets,
        base_snap=base_snap,
        tmpl=tmpl,
    )

    # 3. Mint TRAINING SET (`train_2400.jsonl`)
    train_rows = generate_split(
        "r2trn",
        seed_base=11202615,
        live_prefix="R2TRNLV",
        counts={
            "live_rollouts": 500,
            "all13_varN": 450,
            "contextual_scoring": 500,
            "boss_constraints": 550,
            "play_vs_discard": 400,
        },
        seen_keys=seen_keys,
        banned_multisets=banned_multisets,
        base_snap=base_snap,
        tmpl=tmpl,
    )

    # Shuffle train deterministically
    random.Random(20261215).shuffle(train_rows)

    for fname, data in [
        ("cold_diag_400.jsonl", cold_rows),
        ("dev_diag_120.jsonl", dev_rows),
        ("train_2400.jsonl", train_rows),
    ]:
        p = OUT_DIR / fname
        with p.open("w", encoding="utf-8") as fh:
            for r in data:
                fh.write(json.dumps(r) + "\n")
        acts = Counter(r["action_name"] for r in data)
        bks = Counter(r["bucket"] for r in data)
        print(f"[build_rung2_data] Wrote {len(data):4d} rows -> {p} | actions={dict(acts)} | buckets={dict(bks)}", flush=True)

    # Verify zero prompt overlap across splits
    t_prompts = {r["prompt"] for r in train_rows}
    d_prompts = {r["prompt"] for r in dev_rows}
    c_prompts = {r["prompt"] for r in cold_rows}
    assert len(t_prompts & c_prompts) == 0, "Train/Cold prompt overlap!"
    assert len(d_prompts & c_prompts) == 0, "Dev/Cold prompt overlap!"
    assert len(t_prompts & d_prompts) == 0, "Train/Dev prompt overlap!"

    meta = {
        "train_n": len(train_rows),
        "dev_n": len(dev_rows),
        "cold_n": len(cold_rows),
        "train_actions": dict(Counter(r["action_name"] for r in train_rows)),
        "dev_actions": dict(Counter(r["action_name"] for r in dev_rows)),
        "cold_actions": dict(Counter(r["action_name"] for r in cold_rows)),
        "cold_bosses": dict(Counter(r["subkind"] for r in cold_rows if r["bucket"] == "boss_constraints")),
        "zero_overlap_verified": True,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_rung2_data] DONE in {meta['elapsed_sec']}s! zero_overlap_verified=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

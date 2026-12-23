"""Build Rung-2 v2 Surgical Polish Dataset (`train_v2_polish_1800.jsonl`) + Reformatted Dev (`dev_diag_120_v2.jsonl`).

Strictly preserves quarantine:
  - `data/ladder/rung2/cold_diag_400.jsonl` is READ-ONLY and NEVER modified.
  - Every visible-card hand multiset in `cold_diag_400.jsonl`, `dev_diag_120.jsonl`, and all
    prior `data/mechinterp_blind_gym/*` cold/fresh files is banned from `train_v2_polish_1800.jsonl`.
  - Every state dedup key from `train_2400.jsonl`, `dev_diag_120.jsonl`, and `cold_diag_400.jsonl`
    is also excluded so all 1,800 polish rows are 100% fresh.
  - `dev_diag_120_v2.jsonl` preserves the EXACT same 120 states/prompts/oracle actions as
    `dev_diag_120.jsonl`, updating ONLY the `target` string to the v2 `Now=` / `Psychic(5cards)` /
    `Bell(FRC=i)` format so 0-SGD LOO NLL measures the v2 schema cleanly.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.human_balatro_env import parse_tool_call
from src.ladder.build_rung2_data import (
    ALL_13_KINDS,
    ALL_NON_JOKER_BOSSES,
    OUT_DIR,
    RANKS,
    SUITS,
    _build_custom_game,
    _hand_short_multiset_key,
    _load_prior_banned_multisets,
    _make_base_template,
    _make_record,
    _sample_hand_for_13,
    _state_dedup_key,
)
from src.ladder.exact_scoring_oracle import (
    Rung2Decision,
    choose_rung2_action_pv,
    format_rung2_target,
    score_play_pv,
    solve_best_play_pv,
)


def _reformat_dev_targets_v2(dev_in: Path, dev_out: Path) -> list[dict[str, Any]]:
    """Create `dev_diag_120_v2.jsonl` with identical states/prompts/oracle labels and v2 `Now=` targets."""
    rows = [json.loads(ln) for ln in dev_in.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_rows: list[dict[str, Any]] = []
    for r in rows:
        pv_eval = r["pv_eval"]
        hand = pv_eval.get("hand") or []
        d_left = int((pv_eval.get("current_round") or {}).get("discards_left", 0) or 0)
        legal: list[Any] = [act.PlayHand(card_indices=(0,))]
        if d_left > 0 and len(hand) > 0:
            legal.append(act.Discard(card_indices=(0,)))

        n_fd = sum(1 for c in hand if c.get("face_down"))
        if r["action_name"] == "play_hand":
            orc_cards = tuple(int(x) for x in r["oracle_cards"])
            ev = score_play_pv(pv_eval, orc_cards, lucky_expected=True)
            core = tuple(ev.scoring_indices)
            pad = tuple(i for i in orc_cards if i not in set(core))
            dec = Rung2Decision(
                action_name="play_hand",
                card_indices=orc_cards,
                best_play=ev,
                core_indices=core,
                pad_indices=pad,
                expected_score=float(ev.score),
                clear_prob=1.0,
                reason=str(r.get("oracle_reason") or "dev_play"),
            )
        else:
            orc_cards = tuple(int(x) for x in r["oracle_cards"])
            orc_keep = tuple(int(x) for x in r.get("oracle_keep") or [])
            if n_fd == len(hand):
                best_now = None
            else:
                best_now, _, _ = solve_best_play_pv(pv_eval, lucky_expected=True, allow_pseudo_discard_pad=False)
            dec = Rung2Decision(
                action_name="discard",
                card_indices=orc_cards,
                best_play=best_now,
                keep_indices=orc_keep,
                expected_score=0.0,
                clear_prob=0.0,
                reason=str(r.get("oracle_reason") or "dev_discard"),
            )

        new_target = format_rung2_target(pv_eval, dec)
        pr = parse_tool_call(new_target, pv_eval, legal, enable_macros=True)
        if not pr.legal_ok or pr.tool_name != r["action_name"]:
            raise RuntimeError(f"Reformatted dev target failed parse for {r['id']}: {pr}")
        if sorted(int(x) for x in (pr.arguments or {}).get("cards", [])) != sorted(int(x) for x in r["oracle_cards"]):
            raise RuntimeError(f"Reformatted dev target cards mismatch for {r['id']}")

        r2 = dict(r)
        r2["target"] = new_target
        out_rows.append(r2)

    with dev_out.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[build_rung2_v2] Wrote {len(out_rows)} reformatted dev rows -> {dev_out}", flush=True)
    return out_rows


def _load_quarantine_keys() -> tuple[set[tuple[Any, ...]], set[tuple[str, ...]], set[str]]:
    seen_keys: set[tuple[Any, ...]] = set()
    banned_ms = _load_prior_banned_multisets()
    banned_prompts: set[str] = set()

    for fname, ban_ms in (
        ("cold_diag_400.jsonl", True),
        ("dev_diag_120.jsonl", True),
        ("train_2400.jsonl", False),
    ):
        p = OUT_DIR / fname
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pv_e = r["pv_eval"]
            seen_keys.add(_state_dedup_key(pv_e))
            banned_prompts.add(r["prompt"])
            if ban_ms:
                ms = _hand_short_multiset_key(pv_e)
                if any(x != "??" for x in ms):
                    banned_ms.add(ms)
    return seen_keys, banned_ms, banned_prompts


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Reformat dev_diag_120 -> dev_diag_120_v2 (cold_diag_400 stays bit-for-bit untouched!)
    _reformat_dev_targets_v2(OUT_DIR / "dev_diag_120.jsonl", OUT_DIR / "dev_diag_120_v2.jsonl")

    base_snap, tmpl = _make_base_template()
    seen_keys, banned_ms, banned_prompts = _load_quarantine_keys()
    print(
        f"[build_rung2_v2] Loaded quarantine: seen_keys={len(seen_keys)} banned_ms={len(banned_ms)}",
        flush=True,
    )

    rng = random.Random(55202615)
    rows: list[dict[str, Any]] = []

    def _try_add(
        g: Game,
        ep_key: int,
        row_id: str,
        bucket: str,
        subkind: str,
        *,
        force_play_only: bool = False,
        want_action: str | None = None,
        require_pad: bool = False,
    ) -> bool:
        pv = g.player_view(ep_key)
        dk = _state_dedup_key(pv)
        short_ms = _hand_short_multiset_key(pv)
        if dk in seen_keys:
            return False
        has_vis = any(x != "??" for x in short_ms)
        if has_vis and short_ms in banned_ms:
            return False
        rec = _make_record(
            g,
            ep_key,
            row_id=row_id,
            bucket=bucket,
            subkind=subkind,
            mc_samples=48,
            force_play_only=force_play_only,
        )
        if rec["prompt"] in banned_prompts:
            return False
        if want_action is not None and rec["action_name"] != want_action:
            return False
        if require_pad and "Pad=[" not in rec["target"]:
            return False
        seen_keys.add(dk)
        banned_prompts.add(rec["prompt"])
        rows.append(rec)
        return True

    # ------------------------------------------------------------------
    # Bucket 1: Contextual Scoring (550 rows, dense on weak subkinds!)
    # ------------------------------------------------------------------
    ctx_plan: list[tuple[str, int]] = [
        ("steel_held_vs_play", 120),
        ("glass_holo_poly_red", 110),
        ("planet_override", 110),
        ("wild_and_stone", 90),
        ("planet_distractor", 60),
        ("purple_blue_gold_seal", 60),
    ]
    ctx_idx = 0
    for sk, count in ctx_plan:
        added = 0
        for k in range(count):
            for attempt in range(40):
                n_cards = rng.choice([7, 8, 8, 9])
                hand_levels: dict[str, int] = {}
                disc_left = 0
                need_chips = rng.choice([250, 300, 450, 600, 900, 1400])
                if sk == "steel_held_vs_play":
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
                            "rank": rng.choice(RANKS),
                            "suit": rng.choice(SUITS),
                            "enh": rng.choice(["c_base", "c_base", "m_steel", "m_mult", "m_bonus"]),
                        })
                    rng.shuffle(specs)
                    disc_left = rng.choice([0, 0, 1, 2])
                    need_chips = rng.choice([300, 450, 600, 900])
                elif sk == "glass_holo_poly_red":
                    specs = _sample_hand_for_13(
                        rng, rng.choice(["Pair", "Two Pair", "Two Pair", "Flush", "Straight", "Three of a Kind"]), n_cards
                    )
                    for sp in specs:
                        if rng.random() < 0.50:
                            sp["enh"] = rng.choice(["m_glass", "m_mult", "m_bonus", "c_base"])
                        if rng.random() < 0.40:
                            sp["edition"] = rng.choice(["foil", "holo", "polychrome"])
                        if rng.random() < 0.30:
                            sp["seal"] = rng.choice([None, "Red"])
                        if rng.random() < 0.25:
                            sp["perma_bonus"] = rng.choice([10, 20, 35])
                elif sk == "planet_override":
                    low_ht = rng.choice(["High Card", "Pair", "Two Pair", "Two Pair", "Three of a Kind"])
                    hand_levels[low_ht] = rng.randint(4, 9)
                    if rng.random() < 0.4:
                        hand_levels[rng.choice(["Pair", "Flush", "Straight"])] = rng.randint(2, 3)
                    s0 = rng.choice(SUITS)
                    r1, r2, r3, r4, r5 = rng.sample(RANKS, 5)
                    other_suits = [s for s in SUITS if s != s0]
                    if low_ht == "Three of a Kind":
                        specs = [
                            {"rank": r1, "suit": s0}, {"rank": r2, "suit": s0}, {"rank": r3, "suit": s0},
                            {"rank": r4, "suit": s0}, {"rank": r5, "suit": s0},
                            {"rank": r1, "suit": other_suits[0]}, {"rank": r1, "suit": other_suits[1]},
                        ]
                    elif low_ht == "Two Pair" and rng.random() < 0.5:
                        # Include 3oK + Pair (Full House / 3oK trap vs leveled Two Pair, like r2dev_ctx_0018!)
                        specs = [
                            {"rank": r1, "suit": s0}, {"rank": r1, "suit": other_suits[0]}, {"rank": r1, "suit": other_suits[1]},
                            {"rank": r2, "suit": s0}, {"rank": r2, "suit": other_suits[2]},
                            {"rank": r3, "suit": s0}, {"rank": r4, "suit": s0},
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
                elif sk == "wild_and_stone":
                    s0 = rng.choice(SUITS)
                    rks = rng.sample(RANKS, 5)
                    if k % 2 == 0:
                        # Pair + 2-3 Stones competing against Flush (like r2dev_ctx_0003!)
                        specs = [
                            {"rank": rks[0], "suit": s0}, {"rank": rks[0], "suit": next(s for s in SUITS if s != s0)},
                            {"rank": rks[1], "suit": s0}, {"rank": rks[2], "suit": s0},
                            {"rank": rks[3], "suit": s0, "enh": "m_wild"},
                            {"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": "m_stone"},
                            {"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": "m_stone"},
                        ]
                    else:
                        specs = [
                            {"rank": rks[0], "suit": s0}, {"rank": rks[1], "suit": s0},
                            {"rank": rks[2], "suit": s0}, {"rank": rks[3], "suit": s0},
                            {"rank": rks[4], "suit": next(s for s in SUITS if s != s0), "enh": "m_wild"},
                            {"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": "m_stone"},
                            {"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": rng.choice(["m_stone", "c_base"])},
                        ]
                    while len(specs) < n_cards:
                        specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": rng.choice(["c_base", "m_stone"])})
                    rng.shuffle(specs)
                elif sk == "planet_distractor":
                    boosted_ht = rng.choice(["Two Pair", "Full House", "Four of a Kind", "Three of a Kind"])
                    hand_levels[boosted_ht] = rng.randint(5, 9)
                    specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Straight", "Pair"]), n_cards)
                else:  # purple_blue_gold_seal
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "High Card", "Two Pair", "Flush", "Straight"]), n_cards)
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
                ep_key = 55100000 + ctx_idx * 50 + attempt
                if sk == "planet_distractor":
                    pv_chk = g.player_view(ep_key)
                    ev_chk, _, _ = solve_best_play_pv(pv_chk, lucky_expected=True, allow_pseudo_discard_pad=False)
                    if ev_chk.hand_type in hand_levels:
                        continue
                if _try_add(g, ep_key, f"r2v2_ctx_{ctx_idx:04d}", "contextual_scoring", sk):
                    ctx_idx += 1
                    added += 1
                    break
        print(f"  [ctx] {sk}: {added}/{count}", flush=True)

    # ------------------------------------------------------------------
    # Bucket 2: Boss Constraints (480 rows, weighted to sharp bosses!)
    # ------------------------------------------------------------------
    boss_counts: list[tuple[str, int]] = [
        ("bl_psychic", 80),
        ("bl_final_bell", 50),
        ("bl_eye", 50),
        ("bl_mouth", 40),
        ("bl_head", 24),
        ("bl_goad", 24),
        ("bl_window", 24),
        ("bl_club", 24),
        ("bl_plant", 24),
    ]
    other_bosses = [b for b in ALL_NON_JOKER_BOSSES if b not in {x[0] for x in boss_counts}]
    for j, b in enumerate(other_bosses):
        boss_counts.append((b, 12 if j < 8 else 11))  # 8*12 + 4*11 = 140 -> total 480

    boss_idx = 0
    for bkey, count in boss_counts:
        added = 0
        for k in range(count):
            for attempt in range(40):
                n_cards = 7 if bkey == "bl_manacle" else rng.choice([7, 8, 8, 8])
                specs = [{"rank": rng.choice(RANKS), "suit": rng.choice(SUITS)} for _ in range(n_cards)]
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
                req_pad = False
                want_act: str | None = None

                if bkey == "bl_psychic":
                    # 65% explicit Core+Pad 5-card play on Pair/TwoPair/3oK/HighCard/4oK!
                    if k < int(0.65 * count):
                        specs = _sample_hand_for_13(
                            rng, rng.choice(["Pair", "Two Pair", "Three of a Kind", "High Card", "Four of a Kind"]), n_cards
                        )
                        d_left = 0 if (k % 3 != 0) else rng.choice([1, 2])
                        need_chips = rng.choice([60, 120, 304, 600])
                        req_pad = True
                        want_act = "play_hand"
                    else:
                        specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight"]), n_cards)
                        d_left = rng.choice([1, 2, 3])
                elif bkey == "bl_final_bell":
                    forced_idx = rng.randint(0, n_cards - 1)
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Three of a Kind", "Flush", "High Card"]), n_cards)
                    d_left = 0 if (k % 2 == 0) else rng.choice([1, 2, 3])
                    want_act = "play_hand" if (k % 2 == 0) else None
                elif bkey == "bl_eye":
                    eye_hands = rng.sample(["Flush", "Two Pair", "Pair", "Straight"], k=rng.choice([1, 2]))
                    specs = _sample_hand_for_13(rng, eye_hands[0], n_cards)
                    # 70% D=0 so model MUST play a non-forbidden hand (never repeats forbidden Pair/Flush!)
                    d_left = 0 if (k < int(0.70 * count)) else rng.choice([1, 2])
                elif bkey == "bl_mouth":
                    if k % 3 != 0:
                        mouth_hand = rng.choice(["Pair", "Two Pair", "Flush", "High Card"])
                        specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Full House", "Pair", "Two Pair"]), n_cards)
                        d_left = 0 if (k % 2 == 0) else rng.choice([1, 2])
                elif bkey in ("bl_head", "bl_goad", "bl_window", "bl_club"):
                    deb_suit = {"bl_head": "Hearts", "bl_goad": "Spades", "bl_window": "Diamonds", "bl_club": "Clubs"}[bkey]
                    other_s = [s for s in SUITS if s != deb_suit]
                    if k % 3 == 0:
                        # Explicit Wheel Straight A-5-4-3-2 vs debuffed Flush trap (like r2dev_boss_0007!)
                        specs = [
                            {"rank": "Ace", "suit": deb_suit}, {"rank": "King", "suit": deb_suit},
                            {"rank": "Queen", "suit": deb_suit}, {"rank": "3", "suit": deb_suit},
                            {"rank": "2", "suit": deb_suit}, {"rank": "5", "suit": other_s[0]},
                            {"rank": "4", "suit": other_s[1]},
                        ]
                        while len(specs) < n_cards:
                            specs.append({"rank": rng.choice(RANKS), "suit": deb_suit})
                        rng.shuffle(specs)
                        d_left = 0
                    else:
                        for j in range(min(5, n_cards)):
                            specs[j]["suit"] = deb_suit if j < 4 else rng.choice(SUITS)
                        if rng.random() < 0.6:
                            specs[4]["suit"] = deb_suit
                        rng.shuffle(specs)
                elif bkey == "bl_plant":
                    for j in range(4):
                        specs[j]["rank"] = rng.choice(["Jack", "Queen", "King"])
                    rng.shuffle(specs)
                elif bkey == "bl_arm":
                    ht_lv = rng.choice(["Pair", "Two Pair", "Flush", "Straight"])
                    hand_levels[ht_lv] = rng.randint(2, 5)
                    specs = _sample_hand_for_13(rng, ht_lv, n_cards)
                elif bkey == "bl_ox":
                    most_played = rng.choice(["Flush", "Pair", "Two Pair"])
                    specs = _sample_hand_for_13(rng, most_played, n_cards)
                    need_chips = rng.choice([120, 220, 450])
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
                ep_key = 55200000 + boss_idx * 50 + attempt
                if _try_add(
                    g, ep_key, f"r2v2_boss_{boss_idx:04d}", "boss_constraints", bkey,
                    want_action=want_act, require_pad=req_pad,
                ):
                    boss_idx += 1
                    added += 1
                    break
        print(f"  [boss] {bkey}: {added}/{count}", flush=True)

    # ------------------------------------------------------------------
    # Bucket 3: Play vs Discard Boundary Traps (370 rows)
    # ------------------------------------------------------------------
    pvd_plan: list[tuple[str, str, int]] = [
        ("lethal_trap_tight_pair", "play_hand", 60),
        ("lethal_trap_with_discards", "play_hand", 60),
        ("strong_made_hand_play", "play_hand", 45),
        ("zero_discard_pad", "play_hand", 35),
        ("dig_4flush_complement", "discard", 50),
        ("dig_4straight_complement", "discard", 50),
        ("last_hand_rescue_dig", "discard", 35),
        ("dig_trips_or_pair", "discard", 35),
    ]
    pvd_idx = 0
    for sub, want_action, count in pvd_plan:
        added = 0
        for k in range(count):
            for attempt in range(45):
                n_cards = rng.choice([7, 8, 8, 8])
                if sub == "lethal_trap_tight_pair":
                    # Exact tight lethal boundary (`Need == best_score` or `best_score - 8` on Pair / Two Pair!)
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Pair", "Two Pair"]), n_cards)
                    g0 = _build_custom_game(base_snap, tmpl, hand_specs=specs, blind_chips=300, hands_left=2, discards_left=2)
                    ev0, _, _ = solve_best_play_pv(g0.player_view(1), lucky_expected=True, allow_pseudo_discard_pad=False)
                    exact_need = max(20, ev0.score - rng.choice([0, 0, 4, 10, 18]))
                    g = _build_custom_game(
                        base_snap, tmpl, hand_specs=specs,
                        blind_chips=300, current_chips=max(0, 300 - exact_need),
                        hands_left=rng.choice([1, 2, 3]), discards_left=rng.choice([1, 2, 3]),
                    )
                elif sub == "lethal_trap_with_discards":
                    specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Straight", "Full House", "Two Pair", "Three of a Kind"]), n_cards)
                    g = _build_custom_game(
                        base_snap, tmpl, hand_specs=specs,
                        blind_chips=300, current_chips=rng.choice([100, 160, 210]),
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
                    r4 = rng.sample(RANKS[4:], 4)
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
                    st = rng.randint(2, 8)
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
                else:
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Three of a Kind"]), n_cards)
                    g = _build_custom_game(
                        base_snap, tmpl, hand_specs=specs,
                        blind_chips=rng.choice([600, 900]), current_chips=0,
                        hands_left=rng.choice([1, 2]), discards_left=rng.choice([1, 2, 3]),
                    )
                ep_key = 55300000 + pvd_idx * 50 + attempt
                if _try_add(g, ep_key, f"r2v2_pvd_{pvd_idx:04d}", "play_vs_discard", sub, want_action=want_action):
                    pvd_idx += 1
                    added += 1
                    break
        print(f"  [pvd] {sub}: {added}/{count}", flush=True)

    # ------------------------------------------------------------------
    # Bucket 4: All-13 VarN + Two-Pair Contrast & Chain-Gap Distractors (200 rows)
    # ------------------------------------------------------------------
    a13_idx = 0
    for k in range(130):
        kind = ALL_13_KINDS[k % len(ALL_13_KINDS)]
        for attempt in range(40):
            n_cards = rng.choice([6, 7, 8, 8, 9, 10])
            specs = _sample_hand_for_13(rng, kind, n_cards)
            g = _build_custom_game(
                base_snap, tmpl, hand_specs=specs,
                blind_chips=rng.choice([300, 450, 600, 800]),
                hands_left=rng.choice([1, 2, 3, 4]), discards_left=0,
            )
            ep_key = 55400000 + a13_idx * 50 + attempt
            ev, _, _ = solve_best_play_pv(g.player_view(ep_key), lucky_expected=False, allow_pseudo_discard_pad=False)
            want_ht = "Straight Flush" if kind == "Royal Flush" else kind
            if ev.hand_type != want_ht or (kind == "Royal Flush" and not ev.is_royal):
                continue
            if _try_add(g, ep_key, f"r2v2_a13_{a13_idx:04d}", "all13_varN", kind, force_play_only=True):
                a13_idx += 1
                break

    # 35 Low-Rank Two Pair contrast rows (fixes MECHGYM20 t7/t8 Pair-instead-of-Two-Pair slip!)
    for k in range(35):
        for attempt in range(30):
            n_cards = rng.choice([7, 8, 8, 9])
            r1, r2 = rng.sample(RANKS[:8], 2)  # low-to-mid ranks (2..9)
            specs = [
                {"rank": r1, "suit": rng.sample(SUITS, 2)[0]}, {"rank": r1, "suit": rng.sample(SUITS, 2)[1]},
            ]
            s1 = rng.sample(SUITS, 2)
            s2 = rng.sample(SUITS, 2)
            specs = [
                {"rank": r1, "suit": s1[0]}, {"rank": r1, "suit": s1[1]},
                {"rank": r2, "suit": s2[0]}, {"rank": r2, "suit": s2[1]},
            ]
            used_r = {r1, r2}
            while len(specs) < n_cards:
                r = rng.choice([x for x in RANKS if x not in used_r])
                used_r.add(r)
                specs.append({"rank": r, "suit": rng.choice(SUITS)})
            rng.shuffle(specs)
            g = _build_custom_game(
                base_snap, tmpl, hand_specs=specs,
                blind_chips=rng.choice([300, 450]), current_chips=rng.choice([100, 160]),
                hands_left=rng.choice([1, 2]), discards_left=0,
            )
            ep_key = 55450000 + a13_idx * 40 + attempt
            ev, _, _ = solve_best_play_pv(g.player_view(ep_key), lucky_expected=False, allow_pseudo_discard_pad=False)
            if ev.hand_type != "Two Pair":
                continue
            if _try_add(g, ep_key, f"r2v2_a13_{a13_idx:04d}", "all13_varN", "Two Pair", force_play_only=True):
                a13_idx += 1
                break

    # 35 Flush-with-Chain-Gap & Wheel-Straight contrast rows (fixes r2dev_a13_0020 & wheel wrap!)
    for k in range(35):
        for attempt in range(30):
            n_cards = rng.choice([8, 9, 10])
            if k % 2 == 0:
                # Flush on 9-10 cards with a 1-rank gap (e.g. K-Q-[gap J]-10-9-8-7-6-5-4) -> must NOT hallucinate SF!
                s0 = rng.choice(SUITS)
                other_s = [s for s in SUITS if s != s0]
                gap_i = rng.randint(3, 9)  # missing rank index
                pool_i = [i for i in range(13) if i != gap_i]
                f5 = sorted(rng.sample(pool_i, 5))
                if f5[-1] - f5[0] == 4 or f5 == [0, 1, 2, 3, 12]:
                    continue
                specs = [{"rank": RANKS[i], "suit": s0} for i in f5]
                rest_i = [i for i in pool_i if i not in f5]
                for i in rest_i[: max(0, n_cards - 5)]:
                    specs.append({"rank": RANKS[i], "suit": rng.choice(other_s)})
                rng.shuffle(specs)
                want_ht = "Flush"
            else:
                # Wheel Straight A-5-4-3-2 with mixed suits + high distraction cards
                rks = ["Ace", "5", "4", "3", "2"]
                ss = [rng.choice(SUITS) for _ in range(5)]
                if len(set(ss)) == 1:
                    ss[0] = next(s for s in SUITS if s != ss[0])
                specs = [{"rank": r, "suit": s} for r, s in zip(rks, ss)]
                for r in rng.sample(["King", "Queen", "Jack", "9", "8"], n_cards - 5):
                    specs.append({"rank": r, "suit": rng.choice(SUITS)})
                rng.shuffle(specs)
                want_ht = "Straight"
            g = _build_custom_game(
                base_snap, tmpl, hand_specs=specs,
                blind_chips=rng.choice([300, 600, 800]),
                hands_left=rng.choice([1, 2, 3]), discards_left=0,
            )
            ep_key = 55480000 + a13_idx * 40 + attempt
            ev, _, _ = solve_best_play_pv(g.player_view(ep_key), lucky_expected=False, allow_pseudo_discard_pad=False)
            if ev.hand_type != want_ht:
                continue
            if _try_add(g, ep_key, f"r2v2_a13_{a13_idx:04d}", "all13_varN", want_ht, force_play_only=True):
                a13_idx += 1
                break
    print(f"  [all13_varN] total added: {a13_idx}/200", flush=True)

    # ------------------------------------------------------------------
    # Bucket 5: Fresh Live Jackdaw Rollouts Replay (200 rows: 100 play / 100 discard)
    # ------------------------------------------------------------------
    want_play, want_disc = 100, 100
    got_play = got_disc = 0
    s_idx = 0
    while got_play < want_play or got_disc < want_disc:
        s_idx += 1
        g = Game.new("b_red", 1, f"R2V2TRN{s_idx:04d}")
        ep_key = 55500000 + s_idx * 100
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
                    if _try_add(
                        g, ep_key + step_i,
                        f"r2v2_live_{got_play + got_disc:04d}",
                        "live_rollouts", f"a{ante}_{dec.action_name}",
                    ):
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
    print(f"  [live_rollouts] play={got_play} discard={got_disc}", flush=True)

    random.Random(55202615).shuffle(rows)
    out_path = OUT_DIR / "train_v2_polish_1800.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # Independent strict zero-overlap verification against dev + cold!
    dev_rows = [json.loads(l) for l in (OUT_DIR / "dev_diag_120.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cold_rows = [json.loads(l) for l in (OUT_DIR / "cold_diag_400.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_prompts = {r["prompt"] for r in rows}
    dev_prompts = {r["prompt"] for r in dev_rows}
    cold_prompts = {r["prompt"] for r in cold_rows}
    assert len(tr_prompts & dev_prompts) == 0, "Prompt overlap with dev!"
    assert len(tr_prompts & cold_prompts) == 0, "Prompt overlap with cold!"

    cold_vis_ms = {_hand_short_multiset_key(r["pv_eval"]) for r in cold_rows if any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
    dev_vis_ms = {_hand_short_multiset_key(r["pv_eval"]) for r in dev_rows if any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
    tr_vis_ms = {_hand_short_multiset_key(r["pv_eval"]) for r in rows if any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
    assert len(tr_vis_ms & cold_vis_ms) == 0, "Visible multiset overlap with cold!"
    assert len(tr_vis_ms & dev_vis_ms) == 0, "Visible multiset overlap with dev!"
    assert all("| Now=" in r["target"] for r in rows), "Missing Now= in target!"

    acts = Counter(r["action_name"] for r in rows)
    bks = Counter(r["bucket"] for r in rows)
    print(
        f"[build_rung2_v2] DONE in {time.perf_counter()-t0:.1f}s! Wrote {len(rows)} rows -> {out_path}\n"
        f"  actions={dict(acts)}\n  buckets={dict(bks)}\n  zero_overlap_verified=True",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

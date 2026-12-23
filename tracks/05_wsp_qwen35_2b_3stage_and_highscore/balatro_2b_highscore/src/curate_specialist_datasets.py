"""CPU-Only Stage 3 LoRA-Null Specialist Dataset Curator for Qwen/Qwen3.5-2B Balatro.

Curates three razor-sharp, zero-fluff 6,000-turn specialist datasets in Qwen3.5-2B's
exact `enable_thinking=True` native format from already-harvested verified clean
teacher transcripts:

  1. `spec_poker_drills_think.jsonl` (Stage 3 `S_hand_math [L19..L23]`):
     - Pure `selecting_hand` turns from White Stake winners/high-scorers
       (`won_ante8` or `best_hand >= 5e4`) + Black/Gold Stake (`stake > 1`, `final_ante >= 4`).
     - Empirically balanced via visible-only `think_dataset_builder.classify_played_hand`:
       ~15% Straights/Straight Flushes, ~15% Full House/4oK/5oK/Flush Five/Flush House,
       ~15% Flushes, ~12% 3oK/Two Pair/Strategic Pairs, ~28% Smart Discards,
       ~15% Endless High-Card/Steel-King/DNA/Serpent/Reorder/In-Blind Consumables.
     - Strong Ante 1-4 coverage (~35-40%) from winning/high-score runs.

  2. `spec_shop_pivots_think.jsonl` (Stage 3 `S_shop_econ [L08..L18]`):
     - Focused on `shop`, `pack_opening`, and high-leverage `blind_select` turns
       (`reroll_boss`, `skip_blind`), with boilerplate `select_blind` strictly capped <= 2%.
     - Balanced across S-tier Joker buys, early Ante 1-4 carry buys & clean sells,
       S+ Voucher redemptions, deck-fixing Tarots/Spectrals in shop & packs,
       smart `reroll` vs `next_round` interest preservation ($25/$50/$100+),
       all winning/high-tail `reroll_boss` & `skip_blind` turns, and ~12-15%
       Black/Gold Stake (`stake=4, 8`) sticker-aware turns.

  3. `spec_endless_exec_think.jsonl` (Stage 3 `S_endless_exec [L13..L21]`):
     - Strictly Ante 7+ OR confirmed owned Endless engines (`BARON_MIME`,
       `BARON_MIME_SERPENT`, `IDOL_TRIBOULET`, `PERKEO`, `PERKEO_NANEINF`, `PHOTOCHAD`
       at `best_hand >= 1e6`), 0% losing `sub_a8` runs, `select_blind <= 2%`,
       heavily including ALL `>= 1e20` & `A15+` turns and a massive share of `>= 1e12` runs.
     - Emphasizes `reorder_jokers`, `swap_joker`, `reorder_hand`, `swap_hand`,
       `reroll_boss`, `use_consumable`, Endless `buy_card`/`sell_card` pivots,
       and `selecting_hand` retrigger/Steel-King/Glass/DNA/Serpent execution.

STRICT INVARIANTS:
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""` enforced before any ML imports).
  - Hard-fail seed quarantine: immediately raises `ValueError` on ANY `BHS7*`, `BHS8*`, `BHS9*` seed.
  - Zero face-down `??` leaks: all classifications and rationales strictly use visible prompt text.
  - Full Qwen3.5-2B tokenizer verification on every written JSONL:
    asserts `p99(think_tokens) <= 45`, `max(total_comp_tokens_with_eos) <= 85`,
    `0` parse errors, and `0` quarantined seeds.
"""

from __future__ import annotations

import os

# Enforce strictly CPU-only execution before importing torch/transformers.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import datetime
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_builder import (
    ParsedEpisode,
    _allocate_waterfill_quotas,
    classify_score_tier,
    discover_transcript_files,
    episode_to_sft_records,
    is_quarantined_seed,
    parse_episodes_from_jsonl,
    summarize_records,
    write_jsonl,
)
from src.think_dataset_builder import (
    _find_draw_in_kept,
    _percentile,
    build_rationale,
    classify_played_hand,
    find_best_visible_hand,
    format_thinking_completion,
    parse_tool_call_json,
    parse_visible_prompt,
)

# ---------------------------------------------------------------------------
# Default Paths & Domain Constants
# ---------------------------------------------------------------------------
DEFAULT_INPUT_DIRS: tuple[str, ...] = (
    "logs/teacher_v3_white2400",
    "logs/teacher_v3_audit",
    "logs/teacher_v2_white2400",
    "logs/teacher_v2_black400",
    "logs/teacher_v2_gold200",
)

DEFAULT_OUT_DIR: str = "data/specialists_v3_curated"

S_TIER_SHOP_JOKERS: frozenset[str] = frozenset(
    {
        "Baron",
        "Mime",
        "Blueprint",
        "Brainstorm",
        "Photograph",
        "Hanging Chad",
        "Sock and Buskin",
        "Triboulet",
        "The Idol",
        "Perkeo",
        "DNA",
        "Burglar",
        "Mail-In Rebate",
        "Golden Ticket",
        "Trading Card",
        "Invisible Joker",
        "Showman",
    }
)

S_PLUS_VOUCHERS: frozenset[str] = frozenset(
    {
        "Retcon",
        "Director's Cut",
        "Antimatter",
        "Blank",
        "Overstock",
        "Overstock Plus",
        "Seed Money",
        "Money Tree",
        "Paint Brush",
        "Palette",
        "Grabber",
        "Nacho Tong",
        "Wasteful",
        "Recyclomancy",
        "Telescope",
        "Observatory",
    }
)

PRIORITY_DECKFIX_CONSUMABLES: frozenset[str] = frozenset(
    {
        "Death",
        "The Chariot",
        "Justice",
        "Deja Vu",
        "The Hanged Man",
        "The Hermit",
        "Temperance",
        "Immolate",
        "Cryptid",
        "Ectoplasm",
    }
)

SECONDARY_DECKFIX_CONSUMABLES: frozenset[str] = frozenset(
    {
        "The Fool",
        "Strength",
        "The Devil",
        "Trance",
        "Talisman",
        "Medium",
        "Aura",
        "Ankh",
        "Hex",
        "The Soul",
        "Wraith",
    }
)

ENDLESS_ARCHETYPES: frozenset[str] = frozenset(
    {
        "BARON_MIME",
        "BARON_MIME_SERPENT",
        "IDOL_TRIBOULET",
        "PERKEO",
        "PERKEO_NANEINF",
        "PHOTOCHAD",
    }
)

STRATEGIC_PAIR_JOKERS: frozenset[str] = frozenset(
    {
        "Photograph",
        "Hanging Chad",
        "Card Sharp",
        "Jolly Joker",
        "Half Joker",
        "The Duo",
        "Blueprint",
        "Brainstorm",
        "Green Joker",
        "Ride the Bus",
        "Supernova",
        "Spare Trousers",
        "Sly Joker",
    }
)

STICKER_TOKENS: tuple[str, ...] = ("Eternal", "Perishable", "Rental")


# ---------------------------------------------------------------------------
# Annotated Candidate Container & Sampling Utilities
# ---------------------------------------------------------------------------
@dataclass
class AnnotatedTurn:
    rec: dict[str, Any]
    uid: tuple[str, int, int]
    tool_name: str
    args: dict[str, Any]
    canon_tc: str
    ep_won_ante8: bool
    ep_best_dec: Decimal
    ep_final_ante: int
    # Spec 1 tags
    s1_eligible: bool = False
    s1_group: str = ""
    s1_sub: str = ""
    s1_hand_type: str = ""
    s1_nonadjacent: bool = False
    s1_broadway_or_wheel: bool = False
    s1_strategic_pair: bool = False
    # Spec 2 tags
    s2_eligible: bool = False
    s2_sub: str = ""
    s2_item_name: str = ""
    s2_has_sticker: bool = False
    # Spec 3 tags
    s3_eligible: bool = False
    s3_sub: str = ""


def _turn_uid(rec: Mapping[str, Any]) -> tuple[str, int, int]:
    return (str(rec.get("seed", "")), int(rec.get("stake", 1)), int(rec.get("turn_idx", 0)))


def _diverse_weighted_sample(
    items: Sequence[AnnotatedTurn],
    k: int,
    rng: random.Random,
    *,
    used_uids: set[tuple[str, int, int]],
    seed_counts: Counter[tuple[str, int]],
    weight_fn: Any = None,
    seed_decay: float = 0.72,
) -> list[AnnotatedTurn]:
    """Deterministic Efraimidis-Spirakis sampling without replacement + soft seed-diversity decay."""
    if k <= 0 or not items:
        return []
    avail = [it for it in items if it.uid not in used_uids]
    if not avail:
        return []
    if len(avail) <= k:
        chosen = list(avail)
        for it in chosen:
            used_uids.add(it.uid)
            seed_counts[(it.rec["seed"], int(it.rec["stake"]))] += 1
        return chosen

    # Group by (seed, stake) and assign decaying intra-seed weights so one long run cannot dominate
    by_seed: dict[tuple[str, int], list[AnnotatedTurn]] = defaultdict(list)
    for it in avail:
        by_seed[(it.rec["seed"], int(it.rec["stake"]))].append(it)

    scored: list[tuple[float, int, AnnotatedTurn]] = []
    idx_counter = 0
    for sk in sorted(by_seed.keys()):
        grp = by_seed[sk]
        rng.shuffle(grp)
        prior_n = seed_counts[sk]
        for j, it in enumerate(grp):
            base_w = float(weight_fn(it)) if weight_fn is not None else float(it.rec.get("weight", 1.0))
            eff_w = max(0.02, base_w * (seed_decay ** min(12, prior_n + j)))
            u = max(1e-12, rng.random())
            key = math.log(u) / eff_w
            scored.append((key, idx_counter, it))
            idx_counter += 1

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = [x[2] for x in scored[:k]]
    for it in chosen:
        used_uids.add(it.uid)
        seed_counts[(it.rec["seed"], int(it.rec["stake"]))] += 1
    return chosen


def _sample_with_split(
    items: Sequence[AnnotatedTurn],
    k: int,
    rng: random.Random,
    *,
    used_uids: set[tuple[str, int, int]],
    seed_counts: Counter[tuple[str, int]],
    pred: Any,
    target_pred_frac: float,
    weight_fn: Any = None,
) -> list[AnnotatedTurn]:
    """Sample `k` items targeting `target_pred_frac` matching `pred(item)`, with automatic fallback."""
    if k <= 0 or not items:
        return []
    avail = [it for it in items if it.uid not in used_uids]
    if not avail:
        return []
    pos = [it for it in avail if pred(it)]
    neg = [it for it in avail if not pred(it)]

    want_pos = min(len(pos), int(round(k * max(0.0, min(1.0, target_pred_frac)))))
    want_neg = min(len(neg), k - want_pos)
    rem = k - want_pos - want_neg
    if rem > 0:
        if len(pos) - want_pos >= rem:
            want_pos += rem
        elif len(neg) - want_neg >= rem:
            want_neg += rem
        else:
            want_pos = len(pos)
            want_neg = len(neg)

    picked: list[AnnotatedTurn] = []
    if want_pos > 0:
        picked.extend(
            _diverse_weighted_sample(
                pos,
                want_pos,
                rng,
                used_uids=used_uids,
                seed_counts=seed_counts,
                weight_fn=weight_fn,
            )
        )
    if want_neg > 0:
        picked.extend(
            _diverse_weighted_sample(
                neg,
                want_neg,
                rng,
                used_uids=used_uids,
                seed_counts=seed_counts,
                weight_fn=weight_fn,
            )
        )
    return picked


def _sample_balanced_by_key(
    items: Sequence[AnnotatedTurn],
    k: int,
    rng: random.Random,
    *,
    used_uids: set[tuple[str, int, int]],
    seed_counts: Counter[tuple[str, int]],
    key_fn: Any,
    pred: Any = None,
    target_pred_frac: float = 0.0,
    weight_fn: Any = None,
) -> list[AnnotatedTurn]:
    """Waterfill-balanced sampling across distinct item names/keys (prevents common items drowning rare ones)."""
    if k <= 0 or not items:
        return []
    avail = [it for it in items if it.uid not in used_uids]
    if not avail:
        return []
    buckets: dict[str, list[AnnotatedTurn]] = defaultdict(list)
    for it in avail:
        buckets[str(key_fn(it) or "other")].append(it)
    equal_weights = {bk: 1.0 for bk in buckets}
    # `_allocate_waterfill_quotas` only inspects len(v) per bucket
    quotas = _allocate_waterfill_quotas(buckets, equal_weights, k)  # type: ignore[arg-type]
    picked: list[AnnotatedTurn] = []
    for bk in sorted(buckets.keys()):
        q = quotas.get(bk, 0)
        if q <= 0:
            continue
        if pred is not None and target_pred_frac > 0.0:
            picked.extend(
                _sample_with_split(
                    buckets[bk],
                    q,
                    rng,
                    used_uids=used_uids,
                    seed_counts=seed_counts,
                    pred=pred,
                    target_pred_frac=target_pred_frac,
                    weight_fn=weight_fn,
                )
            )
        else:
            picked.extend(
                _diverse_weighted_sample(
                    buckets[bk],
                    q,
                    rng,
                    used_uids=used_uids,
                    seed_counts=seed_counts,
                    weight_fn=weight_fn,
                )
            )
    return picked


def _finalize_record(
    it: AnnotatedTurn,
    *,
    slice_name: str,
    curated_bucket: str,
    weight_mult: float = 1.0,
    min_w: float = 0.4,
    max_w: float = 6.0,
    max_chars: int = 128,
) -> dict[str, Any]:
    """Clone SFT record, attach compact thinking trace via `think_dataset_builder`, and tag metadata."""
    rec = dict(it.rec)
    rationale = build_rationale(rec["prompt"], it.tool_name, it.args, max_chars=max_chars)
    rec["completion"] = format_thinking_completion(rationale, it.canon_tc)
    w = max(min_w, min(max_w, float(rec.get("weight", 1.0)) * weight_mult))
    rec["weight"] = round(w, 4)
    rec["specialist_slice"] = slice_name
    rec["curated_bucket"] = curated_bucket
    if slice_name == "spec_poker_drills":
        rec["poker_hand_type"] = it.s1_hand_type or it.tool_name
        rec["poker_group"] = it.s1_group
    elif slice_name == "spec_shop_pivots":
        rec["shop_item_name"] = it.s2_item_name
        rec["has_stake_sticker"] = it.s2_has_sticker
    return rec


# ---------------------------------------------------------------------------
# Loading & Single-Pass Feature Annotation (Strictly CPU & Visible-Only)
# ---------------------------------------------------------------------------
def load_and_annotate_pool(
    inputs: Sequence[str | Path],
) -> tuple[list[AnnotatedTurn], dict[str, Any]]:
    """Load all verified clean teacher transcripts with hard-fail seed quarantine."""
    files = discover_transcript_files(inputs)
    if not files:
        raise FileNotFoundError(f"No transcript JSONL files found under: {inputs}")

    episodes_loaded = 0
    dirty_rejected = 0
    low_quality_rejected = 0
    episodes_kept = 0
    annotated: list[AnnotatedTurn] = []
    seen_global_uids: set[tuple[str, int, int]] = set()
    duplicate_turns_skipped = 0

    for jf in files:
        for ep in parse_episodes_from_jsonl(jf):
            episodes_loaded += 1
            # HARD FAIL on any quarantined eval seed (BHS7*, BHS8*, BHS9*)
            if is_quarantined_seed(ep.seed):
                raise ValueError(
                    f"QUARANTINE VIOLATION: eval seed {ep.seed!r} found in {jf}! "
                    "BHS7*/BHS8*/BHS9* seeds are strictly forbidden."
                )
            if not ep.clean_episode:
                dirty_rejected += 1
                continue

            # Standard v3 quality gate (matches the 598,524 verified clean turn pool)
            if ep.stake == 1:
                v3_ok = ep.won_ante8 or ep.best_hand_decimal >= Decimal("5e4") or ep.final_ante >= 7
                s1_ep_ok = ep.won_ante8 or ep.best_hand_decimal >= Decimal("5e4")
            else:
                v3_ok = ep.won_ante8 or ep.best_hand_decimal >= Decimal("5e4") or ep.final_ante >= 4
                s1_ep_ok = ep.final_ante >= 4

            if not v3_ok:
                low_quality_rejected += 1
                continue

            episodes_kept += 1
            recs = episode_to_sft_records(ep)
            ep_score_tier = classify_score_tier(
                ep.best_hand_decimal,
                naneinf_achieved=ep.naneinf_achieved,
                won_ante8=ep.won_ante8,
            )
            ep_is_endless_engine = (
                ep.archetype in ENDLESS_ARCHETYPES and ep.best_hand_decimal >= Decimal("1e6")
            )
            ep_is_ge1e20 = ep.best_hand_decimal >= Decimal("1e20")

            for rec in recs:
                uid = _turn_uid(rec)
                if uid in seen_global_uids:
                    duplicate_turns_skipped += 1
                    continue
                seen_global_uids.add(uid)

                parsed_tc = parse_tool_call_json(rec["completion"])
                if parsed_tc is None:
                    continue
                tool_name, args, canon_tc = parsed_tc

                it = AnnotatedTurn(
                    rec=rec,
                    uid=uid,
                    tool_name=tool_name,
                    args=args,
                    canon_tc=canon_tc,
                    ep_won_ante8=ep.won_ante8,
                    ep_best_dec=ep.best_hand_decimal,
                    ep_final_ante=ep.final_ante,
                )

                phase = str(rec.get("phase", ""))
                ante = int(rec.get("ante", 1) or 1)
                stake = int(rec.get("stake", 1) or 1)
                prompt = str(rec.get("prompt", ""))
                st = None  # Lazy parse only when needed

                # --- Annotate Specialist 1 (spec_poker_drills) ---
                if s1_ep_ok and phase == "selecting_hand":
                    it.s1_eligible = True
                    st = parse_visible_prompt(prompt)
                    if tool_name == "play_hand":
                        c_idxs = [int(i) for i in (args.get("cards") or []) if isinstance(i, int) and not isinstance(i, bool)]
                        idx_map = {c.idx: c for c in st.hand}
                        played = [idx_map[i] for i in c_idxs if i in idx_map]
                        held = [c for c in st.hand if c.idx not in set(c_idxs)]
                        ht, pat = classify_played_hand(
                            played,
                            four_fingers=st.has_joker("Four Fingers"),
                            shortcut=st.has_joker("Shortcut"),
                            smeared=st.has_joker("Smeared Joker"),
                        )
                        it.s1_hand_type = ht
                        sc_idx = sorted(c_idxs)
                        nonadj = len(sc_idx) >= 2 and (sc_idx[-1] - sc_idx[0] + 1 > len(sc_idx))
                        it.s1_nonadjacent = nonadj

                        if ht in ("Straight", "Straight Flush"):
                            it.s1_group = "straights"
                            bway_wheel = pat.startswith("A-10") or pat.startswith("5-A")
                            it.s1_broadway_or_wheel = bway_wheel
                            if ht == "Straight Flush":
                                it.s1_sub = "straight_flush"
                            elif ante <= 6 and bway_wheel:
                                it.s1_sub = "straight_a16_bway_wheel"
                            elif ante <= 6 and nonadj:
                                it.s1_sub = "straight_a16_nonadj"
                            else:
                                it.s1_sub = "straight_other"
                        elif ht in ("Full House", "Four of a Kind", "Five of a Kind", "Flush Five", "Flush House"):
                            it.s1_group = "fh_4ok_5ok"
                            it.s1_sub = ht.lower().replace(" ", "_")
                        elif ht == "Flush":
                            it.s1_group = "flushes"
                            if ante <= 4 and nonadj:
                                it.s1_sub = "flush_a14_scattered"
                            elif ante <= 6 and nonadj:
                                it.s1_sub = "flush_a56_scattered"
                            else:
                                it.s1_sub = "flush_other"
                        elif ht in ("Three of a Kind", "Two Pair", "Pair"):
                            it.s1_group = "3ok_2p_pair"
                            if ht == "Three of a Kind":
                                it.s1_sub = "three_of_a_kind"
                            elif ht == "Two Pair":
                                it.s1_sub = "two_pair"
                            else:
                                strat = any(st.has_joker(j) for j in STRATEGIC_PAIR_JOKERS)
                                it.s1_strategic_pair = strat
                                it.s1_sub = "pair_strategic" if strat else "pair_standard"
                        elif ht == "High Card":
                            it.s1_group = "endless_exec_and_util"
                            held_k = [c for c in held if not c.face_down and c.rank == "K"]
                            held_steel_k = [c for c in held_k if c.is_steel]
                            if st.has_joker("DNA") and len(played) == 1 and (st.score_num or 0.0) == 0.0:
                                it.s1_sub = "dna_hand1"
                            elif (
                                st.active_blind_name == "The Serpent"
                                and not st.active_blind_disabled
                                and st.hands_left > 1
                                and len(played) == 1
                            ):
                                it.s1_sub = "serpent_dig"
                            elif (st.has_joker("Baron") and held_k) or held_steel_k:
                                it.s1_sub = "baron_steel_k_hold"
                            elif ante >= 7:
                                it.s1_sub = "endless_hc"
                            else:
                                it.s1_sub = "early_hc"
                        else:
                            # facedown (strictly visible-only, zero leak!)
                            it.s1_group = "endless_exec_and_util"
                            it.s1_sub = "facedown_play"

                    elif tool_name == "discard":
                        it.s1_group = "smart_discards"
                        c_idxs = [int(i) for i in (args.get("cards") or []) if isinstance(i, int) and not isinstance(i, bool)]
                        idx_map = {c.idx: c for c in st.hand}
                        discarded = [idx_map[i] for i in c_idxs if i in idx_map]
                        kept = [c for c in st.hand if c.idx not in set(c_idxs)]
                        mail_tgt = st.joker_target("Mail-In Rebate")
                        draw = _find_draw_in_kept(kept, smeared=st.has_joker("Smeared Joker"))
                        kept_ht, _, _ = find_best_visible_hand(
                            kept,
                            four_fingers=st.has_joker("Four Fingers"),
                            shortcut=st.has_joker("Shortcut"),
                            smeared=st.has_joker("Smeared Joker"),
                        )
                        if mail_tgt and any((not c.face_down) and c.rank == mail_tgt for c in discarded):
                            it.s1_sub = "discard_mail_in_rebate"
                        elif st.has_joker("Trading Card") and len(discarded) == 1:
                            it.s1_sub = "discard_trading_card"
                        elif any(c.has_purple_seal for c in discarded):
                            it.s1_sub = "discard_purple_seal"
                        elif st.has_joker("Baron") and not any((not c.face_down) and c.rank == "K" for c in discarded):
                            it.s1_sub = "discard_baron_king_dig"
                        elif st.has_joker("Triboulet") and not any(
                            (not c.face_down) and c.rank in ("K", "Q") for c in discarded
                        ):
                            it.s1_sub = "discard_trib_kq_dig"
                        elif draw is not None and draw[0].startswith("4-") and "Straight" not in draw[0]:
                            it.s1_sub = "discard_flush4_draw"
                        elif draw is not None and "Straight" in draw[0]:
                            it.s1_sub = "discard_straight4_draw"
                        elif kept_ht in ("Pair", "Two Pair", "Three of a Kind"):
                            it.s1_sub = "discard_keep_pair_3ok"
                        elif ante <= 4:
                            it.s1_sub = "discard_early_a14_survival"
                        else:
                            it.s1_sub = "discard_other"

                    else:
                        it.s1_group = "endless_exec_and_util"
                        it.s1_sub = f"inblind_{tool_name}"

                # --- Annotate Specialist 2 (spec_shop_pivots) ---
                if phase in ("shop", "pack_opening", "blind_select"):
                    it.s2_eligible = True
                    it.s2_has_sticker = stake > 1 and any(tok in prompt for tok in STICKER_TOKENS)
                    if tool_name == "select_blind":
                        it.s2_sub = "select_blind"
                    elif tool_name == "reroll_boss":
                        it.s2_sub = "reroll_boss"
                    elif tool_name == "skip_blind":
                        it.s2_sub = "skip_blind"
                    elif tool_name == "skip_pack":
                        it.s2_sub = "skip_pack"
                    elif tool_name == "open_booster":
                        it.s2_sub = "open_booster"
                    elif tool_name in ("reorder_jokers", "swap_joker", "reorder_hand", "swap_hand"):
                        it.s2_sub = "shop_reorder"
                    else:
                        if st is None:
                            st = parse_visible_prompt(prompt)
                        if tool_name == "redeem_voucher":
                            idx = int(args.get("index", -1))
                            item = next((v for v in st.shop_vouchers if v.idx == idx), None)
                            nm = item.name if item else ""
                            it.s2_item_name = nm
                            it.s2_sub = "voucher_s_plus" if nm in S_PLUS_VOUCHERS else "voucher_other"
                        elif tool_name == "buy_card":
                            idx = int(args.get("index", -1))
                            item = next((c for c in st.shop_cards if c.idx == idx), None)
                            nm = item.name if item else ""
                            it.s2_item_name = nm
                            if nm in S_TIER_SHOP_JOKERS:
                                it.s2_sub = "buy_stier_joker"
                            elif nm in PRIORITY_DECKFIX_CONSUMABLES:
                                it.s2_sub = "buy_deckfix_priority"
                            elif nm in SECONDARY_DECKFIX_CONSUMABLES:
                                it.s2_sub = "buy_deckfix_secondary"
                            elif ante <= 4:
                                it.s2_sub = "buy_early_carry"
                            else:
                                it.s2_sub = "buy_other"
                        elif tool_name == "buy_and_use":
                            idx = int(args.get("index", -1))
                            item = next((c for c in st.shop_cards if c.idx == idx), None)
                            nm = item.name if item else ""
                            it.s2_item_name = nm
                            if nm in PRIORITY_DECKFIX_CONSUMABLES:
                                it.s2_sub = "buy_use_deckfix_priority"
                            elif nm in SECONDARY_DECKFIX_CONSUMABLES:
                                it.s2_sub = "buy_use_deckfix_secondary"
                            else:
                                it.s2_sub = "buy_use_other"
                        elif tool_name == "pick_pack":
                            idx = int(args.get("index", -1))
                            item = next((c for c in st.pack_cards if c.idx == idx), None)
                            nm = item.name if item else ""
                            it.s2_item_name = nm
                            if nm in S_TIER_SHOP_JOKERS:
                                it.s2_sub = "pack_stier_joker"
                            elif nm in PRIORITY_DECKFIX_CONSUMABLES:
                                it.s2_sub = "pack_deckfix_priority"
                            elif nm in SECONDARY_DECKFIX_CONSUMABLES:
                                it.s2_sub = "pack_deckfix_secondary"
                            elif st.pack_kind == "Buffoon":
                                it.s2_sub = "pack_buffoon_carry"
                            elif st.pack_kind == "Celestial":
                                it.s2_sub = "pack_celestial"
                            else:
                                it.s2_sub = "pack_standard_other"
                        elif tool_name == "use_consumable":
                            idx = int(args.get("index", -1))
                            item = next((c for c in st.consumables if c.idx == idx), None)
                            nm = item.name if item else ""
                            it.s2_item_name = nm
                            if nm in PRIORITY_DECKFIX_CONSUMABLES:
                                it.s2_sub = "use_deckfix_priority"
                            else:
                                it.s2_sub = "use_consumable_other"
                        elif tool_name == "sell_card":
                            if args.get("area", "jokers") == "jokers":
                                idx = int(args.get("index", -1))
                                jk = next((j for j in st.jokers if j.idx == idx), None)
                                it.s2_item_name = jk.name if (jk and not jk.face_down) else ""
                            it.s2_sub = "sell_early_a14" if ante <= 4 else "sell_late"
                        elif tool_name == "reroll":
                            if st.dollars >= 100:
                                it.s2_sub = "reroll_100plus"
                            elif st.dollars >= 50:
                                it.s2_sub = "reroll_50_99"
                            elif st.dollars >= 25 or st.free_rerolls > 0:
                                it.s2_sub = "reroll_25_49_or_free"
                            else:
                                it.s2_sub = "reroll_low"
                        elif tool_name == "next_round":
                            if st.dollars >= 100:
                                it.s2_sub = "next_round_100plus"
                            elif st.dollars >= 50:
                                it.s2_sub = "next_round_50_99"
                            elif st.dollars >= 25:
                                it.s2_sub = "next_round_25_49"
                            else:
                                it.s2_sub = "next_round_low"
                        else:
                            it.s2_sub = f"other_{tool_name}"

                # --- Annotate Specialist 3 (spec_endless_exec) ---
                # Strictly 0% losing `sub_a8` runs AND `won_ante8 == True`.
                # Strictly Ante 7+ OR confirmed owned Endless engine (`best_hand >= 1e6`).
                if ep.won_ante8 and ep_score_tier != "sub_a8":
                    owned_engine_now = ep_is_endless_engine and (
                        bool(rec.get("has_endless_markers")) or ep_is_ge1e20
                    )
                    if ante >= 7 or owned_engine_now:
                        it.s3_eligible = True
                        if tool_name == "select_blind":
                            it.s3_sub = "select_blind"
                        elif tool_name == "reroll_boss":
                            it.s3_sub = "reroll_boss"
                        elif tool_name in ("reorder_jokers", "swap_joker", "reorder_hand", "swap_hand"):
                            it.s3_sub = tool_name
                        elif tool_name == "use_consumable":
                            it.s3_sub = "use_consumable"
                        elif tool_name in ("buy_card", "sell_card"):
                            it.s3_sub = f"pivot_{tool_name}"
                        elif phase == "selecting_hand" and tool_name == "play_hand":
                            it.s3_sub = "exec_play_hand"
                        elif phase == "selecting_hand" and tool_name == "discard":
                            it.s3_sub = "exec_discard"
                        elif tool_name in ("redeem_voucher", "buy_and_use", "pick_pack"):
                            it.s3_sub = f"shop_{tool_name}"
                        else:
                            it.s3_sub = f"other_{tool_name}"

                annotated.append(it)

    meta = {
        "inputs": [str(x) for x in inputs],
        "files_scanned": len(files),
        "episodes_loaded": episodes_loaded,
        "episodes_kept": episodes_kept,
        "quarantined_episodes_rejected": 0,
        "dirty_episodes_rejected": dirty_rejected,
        "low_quality_episodes_rejected": low_quality_rejected,
        "duplicate_turns_skipped": duplicate_turns_skipped,
        "total_clean_turns_loaded": len(annotated),
    }
    return annotated, meta


# ---------------------------------------------------------------------------
# Specialist 1: `spec_poker_drills_think.jsonl` (6,000 turns)
# ---------------------------------------------------------------------------
def curate_poker_drills(
    pool: Sequence[AnnotatedTurn],
    *,
    target_turns: int = 6000,
    seed: int = 42,
    max_chars: int = 128,
) -> list[dict[str, Any]]:
    """Curate empirically balanced selecting_hand drills with ~35-40% Ante 1-4 coverage."""
    rng = random.Random(seed + 101)
    s1_pool = [it for it in pool if it.s1_eligible]
    by_sub: dict[str, list[AnnotatedTurn]] = defaultdict(list)
    for it in s1_pool:
        by_sub[it.s1_sub].append(it)

    used_uids: set[tuple[str, int, int]] = set()
    seed_counts: Counter[tuple[str, int]] = Counter()
    scale = target_turns / 6000.0

    def _q(n: int) -> int:
        return max(1, int(round(n * scale))) if n > 0 else 0

    def _is_a14(it: AnnotatedTurn) -> bool:
        return int(it.rec["ante"]) <= 4

    def _poker_w(it: AnnotatedTurn) -> float:
        w = float(it.rec.get("weight", 1.0))
        if it.rec["stake"] > 1:
            w *= 1.15
        if it.s1_nonadjacent:
            w *= 1.25
        if it.s1_broadway_or_wheel:
            w *= 1.25
        if it.rec.get("is_boss_blind"):
            w *= 1.15
        return w

    # Plan: (sub_key, quota, a14_target_frac, curated_bucket_label, weight_mult)
    # Exact group sums at 6,000:
    #   Straights:            900 (15.0%)
    #   Full House / 4oK+:    900 (15.0%)
    #   Flushes:              900 (15.0%)
    #   3oK / 2P / Pairs:     720 (12.0%)
    #   Smart Discards:     1,680 (28.0%)
    #   Endless/Util/Reord:   900 (15.0%)
    # Overall Ante 1-4 target: ~37-39% (dead-center in 35-40%).
    plan: list[tuple[str, int, float | None, str, float]] = [
        # 1. Straights (~15% = 900)
        ("straight_flush", _q(120), 0.30, "straights:straight_flush", 1.25),
        ("straight_a16_bway_wheel", _q(260), 0.45, "straights:a16_bway_wheel", 1.25),
        ("straight_a16_nonadj", _q(340), 0.45, "straights:a16_nonadjacent", 1.25),
        ("straight_other", _q(180), 0.35, "straights:other", 1.15),
        # 2. Full Houses & 4oK / 5oK / Flush Five / Flush House (~15% = 900)
        ("flush_house", _q(48), None, "fh_4ok_5ok:flush_house", 1.25),
        ("flush_five", _q(94), None, "fh_4ok_5ok:flush_five", 1.25),
        ("five_of_a_kind", _q(150), 0.15, "fh_4ok_5ok:five_of_a_kind", 1.20),
        ("four_of_a_kind", _q(248), 0.25, "fh_4ok_5ok:four_of_a_kind", 1.20),
        ("full_house", _q(360), 0.45, "fh_4ok_5ok:full_house", 1.15),
        # 3. Flushes (~15% = 900)
        ("flush_a14_scattered", _q(360), 1.00, "flushes:a14_scattered", 1.20),
        ("flush_a56_scattered", _q(300), 0.00, "flushes:a56_scattered", 1.15),
        ("flush_other", _q(240), 0.30, "flushes:other", 1.05),
        # 4. 3oK & Two Pair & Strategic Pairs (~12% = 720)
        ("three_of_a_kind", _q(240), 0.42, "3ok_2p_pair:three_of_a_kind", 1.15),
        ("two_pair", _q(240), 0.45, "3ok_2p_pair:two_pair", 1.10),
        ("pair_strategic", _q(240), 0.35, "3ok_2p_pair:strategic_pair", 1.10),
        # 5. Smart Discards (~28% = 1,680)
        ("discard_flush4_draw", _q(340), 0.42, "smart_discards:flush4_draw", 1.20),
        ("discard_straight4_draw", _q(300), 0.45, "smart_discards:straight4_draw", 1.20),
        ("discard_keep_pair_3ok", _q(280), 0.42, "smart_discards:keep_pair_3ok", 1.15),
        ("discard_baron_king_dig", _q(165), 0.12, "smart_discards:baron_king_dig", 1.20),
        ("discard_trib_kq_dig", _q(75), 0.12, "smart_discards:trib_kq_dig", 1.20),
        ("discard_mail_in_rebate", _q(100), 0.30, "smart_discards:mail_in_rebate", 1.15),
        ("discard_trading_card", _q(100), 0.35, "smart_discards:trading_card", 1.15),
        ("discard_purple_seal", _q(100), 0.20, "smart_discards:purple_seal", 1.15),
        ("discard_early_a14_survival", _q(220), 1.00, "smart_discards:early_a14_survival", 1.15),
        # 6. Endless HC / Steel-King / DNA / Serpent / Reorders / In-Blind Consumables (~15% = 900)
        ("baron_steel_k_hold", _q(180), 0.05, "endless_util:baron_steel_k_hold", 1.25),
        ("dna_hand1", _q(110), 0.12, "endless_util:dna_hand1", 1.25),
        ("serpent_dig", _q(100), 0.05, "endless_util:serpent_dig", 1.25),
        ("endless_hc", _q(110), 0.00, "endless_util:endless_hc", 1.15),
        ("inblind_use_consumable", _q(140), 0.22, "endless_util:use_consumable", 1.15),
        ("inblind_reorder_jokers", _q(95), 0.18, "endless_util:reorder_jokers", 1.20),
        ("inblind_swap_joker", _q(45), 0.18, "endless_util:swap_joker", 1.15),
        ("inblind_reorder_hand", _q(60), 0.22, "endless_util:reorder_hand", 1.20),
        ("inblind_swap_hand", _q(30), 0.22, "endless_util:swap_hand", 1.15),
        ("facedown_play", _q(20), 0.30, "endless_util:facedown_boss", 1.10),
        ("inblind_sell_card", _q(10), 0.10, "endless_util:inblind_sell", 1.15),
    ]

    selected_pairs: list[tuple[AnnotatedTurn, str, float]] = []
    for sub_k, q, a14_frac, label, w_mult in plan:
        cand = by_sub.get(sub_k, [])
        if a14_frac is not None:
            picked = _sample_with_split(
                cand,
                q,
                rng,
                used_uids=used_uids,
                seed_counts=seed_counts,
                pred=_is_a14,
                target_pred_frac=a14_frac,
                weight_fn=_poker_w,
            )
        else:
            picked = _diverse_weighted_sample(
                cand,
                q,
                rng,
                used_uids=used_uids,
                seed_counts=seed_counts,
                weight_fn=_poker_w,
            )
        for it in picked:
            selected_pairs.append((it, label, w_mult))

    # Top-up any slight rounding shortfall cleanly from high-signal poker buckets
    if len(selected_pairs) < target_turns:
        need = target_turns - len(selected_pairs)
        fallback = [
            it
            for it in s1_pool
            if it.uid not in used_uids
            and it.s1_sub in ("full_house", "straight_a16_nonadj", "flush_a14_scattered", "discard_flush4_draw", "discard_straight4_draw")
        ]
        for it in _sample_with_split(
            fallback,
            need,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            pred=_is_a14,
            target_pred_frac=0.40,
            weight_fn=_poker_w,
        ):
            selected_pairs.append((it, f"{it.s1_group}:topup", 1.10))

    selected_pairs = selected_pairs[:target_turns]
    out = [
        _finalize_record(
            it,
            slice_name="spec_poker_drills",
            curated_bucket=label,
            weight_mult=w_mult,
            min_w=0.5,
            max_w=4.5,
            max_chars=max_chars,
        )
        for it, label, w_mult in selected_pairs
    ]
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Specialist 2: `spec_shop_pivots_think.jsonl` (6,000 turns)
# ---------------------------------------------------------------------------
def curate_shop_pivots(
    pool: Sequence[AnnotatedTurn],
    *,
    target_turns: int = 6000,
    seed: int = 42,
    max_chars: int = 128,
) -> list[dict[str, Any]]:
    """Curate shop/pack/pivot turns with <=2% select_blind and ~12-15% Black/Gold Stake."""
    rng = random.Random(seed + 202)
    s2_pool = [it for it in pool if it.s2_eligible]
    by_sub: dict[str, list[AnnotatedTurn]] = defaultdict(list)
    for it in s2_pool:
        by_sub[it.s2_sub].append(it)

    used_uids: set[tuple[str, int, int]] = set()
    seed_counts: Counter[tuple[str, int]] = Counter()
    scale = target_turns / 6000.0

    def _q(n: int) -> int:
        return max(1, int(round(n * scale))) if n > 0 else 0

    def _is_high_stake(it: AnnotatedTurn) -> bool:
        return int(it.rec["stake"]) > 1

    def _shop_w(it: AnnotatedTurn) -> float:
        w = float(it.rec.get("weight", 1.0))
        if int(it.rec["stake"]) == 1 and str(it.rec.get("score_tier")) == "sub_a8":
            w *= 0.45
        if it.s2_has_sticker:
            w *= 1.50
        elif int(it.rec["stake"]) > 1:
            w *= 1.15
        if it.rec.get("is_pivot_shop"):
            w *= 1.25
        return w

    selected_pairs: list[tuple[AnnotatedTurn, str, float]] = []

    # 1. ALL winning/high-tail (`won_ante8` or `best_hand >= 1e6`) + high-stake `reroll_boss` & `skip_blind`
    rb_all = [
        it
        for it in by_sub.get("reroll_boss", [])
        if it.ep_won_ante8 or it.ep_best_dec >= Decimal("1e6") or int(it.rec["stake"]) > 1
    ]
    for it in _diverse_weighted_sample(
        rb_all, len(rb_all), rng, used_uids=used_uids, seed_counts=seed_counts, weight_fn=_shop_w
    ):
        selected_pairs.append((it, "blind_pivot:reroll_boss", 1.30))

    sb_skip_win = [
        it
        for it in by_sub.get("skip_blind", [])
        if it.ep_won_ante8 or it.ep_best_dec >= Decimal("1e6")
    ]
    for it in _diverse_weighted_sample(
        sb_skip_win, len(sb_skip_win), rng, used_uids=used_uids, seed_counts=seed_counts, weight_fn=_shop_w
    ):
        selected_pairs.append((it, "blind_pivot:skip_blind", 1.25))

    # Also pull Black/Gold sticker-aware skip_blind turns (up to 45 extra)
    sb_skip_hs = [
        it
        for it in by_sub.get("skip_blind", [])
        if it.uid not in used_uids and int(it.rec["stake"]) > 1
    ]
    for it in _diverse_weighted_sample(
        sb_skip_hs, _q(45), rng, used_uids=used_uids, seed_counts=seed_counts, weight_fn=_shop_w
    ):
        selected_pairs.append((it, "blind_pivot:skip_blind_highstake", 1.25))

    # 2. Strictly capped `select_blind` <= 2% (100 turns = 1.67%)
    sb_cap = min(int(math.floor(0.02 * target_turns)), _q(100))
    for it in _sample_with_split(
        by_sub.get("select_blind", []),
        sb_cap,
        rng,
        used_uids=used_uids,
        seed_counts=seed_counts,
        pred=_is_high_stake,
        target_pred_frac=0.15,
        weight_fn=_shop_w,
    ):
        selected_pairs.append((it, "blind_entry:select_blind_capped", 0.50))

    # 3. Item-balanced S-tier Jokers (shop + pack)
    for it in _sample_balanced_by_key(
        by_sub.get("buy_stier_joker", []),
        _q(650),
        rng,
        used_uids=used_uids,
        seed_counts=seed_counts,
        key_fn=lambda x: x.s2_item_name,
        pred=_is_high_stake,
        target_pred_frac=0.14,
        weight_fn=_shop_w,
    ):
        selected_pairs.append((it, "jokers:buy_stier", 1.30))

    for it in _sample_balanced_by_key(
        by_sub.get("pack_stier_joker", []),
        _q(200),
        rng,
        used_uids=used_uids,
        seed_counts=seed_counts,
        key_fn=lambda x: x.s2_item_name,
        pred=_is_high_stake,
        target_pred_frac=0.14,
        weight_fn=_shop_w,
    ):
        selected_pairs.append((it, "jokers:pack_stier", 1.25))

    # 4. Early Ante 1-4 carry Jokers & clean Joker sells
    for sub_k, q, lbl, hs_f, wm in (
        ("buy_early_carry", _q(350), "jokers:buy_early_a14_carry", 0.16, 1.15),
        ("pack_buffoon_carry", _q(100), "jokers:pack_buffoon_carry", 0.16, 1.15),
        ("sell_early_a14", _q(225), "jokers:sell_early_clean", 0.16, 1.15),
        ("sell_late", _q(225), "jokers:sell_late_pivot", 0.14, 1.15),
    ):
        for it in _sample_with_split(
            by_sub.get(sub_k, []),
            q,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            pred=_is_high_stake,
            target_pred_frac=hs_f,
            weight_fn=_shop_w,
        ):
            selected_pairs.append((it, lbl, wm))

    # 5. Item-balanced S+ Vouchers + strategic other vouchers
    for it in _sample_balanced_by_key(
        by_sub.get("voucher_s_plus", []),
        _q(550),
        rng,
        used_uids=used_uids,
        seed_counts=seed_counts,
        key_fn=lambda x: x.s2_item_name,
        pred=_is_high_stake,
        target_pred_frac=0.14,
        weight_fn=_shop_w,
    ):
        selected_pairs.append((it, "vouchers:redeem_s_plus", 1.30))

    for it in _sample_with_split(
        by_sub.get("voucher_other", []),
        _q(100),
        rng,
        used_uids=used_uids,
        seed_counts=seed_counts,
        pred=_is_high_stake,
        target_pred_frac=0.14,
        weight_fn=_shop_w,
    ):
        selected_pairs.append((it, "vouchers:redeem_other", 1.10))

    # 6. Item-balanced Deck-Fixing Tarots & Spectrals in shop & packs
    # Emphasize pack picks (where Death/Chariot/Justice/Deja Vu/Hanged Man/Cryptid target hand cards!)
    for sub_k, q, lbl in (
        ("buy_deckfix_priority", _q(290), "deckfix:buy_card"),
        ("buy_use_deckfix_priority", _q(230), "deckfix:buy_and_use"),
        ("pack_deckfix_priority", _q(570), "deckfix:pick_pack"),
        ("use_deckfix_priority", _q(160), "deckfix:use_consumable"),
    ):
        for it in _sample_balanced_by_key(
            by_sub.get(sub_k, []),
            q,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            key_fn=lambda x: x.s2_item_name,
            pred=_is_high_stake,
            target_pred_frac=0.14,
            weight_fn=_shop_w,
        ):
            selected_pairs.append((it, lbl, 1.25))

    # 7. Smart `reroll` vs `next_round` (interest preservation at $25 / $50 / $100+)
    for sub_k, q, lbl, hs_f in (
        ("reroll_100plus", _q(150), "econ_timing:reroll_100plus", 0.10),
        ("reroll_50_99", _q(150), "econ_timing:reroll_50_99", 0.14),
        ("reroll_25_49_or_free", _q(140), "econ_timing:reroll_25_49_free", 0.15),
        ("reroll_low", _q(110), "econ_timing:reroll_early_low", 0.18),
        ("next_round_25_49", _q(220), "econ_timing:next_round_interest_25", 0.16),
        ("next_round_50_99", _q(140), "econ_timing:next_round_interest_50", 0.12),
        ("next_round_100plus", _q(100), "econ_timing:next_round_bank_100plus", 0.08),
        ("next_round_low", _q(90), "econ_timing:next_round_early_save", 0.18),
    ):
        for it in _sample_with_split(
            by_sub.get(sub_k, []),
            q,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            pred=_is_high_stake,
            target_pred_frac=hs_f,
            weight_fn=_shop_w,
        ):
            selected_pairs.append((it, lbl, 1.05))

    # 8. Remaining quota into Boosters, Celestial/Standard packs & smart `skip_pack`
    rem = max(0, target_turns - len(selected_pairs))
    q_skip_pack = min(rem, _q(120))
    rem -= q_skip_pack
    q_celestial = min(rem, _q(210))
    rem -= q_celestial
    q_booster = rem

    for sub_k, q, lbl, hs_f in (
        ("skip_pack", q_skip_pack, "packs:skip_pack", 0.15),
        ("pack_celestial", q_celestial, "packs:celestial_planet", 0.14),
        ("open_booster", q_booster, "packs:open_booster", 0.15),
    ):
        if q <= 0:
            continue
        for it in _sample_with_split(
            by_sub.get(sub_k, []),
            q,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            pred=_is_high_stake,
            target_pred_frac=hs_f,
            weight_fn=_shop_w,
        ):
            selected_pairs.append((it, lbl, 1.10))

    # Safety top-up if still short (strictly never adding extra `select_blind`)
    if len(selected_pairs) < target_turns:
        need = target_turns - len(selected_pairs)
        fallback = [
            it
            for it in s2_pool
            if it.uid not in used_uids and it.tool_name != "select_blind"
        ]
        for it in _sample_with_split(
            fallback,
            need,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            pred=_is_high_stake,
            target_pred_frac=0.14,
            weight_fn=_shop_w,
        ):
            selected_pairs.append((it, "shop:topup", 1.05))

    selected_pairs = selected_pairs[:target_turns]
    out = [
        _finalize_record(
            it,
            slice_name="spec_shop_pivots",
            curated_bucket=label,
            weight_mult=w_mult,
            min_w=0.4,
            max_w=5.0,
            max_chars=max_chars,
        )
        for it, label, w_mult in selected_pairs
    ]
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Specialist 3: `spec_endless_exec_think.jsonl` (6,000 turns)
# ---------------------------------------------------------------------------
def curate_endless_exec(
    pool: Sequence[AnnotatedTurn],
    *,
    target_turns: int = 6000,
    seed: int = 42,
    max_chars: int = 128,
) -> list[dict[str, Any]]:
    """Curate Ante 7+ / confirmed Endless engine execution turns (0% sub_a8, <=2% select_blind)."""
    rng = random.Random(seed + 303)
    s3_pool = [it for it in pool if it.s3_eligible]
    used_uids: set[tuple[str, int, int]] = set()
    seed_counts: Counter[tuple[str, int]] = Counter()
    scale = target_turns / 6000.0

    def _q(n: int) -> int:
        return max(1, int(round(n * scale))) if n > 0 else 0

    def _endless_w(it: AnnotatedTurn) -> float:
        w = float(it.rec.get("weight", 1.0))
        tier = str(it.rec.get("score_tier", ""))
        if tier == "ge_1e20":
            w *= 2.5
        elif tier == "ge_1e12":
            w *= 1.8
        elif tier == "ge_1e8":
            w *= 1.3
        if int(it.rec["ante"]) >= 12:
            w *= 1.35
        if it.rec.get("is_reorder"):
            w *= 1.25
        return w

    selected_pairs: list[tuple[AnnotatedTurn, str, float]] = []
    sb_cap = min(int(math.floor(0.02 * target_turns)), _q(100))
    sb_taken = 0

    def _take_all(items: Sequence[AnnotatedTurn], label: str, w_mult: float) -> None:
        nonlocal sb_taken
        for it in items:
            if it.uid in used_uids:
                continue
            if it.tool_name == "select_blind":
                if sb_taken >= sb_cap:
                    continue
                sb_taken += 1
            used_uids.add(it.uid)
            seed_counts[(it.rec["seed"], int(it.rec["stake"]))] += 1
            selected_pairs.append((it, label, w_mult))

    # --- Tier A: Mandatory 100% Inclusion of Ultra-High Tail & Rare Endless Actions ---
    # 1. ALL A15+ turns (non-sb + its ~10 sb turns, well under <= 100 cap!)
    a15_turns = [it for it in s3_pool if int(it.rec["ante"]) >= 15]
    _take_all(a15_turns, "tail_anchor:ante15_plus", 1.40)

    # 2. ALL >= 1e20 non-select_blind turns (100% of the 599 non-sb turns!)
    ge1e20_non_sb = [
        it for it in s3_pool if it.ep_best_dec >= Decimal("1e20") and it.tool_name != "select_blind"
    ]
    _take_all(ge1e20_non_sb, "tail_anchor:ge_1e20_all", 1.35)

    # 3. ALL winning Endless `reroll_boss` turns
    rb_all = [it for it in s3_pool if it.tool_name == "reroll_boss"]
    _take_all(rb_all, "endless_pivot:reroll_boss", 1.35)

    # 4. ALL >= 1e12 Ante 7+ joker/hand reorders & swaps
    ge1e12_reorders = [
        it
        for it in s3_pool
        if it.ep_best_dec >= Decimal("1e12")
        and int(it.rec["ante"]) >= 7
        and it.tool_name in ("reorder_jokers", "swap_joker", "reorder_hand", "swap_hand")
    ]
    _take_all(ge1e12_reorders, "tail_ge1e12:reorders", 1.35)

    # --- Tier B: Heavy >= 1e12 Endless Core (Ante 7+ across all 28 >= 1e12 runs) ---
    ge1e12_a7 = [
        it
        for it in s3_pool
        if it.ep_best_dec >= Decimal("1e12")
        and int(it.rec["ante"]) >= 7
        and it.tool_name != "select_blind"
    ]
    ge1e12_by_sub: dict[str, list[AnnotatedTurn]] = defaultdict(list)
    for it in ge1e12_a7:
        ge1e12_by_sub[it.s3_sub].append(it)

    for sub_k, q, lbl, wm in (
        ("exec_play_hand", _q(400), "tail_ge1e12:exec_play_hand", 1.30),
        ("exec_discard", _q(250), "tail_ge1e12:exec_discard", 1.25),
        ("use_consumable", _q(300), "tail_ge1e12:use_consumable", 1.30),
        ("pivot_buy_card", _q(210), "tail_ge1e12:pivot_buy_card", 1.25),
        ("pivot_sell_card", _q(150), "tail_ge1e12:pivot_sell_card", 1.25),
        ("shop_redeem_voucher", _q(90), "tail_ge1e12:redeem_voucher", 1.20),
        ("shop_buy_and_use", _q(90), "tail_ge1e12:buy_and_use", 1.20),
        ("shop_pick_pack", _q(90), "tail_ge1e12:pick_pack", 1.15),
    ):
        for it in _diverse_weighted_sample(
            ge1e12_by_sub.get(sub_k, []),
            q,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            weight_fn=_endless_w,
        ):
            selected_pairs.append((it, lbl, wm))

    # --- Tier C: Broad Multi-Seed Endless Execution across ge_1e8 / ge_1e6 / won_a8 ---
    # Stratified across all confirmed Endless engines & Ante 7+ turns for maximum generalization!
    broad_pool = [it for it in s3_pool if it.uid not in used_uids and it.tool_name != "select_blind"]
    broad_by_sub: dict[str, list[AnnotatedTurn]] = defaultdict(list)
    for it in broad_pool:
        broad_by_sub[it.s3_sub].append(it)

    def _is_deep_ante(it: AnnotatedTurn) -> bool:
        return int(it.rec["ante"]) >= 9

    # Balance broad selecting_hand execution across Endless archetypes so Baron/Mime/Serpent/Perkeo/Idol/Triboulet shine!
    # Sum = 2,860 -> Tier A (~1,452) + Tier B (1,580) + Tier C (2,860) + SB (90) = 5,982 (cleanly fills to 6,000!)
    broad_plan: list[tuple[str, int, str, float, bool]] = [
        ("reorder_jokers", _q(400), "endless_exec:reorder_jokers", 1.30, True),
        ("swap_joker", _q(150), "endless_exec:swap_joker", 1.25, True),
        ("reorder_hand", _q(180), "endless_exec:reorder_hand", 1.30, True),
        ("swap_hand", _q(90), "endless_exec:swap_hand", 1.25, True),
        ("exec_play_hand", _q(560), "endless_exec:play_hand", 1.20, True),
        ("exec_discard", _q(400), "endless_exec:discard", 1.15, True),
        ("use_consumable", _q(380), "endless_exec:use_consumable", 1.20, True),
        ("pivot_buy_card", _q(250), "endless_pivot:buy_card", 1.20, True),
        ("pivot_sell_card", _q(210), "endless_pivot:sell_card", 1.20, True),
        ("shop_redeem_voucher", _q(90), "endless_pivot:redeem_voucher", 1.15, False),
        ("shop_buy_and_use", _q(70), "endless_pivot:buy_and_use", 1.15, False),
        ("shop_pick_pack", _q(80), "endless_pivot:pick_pack", 1.10, False),
    ]

    for sub_k, q, lbl, wm, balance_arch in broad_plan:
        rem_slots = target_turns - len(selected_pairs) - max(0, sb_cap - sb_taken)
        if rem_slots <= 0:
            break
        take_q = min(q, rem_slots)
        cand = broad_by_sub.get(sub_k, [])
        if balance_arch:
            # Prefer confirmed Endless engines, balanced by archetype
            picked = _sample_balanced_by_key(
                cand,
                take_q,
                rng,
                used_uids=used_uids,
                seed_counts=seed_counts,
                key_fn=lambda x: x.rec["archetype"],
                pred=_is_deep_ante,
                target_pred_frac=0.65,
                weight_fn=_endless_w,
            )
        else:
            picked = _sample_with_split(
                cand,
                take_q,
                rng,
                used_uids=used_uids,
                seed_counts=seed_counts,
                pred=_is_deep_ante,
                target_pred_frac=0.65,
                weight_fn=_endless_w,
            )
        for it in picked:
            selected_pairs.append((it, lbl, wm))

    # Top up remaining non-select_blind slots (leaving exact room for capped select_blind)
    want_sb_more = max(0, sb_cap - sb_taken)
    rem_non_sb = max(0, target_turns - len(selected_pairs) - want_sb_more)
    if rem_non_sb > 0:
        topup_cand = [
            it
            for it in s3_pool
            if it.uid not in used_uids
            and it.tool_name != "select_blind"
            and it.s3_sub in ("exec_play_hand", "exec_discard", "use_consumable", "reorder_jokers", "pivot_buy_card", "pivot_sell_card")
        ]
        for it in _sample_balanced_by_key(
            topup_cand,
            rem_non_sb,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            key_fn=lambda x: x.rec["archetype"],
            pred=_is_deep_ante,
            target_pred_frac=0.70,
            weight_fn=_endless_w,
        ):
            selected_pairs.append((it, f"endless_topup:{it.s3_sub}", 1.15))

    # Capped `select_blind` (strictly <= 2% total, sampled from Ante 9+ Endless blinds)
    if want_sb_more > 0 and len(selected_pairs) < target_turns:
        sb_q = min(want_sb_more, target_turns - len(selected_pairs))
        sb_cand = [
            it for it in s3_pool if it.uid not in used_uids and it.tool_name == "select_blind" and int(it.rec["ante"]) >= 9
        ]
        if len(sb_cand) < sb_q:
            sb_cand = [it for it in s3_pool if it.uid not in used_uids and it.tool_name == "select_blind"]
        for it in _diverse_weighted_sample(
            sb_cand,
            sb_q,
            rng,
            used_uids=used_uids,
            seed_counts=seed_counts,
            weight_fn=_endless_w,
        ):
            selected_pairs.append((it, "endless_entry:select_blind_capped", 0.50))

    selected_pairs = selected_pairs[:target_turns]
    out = [
        _finalize_record(
            it,
            slice_name="spec_endless_exec",
            curated_bucket=label,
            weight_mult=w_mult,
            min_w=0.5,
            max_w=6.0,
            max_chars=max_chars,
        )
        for it, label, w_mult in selected_pairs
    ]
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Strict Tokenizer & Contract Verification (Reads Back Actual Files from Disk)
# ---------------------------------------------------------------------------
def verify_specialist_jsonl(
    path: Path,
    *,
    tokenizer: Any,
    expected_turns: int,
    slice_name: str,
    max_p99_think_tokens: float = 45.0,
    max_comp_tokens: int = 85,
) -> dict[str, Any]:
    """Read back a generated JSONL from disk and assert every token, format, and balance invariant."""
    records: list[dict[str, Any]] = []
    parse_errors = 0
    quarantined_seeds: list[str] = []
    think_tok_lens: list[int] = []
    comp_tok_no_eos: list[int] = []
    comp_tok_with_eos: list[int] = []
    think_char_lens: list[int] = []

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            rec = json.loads(s)
            records.append(rec)

            seed_val = str(rec.get("seed") or "")
            if is_quarantined_seed(seed_val):
                quarantined_seeds.append(seed_val)

            comp = str(rec.get("completion") or "")
            if comp.startswith("<think>") or "\n</think>\n\n<tool_call>\n" not in comp:
                parse_errors += 1
                continue

            rat = comp.split("\n</think>\n\n", 1)[0]
            parsed = parse_tool_call_json(comp)
            if parsed is None or parsed[0] != str(rec.get("tool_name") or ""):
                parse_errors += 1
                continue

            think_char_lens.append(len(rat))
            t_len = len(tokenizer.encode(rat, add_special_tokens=False))
            c_len = len(tokenizer.encode(comp, add_special_tokens=False))
            think_tok_lens.append(t_len)
            comp_tok_no_eos.append(c_len)
            comp_tok_with_eos.append(c_len + 1)

    think_char_lens.sort()
    think_tok_lens.sort()
    comp_tok_no_eos.sort()
    comp_tok_with_eos.sort()

    p99_think = _percentile(think_tok_lens, 0.99)
    max_comp_eos = comp_tok_with_eos[-1] if comp_tok_with_eos else 0
    max_comp_raw = comp_tok_no_eos[-1] if comp_tok_no_eos else 0

    # Hard assertions!
    if quarantined_seeds:
        raise AssertionError(f"[{slice_name}] Found {len(quarantined_seeds)} quarantined seeds: {quarantined_seeds[:10]}")
    if parse_errors != 0:
        raise AssertionError(f"[{slice_name}] Found {parse_errors} parse/format errors in {path}")
    if len(records) != expected_turns:
        raise AssertionError(f"[{slice_name}] Expected {expected_turns} turns, got {len(records)}")
    if p99_think > max_p99_think_tokens:
        raise AssertionError(f"[{slice_name}] p99(think_tokens)={p99_think:.1f} > {max_p99_think_tokens}")
    if max_comp_eos > max_comp_tokens:
        raise AssertionError(f"[{slice_name}] max(total_comp_tokens_with_eos)={max_comp_eos} > {max_comp_tokens}")

    # Specialist-specific structural invariants
    n = len(records)
    sb_cnt = sum(1 for r in records if r.get("tool_name") == "select_blind")
    a14_cnt = sum(1 for r in records if int(r.get("ante", 1)) <= 4)
    hs_cnt = sum(1 for r in records if int(r.get("stake", 1)) > 1)
    suba8_cnt = sum(1 for r in records if r.get("score_tier") == "sub_a8")
    lost_a8_cnt = sum(1 for r in records if not bool(r.get("won_ante8", False)))

    if slice_name == "spec_poker_drills":
        non_hand = sum(1 for r in records if r.get("phase") != "selecting_hand")
        if non_hand != 0:
            raise AssertionError(f"[spec_poker_drills] Found {non_hand} non-selecting_hand turns!")
    elif slice_name == "spec_shop_pivots":
        bad_ph = sum(1 for r in records if r.get("phase") not in ("shop", "pack_opening", "blind_select"))
        if bad_ph != 0:
            raise AssertionError(f"[spec_shop_pivots] Found {bad_ph} invalid-phase turns!")
        if sb_cnt / max(1, n) > 0.0200001:
            raise AssertionError(f"[spec_shop_pivots] select_blind share {sb_cnt}/{n} exceeds 2%!")
    elif slice_name == "spec_endless_exec":
        if suba8_cnt != 0 or lost_a8_cnt != 0:
            raise AssertionError(f"[spec_endless_exec] Found sub_a8={suba8_cnt}, lost_a8={lost_a8_cnt} (must be 0)!")
        if sb_cnt / max(1, n) > 0.0200001:
            raise AssertionError(f"[spec_endless_exec] select_blind share {sb_cnt}/{n} exceeds 2%!")

    base_summary = summarize_records(records)
    extra: dict[str, Any] = {
        "path": str(path),
        "by_curated_bucket": dict(Counter(str(r.get("curated_bucket", "")) for r in records).most_common()),
        "ante_1_to_4_turns": a14_cnt,
        "ante_1_to_4_pct": round(100.0 * a14_cnt / max(1, n), 2),
        "high_stake_turns": hs_cnt,
        "high_stake_pct": round(100.0 * hs_cnt / max(1, n), 2),
        "select_blind_turns": sb_cnt,
        "select_blind_pct": round(100.0 * sb_cnt / max(1, n), 2),
        "token_stats": {
            "think_chars": {
                "min": think_char_lens[0],
                "p50": round(_percentile(think_char_lens, 0.50), 1),
                "p90": round(_percentile(think_char_lens, 0.90), 1),
                "p99": round(_percentile(think_char_lens, 0.99), 1),
                "max": think_char_lens[-1],
            },
            "think_tokens": {
                "min": think_tok_lens[0],
                "mean": round(sum(think_tok_lens) / len(think_tok_lens), 2),
                "p50": round(_percentile(think_tok_lens, 0.50), 1),
                "p90": round(_percentile(think_tok_lens, 0.90), 1),
                "p99": round(p99_think, 1),
                "max": think_tok_lens[-1],
            },
            "total_comp_tokens_no_eos": {
                "min": comp_tok_no_eos[0],
                "mean": round(sum(comp_tok_no_eos) / len(comp_tok_no_eos), 2),
                "p50": round(_percentile(comp_tok_no_eos, 0.50), 1),
                "p90": round(_percentile(comp_tok_no_eos, 0.90), 1),
                "p99": round(_percentile(comp_tok_no_eos, 0.99), 1),
                "max": max_comp_raw,
            },
            "total_comp_tokens_with_eos": {
                "min": comp_tok_with_eos[0],
                "mean": round(sum(comp_tok_with_eos) / len(comp_tok_with_eos), 2),
                "p50": round(_percentile(comp_tok_with_eos, 0.50), 1),
                "p90": round(_percentile(comp_tok_with_eos, 0.90), 1),
                "p99": round(_percentile(comp_tok_with_eos, 0.99), 1),
                "max": max_comp_eos,
            },
        },
        "verification": {
            "parse_errors": parse_errors,
            "quarantined_seeds": len(quarantined_seeds),
            "p99_think_le_45": p99_think <= max_p99_think_tokens,
            "max_comp_with_eos_le_85": max_comp_eos <= max_comp_tokens,
            "all_passed": True,
        },
    }

    if slice_name == "spec_poker_drills":
        extra["by_poker_group"] = dict(Counter(str(r.get("poker_group", "")) for r in records).most_common())
        extra["by_poker_hand_type"] = dict(Counter(str(r.get("poker_hand_type", "")) for r in records).most_common())
    elif slice_name == "spec_shop_pivots":
        extra["sticker_turns"] = sum(1 for r in records if r.get("has_stake_sticker"))
        extra["stier_joker_items"] = dict(
            Counter(
                str(r.get("shop_item_name", ""))
                for r in records
                if r.get("shop_item_name") in S_TIER_SHOP_JOKERS and r.get("tool_name") in ("buy_card", "pick_pack")
            ).most_common()
        )
        extra["s_plus_voucher_items"] = dict(
            Counter(
                str(r.get("shop_item_name", ""))
                for r in records
                if r.get("shop_item_name") in S_PLUS_VOUCHERS and r.get("tool_name") == "redeem_voucher"
            ).most_common()
        )
        extra["deckfix_items"] = dict(
            Counter(
                str(r.get("shop_item_name", ""))
                for r in records
                if r.get("shop_item_name") in PRIORITY_DECKFIX_CONSUMABLES
                and r.get("tool_name") in ("buy_card", "buy_and_use", "pick_pack", "use_consumable")
            ).most_common()
        )
        extra["top_shop_items"] = dict(
            Counter(str(r.get("shop_item_name", "")) for r in records if r.get("shop_item_name")).most_common(40)
        )
    elif slice_name == "spec_endless_exec":
        extra["a15_plus_turns"] = sum(1 for r in records if int(r.get("ante", 1)) >= 15)
        extra["ge_1e12_plus_turns"] = sum(1 for r in records if r.get("score_tier") in ("ge_1e12", "ge_1e20", "naneinf"))
        extra["ge_1e20_plus_turns"] = sum(1 for r in records if r.get("score_tier") in ("ge_1e20", "naneinf"))

    base_summary.update(extra)
    return base_summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Curate three ultra-high-signal Stage 3 LoRA-Null specialist thinking datasets on CPU."
    )
    ap.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        default=list(DEFAULT_INPUT_DIRS),
        help="Teacher transcript directories (default: 5 verified clean BHT* directories)",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help="Output directory for curated JSONLs and summary.json",
    )
    ap.add_argument("--turns-per-specialist", type=int, default=6000, help="Exact turn count per specialist")
    ap.add_argument("--max-chars", type=int, default=128, help="Hard character cap on compact thinking rationale")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B", help="Tokenizer model ID for exact length audit")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    return ap


def main(argv: list[str] | None = None) -> int:
    t0 = time.time()
    args = build_arg_parser().parse_args(argv)

    input_paths = [
        (PROJECT_ROOT / p) if not Path(p).is_absolute() else Path(p) for p in args.inputs
    ]
    out_dir = (PROJECT_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[curate_specialists] CPU-only mode (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})", flush=True)
    print(f"[curate_specialists] Loading & annotating transcripts from {len(input_paths)} dirs...", flush=True)
    pool, source_meta = load_and_annotate_pool(input_paths)
    print(
        f"[curate_specialists] Loaded {source_meta['total_clean_turns_loaded']:,} clean turns "
        f"from {source_meta['episodes_kept']:,}/{source_meta['episodes_loaded']:,} episodes "
        f"(0 quarantined) in {time.time() - t0:.1f}s.",
        flush=True,
    )

    n_each = int(args.turns_per_specialist)
    t_cur = time.time()
    poker_recs = curate_poker_drills(pool, target_turns=n_each, seed=int(args.seed), max_chars=int(args.max_chars))
    shop_recs = curate_shop_pivots(pool, target_turns=n_each, seed=int(args.seed), max_chars=int(args.max_chars))
    endless_recs = curate_endless_exec(pool, target_turns=n_each, seed=int(args.seed), max_chars=int(args.max_chars))
    print(f"[curate_specialists] Curated 3 x {n_each:,} specialist datasets in {time.time() - t_cur:.1f}s.", flush=True)

    out_files = {
        "spec_poker_drills": (out_dir / "spec_poker_drills_think.jsonl", poker_recs),
        "spec_shop_pivots": (out_dir / "spec_shop_pivots_think.jsonl", shop_recs),
        "spec_endless_exec": (out_dir / "spec_endless_exec_think.jsonl", endless_recs),
    }

    for sname, (fp, recs) in out_files.items():
        write_jsonl(recs, fp)
        print(f"[curate_specialists] Wrote {len(recs):,} turns -> {fp}", flush=True)

    print(f"[curate_specialists] Loading CPU tokenizer `{args.model_id}` for strict verification...", flush=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    verified_summaries: dict[str, Any] = {}
    for sname, (fp, _) in out_files.items():
        v_sum = verify_specialist_jsonl(
            fp,
            tokenizer=tokenizer,
            expected_turns=n_each,
            slice_name=sname,
            max_p99_think_tokens=45.0,
            max_comp_tokens=85,
        )
        verified_summaries[sname] = v_sum
        ts = v_sum["token_stats"]
        print(
            f"[curate_specialists] VERIFIED {sname}: n={v_sum['num_turns']} | seeds={v_sum['unique_seeds']} | "
            f"A1-4={v_sum['ante_1_to_4_pct']}% | high_stake={v_sum['high_stake_pct']}% | "
            f"select_blind={v_sum['select_blind_pct']}% | "
            f"think_tok(p50={ts['think_tokens']['p50']}, p99={ts['think_tokens']['p99']}, max={ts['think_tokens']['max']}) | "
            f"comp+eos(p99={ts['total_comp_tokens_with_eos']['p99']}, max={ts['total_comp_tokens_with_eos']['max']}) | PASS",
            flush=True,
        )

    summary_payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_id": args.model_id,
        "turns_per_specialist": n_each,
        "seed": int(args.seed),
        "max_chars": int(args.max_chars),
        "elapsed_sec": round(time.time() - t0, 2),
        "source_pool": source_meta,
        "specialists": verified_summaries,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[curate_specialists] Saved summary -> {summary_path} (total {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

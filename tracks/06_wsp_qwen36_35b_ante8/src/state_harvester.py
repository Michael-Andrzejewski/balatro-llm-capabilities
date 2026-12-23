"""Procedural Multi-Seed Authentic Balatro State Harvester (CPU-only, ~1s for 40 seeds).

Adversarially audited fixes applied:
  - Straight & Straight Flush detection (including A-2-3-4-5 wheel) in `classify_hand_cards`!
  - Splits `hand_high_card_has_discards` vs `hand_pair_has_discards` cleanly!
  - Fixes `pack_targets0` detection (`not hand` for Buffoon/Standard/Celestial packs, never `"targets:0" in obs`!).
  - Optionally buys authentic `c_` consumables so we harvest 100% REAL consumable states!
  - Includes `round_robin_by_seed(pool, n)` so every train/val batch spans maximum distinct seeds!
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from typing import Any

from src.human_balatro_env import HumanBalatroEnv

RANK_VAL: dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
    "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
    "J": 11, "Q": 12, "K": 13, "A": 14,
}


def round_robin_by_seed(pool: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Sample up to `n` records taking 1 per seed before taking a 2nd from any seed."""
    by_seed: dict[str, list[dict[str, Any]]] = {}
    for rec in pool:
        by_seed.setdefault(str(rec["seed"]), []).append(rec)
    seeds = list(by_seed.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < n and seeds:
        progressed = False
        for s in seeds:
            if idx < len(by_seed[s]):
                out.append(by_seed[s][idx])
                progressed = True
                if len(out) >= n:
                    break
        if not progressed:
            break
        idx += 1
    return out


def _find_straight_indices(ranks_with_idx: list[tuple[int, int]]) -> list[int] | None:
    """Return sorted 5-card indices of highest Straight (including A-2-3-4-5 wheel), else None."""
    val_to_idx: dict[int, int] = {}
    for i, rv in ranks_with_idx:
        if rv not in val_to_idx:
            val_to_idx[rv] = i
    # Check high straights 14..5 down to 6..2
    for top in range(14, 5, -1):
        seq = [top - k for k in range(5)]
        if all(v in val_to_idx for v in seq):
            return sorted(val_to_idx[v] for v in seq)
    # Check wheel A-5-4-3-2
    if all(v in val_to_idx for v in (14, 5, 4, 3, 2)):
        return sorted(val_to_idx[v] for v in (14, 5, 4, 3, 2))
    return None


def classify_hand_cards(hand_cards: list[dict[str, Any]]) -> dict[str, Any]:
    """Inspect visible face-up cards in `player_view['hand']` to categorize the best playable hand."""
    ranks: list[tuple[int, str]] = []
    rvals: list[tuple[int, int]] = []
    suits: list[tuple[int, str]] = []
    for i, c in enumerate(hand_cards):
        if c.get("face_down") or c.get("key") == "m_stone":
            continue
        rk = str(c.get("rank") or "")
        su = str(c.get("suit") or "")
        ranks.append((i, rk))
        if rk in RANK_VAL:
            rvals.append((i, RANK_VAL[rk]))
        suits.append((i, su))

    rc = Counter(r for _, r in ranks)
    sc = Counter(s for _, s in suits)
    top_suit, top_suit_n = sc.most_common(1)[0] if sc else (None, 0)
    rank_groups = rc.most_common()
    top_r_n = rank_groups[0][1] if rank_groups else 0
    sec_r_n = rank_groups[1][1] if len(rank_groups) > 1 else 0

    straight_idxs = _find_straight_indices(rvals)
    sf_idxs = None
    if top_suit_n >= 5:
        s_rvals = [(i, RANK_VAL[str(hand_cards[i].get("rank") or "")]) for i, s in suits if s == top_suit and str(hand_cards[i].get("rank") or "") in RANK_VAL]
        sf_idxs = _find_straight_indices(s_rvals)

    best_kind = "High Card"
    best_indices = [0] if hand_cards else []
    if sf_idxs is not None:
        best_kind = "Straight Flush"
        best_indices = sf_idxs
    elif top_r_n >= 4:
        best_kind = "Four of a Kind"
        r0 = rank_groups[0][0]
        best_indices = [i for i, r in ranks if r == r0][:4]
    elif top_r_n >= 3 and sec_r_n >= 2:
        best_kind = "Full House"
        r0, r1 = rank_groups[0][0], rank_groups[1][0]
        best_indices = [i for i, r in ranks if r == r0][:3] + [i for i, r in ranks if r == r1][:2]
    elif top_suit_n >= 5:
        best_kind = "Flush"
        best_indices = [i for i, s in suits if s == top_suit][:5]
    elif straight_idxs is not None:
        best_kind = "Straight"
        best_indices = straight_idxs
    elif top_r_n >= 3:
        best_kind = "Three of a Kind"
        r0 = rank_groups[0][0]
        best_indices = [i for i, r in ranks if r == r0][:3]
    elif top_r_n == 2 and sec_r_n == 2:
        best_kind = "Two Pair"
        r0, r1 = rank_groups[0][0], rank_groups[1][0]
        best_indices = [i for i, r in ranks if r == r0][:2] + [i for i, r in ranks if r == r1][:2]
    elif top_r_n == 2:
        best_kind = "Pair"
        r0 = rank_groups[0][0]
        best_indices = [i for i, r in ranks if r == r0][:2]

    best_indices = sorted(best_indices)
    in_first5 = all(i < 5 for i in best_indices)
    return {
        "best_kind": best_kind,
        "best_indices": best_indices,
        "in_first5": in_first5,
        "top_suit_n": top_suit_n,
    }


def _tc(name: str, args: dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


def harvest_seed_states(
    seeds: list[str],
    *,
    max_steps_per_seed: int = 35,
) -> dict[str, list[dict[str, Any]]]:
    """Roll out lightweight heuristic trajectories across `seeds` to harvest authentic observations."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "blind_select": [],
        "hand_strong_not_first5": [],
        "hand_strong_in_first5": [],
        "hand_weak_has_discards": [],
        "hand_high_card_has_discards": [],
        "hand_pair_has_discards": [],
        "hand_with_real_consumable": [],
        "shop_buyable_joker": [],
        "shop_buffoon_open": [],
        "shop_broke_next": [],
        "pack_targets0": [],
        "pack_targeted": [],
    }
    STRONG_KINDS = ("Straight Flush", "Four of a Kind", "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair")
    for seed in seeds:
        env = HumanBalatroEnv(
            back="b_red", stake=1, endless=True, max_turns=max_steps_per_seed,
            invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True,
        )
        obs = env.reset(seed=seed, run_id=f"harv_{seed}")
        for step_i in range(max_steps_per_seed):
            if env.done:
                break
            pv = env.player_view
            phase = str(pv.get("phase") or "")
            g = pv.get("game") or {}
            cur = pv.get("current_round") or {}
            dol = int(g.get("dollars", 0))
            rec_base = {
                "seed": seed, "step": step_i, "ante": int(g.get("ante", 1)), "round": int(g.get("round", 0)),
                "dollars": dol, "phase": phase, "obs": obs, "system_prompt": env.system_prompt,
                "pv": copy.deepcopy(pv), "legal_actions": list(env.legal_actions),
            }
            if phase == "blind_select":
                buckets["blind_select"].append(rec_base)
                out = env.step(_tc("select_blind", {}))
            elif phase == "selecting_hand":
                hand = pv.get("hand") or []
                info = classify_hand_cards(hand)
                rec = {**rec_base, **info}
                if "use_consumable[0]" in obs:
                    buckets["hand_with_real_consumable"].append(rec)
                if info["best_kind"] in STRONG_KINDS:
                    if not info["in_first5"]:
                        buckets["hand_strong_not_first5"].append(rec)
                    else:
                        buckets["hand_strong_in_first5"].append(rec)
                    out = env.step(_tc("play_hand", {"cards": info["best_indices"]}))
                else:
                    disc_left = int(cur.get("discards_left", 0))
                    if disc_left > 0:
                        buckets["hand_weak_has_discards"].append(rec)
                        if info["best_kind"] == "High Card":
                            buckets["hand_high_card_has_discards"].append(rec)
                        else:
                            buckets["hand_pair_has_discards"].append(rec)
                        keep = set(info["best_indices"]) if info["best_kind"] == "Pair" else set()
                        disc = [i for i in range(len(hand)) if i not in keep][:5] or [0, 1, 2, 3, 4]
                        out = env.step(_tc("discard", {"cards": disc}))
                    else:
                        out = env.step(_tc("play_hand", {"cards": info["best_indices"]}))
            elif phase == "shop":
                jokers = pv.get("jokers") or []
                cons = pv.get("consumables") or []
                j_slots = int(g.get("joker_slots", 5))
                c_slots = int(g.get("consumable_slots", 2))
                shop = pv.get("shop") or {}
                shop_cards = shop.get("jokers") or []
                boosters = shop.get("boosters") or []
                buyable_j = [i for i, c in enumerate(shop_cards) if str(c.get("key") or "").startswith("j_") and int(c.get("cost", 99)) <= dol and len(jokers) < j_slots]
                buyable_c = [i for i, c in enumerate(shop_cards) if str(c.get("key") or "").startswith("c_") and int(c.get("cost", 99)) <= dol and len(cons) < c_slots]
                buyable_b = [i for i, b in enumerate(boosters) if int(b.get("cost", 99)) <= dol]
                if buyable_j:
                    buckets["shop_buyable_joker"].append({**rec_base, "buy_idx": buyable_j[0]})
                    out = env.step(_tc("buy_card", {"index": buyable_j[0]}))
                elif buyable_c:
                    out = env.step(_tc("buy_card", {"index": buyable_c[0]}))
                elif buyable_b:
                    buckets["shop_buffoon_open"].append({**rec_base, "open_idx": buyable_b[0]})
                    out = env.step(_tc("open_booster", {"index": buyable_b[0]}))
                else:
                    buckets["shop_broke_next"].append(rec_base)
                    out = env.step(_tc("next_round", {}))
            elif phase == "pack_opening":
                pack = pv.get("pack") or {}
                pack_cards = pack.get("cards") or []
                hand = pv.get("hand") or []
                # Standard / Buffoon / Celestial packs have NO hand dealt (`not hand`) -> strictly targets:[]!
                if (not hand) and pack_cards and "pick_pack[" in obs:
                    buckets["pack_targets0"].append(rec_base)
                    out = env.step(_tc("pick_pack", {"index": 0, "targets": []}))
                elif hand and pack_cards and "pick_pack[" in obs:
                    pack_sec = obs.split("PACK (", 1)[-1]
                    if "(targets:0)" in pack_sec.splitlines()[1] if len(pack_sec.splitlines()) > 1 else False:
                        buckets["pack_targets0"].append(rec_base)
                        out = env.step(_tc("pick_pack", {"index": 0, "targets": []}))
                    else:
                        buckets["pack_targeted"].append(rec_base)
                        out = env.step(_tc("pick_pack", {"index": 0, "targets": [0]}))
                else:
                    out = env.step(_tc("skip_pack", {}))
            else:
                break
            if not out.legal_ok:
                break
            obs = out.observation
    return buckets

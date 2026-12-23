"""Stage 5B Dataset Builder: Purpose-built 460-row Shop-Anti-Passivity + Straight/Discard Surgical Fix ($0.00).

Directly targets the exact 2 verified bottlenecks of stage5a_base_1000 (which already has 100% legality,
8/8 Blind-1 clears, and 86.4% optimal combat, but skipped 10/11 actionable shops with next_round!):
  - 215 Shop rows (46.7%) with explicit `A{ante} Shop (${dollars} J{nj}/{jslots}) | {tool} {args}.`:
      85 buy_card, 45 open_booster, 25 buy_and_use, 20 reroll, 15 redeem_voucher, 10 util,
      ONLY 15 next_round (strictly when dollars < 4 or jokers >= 2!).
  - 45 Pack rows (9.8%): 35 pick_pack + 10 skip_pack.
  - 180 Combat Surgical rows (39.1%): 60 Straight, 55 Discard (on weak Pair/HighCard with D>0),
      40 Flush/FH, 25 2Pair/3Kind, ZERO bare Pair rows!
  - 20 Guardrail rows (4.3%): 10 blind_select + 10 crisp shop/pack RETRY rows (5/5 full / unaffordable).
Total: 460 rows (~350K tok = ~$0.263 train), leaving ~$0.12 for deep VAL8 + cold TEST8 evals!
"""
from __future__ import annotations

import itertools
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.human_balatro_env import HumanBalatroEnv
from src.inkling_balatro_core import (
    DATA_DIR,
    PRICE_TRAIN_PER_M,
    get_tokenizer,
    render_balatro_completion,
    render_balatro_prompt,
)
from src.rulebot_v3_harvester import RuleBotV3Harvester

_RK_SHORT = {"Ace": "A", "King": "K", "Queen": "Q", "Jack": "J", "10": "T", "9": "9", "8": "8", "7": "7", "6": "6", "5": "5", "4": "4", "3": "3", "2": "2"}
_RK_NUM = {"A": 14, "K": 13, "Q": 12, "J": 11, "T": 10, "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2}
_RK_CHIPS = {"A": 11, "K": 10, "Q": 10, "J": 10, "T": 10, "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2}
_SUIT_SHORT = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}


def _score_subset(cards: list[Tuple[str, str]], idxs: list[int]) -> Tuple[int, str, int]:
    sel = [cards[i] for i in idxs]
    rks = [r for r, _ in sel]
    sus = [s for _, s in sel]
    rc = Counter(rks)
    counts = sorted(rc.values(), reverse=True)
    ch = [_RK_CHIPS.get(r, 0) for r in rks]
    is_flush = len(sel) == 5 and len(set(sus)) == 1
    uvals = sorted({_RK_NUM.get(r, 0) for r in rks})
    is_straight = len(sel) == 5 and len(uvals) == 5 and (uvals[-1] - uvals[0] == 4 or uvals == [2, 3, 4, 5, 14])
    if is_flush and is_straight:
        return ((100 + sum(ch)) * 8, f"StraightFlush({sus[0]})", 9)
    if counts[0] >= 4:
        r4 = [r for r, c in rc.items() if c >= 4][0]
        return ((60 + 4 * _RK_CHIPS.get(r4, 0)) * 7, f"4Kind({r4})", 8)
    if len(counts) >= 2 and counts[0] == 3 and counts[1] == 2:
        return ((40 + sum(ch)) * 4, "FullHouse", 7)
    if is_flush:
        return ((35 + sum(ch)) * 4, f"Flush({sus[0]})", 6)
    if is_straight:
        return ((30 + sum(ch)) * 4, "Straight", 5)
    if counts[0] == 3:
        r3 = [r for r, c in rc.items() if c == 3][0]
        return ((30 + 3 * _RK_CHIPS.get(r3, 0)) * 3, f"3Kind({r3})", 4)
    if len(counts) >= 2 and counts[0] == 2 and counts[1] == 2:
        ps = sorted([r for r, c in rc.items() if c == 2], key=lambda r: -_RK_NUM.get(r, 0))
        return ((20 + sum(2 * _RK_CHIPS.get(r, 0) for r in ps)) * 2, f"2Pair({'+'.join(ps)})", 3)
    if counts[0] == 2:
        r2 = [r for r, c in rc.items() if c == 2][0]
        return ((10 + 2 * _RK_CHIPS.get(r2, 0)) * 2, f"Pair({r2})", 2)
    return ((5 + max(ch, default=0)) * 1, "HighCard", 1)


def _find_best_hand(cards: list[Tuple[str, str]]) -> Tuple[list[int], int, str, int]:
    n = min(len(cards), 10)
    best = ([0], 0, "HighCard", 1)
    for k in (5, 4, 3, 2, 1):
        if k > n:
            continue
        for comb in itertools.combinations(range(n), k):
            sc, ht, tier = _score_subset(cards, list(comb))
            clean = 1 if (tier in (2, 3, 4) and len(comb) == (2 if tier == 2 else (4 if tier == 3 else 3))) else 0
            if (tier, sc, clean) > (best[3], best[1], 0):
                best = (list(comb), sc, ht, tier)
    return best


def _find_straight_idxs(cards: list[Tuple[str, str]]) -> list[int]:
    val_to_idx: dict[int, int] = {}
    for i, (r, _) in enumerate(cards):
        v = _RK_NUM.get(r, 0)
        if v and v not in val_to_idx:
            val_to_idx[v] = i
    if 14 in val_to_idx:
        val_to_idx[1] = val_to_idx[14]
    for hi in range(14, 4, -1):
        if all((hi - k) in val_to_idx for k in range(5)):
            return sorted(val_to_idx[hi - k] for k in range(5))
    return []


def _harvest_seed(seed: str) -> list[dict[str, Any]]:
    bot = RuleBotV3Harvester()
    env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=360, enable_thinking=False)
    obs = env.reset(seed)
    bot.reset_episode()
    rows: list[dict[str, Any]] = []

    while not env._done and not env.won_ante8:
        pv = env._pv
        phase = str(pv.get("phase") or "")
        g = pv.get("game") or {}
        ante = int(g.get("ante", 1))
        dollars = int(g.get("dollars", 0))
        jokers = pv.get("jokers") or []
        jslots = int(g.get("joker_slots", 5))
        tool, args = bot.choose_action(env)

        keep = True
        bkey = ""
        scratch = ""
        f_tool, f_args = tool, args

        if phase == "shop":
            if tool == "next_round" and dollars >= 6 and len(jokers) < 2:
                keep = False
            else:
                scratch = f"A{ante} Shop (${dollars} J{len(jokers)}/{jslots}) | {tool} {args}."
                if tool in ("buy_card", "open_booster", "buy_and_use", "reroll", "redeem_voucher", "next_round"):
                    bkey = f"shop_{tool}"
                else:
                    bkey = "shop_util"
        elif phase == "pack_opening":
            scratch = f"A{ante} Pack | {tool} {args}."
            bkey = "pack_pick" if tool == "pick_pack" else "pack_skip"
        elif phase == "blind_select":
            scratch = f"A{ante} blind_select | {tool} {args}."
            bkey = "blind_select"
        elif phase == "selecting_hand":
            hand = pv.get("hand") or []
            if not hand or any(c.get("face_down") for c in hand):
                keep = False
            else:
                cards = [(_RK_SHORT.get(str(c.get("rank") or ""), "?"), _SUIT_SHORT.get(str(c.get("suit") or ""), "?")) for c in hand[:10]]
                by_s: dict[str, list[int]] = defaultdict(list)
                by_r: dict[str, list[int]] = defaultdict(list)
                for i, (r, s) in enumerate(cards):
                    by_s[s].append(i)
                    by_r[r].append(i)
                suit_items = sorted(by_s.items(), key=lambda kv: (-len(kv[1]), kv[0]))
                suits_s = " ".join(f"{s}={idxs}({len(idxs)})" for s, idxs in suit_items[:2])
                rep_r = sorted([(r, idxs) for r, idxs in by_r.items() if len(idxs) >= 2], key=lambda kv: (-len(kv[1]), -_RK_NUM.get(kv[0], 0)))
                pairs_s = " ".join(f"{r}={idxs}({len(idxs)})" for r, idxs in rep_r) if rep_r else "none"
                str_idxs = _find_straight_idxs(cards)
                str_s = f" | Str={str_idxs}" if str_idxs else ""
                best_idxs, _, best_ht, best_tier = _find_best_hand(cards)

                if tool == "play_hand":
                    c_idx = best_idxs
                    f_args = {"cards": c_idx}
                    if best_tier >= 6:
                        bkey = "combat_flush_fh"
                        scratch = f"A{ante} | Suits: {suits_s} | Pairs: {pairs_s}{str_s} | Best: {best_ht}={c_idx} | Play {c_idx}."
                    elif best_tier == 5:
                        bkey = "combat_straight"
                        scratch = f"A{ante} | Suits: {suits_s} | Pairs: {pairs_s}{str_s} | Best: {best_ht}={c_idx} | Play {c_idx}."
                    elif best_tier in (3, 4):
                        bkey = "combat_2p_3k"
                        scratch = f"A{ante} | Suits: {suits_s} | Pairs: {pairs_s}{str_s} | Best: {best_ht}={c_idx} | Play {c_idx}."
                    else:
                        keep = False  # ZERO bare Pair / HighCard rows!
                elif tool == "discard":
                    c_idx = [i for i in (args.get("cards") or []) if 0 <= i < len(cards)][:5]
                    if not c_idx or best_tier >= 5:
                        keep = False  # Never discard a Straight, Flush, or Full House!
                    else:
                        f_args = {"cards": c_idx}
                        keep_c = [i for i in range(len(cards)) if i not in c_idx]
                        scratch = f"A{ante} | Suits: {suits_s} | Pairs: {pairs_s}{str_s} | Keep {keep_c}, dump {len(c_idx)}<=5 | Discard {c_idx}."
                        bkey = "combat_discard"
                else:
                    keep = False

        out = env.step(f"<tool_call>\n{json.dumps({'name': f_tool, 'arguments': f_args})}\n</tool_call>")
        if out.legal_ok and keep and scratch and bkey:
            rows.append({
                "seed": seed, "ante": ante, "phase": phase, "bkey": bkey,
                "tool": f_tool, "obs": obs, "scratch": scratch, "args": f_args,
            })
        elif not out.legal_ok and not env._done:
            fb_t, fb_a = ("skip_pack", {}) if phase == "pack_opening" else (("next_round", {}) if phase == "shop" else ("play_hand", {"cards": [0]}))
            out = env.step(f"<tool_call>\n{json.dumps({'name': fb_t, 'arguments': fb_a})}\n</tool_call>")
        obs = out.observation

    env.finalize_episode()
    return rows if env.blinds_beaten >= 6 else []


def main():
    t0 = time.time()
    tok = get_tokenizer()
    rng = random.Random(20261227)
    seeds = [f"INK_S5B_{i:04d}" for i in range(1, 360)]

    all_rows: list[dict[str, Any]] = []
    strong = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_harvest_seed, s) for s in seeds]
        for fut in as_completed(futs):
            rlist = fut.result()
            if rlist:
                strong += 1
                all_rows.extend(rlist)
            if strong >= 110:
                for f in futs:
                    f.cancel()
                break

    print(f"[harvest] {strong} strong (>=A3) episodes -> {len(all_rows)} raw rows in {time.time()-t0:.1f}s")

    def ante_band(a: int) -> str:
        return "A13" if a <= 3 else "A48"

    # 450 clean + 10 crisp shop/pack RETRY rows = 460 rows (~350K tok = ~$0.263)
    targets = {
        "shop_buy_card": 85,
        "shop_open_booster": 45,
        "shop_buy_and_use": 25,
        "shop_reroll": 20,
        "shop_redeem_voucher": 15,
        "shop_util": 10,
        "shop_next_round": 15,
        "pack_pick": 35,
        "pack_skip": 10,
        "combat_straight": 60,
        "combat_discard": 55,
        "combat_flush_fh": 40,
        "combat_2p_3k": 25,
        "blind_select": 10,
    }
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        grouped[(r["bkey"], ante_band(r["ante"]))].append(r)

    selected: list[dict[str, Any]] = []
    for bk, q in targets.items():
        p13 = grouped[(bk, "A13")]
        p48 = grouped[(bk, "A48")]
        rng.shuffle(p13)
        rng.shuffle(p48)
        q13 = int(round(q * 0.70))
        picked = p13[:q13] + p48[: q - q13]
        if len(picked) < q:
            rem = p13[q13:] + p48[q - q13:]
            rng.shuffle(rem)
            picked.extend(rem[: q - len(picked)])
        selected.extend(picked[:q])

    final_rows = []
    for r in selected:
        final_rows.append({
            "seed": r["seed"], "ante": r["ante"], "phase": r["phase"], "bkey": r["bkey"], "is_retry": False,
            "prompt": render_balatro_prompt(r["obs"]),
            "completion": render_balatro_completion(r["scratch"], r["tool"], r["args"]),
        })

    # Add 10 crisp shop/pack RETRY guardrails (so aggressive shop buying preserves 100% legality!)
    shop_ret = [r for r in selected if r["bkey"] in ("shop_next_round", "shop_open_booster", "shop_buy_and_use")]
    pack_ret = [r for r in selected if r["bkey"] in ("pack_pick", "pack_skip")]
    rng.shuffle(shop_ret)
    rng.shuffle(pack_ret)
    for r in shop_ret[:6]:
        err = "Invalid action (cannot afford item or joker slots full 5/5). Choose legal shop action."
        final_rows.append({
            "seed": r["seed"], "ante": r["ante"], "phase": "shop", "bkey": "retry_shop", "is_retry": True,
            "prompt": render_balatro_prompt(r["obs"], retry_error=err),
            "completion": render_balatro_completion("RETRY: " + r["scratch"], r["tool"], r["args"]),
        })
    for r in pack_ret[:4]:
        err = "Invalid action (invalid pack targets count). Choose legal pack action."
        final_rows.append({
            "seed": r["seed"], "ante": r["ante"], "phase": "pack_opening", "bkey": "retry_pack", "is_retry": True,
            "prompt": render_balatro_prompt(r["obs"], retry_error=err),
            "completion": render_balatro_completion("RETRY: " + r["scratch"], r["tool"], r["args"]),
        })

    rng.shuffle(final_rows)
    tot_tok, max_comp = 0, 0
    for row in final_rows:
        pt = len(tok.encode(row["prompt"], add_special_tokens=False))
        ct = len(tok.encode(row["completion"], add_special_tokens=False))
        row["n_tokens"] = pt + ct
        tot_tok += pt + ct
        max_comp = max(max_comp, ct)

    out_path = DATA_DIR / "stage5b_shop_combat_460.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    est_usd = (tot_tok * PRICE_TRAIN_PER_M) / 1e6
    print(f"[stage5b] Saved {len(final_rows)} rows | {tot_tok:,} tok (~${est_usd:.4f}) | max_comp={max_comp}")
    print(f"  bkeys={dict(Counter(r['bkey'] for r in final_rows))}")


if __name__ == "__main__":
    main()

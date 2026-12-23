"""Build Stage 1 Uniform-Ante Computational-Scratchpad SFT dataset on local CPU ($0.00).

Fixes the exact c159 Ante-1 0-discard habit by:
  1. Harvesting won_ante8==True trajectories on disjoint INK_TRN_* seeds via RuleBotV3Harvester.
  2. Writing an explicit 40-80 token computational scratchpad strictly from visible player_view fields:
     - selecting_hand: Suits=[...] | Pairs=[...] | Str=[...] | Pace -> Action
     - shop / pack_opening / blind_select: concise state + LEGAL check -> Action
  3. Filtering out weak Ante-1 0-discard High Card / low Pair plays when discards are available.
  4. Adding ~12% exact `ERROR: Invalid action (...)` retry-recovery turns for ~100% live legality.
  5. Budgeting total tokens (~550K) so Stage 1 SFT stays around ~$0.41 on Tinker.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jackdaw.engine.actions as act
from src.human_balatro_env import HumanBalatroEnv
from src.inkling_balatro_core import (
    DATA_DIR,
    PRICE_TRAIN_PER_M,
    get_tokenizer,
    render_balatro_completion,
    render_balatro_prompt,
)
from src.rulebot_v3_harvester import RuleBotV3Harvester

_RK_SHORT = {
    "Ace": "A", "King": "K", "Queen": "Q", "Jack": "J", "10": "T",
    "9": "9", "8": "8", "7": "7", "6": "6", "5": "5", "4": "4", "3": "3", "2": "2",
}
_RK_NUM = {
    "Ace": 14, "King": 13, "Queen": 12, "Jack": 11, "10": 10,
    "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2,
}
_SUIT_SHORT = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}


def _find_straight_indices(hand: list[dict[str, Any]]) -> list[int]:
    val_to_idx: dict[int, int] = {}
    for i, c in enumerate(hand):
        v = _RK_NUM.get(str(c.get("rank") or ""), 0)
        if v and v not in val_to_idx:
            val_to_idx[v] = i
    if 14 in val_to_idx:
        val_to_idx[1] = val_to_idx[14]
    for hi in range(14, 4, -1):
        if all((hi - k) in val_to_idx for k in range(5)):
            return sorted(val_to_idx[hi - k] for k in range(5))
    return []


def build_scratchpad(pv: dict[str, Any], legal: list[Any], tool: str, args: dict[str, Any], is_retry: bool = False) -> str:
    ph = str(pv.get("phase") or "")
    g = pv.get("game") or {}
    cur = pv.get("current_round") or {}
    ante = int(g.get("ante", 1))
    dollars = int(g.get("dollars", 0))
    prefix = "ERROR recovery: previous move illegal; check LEGAL TOOLS. " if is_retry else ""

    if ph == "selecting_hand":
        hand = pv.get("hand") or []
        b = pv.get("blind") or {}
        chips = int(g.get("chips", 0))
        req = int(b.get("chips", 0))
        h_left = max(1, int(cur.get("hands_left", 1)))
        d_left = int(cur.get("discards_left", 0))
        pace = max(0, (req - chips + h_left - 1) // h_left)

        suit_map: dict[str, list[int]] = defaultdict(list)
        rank_map: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(hand[:12]):
            su = _SUIT_SHORT.get(str(c.get("suit") or ""), "?")
            rk = _RK_SHORT.get(str(c.get("rank") or ""), "?")
            suit_map[su].append(i)
            rank_map[rk].append(i)

        suit_items = sorted(suit_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        suits_s = " ".join(f"{su}={idxs}({len(idxs)})" for su, idxs in suit_items)
        rep_ranks = sorted(
            [(rk, idxs) for rk, idxs in rank_map.items() if len(idxs) >= 2],
            key=lambda kv: (-len(kv[1]), -_RK_NUM.get(kv[0], 0)),
        )
        ranks_s = " ".join(f"{rk}={idxs}({len(idxs)})" for rk, idxs in rep_ranks) if rep_ranks else "none"
        str_idxs = _find_straight_indices(hand[:12])
        str_s = f" | Str={str_idxs}" if str_idxs else ""

        if tool == "play_hand":
            return f"{prefix}A{ante} {chips}/{req} H{h_left} D{d_left} pace={pace} | Suits: {suits_s} | Pairs: {ranks_s}{str_s} | Play {args.get('cards', [])}."
        if tool == "discard":
            return f"{prefix}A{ante} {chips}/{req} H{h_left} D{d_left} pace={pace} | Suits: {suits_s} | Pairs: {ranks_s}{str_s} | Discard {args.get('cards', [])} to draw stronger."
        return f"{prefix}A{ante} {chips}/{req} H{h_left} D{d_left} | Use {tool} {args}."

    if ph == "shop":
        jokers = pv.get("jokers") or []
        jslots = int(g.get("joker_slots", 5))
        return f"{prefix}A{ante} ${dollars} J{len(jokers)}/{jslots} Shop | Legal move: {tool} {args}."

    if ph == "pack_opening":
        return f"{prefix}A{ante} Pack opening | Choose {tool} {args}."

    return f"{prefix}A{ante} {ph} | Choose {tool} {args}."


def make_synthetic_retry_error(phase: str, tool: str) -> str:
    if phase == "selecting_hand":
        return "Invalid action (cannot play/discard more than 5 cards or invalid card index). State unchanged; choose a legal action."
    if phase == "shop":
        return "Invalid action (cannot afford item or joker slots full or invalid index). State unchanged; choose a legal action."
    if phase == "pack_opening":
        return "Invalid action (pack card requires valid targets or invalid pack index). State unchanged; choose a legal action."
    return "Invalid action (tool not legal in current phase). State unchanged; choose a legal action."


def _harvest_one_seed(seed: str) -> tuple[bool, list[dict[str, Any]]]:
    bot = RuleBotV3Harvester()
    env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=450, enable_thinking=False)
    obs = env.reset(seed)
    bot.reset_episode()
    ep_rows: list[dict[str, Any]] = []

    while not env._done and not env.won_ante8:
        pv = env._pv
        legal = list(env._legal)
        phase = str(pv.get("phase") or "")
        ante = int((pv.get("game") or {}).get("ante", 1))
        cur = pv.get("current_round") or {}
        d_left = int(cur.get("discards_left", 0))

        tool, args = bot.choose_action(env)
        scratch = build_scratchpad(pv, legal, tool, args, is_retry=False)
        out = env.step(f"<tool_call>\n{json.dumps({'name': tool, 'arguments': args})}\n</tool_call>")
        if out.legal_ok:
            keep = True
            if ante == 1 and phase == "selecting_hand" and tool == "play_hand" and d_left > 0:
                hs = float(out.hand_score or 0)
                if hs < 90.0:
                    keep = False
            if keep:
                ep_rows.append({
                    "seed": seed,
                    "ante": ante,
                    "phase": phase,
                    "obs": obs,
                    "scratchpad": scratch,
                    "tool": tool,
                    "args": args,
                })
        elif not env._done:
            fb_t, fb_a = ("skip_pack", {}) if phase == "pack_opening" else (("next_round", {}) if phase == "shop" else ("play_hand", {"cards": [0]}))
            out = env.step(f"<tool_call>\n{json.dumps({'name': fb_t, 'arguments': fb_a})}\n</tool_call>")
        obs = out.observation

    summ = env.finalize_episode()
    return bool(summ.won_ante8), (ep_rows if summ.won_ante8 else [])


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed

    t0 = time.time()
    tok = get_tokenizer()
    rng = random.Random(20261221)

    train_seeds = [f"INK_TRN_{i:04d}" for i in range(1, 96)]
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    wins, played = 0, 0
    target_wins = 22

    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_harvest_one_seed, s) for s in train_seeds]
        for fut in as_completed(futs):
            played += 1
            won, ep_rows = fut.result()
            if won:
                wins += 1
                for r in ep_rows:
                    buckets[min(8, r["ante"])].append(r)
            if wins >= target_wins:
                for f in futs:
                    f.cancel()
                break

    print(f"[harvest] {wins}/{played} Ante-8 wins in {time.time()-t0:.1f}s | per-ante counts: { {k: len(v) for k, v in sorted(buckets.items())} }")

    # Target ~900 clean uniform-Ante turns + ~120 ERROR recovery turns = ~1,020 turns (~550K tokens -> ~$0.41)
    quotas = {1: 210, 2: 160, 3: 110, 4: 100, 5: 90, 6: 80, 7: 75, 8: 75}
    selected: list[dict[str, Any]] = []
    for a, q in quotas.items():
        pool = buckets[a]
        rng.shuffle(pool)
        # Prioritize non-blind_select diversity (cap blind_select at 12%)
        bs = [r for r in pool if r["phase"] == "blind_select"]
        non_bs = [r for r in pool if r["phase"] != "blind_select"]
        n_bs = min(len(bs), max(4, int(q * 0.10)))
        chosen = non_bs[: q - n_bs] + bs[:n_bs]
        selected.extend(chosen)

    # Add 120 synthetic ERROR-recovery turns drawn across combat/shop/pack
    retry_pool = [r for r in selected if r["phase"] in ("selecting_hand", "shop", "pack_opening")]
    rng.shuffle(retry_pool)
    retry_rows = []
    for r in retry_pool[:120]:
        err_msg = make_synthetic_retry_error(r["phase"], r["tool"])
        retry_obs = r["obs"].rstrip() + f"\n\nERROR: {err_msg}"
        retry_scratch = "ERROR recovery: previous move illegal; check LEGAL TOOLS. " + r["scratchpad"]
        retry_rows.append({
            "seed": r["seed"],
            "ante": r["ante"],
            "phase": r["phase"],
            "is_retry": True,
            "prompt": render_balatro_prompt(retry_obs),
            "completion": render_balatro_completion(retry_scratch, r["tool"], r["args"]),
        })

    final_rows = []
    for r in selected:
        final_rows.append({
            "seed": r["seed"],
            "ante": r["ante"],
            "phase": r["phase"],
            "is_retry": False,
            "prompt": render_balatro_prompt(r["obs"]),
            "completion": render_balatro_completion(r["scratchpad"], r["tool"], r["args"]),
        })
    final_rows.extend(retry_rows)
    rng.shuffle(final_rows)

    tot_tok = 0
    for row in final_rows:
        n = len(tok.encode(row["prompt"] + row["completion"], add_special_tokens=False))
        row["n_tokens"] = n
        tot_tok += n

    out_path = DATA_DIR / "stage1_comp_scratchpad.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    est_usd = (tot_tok * PRICE_TRAIN_PER_M) / 1e6
    ante_dist = Counter(r["ante"] for r in final_rows)
    phase_dist = Counter(r["phase"] for r in final_rows)
    print(f"[saved] {out_path}: {len(final_rows)} rows ({len(retry_rows)} retries) | {tot_tok:,} train tokens (~${est_usd:.4f} for 1 epoch)")
    print(f"  ante_dist={dict(sorted(ante_dist.items()))}")
    print(f"  phase_dist={dict(phase_dist)}")


if __name__ == "__main__":
    main()

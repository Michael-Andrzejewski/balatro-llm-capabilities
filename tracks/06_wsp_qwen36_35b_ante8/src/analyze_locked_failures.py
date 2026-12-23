"""Rich Automatic Multi-Seed Failure & Bottleneck Analyzer for 6-Seed Locked Benchmarks.

Reads `/content/wsp_work/reports/bench_<tag>.json` and all episode JSONLs, reporting:
  1. Per-seed Ante/Blinds/BestHand/Jokers/Death HUD & error breakdown
  2. Hand-play quality: % scratchpad (`Best hand:`) fired, % 0-prefix plays, % High-Card discard
     conversion (when D >= 1), % exact/tier-matched plays vs `classify_hand_cards`
  3. Shop/Economy/Consumable conversion: Jokers bought, Buffoon packs opened, Vouchers redeemed,
     unused consumable opps, sub-$25 rerolls
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from src.state_harvester import RANK_VAL

_CARD_RE = re.compile(r"\[(\d+)\]\s+(10|[2-9JQKA])([SHCD])")
_HUD_D_RE = re.compile(r"H:(\d+)\s+D:(\d+)")
_HUD_DOL_RE = re.compile(r"\|\s*\$(-?\d+)\s*\|")


def _classify_obs_hand(obs: str) -> tuple[str, list[int]]:
    hline = next((ln for ln in obs.splitlines() if ln.startswith("HAND (")), "")
    if not hline:
        return "Unknown", []
    cards = [(int(m.group(1)), RANK_VAL[m.group(2)], m.group(3)) for m in _CARD_RE.finditer(hline)]
    if not cards:
        return "Unknown", []
    by_rank: dict[int, list[int]] = {}
    by_suit: dict[str, list[int]] = {}
    for idx, rv, st in cards:
        by_rank.setdefault(rv, []).append(idx)
        by_suit.setdefault(st, []).append(idx)
    flush = next((sorted(idxs)[:5] for idxs in by_suit.values() if len(idxs) >= 5), None)
    groups = sorted(by_rank.items(), key=lambda x: (len(x[1]), x[0]), reverse=True)
    if groups[0][1] and len(groups[0][1]) >= 4:
        return "Four of a Kind", sorted(groups[0][1][:4])
    if len(groups) >= 2 and len(groups[0][1]) >= 3 and len(groups[1][1]) >= 2:
        return "Full House", sorted(groups[0][1][:3] + groups[1][1][:2])
    if flush is not None:
        return "Flush", flush
    # Check straight
    uniq = sorted({rv: idxs[0] for rv, idxs in by_rank.items()}.items(), reverse=True)
    vals = [v for v, _ in uniq]
    vmap = dict(uniq)
    if 14 in vmap:
        vals.append(1)
        vmap[1] = vmap[14]
    for i in range(len(vals) - 4):
        w = vals[i : i + 5]
        if w[0] - w[4] == 4 and len(set(w)) == 5:
            return "Straight", sorted(vmap[v] for v in w)
    if len(groups[0][1]) >= 3:
        return "Three of a Kind", sorted(groups[0][1][:3])
    if len(groups) >= 2 and len(groups[0][1]) == 2 and len(groups[1][1]) == 2:
        return "Two Pair", sorted(groups[0][1] + groups[1][1])
    if len(groups[0][1]) == 2:
        return "Pair", sorted(groups[0][1])
    return "High Card", [cards[0][0]]


def analyze(tag: str) -> None:
    rep_p = Path(f"/content/wsp_work/reports/bench_{tag}.json")
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    print(f"=== MULTI-SEED FAILURE AUDIT: {tag} (beat_SB1={rep['locked_beat_sb1']}/{rep['locked_n']}, mean_blinds={rep['locked_mean_blinds']}, won8={rep['locked_won_ante8']}/{rep['locked_n']}, legal={rep['locked_legal_pct']}%) ===", flush=True)
    err_tot = Counter()
    tool_tot = Counter()
    prefix0_plays = total_plays = discards_used = unused_cons_turns = 0
    hand_turns = scratch_fired = two_line_ok = shop_turns = shop_scratch = pack_turns = pack_scratch = 0
    hc_with_d = hc_discarded = strong_non0_opps = strong_non0_hit = sub25_rerolls = 0
    illegal_samples: list[str] = []

    for row in rep["rows"]:
        recs = [json.loads(l) for l in Path(row["jsonl_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        turns = [r for r in recs if r.get("type") == "turn"]
        last = turns[-1] if turns else {}
        l_obs = last.get("prompt_observation", "")
        hud = next((ln for ln in l_obs.splitlines() if ln.startswith("HUD:")), "")
        for tr in turns:
            pr = tr.get("parse_result") or {}
            tn = str(pr.get("tool_name") or "NONE")
            obs = str(tr.get("prompt_observation") or "")
            raw = str(tr.get("raw_model_output") or "").strip()
            phase = str(tr.get("phase") or "")
            tool_tot[tn] += 1
            if not tr.get("legal"):
                err_tot[str(pr.get("error_type"))] += 1
                if len(illegal_samples) < 8:
                    illegal_samples.append(f"{row['seed']} T{tr.get('turn_idx')} {phase} {pr.get('error_type')} ({pr.get('error_msg')}): {raw.replace(chr(10), ' // ')[:95]}")
            if phase == "selecting_hand":
                hand_turns += 1
                if any(raw.startswith(p) for p in ("Hand:", "Cards:", "Best hand:", "Matches:", "Pairs:", "Ranks:", "Hand check:")):
                    scratch_fired += 1
                if "\n" in raw and "<tool_call>" in raw and any(k in raw for k in ("Verdict:", "Matches:", "Pairs:", "Hand check:", "Hand type:", "Check:", "Best hand:")):
                    two_line_ok += 1
                best_k, best_i = _classify_obs_hand(obs)
                m_d = _HUD_D_RE.search(obs)
                d_left = int(m_d.group(2)) if m_d else 0
                if best_k == "High Card" and d_left >= 1:
                    hc_with_d += 1
                    if tn == "discard":
                        hc_discarded += 1
                if best_k not in ("High Card", "Pair", "Unknown") and best_i and (0 not in best_i):
                    strong_non0_opps += 1
                    sd = tr.get("score_delta") or {}
                    if tn == "play_hand" and sd.get("hand_type") == best_k:
                        strong_non0_hit += 1
            if tn == "play_hand":
                total_plays += 1
                cards = (pr.get("arguments") or {}).get("cards") or []
                if cards and cards == list(range(len(cards))):
                    prefix0_plays += 1
            elif tn == "discard":
                discards_used += 1
            elif tn == "reroll" and phase == "shop":
                m_dol = _HUD_DOL_RE.search(obs)
                if m_dol and int(m_dol.group(1)) < 30:
                    sub25_rerolls += 1
            if phase == "shop":
                shop_turns += 1
                if raw.startswith("Best move:"):
                    shop_scratch += 1
            if phase == "pack_opening":
                pack_turns += 1
                if raw.startswith("Best pick:"):
                    pack_scratch += 1
            if "use_consumable[" in obs and tn != "use_consumable":
                unused_cons_turns += 1
        print(f"  [{row['group']:6s}] {row['seed']:9s} A{row['final_ante']} B={row['blinds_beaten']:2d} won8={int(row['won_ante8'])} best={str(row['best_hand_str']):>8s} | last={hud[:115]}", flush=True)

    print(f"  Tools     : {dict(tool_tot.most_common(14))}", flush=True)
    print(f"  Errors    : {dict(err_tot)} | hand_scratch: {scratch_fired}/{hand_turns} (2line={two_line_ok}/{hand_turns}) | shop_scratch: {shop_scratch}/{shop_turns} | pack_scratch: {pack_scratch}/{pack_turns} | 0-prefix: {prefix0_plays}/{total_plays} ({100*prefix0_plays/max(1,total_plays):.1f}%)", flush=True)
    print(f"  Tactics   : strong_non0_hit={strong_non0_hit}/{strong_non0_opps} | HC_discard={hc_discarded}/{hc_with_d} | sub30_rerolls={sub25_rerolls} | unused_cons={unused_cons_turns}", flush=True)
    if illegal_samples:
        print("  Sample illegal turns:", flush=True)
        for s in illegal_samples:
            print(f"    - {s}", flush=True)


if __name__ == "__main__":
    analyze(sys.argv[1])

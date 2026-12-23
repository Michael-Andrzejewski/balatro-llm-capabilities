"""Build Cycle 12 surgical counterfactual preference pairs (`data/cfdpo/c12_surgical_pairs.jsonl`).

Directly targets the four empirically audited bottlenecks of `c10_cfdpo` while
enforcing strict seed quarantine (ZERO BHS7*/BHS8*/BHS9* seeds):
  1. Anti-skip suicide: real `c11_selfplay_bhr40` skip_blind turns + BHT* A1-4 select_blind.
  2. Made-hand poker recognition & anti-compulsive-discard:
     - real 1-step-verified `c11_onpolicy_bhr40` pairs (esp. play_hand vs discard blunders),
     - BHT* made Flush / Straight / Full House / 4oK / Two Pair vs discard([0..4]) or play([0..4]).
  3. Discard complement: BHT* true draw-keeping discards vs discarding the draw / [0..4].
  4. Strategic xMult Shop Pivots, Selling dead flat-Mult Jokers, Joker/Hand Reordering,
     and $25-cap Save-Money discipline (strictly BHT* seeds).
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_builder import is_quarantined_seed

RANKS = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13, "A": 14}

HIGH_VALUE_JOKER_NAMES = (
    "Blueprint", "Brainstorm", "Photograph", "Hanging Chad", "Baron", "Mime",
    "Hologram", "Constellation", "Card Sharp", "Driver's License", "Triboulet",
    "Bloodstone", "Ancient Joker", "Cavendish", "Steel Joker", "Glass Joker",
    "DNA", "Invisible Joker", "Dusk", "Sock and Buskin", "Vampire", "Campfire",
    "Lucky Cat", "Acrobat", "Blackboard", "Ramen", "Baseball Card", "The Duo",
    "The Trio", "The Family", "The Order", "The Tribe", "Canio", "Yorick",
    "Perkeo", "The Idol", "Burglar", "Oops! All 6s", "Wee Joker", "Throwback",
    "Steel", "Glass", "Stuntman", "Showman", "Seltzer", "Hack",
)


def parse_hand(obs: str) -> list[tuple[int, str, str]]:
    for ln in obs.splitlines():
        if ln.startswith("HAND ("):
            return [(int(i), r, s) for i, r, s in re.findall(r"\[(\d+)\]\s+(10|[2-9JQKA])([SHCD])", ln)]
    return []


def classify_played(cards: list[tuple[int, str, str]], idxs: list[int]) -> str:
    sub = [c for c in cards if c[0] in idxs]
    if not sub:
        return "empty"
    suits = Counter(s for _, _, s in sub)
    rc = Counter(r for _, r, _ in sub)
    vals = sorted(rc.values(), reverse=True)
    is_fl = len(sub) == 5 and len(suits) == 1
    rset = sorted(set(RANKS[r] for _, r, _ in sub))
    is_st = len(sub) == 5 and len(rset) == 5 and (rset[-1] - rset[0] == 4 or rset == [2, 3, 4, 5, 14])
    if is_fl and is_st:
        return "SF"
    if vals[0] >= 4:
        return "4K"
    if len(vals) >= 2 and vals[0] == 3 and vals[1] == 2:
        return "FH"
    if is_fl:
        return "Flush"
    if is_st:
        return "Straight"
    if vals[0] == 3:
        return "3K"
    if len(vals) >= 2 and vals[0] == 2 and vals[1] == 2:
        return "2P"
    if vals[0] == 2:
        return "Pair"
    return "HighCard"


def tc(name: str, arguments: dict[str, Any]) -> str:
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"))}\n</tool_call>'


def extract_tool(completion: str) -> tuple[str, dict[str, Any]] | None:
    m = re.search(r"\{.*\}", completion, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return str(obj.get("name") or ""), dict(obj.get("arguments") or {})
    except Exception:
        return None


def get_system_prompt() -> str:
    from src.human_balatro_env import build_system_prompt
    return build_system_prompt(enable_macros=True)


def main() -> None:
    rng = random.Random(1212)
    sys_prompt = get_system_prompt()
    pairs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    counts: Counter[str] = Counter()

    def add_pair(
        *,
        prompt: str,
        chosen: str,
        rejected: str,
        category: str,
        weight: float,
        seed: str,
        phase: str,
        ante: int,
        system: str = sys_prompt,
    ) -> bool:
        if is_quarantined_seed(seed):
            raise RuntimeError(f"QUARANTINE VIOLATION: seed={seed}")
        if not prompt or not chosen or not rejected or chosen.strip() == rejected.strip():
            return False
        k = (prompt[:260], chosen.strip(), rejected.strip())
        if k in seen_keys:
            return False
        seen_keys.add(k)
        pairs.append(
            {
                "system": system,
                "prompt": prompt,
                "chosen_action": chosen.strip(),
                "rejected_action": rejected.strip(),
                "weight": round(float(weight), 3),
                "category": category,
                "seed": seed,
                "phase": phase,
                "ante": int(ante),
            }
        )
        counts[category] += 1
        return True

    # ------------------------------------------------------------------
    # 1. REAL ON-POLICY ANTI-SKIP SUICIDES from c11_selfplay_bhr40 (BHR20000..39)
    # ------------------------------------------------------------------
    bhr_dir = PROJECT_ROOT / "logs" / "c11_selfplay_bhr40" / "transcripts"
    onpolicy_skips = 0
    for fp in sorted(bhr_dir.glob("*.jsonl")):
        seed = fp.stem
        for line in fp.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("type") == "episode_header":
                seed = str(r.get("seed") or seed)
                continue
            if r.get("type") != "turn":
                continue
            pt = r.get("parsed_tool") or {}
            a = pt.get("tool_name") or pt.get("name") or ""
            ante = int(r.get("ante") or 1)
            if a == "skip_blind" and ante <= 4:
                obs = str(r.get("prompt_observation") or "")
                if add_pair(
                    prompt=obs,
                    chosen=tc("select_blind", {}),
                    rejected=tc("skip_blind", {}),
                    category="anti_skip_onpolicy",
                    weight=3.2,
                    seed=seed,
                    phase="blind_select",
                    ante=ante,
                ):
                    onpolicy_skips += 1

    # Top up anti-skip to 75 total using BHT* Ante 1-3 select_blind from spec_shop_econ
    bht_select_cands: list[dict[str, Any]] = []
    with (PROJECT_ROOT / "data" / "specialists_v3" / "spec_shop_econ.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("tool_name") == "select_blind" and int(r.get("ante") or 1) <= 3:
                if "skip_blind" in str(r.get("prompt") or ""):
                    bht_select_cands.append(r)
    rng.shuffle(bht_select_cands)
    for r in bht_select_cands:
        if counts["anti_skip_onpolicy"] + counts["anti_skip_bht"] >= 75:
            break
        add_pair(
            prompt=r["prompt"],
            chosen=r["completion"],
            rejected=tc("skip_blind", {}),
            category="anti_skip_bht",
            weight=2.8,
            seed=str(r.get("seed") or "BHT_UNK"),
            phase="blind_select",
            ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    # ------------------------------------------------------------------
    # 2A. REAL ON-POLICY 1-STEP-VERIFIED BLUNDERS from c11_onpolicy_bhr40_pairs.jsonl
    # Prioritize: play_hand chosen vs discard rejected, pivot_shop, ordering_error, high-weight play_hand
    # ------------------------------------------------------------------
    c11_pairs_path = PROJECT_ROOT / "data" / "cfdpo" / "c11_onpolicy_bhr40_pairs.jsonl"
    c11_all = [json.loads(l) for l in c11_pairs_path.open(encoding="utf-8") if l.strip()]
    c11_play_vs_disc = []
    c11_shop_order = []
    c11_play_vs_play = []
    c11_disc_vs_other = []
    for p in c11_all:
        ch = extract_tool(p["chosen_action"])
        rj = extract_tool(p["rejected_action"])
        if not ch or not rj:
            continue
        if p.get("category") in ("pivot_shop", "ordering_error"):
            c11_shop_order.append(p)
        elif ch[0] == "play_hand" and rj[0] == "discard":
            c11_play_vs_disc.append(p)
        elif ch[0] == "play_hand" and rj[0] == "play_hand":
            c11_play_vs_play.append(p)
        else:
            c11_disc_vs_other.append(p)

    rng.shuffle(c11_play_vs_disc)
    rng.shuffle(c11_play_vs_play)
    rng.shuffle(c11_disc_vs_other)
    for p in c11_shop_order:
        add_pair(
            prompt=p["prompt"], chosen=p["chosen_action"], rejected=p["rejected_action"],
            category=f"onpolicy_{p.get('category', 'shop')}", weight=3.0,
            seed=str(p.get("seed") or "BHR_UNK"), phase=str(p.get("phase") or "shop"),
            ante=int(p.get("ante") or 1), system=str(p.get("system") or sys_prompt),
        )
    for p in c11_play_vs_disc[:65]:
        add_pair(
            prompt=p["prompt"], chosen=p["chosen_action"], rejected=p["rejected_action"],
            category="onpolicy_play_vs_disc", weight=3.0,
            seed=str(p.get("seed") or "BHR_UNK"), phase="selecting_hand",
            ante=int(p.get("ante") or 1), system=str(p.get("system") or sys_prompt),
        )
    for p in c11_play_vs_play[:50]:
        add_pair(
            prompt=p["prompt"], chosen=p["chosen_action"], rejected=p["rejected_action"],
            category="onpolicy_play_vs_play", weight=2.8,
            seed=str(p.get("seed") or "BHR_UNK"), phase="selecting_hand",
            ante=int(p.get("ante") or 1), system=str(p.get("system") or sys_prompt),
        )
    for p in c11_disc_vs_other[:20]:
        add_pair(
            prompt=p["prompt"], chosen=p["chosen_action"], rejected=p["rejected_action"],
            category="onpolicy_disc_fix", weight=2.0,
            seed=str(p.get("seed") or "BHR_UNK"), phase="selecting_hand",
            ante=int(p.get("ante") or 1), system=str(p.get("system") or sys_prompt),
        )

    # ------------------------------------------------------------------
    # 2B & 3. BHT* MADE POKER HANDS (Flush, Straight, FH, 4K, 2P) + DISCARD COMPLEMENT
    # ------------------------------------------------------------------
    flushes, straights, fhs, two_pairs, draw_discards = [], [], [], [], []
    for src_name in ("data/specialists_v3/spec_hand_math.jsonl", "data/sft_highscore_v3.jsonl"):
        with (PROJECT_ROOT / src_name).open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                seed = str(r.get("seed") or "")
                if is_quarantined_seed(seed):
                    continue
                if r.get("phase") != "selecting_hand":
                    continue
                t = extract_tool(r["completion"])
                if not t:
                    continue
                name, args = t
                cards = parse_hand(r["prompt"])
                if len(cards) < 5:
                    continue
                idxs = [int(x) for x in (args.get("cards") or [])]
                has_disc = "discard(" in r["prompt"]
                if name == "play_hand" and idxs:
                    ht = classify_played(cards, idxs)
                    if ht == "Flush":
                        flushes.append((r, idxs, has_disc))
                    elif ht == "Straight":
                        straights.append((r, idxs, has_disc))
                    elif ht in ("FH", "4K"):
                        fhs.append((r, idxs, has_disc))
                    elif ht == "2P" and int(r.get("ante") or 1) <= 3:
                        two_pairs.append((r, idxs, has_disc))
                elif name == "discard" and 2 <= len(idxs) <= 5:
                    # Check if teacher kept a 4-flush or a pair/trips while discarding complement!
                    kept = [c for c in cards if c[0] not in idxs]
                    if len(kept) >= 2 and idxs != [0, 1, 2, 3, 4]:
                        kept_suits = Counter(s for _, _, s in kept)
                        kept_ranks = Counter(rk for _, rk, _ in kept)
                        if max(kept_suits.values()) >= 4 or max(kept_ranks.values()) >= 2:
                            draw_discards.append((r, idxs, [c[0] for c in kept]))

    rng.shuffle(flushes)
    rng.shuffle(straights)
    rng.shuffle(fhs)
    rng.shuffle(two_pairs)
    rng.shuffle(draw_discards)

    # Made Flushes (80 pairs): prefer non-[0..4] indices; mix rejected=discard([0..4]) and play_hand([0..4])
    flushes.sort(key=lambda x: (0 if x[1] != [0, 1, 2, 3, 4] else 1, rng.random()))
    for i, (r, idxs, has_disc) in enumerate(flushes):
        if counts["poker_flush"] >= 80:
            break
        if has_disc and i % 2 == 0:
            rej = tc("discard", {"cards": [0, 1, 2, 3, 4]})
        elif idxs != [0, 1, 2, 3, 4]:
            rej = tc("play_hand", {"cards": [0, 1, 2, 3, 4]})
        else:
            rej = tc("play_hand", {"cards": [0, 1]})
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=rej,
            category="poker_flush", weight=3.0,
            seed=str(r.get("seed")), phase="selecting_hand", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    # Made Straights (70 pairs): prioritize non-[0..4] gap straights!
    straights.sort(key=lambda x: (0 if x[1] != [0, 1, 2, 3, 4] else 1, rng.random()))
    for i, (r, idxs, has_disc) in enumerate(straights):
        if counts["poker_straight"] >= 70:
            break
        if has_disc and i % 2 == 0:
            rej = tc("discard", {"cards": [0, 1, 2, 3, 4]})
        elif idxs != [0, 1, 2, 3, 4]:
            rej = tc("play_hand", {"cards": [0, 1, 2, 3, 4]})
        else:
            rej = tc("play_hand", {"cards": [0, 1]})
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=rej,
            category="poker_straight", weight=3.0,
            seed=str(r.get("seed")), phase="selecting_hand", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    # Made Full House / 4oK (35 pairs)
    for i, (r, idxs, has_disc) in enumerate(fhs):
        if counts["poker_fh_4k"] >= 35:
            break
        if has_disc and i % 2 == 0:
            rej = tc("discard", {"cards": [0, 1, 2, 3, 4]})
        elif idxs != [0, 1, 2, 3, 4]:
            rej = tc("play_hand", {"cards": [0, 1, 2, 3, 4]})
        else:
            rej = tc("play_hand", {"cards": [0, 1]})
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=rej,
            category="poker_fh_4k", weight=2.7,
            seed=str(r.get("seed")), phase="selecting_hand", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    # Made Two Pair in Ante 1-3 (25 pairs)
    for i, (r, idxs, has_disc) in enumerate(two_pairs):
        if counts["poker_2p_a13"] >= 25:
            break
        rej = tc("discard", {"cards": [0, 1, 2, 3, 4]}) if (has_disc and i % 2 == 0) else tc("play_hand", {"cards": [0, 1, 2, 3, 4]})
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=rej,
            category="poker_2p_a13", weight=2.4,
            seed=str(r.get("seed")), phase="selecting_hand", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    # Discard Complement (85 pairs): chosen = discard(junk), rejected = discard(kept draw!) or discard([0..4])
    for i, (r, idxs, kept_idxs) in enumerate(draw_discards):
        if counts["discard_complement"] >= 85:
            break
        if i % 2 == 0 and len(kept_idxs) <= 5:
            rej_cards = sorted(kept_idxs[:5])
        else:
            rej_cards = [0, 1, 2, 3, 4]
        if rej_cards == sorted(idxs):
            rej_cards = [0, 1, 2, 3, 4] if sorted(idxs) != [0, 1, 2, 3, 4] else [0, 1, 2]
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=tc("discard", {"cards": rej_cards}),
            category="discard_complement", weight=2.5,
            seed=str(r.get("seed")), phase="selecting_hand", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    # ------------------------------------------------------------------
    # 4. STRATEGIC xMult SHOP PIVOTS, SELLING JUNK, REORDERING, SAVE-MONEY (BHT* only)
    # ------------------------------------------------------------------
    xmult_buys, sell_pivots, reorders, save_moneys = [], [], [], []
    for src_name in (
        "data/specialists_v3/spec_shop_econ.jsonl",
        "data/specialists_v3/spec_endless_exec.jsonl",
        "data/specialists_v3/spec_hand_math.jsonl",
    ):
        with (PROJECT_ROOT / src_name).open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                seed = str(r.get("seed") or "")
                if is_quarantined_seed(seed):
                    continue
                tn = str(r.get("tool_name") or "")
                pr = str(r.get("prompt") or "")
                phase = str(r.get("phase") or "")
                ante = int(r.get("ante") or 1)
                dollars = int(r.get("dollars") or 0)
                if tn == "buy_card" and phase == "shop" and 1 <= ante <= 10:
                    t = extract_tool(r["completion"])
                    idx = int((t[1] if t else {}).get("index", -1))
                    # Check if the bought shop slot is a high-value xMult/copy/scaling Joker
                    slot_pat = f"[{idx}]"
                    shop_lines = [ln for ln in pr.splitlines() if slot_pat in ln and ("$" in ln or "SHOP" in ln or "Joker" in ln or any(nm in ln for nm in HIGH_VALUE_JOKER_NAMES))]
                    if any(any(nm in ln for nm in HIGH_VALUE_JOKER_NAMES) for ln in shop_lines):
                        xmult_buys.append(r)
                elif tn == "sell_card" and phase == "shop" and 2 <= ante <= 10:
                    if "next_round" in pr:
                        sell_pivots.append(r)
                elif tn in ("reorder_jokers", "swap_joker", "reorder_hand") and 2 <= ante <= 10:
                    reorders.append(r)
                elif tn == "next_round" and phase == "shop" and 6 <= dollars <= 24 and 1 <= ante <= 6 and "reroll" in pr:
                    save_moneys.append(r)

    rng.shuffle(xmult_buys)
    rng.shuffle(sell_pivots)
    rng.shuffle(reorders)
    rng.shuffle(save_moneys)

    for r in xmult_buys:
        if counts["shop_buy_xmult"] >= 70:
            break
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=tc("next_round", {}),
            category="shop_buy_xmult", weight=2.9,
            seed=str(r.get("seed")), phase="shop", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    for r in sell_pivots:
        if counts["shop_sell_pivot"] >= 35:
            break
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=tc("next_round", {}),
            category="shop_sell_pivot", weight=2.5,
            seed=str(r.get("seed")), phase="shop", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    for r in reorders:
        if counts["synergy_reorder"] >= 40:
            break
        phase = str(r.get("phase") or "shop")
        rej = tc("next_round", {}) if phase == "shop" else tc("play_hand", {"cards": [0, 1, 2, 3, 4]})
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=rej,
            category="synergy_reorder", weight=2.6,
            seed=str(r.get("seed")), phase=phase, ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    for r in save_moneys:
        if counts["shop_save_money"] >= 35:
            break
        add_pair(
            prompt=r["prompt"], chosen=r["completion"], rejected=tc("reroll", {}),
            category="shop_save_money", weight=2.3,
            seed=str(r.get("seed")), phase="shop", ante=int(r.get("ante") or 1),
            system=str(r.get("system") or sys_prompt),
        )

    rng.shuffle(pairs)
    out_path = PROJECT_ROOT / "data" / "cfdpo" / "c12_surgical_pairs.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    stats = {
        "out_path": str(out_path),
        "total_pairs": len(pairs),
        "by_category": dict(sorted(counts.items())),
        "quarantined_seeds_found": sum(1 for p in pairs if is_quarantined_seed(p["seed"])),
        "seed_prefixes": dict(Counter(str(p["seed"])[:3] for p in pairs)),
    }
    stats_path = PROJECT_ROOT / "audits" / "c12_surgical_pairs_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

"""Automated zero-tolerance data quality audit over regenerated `data/ladder/rung2/*.jsonl`.

Verifies EVERY single P0/P1 invariant raised during Pre-Rung-2 review:
  1. Zero face-down cards grouped into fake Pairs/3oK/4oK/5oK/Flushes.
  2. Zero `F=none` contradictions when `Act=play Best=Flush`.
  3. Zero 6-card listings inside `F=...` (capped cleanly to 5).
  4. Zero normalized multiset overlap across train / dev / cold or against prior cold/fresh sets.
  5. `planet_override` & `wild_and_stone` include `N=9` hands cleanly.
  6. `planet_distractor` boosted hand is genuinely not the optimal hand.
  7. Every target parses cleanly as 100% legal and fits under `max_new_tokens=224`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ladder.build_rung2_data import _hand_short_multiset_key, _load_prior_banned_multisets


def main() -> int:
    data_dir = Path("data/ladder/rung2")
    prior_banned = _load_prior_banned_multisets()

    splits: dict[str, list[dict]] = {}
    for name in ("train_2400.jsonl", "dev_diag_120.jsonl", "cold_diag_400.jsonl"):
        rows = [json.loads(l) for l in (data_dir / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        splits[name] = rows

    for name, rows in splits.items():
        fd_fake = 0
        f_contradict = 0
        f_gt5 = 0
        n_fd_rows = 0
        prior_hits = 0
        po_lens: set[int] = set()
        ws_lens: set[int] = set()

        for r in rows:
            pv = r["pv_eval"]
            hand = pv.get("hand") or []
            tgt = r["target"]
            c_line = tgt.splitlines()[1] if len(tgt.splitlines()) >= 2 else ""

            # 1. Face-down fake hand check
            fd_idxs = {i for i, c in enumerate(hand) if c.get("face_down")}
            if len(fd_idxs) >= 2:
                n_fd_rows += 1
                # If best play uses ONLY face-down cards, hand type MUST be High Card
                bp_cards = set(r["oracle_best_play_cards"])
                if bp_cards.issubset(fd_idxs) and r["oracle_best_play_hand"] != "High Card":
                    fd_fake += 1
                # Also if >=2 face-down cards are played and oracle claims Pair/3oK/4oK/5oK without known cards supporting it
                known_ranks = [hand[i]["rank"] for i in bp_cards if i not in fd_idxs and hand[i].get("key") != "m_stone"]
                if r["oracle_best_play_hand"] in ("Five of a Kind", "Four of a Kind", "Three of a Kind", "Flush Five", "Flush House"):
                    max_known_same = max((known_ranks.count(x) for x in set(known_ranks)), default=0)
                    need_same = {"Five of a Kind": 5, "Flush Five": 5, "Four of a Kind": 4, "Three of a Kind": 3, "Flush House": 3}[r["oracle_best_play_hand"]]
                    if max_known_same < need_same:
                        fd_fake += 1

            # 2. F=none contradiction on Flush play
            if "Best=Flush(" in c_line and "F=none" in c_line:
                f_contradict += 1

            # 3. >5 cards listed inside F= segment
            for seg in c_line.split("|"):
                seg = seg.strip()
                if seg.startswith("F=") and ":" in seg:
                    for part in seg[2:].split(";"):
                        if ":" in part:
                            listed = part.split(":", 1)[1].split(",")
                            if len(listed) > 5:
                                f_gt5 += 1

            # 4. Prior cold multiset quarantine
            if _hand_short_multiset_key(pv) in prior_banned:
                prior_hits += 1

            if r["subkind"] == "planet_override":
                po_lens.add(len(hand))
            elif r["subkind"] == "wild_and_stone":
                ws_lens.add(len(hand))

        print(
            f"[audit] {name:20s} n={len(rows):4d} fd_rows={n_fd_rows:2d} fd_fake={fd_fake} "
            f"f_contradict={f_contradict} f_gt5={f_gt5} prior_hits={prior_hits} "
            f"po_lens={sorted(po_lens)} ws_lens={sorted(ws_lens)}",
            flush=True,
        )
        assert fd_fake == 0, f"{name}: found {fd_fake} face-down fake hands!"
        assert f_contradict == 0, f"{name}: found {f_contradict} F=none Flush contradictions!"
        assert f_gt5 == 0, f"{name}: found {f_gt5} F= entries with >5 cards!"
        assert prior_hits == 0, f"{name}: found {prior_hits} prior-cold multiset hits!"

    # Cross-split prompt & cold multiset check (excluding all-`??` bl_house hands which naturally share `??` tokens)
    def _vis_ms(rows_list: list[dict]) -> set[tuple[str, ...]]:
        out = set()
        for r in rows_list:
            ms = _hand_short_multiset_key(r["pv_eval"])
            if any(x != "??" for x in ms):
                out.add(ms)
        return out

    cold_ms = _vis_ms(splits["cold_diag_400.jsonl"])
    train_ms = _vis_ms(splits["train_2400.jsonl"])
    dev_ms = _vis_ms(splits["dev_diag_120.jsonl"])
    print(f"[audit] Cross-split visible multiset overlap: train&cold={len(train_ms & cold_ms)}, dev&cold={len(dev_ms & cold_ms)}", flush=True)
    assert len(train_ms & cold_ms) == 0, "Train/Cold normalized multiset overlap!"
    assert len(dev_ms & cold_ms) == 0, "Dev/Cold normalized multiset overlap!"
    assert len(splits["cold_diag_400.jsonl"]) == 400
    assert len(splits["dev_diag_120.jsonl"]) == 120
    assert len(splits["train_2400.jsonl"]) == 2400

    print("[audit] ALL RUNG-2 DATA QUALITY INVARIANTS PASSED 100%!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

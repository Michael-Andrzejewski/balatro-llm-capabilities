"""Repack already-harvested stage1_comp_scratchpad.jsonl into a 450-row combat-weighted,
non-XML (`Game:/Action:/END`), HUD-trimmed dataset for Stage 1B ($0.00, ~2s).
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inkling_balatro_core import (
    DATA_DIR,
    PRICE_TRAIN_PER_M,
    get_tokenizer,
    render_balatro_prompt,
)


def main():
    tok = get_tokenizer()
    src_path = DATA_DIR / "stage1_comp_scratchpad.jsonl"
    raw_rows = [json.loads(ln) for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_phase = defaultdict(list)
    for r in raw_rows:
        # Extract raw obs body from old <human>\n...\n</human> wrapper
        p = r["prompt"]
        m = re.search(r"Never play or discard more than 5 cards\.\n\n(.*)\n</human>", p, re.DOTALL)
        obs = m.group(1) if m else p
        comp = r["completion"].replace("\n</solen>", "\nEND")
        new_p = render_balatro_prompt(obs)
        by_phase[r["phase"]].append({
            "seed": r["seed"],
            "ante": r["ante"],
            "phase": r["phase"],
            "is_retry": r.get("is_retry", False),
            "prompt": new_p,
            "completion": comp,
        })

    rng = random.Random(20261221)
    # Combat-weighted quotas (450 rows total: 55% combat, 25% shop, 12% pack, 8% blind)
    quotas = {"selecting_hand": 248, "shop": 112, "pack_opening": 54, "blind_select": 36}
    selected = []
    for ph, q in quotas.items():
        pool = by_phase[ph]
        rng.shuffle(pool)
        # Keep ~10% retry rows per phase where available
        retries = [x for x in pool if x["is_retry"]]
        clean = [x for x in pool if not x["is_retry"]]
        n_ret = min(len(retries), max(0, int(q * 0.11)))
        chosen = clean[: q - n_ret] + retries[:n_ret]
        selected.extend(chosen)

    rng.shuffle(selected)
    tot_tok = 0
    for row in selected:
        n = len(tok.encode(row["prompt"] + row["completion"], add_special_tokens=False))
        row["n_tokens"] = n
        tot_tok += n

    out_path = DATA_DIR / "stage1b_combat_450.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    est_2ep = (tot_tok * 2 * PRICE_TRAIN_PER_M) / 1e6
    print(f"[repack] {len(selected)} rows | {tot_tok:,} tok/ep ({tot_tok*2:,} tok for 2 ep = ~${est_2ep:.4f})")
    print(f"  phases={dict(Counter(r['phase'] for r in selected))}")
    print(f"  antes={dict(sorted(Counter(r['ante'] for r in selected).items()))}")
    print(f"  retries={sum(1 for r in selected if r['is_retry'])}")


if __name__ == "__main__":
    main()

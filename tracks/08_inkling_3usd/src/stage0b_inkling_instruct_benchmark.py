"""Stage 0b: Benchmark non-base (post-trained) thinkingmachines/Inkling-2-Mini on 8 cold Balatro seeds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tinker
from transformers import AutoTokenizer
from src.inkling_balatro_core import (
    EVALS_DIR,
    VAL_SEEDS_8,
    eval_seeds_parallel,
    get_spent_usd,
)

INSTRUCT_MODEL = "thinkingmachines/Inkling-2-Mini"


def main():
    tok = AutoTokenizer.from_pretrained(INSTRUCT_MODEL, trust_remote_code=True)
    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(base_model=INSTRUCT_MODEL)

    print(f"[stage0b] Benchmarking post-trained {INSTRUCT_MODEL} on {len(VAL_SEEDS_8)} cold seeds (greedy temp=0.0)...")
    res = eval_seeds_parallel(
        sampler_client=sampler,
        tok=tok,
        seeds=VAL_SEEDS_8,
        label="stage0b_inkling2_mini_instruct_val8",
        max_turns=160,
        max_new_tokens=200,
        temperature=0.0,
        max_workers=8,
        max_usd=3.00,
        save_transcripts_prefix="stage0b_instruct",
    )
    out_path = EVALS_DIR / "stage0b_inkling2_mini_instruct.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(
        f"\n[STAGE 0B INSTRUCT] TOT={res['total_blinds']} ({res['mean_blinds']}/seed) | "
        f"max_b={res['max_blinds']} | best_hand={res['best_hand']} | won8={res['won_ante8']}/8 | "
        f"legal={res['legal_moves']}/{res['total_moves']} ({res['legal_pct']}%) | "
        f"forf={res['forfeits']}/{res['num_seeds']} | wall={res['wall_s']}s | spent=${get_spent_usd():.4f} / $3.00"
    )
    for row in res["seeds"]:
        print(
            f"  {row['seed']:8s}: A{row['ante']} b={row['blinds_cleared']:2d} "
            f"best={row['best_hand']:6d} {row['termination_reason']:10s} "
            f"legal={row['legal_moves']}/{row['total_moves']} parse_fail={row['parse_fails']}"
        )


if __name__ == "__main__":
    main()

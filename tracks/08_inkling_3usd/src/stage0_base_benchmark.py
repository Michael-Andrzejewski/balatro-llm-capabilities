"""Stage 0: Untouched Base Benchmark of thinkingmachines/Inkling-2-Mini-Base on Balatro.

Tests untouched Inkling-2-Mini-Base (zero training, zero system-prompt hacks) on:
  1. 8 unseen cold seeds (BENCHMRK, VAL01..VAL07) in canonical HumanBalatroEnv (greedy temp=0.0).
  2. [REDACTED_UNRELATED_PROJECT] English / character leak gate (4 prompts in <human>...</human>\n\n<solen>\n).
Saves full results to evals/stage0_base_benchmark.json and transcripts to logs/episodes/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tinker
from src.inkling_balatro_core import (
    BASE_MODEL,
    EVALS_DIR,
    VAL_SEEDS_8,
    eval_seeds_parallel,
    eval_solen_leak_gate,
    get_spent_usd,
    get_tokenizer,
)


def main():
    tok = get_tokenizer()
    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(base_model=BASE_MODEL)

    print(f"[stage0] Benchmarking untouched {BASE_MODEL} on {len(VAL_SEEDS_8)} cold seeds (greedy temp=0.0)...")
    res = eval_seeds_parallel(
        sampler_client=sampler,
        tok=tok,
        seeds=VAL_SEEDS_8,
        label="stage0_base_val8",
        max_turns=120,
        max_new_tokens=160,
        temperature=0.0,
        max_workers=8,
        max_usd=3.00,
        save_transcripts_prefix="stage0_base",
    )
    leak = eval_solen_leak_gate(sampler_client=sampler, tok=tok, label="stage0_base", max_usd=3.00)

    out = {"balatro_val8": res, "solen_leak_gate": leak}
    out_path = EVALS_DIR / "stage0_base_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"\n[STAGE 0 BASE] TOT={res['total_blinds']} ({res['mean_blinds']}/seed) | "
        f"max_b={res['max_blinds']} | best_hand={res['best_hand']} | "
        f"legal={res['legal_moves']}/{res['total_moves']} ({res['legal_pct']}%) | "
        f"forf={res['forfeits']}/{res['num_seeds']} | eng_leak={leak['eng_leak']} | "
        f"wall={res['wall_s']}s | spent=${get_spent_usd():.4f} / $3.00"
    )
    for row in res["seeds"]:
        print(
            f"  {row['seed']:8s}: A{row['ante']} b={row['blinds_cleared']:2d} "
            f"best={row['best_hand']:5d} {row['termination_reason']:10s} "
            f"legal={row['legal_moves']}/{row['total_moves']} parse_fail={row['parse_fails']}"
        )


if __name__ == "__main__":
    main()

"""Final untouched cold TEST_SEEDS_8 holdout eval + [REDACTED_UNRELATED_PROJECT] external HF LoRA export check ($0.03)."""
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
    RUNS_DIR,
    TEST_SEEDS_8,
    eval_seeds_parallel,
    get_spent_usd,
    get_tokenizer,
)


def main():
    run_name = "stage5b_shop_combat_460"
    m = json.loads((RUNS_DIR / run_name / "meta.json").read_text(encoding="utf-8"))
    tok = get_tokenizer(m.get("base_model", BASE_MODEL))
    service = tinker.ServiceClient()
    sc = service.create_sampling_client(model_path=m["sampler_path"])

    res = eval_seeds_parallel(
        sampler_client=sc,
        tok=tok,
        seeds=TEST_SEEDS_8,
        label=f"{run_name}_test8_holdout",
        max_turns=240,
        max_new_tokens=256,
        temperature=0.0,
        max_workers=8,
        max_usd=3.00,
        save_transcripts_prefix=f"{run_name}_test8",
    )

    # Verify external HF LoRA download URLs for [REDACTED_UNRELATED_PROJECT] / Colab G4 transfer ($0.00)
    ext_files = []
    ext_path = m.get("external_path")
    if ext_path:
        try:
            rc = service.create_rest_client()
            url_res = rc.get_external_weights_urls(ext_path).result()
            ext_files = sorted((getattr(url_res, "urls", None) or {}).keys())
        except Exception as e:
            ext_files = [f"error: {e}"]

    out = {"test8_holdout": res, "external_path": ext_path, "external_files": ext_files}
    (EVALS_DIR / f"{run_name}_test8_holdout.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"\n[FINAL TEST8 HOLDOUT] TOT={res['total_blinds']} ({res['mean_blinds']}/seed) | "
        f"max_b={res['max_blinds']} | best_hand={res['best_hand']} | won8={res['won_ante8']}/8 | "
        f"legal={res['legal_moves']}/{res['total_moves']} ({res['legal_pct']}%) | "
        f"forf={res['forfeits']}/8 | spent=${get_spent_usd():.4f} / $3.00"
    )
    for r in res["seeds"]:
        print(
            f"  {r['seed']:8s}: A{r['ante']} b={r['blinds_cleared']:2d} "
            f"best={r['best_hand']:6d} {r['termination_reason']:10s} "
            f"legal={r['legal_moves']}/{r['total_moves']} pf={r['parse_fails']}"
        )
    print(f"[SOLEN EXPORT] external_path={ext_path} | files={ext_files}")


if __name__ == "__main__":
    main()

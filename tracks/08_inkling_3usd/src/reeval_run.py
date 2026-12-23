"""Re-evaluate any saved Tinker run at max_new_tokens=256 on 8 or 16 cold VAL seeds."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import tinker
from src.inkling_balatro_core import EVALS_DIR, RUNS_DIR, VAL_SEEDS_8, VAL_SEEDS_16, eval_seeds_parallel, get_spent_usd, get_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--run-name", required=True)
ap.add_argument("--n-seeds", type=int, default=8)
ap.add_argument("--max-new-tokens", type=int, default=256)
args = ap.parse_args()

m = json.loads((RUNS_DIR / args.run_name / "meta.json").read_text(encoding="utf-8"))
tok = get_tokenizer(m.get("base_model", "thinkingmachines/Inkling-2-Mini-Base"))
sc = tinker.ServiceClient().create_sampling_client(model_path=m["sampler_path"])
seeds = VAL_SEEDS_16 if args.n_seeds == 16 else VAL_SEEDS_8
tag = f"{args.run_name}_reeval{args.n_seeds}_{args.max_new_tokens}t"
res = eval_seeds_parallel(sc, tok, seeds, tag, max_turns=240, max_new_tokens=args.max_new_tokens, temperature=0.0, max_workers=8, max_usd=3.00, save_transcripts_prefix=tag)
(EVALS_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"[{tag}] TOT={res['total_blinds']} ({res['mean_blinds']}/seed) | max_b={res['max_blinds']} | best={res['best_hand']} | won8={res['won_ante8']}/{len(seeds)} | legal={res['legal_moves']}/{res['total_moves']} ({res['legal_pct']}%) | forf={res['forfeits']}/{len(seeds)} | spent=${get_spent_usd():.4f}")
for r in res["seeds"]:
    print(f"  {r['seed']:8s}: A{r['ante']} b={r['blinds_cleared']:2d} best={r['best_hand']:6d} {r['termination_reason']:10s} legal={r['legal_moves']}/{r['total_moves']} pf={r['parse_fails']}")

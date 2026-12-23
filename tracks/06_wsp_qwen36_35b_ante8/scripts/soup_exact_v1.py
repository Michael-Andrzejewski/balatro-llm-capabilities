"""0-SGD Anchor-Stabilized Exact-Delta Soup Utility (`alpha * pt_a + (1 - alpha) * pt_b`).

Supports exact FP32 weighted sums across all dense LoRA/delta weights, FP32 `dt_bias`, and router-row keys,
optionally running an immediate 16-seed cold eval (`BENCHMRK, VAL01..VAL15`) + Dual `ENG_LEAK`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCHVISION", "0")
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c145_oracle_rft_ante8 import E6_PT, GF_PT, GM3_PT, GT2_PT


def soup_two_pts(pt_a: str, pt_b: str, alpha: float, out_pt: str) -> str:
    da = torch.load(pt_a, map_location="cpu", weights_only=False)["deltas"]
    db = torch.load(pt_b, map_location="cpu", weights_only=False)["deltas"]
    keys = sorted(set(da.keys()) | set(db.keys()))
    merged: dict[str, torch.Tensor] = {}
    for k in keys:
        ta = da.get(k)
        tb = db.get(k)
        if ta is not None and tb is not None:
            v = alpha * ta.float() + (1.0 - alpha) * tb.float()
            merged[k] = v.float() if "dt_bias" in k else v.bfloat16()
        elif ta is not None:
            v = alpha * ta.float()
            merged[k] = v.float() if "dt_bias" in k else v.bfloat16()
        else:
            v = (1.0 - alpha) * tb.float()
            merged[k] = v.float() if "dt_bias" in k else v.bfloat16()
    Path(out_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"deltas": merged, "meta": {"alpha": alpha, "pt_a": pt_a, "pt_b": pt_b}}, out_pt)
    print(f"[SOUP] Saved {alpha:.2f}*{Path(pt_a).name} + {1-alpha:.2f}*{Path(pt_b).name} -> {out_pt} ({len(merged)} keys)", flush=True)
    return out_pt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-a", type=str, required=True)
    ap.add_argument("--pt-b", type=str, required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out-pt", type=str, required=True)
    ap.add_argument("--tag", type=str, default="soup_eval")
    ap.add_argument("--eval-seeds", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_pt = soup_two_pts(args.pt_a, args.pt_b, args.alpha, args.out_pt)
    restart_worker_v5()
    pts = [E6_PT, GF_PT, GM3_PT, GT2_PT, out_pt]

    all_16 = ["BENCHMRK"] + [f"VAL{i:02d}" for i in range(1, 16)]
    seeds = all_16[: args.eval_seeds]
    all_eps: list[dict[str, Any]] = []
    for st in range(0, len(seeds), 8):
        r = call({
            "cmd": "episode_batch", "seeds": seeds[st : st + 8],
            "run_prefix": f"{args.tag}_b{st//8 + 1}", "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": args.max_new_tokens, "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)["result"]
        all_eps.extend(r.get("episodes", []))

    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in all_eps)
    n_won8 = sum(1 for e in all_eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in all_eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in all_eps)
    n_forf = sum(1 for e in all_eps if e.get("termination_reason") == "forfeit")
    print(
        f"  >>> [{len(all_eps)}-SEED {args.tag}] TOT={tot_b} ({tot_b/max(1,len(all_eps)):.2f}/seed) | won_ante8={n_won8}/{len(all_eps)} "
        f"| legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.2f}%) | forfeits={n_forf}/{len(all_eps)}",
        flush=True,
    )
    for e in all_eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK {args.tag} think={thk}] leak={el}", flush=True)
    print(f"[DONE {args.tag}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Stage 1: Rank-64 Dimuon LoRA SFT on Computational-Scratchpad Dataset (Tinker).

Trains thinkingmachines/Inkling-2-Mini-Base ([REDACTED_UNRELATED_PROJECT]-compatible Rank-64 Dimuon LoRA,
strict prompt masking + </solen> stop supervision) on data/stage1_comp_scratchpad.jsonl,
exports external HF LoRA weights for [REDACTED_UNRELATED_PROJECT] transfer, and evaluates on 8 cold VAL seeds + [REDACTED_UNRELATED_PROJECT] leak gate.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tinker
from tinker import types
from src.inkling_balatro_core import (
    BASE_MODEL,
    DATA_DIR,
    EVALS_DIR,
    PRICE_TRAIN_PER_M,
    RUNS_DIR,
    VAL_SEEDS_8,
    check_budget,
    encode_balatro_datum,
    eval_seeds_parallel,
    eval_solen_leak_gate,
    get_spent_usd,
    get_tokenizer,
    record_spend,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="stage1_comp_sft")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--data", default=str(DATA_DIR / "stage1_comp_scratchpad.jsonl"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--peak-lr", type=float, default=3.5e-3)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--max-rows", type=int, default=700)
    ap.add_argument("--row-offset", type=int, default=0)
    ap.add_argument("--resume-run", default="")
    ap.add_argument("--max-usd", type=float, default=3.00)
    args = ap.parse_args()

    tok = get_tokenizer(args.base_model)
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.row_offset > 0:
        rows = rows[args.row_offset:] + rows[:args.row_offset]
    if args.max_rows > 0 and len(rows) > args.max_rows:
        rows = rows[: args.max_rows]
    datums = []
    tot_tok = 0
    for r in rows:
        d, np_, nc_ = encode_balatro_datum(r["prompt"], r["completion"], tok, sample_weight=1.0)
        datums.append(d)
        tot_tok += (np_ + nc_ - 1)

    total_train_tok = tot_tok * args.epochs
    est_usd = (total_train_tok * PRICE_TRAIN_PER_M) / 1e6
    check_budget(est_usd + 0.08, max_usd=args.max_usd, label=args.run_name)

    print(
        f"[{args.run_name}] Training Rank-{args.rank} Dimuon LoRA on {args.base_model} | "
        f"{len(datums)} rows x {args.epochs} ep = {total_train_tok:,} tok (~${est_usd:.4f}) | "
        f"spent=${get_spent_usd():.4f}"
    )

    service = tinker.ServiceClient()
    if args.resume_run:
        pmeta = json.loads((RUNS_DIR / args.resume_run / "meta.json").read_text(encoding="utf-8"))
        print(f"  [resume] Loading state from {args.resume_run}: {pmeta['state_path']}")
        tc = service.create_training_client_from_state(
            path=pmeta["state_path"],
            optimizer=types.DimuonOptimizerConfig(type="dimuon", version=1),
        )
    else:
        tc = service.create_lora_training_client(
            base_model=args.base_model,
            rank=args.rank,
            seed=20261221,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
            optimizer=types.DimuonOptimizerConfig(type="dimuon", version=1),
        )

    rng = random.Random(20261221)
    num_updates = math.ceil(len(datums) / args.batch_size) * args.epochs
    warmup = min(4, max(1, num_updates // 10))
    min_lr = args.peak_lr * 0.12
    upd = 0
    losses = []
    t0 = time.time()

    for ep in range(args.epochs):
        order = list(range(len(datums)))
        rng.shuffle(order)
        for bi in range(0, len(order), args.batch_size):
            batch_data = [datums[i] for i in order[bi : bi + args.batch_size]]
            if upd < warmup:
                lr = args.peak_lr * ((upd + 1) / float(warmup))
            else:
                prog = (upd - warmup) / float(max(1, num_updates - warmup))
                lr = min_lr + (args.peak_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
            fb_fut = tc.forward_backward(batch_data, "cross_entropy")
            op_fut = tc.optim_step(
                types.DimuonParams(type="dimuon", learning_rate=lr, beta1=0.9, grad_clip_norm=0.0)
            )
            fb_res = fb_fut.result()
            _ = op_fut.result()

            nlls = []
            if hasattr(fb_res, "loss_fn_outputs") and fb_res.loss_fn_outputs:
                for out_item, d_item in zip(fb_res.loss_fn_outputs, batch_data):
                    lps = out_item["logprobs"].tolist()
                    ws = d_item.loss_fn_inputs["weights"].tolist()
                    den = sum(ws)
                    if den > 0:
                        nlls.append(sum(-lp * w for lp, w in zip(lps, ws)) / den)
            if nlls:
                losses.append(mean(nlls))
            upd += 1
            if upd % 10 == 0 or upd == num_updates:
                avg_l = mean(losses[-10:]) if losses else float("nan")
                print(f"  [ep {ep+1}/{args.epochs} upd {upd}/{num_updates}] lr={lr:.2e} nll={avg_l:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    cum_usd = record_spend(args.run_name, train_tok=total_train_tok, max_usd=args.max_usd)

    state_res = tc.save_state(f"{args.run_name}_state").result()
    sampler_res = tc.save_weights_for_sampler(f"{args.run_name}_sampler").result()
    state_path = getattr(state_res, "path", str(state_res))
    sampler_path = getattr(sampler_res, "path", str(sampler_res))

    external_path = None
    try:
        ext_res = tc.save_weights_external(f"{args.run_name}_external").result()
        external_path = getattr(ext_res, "path", str(ext_res))
    except Exception as e:
        print(f"  [warn] external export: {e}")

    meta = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "rows": len(datums),
        "train_tokens": total_train_tok,
        "rank": args.rank,
        "peak_lr": args.peak_lr,
        "final_nll": round(mean(losses[-10:]), 4) if losses else None,
        "state_path": state_path,
        "sampler_path": sampler_path,
        "external_path": external_path,
        "cumulative_usd_after_train": cum_usd,
    }
    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[saved] state={state_path} | sampler={sampler_path} | external={external_path} | spent=${cum_usd:.4f}")

    # Cold 8-seed eval + [REDACTED_UNRELATED_PROJECT] English leak gate
    sampler = service.create_sampling_client(model_path=sampler_path)
    res = eval_seeds_parallel(
        sampler_client=sampler,
        tok=tok,
        seeds=VAL_SEEDS_8,
        label=f"{args.run_name}_val8",
        max_turns=220,
        max_new_tokens=256,
        temperature=0.0,
        max_workers=8,
        max_usd=args.max_usd,
        save_transcripts_prefix=args.run_name,
    )
    leak = eval_solen_leak_gate(sampler_client=sampler, tok=tok, label=args.run_name, max_usd=args.max_usd)
    out = {"meta": meta, "balatro_val8": res, "solen_leak_gate": leak}
    (EVALS_DIR / f"{args.run_name}_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"\n[STAGE 1 SFT] TOT={res['total_blinds']} ({res['mean_blinds']}/seed) | "
        f"max_b={res['max_blinds']} | best_hand={res['best_hand']} | won8={res['won_ante8']}/8 | "
        f"legal={res['legal_moves']}/{res['total_moves']} ({res['legal_pct']}%) | "
        f"forf={res['forfeits']}/{res['num_seeds']} | eng_leak={leak['eng_leak']} | "
        f"wall={res['wall_s']}s | spent=${get_spent_usd():.4f} / $3.00"
    )
    for row in res["seeds"]:
        print(
            f"  {row['seed']:8s}: A{row['ante']} b={row['blinds_cleared']:2d} "
            f"best={row['best_hand']:6d} {row['termination_reason']:10s} "
            f"legal={row['legal_moves']}/{row['total_moves']} parse_fail={row['parse_fails']}"
        )


if __name__ == "__main__":
    main()

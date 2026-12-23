"""Stage 2: On-Policy Self-Play RFT + K=4 Ante-1/2 Combat Rescues on Tinker.

Resumes from a saved Tinker LoRA state (e.g., stage1_comp_sft_state):
  1. Rolls out N disjoint INK_RL_* training seeds in parallel with mild exploration (T=0.45).
  2. For any early death (blinds_cleared <= 2), replays the seed up to K=4 times with T=0.65
     to harvest on-policy Ante-1/2 combat rescues.
  3. Filters elite trajectories (strips forfeit tails, drops low-blind deaths) and trains a
     focused Dimuon LoRA RFT update (~$0.35-$0.45 total stage spend).
  4. Saves state, sampler, and external HF LoRA weights + evaluates on 8 cold VAL seeds + [REDACTED_UNRELATED_PROJECT] leak gate.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from typing import Any, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tinker
from tinker import types
from src.inkling_balatro_core import (
    BASE_MODEL,
    EVALS_DIR,
    PRICE_PREFILL_PER_M,
    PRICE_SAMPLE_PER_M,
    PRICE_TRAIN_PER_M,
    RUNS_DIR,
    VAL_SEEDS_8,
    VAL_SEEDS_16,
    XML_STOPS,
    check_budget,
    clean_solen_reply,
    encode_balatro_datum,
    eval_seeds_parallel,
    eval_solen_leak_gate,
    get_spent_usd,
    get_tokenizer,
    make_env,
    parse_tool_call,
    record_spend,
    render_balatro_prompt,
)


def rollout_collect_turns(
    sampler_client,
    tok,
    seed: str,
    temp_combat: float = 0.35,
    temp_shop: float = 0.55,
    max_turns: int = 200,
    max_new_tokens: int = 256,
    seed_offset: int = 0,
) -> dict:
    env = make_env()
    obs = env.reset(seed=seed)
    total_prefill = 0
    total_sample = 0
    turns: List[dict] = []

    for t in range(max_turns):
        if env._done:
            break
        pv = env._pv or {}
        phase = str(pv.get("phase") or "")
        ante = int((pv.get("game") or {}).get("ante", 1))
        temp = temp_shop if phase in ("shop", "pack_opening") else temp_combat

        prompt_str = render_balatro_prompt(obs)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        total_prefill += len(p_ids)

        sp = types.SamplingParams(
            max_tokens=max_new_tokens,
            temperature=float(temp),
            top_p=0.95,
            stop=XML_STOPS,
            seed=int(seed_offset) * 10000 + t + 7,
        )
        res = sampler_client.sample(
            prompt=types.ModelInput.from_ints(p_ids),
            num_samples=1,
            sampling_params=sp,
        ).result()
        gen_ids = list(res.sequences[0].tokens)
        total_sample += len(gen_ids)
        reply = clean_solen_reply(tok.decode(gen_ids, skip_special_tokens=False))

        outcome = env.step(reply, prompt_tokens=len(p_ids), completion_tokens=len(gen_ids))
        obs = outcome.observation
        if outcome.legal_ok:
            turns.append({
                "t": t,
                "ante": ante,
                "phase": phase,
                "prompt": prompt_str,
                "completion": reply.strip() + "\nEND",
            })
        if outcome.done:
            break

    term = str(env._termination_reason or "max_turns")
    return {
        "seed": seed,
        "blinds": int(env.blinds_beaten),
        "ante": int(((env._pv or {}).get("game") or {}).get("ante", 1)),
        "best_hand": int(env.best_hand_decimal),
        "forfeit": term == "forfeit",
        "won_ante8": bool(env.won_ante8),
        "prefill_tokens": total_prefill,
        "sample_tokens": total_sample,
        "turns": turns,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="stage2_selfplay_rft")
    ap.add_argument("--parent-run", default="stage1_comp_sft")
    ap.add_argument("--num-seeds", type=int, default=18)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--rescue-k", type=int, default=4)
    ap.add_argument("--temp-combat", type=float, default=0.50)
    ap.add_argument("--temp-shop", type=float, default=0.55)
    ap.add_argument("--anchor-jsonl", default="")
    ap.add_argument("--max-train-turns", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--peak-lr", type=float, default=1.0e-3)
    ap.add_argument("--eval-16", action="store_true")
    ap.add_argument("--max-usd", type=float, default=3.00)
    args = ap.parse_args()

    parent_meta = json.loads((RUNS_DIR / args.parent_run / "meta.json").read_text(encoding="utf-8"))
    state_path = parent_meta["state_path"]
    sampler_path = parent_meta["sampler_path"]

    tok = get_tokenizer(parent_meta.get("base_model", BASE_MODEL))
    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(model_path=sampler_path)

    train_seeds = [f"INK_RL_{i:04d}" for i in range(args.seed_start, args.seed_start + args.num_seeds)]
    check_budget(0.10, max_usd=args.max_usd, label=f"{args.run_name}_rollouts")

    print(f"[{args.run_name}] Rolling out {len(train_seeds)} train seeds from {args.parent_run} (spent=${get_spent_usd():.4f})...")
    t0 = time.time()
    eps: List[dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            ex.submit(rollout_collect_turns, sampler, tok, s, args.temp_combat, args.temp_shop, 180, 256, idx + 1)
            for idx, s in enumerate(train_seeds)
        ]
        for fut in as_completed(futs):
            eps.append(fut.result())

    tot_p = sum(e["prefill_tokens"] for e in eps)
    tot_s = sum(e["sample_tokens"] for e in eps)
    record_spend(f"{args.run_name}_rollouts", prefill_tok=tot_p, sample_tok=tot_s, max_usd=args.max_usd)

    blinds_list = sorted([e["blinds"] for e in eps], reverse=True)
    print(f"  [rollouts] {len(eps)} eps in {time.time()-t0:.1f}s | blinds={blinds_list[:12]} | sum={sum(blinds_list)} | spent=${get_spent_usd():.4f}")

    # K-retry Ante-1/2 combat rescues on early deaths (blinds <= 1)
    early_dead = [e["seed"] for e in eps if e["blinds"] <= 1][:8]
    rescue_turns: List[dict] = []
    if early_dead and args.rescue_k > 0:
        check_budget(0.08, max_usd=args.max_usd, label=f"{args.run_name}_rescues")
        res_eps = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = []
            for si, s in enumerate(early_dead):
                for k in range(args.rescue_k):
                    futs.append(ex.submit(rollout_collect_turns, sampler, tok, s, 0.70, 0.65, 45, 256, 500 + si * 10 + k))
            for fut in as_completed(futs):
                res_eps.append(fut.result())
        rp = sum(e["prefill_tokens"] for e in res_eps)
        rs = sum(e["sample_tokens"] for e in res_eps)
        record_spend(f"{args.run_name}_rescues", prefill_tok=rp, sample_tok=rs, max_usd=args.max_usd)
        rescued = [e for e in res_eps if e["blinds"] >= 2 and not e["forfeit"]]
        for e in rescued:
            rescue_turns.extend(e["turns"])
        print(f"  [rescues] {len(rescued)}/{len(res_eps)} rescued (>=2 blinds) -> +{len(rescue_turns)} turns | spent=${get_spent_usd():.4f}")

    # Select elite turns (strictly strip forfeit tails)
    eps.sort(key=lambda e: (e["blinds"], e["best_hand"]), reverse=True)
    min_b = max(2, eps[len(eps) // 2]["blinds"]) if eps else 2
    elite_turns: List[dict] = []
    for e in eps:
        if e["blinds"] < min_b:
            continue
        tlist = e["turns"]
        if e["forfeit"]:
            if e["blinds"] < 6:
                continue
            tlist = tlist[:-8] if len(tlist) > 12 else []
        elite_turns.extend(tlist)

    anchor_turns: List[dict] = []
    if args.anchor_jsonl and Path(args.anchor_jsonl).exists():
        anchor_turns = [json.loads(ln) for ln in Path(args.anchor_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"  [anchors] Loaded {len(anchor_turns)} surgical repair anchor turns from {args.anchor_jsonl}")

    on_policy_pool = elite_turns + rescue_turns
    rng = random.Random(20261222 + args.seed_start)
    rng.shuffle(on_policy_pool)
    cap_onpol = max(0, args.max_train_turns - len(anchor_turns))
    all_turns = on_policy_pool[:cap_onpol] + anchor_turns
    rng.shuffle(all_turns)

    if len(all_turns) < 16:
        print(f"[WARN] Too few elite turns ({len(all_turns)}), aborting train step cleanly.")
        return

    datums = []
    tot_train_tok = 0
    for r in all_turns:
        d, np_, nc_ = encode_balatro_datum(r["prompt"], r["completion"], tok, sample_weight=1.0)
        datums.append(d)
        tot_train_tok += (np_ + nc_ - 1)

    est_train_usd = (tot_train_tok * PRICE_TRAIN_PER_M) / 1e6
    check_budget(est_train_usd + 0.06, max_usd=args.max_usd, label=f"{args.run_name}_train")

    print(f"[{args.run_name}] Resuming state {state_path} | {len(datums)} turns ({tot_train_tok:,} tok, ~${est_train_usd:.4f})...")
    tc = service.create_training_client_from_state(
        path=state_path,
        optimizer=types.DimuonOptimizerConfig(type="dimuon", version=1),
    )

    num_updates = math.ceil(len(datums) / args.batch_size)
    losses = []
    t1 = time.time()
    for upd, bi in enumerate(range(0, len(datums), args.batch_size), start=1):
        batch_data = datums[bi : bi + args.batch_size]
        lr = args.peak_lr * max(0.10, 1.0 - ((upd - 1) / max(1, num_updates)))
        fb_fut = tc.forward_backward(batch_data, "cross_entropy")
        op_fut = tc.optim_step(types.DimuonParams(type="dimuon", learning_rate=lr, beta1=0.9, grad_clip_norm=0.0))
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
        if upd % 10 == 0 or upd == num_updates:
            print(f"  [upd {upd}/{num_updates}] lr={lr:.2e} nll={mean(losses[-10:]):.4f} elapsed={time.time()-t1:.1f}s", flush=True)

    cum_usd = record_spend(f"{args.run_name}_train", train_tok=tot_train_tok, max_usd=args.max_usd)
    new_state = getattr(tc.save_state(f"{args.run_name}_state").result(), "path", "")
    new_sampler = getattr(tc.save_weights_for_sampler(f"{args.run_name}_sampler").result(), "path", "")
    ext_path = None
    try:
        ext_path = getattr(tc.save_weights_external(f"{args.run_name}_external").result(), "path", "")
    except Exception as e:
        print(f"  [warn] external export: {e}")

    meta = {
        "run_name": args.run_name,
        "parent_run": args.parent_run,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "elite_turns": len(elite_turns),
        "rescue_turns": len(rescue_turns),
        "train_turns": len(datums),
        "train_tokens": tot_train_tok,
        "peak_lr": args.peak_lr,
        "final_nll": round(mean(losses[-10:]), 4) if losses else None,
        "state_path": new_state,
        "sampler_path": new_sampler,
        "external_path": ext_path,
        "cumulative_usd_after_train": cum_usd,
    }
    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    eval_seeds = VAL_SEEDS_16 if args.eval_16 else VAL_SEEDS_8
    new_sc = service.create_sampling_client(model_path=new_sampler)
    res = eval_seeds_parallel(
        sampler_client=new_sc,
        tok=tok,
        seeds=eval_seeds,
        label=f"{args.run_name}_val{len(eval_seeds)}",
        max_turns=240,
        max_new_tokens=256,
        temperature=0.0,
        max_workers=8,
        max_usd=args.max_usd,
        save_transcripts_prefix=args.run_name,
    )
    leak = eval_solen_leak_gate(sampler_client=new_sc, tok=tok, label=args.run_name, max_usd=args.max_usd)
    out = {"meta": meta, "balatro_val": res, "solen_leak_gate": leak}
    (EVALS_DIR / f"{args.run_name}_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"\n[{args.run_name}] TOT={res['total_blinds']} ({res['mean_blinds']}/seed) | "
        f"max_b={res['max_blinds']} | best_hand={res['best_hand']} | won8={res['won_ante8']}/{len(eval_seeds)} | "
        f"legal={res['legal_moves']}/{res['total_moves']} ({res['legal_pct']}%) | "
        f"forf={res['forfeits']}/{res['num_seeds']} | eng_leak={leak['eng_leak']} | "
        f"spent=${get_spent_usd():.4f} / $3.00"
    )
    for row in res["seeds"]:
        print(
            f"  {row['seed']:8s}: A{row['ante']} b={row['blinds_cleared']:2d} "
            f"best={row['best_hand']:6d} {row['termination_reason']:10s} "
            f"legal={row['legal_moves']}/{row['total_moves']}"
        )


if __name__ == "__main__":
    main()

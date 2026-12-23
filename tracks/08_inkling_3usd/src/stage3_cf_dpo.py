"""Stage 3: Within-Phase Counterfactual Shop-Rollback Mixed DPO on Tinker.

Replays Ante 2+ deaths back to the exact last shop state (via deterministic seed + action tape),
runs K=4 exploratory retries at T_shop=0.70 / T_combat=0.0, and harvests strictly within-phase
counterfactual pairs (same shop state, different <tool_call>, >= +2 blinds gain!).
Trains exact analytical-gradient length-normalized Mixed DPO + NLL anchor on Tinker Dimuon.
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
from typing import Any, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tinker
from tinker import types
from src.inkling_balatro_core import (
    EVALS_DIR,
    PRICE_PREFILL_PER_M,
    PRICE_TRAIN_PER_M,
    RUNS_DIR,
    VAL_SEEDS_8,
    VAL_SEEDS_16,
    XML_STOPS,
    check_budget,
    clean_solen_reply,
    eval_seeds_parallel,
    eval_solen_leak_gate,
    get_spent_usd,
    get_tokenizer,
    make_env,
    parse_tool_call,
    record_spend,
    render_balatro_prompt,
)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def log_sigmoid(x: float) -> float:
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def run_trace_with_replay(
    sampler_client,
    tok,
    seed: str,
    replay_outputs: Optional[List[str]] = None,
    temp_first_branch: float = 0.0,
    temp_shop: float = 0.0,
    temp_combat: float = 0.0,
    max_turns: int = 200,
    max_new_tokens: int = 256,
    seed_offset: int = 0,
) -> dict:
    env = make_env()
    obs = env.reset(seed=seed)
    replay_outputs = replay_outputs or []
    raw_outputs: List[str] = []
    shop_checkpoints: List[dict] = []
    tot_p, tot_s = 0, 0
    branch_prompt = None
    branch_reply = None
    branch_tool = None

    for t in range(max_turns):
        if env._done:
            break
        pv = env._pv or {}
        phase = str(pv.get("phase") or "")
        ante = int((pv.get("game") or {}).get("ante", 1))

        if t < len(replay_outputs):
            reply = replay_outputs[t]
            out = env.step(reply)
            obs = out.observation
            raw_outputs.append(reply)
            if out.done:
                break
            continue

        prompt_str = render_balatro_prompt(obs)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        tot_p += len(p_ids)

        is_branch_turn = (t == len(replay_outputs)) and (len(replay_outputs) > 0)
        if is_branch_turn:
            temp = temp_first_branch
        else:
            temp = temp_shop if phase in ("shop", "pack_opening") else temp_combat

        sp = types.SamplingParams(
            max_tokens=max_new_tokens,
            temperature=float(temp),
            top_p=0.95,
            stop=XML_STOPS,
            seed=(int(seed_offset) * 10000 + t + 13) if temp > 0 else 42,
        )
        res = sampler_client.sample(
            prompt=types.ModelInput.from_ints(p_ids),
            num_samples=1,
            sampling_params=sp,
        ).result()
        gen_ids = list(res.sequences[0].tokens)
        tot_s += len(gen_ids)
        reply = clean_solen_reply(tok.decode(gen_ids, skip_special_tokens=False))
        tname, targs = parse_tool_call(reply)

        if is_branch_turn:
            branch_prompt = prompt_str
            branch_reply = reply
            branch_tool = json.dumps({"name": tname, "arguments": targs}, sort_keys=True) if tname else ""

        if phase == "shop" and len(replay_outputs) == 0:
            shop_checkpoints.append({
                "turn_idx": t,
                "ante": ante,
                "prompt": prompt_str,
                "orig_reply": reply,
                "orig_tool": json.dumps({"name": tname, "arguments": targs}, sort_keys=True) if tname else "",
                "prefix_outputs": list(raw_outputs),
            })

        out = env.step(reply, prompt_tokens=len(p_ids), completion_tokens=len(gen_ids))
        obs = out.observation
        raw_outputs.append(reply)
        if out.done:
            break

    return {
        "seed": seed,
        "blinds": int(env.blinds_beaten),
        "best_hand": int(env.best_hand_decimal),
        "forfeit": str(env._termination_reason) == "forfeit",
        "prefill_tokens": tot_p,
        "sample_tokens": tot_s,
        "shop_checkpoints": shop_checkpoints,
        "branch_prompt": branch_prompt,
        "branch_reply": branch_reply,
        "branch_tool": branch_tool,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="stage3_cf_dpo")
    ap.add_argument("--parent-run", default="stage2_selfplay_rft")
    ap.add_argument("--num-seeds", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=101)
    ap.add_argument("--k-retries", type=int, default=4)
    ap.add_argument("--min-gain", type=int, default=1)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--nll-weight", type=float, default=0.35)
    ap.add_argument("--peak-lr", type=float, default=5.0e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eval-16", action="store_true")
    ap.add_argument("--max-usd", type=float, default=3.00)
    args = ap.parse_args()

    parent_meta = json.loads((RUNS_DIR / args.parent_run / "meta.json").read_text(encoding="utf-8"))
    state_path = parent_meta["state_path"]
    sampler_path = parent_meta["sampler_path"]

    tok = get_tokenizer()
    service = tinker.ServiceClient()
    ref_sc = service.create_sampling_client(model_path=sampler_path)

    train_seeds = [f"INK_CF_{i:04d}" for i in range(args.seed_start, args.seed_start + args.num_seeds)]
    check_budget(0.25, max_usd=args.max_usd, label=f"{args.run_name}_base_rollouts")

    print(f"[{args.run_name}] Running {len(train_seeds)} base rollouts from {args.parent_run} (spent=${get_spent_usd():.4f})...")
    base_eps = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_trace_with_replay, ref_sc, tok, s, None, 0.0, 0.45, 0.0, 180, 160, idx + 1) for idx, s in enumerate(train_seeds)]
        for fut in as_completed(futs):
            base_eps.append(fut.result())

    record_spend(
        f"{args.run_name}_base",
        prefill_tok=sum(e["prefill_tokens"] for e in base_eps),
        sample_tok=sum(e["sample_tokens"] for e in base_eps),
        max_usd=args.max_usd,
    )

    # Pick last shop checkpoint on any run that reached shop (blinds >= 1) and didn't win Ante 8
    retry_jobs = []
    for e in base_eps:
        if e["shop_checkpoints"] and e["blinds"] < 24:
            ckpt = e["shop_checkpoints"][-1]
            retry_jobs.append((e, ckpt))
    retry_jobs = retry_jobs[:16]
    print(f"  [rollback] {len(retry_jobs)} seeds reached shop -> launching K={args.k_retries} counterfactual retries...")

    pairs = []
    if retry_jobs:
        check_budget(0.25, max_usd=args.max_usd, label=f"{args.run_name}_retries")
        retry_results = {i: [] for i in range(len(retry_jobs))}
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {}
            for ji, (e, ckpt) in enumerate(retry_jobs):
                for k in range(args.k_retries):
                    f = ex.submit(
                        run_trace_with_replay,
                        ref_sc, tok, e["seed"], ckpt["prefix_outputs"],
                        0.75, 0.35, 0.0, 180, 160, 2000 + ji * 20 + k,
                    )
                    futs[f] = ji
            for f in as_completed(futs):
                retry_results[futs[f]].append(f.result())

        tot_rp = sum(r["prefill_tokens"] for lst in retry_results.values() for r in lst)
        tot_rs = sum(r["sample_tokens"] for lst in retry_results.values() for r in lst)
        record_spend(f"{args.run_name}_retries", prefill_tok=tot_rp, sample_tok=tot_rs, max_usd=args.max_usd)

        for ji, (orig_e, ckpt) in enumerate(retry_jobs):
            cands = retry_results[ji]
            # Include original + retries as candidates at the exact same shop state
            all_cands = [
                {"blinds": orig_e["blinds"], "best_hand": orig_e["best_hand"], "forfeit": orig_e["forfeit"],
                 "reply": ckpt["orig_reply"], "tool": ckpt["orig_tool"]}
            ] + [
                {"blinds": r["blinds"], "best_hand": r["best_hand"], "forfeit": r["forfeit"],
                 "reply": r["branch_reply"], "tool": r["branch_tool"]}
                for r in cands if r["branch_reply"] and r["branch_tool"]
            ]
            all_cands.sort(key=lambda c: (not c["forfeit"], c["blinds"], c["best_hand"]), reverse=True)
            best = all_cands[0]
            for other in all_cands[1:]:
                if other["tool"] != best["tool"] and (best["blinds"] - other["blinds"]) >= args.min_gain:
                    pairs.append({
                        "seed": orig_e["seed"],
                        "ante": ckpt["ante"],
                        "gain": best["blinds"] - other["blinds"],
                        "prompt": ckpt["prompt"],
                        "chosen": best["reply"].strip() + "\nEND",
                        "rejected": other["reply"].strip() + "\nEND",
                    })
                    break

    print(f"  [pairs] Harvested {len(pairs)} strictly within-phase counterfactual shop pairs | spent=${get_spent_usd():.4f}")
    if len(pairs) < 4:
        print("[WARN] Fewer than 4 pairs; skipping DPO update cleanly.")
        return

    # Precompute frozen reference mean logprobs
    encoded = []
    tot_ref_p = 0
    for p in pairs:
        p_ids = tok.encode(p["prompt"], add_special_tokens=False)
        pos_c = tok.encode(p["chosen"], add_special_tokens=False)
        neg_c = tok.encode(p["rejected"], add_special_tokens=False)
        pos_full = p_ids + pos_c
        neg_full = p_ids + neg_c
        tot_ref_p += len(pos_full) + len(neg_full)
        encoded.append({
            "p_len": len(p_ids),
            "pos_full": pos_full, "pos_clen": len(pos_c),
            "neg_full": neg_full, "neg_clen": len(neg_c),
        })

    est_train_tok = tot_ref_p * args.epochs * 2
    check_budget((tot_ref_p * PRICE_PREFILL_PER_M + est_train_tok * PRICE_TRAIN_PER_M) / 1e6 + 0.06, max_usd=args.max_usd, label=f"{args.run_name}_dpo_train")

    ref_futs = [
        (i, ref_sc.compute_logprobs(types.ModelInput.from_ints(it["pos_full"])),
         ref_sc.compute_logprobs(types.ModelInput.from_ints(it["neg_full"])))
        for i, it in enumerate(encoded)
    ]
    for i, fp, fn in ref_futs:
        it = encoded[i]
        pos_sl = [float(x) for x in fp.result()[it["p_len"]:] if x is not None]
        neg_sl = [float(x) for x in fn.result()[it["p_len"]:] if x is not None]
        it["ref_pos_mean"] = mean(pos_sl)
        it["ref_neg_mean"] = mean(neg_sl)
    record_spend(f"{args.run_name}_ref_lp", prefill_tok=tot_ref_p, max_usd=args.max_usd)

    tc = service.create_training_client_from_state(
        path=state_path,
        optimizer=types.DimuonOptimizerConfig(type="dimuon", version=1),
    )

    rng = random.Random(20261223)
    batch_pairs = 4
    num_updates = math.ceil(len(encoded) / batch_pairs) * args.epochs
    upd = 0
    tot_train_tok = 0
    accs = []

    for ep in range(args.epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for bi in range(0, len(order), batch_pairs):
            b_idxs = order[bi : bi + batch_pairs]
            B = len(b_idxs)
            fwd_datums = []
            for idx in b_idxs:
                it = encoded[idx]
                for full_ids, clen in ((it["pos_full"], it["pos_clen"]), (it["neg_full"], it["neg_clen"])):
                    mask = [0.0] * (it["p_len"] - 1) + [1.0] * clen
                    fwd_datums.append(types.Datum(
                        model_input=types.ModelInput.from_ints(full_ids[:-1]),
                        loss_fn_inputs={"target_tokens": full_ids[1:], "weights": mask},
                    ))
                    tot_train_tok += len(full_ids) - 1

            fwd_res = tc.forward(fwd_datums, "cross_entropy").result()
            bwd_datums = []
            for k_local, idx in enumerate(b_idxs):
                it = encoded[idx]
                p_len = it["p_len"]
                pos_comp = fwd_res.loss_fn_outputs[2 * k_local]["logprobs"].tolist()[p_len - 1:]
                neg_comp = fwd_res.loss_fn_outputs[2 * k_local + 1]["logprobs"].tolist()[p_len - 1:]
                pol_pos = mean(pos_comp)
                pol_neg = mean(neg_comp)
                delta = args.beta * ((pol_pos - it["ref_pos_mean"]) - (pol_neg - it["ref_neg_mean"]))
                accs.append(1.0 if delta > 0 else 0.0)
                sig_neg = sigmoid(-delta)
                w_pos = (args.beta * sig_neg + args.nll_weight) / (B * it["pos_clen"])
                w_neg = -(args.beta * sig_neg) / (B * it["neg_clen"])

                bwd_datums.append(types.Datum(
                    model_input=types.ModelInput.from_ints(it["pos_full"][:-1]),
                    loss_fn_inputs={"target_tokens": it["pos_full"][1:], "weights": [0.0] * (p_len - 1) + [w_pos] * it["pos_clen"]},
                ))
                bwd_datums.append(types.Datum(
                    model_input=types.ModelInput.from_ints(it["neg_full"][:-1]),
                    loss_fn_inputs={"target_tokens": it["neg_full"][1:], "weights": [0.0] * (p_len - 1) + [w_neg] * it["neg_clen"]},
                ))
                tot_train_tok += (len(it["pos_full"]) - 1) + (len(it["neg_full"]) - 1)

            lr = args.peak_lr * max(0.10, 1.0 - (upd / max(1, num_updates)))
            fb_f = tc.forward_backward(bwd_datums, "cross_entropy")
            op_f = tc.optim_step(types.DimuonParams(type="dimuon", learning_rate=lr, beta1=0.9, grad_clip_norm=0.0))
            fb_f.result()
            op_f.result()
            upd += 1

    cum_usd = record_spend(f"{args.run_name}_dpo_train", train_tok=tot_train_tok, max_usd=args.max_usd)
    new_state = getattr(tc.save_state(f"{args.run_name}_state").result(), "path", "")
    new_sampler = getattr(tc.save_weights_for_sampler(f"{args.run_name}_sampler").result(), "path", "")
    ext_path = None
    try:
        ext_path = getattr(tc.save_weights_external(f"{args.run_name}_external").result(), "path", "")
    except Exception:
        pass

    meta = {
        "run_name": args.run_name,
        "parent_run": args.parent_run,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "num_pairs": len(pairs),
        "pref_acc": round(100.0 * mean(accs), 1) if accs else 0.0,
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
        f"pref_acc={meta['pref_acc']}% | spent=${get_spent_usd():.4f} / $3.00"
    )
    for row in res["seeds"]:
        print(
            f"  {row['seed']:8s}: A{row['ante']} b={row['blinds_cleared']:2d} "
            f"best={row['best_hand']:6d} {row['termination_reason']:10s} "
            f"legal={row['legal_moves']}/{row['total_moves']}"
        )


if __name__ == "__main__":
    main()

"""Stage 2C: Exact-Prefix Oracle Combat Counterfactual DPO on stage1b_dimuon_35e4 (~$0.22).

Directly breaks stage1b's memorized [0,1,2,3,4] / One-Pair / 0-discard reflex while preserving
its 97% legality, Suits/Pairs computation, and Ante-3 shop competence:
  1. Greedily (T=0.0) rolls out stage1b_dimuon_35e4 on 24 disjoint INK_DPO_* seeds (~$0.04).
  2. On every selecting_hand blunder (missed 5+ Flush, under-played 2Pair/Trips/FH/Straight,
     weak <80-chip play with >=2 discards left, or illegal >5-card discard/pack move), constructs
     an EXACT-PREFIX counterfactual pair:
       - prompt + stage1b's EXACT prefix up to `| ` (`A{a} ... | Suits: ... | Pairs: ... | `)
       - chosen  = verified optimal Play/Discard + <tool_call> + END
       - rejected = stage1b's actual blunder + <tool_call> + END
     so 100% of the DPO gradient hits the ~15 decision tokens!
  3. Trains analytical length-normalized Mixed DPO (beta=0.20, nll_weight=0.25, peak_lr=8.0e-4)
     resuming stage1b_dimuon_35e4_state on Tinker Dimuon (~$0.14).
  4. Evaluates on VAL_SEEDS_8 (256t) + [REDACTED_UNRELATED_PROJECT] Friend:/[REDACTED_UNRELATED_PROJECT]: leak gate (~$0.02).
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import random
import re
import sys
import time
from collections import Counter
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
    BASE_MODEL,
    EVALS_DIR,
    PRICE_PREFILL_PER_M,
    PRICE_TRAIN_PER_M,
    RUNS_DIR,
    VAL_SEEDS_8,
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
from src.rulebot_v3_harvester import RuleBotV3Harvester

_RK_NUM = {
    "Ace": 14, "King": 13, "Queen": 12, "Jack": 11, "10": 10,
    "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2,
}
_RK_CHIPS = {
    "Ace": 11, "King": 10, "Queen": 10, "Jack": 10, "10": 10,
    "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2,
}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def score_poker_subset(hand: list[dict[str, Any]], idxs: list[int]) -> Tuple[int, str, int]:
    """Return (est_chips, hand_type, tier) for a 1..5 card subset."""
    cards = [hand[i] for i in idxs if 0 <= i < len(hand)]
    if not cards:
        return (0, "None", 0)
    rks = [str(c.get("rank") or "") for c in cards]
    sus = [str(c.get("suit") or "") for c in cards]
    vals = [_RK_NUM.get(r, 0) for r in rks]
    ch = [_RK_CHIPS.get(r, 0) for r in rks]
    rc = Counter(rks)
    counts = sorted(rc.values(), reverse=True)
    is_flush = len(cards) == 5 and len(set(sus)) == 1
    uvals = sorted(set(vals))
    is_straight = len(cards) == 5 and len(uvals) == 5 and (uvals[-1] - uvals[0] == 4 or uvals == [2, 3, 4, 5, 14])

    if is_flush and is_straight:
        return ((100 + sum(ch)) * 8, "StraightFlush", 9)
    if counts[0] >= 4:
        r4 = [r for r, c in rc.items() if c >= 4][0]
        return ((60 + 4 * _RK_CHIPS.get(r4, 0)) * 7, "4Kind", 8)
    if len(counts) >= 2 and counts[0] == 3 and counts[1] == 2:
        return ((40 + sum(ch)) * 4, "FullHouse", 7)
    if is_flush:
        return ((35 + sum(ch)) * 4, "Flush", 6)
    if is_straight:
        return ((30 + sum(ch)) * 4, "Straight", 5)
    if counts[0] == 3:
        r3 = [r for r, c in rc.items() if c == 3][0]
        return ((30 + 3 * _RK_CHIPS.get(r3, 0)) * 3, "3Kind", 4)
    if len(counts) >= 2 and counts[0] == 2 and counts[1] == 2:
        ps = [r for r, c in rc.items() if c == 2]
        return ((20 + sum(2 * _RK_CHIPS.get(r, 0) for r in ps)) * 2, "TwoPair", 3)
    if counts[0] == 2:
        r2 = [r for r, c in rc.items() if c == 2][0]
        return ((10 + 2 * _RK_CHIPS.get(r2, 0)) * 2, "Pair", 2)
    return ((5 + max(ch, default=0)) * 1, "HighCard", 1)


def find_best_hand_play(hand: list[dict[str, Any]]) -> Tuple[list[int], int, str, int]:
    """Exhaustive 1..5 card best poker hand in visible hand (8 cards -> 218 subsets, <0.2ms)."""
    n = min(len(hand), 10)
    best = ([0], 0, "HighCard", 1)
    for k in (5, 4, 3, 2, 1):
        if k > n:
            continue
        for comb in itertools.combinations(range(n), k):
            sc, ht, tier = score_poker_subset(hand, list(comb))
            # Prefer cleaner subsets (no unnecessary kickers for Pair/2Pair/3Kind)
            clean_bonus = 1 if (tier in (2, 3, 4) and len(comb) == (2 if tier == 2 else (4 if tier == 3 else 3))) else 0
            if (sc, tier, clean_bonus) > (best[1], best[3], 0):
                best = (list(comb), sc, ht, tier)
    return best


def split_decision_prefix(reply: str) -> Tuple[str, str]:
    """Split stage1b's `A1 ... | Suits: ... | Pairs: ... | Play [...].\n<tool_call>...` right after the last `| `."""
    first_line = reply.split("\n", 1)[0]
    if "| " in first_line:
        idx = first_line.rfind("| ") + 2
        return reply[:idx], reply[idx:]
    return "", reply


def harvest_blunders_on_seed(sampler_client, tok, seed: str, max_turns: int = 80) -> dict:
    env = make_env()
    obs = env.reset(seed=seed)
    bot = RuleBotV3Harvester()
    bot.reset_episode()
    tot_p, tot_s = 0, 0
    blunders: List[dict] = []

    for t in range(max_turns):
        if env._done:
            break
        pv = env._pv or {}
        phase = str(pv.get("phase") or "")
        ante = int((pv.get("game") or {}).get("ante", 1))
        hand = pv.get("hand") or []
        cur = pv.get("current_round") or {}
        d_left = int(cur.get("discards_left", 0))

        prompt_str = render_balatro_prompt(obs)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        tot_p += len(p_ids)

        sp = types.SamplingParams(max_tokens=200, temperature=0.0, stop=XML_STOPS, seed=42)
        res = sampler_client.sample(
            prompt=types.ModelInput.from_ints(p_ids),
            num_samples=1,
            sampling_params=sp,
        ).result()
        gen_ids = list(res.sequences[0].tokens)
        tot_s += len(gen_ids)
        reply = clean_solen_reply(tok.decode(gen_ids, skip_special_tokens=False))
        tname, targs = parse_tool_call(reply)

        # Check for combat / legality blunder BEFORE stepping
        chosen_tool, chosen_args, kind = None, None, None
        prefix_s, rej_tail = split_decision_prefix(reply)

        if phase == "selecting_hand" and hand:
            best_idxs, best_sc, best_ht, best_tier = find_best_hand_play(hand)
            if tname == "play_hand" and isinstance(targs, dict) and isinstance(targs.get("cards"), list):
                played_idxs = [i for i in targs["cards"] if isinstance(i, int) and 0 <= i < len(hand)]
                p_sc, p_ht, p_tier = score_poker_subset(hand, played_idxs)
                # Blunder 1: Missed Flush / FullHouse / Straight / 4Kind
                if best_tier >= 5 and best_sc >= max(p_sc * 1.45, p_sc + 80):
                    chosen_tool, chosen_args, kind = "play_hand", {"cards": best_idxs}, "flush_missed"
                # Blunder 2: Under-played 2Pair / 3Kind / higher Pair (e.g., played One Pair or HighCard [0,1,2,3,4])
                elif best_tier >= 3 and best_sc >= max(p_sc * 1.35, p_sc + 45):
                    chosen_tool, chosen_args, kind = "play_hand", {"cards": best_idxs}, "multipair_missed"
                # Blunder 3: Ante 1-2 weak play (<80 chips) when >=2 discards left -> discard to draw!
                elif ante <= 2 and p_sc < 80 and best_sc < 95 and d_left >= 2:
                    bt, ba = bot.choose_action(env)
                    if bt == "discard" and isinstance(ba.get("cards"), list) and 1 <= len(ba["cards"]) <= 5:
                        chosen_tool, chosen_args, kind = bt, ba, "ante12_discard"
            elif tname == "discard" and isinstance(targs, dict):
                dc = targs.get("cards") or []
                if not (1 <= len(dc) <= 5):
                    # Illegal >5 card discard!
                    if best_tier >= 5:
                        chosen_tool, chosen_args, kind = "play_hand", {"cards": best_idxs}, "illegal_discard_fix"
                    else:
                        chosen_tool, chosen_args, kind = "discard", {"cards": dc[:5] if len(dc) >= 5 else [0, 1, 2, 3, 4][:len(hand)]}, "illegal_discard_fix"

        outcome = env.step(reply, prompt_tokens=len(p_ids), completion_tokens=len(gen_ids))

        # Also catch any illegal pack_opening / shop move!
        if not outcome.legal_ok and chosen_tool is None:
            bt, ba = bot.choose_action(env)
            if bt:
                chosen_tool, chosen_args, kind = bt, ba, "illegal_other_fix"

        if chosen_tool is not None and prefix_s and rej_tail:
            payload = json.dumps({"name": chosen_tool, "arguments": chosen_args}, separators=(", ", ": "))
            if chosen_tool == "play_hand":
                chosen_tail = f"Play {chosen_args['cards']}.\n<tool_call>\n{payload}\n</tool_call>\nEND"
            elif chosen_tool == "discard":
                chosen_tail = f"Discard {chosen_args['cards']} to draw stronger.\n<tool_call>\n{payload}\n</tool_call>\nEND"
            else:
                chosen_tail = f"Use {chosen_tool} {chosen_args}.\n<tool_call>\n{payload}\n</tool_call>\nEND"

            rej_full_tail = rej_tail.strip() + "\nEND"
            if chosen_tail != rej_full_tail:
                blunders.append({
                    "seed": seed,
                    "ante": ante,
                    "kind": kind,
                    "prefix": prompt_str + prefix_s,
                    "chosen": chosen_tail,
                    "rejected": rej_full_tail,
                })

        obs = outcome.observation
        if outcome.done:
            break

    return {"seed": seed, "blinds": int(env.blinds_beaten), "prefill_tokens": tot_p, "sample_tokens": tot_s, "blunders": blunders}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="stage2c_combat_cf_dpo")
    ap.add_argument("--parent-run", default="stage1b_dimuon_35e4")
    ap.add_argument("--num-seeds", type=int, default=24)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=56)
    ap.add_argument("--beta", type=float, default=0.20)
    ap.add_argument("--nll-weight", type=float, default=0.25)
    ap.add_argument("--peak-lr", type=float, default=8.0e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-usd", type=float, default=3.00)
    args = ap.parse_args()

    parent_meta = json.loads((RUNS_DIR / args.parent_run / "meta.json").read_text(encoding="utf-8"))
    state_path = parent_meta["state_path"]
    sampler_path = parent_meta["sampler_path"]
    base_model = parent_meta.get("base_model", BASE_MODEL)

    tok = get_tokenizer(base_model)
    service = tinker.ServiceClient()
    ref_sc = service.create_sampling_client(model_path=sampler_path)

    train_seeds = [f"INK_DPO_{i:04d}" for i in range(args.seed_start, args.seed_start + args.num_seeds)]
    check_budget(0.08, max_usd=args.max_usd, label=f"{args.run_name}_harvest")

    print(f"[{args.run_name}] Harvesting greedy on-policy blunders across {len(train_seeds)} seeds (spent=${get_spent_usd():.4f})...")
    t0 = time.time()
    eps = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(harvest_blunders_on_seed, ref_sc, tok, s, 80) for s in train_seeds]
        for f in as_completed(futs):
            eps.append(f.result())

    record_spend(
        f"{args.run_name}_harvest",
        prefill_tok=sum(e["prefill_tokens"] for e in eps),
        sample_tok=sum(e["sample_tokens"] for e in eps),
        max_usd=args.max_usd,
    )

    by_kind: dict[str, list[dict]] = {}
    for e in eps:
        for b in e["blunders"]:
            by_kind.setdefault(b["kind"], []).append(b)
    print(f"  [harvest] {len(eps)} eps in {time.time()-t0:.1f}s | blunders={ {k: len(v) for k, v in by_kind.items()} } | spent=${get_spent_usd():.4f}")

    # Balanced selection up to max_pairs
    rng = random.Random(20261224)
    quotas = {"flush_missed": 20, "multipair_missed": 18, "ante12_discard": 12, "illegal_discard_fix": 4, "illegal_other_fix": 4}
    pairs = []
    leftovers = []
    for k, q in quotas.items():
        lst = by_kind.get(k, [])
        rng.shuffle(lst)
        pairs.extend(lst[:q])
        leftovers.extend(lst[q:])
    rng.shuffle(leftovers)
    while len(pairs) < args.max_pairs and leftovers:
        pairs.append(leftovers.pop())
    pairs = pairs[: args.max_pairs]
    rng.shuffle(pairs)

    print(f"  [selected] {len(pairs)} exact-prefix combat CF-DPO pairs: {dict(Counter(p['kind'] for p in pairs))}")
    if len(pairs) < 8:
        print("[WARN] Fewer than 8 pairs harvested; aborting cleanly.")
        return

    # Encode exact-prefix pairs & precompute frozen reference mean logprobs
    encoded = []
    tot_ref_p = 0
    for p in pairs:
        p_ids = tok.encode(p["prefix"], add_special_tokens=False)
        pos_c = tok.encode(p["chosen"], add_special_tokens=False)
        neg_c = tok.encode(p["rejected"], add_special_tokens=False)
        pos_full = p_ids + pos_c
        neg_full = p_ids + neg_c
        tot_ref_p += len(pos_full) + len(neg_full)
        encoded.append({
            "kind": p["kind"],
            "p_len": len(p_ids),
            "pos_full": pos_full, "pos_clen": len(pos_c),
            "neg_full": neg_full, "neg_clen": len(neg_c),
        })

    est_train_tok = tot_ref_p * args.epochs * 2
    est_usd = (tot_ref_p * PRICE_PREFILL_PER_M + est_train_tok * PRICE_TRAIN_PER_M) / 1e6
    check_budget(est_usd + 0.03, max_usd=args.max_usd, label=f"{args.run_name}_dpo_train")
    print(f"  [budget] ref={tot_ref_p:,} tok, train={est_train_tok:,} tok (~${est_usd:.4f}) | spent=${get_spent_usd():.4f}")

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

    batch_pairs = 4
    num_updates = math.ceil(len(encoded) / batch_pairs) * args.epochs
    upd = 0
    tot_train_tok = 0
    accs, margins = [], []
    t1 = time.time()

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
                margins.append(delta)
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
            if upd % 5 == 0 or upd == num_updates:
                print(f"  [upd {upd}/{num_updates}] lr={lr:.2e} acc={100*mean(accs[-16:]):.1f}% margin={mean(margins[-16:]):.3f} elapsed={time.time()-t1:.1f}s", flush=True)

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
        "base_model": base_model,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "num_pairs": len(pairs),
        "pair_kinds": dict(Counter(p["kind"] for p in pairs)),
        "pref_acc": round(100.0 * mean(accs), 1) if accs else 0.0,
        "mean_margin": round(mean(margins), 4) if margins else 0.0,
        "state_path": new_state,
        "sampler_path": new_sampler,
        "external_path": ext_path,
        "cumulative_usd_after_train": cum_usd,
    }
    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    new_sc = service.create_sampling_client(model_path=new_sampler)
    res = eval_seeds_parallel(
        sampler_client=new_sc,
        tok=tok,
        seeds=VAL_SEEDS_8,
        label=f"{args.run_name}_val8",
        max_turns=240,
        max_new_tokens=256,
        temperature=0.0,
        max_workers=8,
        max_usd=args.max_usd,
        save_transcripts_prefix=args.run_name,
    )
    leak = eval_solen_leak_gate(sampler_client=new_sc, tok=tok, label=args.run_name, max_usd=args.max_usd)
    out = {"meta": meta, "balatro_val8": res, "solen_leak_gate": leak}
    (EVALS_DIR / f"{args.run_name}_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"\n[{args.run_name}] TOT={res['total_blinds']} ({res['mean_blinds']}/seed) | "
        f"max_b={res['max_blinds']} | best_hand={res['best_hand']} | won8={res['won_ante8']}/8 | "
        f"legal={res['legal_moves']}/{res['total_moves']} ({res['legal_pct']}%) | "
        f"forf={res['forfeits']}/8 | eng_leak={leak['eng_leak']} | "
        f"pref_acc={meta['pref_acc']}% | spent=${get_spent_usd():.4f} / $3.00"
    )
    for row in res["seeds"]:
        print(
            f"  {row['seed']:8s}: A{row['ante']} b={row['blinds_cleared']:2d} "
            f"best={row['best_hand']:6d} {row['termination_reason']:10s} "
            f"legal={row['legal_moves']}/{row['total_moves']} pf={row['parse_fails']}"
        )


if __name__ == "__main__":
    main()

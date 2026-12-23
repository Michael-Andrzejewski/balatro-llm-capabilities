"""No-forfeit retry-backoff diagnostic on the 3 seeds that forfeited under strict greedy T=0.0
(TEST03, TEST02, VAL01) for stage5b_shop_combat_460 (~$0.02, stays strictly under $3.00).

Normal moves stay strictly greedy (T=0.0). Only when a move is illegal, retries bump temperature
(0.4 -> 0.7 -> 1.0 -> 1.15) up to 8 retries before continuing (never forfeits on 3 consecutive errors).
Clearly scoped as a diagnostic separate from canonical strict-forfeit evals.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tinker
from tinker import types
from src.human_balatro_env import HumanBalatroEnv
from src.inkling_balatro_core import (
    BASE_MODEL,
    EVALS_DIR,
    LOGS_DIR,
    RUNS_DIR,
    XML_STOPS,
    check_budget,
    clean_solen_reply,
    get_spent_usd,
    get_tokenizer,
    parse_tool_call,
    record_spend,
    render_balatro_prompt,
)

RETRY_TEMPS = [0.0, 0.45, 0.75, 0.95, 1.10, 1.15, 1.20, 1.25]


def run_noforfeit_seed(sc, tok, seed: str, seed_idx: int) -> dict:
    env = HumanBalatroEnv(
        back="b_red",
        stake=1,
        endless=True,
        invalid_action_mode="retry_then_forfeit",
        max_consecutive_errors=20,
        max_total_errors=60,
        auto_advance_cashout=True,
        enable_macros=True,
    )
    obs = env.reset(seed=seed)
    tot_p, tot_s = 0, 0
    consec_err = 0
    retries_recovered = 0
    turns = []

    for t in range(300):
        if env._done:
            break
        prompt_str = render_balatro_prompt(obs)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        tot_p += len(p_ids)

        temp = RETRY_TEMPS[min(consec_err, len(RETRY_TEMPS) - 1)]
        sp = types.SamplingParams(
            max_tokens=256,
            temperature=float(temp),
            top_p=0.95 if temp > 0 else 1.0,
            stop=XML_STOPS,
            seed=(seed_idx * 10000 + t * 31 + consec_err + 1) if temp > 0 else 42,
        )
        res = sc.sample(prompt=types.ModelInput.from_ints(p_ids), num_samples=1, sampling_params=sp).result()
        gen_ids = list(res.sequences[0].tokens)
        tot_s += len(gen_ids)
        reply = clean_solen_reply(tok.decode(gen_ids, skip_special_tokens=False))
        tname, targs = parse_tool_call(reply)

        pv = env._pv or {}
        phase = str(pv.get("phase") or "")
        ante = int((pv.get("game") or {}).get("ante", 1))

        out = env.step(reply, prompt_tokens=len(p_ids), completion_tokens=len(gen_ids))
        obs = out.observation
        if out.legal_ok:
            if consec_err > 0:
                retries_recovered += 1
            consec_err = 0
        else:
            consec_err += 1

        turns.append({
            "t": t, "ante": ante, "phase": phase, "temp": temp,
            "reply": reply, "tool": tname, "args": targs, "legal": bool(out.legal_ok),
        })
        if out.done:
            break

    return {
        "seed": seed,
        "ante": int(((env._pv or {}).get("game") or {}).get("ante", 1)),
        "blinds_cleared": int(env.blinds_beaten),
        "best_hand": int(env.best_hand_decimal),
        "won_ante8": bool(env.won_ante8),
        "termination_reason": str(env._termination_reason or "max_turns"),
        "legal_moves": int(env.legal_turns),
        "total_moves": int(env.total_model_turns),
        "retries_recovered": retries_recovered,
        "prefill_tokens": tot_p,
        "sample_tokens": tot_s,
        "turns": turns,
    }


def main():
    check_budget(0.03, max_usd=3.00, label="noforfeit_diag_3seeds")
    m = json.loads((RUNS_DIR / "stage5b_shop_combat_460" / "meta.json").read_text(encoding="utf-8"))
    tok = get_tokenizer(m.get("base_model", BASE_MODEL))
    sc = tinker.ServiceClient().create_sampling_client(model_path=m["sampler_path"])

    seeds = ["TEST03", "TEST02", "VAL01"]
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_noforfeit_seed, sc, tok, s, i + 1) for i, s in enumerate(seeds)]
        for f in as_completed(futs):
            results.append(f.result())

    order = {s: i for i, s in enumerate(seeds)}
    results.sort(key=lambda r: order[r["seed"]])
    cum = record_spend(
        "stage5b_noforfeit_diag_3seeds",
        prefill_tok=sum(r["prefill_tokens"] for r in results),
        sample_tok=sum(r["sample_tokens"] for r in results),
        max_usd=3.00,
    )

    for r in results:
        (LOGS_DIR / "episodes" / f"stage5b_noforfeit_{r['seed']}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    summary = [
        {k: r[k] for k in ("seed", "ante", "blinds_cleared", "best_hand", "won_ante8", "termination_reason", "legal_moves", "total_moves", "retries_recovered")}
        for r in results
    ]
    (EVALS_DIR / "stage5b_noforfeit_diag.json").write_text(json.dumps({"results": summary, "cumulative_usd": cum}, indent=2), encoding="utf-8")
    print(f"[NO-FORFEIT DIAG] wall={time.time()-t0:.1f}s | spent=${cum:.4f} / $3.00")
    for r in summary:
        print(
            f"  {r['seed']:8s}: A{r['ante']} b={r['blinds_cleared']:2d} best={r['best_hand']:6d} "
            f"{r['termination_reason']:10s} legal={r['legal_moves']}/{r['total_moves']} recovered={r['retries_recovered']}"
        )


if __name__ == "__main__":
    main()

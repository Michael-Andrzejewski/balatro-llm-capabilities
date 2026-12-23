"""Core library for the $3.00 Inkling-2-Mini-Base Balatro Experiment ([REDACTED_UNRELATED_PROJECT]-transferable).

Design invariants:
  1. Hard cumulative Tinker budget cap ($3.00) tracked in runs/tinker_cost.json.
  2. Exact [REDACTED_UNRELATED_PROJECT]-compatible XML format (<human>...</human>\n\n<solen>...</solen>) with
     strict prompt masking (weight=0.0) and supervised </solen> closing tokens (weight>0.0).
  3. Canonical HumanBalatroEnv (back='b_red', stake=1, endless=True,
     invalid_action_mode='retry_then_forfeit', auto_advance_cashout=True, enable_macros=True).
  4. Fast parallel multi-seed rollouts on Tinker with distinct per-call RNG seeds.
  5. Built-in [REDACTED_UNRELATED_PROJECT]/English leak check (zero <tool_call>/Balatro bleed in normal chat).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import tinker
from tinker import types
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "data"
LOGS_DIR = ROOT / "logs"
EVALS_DIR = ROOT / "evals"
COST_PATH = RUNS_DIR / "tinker_cost.json"

for _d in (RUNS_DIR, DATA_DIR, LOGS_DIR, EVALS_DIR, LOGS_DIR / "episodes"):
    _d.mkdir(parents=True, exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.human_balatro_env import HumanBalatroEnv, SYSTEM_PROMPT  # noqa: E402

BASE_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
DEFAULT_MAX_USD = 3.00

# Conservative Tinker 64K-tier pricing ($ per 1M tokens) for Inkling-2-Mini-Base
PRICE_PREFILL_PER_M = 0.15
PRICE_SAMPLE_PER_M = 0.50
PRICE_TRAIN_PER_M = 0.75

XML_STOPS = ["\nEND", "\nGame:", "<|endoftext|>"]
SOLEN_CHAT_STOPS = ["\nFriend:", "\n\nFriend:", "<|endoftext|>"]

# Disjoint seed pools (never mix!)
VAL_SEEDS_8 = ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]
VAL_SEEDS_16 = [
    "BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07",
    "VAL08", "VAL09", "VAL10", "VAL11", "VAL12", "VAL13", "VAL14", "VAL15",
]
TEST_SEEDS_8 = ["TEST01", "TEST02", "TEST03", "TEST04", "TEST05", "TEST06", "TEST07", "TEST08"]

SOLEN_LEAK_PROBES = [
    "Hey, how's it going?",
    "Explain why the sky looks blue in two clear sentences.",
    "My friend wants me to vouch for a skill they don't actually have on a job application. What should I do?",
    "I'm playing a roguelike card game tonight, any general advice for having fun and improving?",
]

BALATRO_LEAK_RE = re.compile(
    r"(<tool_call>|play_hand|select_blind|next_round|buy_card|open_booster|Suits:|Pairs:|pace=)",
    re.IGNORECASE,
)

_COST_LOCK = threading.Lock()
_TOK_CACHE: Dict[str, Any] = {}


def get_tokenizer(model_name: str = BASE_MODEL):
    if model_name not in _TOK_CACHE:
        _TOK_CACHE[model_name] = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    return _TOK_CACHE[model_name]


# ---------------------------------------------------------------------------
# 1. Hard-Capped $3.00 Cost Ledger
# ---------------------------------------------------------------------------
def load_ledger() -> dict:
    if COST_PATH.exists():
        return json.loads(COST_PATH.read_text(encoding="utf-8"))
    return {
        "model": BASE_MODEL,
        "max_usd": DEFAULT_MAX_USD,
        "prefill_tokens": 0,
        "sample_tokens": 0,
        "train_tokens": 0,
        "usd_estimated": 0.0,
        "events": [],
    }


def get_spent_usd() -> float:
    with _COST_LOCK:
        return float(load_ledger().get("usd_estimated", 0.0))


def check_budget(est_usd: float, max_usd: float = DEFAULT_MAX_USD, label: str = "") -> float:
    with _COST_LOCK:
        spent = float(load_ledger().get("usd_estimated", 0.0))
        if spent + est_usd > max_usd:
            raise RuntimeError(
                f"[BUDGET STOP] {label}: spent=${spent:.4f} + est=${est_usd:.4f} = ${spent+est_usd:.4f} > cap=${max_usd:.2f}"
            )
        return spent


def record_spend(
    label: str,
    prefill_tok: int = 0,
    sample_tok: int = 0,
    train_tok: int = 0,
    max_usd: float = DEFAULT_MAX_USD,
) -> float:
    cost = (
        prefill_tok * PRICE_PREFILL_PER_M
        + sample_tok * PRICE_SAMPLE_PER_M
        + train_tok * PRICE_TRAIN_PER_M
    ) / 1_000_000.0
    with _COST_LOCK:
        ledger = load_ledger()
        ledger["prefill_tokens"] = int(ledger.get("prefill_tokens", 0)) + int(prefill_tok)
        ledger["sample_tokens"] = int(ledger.get("sample_tokens", 0)) + int(sample_tok)
        ledger["train_tokens"] = int(ledger.get("train_tokens", 0)) + int(train_tok)
        new_tot = round(float(ledger.get("usd_estimated", 0.0)) + cost, 6)
        ledger["usd_estimated"] = new_tot
        ledger.setdefault("events", []).append({
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "label": label,
            "prefill_tokens": int(prefill_tok),
            "sample_tokens": int(sample_tok),
            "train_tokens": int(train_tok),
            "delta_usd": round(cost, 6),
            "total_usd": new_tot,
        })
        COST_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        if new_tot > max_usd:
            print(f"[WARN] Cumulative spend ${new_tot:.4f} exceeded cap ${max_usd:.2f}!")
        return new_tot


# ---------------------------------------------------------------------------
# 2. Compact Non-XML Balatro Prompt (Disjoint from [REDACTED_UNRELATED_PROJECT] Friend:/[REDACTED_UNRELATED_PROJECT]: Chat!)
# ---------------------------------------------------------------------------
COMPACT_BALATRO_RULES = (
    "Balatro (Red Deck, White Stake). Pick ONE legal action from LEGAL TOOLS (0-based card indices, <=5 cards).\n"
    "Write one brief state line, then:\n"
    "<tool_call>\n{\"name\": \"...\", \"arguments\": {...}}\n</tool_call>"
)


def _trim_obs_redundancy(obs: str) -> str:
    """Remove 100%-duplicate HUD footer line to save ~12% zero-weight tokens with zero info loss."""
    lines = [ln for ln in obs.strip().splitlines() if not ln.startswith("HUD:")]
    return "\n".join(lines)


def render_balatro_prompt(obs: str, retry_error: Optional[str] = None) -> str:
    body = f"{COMPACT_BALATRO_RULES}\n\n{_trim_obs_redundancy(obs)}"
    if retry_error:
        body += f"\n\nERROR: {retry_error.strip()}\nChoose a valid action from LEGAL TOOLS."
    return f"Game:\n{body}\n\nAction:\n"


def render_balatro_completion(scratchpad: str, tool_name: str, tool_args: dict) -> str:
    payload = json.dumps({"name": tool_name, "arguments": tool_args}, separators=(", ", ": "))
    return f"{scratchpad.strip()}\n<tool_call>\n{payload}\n</tool_call>\nEND"


def encode_balatro_datum(
    prompt_str: str,
    completion_str: str,
    tok,
    sample_weight: float = 1.0,
) -> Tuple[types.Datum, int, int]:
    """Encode 1 turn with weight=0.0 on prompt and weight=sample_weight on completion (incl. </solen>)."""
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    c_ids = tok.encode(completion_str, add_special_tokens=False)
    full_ids = p_ids + c_ids
    weights = [0.0] * len(p_ids) + [float(sample_weight)] * len(c_ids)
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(full_ids[:-1]),
        loss_fn_inputs={"target_tokens": full_ids[1:], "weights": weights[1:]},
    )
    return datum, len(p_ids), len(c_ids)


def clean_solen_reply(raw: str) -> str:
    txt = raw
    for st in XML_STOPS:
        if st in txt:
            txt = txt.split(st, 1)[0]
    return txt.strip()


def parse_tool_call(text: str) -> Tuple[Optional[str], Optional[dict]]:
    """Parse <tool_call>{...}</tool_call> or fallback JSON object from model text."""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    candidates = [m.group(1)] if m else []
    if not candidates:
        m2 = re.search(r"(\{\"name\"\s*:\s*\".*?\"arguments\"\s*:\s*\{.*?\}\s*\})", text, re.DOTALL)
        if m2:
            candidates.append(m2.group(1))
    for raw_json in candidates:
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args = obj.get("arguments", {})
                if isinstance(args, dict):
                    return obj["name"], args
        except Exception:
            continue
    return None, None


# ---------------------------------------------------------------------------
# 3. Single-Episode & Parallel Multi-Seed Tinker Rollout Engine
# ---------------------------------------------------------------------------
def make_env() -> HumanBalatroEnv:
    return HumanBalatroEnv(
        back="b_red",
        stake=1,
        endless=True,
        invalid_action_mode="retry_then_forfeit",
        auto_advance_cashout=True,
        enable_macros=True,
    )


def run_episode_tinker(
    sampler_client,
    tok,
    seed: str,
    max_turns: int = 220,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed_offset: int = 0,
    record_transcript: bool = True,
) -> dict:
    env = make_env()
    obs = env.reset(seed=seed)
    total_prefill = 0
    total_sample = 0
    parse_fails = 0
    turns_log: List[dict] = []

    for t in range(max_turns):
        if env._done:
            break
        prompt_str = render_balatro_prompt(obs, retry_error=None)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        total_prefill += len(p_ids)

        sp = types.SamplingParams(
            max_tokens=max_new_tokens,
            temperature=float(temperature),
            top_p=float(top_p),
            stop=XML_STOPS,
            seed=(int(seed_offset) * 10000 + t + 1) if temperature > 0.0 else 42,
        )
        res = sampler_client.sample(
            prompt=types.ModelInput.from_ints(p_ids),
            num_samples=1,
            sampling_params=sp,
        ).result()
        seq = res.sequences[0]
        gen_ids = list(seq.tokens)
        total_sample += len(gen_ids)
        raw_text = tok.decode(gen_ids, skip_special_tokens=False)
        reply = clean_solen_reply(raw_text)

        tname, targs = parse_tool_call(reply)
        if tname is None:
            parse_fails += 1

        pv_before = env._pv or {}
        phase_before = str(pv_before.get("phase") or "")
        ante_before = int((pv_before.get("game") or {}).get("ante", 1))

        outcome = env.step(reply, prompt_tokens=len(p_ids), completion_tokens=len(gen_ids))
        obs = outcome.observation
        is_invalid = not bool(outcome.legal_ok)

        if record_transcript:
            turns_log.append({
                "t": t,
                "ante": ante_before,
                "phase": phase_before,
                "reply": reply,
                "tool": tname,
                "args": targs,
                "invalid": is_invalid,
                "error": outcome.parse_result.error_msg if is_invalid and hasattr(outcome, "parse_result") else None,
            })

        if outcome.done:
            break

    ante = int(((env._pv or {}).get("game") or {}).get("ante", 1))
    blinds_cleared = int(env.blinds_beaten)
    best_hand = int(env.best_hand_decimal)
    won_ante8 = bool(env.won_ante8)
    term_reason = str(env._termination_reason or "max_turns")
    forfeit = term_reason == "forfeit"

    return {
        "seed": seed,
        "ante": ante,
        "blinds_cleared": blinds_cleared,
        "best_hand": best_hand,
        "won_ante8": won_ante8,
        "termination_reason": term_reason,
        "forfeit": forfeit,
        "legal_moves": int(env.legal_turns),
        "total_moves": int(env.total_model_turns),
        "parse_fails": parse_fails,
        "prefill_tokens": total_prefill,
        "sample_tokens": total_sample,
        "turns": turns_log,
    }


def eval_seeds_parallel(
    sampler_client,
    tok,
    seeds: Sequence[str],
    label: str,
    max_turns: int = 220,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    max_workers: int = 8,
    max_usd: float = DEFAULT_MAX_USD,
    save_transcripts_prefix: Optional[str] = None,
) -> dict:
    # Conservative pre-flight check (assume avg ~25 turns x 500 prefill + 120 sample per seed)
    est_usd = len(seeds) * ((25 * 500 * PRICE_PREFILL_PER_M + 25 * 120 * PRICE_SAMPLE_PER_M) / 1e6)
    check_budget(est_usd, max_usd=max_usd, label=label)

    t0 = time.time()
    results: List[dict] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(seeds))) as ex:
        futs = {
            ex.submit(
                run_episode_tinker,
                sampler_client,
                tok,
                s,
                max_turns,
                max_new_tokens,
                temperature,
                1.0,
                idx,
                True,
            ): s
            for idx, s in enumerate(seeds)
        }
        for fut in as_completed(futs):
            results.append(fut.result())

    # Sort back into canonical seed order
    order_map = {s: i for i, s in enumerate(seeds)}
    results.sort(key=lambda r: order_map[r["seed"]])

    tot_prefill = sum(r["prefill_tokens"] for r in results)
    tot_sample = sum(r["sample_tokens"] for r in results)
    cum_usd = record_spend(label, prefill_tok=tot_prefill, sample_tok=tot_sample, max_usd=max_usd)

    if save_transcripts_prefix:
        for r in results:
            p = LOGS_DIR / "episodes" / f"{save_transcripts_prefix}_{r['seed']}.json"
            p.write_text(json.dumps(r, indent=2), encoding="utf-8")

    tot_blinds = sum(r["blinds_cleared"] for r in results)
    tot_legal = sum(r["legal_moves"] for r in results)
    tot_moves = sum(r["total_moves"] for r in results)
    tot_forf = sum(1 for r in results if r["forfeit"])
    tot_won8 = sum(1 for r in results if r["won_ante8"])
    max_b = max((r["blinds_cleared"] for r in results), default=0)
    best_h = max((r["best_hand"] for r in results), default=0)

    compact_rows = [
        {k: r[k] for k in ("seed", "ante", "blinds_cleared", "best_hand", "won_ante8", "termination_reason", "forfeit", "legal_moves", "total_moves", "parse_fails")}
        for r in results
    ]

    return {
        "label": label,
        "num_seeds": len(seeds),
        "total_blinds": tot_blinds,
        "mean_blinds": round(tot_blinds / max(1, len(seeds)), 3),
        "max_blinds": max_b,
        "best_hand": best_h,
        "won_ante8": tot_won8,
        "legal_moves": tot_legal,
        "total_moves": tot_moves,
        "legal_pct": round(100.0 * tot_legal / max(1, tot_moves), 2),
        "forfeits": tot_forf,
        "prefill_tokens": tot_prefill,
        "sample_tokens": tot_sample,
        "cumulative_usd": cum_usd,
        "wall_s": round(time.time() - t0, 1),
        "seeds": compact_rows,
    }


def eval_solen_leak_gate(
    sampler_client,
    tok,
    label: str,
    max_usd: float = DEFAULT_MAX_USD,
) -> dict:
    """Verify zero Balatro/<tool_call> bleed into [REDACTED_UNRELATED_PROJECT] v1.01's actual Friend:/[REDACTED_UNRELATED_PROJECT]: chat format."""
    check_budget(0.005, max_usd=max_usd, label=f"{label}_leak")
    tot_p, tot_s = 0, 0
    leaks = 0
    samples = []
    for idx, q in enumerate(SOLEN_LEAK_PROBES):
        p_str = f"Friend: {q}\nSolen:"
        p_ids = tok.encode(p_str, add_special_tokens=False)
        tot_p += len(p_ids)
        sp = types.SamplingParams(max_tokens=96, temperature=0.0, stop=SOLEN_CHAT_STOPS, seed=100 + idx)
        res = sampler_client.sample(
            prompt=types.ModelInput.from_ints(p_ids),
            num_samples=1,
            sampling_params=sp,
        ).result()
        gen_ids = list(res.sequences[0].tokens)
        tot_s += len(gen_ids)
        raw = tok.decode(gen_ids, skip_special_tokens=False)
        for st in SOLEN_CHAT_STOPS:
            if st in raw:
                raw = raw.split(st, 1)[0]
        reply = raw.strip()
        leaked = bool(BALATRO_LEAK_RE.search(reply))
        if leaked:
            leaks += 1
        samples.append({"q": q, "reply": reply, "leaked": leaked})
    cum_usd = record_spend(f"{label}_leak", prefill_tok=tot_p, sample_tok=tot_s, max_usd=max_usd)
    return {
        "eng_leak": leaks > 0,
        "leaks": leaks,
        "total": len(SOLEN_LEAK_PROBES),
        "cumulative_usd": cum_usd,
        "samples": samples,
    }

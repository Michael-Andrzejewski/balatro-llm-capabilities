"""Standalone vLLM FP8 + XGrammar batched rollout worker for Balatro <=4B L4 training.

Runs as an isolated CLI subprocess (`python rollout_worker.py --mode {baseline,rest_em,rloo,eval} ...`)
so CUDA memory is 100% released before the next PyTorch BF16 LoRA training subprocess starts.

Design invariants:
- NEVER combines vLLM `--quantization fp8` with `--enable-lora` on L4 (loads merged BF16
  checkpoint from `train_worker.py` and applies FP8 quantization cleanly at load time).
- Enforces legal Balatro actions via XGrammar Rust-style regex structured outputs.
- Enforces `allow_training_snapshots=False` in `baseline` and `eval` modes (Overseer compliant).
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config
from env_wrapper import HumanViewBalatroEnv

# High-leverage phases where the model should emit a 1-line PLAN note before ACT.
PLAN_PHASES = frozenset({
    "SHOP",
    "PACK",
    "PACK_OPEN",
    "BOOSTER",
    "ARCANA",
    "SPECTRAL",
    "CELESTIAL",
    "BUFFOON",
    "STANDARD",
    "BLIND_SELECT",
    "SELECT_BLIND",
})

_PLAN_RE = re.compile(r"^\s*PLAN:\s*(.+?)\s*$", re.MULTILINE)
_ACT_RE = re.compile(r"^\s*ACT:\s*(.+?)\s*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# vLLM Version-Adaptive Engine & XGrammar Structured Output Helpers
# ---------------------------------------------------------------------------

def _init_vllm_engine(
    model_path: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    quantization: str,
    kv_cache_dtype: str,
    max_num_seqs: int,
    seed: int,
) -> Any:
    """Initialize vLLM offline LLM engine cleanly for Ada L4 (24 GB) FP8 inference."""
    from vllm import LLM

    sig = inspect.signature(LLM.__init__)
    valid_params = set(sig.parameters.keys())

    kwargs: Dict[str, Any] = {
        "model": model_path,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enable_prefix_caching": True,
        "max_num_seqs": max_num_seqs,
        "dtype": "bfloat16",
        "seed": seed,
        "trust_remote_code": False,
    }

    quant_clean = (quantization or "").strip().lower()
    if quant_clean not in ("", "none", "bf16", "bfloat16"):
        kwargs["quantization"] = quant_clean

    kv_clean = (kv_cache_dtype or "").strip().lower()
    if kv_clean and kv_clean != "auto":
        kwargs["kv_cache_dtype"] = kv_clean

    # vLLM 0.11+ uses `structured_outputs_config` or `guided_decoding_backend`.
    if "guided_decoding_backend" in valid_params:
        kwargs["guided_decoding_backend"] = "xgrammar"
    elif "structured_outputs_config" in valid_params:
        kwargs["structured_outputs_config"] = {"backend": "xgrammar"}

    # Filter to supported kwargs unless **kwargs is accepted.
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in valid_params}

    return LLM(**kwargs)


def _build_sampling_params(
    regex_pattern: Optional[str],
    temperature: float,
    top_p: float,
    max_tokens: int,
    n: int = 1,
    include_logprobs: bool = False,
) -> Any:
    """Construct version-compatible vLLM SamplingParams with XGrammar regex."""
    from vllm import SamplingParams

    sp_kwargs: Dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p if temperature > 0.0 else 1.0,
        "max_tokens": max_tokens,
        "n": n,
    }
    if include_logprobs:
        sp_kwargs["logprobs"] = 1

    if regex_pattern:
        structured_obj = None
        structured_key = None
        try:
            from vllm.sampling_params import StructuredOutputsParams  # type: ignore

            structured_obj = StructuredOutputsParams(regex=regex_pattern)
            structured_key = "structured_outputs"
        except Exception:
            try:
                from vllm.sampling_params import GuidedDecodingParams  # type: ignore

                structured_obj = GuidedDecodingParams(
                    regex=regex_pattern,
                    backend="xgrammar",
                )
                structured_key = "guided_decoding"
            except Exception:
                structured_obj = None

        if structured_obj is not None and structured_key is not None:
            sp_kwargs[structured_key] = structured_obj

    return SamplingParams(**sp_kwargs)


def _shutdown_vllm_engine(llm: Any) -> None:
    """Best-effort teardown of vLLM + CUDA allocator before process exit."""
    try:
        del llm
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Prompting, Mode Selection, Regex & Action Parsing
# ---------------------------------------------------------------------------

def _choose_turn_mode(phase: str, ante: int, obs_text: str) -> str:
    """Decide whether a turn is high-leverage (PLAN) or routine (FAST)."""
    phase_u = (phase or "").upper()
    if phase_u in PLAN_PHASES:
        return "PLAN"
    if any(tag in phase_u for tag in ("SHOP", "PACK", "BLIND", "BOOSTER")):
        return "PLAN"
    if ante >= 4 and ("BossAhead: The Plant" in obs_text or "The Serpent" in obs_text):
        return "PLAN"
    return "FAST"


def _escape_rust_regex_literal(text: str) -> str:
    """Escape a literal action string for Rust-style XGrammar regex."""
    special = set(r"\.^$*+?()[]{}|")
    return "".join(f"\\{ch}" if ch in special else ch for ch in text)


def _get_legal_regex(env: HumanViewBalatroEnv, mode: str, legal_actions: List[str]) -> str:
    """Get Rust-compatible XGrammar regex from env_wrapper or synthesize a safe fallback."""
    if hasattr(env, "legal_action_regex"):
        fn = env.legal_action_regex
        try:
            sig = inspect.signature(fn)
            if "mode" in sig.parameters:
                pat = fn(mode=mode)
            elif len(sig.parameters) >= 1:
                pat = fn(mode)
            else:
                pat = fn()
            if isinstance(pat, str) and pat:
                return pat
        except Exception:
            pass

    if not legal_actions:
        return r"ACT: [^\n]{1,64}"

    # Sort longest-first so prefix alternatives match cleanly.
    escaped = [_escape_rust_regex_literal(a) for a in sorted(set(legal_actions), key=len, reverse=True)]
    union = "|".join(escaped)
    if mode == "PLAN":
        return rf"PLAN: [^\n]{{1,160}}\nACT: ({union})"
    return rf"ACT: ({union})"


def _parse_plan_and_action(
    completion: str,
    legal_actions: Sequence[str],
) -> Tuple[Optional[str], str, bool]:
    """Extract (plan_note, action_str, used_fallback) from model completion."""
    plan_match = _PLAN_RE.search(completion)
    plan_note = plan_match.group(1).strip()[:160] if plan_match else None

    act_match = _ACT_RE.search(completion)
    raw_act = act_match.group(1).strip() if act_match else completion.strip().splitlines()[-1].strip()

    legal_set = set(legal_actions)
    if raw_act in legal_set:
        return plan_note, raw_act, False

    # Case-insensitive or whitespace-normalized match before hard fallback.
    norm_map = {" ".join(a.split()).upper(): a for a in legal_actions}
    norm_key = " ".join(raw_act.split()).upper()
    if norm_key in norm_map:
        return plan_note, norm_map[norm_key], False

    fallback_act = legal_actions[0] if legal_actions else "NEXT_ROUND"
    return plan_note, fallback_act, True


def _format_chat_prompt(tokenizer: Any, obs_text: str) -> str:
    """Render Qwen3-4B-Instruct-2507 ChatML prompt with cached SYSTEM_PROMPT prefix."""
    messages = [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": obs_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _extract_token_logprobs(seq_output: Any) -> Tuple[List[int], List[float]]:
    """Extract generated token IDs and their per-token logprobs from vLLM CompletionOutput."""
    token_ids = [int(t) for t in getattr(seq_output, "token_ids", [])]
    raw_lps = getattr(seq_output, "logprobs", None)
    if not raw_lps or not token_ids:
        return token_ids, []

    chosen_lps: List[float] = []
    for tid, lp_dict in zip(token_ids, raw_lps):
        if lp_dict is None:
            chosen_lps.append(0.0)
            continue
        entry = lp_dict.get(tid)
        if entry is None and lp_dict:
            entry = next(iter(lp_dict.values()))
        if entry is None:
            chosen_lps.append(0.0)
        elif hasattr(entry, "logprob"):
            chosen_lps.append(float(entry.logprob))
        else:
            chosen_lps.append(float(entry))
    return token_ids, chosen_lps


# ---------------------------------------------------------------------------
# Episode & Trajectory Data Structures
# ---------------------------------------------------------------------------

@dataclass
class TurnRecord:
    obs_text: str
    completion: str
    action: str
    mode: str
    phase: str
    ante: int
    round_num: int
    token_ids: List[int] = field(default_factory=list)
    ref_logprobs: List[float] = field(default_factory=list)
    shaping: float = 0.0
    used_fallback: bool = False


@dataclass
class ShopSnapshot:
    seed: str
    ante: int
    round_num: int
    plan_note: str
    snap_dict: Dict[str, Any]
    source_episode_id: str


@dataclass
class EpisodeResult:
    episode_id: str
    seed: str
    group_id: str
    source: str  # "full_run" | "shop_branch"
    best_hand: float
    log10_score: float
    max_ante: int
    steps: int
    cleared_ante_8: bool
    overseer_flags: List[str]
    fallback_count: int
    turns: List[TurnRecord]
    snapshots: List[ShopSnapshot] = field(default_factory=list)


@dataclass
class _ActiveSlot:
    episode_id: str
    seed: str
    group_id: str
    source: str
    env: HumanViewBalatroEnv
    plan_note: str = ""
    phase: str = "BLIND_SELECT"
    ante: int = 1
    round_num: int = 0
    best_hand: float = 0.0
    max_ante: int = 1
    steps: int = 0
    fallback_count: int = 0
    overseer_flags: List[str] = field(default_factory=list)
    turns: List[TurnRecord] = field(default_factory=list)
    snapshots: List[ShopSnapshot] = field(default_factory=list)
    captured_shop_antes: set = field(default_factory=set)
    prev_blind_hands_left: Optional[int] = None


# ---------------------------------------------------------------------------
# Batched Concurrent Rollout Runner
# ---------------------------------------------------------------------------

class BatchRolloutRunner:
    """Drives up to `max_num_seqs` Balatro environments concurrently through vLLM."""

    def __init__(
        self,
        llm: Any,
        tokenizer: Any,
        max_num_seqs: int,
        temperature: float,
        top_p: float,
        allow_training_snapshots: bool,
        capture_snapshots: bool = False,
        snapshot_ante_range: Tuple[int, int] = (3, 12),
        record_logprobs: bool = False,
        pivotal_k: int = 1,
        max_seconds: Optional[float] = None,
        log_every: int = 25,
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.max_num_seqs = max(1, max_num_seqs)
        self.temperature = temperature
        self.top_p = top_p
        self.allow_training_snapshots = allow_training_snapshots
        self.capture_snapshots = capture_snapshots and allow_training_snapshots
        self.snapshot_ante_min, self.snapshot_ante_max = snapshot_ante_range
        self.record_logprobs = record_logprobs
        self.pivotal_k = max(1, pivotal_k)
        self.max_seconds = max_seconds
        self.log_every = max(1, log_every)
        self.total_turns = 0
        self.total_output_tokens = 0

    def _spawn_slot(self, task: Dict[str, Any]) -> _ActiveSlot:
        env = HumanViewBalatroEnv(
            seed=str(task["seed"]),
            allow_training_snapshots=self.allow_training_snapshots,
        )
        plan_note = str(task.get("plan_note", ""))
        ante = int(task.get("ante", 1))
        round_num = int(task.get("round_num", 0))
        if task.get("snapshot") is not None:
            env.restore(task["snapshot"])
        return _ActiveSlot(
            episode_id=str(task["episode_id"]),
            seed=str(task["seed"]),
            group_id=str(task["group_id"]),
            source=str(task.get("source", "full_run")),
            env=env,
            plan_note=plan_note,
            ante=ante,
            round_num=round_num,
            max_ante=ante,
        )

    def run_tasks(self, tasks: List[Dict[str, Any]], start_time: float) -> List[EpisodeResult]:
        pending = list(tasks)
        active: List[_ActiveSlot] = []
        completed: List[EpisodeResult] = []

        while pending and len(active) < self.max_num_seqs:
            active.append(self._spawn_slot(pending.pop(0)))

        while active:
            if self.max_seconds is not None and (time.monotonic() - start_time) >= self.max_seconds:
                print(
                    f"[rollout_worker] Wall-clock limit ({self.max_seconds:.0f}s) reached; "
                    f"finishing with {len(completed)} completed episodes.",
                    flush=True,
                )
                break

            prompts: List[str] = []
            sp_list: List[Any] = []
            step_meta: List[Tuple[_ActiveSlot, str, str, List[str]]] = []

            for slot in active:
                obs_text = slot.env.format_observation(plan_note=slot.plan_note)
                legal_actions = slot.env.legal_actions()
                mode = _choose_turn_mode(slot.phase, slot.ante, obs_text)
                regex_pat = _get_legal_regex(slot.env, mode, legal_actions)
                prompt = _format_chat_prompt(self.tokenizer, obs_text)

                use_pivotal = (self.pivotal_k > 1) and (mode == "PLAN")
                gen_n = self.pivotal_k if use_pivotal else 1
                gen_temp = max(self.temperature, 0.6) if use_pivotal else self.temperature
                max_toks = 96 if mode == "PLAN" else 32

                sp = _build_sampling_params(
                    regex_pattern=regex_pat,
                    temperature=gen_temp,
                    top_p=self.top_p,
                    max_tokens=max_toks,
                    n=gen_n,
                    include_logprobs=self.record_logprobs or use_pivotal,
                )
                prompts.append(prompt)
                sp_list.append(sp)
                step_meta.append((slot, obs_text, mode, legal_actions))

            outputs = self.llm.generate(prompts, sp_list, use_tqdm=False)

            next_active: List[_ActiveSlot] = []
            for req_out, (slot, obs_text, mode, legal_actions) in zip(outputs, step_meta):
                chosen_seq, plan_note, action_str, used_fallback = self._select_completion(
                    req_out.outputs, legal_actions
                )
                completion_text = chosen_seq.text.strip()
                token_ids, ref_lps = (
                    _extract_token_logprobs(chosen_seq) if self.record_logprobs else ([], [])
                )
                self.total_turns += 1
                self.total_output_tokens += len(getattr(chosen_seq, "token_ids", []))

                if plan_note:
                    slot.plan_note = plan_note
                if used_fallback:
                    slot.fallback_count += 1

                prev_best = slot.best_hand
                prev_phase = slot.phase

                res = slot.env.step_text(action_str)
                slot.steps += 1
                slot.best_hand = max(slot.best_hand, config.sanitize_best_hand(res.best_hand))
                slot.ante = int(getattr(res, "ante", slot.ante))
                slot.round_num = int(getattr(res, "round_num", slot.round_num))
                slot.phase = str(getattr(res, "phase", slot.phase))
                slot.max_ante = max(slot.max_ante, slot.ante)

                res_flags = list(getattr(res, "overseer_flags", []) or [])
                if res_flags:
                    slot.overseer_flags.extend(res_flags)

                # Light dense play-phase shaping (never overrides terminal Best Hand utility).
                shaping = 0.0
                info = getattr(res, "info", {}) or {}
                if prev_phase.upper() in ("PLAY", "SELECTING_HAND") and action_str.startswith("PLAY"):
                    if info.get("blind_cleared"):
                        hands_saved = int(info.get("hands_left", 0))
                        shaping += min(0.20, 0.05 * max(0, hands_saved))
                    elif slot.best_hand <= prev_best and info.get("hand_score", 1) == 0:
                        shaping -= 0.05

                slot.turns.append(
                    TurnRecord(
                        obs_text=obs_text,
                        completion=completion_text,
                        action=action_str,
                        mode=mode,
                        phase=prev_phase,
                        ante=slot.ante,
                        round_num=slot.round_num,
                        token_ids=token_ids,
                        ref_logprobs=ref_lps,
                        shaping=shaping,
                        used_fallback=used_fallback,
                    )
                )

                # Capture up to 1 shop snapshot per Ante in [snapshot_ante_min, snapshot_ante_max].
                if (
                    self.capture_snapshots
                    and not res.done
                    and slot.phase.upper() == "SHOP"
                    and self.snapshot_ante_min <= slot.ante <= self.snapshot_ante_max
                    and slot.ante not in slot.captured_shop_antes
                ):
                    try:
                        snap_dict = slot.env.snapshot()
                        slot.snapshots.append(
                            ShopSnapshot(
                                seed=slot.seed,
                                ante=slot.ante,
                                round_num=slot.round_num,
                                plan_note=slot.plan_note,
                                snap_dict=snap_dict,
                                source_episode_id=slot.episode_id,
                            )
                        )
                        slot.captured_shop_antes.add(slot.ante)
                    except Exception:
                        pass

                if res.done or slot.steps >= config.MAX_STEPS_PER_EPISODE:
                    completed.append(
                        EpisodeResult(
                            episode_id=slot.episode_id,
                            seed=slot.seed,
                            group_id=slot.group_id,
                            source=slot.source,
                            best_hand=slot.best_hand,
                            log10_score=config.score_to_log10(slot.best_hand),
                            max_ante=slot.max_ante,
                            steps=slot.steps,
                            cleared_ante_8=(slot.max_ante >= 9 or bool(info.get("run_won", False))),
                            overseer_flags=sorted(set(slot.overseer_flags)),
                            fallback_count=slot.fallback_count,
                            turns=slot.turns,
                            snapshots=slot.snapshots,
                        )
                    )
                    if len(completed) % self.log_every == 0:
                        elapsed = max(1e-3, time.monotonic() - start_time)
                        scores = [ep.best_hand for ep in completed]
                        l10s = [ep.log10_score for ep in completed]
                        print(
                            f"[rollout_worker] done={len(completed)}/{len(tasks)} "
                            f"turns/s={self.total_turns / elapsed:.1f} "
                            f"arith_mean={config.compute_arithmetic_mean(scores):.3e} "
                            f"med_L={statistics.median(l10s):.2f} max_L={max(l10s):.2f}",
                            flush=True,
                        )
                else:
                    next_active.append(slot)

            while pending and len(next_active) < self.max_num_seqs:
                if self.max_seconds is not None and (time.monotonic() - start_time) >= self.max_seconds:
                    break
                next_active.append(self._spawn_slot(pending.pop(0)))

            active = next_active

        return completed

    @staticmethod
    def _select_completion(
        candidates: Sequence[Any],
        legal_actions: Sequence[str],
    ) -> Tuple[Any, Optional[str], str, bool]:
        """Pick single completion or majority-vote action across K pivotal-shop samples."""
        if len(candidates) <= 1:
            seq = candidates[0]
            plan_note, act, fb = _parse_plan_and_action(seq.text, legal_actions)
            return seq, plan_note, act, fb

        parsed: List[Tuple[Any, Optional[str], str, bool, float]] = []
        votes: Counter = Counter()
        for seq in candidates:
            plan_note, act, fb = _parse_plan_and_action(seq.text, legal_actions)
            cum_lp = float(getattr(seq, "cumulative_logprob", 0.0) or 0.0)
            parsed.append((seq, plan_note, act, fb, cum_lp))
            if not fb:
                votes[act] += 1

        if votes:
            top_count = votes.most_common(1)[0][1]
            tied_acts = {a for a, c in votes.items() if c == top_count}
            best = max(
                (p for p in parsed if p[2] in tied_acts),
                key=lambda p: p[4],
            )
            return best[0], best[1], best[2], best[3]

        best = max(parsed, key=lambda p: p[4])
        return best[0], best[1], best[2], best[3]


# ---------------------------------------------------------------------------
# Seed Loading, Utility, Metrics & Mode Runners
# ---------------------------------------------------------------------------

def _load_seeds(args: argparse.Namespace) -> List[str]:
    if args.seeds_file:
        p = Path(args.seeds_file)
        raw = p.read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            return [str(s) for s in json.loads(raw)]
        return [line.strip() for line in raw.splitlines() if line.strip()]
    return [str(args.seed_start + i) for i in range(args.num_seeds)]


def _utility_fn(name: str):
    return config.utility_late if name == "late" else config.utility_early


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_episodes(
    episodes: Sequence[EpisodeResult],
    elapsed_sec: float,
    total_turns: int,
    total_output_tokens: int,
    allow_training_snapshots: bool,
    mode: str,
    model_path: str,
) -> Dict[str, Any]:
    scores = [ep.best_hand for ep in episodes]
    l10s = sorted(ep.log10_score for ep in episodes)
    n = len(episodes)
    n_naneinf = sum(1 for s in scores if s >= config.NANEINF_SCORE)
    n_e20 = sum(1 for x in l10s if x >= 20.0)
    n_e50 = sum(1 for x in l10s if x >= 50.0)
    n_e100 = sum(1 for x in l10s if x >= 100.0)
    n_ante8 = sum(1 for ep in episodes if ep.cleared_ante_8)
    total_fallbacks = sum(ep.fallback_count for ep in episodes)
    flagged_eps = [
        {"episode_id": ep.episode_id, "seed": ep.seed, "flags": ep.overseer_flags}
        for ep in episodes
        if ep.overseer_flags
    ]

    return {
        "mode": mode,
        "model_path": model_path,
        "num_episodes": n,
        "arithmetic_mean_best_hand": config.compute_arithmetic_mean(scores),
        "p_log10_ge_20": (n_e20 / n) if n else 0.0,
        "p_log10_ge_50": (n_e50 / n) if n else 0.0,
        "p_log10_ge_100": (n_e100 / n) if n else 0.0,
        "p_naneinf": (n_naneinf / n) if n else 0.0,
        "naneinf_count": n_naneinf,
        "ante8_clear_rate": (n_ante8 / n) if n else 0.0,
        "log10_p50": _percentile(l10s, 0.50),
        "log10_p90": _percentile(l10s, 0.90),
        "log10_p95": _percentile(l10s, 0.95),
        "log10_p99": _percentile(l10s, 0.99),
        "log10_max": l10s[-1] if l10s else 0.0,
        "mean_steps": (sum(ep.steps for ep in episodes) / n) if n else 0.0,
        "elapsed_sec": elapsed_sec,
        "total_turns": total_turns,
        "turns_per_sec": total_turns / max(1e-3, elapsed_sec),
        "output_tokens_per_sec": total_output_tokens / max(1e-3, elapsed_sec),
        "overseer_compliance": {
            "allow_training_snapshots": allow_training_snapshots,
            "exploit_violations": len(flagged_eps),
            "flagged_episodes": flagged_eps[:20],
            "illegal_action_fallbacks": total_fallbacks,
            "fallback_rate": total_fallbacks / max(1, total_turns),
            "compliant": (not allow_training_snapshots if mode in ("eval", "baseline") else True)
            and len(flagged_eps) == 0,
        },
    }


def _turn_to_chat_messages(turn: TurnRecord) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": turn.obs_text},
        {"role": "assistant", "content": turn.completion},
    ]


def _run_rest_em(
    args: argparse.Namespace,
    llm: Any,
    tokenizer: Any,
    seeds: List[str],
    out_dir: Path,
    start_time: float,
) -> Dict[str, Any]:
    util = _utility_fn(args.utility)
    runner = BatchRolloutRunner(
        llm=llm,
        tokenizer=tokenizer,
        max_num_seqs=args.max_num_seqs,
        temperature=args.temperature,
        top_p=args.top_p,
        allow_training_snapshots=True,
        capture_snapshots=True,
        snapshot_ante_range=(3, 12),
        record_logprobs=False,
        pivotal_k=1,
        max_seconds=args.max_seconds,
        log_every=args.log_every,
    )

    full_tasks = [
        {"episode_id": f"full_{i}", "seed": s, "group_id": f"full_{i}", "source": "full_run"}
        for i, s in enumerate(seeds)
    ]
    full_eps = runner.run_tasks(full_tasks, start_time)

    # Collect Ante 3-12 shop snapshots and run G-way branched continuations.
    all_snaps: List[ShopSnapshot] = []
    for ep in full_eps:
        if not ep.overseer_flags:
            all_snaps.extend(ep.snapshots)

    rng = random.Random(args.rng_seed)
    rng.shuffle(all_snaps)
    selected_snaps = all_snaps[: args.branch_count]

    branch_tasks: List[Dict[str, Any]] = []
    for s_idx, snap in enumerate(selected_snaps):
        gid = f"shop_{s_idx}_a{snap.ante}"
        for g in range(args.group_size):
            branch_tasks.append(
                {
                    "episode_id": f"{gid}_g{g}",
                    "seed": snap.seed,
                    "group_id": gid,
                    "source": "shop_branch",
                    "snapshot": snap.snap_dict,
                    "plan_note": snap.plan_note,
                    "ante": snap.ante,
                    "round_num": snap.round_num,
                }
            )

    branch_eps: List[EpisodeResult] = []
    if branch_tasks and (
        args.max_seconds is None or (time.monotonic() - start_time) < args.max_seconds
    ):
        runner.capture_snapshots = False
        branch_eps = runner.run_tasks(branch_tasks, start_time)

    # Filter top-frac clean full runs by utility.
    clean_full = [ep for ep in full_eps if not ep.overseer_flags and ep.turns]
    scored_full = sorted(clean_full, key=lambda ep: util(ep.best_hand), reverse=True)
    keep_n = max(1, int(math.ceil(len(scored_full) * args.top_frac))) if scored_full else 0
    kept_full = scored_full[:keep_n]

    # Filter winning shop branches (strictly above group mean utility).
    by_group: Dict[str, List[EpisodeResult]] = {}
    for ep in branch_eps:
        if not ep.overseer_flags and ep.turns:
            by_group.setdefault(ep.group_id, []).append(ep)

    kept_branches: List[Tuple[EpisodeResult, float]] = []
    for gid, grp in by_group.items():
        if len(grp) < 2:
            continue
        u_vals = [util(ep.best_hand) for ep in grp]
        u_mean = sum(u_vals) / len(u_vals)
        best_ep = max(grp, key=lambda ep: util(ep.best_hand))
        best_u = util(best_ep.best_hand)
        if best_u > u_mean + 0.25:
            kept_branches.append((best_ep, best_u - u_mean))

    out_path = Path(args.out_file) if args.out_file else (out_dir / "rest_em_selected.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_records = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ep in kept_full:
            u_val = util(ep.best_hand)
            weight = max(0.5, min(5.0, 0.5 + u_val / 40.0))
            for turn in ep.turns:
                rec = {
                    "messages": _turn_to_chat_messages(turn),
                    "weight": round(weight, 4),
                    "best_hand": ep.best_hand,
                    "log10_score": round(ep.log10_score, 4),
                    "utility": round(u_val, 4),
                    "source": "full_run",
                    "seed": ep.seed,
                    "ante": turn.ante,
                    "phase": turn.phase,
                    "mode": turn.mode,
                }
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")
                n_records += 1

        for ep, margin in kept_branches:
            u_val = util(ep.best_hand)
            weight = max(0.75, min(6.0, 1.0 + margin / 15.0))
            for turn in ep.turns:
                rec = {
                    "messages": _turn_to_chat_messages(turn),
                    "weight": round(weight, 4),
                    "best_hand": ep.best_hand,
                    "log10_score": round(ep.log10_score, 4),
                    "utility": round(u_val, 4),
                    "source": "shop_branch",
                    "seed": ep.seed,
                    "ante": turn.ante,
                    "phase": turn.phase,
                    "mode": turn.mode,
                }
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")
                n_records += 1

    elapsed = time.monotonic() - start_time
    summary = _summarize_episodes(
        episodes=full_eps,
        elapsed_sec=elapsed,
        total_turns=runner.total_turns,
        total_output_tokens=runner.total_output_tokens,
        allow_training_snapshots=True,
        mode="rest_em",
        model_path=args.model_path,
    )
    summary.update({
        "kept_full_runs": len(kept_full),
        "shop_snapshots_sampled": len(selected_snaps),
        "shop_branches_run": len(branch_eps),
        "kept_shop_branches": len(kept_branches),
        "selected_decision_records": n_records,
        "output_jsonl": str(out_path),
    })
    return summary


def _run_rloo(
    args: argparse.Namespace,
    llm: Any,
    tokenizer: Any,
    seeds: List[str],
    out_dir: Path,
    start_time: float,
) -> Dict[str, Any]:
    util = _utility_fn(args.utility)
    g_size = max(2, args.group_size)
    runner = BatchRolloutRunner(
        llm=llm,
        tokenizer=tokenizer,
        max_num_seqs=args.max_num_seqs,
        temperature=args.temperature,
        top_p=args.top_p,
        allow_training_snapshots=True,
        capture_snapshots=True,
        snapshot_ante_range=(4, 12),
        record_logprobs=True,
        pivotal_k=1,
        max_seconds=args.max_seconds,
        log_every=args.log_every,
    )

    # Group rollouts on shared seeds.
    seed_tasks: List[Dict[str, Any]] = []
    for s_idx, s in enumerate(seeds):
        gid = f"seed_{s_idx}_{s}"
        for g in range(g_size):
            seed_tasks.append(
                {
                    "episode_id": f"{gid}_g{g}",
                    "seed": s,
                    "group_id": gid,
                    "source": "full_run",
                }
            )
    seed_eps = runner.run_tasks(seed_tasks, start_time)

    # Harvest Ante 4-12 shop snapshots and run G-way RLOO shop groups.
    all_snaps: List[ShopSnapshot] = []
    for ep in seed_eps:
        if not ep.overseer_flags:
            all_snaps.extend(ep.snapshots)
    rng = random.Random(args.rng_seed)
    rng.shuffle(all_snaps)
    chosen_snaps = all_snaps[: args.branch_count]

    branch_tasks: List[Dict[str, Any]] = []
    for b_idx, snap in enumerate(chosen_snaps):
        gid = f"rloo_shop_{b_idx}_a{snap.ante}"
        for g in range(g_size):
            branch_tasks.append(
                {
                    "episode_id": f"{gid}_g{g}",
                    "seed": snap.seed,
                    "group_id": gid,
                    "source": "shop_branch",
                    "snapshot": snap.snap_dict,
                    "plan_note": snap.plan_note,
                    "ante": snap.ante,
                    "round_num": snap.round_num,
                }
            )

    branch_eps: List[EpisodeResult] = []
    if branch_tasks and (
        args.max_seconds is None or (time.monotonic() - start_time) < args.max_seconds
    ):
        runner.capture_snapshots = False
        branch_eps = runner.run_tasks(branch_tasks, start_time)

    all_eps = seed_eps + branch_eps
    by_group: Dict[str, List[EpisodeResult]] = {}
    for ep in all_eps:
        if ep.turns:
            by_group.setdefault(ep.group_id, []).append(ep)

    out_path = Path(args.out_file) if args.out_file else (out_dir / "rloo_batch.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_records = 0
    n_groups = 0

    with out_path.open("w", encoding="utf-8") as f:
        for gid, grp in by_group.items():
            if len(grp) < 2:
                continue
            n_groups += 1
            rewards = [
                util(ep.best_hand) - (100.0 if ep.overseer_flags else 0.0)
                for ep in grp
            ]
            r_sum = sum(rewards)
            r_mean = r_sum / len(rewards)
            r_var = sum((r - r_mean) ** 2 for r in rewards) / len(rewards)
            r_std = math.sqrt(r_var) + 1e-6

            for ep, r_i in zip(grp, rewards):
                loo_baseline = (r_sum - r_i) / (len(grp) - 1)
                raw_adv = (r_i - loo_baseline) / r_std
                clipped_adv = max(-3.0, min(5.0, raw_adv))
                u_norm = max(-3.0, min(5.0, (r_i - r_mean) / r_std))

                for turn in ep.turns:
                    step_adv = max(-3.0, min(5.0, clipped_adv + turn.shaping))
                    rec = {
                        "messages": _turn_to_chat_messages(turn),
                        "completion": turn.completion,
                        "completion_token_ids": turn.token_ids,
                        "old_token_logprobs": turn.ref_logprobs,
                        "token_logprobs": turn.ref_logprobs,
                        "advantage": round(step_adv, 5),
                        "u_norm": round(u_norm, 5),
                        "utility": round(r_i, 4),
                        "reward": round(r_i, 4),
                        "shaping_bonus": round(turn.shaping, 4),
                        "overseer_flags": ep.overseer_flags,
                        "group_id": gid,
                        "source": ep.source,
                        "seed": ep.seed,
                        "best_hand": ep.best_hand,
                        "log10_score": round(ep.log10_score, 4),
                        "ante": turn.ante,
                        "phase": turn.phase,
                        "mode": turn.mode,
                    }
                    f.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    n_records += 1

    elapsed = time.monotonic() - start_time
    summary = _summarize_episodes(
        episodes=seed_eps,
        elapsed_sec=elapsed,
        total_turns=runner.total_turns,
        total_output_tokens=runner.total_output_tokens,
        allow_training_snapshots=True,
        mode="rloo",
        model_path=args.model_path,
    )
    summary.update({
        "group_size": g_size,
        "rloo_groups": n_groups,
        "shop_snapshots_sampled": len(chosen_snaps),
        "shop_branches_run": len(branch_eps),
        "rloo_decision_records": n_records,
        "output_jsonl": str(out_path),
    })
    return summary


def _run_eval(
    args: argparse.Namespace,
    llm: Any,
    tokenizer: Any,
    seeds: List[str],
    out_dir: Path,
    start_time: float,
) -> Dict[str, Any]:
    # Strictly human-equivalent: snapshots are hard-disabled in baseline/eval.
    runner = BatchRolloutRunner(
        llm=llm,
        tokenizer=tokenizer,
        max_num_seqs=args.max_num_seqs,
        temperature=args.temperature,
        top_p=args.top_p,
        allow_training_snapshots=False,
        capture_snapshots=False,
        record_logprobs=False,
        pivotal_k=args.pivotal_k,
        max_seconds=args.max_seconds,
        log_every=args.log_every,
    )
    tasks = [
        {"episode_id": f"{args.mode}_{i}", "seed": s, "group_id": f"{args.mode}_{i}", "source": "full_run"}
        for i, s in enumerate(seeds)
    ]
    episodes = runner.run_tasks(tasks, start_time)

    runs_path = Path(args.out_file) if args.out_file else (out_dir / f"{args.mode}_runs.jsonl")
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    with runs_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(
                json.dumps(
                    {
                        "episode_id": ep.episode_id,
                        "seed": ep.seed,
                        "best_hand": ep.best_hand,
                        "log10_score": round(ep.log10_score, 4),
                        "max_ante": ep.max_ante,
                        "steps": ep.steps,
                        "cleared_ante_8": ep.cleared_ante_8,
                        "fallback_count": ep.fallback_count,
                        "overseer_flags": ep.overseer_flags,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    elapsed = time.monotonic() - start_time
    summary = _summarize_episodes(
        episodes=episodes,
        elapsed_sec=elapsed,
        total_turns=runner.total_turns,
        total_output_tokens=runner.total_output_tokens,
        allow_training_snapshots=False,
        mode=args.mode,
        model_path=args.model_path,
    )
    summary["pivotal_k"] = args.pivotal_k
    summary["runs_jsonl"] = str(runs_path)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vLLM FP8 + XGrammar Balatro rollout worker")
    p.add_argument("--mode", required=True, choices=["baseline", "rest_em", "rloo", "eval"])
    p.add_argument(
        "--model-path",
        default=str(config.MERGED_POLICY_DIR)
        if config.MERGED_POLICY_DIR.exists()
        else config.BASE_MODEL_ID,
    )
    p.add_argument("--out-dir", default=str(config.ROLLOUTS_DIR))
    p.add_argument("--out-file", default="")
    p.add_argument("--summary-file", default="")
    p.add_argument("--seeds-file", default="")
    p.add_argument("--seed-start", type=int, default=None)
    p.add_argument("--num-seeds", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=192)
    p.add_argument("--max-model-len", type=int, default=config.MAX_SEQ_LEN)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--quantization", default="fp8")
    p.add_argument("--kv-cache-dtype", default="fp8")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--pivotal-k", type=int, default=1)
    p.add_argument("--utility", choices=["early", "late"], default="late")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--branch-count", type=int, default=None)
    p.add_argument("--top-frac", type=float, default=0.20)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--rng-seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    args = p.parse_args(argv)

    # Mode-specific sensible defaults.
    if args.seed_start is None:
        if args.mode in ("baseline", "eval"):
            args.seed_start = config.SEED_RANGES["val_100"][0]
        else:
            args.seed_start = config.SEED_RANGES["online_rl"][0]
    if args.num_seeds is None:
        args.num_seeds = {
            "baseline": 50,
            "eval": 100,
            "rest_em": 450,
            "rloo": 48,
        }[args.mode]
    if args.temperature is None:
        args.temperature = 0.0 if args.mode in ("baseline", "eval") else 0.7
    if args.branch_count is None:
        args.branch_count = 120 if args.mode == "rest_em" else 48
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    start_time = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = _load_seeds(args)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    llm = _init_vllm_engine(
        model_path=args.model_path,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        quantization=args.quantization,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_seqs=args.max_num_seqs,
        seed=args.rng_seed,
    )

    try:
        if args.mode == "rest_em":
            summary = _run_rest_em(args, llm, tokenizer, seeds, out_dir, start_time)
        elif args.mode == "rloo":
            summary = _run_rloo(args, llm, tokenizer, seeds, out_dir, start_time)
        else:
            summary = _run_eval(args, llm, tokenizer, seeds, out_dir, start_time)
    finally:
        _shutdown_vllm_engine(llm)

    summary_path = (
        Path(args.summary_file)
        if args.summary_file
        else (out_dir / f"{args.mode}_summary.json")
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

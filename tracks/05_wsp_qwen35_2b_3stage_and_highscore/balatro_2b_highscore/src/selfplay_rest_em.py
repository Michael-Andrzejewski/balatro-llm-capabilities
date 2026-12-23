"""Fast Batched Local GPU Self-Play & ReST-EM Rollout Engine for Qwen/Qwen3.5-2B Balatro.

Runs strictly through `HumanBalatroEnv` (`player_view(episode_key)` ONLY,
`Legality.VANILLA`, `retry_then_forfeit`, zero leaks/exploits) on disjoint
self-play seeds (`BHR*` by default, strictly quarantined from `BHS7/8/9`),
logs resumable turn-by-turn JSONL transcripts to `<out-dir>/transcripts/`,
verifies every rollout via `overseer_audit.audit_run(...)`, ranks rollouts by
tail-seeking arithmetic-mean episode score, and exports filtered top-K ReST-EM
turns (optionally mixed with anchor replay JSONL at `--replay-ratio 0.30`) to
`<out-dir>/rest_em_turns.jsonl` ready for `src/train_lora_local.py`.
"""

from __future__ import annotations

import os
import sys

# Configure CUDA allocator before any torch import
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128" if sys.platform == "win32" else "expandable_segments:True,max_split_size_mb:128",
)

import argparse
import datetime
import hashlib
import json
import platform
import random
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_builder import (
    decimal_log10,
    episode_to_sft_records,
    is_quarantined_seed,
    parse_episodes_from_jsonl,
    summarize_records,
    write_jsonl,
)
from src.eval_highscore import (
    InMemoryQwenRunner,
    PolicyRunner,
    load_qwen_model,
)
from src.human_balatro_env import (
    NANEINF_CAP,
    HumanBalatroEnv,
    build_system_prompt,
    get_jackdaw_version,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, compute_suite_metrics


# ---------------------------------------------------------------------------
# Seed Generation, Quarantine & Resumability Helpers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RolloutJob:
    seed: str
    stake: int
    rollout_idx: int
    transcript_path: Path


def build_selfplay_seeds(
    *,
    seed_prefix: str = "BHR",
    seed_start: int = 0,
    num_seeds: int = 32,
    explicit_seeds: Sequence[str] | None = None,
    allow_eval_seeds: bool = False,
) -> list[str]:
    """Build disjoint self-play seeds and strictly enforce `BHS7/8/9` quarantine."""
    if explicit_seeds:
        seeds = [str(s).strip() for s in explicit_seeds if str(s).strip()]
    else:
        seeds = [f"{seed_prefix}{int(seed_start) + i:05d}" for i in range(int(num_seeds))]

    if not seeds:
        raise ValueError("Self-play seed list is empty")

    if not allow_eval_seeds:
        bad = [s for s in seeds if is_quarantined_seed(s)]
        if bad:
            raise ValueError(
                f"Refusing to run self-play on quarantined eval/val/holdout seeds: {bad[:5]} "
                "(pass --allow-eval-seeds only for diagnostic tests)"
            )
    return seeds


def _load_completed_transcript_footer(path: Path, expected_seed: str, expected_stake: int) -> dict[str, Any] | None:
    """Return parsed `episode_footer` if `path` is a complete finished transcript; else None."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        header = json.loads(lines[0])
        footer = json.loads(lines[-1])
        if header.get("type") != "episode_header" or footer.get("type") != "episode_footer":
            return None
        if str(footer.get("seed", "")) != str(expected_seed):
            return None
        if int(footer.get("stake", -1)) != int(expected_stake):
            return None
        return footer
    except Exception:
        return None


def _finalize_transcript_atomic(env: HumanBalatroEnv, target_path: Path) -> Any:
    """Write finished JSONL transcript atomically so interrupts never leave half-written footers."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    ep_sum = env.finalize_episode(tmp_path)
    os.replace(tmp_path, target_path)
    return ep_sum


def compute_tail_episode_score(ep: Mapping[str, Any]) -> float:
    """Compute tail-seeking arithmetic-mean episode ranking score for ReST-EM selection."""
    raw_best = ep.get("best_hand_str", ep.get("best_hand_graded", ep.get("best_hand_raw", 0)))
    best_dec = sanitize_hand_score_decimal(raw_best)
    log10_s = decimal_log10(best_dec)

    tail_bonus = 0.0
    if bool(ep.get("naneinf_achieved", False)) or best_dec >= NANEINF_CAP:
        tail_bonus = 50.0
    elif best_dec >= Decimal("1e20"):
        tail_bonus = 12.0
    elif best_dec >= Decimal("1e12"):
        tail_bonus = 6.0
    elif best_dec >= Decimal("1e8"):
        tail_bonus = 3.0
    elif best_dec >= Decimal("1e6"):
        tail_bonus = 1.2

    won_bonus = 0.6 if ep.get("won_ante8") else 0.0
    ante_term = 0.15 * float(ep.get("final_ante", 1) or 1)
    blinds_term = 0.05 * float(ep.get("blinds_beaten", 0) or 0)
    inv_pen = 0.5 * float(ep.get("invalid_turns", 0) or 0)
    forfeit_pen = 3.0 if str(ep.get("termination_reason", "")) == "forfeit" else 0.0

    return round(log10_s + tail_bonus + won_bonus + ante_term + blinds_term - inv_pen - forfeit_pen, 4)


# ---------------------------------------------------------------------------
# Model Loading Helper (Reuses eval_highscore + explicit dt_bias_state)
# ---------------------------------------------------------------------------
def load_selfplay_runner(
    *,
    model_id: str = "Qwen/Qwen3.5-2B",
    adapter_dir: str | Path | None = None,
    wsp_delta: str | Path | None = None,
    wsp_scale: float = 1.0,
    dt_bias_state: str | Path | None = None,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    use_kernels: bool = False,
    vram_fraction: float = 0.88,
    max_new_tokens: int = 96,
    temperature: float = 0.50,
    top_p: float = 0.92,
    enable_thinking: bool = False,
) -> tuple[InMemoryQwenRunner, str | None]:
    """Load merged standalone `Qwen/Qwen3.5-2B` (+ optional LoRA / WSP / dt_bias) at full FLA speed."""
    import torch
    from src.wsp_toolkit import canonicalize_param_name

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction), 0)
        torch.set_float32_matmul_precision("high")

    model, tokenizer, ckpt_sha = load_qwen_model(
        model_id=model_id,
        lora_path=adapter_dir,
        wsp_delta_path=wsp_delta,
        wsp_scale=wsp_scale,
        device=device,
        dtype_name=dtype_name,
        use_kernels=use_kernels,
    )

    if dt_bias_state is not None:
        dt_path = Path(dt_bias_state)
        if not dt_path.exists():
            raise FileNotFoundError(f"dt_bias_state file not found: {dt_path}")
        dt_dict = torch.load(dt_path, map_location="cpu", weights_only=True)
        restored = 0
        with torch.no_grad():
            for pname, p in model.named_parameters():
                canon = canonicalize_param_name(pname)
                if pname in dt_dict:
                    p.copy_(dt_dict[pname].to(device=p.device, dtype=p.dtype))
                    restored += 1
                elif canon in dt_dict:
                    p.copy_(dt_dict[canon].to(device=p.device, dtype=p.dtype))
                    restored += 1
        print(f"[selfplay_rest_em] Restored {restored} dt_bias tensors from {dt_path}", flush=True)
        if ckpt_sha is None:
            ckpt_sha = hashlib.sha256(dt_path.read_bytes()).hexdigest()

    runner = InMemoryQwenRunner(
        model=model,
        tokenizer=tokenizer,
        device=device,
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    return runner, ckpt_sha


# ---------------------------------------------------------------------------
# Replay Mixing Helper
# ---------------------------------------------------------------------------
def _load_replay_turns(
    replay_paths: Sequence[str | Path],
    *,
    allow_eval_seeds: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for rp in replay_paths:
        p = Path(rp)
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                seed = rec.get("seed")
                if seed and is_quarantined_seed(str(seed)) and not allow_eval_seeds:
                    continue
                rec_copy = dict(rec)
                rec_copy.setdefault("source", "anchor_replay")
                records.append(rec_copy)
    return records


# ---------------------------------------------------------------------------
# Core Batched Self-Play + ReST-EM Pipeline (Testable with Dummy PolicyRunner)
# ---------------------------------------------------------------------------
def run_selfplay_rest_em(
    runner: PolicyRunner,
    *,
    seeds: Sequence[str],
    out_dir: str | Path,
    deck: str = "b_red",
    stakes: Sequence[int] | None = None,
    k_per_seed: int = 4,
    batch_size: int = 12,
    max_new_tokens: int = 96,
    temperature: float = 0.50,
    top_p: float = 0.92,
    enable_thinking: bool = False,
    endless: bool = True,
    max_turns: int = 1500,
    max_actions_per_shop: int = 250,
    max_consecutive_reorders: int = 20,
    max_consecutive_errors: int = 3,
    max_total_errors: int = 20,
    enable_macros: bool = True,
    auto_advance_cashout: bool = True,
    strict_sole_cashout: bool = False,
    model_id: str = "Qwen/Qwen3.5-2B",
    checkpoint_path: str | None = None,
    checkpoint_sha256: str | None = None,
    run_id: str | None = None,
    run_audit: bool = True,
    keep_top_k_per_seed: int = 1,
    keep_all_high_tail: bool = True,
    require_clean_episode: bool = True,
    min_blinds_beaten: int = 10,
    min_best_hand: float = 10000.0,
    require_positive_advantage: bool = False,
    replay_jsonl: Sequence[str | Path] | None = None,
    replay_ratio: float = 0.30,
    allow_eval_seeds: bool = False,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Run batched resumable self-play rollouts, audit with Overseer, and export ReST-EM JSONL."""
    if not allow_eval_seeds:
        bad = [s for s in seeds if is_quarantined_seed(s)]
        if bad:
            raise ValueError(f"Quarantined seeds rejected in self-play: {bad[:5]}")

    out_path = Path(out_dir)
    transcript_dir = out_path / "transcripts"
    audit_dir = out_path / "audit"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    rid = run_id or out_path.name
    stake_list = [int(x) for x in stakes] if stakes else [1]
    primary_stake = stake_list[0]

    decoding_meta = {
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_new_tokens": int(max_new_tokens),
        "enable_thinking": bool(enable_thinking),
        "unconstrained": True,
    }
    sys_prompt = build_system_prompt(
        back=deck,
        stake=primary_stake,
        enable_macros=enable_macros,
        auto_advance_cashout=auto_advance_cashout and not strict_sole_cashout,
    )
    run_meta = {
        "run_id": rid,
        "mode": "selfplay_rest_em",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_id": model_id,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "deck": deck,
        "stake": primary_stake,
        "stakes": stake_list,
        "endless": endless,
        "n_seeds": len(seeds),
        "k_per_seed": int(k_per_seed),
        "total_planned_episodes": len(seeds) * int(k_per_seed),
        "seeds": list(seeds),
        "batch_size": int(batch_size),
        "decoding": decoding_meta,
        "legality_mode": "vanilla",
        "invalid_action_mode": "retry_then_forfeit",
        "enable_macros": enable_macros,
        "auto_advance_cashout": auto_advance_cashout,
        "strict_sole_cashout": strict_sole_cashout,
        "max_turns": int(max_turns),
        "max_actions_per_shop": int(max_actions_per_shop),
        "max_consecutive_reorders": int(max_consecutive_reorders),
        "max_consecutive_errors": int(max_consecutive_errors),
        "max_total_errors": int(max_total_errors),
        "system_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
        "jackdaw_version": get_jackdaw_version(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    (out_path / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Build rollout queue with automatic resumability
    all_jobs: list[RolloutJob] = []
    pending_jobs: list[RolloutJob] = []
    resumed_episodes: list[dict[str, Any]] = []
    completed_by_path: dict[str, dict[str, Any]] = {}

    for s_idx, seed in enumerate(seeds):
        st = stake_list[s_idx % len(stake_list)]
        for k_idx in range(int(k_per_seed)):
            tp = transcript_dir / f"seed_{seed}_stake{st}_k{k_idx}.jsonl"
            job = RolloutJob(seed=str(seed), stake=st, rollout_idx=k_idx, transcript_path=tp)
            all_jobs.append(job)
            existing_footer = _load_completed_transcript_footer(tp, str(seed), st)
            if existing_footer is not None:
                ep_rec = dict(existing_footer)
                ep_rec["rollout_idx"] = k_idx
                ep_rec["transcript_path"] = str(tp.resolve())
                ep_rec["resumed"] = True
                resumed_episodes.append(ep_rec)
                completed_by_path[str(tp.resolve())] = ep_rec
            else:
                pending_jobs.append(job)

    t_start = time.perf_counter()
    total_gen_tokens = 0
    total_gen_sec = 0.0
    newly_finished: list[dict[str, Any]] = []

    active: list[tuple[RolloutJob, HumanBalatroEnv]] = []

    def _spawn(job: RolloutJob) -> tuple[RolloutJob, HumanBalatroEnv]:
        env = HumanBalatroEnv(
            back=deck,
            stake=job.stake,
            endless=endless,
            max_turns=max_turns,
            max_actions_per_shop=max_actions_per_shop,
            max_consecutive_reorders=max_consecutive_reorders,
            invalid_action_mode="retry_then_forfeit",
            max_consecutive_errors=max_consecutive_errors,
            max_total_errors=max_total_errors,
            auto_advance_cashout=auto_advance_cashout,
            strict_sole_cashout=strict_sole_cashout,
            enable_macros=enable_macros,
            enable_thinking=bool(enable_thinking),
        )
        env.reset(
            job.seed,
            run_id=rid,
            model_id=model_id,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=checkpoint_sha256,
            decoding=decoding_meta,
        )
        return job, env

    def _record_done(job: RolloutJob, env: HumanBalatroEnv) -> None:
        ep_sum = _finalize_transcript_atomic(env, job.transcript_path)
        ep_dict = {
            "seed": ep_sum.seed,
            "deck": ep_sum.deck,
            "stake": ep_sum.stake,
            "rollout_idx": job.rollout_idx,
            "transcript_path": str(job.transcript_path.resolve()),
            "resumed": False,
            "termination_reason": ep_sum.termination_reason,
            "won_ante8": ep_sum.won_ante8,
            "final_ante": ep_sum.final_ante,
            "blinds_beaten": ep_sum.blinds_beaten,
            "best_hand_graded": ep_sum.best_hand_graded,
            "best_hand_str": ep_sum.best_hand_str,
            "naneinf_achieved": ep_sum.naneinf_achieved,
            "best_hand_turn_idx": ep_sum.best_hand_turn_idx,
            "total_model_turns": ep_sum.total_model_turns,
            "legal_turns": ep_sum.legal_turns,
            "invalid_turns": ep_sum.invalid_turns,
            "clean_episode": ep_sum.clean_episode,
            "final_state_hash": ep_sum.final_state_hash,
            "wall_sec": round(ep_sum.wall_sec, 4),
            "error_breakdown": ep_sum.error_breakdown,
        }
        newly_finished.append(ep_dict)
        completed_by_path[ep_dict["transcript_path"]] = ep_dict

    max_bs = max(1, int(batch_size))
    while pending_jobs and len(active) < max_bs:
        active.append(_spawn(pending_jobs.pop(0)))

    while active:
        still_running: list[tuple[RolloutJob, HumanBalatroEnv]] = []
        for job, env in active:
            if env.done:
                _record_done(job, env)
            else:
                still_running.append((job, env))
        active = still_running

        while pending_jobs and len(active) < max_bs:
            active.append(_spawn(pending_jobs.pop(0)))
        if not active:
            break

        obs_batch = [env.observation for _, env in active]
        sp_batch = [env.system_prompt for _, env in active]
        gen_out = runner.generate_batch(obs_batch, sp_batch)
        total_gen_sec += float(gen_out.elapsed_sec)
        total_gen_tokens += sum(int(x) for x in gen_out.completion_tokens)

        next_active: list[tuple[RolloutJob, HumanBalatroEnv]] = []
        for (job, env), raw_text, p_tok, c_tok in zip(
            active, gen_out.texts, gen_out.prompt_tokens, gen_out.completion_tokens
        ):
            outcome = env.step(raw_text, prompt_tokens=p_tok, completion_tokens=c_tok)
            if outcome.done:
                _record_done(job, env)
            else:
                next_active.append((job, env))
        active = next_active

        while pending_jobs and len(active) < max_bs:
            active.append(_spawn(pending_jobs.pop(0)))

    wall_sec = time.perf_counter() - t_start

    # Ordered list of all completed episodes matching job order
    all_episodes = [completed_by_path[str(j.transcript_path.resolve())] for j in all_jobs]

    # Run Overseer Audit over all rollout transcripts
    audit_bundle: dict[str, Any] | None = None
    audit_by_path: dict[str, dict[str, Any]] = {}
    if run_audit:
        audit_bundle = audit_run(out_path, audit_dir, run_id=rid)
        for ar in audit_bundle["report"]["per_seed_audits"]:
            src_resolved = str(Path(ar["source"]).resolve())
            audit_by_path[src_resolved] = ar

    # Attach audit status & tail-seeking score to each episode
    for ep in all_episodes:
        ar = audit_by_path.get(ep["transcript_path"])
        ep["overseer_passed"] = bool(ar["passed"]) if ar is not None else (not run_audit)
        ep["tail_episode_score"] = compute_tail_episode_score(ep)

    # Per-seed top-K ReST-EM selection
    by_seed_stake: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for ep in all_episodes:
        by_seed_stake[(str(ep["seed"]), int(ep["stake"]))].append(ep)

    min_best_dec = sanitize_hand_score_decimal(min_best_hand)
    selected_episodes: list[dict[str, Any]] = []
    rejected_counts: dict[str, int] = defaultdict(int)

    for key in sorted(by_seed_stake.keys()):
        group = by_seed_stake[key]
        group_mean_score = sum(float(e["tail_episode_score"]) for e in group) / max(1, len(group))
        for ep in group:
            ep["seed_mean_tail_score"] = round(group_mean_score, 4)
            ep["advantage"] = round(float(ep["tail_episode_score"]) - group_mean_score, 4)

        eligible: list[dict[str, Any]] = []
        for ep in group:
            if not ep["overseer_passed"]:
                rejected_counts["failed_overseer"] += 1
                continue
            if str(ep.get("termination_reason", "")) == "forfeit":
                rejected_counts["forfeit"] += 1
                continue
            if require_clean_episode and not bool(ep.get("clean_episode", False)):
                rejected_counts["not_clean"] += 1
                continue
            ep_best = sanitize_hand_score_decimal(ep.get("best_hand_str", ep.get("best_hand_graded", 0)))
            is_high_quality_rescue = bool(ep.get("won_ante8")) or ep_best >= Decimal("1e5")
            if not is_high_quality_rescue:
                if int(ep.get("blinds_beaten", 0) or 0) < int(min_blinds_beaten):
                    rejected_counts["below_min_blinds"] += 1
                    continue
                if ep_best < min_best_dec:
                    rejected_counts["below_min_best_hand"] += 1
                    continue
                if require_positive_advantage and len(group) > 1 and float(ep["advantage"]) <= 0.0:
                    rejected_counts["non_positive_advantage"] += 1
                    continue
            eligible.append(ep)

        eligible.sort(
            key=lambda e: (
                float(e["tail_episode_score"]),
                sanitize_hand_score_decimal(e.get("best_hand_str", 0)),
                int(e.get("final_ante", 1)),
            ),
            reverse=True,
        )

        kept_for_seed: list[dict[str, Any]] = []
        for rank_i, ep in enumerate(eligible):
            ep_best = sanitize_hand_score_decimal(ep.get("best_hand_str", 0))
            is_high_tail = bool(ep.get("won_ante8")) or ep_best >= Decimal("1e5")
            if rank_i < int(keep_top_k_per_seed) or (keep_all_high_tail and is_high_tail):
                kept_for_seed.append(ep)
        selected_episodes.extend(kept_for_seed)

    # Extract clean ReST-EM turns from selected episodes
    selfplay_turns: list[dict[str, Any]] = []
    for ep_meta in selected_episodes:
        parsed_eps = parse_episodes_from_jsonl(ep_meta["transcript_path"])
        for pep in parsed_eps:
            recs = episode_to_sft_records(pep, preserve_thinking=bool(enable_thinking))
            for r in recs:
                r["source"] = "selfplay_rest_em"
                r["rollout_idx"] = int(ep_meta["rollout_idx"])
                r["tail_episode_score"] = float(ep_meta["tail_episode_score"])
            selfplay_turns.extend(recs)

    # Optional anchor replay mixing at `--replay-ratio`
    replay_turns_used: list[dict[str, Any]] = []
    rng = random.Random(int(rng_seed))
    if replay_jsonl and float(replay_ratio) > 0.0 and selfplay_turns:
        ratio = min(0.95, max(0.0, float(replay_ratio)))
        target_replay = int(round(len(selfplay_turns) * ratio / max(1e-6, 1.0 - ratio)))
        replay_pool = _load_replay_turns(replay_jsonl, allow_eval_seeds=allow_eval_seeds)
        if replay_pool and target_replay > 0:
            rng.shuffle(replay_pool)
            replay_turns_used = replay_pool[: min(target_replay, len(replay_pool))]

    combined_turns = list(selfplay_turns) + list(replay_turns_used)
    rng.shuffle(combined_turns)
    rest_em_path = write_jsonl(combined_turns, out_path / "rest_em_turns.jsonl")

    suite_metrics = compute_suite_metrics(
        all_episodes,
        audit_bundle["report"]["per_seed_audits"] if audit_bundle is not None else None,
    )

    summary = {
        "run_id": rid,
        "out_dir": str(out_path),
        "rest_em_turns_path": str(rest_em_path),
        "total_planned_episodes": len(all_jobs),
        "resumed_episodes": len(resumed_episodes),
        "newly_run_episodes": len(newly_finished),
        "selected_episodes": len(selected_episodes),
        "rejected_episode_counts": dict(rejected_counts),
        "selfplay_turns_exported": len(selfplay_turns),
        "replay_turns_mixed": len(replay_turns_used),
        "total_rest_em_turns": len(combined_turns),
        "achieved_replay_ratio": round(
            len(replay_turns_used) / max(1, len(combined_turns)), 4
        )
        if combined_turns
        else 0.0,
        "wall_sec": round(wall_sec, 4),
        "tokens_per_sec": round(total_gen_tokens / max(1e-6, total_gen_sec), 2),
        "overseer_all_passed": audit_bundle["all_passed"] if audit_bundle is not None else None,
        "overseer_report_path": audit_bundle["report_path"] if audit_bundle is not None else None,
        "suite_metrics": suite_metrics,
        "rest_em_dataset_summary": summarize_records(combined_turns),
        "selected_episode_manifest": [
            {
                "seed": e["seed"],
                "stake": e["stake"],
                "rollout_idx": e["rollout_idx"],
                "best_hand_str": e["best_hand_str"],
                "final_ante": e["final_ante"],
                "blinds_beaten": e["blinds_beaten"],
                "won_ante8": e["won_ante8"],
                "tail_episode_score": e["tail_episode_score"],
            }
            for e in selected_episodes
        ],
    }

    summary_path = out_path / "selfplay_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Fast batched local GPU self-play & ReST-EM engine through HumanBalatroEnv."
    )
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter-dir", default=None, help="Optional PEFT LoRA adapter directory (merged in-memory)")
    ap.add_argument("--wsp-delta", default=None, help="Optional compact WSP delta .pt file")
    ap.add_argument("--wsp-scale", type=float, default=1.0)
    ap.add_argument("--dt-bias-state", default=None, help="Optional standalone dt_bias_state.pt override")
    ap.add_argument("--out-dir", required=True, help="Output directory for transcripts/, audit/, and rest_em_turns.jsonl")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed-prefix", default="BHR", help="Disjoint self-play seed prefix (never BHS7/8/9)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--num-seeds", type=int, default=32)
    ap.add_argument("--seeds", default=None, help="Optional comma-separated explicit seed list")
    ap.add_argument("--deck", default="b_red")
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--stakes", default=None, help="Optional comma-separated stake mix across seeds (e.g. 1,1,4,8)")
    ap.add_argument("--k-per-seed", type=int, default=4, help="Independent rollouts per seed")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.50)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--max-turns", type=int, default=1500)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--no-macros", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--use-kernels", action="store_true")
    ap.add_argument("--vram-fraction", type=float, default=0.88)
    ap.add_argument("--keep-top-k-per-seed", type=int, default=1)
    ap.add_argument("--no-keep-all-high-tail", action="store_true")
    ap.add_argument("--allow-nonclean-episodes", action="store_true")
    ap.add_argument("--min-blinds-beaten", type=int, default=10)
    ap.add_argument("--min-best-hand", type=float, default=10000.0)
    ap.add_argument(
        "--require-positive-advantage",
        action="store_true",
        help="Require positive advantage over per-seed mean rollout score (won_ante8 or >=1e5 runs always rescued)",
    )
    ap.add_argument("--replay-jsonl", nargs="*", default=None, help="Optional anchor SFT JSONL(s) to mix")
    ap.add_argument("--replay-ratio", type=float, default=0.30, help="Target anchor replay fraction in rest_em_turns.jsonl")
    ap.add_argument("--skip-audit", action="store_true", help="Skip overseer_audit.audit_run (debug only)")
    ap.add_argument("--allow-eval-seeds", action="store_true", help="Diagnostic override: allow BHS7/8/9 seeds")
    ap.add_argument("--rng-seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    explicit_seeds = [s.strip() for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    seeds = build_selfplay_seeds(
        seed_prefix=args.seed_prefix,
        seed_start=int(args.seed_start),
        num_seeds=int(args.num_seeds),
        explicit_seeds=explicit_seeds,
        allow_eval_seeds=bool(args.allow_eval_seeds),
    )
    stakes = (
        [int(x.strip()) for x in args.stakes.split(",") if x.strip()]
        if args.stakes
        else [int(args.stake)]
    )

    runner, ckpt_sha = load_selfplay_runner(
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        wsp_delta=args.wsp_delta,
        wsp_scale=float(args.wsp_scale),
        dt_bias_state=args.dt_bias_state,
        device=args.device,
        dtype_name=args.dtype,
        use_kernels=bool(args.use_kernels),
        vram_fraction=float(args.vram_fraction),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        enable_thinking=bool(args.enable_thinking),
    )

    summary = run_selfplay_rest_em(
        runner=runner,
        seeds=seeds,
        out_dir=args.out_dir,
        deck=args.deck,
        stakes=stakes,
        k_per_seed=int(args.k_per_seed),
        batch_size=int(args.batch_size),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        enable_thinking=bool(args.enable_thinking),
        max_turns=int(args.max_turns),
        enable_macros=not bool(args.no_macros),
        model_id=args.model_id,
        checkpoint_path=args.adapter_dir or args.wsp_delta,
        checkpoint_sha256=ckpt_sha,
        run_id=args.run_id,
        run_audit=not bool(args.skip_audit),
        keep_top_k_per_seed=int(args.keep_top_k_per_seed),
        keep_all_high_tail=not bool(args.no_keep_all_high_tail),
        require_clean_episode=not bool(args.allow_nonclean_episodes),
        min_blinds_beaten=int(args.min_blinds_beaten),
        min_best_hand=float(args.min_best_hand),
        require_positive_advantage=bool(args.require_positive_advantage),
        replay_jsonl=args.replay_jsonl,
        replay_ratio=float(args.replay_ratio),
        allow_eval_seeds=bool(args.allow_eval_seeds),
        rng_seed=int(args.rng_seed),
    )
    print(json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False))
    return 0 if (summary["overseer_all_passed"] is not False) else 1


if __name__ == "__main__":
    raise SystemExit(main())

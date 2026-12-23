"""Hour-12 Final 50-Seed Cold Judge Evaluation Wrapper for Standalone Qwen/Qwen3.5-2B.

One-command, rock-solid evaluation wrapper for the author's 50 cold judge seeds:
  - Parses seeds from `--seeds-file <path>` (newline, comma, semicolon, or whitespace
    separated; `#` comments ignored) OR `--seeds S1,S2,...`.
  - Validates exact seed count (warns if != 50 unless `--allow-any-count`; optional
    `--strict-count` hard-fails on count mismatch) and detects duplicate seeds.
  - Invokes `src/eval_highscore.py`'s canonical unconstrained evaluation pipeline
    (`load_qwen_model` + `evaluate_model_in_memory` / `evaluate_policy_on_suite`),
    automatic Tier-1/Tier-2 `overseer_audit`, exact `Decimal(prec=60)` arithmetic mean
    (`naneinf` clamped at `1e308`), and full language preservation gate (`neutral_ppl`,
    exact full-vocab `KL(P_stock || P_model)`, and 5-prompt general English chat sanity).
  - Auto-loads Stock baseline perplexity from `results/baseline_stock_2b_dev20/summary.json`
    when `--stock-baseline-ppl` is not explicitly provided so `ppl_ratio` is always graded.
  - Prints a crisp Final Verdict Banner, Per-Seed Table, Top-5 Run Summary, and exact
    paths to `summary.json`, `per_seed.csv`, `overseer_report.json`, and `top_runs_dossier.md`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import eval_highscore as eh
from src.human_balatro_env import (
    format_score_compact,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import official_arithmetic_mean

DEFAULT_STOCK_SUMMARY_PATH = PROJECT_ROOT / "results" / "baseline_stock_2b_dev20" / "summary.json"
_SEED_SPLIT_RE = re.compile(r"[\s,;]+")


# ---------------------------------------------------------------------------
# Seed Parsing & Validation
# ---------------------------------------------------------------------------
def parse_seeds_input(
    *,
    seeds_arg: str | None = None,
    seeds_file: str | Path | None = None,
) -> list[str]:
    """Parse cold judge seeds from `--seeds` and/or `--seeds-file`."""
    seeds: list[str] = []

    if seeds_file is not None:
        sf = Path(seeds_file)
        if not sf.exists():
            raise FileNotFoundError(f"Seeds file not found: {sf}")
        for raw_line in sf.read_text(encoding="utf-8").splitlines():
            # Strip full-line or inline `#` comments
            clean_line = raw_line.split("#", 1)[0].strip()
            if not clean_line:
                continue
            for tok in _SEED_SPLIT_RE.split(clean_line):
                t = tok.strip()
                if t:
                    seeds.append(t)

    if seeds_arg is not None and str(seeds_arg).strip():
        for tok in _SEED_SPLIT_RE.split(str(seeds_arg).strip()):
            t = tok.strip()
            if t:
                seeds.append(t)

    if not seeds:
        raise ValueError("No seeds provided. Pass --seeds-file <path> or --seeds S1,S2,...")
    return seeds


def validate_judge_seeds(
    seeds: list[str],
    *,
    expected_count: int = 50,
    allow_any_count: bool = False,
    strict_count: bool = False,
) -> dict[str, Any]:
    """Validate judge seed list count and uniqueness."""
    if not seeds:
        raise ValueError("Judge seed list cannot be empty")

    counts = Counter(seeds)
    duplicates = sorted(s for s, c in counts.items() if c > 1)
    warnings_list: list[str] = []

    if duplicates:
        warnings_list.append(
            f"Duplicate seeds detected ({len(duplicates)} unique duplicates): {duplicates[:10]}"
        )

    count_ok = len(seeds) == int(expected_count)
    if not count_ok and not allow_any_count:
        msg = (
            f"Expected exactly {expected_count} cold judge seeds, got {len(seeds)}. "
            "Pass --allow-any-count to suppress this warning."
        )
        warnings_list.append(msg)
        if strict_count:
            raise ValueError(msg)

    return {
        "count": len(seeds),
        "unique_count": len(counts),
        "expected_count": int(expected_count),
        "count_matches_expected": count_ok,
        "allow_any_count": bool(allow_any_count),
        "duplicates": duplicates,
        "warnings": warnings_list,
    }


def resolve_stock_baseline_ppl(
    explicit_ppl: float | None,
    output_root: str | Path = PROJECT_ROOT,
) -> float | None:
    """Resolve Stock baseline neutral perplexity for `ppl_ratio` computation."""
    if explicit_ppl is not None:
        return float(explicit_ppl)
    candidates = [
        eh.normalize_output_root(output_root) / "results" / "baseline_stock_2b_dev20" / "summary.json",
        DEFAULT_STOCK_SUMMARY_PATH,
    ]
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                ppl = (data.get("neutral_ppl") or {}).get("perplexity")
                if ppl is not None and float(ppl) > 0:
                    return float(ppl)
            except Exception:
                continue
    return None


# ---------------------------------------------------------------------------
# Report Formatting (Verdict Banner + Per-Seed Table + Top-5 Summary)
# ---------------------------------------------------------------------------
def _load_per_seed_rows(csv_path: str | Path) -> list[dict[str, str]]:
    p = Path(csv_path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_overseer_report(report_path: str | Path | None) -> dict[str, Any] | None:
    if not report_path:
        return None
    p = Path(report_path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _compute_overall_verdict(summary: dict[str, Any]) -> str:
    ov_pass = summary.get("overseer_all_passed")
    lang_verdict = str((summary.get("language_gate") or {}).get("verdict") or "SKIPPED")
    if ov_pass is False:
        return "FAIL (OVERSEER AUDIT FAILED)"
    if lang_verdict == "REJECT":
        return "FAIL (LANGUAGE GATE REJECTED)"
    if ov_pass is True and lang_verdict == "PASS":
        return "OFFICIAL PASS"
    if ov_pass is True and lang_verdict in ("WARN", "SKIPPED"):
        return f"PASS (LANG GATE: {lang_verdict})"
    return "INCOMPLETE"


def _fmt_score(raw: Any) -> str:
    d = sanitize_hand_score_decimal(raw)
    if d == 0:
        return "0"
    return format_score_compact(d, is_target=False)


def _extract_jokers_from_timeline(audit_entry: dict[str, Any] | None) -> str:
    if not audit_entry:
        return "-"
    tl = audit_entry.get("ante_timeline") or {}
    gained: list[str] = []
    for _, info in sorted(tl.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
        for j in info.get("jokers_gained") or []:
            if j not in gained:
                gained.append(str(j))
    if not gained:
        return "-"
    if len(gained) > 5:
        return ", ".join(gained[:5]) + f" (+{len(gained) - 5})"
    return ", ".join(gained)


def format_judge_report(
    eval_out: dict[str, Any],
    seed_validation: dict[str, Any],
) -> str:
    """Format Final Verdict Banner + Per-Seed Table + Top-5 Run Summary + Exact Artifact Paths."""
    summary = eval_out["summary"]
    meta = summary.get("run_meta") or {}
    metrics = summary.get("metrics") or {}
    order_stats = metrics.get("order_stats") or {}
    neutral = summary.get("neutral_ppl")
    chat = summary.get("chat_sanity")
    lang_gate = summary.get("language_gate") or {}

    per_seed_rows = _load_per_seed_rows(eval_out["per_seed_csv_path"])
    overseer_report = _load_overseer_report(summary.get("overseer_report_path"))
    audit_by_seed: dict[str, dict[str, Any]] = {}
    if overseer_report:
        for ar in overseer_report.get("per_seed_audits") or []:
            audit_by_seed[str(ar.get("seed", ""))] = ar

    # Re-verify exact Decimal(prec=60) arithmetic mean independently from per_seed.csv
    if per_seed_rows:
        csv_scores = [r.get("best_hand_str", "0") for r in per_seed_rows]
        csv_dq = [str(r.get("overseer_passed", "")).lower() == "false" for r in per_seed_rows]
        recheck = official_arithmetic_mean(csv_scores, csv_dq)
        arith_str = recheck["arith_mean_str"]
        arith_log10 = recheck["arith_mean_log10"]
    else:
        arith_str = str(metrics.get("arith_mean_str", "0"))
        arith_log10 = float(metrics.get("arith_mean_log10", 0.0) or 0.0)

    overall_verdict = _compute_overall_verdict(summary)
    ckpt_label = str(meta.get("checkpoint_path") or "stock")
    sha = str(meta.get("checkpoint_sha256") or "none")
    sha_short = sha[:16] if sha != "none" else "none"

    ppl_str = f"{float(neutral['perplexity']):.4f}" if (neutral and neutral.get("perplexity") is not None) else "SKIPPED"
    ppl_ratio_str = (
        f"{float(neutral['ppl_ratio']):.4f}x"
        if (neutral and neutral.get("ppl_ratio") is not None)
        else "n/a"
    )
    kl_str = (
        f"{float(neutral['mean_kl_from_stock']):.6f}"
        if (neutral and neutral.get("mean_kl_from_stock") is not None)
        else "n/a"
    )
    chat_str = (
        f"{'PASS' if chat.get('passed') else 'FAIL'} (leaks={chat.get('tool_call_leaks', 0)}, empty={chat.get('empty_replies', 0)})"
        if chat is not None
        else "SKIPPED"
    )

    bar = "=" * 86
    thin = "-" * 86
    lines: list[str] = [
        bar,
        f"  FINAL COLD-SEED JUDGE VERDICT: {overall_verdict}",
        bar,
        f"  Run ID          : {summary.get('run_id')}",
        f"  Model / Ckpt    : {meta.get('model_id')} | {ckpt_label} (sha256={sha_short})",
        f"  Config          : deck={meta.get('deck')} | stake={meta.get('stake')} | seeds={metrics.get('n_seeds', 0)} | "
        f"batch={meta.get('batch_size')} | max_new_tokens={(meta.get('decoding') or {}).get('max_new_tokens')}",
        thin,
        f"  OFFICIAL ARITH MEAN (Decimal60, cap 1e308) : {arith_str}  (log10={arith_log10:.4f})",
        f"  Geometric Mean / Mean log10                : {metrics.get('geo_mean_str', '0')}  (mean_log10={float(metrics.get('mean_log10_best_hand', 0.0) or 0.0):.4f})",
        f"  Order Stats (p50 / p90 / Max / naneinf)    : {_fmt_score(order_stats.get('p50', 0))} / "
        f"{_fmt_score(order_stats.get('p90', 0))} / {_fmt_score(order_stats.get('max_str', 0))} / "
        f"naneinf={metrics.get('naneinf_count', 0)}",
        f"  Ante-8 Win Rate / Mean Ante / Max Ante     : {100.0 * float(metrics.get('ante8_win_rate', 0.0)):.1f}% "
        f"({metrics.get('ante8_wins', 0)}/{metrics.get('n_seeds', 0)}) | mean={float(metrics.get('mean_ante', 0.0)):.2f} | max={metrics.get('max_ante', 0)}",
        f"  Legality / Clean Episodes / Forfeit Rate   : legal={100.0 * float(metrics.get('legal_action_rate', 0.0)):.2f}% | "
        f"clean={100.0 * float(metrics.get('clean_episode_rate', 0.0)):.1f}% | forfeit={100.0 * float(metrics.get('forfeit_rate', 0.0)):.1f}%",
        thin,
        f"  Language Preservation Gate : {lang_gate.get('verdict', 'SKIPPED')} | neutral_ppl={ppl_str} (ratio={ppl_ratio_str}) | "
        f"KL_vs_stock={kl_str} | chat={chat_str}",
        f"  Overseer Tier-1 Audit      : {'PASS' if summary.get('overseer_all_passed') else 'FAIL'} | "
        f"pass_rate={100.0 * float(metrics.get('overseer_pass_rate') or 0.0):.1f}% | "
        f"replay_verified={100.0 * float(metrics.get('replay_verified_rate') or 0.0):.1f}% | "
        f"flags={metrics.get('overseer_flags_total', 0)} | dq={metrics.get('disqualified_count', 0)}",
    ]

    if seed_validation.get("warnings"):
        lines.append(thin)
        for w in seed_validation["warnings"]:
            lines.append(f"  [WARNING] {w}")

    lines.append(bar)
    lines.append("")

    # Per-Seed Table
    lines.append("## Per-Seed Results")
    lines.append("")
    lines.append("| # | Seed | Final Ante | Won A8 | Best Hand | Legal/Turns | Clean | Termination | Overseer |")
    lines.append("|---:|---|---:|:---:|---:|---:|:---:|---|:---:|")
    for idx, r in enumerate(per_seed_rows, start=1):
        won_s = "Yes" if str(r.get("won_ante8", "")).lower() == "true" else "No"
        clean_s = "Yes" if str(r.get("clean_episode", "")).lower() == "true" else "No"
        ov_raw = str(r.get("overseer_passed", "")).lower()
        ov_s = "PASS" if ov_raw == "true" else ("FAIL" if ov_raw == "false" else "?")
        lines.append(
            f"| {idx} | `{r.get('seed', '')}` | {r.get('final_ante', '')} | {won_s} | "
            f"`{_fmt_score(r.get('best_hand_str', '0'))}` | {r.get('legal_turns', '0')}/{r.get('total_model_turns', '0')} | "
            f"{clean_s} | `{r.get('termination_reason', '')}` | **{ov_s}** |"
        )
    lines.append("")

    # Top-5 Run Summary
    ranked_rows = sorted(
        per_seed_rows,
        key=lambda r: (
            Decimal(0)
            if str(r.get("overseer_passed", "")).lower() == "false"
            else sanitize_hand_score_decimal(r.get("best_hand_str", "0")),
            int(r.get("final_ante", 0) or 0),
        ),
        reverse=True,
    )
    top5 = ranked_rows[:5]
    lines.append("## Top-5 Run Summary")
    lines.append("")
    lines.append("| Rank | Seed | Final Ante | Won A8 | Best Hand | Clean | Overseer | Replay Hash (12) | Jokers Seen |")
    lines.append("|---:|---|---:|:---:|---:|:---:|:---:|---|---|")
    for rank_i, r in enumerate(top5, start=1):
        seed_k = str(r.get("seed", ""))
        ar = audit_by_seed.get(seed_k)
        h12 = str(ar.get("replayed_final_state_hash", ""))[:12] if ar else "-"
        jokers_s = _extract_jokers_from_timeline(ar)
        won_s = "Yes" if str(r.get("won_ante8", "")).lower() == "true" else "No"
        clean_s = "Yes" if str(r.get("clean_episode", "")).lower() == "true" else "No"
        ov_s = "PASS" if str(r.get("overseer_passed", "")).lower() == "true" else "FAIL"
        lines.append(
            f"| {rank_i} | `{seed_k}` | {r.get('final_ante', '')} | {won_s} | "
            f"`{_fmt_score(r.get('best_hand_str', '0'))}` | {clean_s} | **{ov_s}** | `{h12}` | {jokers_s} |"
        )
    lines.append("")

    # Exact Artifact Paths
    lines.append("## Exact Artifact Paths")
    lines.append("")
    lines.append(f"- `summary.json`         : {eval_out.get('summary_path')}")
    lines.append(f"- `per_seed.csv`         : {eval_out.get('per_seed_csv_path')}")
    lines.append(f"- `overseer_report.json` : {summary.get('overseer_report_path')}")
    lines.append(f"- `top_runs_dossier.md`  : {summary.get('overseer_dossier_path')}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# High-Level Programmatic Entrypoint (Supports Both Live Model & CPU Mock Runner)
# ---------------------------------------------------------------------------
def _format_checkpoint_label(
    lora_path: str | Path | None,
    wsp_delta: str | Path | None,
    wsp_scale: float = 1.0,
) -> str | None:
    if lora_path and wsp_delta:
        return f"{lora_path} + {wsp_delta} (scale={wsp_scale})"
    if lora_path:
        return str(lora_path)
    if wsp_delta:
        return str(wsp_delta)
    return None


def run_judge_evaluation(
    *,
    seeds: list[str],
    deck: str = "b_red",
    stake: int = 1,
    run_id: str = "final_judge_50",
    output_root: str | Path = PROJECT_ROOT,
    model_id: str = "Qwen/Qwen3.5-2B",
    lora_path: str | Path | None = None,
    wsp_delta: str | Path | None = None,
    wsp_scale: float = 1.0,
    batch_size: int = 8,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 1.0,
    enable_thinking: bool = False,
    max_turns: int = 2500,
    enable_macros: bool = True,
    expected_count: int = 50,
    allow_any_count: bool = False,
    strict_count: bool = False,
    run_language_gate: bool = True,
    ref_logits_path: str | Path | None = eh.DEFAULT_REF_LOGPROBS_PATH,
    stock_baseline_ppl: float | None = None,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    use_kernels: bool = False,
    # Injectable hooks for pure-CPU testing without loading HF model weights
    runner: eh.PolicyRunner | None = None,
    neutral_ppl_result: dict[str, Any] | None = None,
    chat_sanity_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full cold-seed judge evaluation + Overseer audit + verdict formatting."""
    validation = validate_judge_seeds(
        seeds,
        expected_count=expected_count,
        allow_any_count=allow_any_count,
        strict_count=strict_count,
    )
    for warn_msg in validation["warnings"]:
        print(f"[run_judge_50][WARNING] {warn_msg}", file=sys.stderr, flush=True)

    ckpt_label = _format_checkpoint_label(lora_path, wsp_delta, wsp_scale=wsp_scale)
    resolved_stock_ppl = resolve_stock_baseline_ppl(stock_baseline_ppl, output_root=output_root)

    if runner is not None:
        eval_out = eh.evaluate_policy_on_suite(
            runner,
            seeds=list(seeds),
            deck=deck,
            stake=int(stake),
            run_id=run_id,
            output_root=output_root,
            model_id=model_id,
            checkpoint_path=ckpt_label,
            checkpoint_sha256=None,
            lora_path=str(lora_path) if lora_path else None,
            wsp_delta_path=str(wsp_delta) if wsp_delta else None,
            wsp_scale=float(wsp_scale) if wsp_delta else None,
            batch_size=int(batch_size),
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            enable_thinking=bool(enable_thinking),
            endless=True,
            max_turns=int(max_turns),
            enable_macros=bool(enable_macros),
            neutral_ppl_result=neutral_ppl_result,
            chat_sanity_result=chat_sanity_result,
            run_audit=True,
        )
    else:
        model, tokenizer, ckpt_sha = eh.load_qwen_model(
            model_id=model_id,
            lora_path=lora_path,
            wsp_delta_path=wsp_delta,
            wsp_scale=float(wsp_scale),
            device=device,
            dtype_name=dtype_name,
            use_kernels=bool(use_kernels),
        )
        eval_out = eh.evaluate_model_in_memory(
            model,
            tokenizer,
            custom_seeds=list(seeds),
            deck=deck,
            stake=int(stake),
            run_id=run_id,
            output_root=output_root,
            model_id=model_id,
            checkpoint_path=ckpt_label,
            checkpoint_sha256=ckpt_sha,
            lora_path=str(lora_path) if lora_path else None,
            wsp_delta_path=str(wsp_delta) if wsp_delta else None,
            wsp_scale=float(wsp_scale) if wsp_delta else None,
            device=device,
            batch_size=int(batch_size),
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            enable_thinking=bool(enable_thinking),
            endless=True,
            max_turns=int(max_turns),
            enable_macros=bool(enable_macros),
            run_language_gate=bool(run_language_gate),
            ref_logits_path=ref_logits_path,
            stock_baseline_ppl=resolved_stock_ppl,
        )

    report_text = format_judge_report(eval_out, validation)
    verdict_md_path = Path(eval_out["summary_path"]).parent / "judge_verdict.md"
    verdict_md_path.write_text(report_text, encoding="utf-8", newline="\n")

    return {
        "eval_out": eval_out,
        "seed_validation": validation,
        "overall_verdict": _compute_overall_verdict(eval_out["summary"]),
        "report_text": report_text,
        "judge_verdict_path": str(verdict_md_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Hour-12 Final 50-Seed Cold Judge Evaluation Wrapper for Standalone Qwen/Qwen3.5-2B"
    )
    ap.add_argument("--seeds-file", type=str, default=None, help="File containing cold judge seeds (newline/comma/space separated)")
    ap.add_argument("--seeds", type=str, default=None, help="Comma/whitespace separated cold judge seeds")
    ap.add_argument("--expected-count", type=int, default=50, help="Expected seed count (default: 50)")
    ap.add_argument("--allow-any-count", action="store_true", help="Suppress warning when seed count != 50")
    ap.add_argument("--strict-count", action="store_true", help="Fail with error if seed count != 50 (unless --allow-any-count)")

    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B", help="Base HF model id or local path")
    ap.add_argument("--lora-path", type=str, default=None, help="Champion PEFT LoRA adapter directory")
    ap.add_argument("--wsp-delta", type=str, default=None, help="Optional WSP surgical patch .pt file")
    ap.add_argument("--wsp-scale", type=float, default=1.0, help="Scale multiplier for --wsp-delta")

    ap.add_argument("--deck", type=str, default="b_red", help="Deck key (default: b_red)")
    ap.add_argument("--stake", type=int, default=1, help="Stake 1..8 (default: 1 = White Stake)")
    ap.add_argument("--batch-size", type=int, default=8, help="Concurrent episodes per generation batch (default: 8)")
    ap.add_argument("--max-new-tokens", type=int, default=96, help="Max new tokens per turn (default: 96)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Greedy decoding = 0.0")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-turns", type=int, default=2500)
    ap.add_argument("--no-macros", action="store_true", help="Disable reorder_jokers/reorder_hand macros")

    ap.add_argument("--run-id", type=str, default="final_judge_50", help="Output run identifier (default: final_judge_50)")
    ap.add_argument("--output-root", type=str, default=str(PROJECT_ROOT), help="Root directory for logs/results/audits")
    ap.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    ap.add_argument("--dtype", type=str, default="bfloat16", help="bfloat16, float16, or float32")
    ap.add_argument("--use-kernels", action="store_true")
    ap.add_argument("--skip-language-gate", action="store_true", help="Skip neutral_ppl + KL + 5-prompt chat sanity gate")
    ap.add_argument("--ref-logits", type=str, default=str(eh.DEFAULT_REF_LOGPROBS_PATH), help="Cached Stock neutral logprobs path")
    ap.add_argument("--stock-baseline-ppl", type=float, default=None, help="Stock neutral perplexity for ppl_ratio (auto-detected if omitted)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    seeds = parse_seeds_input(seeds_arg=args.seeds, seeds_file=args.seeds_file)

    bundle = run_judge_evaluation(
        seeds=seeds,
        deck=args.deck,
        stake=int(args.stake),
        run_id=args.run_id,
        output_root=args.output_root,
        model_id=args.model_id,
        lora_path=args.lora_path,
        wsp_delta=args.wsp_delta,
        wsp_scale=float(args.wsp_scale),
        batch_size=int(args.batch_size),
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        enable_thinking=bool(args.enable_thinking),
        max_turns=int(args.max_turns),
        enable_macros=not bool(args.no_macros),
        expected_count=int(args.expected_count),
        allow_any_count=bool(args.allow_any_count),
        strict_count=bool(args.strict_count),
        run_language_gate=not bool(args.skip_language_gate),
        ref_logits_path=args.ref_logits,
        stock_baseline_ppl=args.stock_baseline_ppl,
        device=args.device,
        dtype_name=args.dtype,
        use_kernels=bool(args.use_kernels),
    )

    print(bundle["report_text"])
    summary = bundle["eval_out"]["summary"]
    ov_ok = bool(summary.get("overseer_all_passed"))
    lang_ok = str((summary.get("language_gate") or {}).get("verdict")) != "REJECT"
    return 0 if (ov_ok and lang_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

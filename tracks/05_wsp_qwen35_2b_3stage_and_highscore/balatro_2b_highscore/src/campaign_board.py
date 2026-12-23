"""Campaign Scoreboard Aggregator for the Qwen/Qwen3.5-2B Balatro High-Score Campaign.

Scans `results/**/summary.json` (including nested `results/results/**/summary.json` if present)
and reconciles each run with its matching `audits/**/overseer_report.json` (or
`results/audits/**/overseer_report.json`).

Groups runs by canonical evaluation suite (`dev20`, `val50`, `black10`, `gold10`,
`holdout50`, `custom`), ranks entries within each suite by exact `Decimal(prec=60)`
arithmetic mean descending, prints clean Markdown tables to stdout, and writes:
  - `results/campaign_scoreboard.json`
  - `results/campaign_scoreboard.md`
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval_highscore import SEED_SUITES, SUITE_ALIASES
from src.human_balatro_env import (
    DECIMAL_PREC,
    format_decimal_exact,
    format_score_compact,
    sanitize_hand_score,
    sanitize_hand_score_decimal,
)

SUITE_ORDER: tuple[str, ...] = (
    "dev20",
    "val50",
    "black10",
    "gold10",
    "holdout50",
    "custom",
)


# ---------------------------------------------------------------------------
# Suite Classification & Decimal Parsing Helpers
# ---------------------------------------------------------------------------
def classify_suite(run_id: str, run_meta: dict[str, Any] | None) -> str:
    """Classify a run into `dev20`, `val50`, `black10`, `gold10`, `holdout50`, or `custom`."""
    meta = run_meta or {}
    seeds = meta.get("seeds")
    stake_raw = meta.get("stake")
    stake = int(stake_raw) if stake_raw is not None else None

    if isinstance(seeds, list) and seeds:
        seed_set = {str(s).strip() for s in seeds if str(s).strip()}
        for suite_key in ("dev20", "val50", "black10", "gold10", "holdout50"):
            spec = SEED_SUITES[suite_key]
            spec_set = set(spec["seeds"])
            if seed_set == spec_set and (stake is None or stake == int(spec["stake"])):
                return suite_key
        return "custom"

    # Fallback if seeds list was omitted from a minimal summary
    declared = meta.get("suite")
    if isinstance(declared, str) and declared.strip():
        norm = SUITE_ALIASES.get(declared.strip().lower(), declared.strip().lower())
        if norm in SUITE_ORDER:
            return norm

    low_id = str(run_id).lower()
    for suite_key in ("holdout50", "val50", "dev20", "black10", "gold10"):
        if low_id.endswith(f"_{suite_key}") or f"_{suite_key}_" in low_id or low_id == suite_key:
            return suite_key

    return "custom"


def _parse_decimal_score(val: Any) -> Decimal:
    """Parse an arbitrary score representation into clamped `Decimal(prec=60)`."""
    if val is None or val == "":
        return Decimal(0)
    return sanitize_hand_score_decimal(val)


def _format_score_cell(raw_val: Any) -> str:
    """Format a score compactly for Markdown display without float64 overflow."""
    dec = _parse_decimal_score(raw_val)
    if dec == 0:
        return "0"
    return format_score_compact(dec, is_target=False)


def _format_pct(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "-"
    return f"{100.0 * float(val):.{decimals}f}%"


def _format_float(val: float | None, decimals: int = 3) -> str:
    if val is None:
        return "-"
    return f"{float(val):.{decimals}f}"


def _short_checkpoint(ckpt: str | None) -> str:
    if not ckpt:
        return "stock"
    p = Path(str(ckpt))
    parts = p.parts
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return str(ckpt)


# ---------------------------------------------------------------------------
# Discovery & Reconciliation
# ---------------------------------------------------------------------------
def discover_summary_files(results_dir: str | Path) -> list[Path]:
    """Find all `summary.json` files under `results_dir` (including `results/results/**`)."""
    root = Path(results_dir)
    if not root.exists():
        return []
    found: dict[Path, Path] = {}
    for p in root.rglob("summary.json"):
        if p.is_file():
            found[p.resolve()] = p
    # Also explicitly check `<results_dir>/results/**/summary.json` in case of symlinks/mounts
    nested = root / "results"
    if nested.exists() and nested.is_dir():
        for p in nested.rglob("summary.json"):
            if p.is_file():
                found[p.resolve()] = p
    return sorted(found.values(), key=lambda x: str(x))


def discover_overseer_reports(
    audits_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Index `overseer_report.json` files by `run_id` across `audits/` and `results/audits/`."""
    search_roots: list[Path] = []
    if audits_dir is not None:
        search_roots.append(Path(audits_dir))
    if results_dir is not None:
        search_roots.append(Path(results_dir) / "audits")

    by_run_id: dict[str, Path] = {}
    for root in search_roots:
        if not root.exists():
            continue
        for rp in sorted(root.rglob("overseer_report.json")):
            if not rp.is_file():
                continue
            rid = rp.parent.name
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("run_id"):
                    rid = str(data["run_id"])
            except Exception:
                pass
            by_run_id[rid] = rp
    return by_run_id


def _resolve_overseer_report(
    run_id: str,
    summary_data: dict[str, Any],
    summary_path: Path,
    audits_index: dict[str, Path],
    audits_dir: Path | None,
    results_dir: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    """Locate and load the matching `overseer_report.json` for a run."""
    candidates: list[Path] = []

    raw_path = summary_data.get("overseer_report_path")
    if isinstance(raw_path, str) and raw_path.strip():
        candidates.append(Path(raw_path))

    if audits_dir is not None:
        candidates.append(audits_dir / run_id / "overseer_report.json")
    candidates.append(results_dir / "audits" / run_id / "overseer_report.json")

    # Sibling audits directory relative to summary parent (e.g. `<root>/results/<run_id>` -> `<root>/audits/<run_id>`)
    if len(summary_path.parents) >= 3:
        candidates.append(summary_path.parents[2] / "audits" / run_id / "overseer_report.json")

    if run_id in audits_index:
        candidates.append(audits_index[run_id])

    seen: set[Path] = set()
    for cand in candidates:
        try:
            res = cand.resolve()
        except Exception:
            res = cand
        if res in seen:
            continue
        seen.add(res)
        if cand.exists() and cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data, str(cand)
            except Exception:
                continue
    return None, (str(raw_path) if isinstance(raw_path, str) and raw_path.strip() else None)


def parse_run_entry(
    summary_path: Path,
    audits_index: dict[str, Path],
    audits_dir: Path | None,
    results_dir: Path,
) -> dict[str, Any] | None:
    """Parse one `summary.json` + matching `overseer_report.json` into a normalized row."""
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or "metrics" not in data:
        return None

    run_meta = data.get("run_meta") if isinstance(data.get("run_meta"), dict) else {}
    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    order_stats = metrics.get("order_stats") if isinstance(metrics.get("order_stats"), dict) else {}
    neutral = data.get("neutral_ppl") if isinstance(data.get("neutral_ppl"), dict) else None
    lang_gate_obj = data.get("language_gate") if isinstance(data.get("language_gate"), dict) else {}

    run_id = str(data.get("run_id") or run_meta.get("run_id") or summary_path.parent.name)
    suite = classify_suite(run_id, run_meta)

    audit_data, audit_path_str = _resolve_overseer_report(
        run_id=run_id,
        summary_data=data,
        summary_path=summary_path,
        audits_index=audits_index,
        audits_dir=audits_dir,
        results_dir=results_dir,
    )

    # Reconcile authoritative overseer pass status
    summary_overseer = data.get("overseer_all_passed")
    if audit_data is not None and "all_passed" in audit_data:
        overseer_pass: bool | None = bool(audit_data["all_passed"])
    elif summary_overseer is not None:
        overseer_pass = bool(summary_overseer)
    else:
        overseer_pass = None

    overseer_flags = metrics.get("overseer_flags_total")
    if audit_data is not None and isinstance(audit_data.get("suite_metrics"), dict):
        if overseer_flags is None:
            overseer_flags = audit_data["suite_metrics"].get("overseer_flags_total")

    # Exact Decimal(prec=60) arithmetic mean & companion stats
    arith_raw = metrics.get("arith_mean_str", metrics.get("arith_mean_float", 0))
    arith_dec = _parse_decimal_score(arith_raw)
    arith_str = str(metrics["arith_mean_str"]) if metrics.get("arith_mean_str") is not None else (
        f"{arith_dec:.6e}" if arith_dec > 0 else "0"
    )
    arith_float = sanitize_hand_score(float(arith_dec)) if arith_dec > 0 else 0.0

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        arith_log10 = float(metrics.get("arith_mean_log10")) if metrics.get("arith_mean_log10") is not None else (
            float(arith_dec.log10()) if arith_dec > 0 else 0.0
        )

    log10_mean = float(metrics.get("mean_log10_best_hand", 0.0) or 0.0)
    geo_mean_str = str(
        metrics.get("geo_mean_str")
        if metrics.get("geo_mean_str") is not None
        else format_decimal_exact(_parse_decimal_score(metrics.get("geo_mean_best_hand", 0)))
    )

    p50_raw = order_stats.get("p50_str", order_stats.get("p50", 0.0))
    p50_dec = _parse_decimal_score(p50_raw)
    p50_float = sanitize_hand_score(float(p50_dec)) if p50_dec > 0 else 0.0

    max_raw = order_stats.get("max_str", order_stats.get("max", 0))
    max_dec = _parse_decimal_score(max_raw)
    max_hand_str = str(order_stats["max_str"]) if order_stats.get("max_str") is not None else format_decimal_exact(max_dec)

    ante8_wr = float(metrics.get("ante8_win_rate", 0.0) or 0.0)
    legal_rate = float(metrics.get("legal_action_rate", 0.0) or 0.0)

    neutral_ppl_val = (
        float(neutral["perplexity"])
        if neutral is not None and neutral.get("perplexity") is not None
        else None
    )
    kl_val = (
        float(neutral["mean_kl_from_stock"])
        if neutral is not None and neutral.get("mean_kl_from_stock") is not None
        else None
    )
    lang_gate = str(lang_gate_obj.get("verdict") or "SKIPPED")

    ckpt_path = run_meta.get("checkpoint_path")
    ckpt_str = str(ckpt_path) if ckpt_path else None

    return {
        "run_id": run_id,
        "suite": suite,
        "arith_mean": arith_str,
        "arith_mean_float": arith_float,
        "arith_mean_log10": round(arith_log10, 4),
        "log10_mean": round(log10_mean, 4),
        "geo_mean": geo_mean_str,
        "p50": p50_float,
        "p50_str": format_decimal_exact(p50_dec),
        "max_hand": max_hand_str,
        "ante8_wr": round(ante8_wr, 6),
        "legal_rate": round(legal_rate, 6),
        "neutral_ppl": round(neutral_ppl_val, 4) if neutral_ppl_val is not None else None,
        "kl_vs_stock": round(kl_val, 6) if kl_val is not None else None,
        "lang_gate": lang_gate,
        "overseer_pass": overseer_pass,
        "checkpoint_path": ckpt_str,
        # Useful companion metadata
        "n_seeds": int(metrics.get("n_seeds", run_meta.get("n_seeds", 0)) or 0),
        "deck": str(run_meta.get("deck") or "b_red"),
        "stake": int(run_meta.get("stake", 1) or 1),
        "naneinf_count": int(metrics.get("naneinf_count", 0) or 0),
        "mean_ante": round(float(metrics.get("mean_ante", 0.0) or 0.0), 3),
        "max_ante": int(metrics.get("max_ante", 0) or 0),
        "overseer_flags_total": int(overseer_flags) if overseer_flags is not None else None,
        "timestamp_utc": str(run_meta.get("timestamp_utc") or ""),
        "summary_path": str(summary_path),
        "overseer_report_path": audit_path_str,
        "_sort_arith_dec": arith_dec,
        "_sort_max_dec": max_dec,
    }


def _entry_sort_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    """Exact Decimal(prec=60) descending sort key with clean deterministic tie-breakers."""
    arith_dec: Decimal = entry["_sort_arith_dec"]
    max_dec: Decimal = entry["_sort_max_dec"]
    return (
        -arith_dec,
        -float(entry.get("log10_mean", 0.0)),
        -max_dec,
        -float(entry.get("ante8_wr", 0.0)),
        -float(entry.get("legal_rate", 0.0)),
        str(entry.get("run_id", "")),
    )


def _strip_internal_fields(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Scoreboard Builder & Markdown Renderer
# ---------------------------------------------------------------------------
def build_campaign_scoreboard(
    results_dir: str | Path = PROJECT_ROOT / "results",
    audits_dir: str | Path = PROJECT_ROOT / "audits",
    *,
    deduplicate_run_id: bool = True,
) -> dict[str, Any]:
    """Scan evaluation artifacts and construct the structured campaign scoreboard dict."""
    res_root = Path(results_dir)
    aud_root = Path(audits_dir)

    summary_files = discover_summary_files(res_root)
    audits_index = discover_overseer_reports(audits_dir=aud_root, results_dir=res_root)

    raw_entries: list[dict[str, Any]] = []
    for sp in summary_files:
        row = parse_run_entry(sp, audits_index, aud_root, res_root)
        if row is not None:
            raw_entries.append(row)

    if deduplicate_run_id:
        by_id: dict[str, dict[str, Any]] = {}
        for row in raw_entries:
            rid = row["run_id"]
            if rid not in by_id:
                by_id[rid] = row
            else:
                # Prefer newer timestamp_utc, then newer file mtime
                prev = by_id[rid]
                t_new = row.get("timestamp_utc") or ""
                t_old = prev.get("timestamp_utc") or ""
                if t_new > t_old:
                    by_id[rid] = row
                elif t_new == t_old:
                    try:
                        if Path(row["summary_path"]).stat().st_mtime > Path(prev["summary_path"]).stat().st_mtime:
                            by_id[rid] = row
                    except OSError:
                        pass
        entries = list(by_id.values())
    else:
        entries = raw_entries

    grouped_raw: dict[str, list[dict[str, Any]]] = {s: [] for s in SUITE_ORDER}
    for row in entries:
        suite = row["suite"] if row["suite"] in grouped_raw else "custom"
        grouped_raw[suite].append(row)

    suites_out: dict[str, list[dict[str, Any]]] = {}
    champions: dict[str, dict[str, Any] | None] = {}
    for suite in SUITE_ORDER:
        sorted_rows = sorted(grouped_raw[suite], key=_entry_sort_key)
        clean_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(sorted_rows, start=1):
            rec = _strip_internal_fields(r)
            rec["rank"] = idx
            clean_rows.append(rec)
        suites_out[suite] = clean_rows
        # Champion = top-ranked run that passed Overseer & wasn't REJECTed on language gate (fallback to #1)
        eligible = [
            r for r in clean_rows if r.get("overseer_pass") is not False and r.get("lang_gate") != "REJECT"
        ]
        champions[suite] = eligible[0] if eligible else (clean_rows[0] if clean_rows else None)

    return {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "results_dir": str(res_root),
        "audits_dir": str(aud_root),
        "total_runs": sum(len(v) for v in suites_out.values()),
        "suite_counts": {s: len(suites_out[s]) for s in SUITE_ORDER},
        "champions": champions,
        "suites": suites_out,
    }


def render_scoreboard_markdown(scoreboard: dict[str, Any]) -> str:
    """Render structured campaign scoreboard as crisp GitHub-Flavored Markdown tables."""
    lines: list[str] = [
        "# Qwen/Qwen3.5-2B Balatro High-Score Campaign Scoreboard",
        "",
        f"- **Generated (UTC):** `{scoreboard.get('generated_utc', '')}`",
        f"- **Total Audited Runs:** `{scoreboard.get('total_runs', 0)}`",
        f"- **Results Root:** `{scoreboard.get('results_dir', '')}`",
        "",
    ]

    suites: dict[str, list[dict[str, Any]]] = scoreboard.get("suites", {})
    any_suite_printed = False

    for suite in SUITE_ORDER:
        rows = suites.get(suite, [])
        if not rows:
            continue
        any_suite_printed = True
        suite_title = SEED_SUITES[suite]["name"] if suite in SEED_SUITES else "Custom / Cold Judge Suites"
        lines.append(f"## Suite: `{suite}` ({suite_title} | {len(rows)} run{'s' if len(rows) != 1 else ''})")
        lines.append("")
        lines.append(
            "| Rank | Run ID | Arith Mean (Exact) | Log10 Mean | Geo Mean | p50 | Max Hand | "
            "A8 WR | Legal | Neutral PPL | KL vs Stock | Lang Gate | Overseer | Checkpoint |"
        )
        lines.append(
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|"
        )
        for r in rows:
            ov = r.get("overseer_pass")
            ov_str = "PASS" if ov is True else ("FAIL" if ov is False else "?")
            arith_cell = _format_score_cell(r.get("arith_mean"))
            geo_cell = _format_score_cell(r.get("geo_mean"))
            p50_cell = _format_score_cell(r.get("p50_str", r.get("p50")))
            max_cell = _format_score_cell(r.get("max_hand"))
            lines.append(
                f"| {r['rank']} | `{r['run_id']}` | `{arith_cell}` | {_format_float(r.get('log10_mean'), 3)} | "
                f"`{geo_cell}` | `{p50_cell}` | `{max_cell}` | "
                f"{_format_pct(r.get('ante8_wr'), 1)} | {_format_pct(r.get('legal_rate'), 1)} | "
                f"{_format_float(r.get('neutral_ppl'), 3)} | {_format_float(r.get('kl_vs_stock'), 5)} | "
                f"**{r.get('lang_gate', 'SKIPPED')}** | **{ov_str}** | `{_short_checkpoint(r.get('checkpoint_path'))}` |"
            )
        lines.append("")

    if not any_suite_printed:
        lines.append("_No evaluation `summary.json` files found yet._")
        lines.append("")

    return "\n".join(lines)


def write_campaign_scoreboard(
    results_dir: str | Path = PROJECT_ROOT / "results",
    audits_dir: str | Path = PROJECT_ROOT / "audits",
    *,
    out_json: str | Path | None = None,
    out_md: str | Path | None = None,
    deduplicate_run_id: bool = True,
) -> tuple[dict[str, Any], str, Path, Path]:
    """Build scoreboard and write both JSON and Markdown artifacts."""
    res_root = Path(results_dir)
    scoreboard = build_campaign_scoreboard(
        results_dir=res_root,
        audits_dir=audits_dir,
        deduplicate_run_id=deduplicate_run_id,
    )
    md_text = render_scoreboard_markdown(scoreboard)

    json_path = Path(out_json) if out_json is not None else (res_root / "campaign_scoreboard.json")
    md_path = Path(out_md) if out_md is not None else (res_root / "campaign_scoreboard.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(
        json.dumps(scoreboard, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    return scoreboard, md_text, json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Aggregate Balatro High-Score campaign results and Overseer audits into a ranked scoreboard."
    )
    ap.add_argument(
        "--results-dir",
        type=str,
        default=str(PROJECT_ROOT / "results"),
        help="Root results directory to scan recursively for summary.json",
    )
    ap.add_argument(
        "--audits-dir",
        type=str,
        default=str(PROJECT_ROOT / "audits"),
        help="Root audits directory to scan recursively for overseer_report.json",
    )
    ap.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Output JSON path (default: <results-dir>/campaign_scoreboard.json)",
    )
    ap.add_argument(
        "--out-md",
        type=str,
        default=None,
        help="Output Markdown path (default: <results-dir>/campaign_scoreboard.md)",
    )
    ap.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep multiple summary.json entries sharing the same run_id",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress printing the Markdown scoreboard to stdout",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _, md_text, json_path, md_path = write_campaign_scoreboard(
        results_dir=args.results_dir,
        audits_dir=args.audits_dir,
        out_json=args.out_json,
        out_md=args.out_md,
        deduplicate_run_id=not bool(args.keep_duplicates),
    )
    if not args.quiet:
        print(md_text)
        print(f"[campaign_board] Wrote JSON -> {json_path}")
        print(f"[campaign_board] Wrote MD   -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Overnight Orchestrator for Blocks A -> B -> C on local RTX 5070 (8 GB VRAM).

Safety features:
  1. Checks `nvidia-smi` VRAM before launch; aborts if >1500 MiB is already in use (unless `--force`)
     so Windows WDDM never spills into slow system RAM.
  2. Sets `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`.
  3. Redirects each block's full verbose output to `results/logs/block_{a,b,c}.log` (tiny terminal stdout).
  4. Writes a clean markdown summary `results/MORNING_REPORT.md` once complete.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from common import PROJECT_ROOT, RESULTS_ROOT


def check_gpu_free_vram(max_used_mib: int = 1500) -> tuple[bool, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        name, used, total, temp = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
        ok = used <= max_used_mib
        return ok, f"{name}: {used}/{total} MiB used ({temp}C)"
    except Exception as exc:
        return False, f"nvidia-smi check failed: {exc}"


def run_step(label: str, cmd: list[str], log_path: Path, env: dict[str, str]) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[overnight] START {label} -> log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
    dt = time.perf_counter() - t0
    print(f"[overnight] END   {label} (rc={proc.returncode}, {dt/60.0:.1f} min)", flush=True)
    return int(proc.returncode), dt


def write_morning_report(out_path: Path, timings: dict[str, float]) -> None:
    lines: list[str] = [
        "# Grad-OT + Balatro WSP Overnight Report",
        "",
        f"Total wall time: {sum(timings.values())/60.0:.1f} min",
        "",
    ]

    # Block A
    a_json = RESULTS_ROOT / "block_a_exp6" / "block_a_exp6_results.json"
    if a_json.exists():
        a = json.loads(a_json.read_text(encoding="utf-8"))
        lines += [
            "## Block A: Exp-6 Pure-WSP Baseline",
            f"- Best config: `{a.get('best_label')}` | Wall: {a.get('total_wall_sec', 0)/60.0:.1f} min",
            "",
            "| Arm | Gate | PPL | KL | BG Clear | FR (fallback) | FR Legal | FR (terminate) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in a.get("eval_rows", []):
            bg = row.get("suites", {}).get("blind_gym_fallback", {}).get("skill", {}).get("blind_clear_rate", 0.0)
            fr_fb = row.get("suites", {}).get("full_run_fallback", {}).get("skill", {}).get("mean_blinds_beaten", 0.0)
            fr_lg = row.get("suites", {}).get("full_run_fallback", {}).get("tool_use", {}).get("legal_action_rate", 0.0)
            fr_tm = row.get("suites", {}).get("full_run_terminate", {}).get("skill", {}).get("mean_blinds_beaten", 0.0)
            lines.append(
                f"| `{row['label']}` | {row['kill_gate']['status']} | {row['neutral_ppl']:.3f} | "
                f"{row['neutral_kl']:.5f} | {100*bg:.1f}% | {fr_fb:.2f} | {100*fr_lg:.1f}% | {fr_tm:.2f} |"
            )
        lines.append("")

    # Block B
    b_json = RESULTS_ROOT / "block_b_stage0" / "block_b_stage0_results.json"
    if b_json.exists():
        b = json.loads(b_json.read_text(encoding="utf-8"))
        gate = b.get("ot_gate", {})
        lines += [
            "## Block B (Stage 0): Out-of-Sample OT Geometry & Gate",
            f"- **Verdict:** `{gate.get('verdict')}` (passed=`{gate.get('gate_passed')}`)",
            f"- Best OT scorer: `{gate.get('best_ot_scorer')}` OOF AUROC = `{gate.get('best_ot_oof_auroc')}`",
            f"- Linear Mean-Diff OOF AUROC = `{gate.get('linear_mean_diff_oof_auroc')}` (gain = `{gate.get('gain_vs_linear_mean_diff'):+.4f}`)",
            f"- Ridge Probe OOF AUROC = `{gate.get('ridge_probe_oof_auroc')}`",
            f"- Best Hidden-State OOF AUROC = `{gate.get('best_hidden_oof_auroc')}` (gain = `{gate.get('gain_vs_hidden'):+.4f}`)",
            f"- Best OT length correlation `r_len` = `{gate.get('best_ot_corr_len')}`",
            "",
        ]

    # Block C
    c_json = RESULTS_ROOT / "block_c_stage1" / "block_c_stage1_results.json"
    if c_json.exists():
        c = json.loads(c_json.read_text(encoding="utf-8"))
        lines += [
            "## Block C (Stage 1): 5-Arm Norm-Matched 1-Shot Weight Edits",
            f"- Chosen matched `rel_norm`: `{c.get('chosen_rel_norm')}` | Wall: {c.get('total_wall_sec', 0)/60.0:.1f} min",
            "",
            "### Dev Set (50 Seeds: 10000..10049)",
            "| Arm | Gate | PPL | KL | BG Clear | FR (fb) | FR (term) | Diff vs Base (95% CI, fb) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for nm, res in c.get("dev_results", {}).items():
            bg = res["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"]
            fr_fb = res["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"]
            fr_tm = res["suites"]["full_run_terminate"]["skill"]["mean_blinds_beaten"]
            st = c.get("dev_paired_stats", {}).get(nm, {}).get("vs_blind_base_fb", {})
            ci_str = f"{st.get('mean_diff', 0):+.2f} [{st.get('ci_lo', 0):+.2f}, {st.get('ci_hi', 0):+.2f}] (p={st.get('wilcoxon_p', 1):.3f})"
            lines.append(
                f"| `{nm}` | {res['kill_gate']['status']} | {res['neutral_ppl']:.3f} | {res['neutral_kl']:.5f} | "
                f"{100*bg:.1f}% | {fr_fb:.2f} | {fr_tm:.2f} | {ci_str} |"
            )

        lines += [
            "",
            "### Quarantined Cold Set (50 Seeds: 50000..50049, Single Shot)",
            "| Arm | Gate | BG Clear | FR (fb) | FR (term) | Diff vs Base (95% CI, fb) |",
            "| :--- | :---: | ---: | ---: | ---: | :--- |",
        ]
        for nm, res in c.get("cold_results", {}).items():
            bg = res["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"]
            fr_fb = res["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"]
            fr_tm = res["suites"]["full_run_terminate"]["skill"]["mean_blinds_beaten"]
            st = c.get("cold_paired_stats", {}).get(nm, {}).get("vs_blind_base_fb")
            ci_str = (
                f"{st['mean_diff']:+.2f} [{st['ci_lo']:+.2f}, {st['ci_hi']:+.2f}] (p={st['wilcoxon_p']:.3f})"
                if st
                else "reference"
            )
            lines.append(
                f"| `{nm}` | {res['kill_gate']['status']} | {100*bg:.1f}% | {fr_fb:.2f} | {fr_tm:.2f} | {ci_str} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[overnight] Wrote report -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Blocks A -> B -> C overnight on local RTX 5070")
    ap.add_argument("--force", action="store_true", help="Skip GPU free-VRAM pre-check")
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--skip-c", action="store_true")
    args = ap.parse_args()

    ok, msg = check_gpu_free_vram(max_used_mib=1500)
    print(f"[overnight] GPU check: {msg}", flush=True)
    if (not ok) and (not args.force):
        print("[overnight] ABORT: GPU has >1500 MiB already in use. Pause other GPU apps or pass --force.", flush=True)
        sys.exit(2)

    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    env["PYTHONUNBUFFERED"] = "1"
    py = sys.executable
    logs_dir = RESULTS_ROOT / "logs"
    timings: dict[str, float] = {}

    if not args.skip_a:
        rc, dt = run_step("Block A (Exp-6 Pure-WSP)", [py, "src/run_block_a_exp6.py"], logs_dir / "block_a.log", env)
        timings["block_a"] = dt
        if rc != 0:
            print(f"[overnight] Block A failed (rc={rc}); check {logs_dir / 'block_a.log'}", flush=True)
            sys.exit(rc)

    if not args.skip_b:
        rc, dt = run_step("Block B (Stage 0 OT Diagnostic)", [py, "src/run_block_b_stage0_diagnostic.py"], logs_dir / "block_b.log", env)
        timings["block_b"] = dt
        if rc != 0:
            print(f"[overnight] Block B failed (rc={rc}); check {logs_dir / 'block_b.log'}", flush=True)
            sys.exit(rc)

    if not args.skip_c:
        rc, dt = run_step("Block C (Stage 1 Norm-Matched Edits)", [py, "src/run_block_c_stage1_edits.py"], logs_dir / "block_c.log", env)
        timings["block_c"] = dt
        if rc != 0:
            print(f"[overnight] Block C failed (rc={rc}); check {logs_dir / 'block_c.log'}", flush=True)
            sys.exit(rc)

    write_morning_report(RESULTS_ROOT / "MORNING_REPORT.md", timings)


if __name__ == "__main__":
    main()

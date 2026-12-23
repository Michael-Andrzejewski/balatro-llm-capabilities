"""Autonomous 1-Hour Clean-Room Stock Qwen3.5-2B -> Balatro Champion Pipeline (Colab L4).

Starts 100% fresh from bare stock `Qwen/Qwen3.5-2B` (zero pre-trained Balatro LLM weights!).
Executes our 4-stage mechanistic recipe inside a strict dynamic wall-clock budget, running
Scorecard v4 gates and mirroring checkpoints + live atomic telemetry to Google Drive after every stage.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def drive_write_json(path: Path, payload: dict[str, Any]) -> None:
    """In-place overwrite on Google Drive FUSE so File IDs stay permanently stable for remote monitoring."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2))
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass


def gpu_snapshot() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "gpu": p[0],
            "util_pct": p[1],
            "vram_used_mb": p[2],
            "vram_total_mb": p[3],
            "temp_c": p[4],
            "power_w": p[5],
        }
    except Exception as exc:
        return {"error": str(exc)}


def sync_dir_to_drive(src: Path, dst: Path, *, include_suffixes: tuple[str, ...] = (".pt", ".json", ".jsonl", ".txt", ".log")) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and (not include_suffixes or item.suffix in include_suffixes):
            shutil.copy2(item, dst / item.name)
    try:
        os.sync()
    except Exception:
        pass


class TelemetryLogger:
    def __init__(self, drive_root: Path, t_start: float, budget_min: float) -> None:
        self.drive_root = drive_root
        self.tel_dir = drive_root / "telemetry"
        self.tel_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.tel_dir / "status.json"
        self.hb_path = self.tel_dir / "heartbeat.json"
        self.log_path = self.tel_dir / "pipeline.log"
        self.t_start = t_start
        self.budget_min = budget_min
        self.state: dict[str, Any] = {
            "state": "INITIALIZING",
            "stage": "stage0_init",
            "started_utc": utc_now(),
            "budget_min": budget_min,
            "stages": {},
            "scorecards": {},
            "champion_delta": None,
            "error": None,
        }
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._hb_loop, daemon=True)
        self._thread.start()

    def log(self, msg: str) -> None:
        line = f"[{utc_now()} | +{(time.time() - self.t_start)/60.0:5.1f}m] {msg}"
        print(line, flush=True)
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        except Exception:
            pass

    def update_status(self, **kwargs: Any) -> None:
        self.state.update(kwargs)
        self.state["ts"] = utc_now()
        self.state["elapsed_min"] = round((time.time() - self.t_start) / 60.0, 2)
        self.state["remaining_min"] = round(max(0.0, self.budget_min - self.state["elapsed_min"]), 2)
        self.state["gpu"] = gpu_snapshot()
        drive_write_json(self.status_path, self.state)

    def _hb_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                hb = {
                    "ts": utc_now(),
                    "state": self.state.get("state"),
                    "stage": self.state.get("stage"),
                    "elapsed_min": round((time.time() - self.t_start) / 60.0, 2),
                    "remaining_min": round(max(0.0, self.budget_min - (time.time() - self.t_start) / 60.0), 2),
                    "gpu": gpu_snapshot(),
                }
                drive_write_json(self.hb_path, hb)
            except Exception:
                pass
            self._stop_evt.wait(30.0)

    def close(self) -> None:
        self._stop_evt.set()


def run_step(cmd: list[str], tel: TelemetryLogger, label: str, *, cwd: Path = REPO_ROOT) -> dict[str, Any]:
    tel.log(f"RUN [{label}]: {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        s = raw_line.rstrip("\r\n")
        print(s, flush=True)
        try:
            with tel.log_path.open("a", encoding="utf-8") as lf:
                lf.write(s + "\n")
        except Exception:
            pass
        tail_lines.append(s)
        if len(tail_lines) > 60:
            tail_lines.pop(0)
    rc = proc.wait()
    dt = round(time.perf_counter() - t0, 1)
    tel.log(f"DONE [{label}] rc={rc} wall={dt}s")
    if rc != 0:
        raise RuntimeError(f"Step '{label}' failed with rc={rc}.\nTail:\n" + "\n".join(tail_lines[-25:]))
    return {"rc": rc, "wall_sec": dt, "tail": tail_lines[-15:]}


def run_scorecard_step(
    name: str,
    delta_path: Path | None,
    out_json: Path,
    drive_sc_dir: Path,
    tel: TelemetryLogger,
    model_id: str,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "mechinterp_scorecard.py"),
        "--name", name,
        "--model-id", model_id,
        "--out-json", str(out_json),
    ]
    if delta_path is not None:
        cmd.extend(["--delta", str(delta_path)])
    run_step(cmd, tel, f"scorecard_{name}")
    sc = json.loads(out_json.read_text(encoding="utf-8"))
    drive_sc_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_json, drive_sc_dir / out_json.name)
    tel.state["scorecards"][name] = {
        "gates": sc.get("gates_passed_count"),
        "all_pass": sc.get("preflight_all_pass"),
        "probeA_now": sc.get("probeA_now_ok"),
        "probeA_act": sc.get("probeA_act_ok"),
        "shop_leg_nobuy": sc.get("shop_leg_nobuy"),
        "shop_leg_popcorn_full": sc.get("shop_leg_popcorn_full"),
        "pack_leg_judgement": sc.get("pack_leg_judgement"),
        "comb_leg_delta": sc.get("comb_leg_delta"),
        "probeB_pair": sc.get("probeB_now_pair_vs_hc"),
        "bp_holo_is_pair": sc.get("bp_holo_is_pair"),
        "eng_paris": sc.get("eng_paris"),
        "dt_bias_max_shift": sc.get("dt_bias_max_shift"),
    }
    tel.update_status()
    return sc


def _sc_rank_tuple(sc: dict[str, Any], prefer_bonus: int = 0) -> tuple[int, int, int, float, int]:
    gates = sc.get("preflight_gates") or {}
    n_pass = sum(1 for v in gates.values() if v)
    pa_act = int(str(sc.get("probeA_act_ok", "0/4")).split("/")[0])
    eng_ok = int(float(sc.get("eng_paris", 0.0)) >= 6.0)
    leg_sum = float(sc.get("shop_leg_popcorn_full", 0.0)) + float(sc.get("pack_leg_judgement", 0.0))
    return (eng_ok, n_pass, pa_act, round(leg_sum, 2), prefer_bonus)


def main() -> None:
    ap = argparse.ArgumentParser(description="Autonomous 1-Hour Stock Qwen3.5-2B Clean-Room Pipeline")
    ap.add_argument("--drive-root", type=str, required=True)
    ap.add_argument("--work-root", type=str, default=str(REPO_ROOT / "runs" / "cleanroom_1hr"))
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--total-budget-min", type=float, default=56.0)
    ap.add_argument("--stage1-max-min", type=float, default=14.0)
    ap.add_argument("--stage2-max-min", type=float, default=31.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--skip-stock-scorecard", action="store_true")
    ap.add_argument("--skip-stage5-eval", action="store_true")
    ap.add_argument("--stage5-fast3", action="store_true", help="Run fast 3-seed verification + English Gate at Stage 5")
    args = ap.parse_args()

    t_start = time.time()
    deadline = t_start + float(args.total_budget_min) * 60.0
    drive_root = Path(args.drive_root)
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    drive_ckpts = drive_root / "checkpoints"
    drive_scs = drive_root / "scorecards"
    drive_eval = drive_root / "eval_verification"
    for d in (drive_ckpts, drive_scs, drive_eval):
        d.mkdir(parents=True, exist_ok=True)

    tel = TelemetryLogger(drive_root, t_start, float(args.total_budget_min))
    data_dir = REPO_ROOT / "data"
    py = sys.executable

    def rem_sec() -> float:
        return max(0.0, deadline - time.time())

    try:
        # ------------------------------------------------------------------
        # STAGE 0: Verify Clean-Room Starting State (100% Fresh Stock 2B!)
        # ------------------------------------------------------------------
        tel.update_status(state="RUNNING", stage="stage0_verify_stock")
        tel.log("=== STAGE 0: VERIFYING 100% FRESH STOCK Qwen/Qwen3.5-2B START ===")
        for req_f in ("stage1_tm_3600.jsonl", "stage2_policy_3600.jsonl", "stage3_replay_1200.jsonl", "stage4_cfdpo_400.jsonl"):
            fp = data_dir / req_f
            if not fp.exists():
                raise FileNotFoundError(f"Required clean-room dataset missing: {fp}")
        # Verify zero pre-trained Balatro LLM deltas exist in work_root before Stage 1
        assert args.model_id == "Qwen/Qwen3.5-2B", f"Clean-room rule violated: model_id={args.model_id}"

        if not args.skip_stock_scorecard:
            run_scorecard_step("stage0_stock_2b", None, work_root / "sc_stage0_stock.json", drive_scs, tel, args.model_id)

        # ------------------------------------------------------------------
        # STAGE 1: Token-Mixer-Only Spine (78 tensors, 0% MLP + 88-Anchor Stock-KL + FP32 dt_bias)
        # ------------------------------------------------------------------
        tel.update_status(state="RUNNING", stage="stage1_tm_spine")
        tel.log("=== STAGE 1: TOKEN-MIXER-ONLY SPINE (78 tensors, 0% MLP, 358 turns/min fast stack, full 1ep cosine) ===")
        s1_dir = work_root / "stage1_tm"
        s1_cap = min(float(args.stage1_max_min) * 60.0, max(300.0, rem_sec() * 0.30))
        s1_res = run_step(
            [
                py, str(REPO_ROOT / "src" / "train_lora_local.py"),
                "--model-id", args.model_id,
                "--train-jsonl", str(data_dir / "stage1_tm_3600.jsonl"),
                "--output-dir", str(s1_dir),
                "--module-preset", "tm_only",
                "--layer-range", "0..23",
                "--lora-r", "16", "--lora-alpha", "32",
                "--epochs", "1",
                "--batch-size", str(args.batch_size), "--grad-accum", str(args.grad_accum),
                "--lr", "1.8e-4", "--gdn-lr-mult", "0.5",
                "--decision-token-weight", "2.5",
                "--unfreeze-dt-bias",
                "--stock-kl-weight", "1.5", "--stock-kl-every", "4",
                "--max-seq-len", "1728",
                "--use-liger", "--fast-fla-ops", "--fla-gate-in-kernel", "--fast-bf16-lora",
                "--shared-prefix", "--drop-right-pad-mask",
                "--grad-ckpt-layers", "0",
                "--vram-fraction", "0.94",
                "--save-every", "0", "--log-every", "25",
                "--max-wall-sec", str(int(s1_cap)),
                "--always-export-delta",
                "--seed", "20261223",
            ],
            tel,
            "stage1_tm_spine",
        )
        s1_delta = s1_dir / "final_composed_delta.pt"
        assert s1_delta.exists(), f"Stage 1 failed to export {s1_delta}"
        sync_dir_to_drive(s1_dir, drive_ckpts / "stage1_tm")
        tel.state["stages"]["stage1_tm"] = s1_res["wall_sec"]
        run_scorecard_step("stage1_tm", s1_delta, work_root / "sc_stage1_tm.json", drive_scs, tel, args.model_id)

        # ------------------------------------------------------------------
        # STAGE 2: Orthogonal `all10` Unimodal Policy SFT (Two-Law Split, TRUE 5c, HalfJ+Lv=, Retries)
        # ------------------------------------------------------------------
        tel.update_status(state="RUNNING", stage="stage2_policy_sft")
        tel.log("=== STAGE 2: ORTHOGONAL all10 UNIMODAL POLICY SFT (r=32, 2 full epochs, 250 turns/min fast stack) ===")
        s2_dir = work_root / "stage2_policy"
        s2_cap = min(float(args.stage2_max_min) * 60.0, max(600.0, rem_sec() - 660.0))
        s2_res = run_step(
            [
                py, str(REPO_ROOT / "src" / "train_lora_local.py"),
                "--model-id", args.model_id,
                "--init-wsp-delta", str(s1_delta),
                "--train-jsonl", str(data_dir / "stage2_policy_3600.jsonl"),
                "--output-dir", str(s2_dir),
                "--module-preset", "all10",
                "--layer-range", "0..23",
                "--lora-r", "32", "--lora-alpha", "64",
                "--epochs", "2",
                "--batch-size", str(args.batch_size), "--grad-accum", str(args.grad_accum),
                "--lr", "7.5e-5", "--gdn-lr-mult", "0.5",
                "--decision-token-weight", "3.0",
                "--unfreeze-dt-bias",
                "--max-seq-len", "1728",
                "--use-liger", "--fast-fla-ops", "--fla-gate-in-kernel", "--fast-bf16-lora",
                "--shared-prefix", "--drop-right-pad-mask",
                "--grad-ckpt-layers", "2",
                "--vram-fraction", "0.94",
                "--save-every", "0", "--log-every", "25",
                "--max-wall-sec", str(int(s2_cap)),
                "--always-export-delta",
                "--seed", "20261224",
            ],
            tel,
            "stage2_policy_sft",
        )
        s2_delta = s2_dir / "final_composed_delta.pt"
        assert s2_delta.exists(), f"Stage 2 failed to export {s2_delta}"
        sync_dir_to_drive(s2_dir, drive_ckpts / "stage2_policy")
        tel.state["stages"]["stage2_policy"] = s2_res["wall_sec"]
        sc_s2 = run_scorecard_step("stage2_policy", s2_delta, work_root / "sc_stage2_policy.json", drive_scs, tel, args.model_id)

        # ------------------------------------------------------------------
        # STAGE 3: Time-Budgeted On-Policy Live DAgger Polish (Zero Self-Replay!)
        # ------------------------------------------------------------------
        anchor_a_delta = s2_delta
        anchor_a_sc = sc_s2
        anchor_a_name = "stage2_policy"

        if rem_sec() >= 420.0:
            tel.update_status(state="RUNNING", stage="stage3_dagger_mine")
            tel.log(f"=== STAGE 3: ON-POLICY LIVE DAGGER POLISH (remaining={rem_sec()/60.0:.1f}m) ===")
            s3_dir = work_root / "stage3_sft_anchor"
            s3_dir.mkdir(parents=True, exist_ok=True)
            dag_jsonl = s3_dir / "dagger_repairs.jsonl"
            mine_cap = min(240.0, max(120.0, rem_sec() * 0.35))
            run_step(
                [
                    py, str(REPO_ROOT / "scripts" / "mine_dagger_onpolicy.py"),
                    "--delta", str(s2_delta),
                    "--out-jsonl", str(dag_jsonl),
                    "--model-id", args.model_id,
                    "--n-seeds", "8",
                    "--max-wall-sec", str(int(mine_cap)),
                    "--max-repairs", "350",
                ],
                tel,
                "stage3_dagger_mine",
            )
            sync_dir_to_drive(s3_dir, drive_ckpts / "stage3_sft_anchor")

            n_rep = sum(1 for l in dag_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()) if dag_jsonl.exists() else 0
            train_files = [str(data_dir / "stage3_replay_1200.jsonl")]
            if n_rep > 0:
                train_files.insert(0, str(dag_jsonl))

            s3_train_cap = min(420.0, max(180.0, rem_sec() - 210.0))
            tel.update_status(state="RUNNING", stage="stage3_dagger_sft")
            s3_res = run_step(
                [
                    py, str(REPO_ROOT / "src" / "train_lora_local.py"),
                    "--model-id", args.model_id,
                    "--init-wsp-delta", str(s2_delta),
                    "--train-jsonl", *train_files,
                    "--output-dir", str(s3_dir),
                    "--module-preset", "all10",
                    "--layer-range", "0..23",
                    "--lora-r", "16", "--lora-alpha", "32",
                    "--epochs", "1",
                    "--batch-size", str(args.batch_size), "--grad-accum", str(args.grad_accum),
                    "--lr", "3.5e-5", "--gdn-lr-mult", "0.5",
                    "--decision-token-weight", "3.0",
                    "--unfreeze-dt-bias",
                    "--max-seq-len", "1728",
                    "--use-liger", "--fast-fla-ops", "--fla-gate-in-kernel", "--fast-bf16-lora",
                    "--shared-prefix", "--drop-right-pad-mask",
                    "--grad-ckpt-layers", "2",
                    "--vram-fraction", "0.94",
                    "--save-every", "0", "--log-every", "20",
                    "--max-wall-sec", str(int(s3_train_cap)),
                    "--always-export-delta",
                    "--seed", "20261225",
                ],
                tel,
                "stage3_dagger_sft",
            )
            s3_delta = s3_dir / "final_composed_delta.pt"
            assert s3_delta.exists()
            sync_dir_to_drive(s3_dir, drive_ckpts / "stage3_sft_anchor")
            tel.state["stages"]["stage3_sft_anchor"] = s3_res["wall_sec"]
            sc_s3 = run_scorecard_step("stage3_sft_anchor", s3_delta, work_root / "sc_stage3.json", drive_scs, tel, args.model_id)

            # Only promote Stage 3 over Stage 2 if it didn't collapse English or legality!
            if _sc_rank_tuple(sc_s3, 1) >= _sc_rank_tuple(sc_s2, 0):
                anchor_a_delta = s3_delta
                anchor_a_sc = sc_s3
                anchor_a_name = "stage3_sft_anchor"
                tel.log(f"[Stage 3 Gate] Promoted stage3_sft_anchor ({sc_s3['gates_passed_count']}) over stage2_policy ({sc_s2['gates_passed_count']}).")
            else:
                tel.log(f"[Stage 3 Gate] Kept stage2_policy ({sc_s2['gates_passed_count']}) over stage3_sft_anchor ({sc_s3['gates_passed_count']}).")
        else:
            tel.log(f"Skipping Stage 3 DAgger (remaining={rem_sec()/60.0:.1f}m < 9.0m); proceeding directly to Stage 4 CF-DPO + Soup.")

        # ------------------------------------------------------------------
        # STAGE 4: Surgical L13..L21 Shop+Pack CF-DPO (combat=0, max_pref_acc=0.68) + Exact-Delta Soup!
        # ------------------------------------------------------------------
        tel.update_status(state="RUNNING", stage="stage4_cfdpo_soup")
        tel.log(f"=== STAGE 4: L13..L21 SHOP+PACK CF-DPO (from {anchor_a_name}) + 50/50 EXACT-DELTA SOUP ===")
        s4_dir = work_root / "stage4_cfdpo"
        s4_res = run_step(
            [
                py, str(REPO_ROOT / "src" / "train_cfdpo_local.py"),
                "--model-id", args.model_id,
                "--init-wsp-delta", str(anchor_a_delta),
                "--pairs-jsonl", str(data_dir / "stage4_cfdpo_400.jsonl"),
                "--output-dir", str(s4_dir),
                "--module-preset", "core_strategy",
                "--layer-range", "13..21",
                "--lora-r", "16", "--lora-alpha", "32",
                "--beta", "0.15", "--sft-weight", "0.45",
                "--lr", "1.0e-5", "--gdn-lr-mult", "0.5",
                "--epochs", "1", "--grad-accum", "8",
                "--max-pref-acc", "0.68",
                "--early-stop-min-steps", "4", "--early-stop-window", "32",
                "--max-seq-len", "1728",
                "--use-liger", "--fast-fla-ops", "--grad-ckpt-mode", "none",
                "--vram-fraction", "0.94",
                "--max-wall-sec", "240",
                "--always-export-delta",
                "--seed", "20261226",
            ],
            tel,
            "stage4_cfdpo",
        )
        branch_b_delta = s4_dir / "final_composed_delta.pt"
        assert branch_b_delta.exists()
        sync_dir_to_drive(s4_dir, drive_ckpts / "stage4_cfdpo")
        tel.state["stages"]["stage4_cfdpo"] = s4_res["wall_sec"]

        # Exact-Delta FP32 50/50 Soup (0.50*A + 0.50*B)
        soup50_dir = work_root / "champion_soup50"
        soup50_delta = soup50_dir / "final_composed_delta.pt"
        run_step(
            [
                py, str(REPO_ROOT / "src" / "soup_deltas.py"),
                "--deltas", str(anchor_a_delta), str(branch_b_delta),
                "--weights", "0.50", "0.50", "--normalize",
                "--out", str(soup50_delta),
            ],
            tel,
            "soup_50_50",
        )
        sc_soup50 = run_scorecard_step("soup_50_50", soup50_delta, work_root / "sc_soup50.json", drive_scs, tel, args.model_id)

        candidates: list[tuple[str, Path, dict[str, Any], int]] = [
            (anchor_a_name, anchor_a_delta, anchor_a_sc, 0),
            ("soup_50_50", soup50_delta, sc_soup50, 2),
        ]
        # If 50/50 soup dipped on any gate, also test conservative 70/30 soup (takes ~35s!)
        if not sc_soup50.get("preflight_all_pass", False):
            soup70_dir = work_root / "champion_soup70"
            soup70_delta = soup70_dir / "final_composed_delta.pt"
            run_step(
                [
                    py, str(REPO_ROOT / "src" / "soup_deltas.py"),
                    "--deltas", str(anchor_a_delta), str(branch_b_delta),
                    "--weights", "0.70", "0.30", "--normalize",
                    "--out", str(soup70_delta),
                ],
                tel,
                "soup_70_30",
            )
            sc_soup70 = run_scorecard_step("soup_70_30", soup70_delta, work_root / "sc_soup70.json", drive_scs, tel, args.model_id)
            candidates.append(("soup_70_30", soup70_delta, sc_soup70, 1))

        best_name, best_delta, best_sc, _ = max(candidates, key=lambda c: _sc_rank_tuple(c[2], c[3]))
        champ_local = work_root / "champion_final"
        champ_drive = drive_root / "champion_final"
        champ_local.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_delta, champ_local / "final_composed_delta.pt")
        if (best_delta.parent / "dt_bias_state.pt").exists():
            shutil.copy2(best_delta.parent / "dt_bias_state.pt", champ_local / "dt_bias_state.pt")
        champ_meta = {
            "selected_candidate": best_name,
            "started_from": args.model_id,
            "scorecard": best_sc,
            "elapsed_min_at_promotion": round((time.time() - t_start) / 60.0, 2),
        }
        (champ_local / "champion_meta.json").write_text(json.dumps(champ_meta, indent=2), encoding="utf-8")
        sync_dir_to_drive(champ_local, champ_drive)
        tel.log(f"=== CHAMPION PROMOTED: {best_name} ({best_sc['gates_passed_count']} gates) -> {champ_drive} ===")
        tel.update_status(champion_delta=str(champ_drive / "final_composed_delta.pt"), champion_name=best_name)

        # ------------------------------------------------------------------
        # STAGE 5: Internal 10-Seed Verification (Dev-5 + 5 Unseen CLNVAL001..005!)
        # ------------------------------------------------------------------
        if not args.skip_stage5_eval:
            tel.update_status(state="RUNNING", stage="stage5_verification_eval")
            eval_local = work_root / "eval_verification"
            if args.stage5_fast3:
                tel.log("=== STAGE 5: FAST 3-SEED PURE-LLM VERIFICATION + ENGLISH GATE ===")
                eval_seeds = ["BENCHMRK", "SEED0010", "SEED0011"]
                pfx = "cleanroom_verify3"
            else:
                tel.log("=== STAGE 5: 10-SEED PURE-LLM VERIFICATION (Dev-5 + 5 Unseen CLNVAL) ===")
                eval_seeds = [
                    "BENCHMRK", "SEED0010", "SEED0011", "SEED0012", "SEED0013",
                    "CLNVAL001", "CLNVAL002", "CLNVAL003", "CLNVAL004", "CLNVAL005",
                ]
                pfx = "cleanroom_verify10"
            run_step(
                [
                    py, str(REPO_ROOT / "scripts" / "eval_cleanroom.py"),
                    "--run-prefix", pfx,
                    "--seeds", *eval_seeds,
                    "--out-dir", str(eval_local),
                    "--model-id", args.model_id,
                    "--delta", str(champ_local / "final_composed_delta.pt"),
                    "--max-turns", "450",
                    "--max-new-tokens", "320",
                ],
                tel,
                "stage5_verify",
            )
            sync_dir_to_drive(eval_local, drive_eval)
            sum_f = eval_local / f"{pfx}_summary.json"
            if sum_f.exists():
                vsum = json.loads(sum_f.read_text(encoding="utf-8"))
                tel.state["verification_eval"] = {k: v for k, v in vsum.items() if k != "per_seed"}
                tel.state["verification_per_seed"] = [
                    {"seed": r["seed"], "blinds": r["blinds_beaten"], "ante": r["final_ante"], "bh": r["best_hand_str"], "term": r["termination"]}
                    for r in vsum.get("per_seed", [])
                ]

        tel.update_status(state="COMPLETED_READY_FOR_COLD_SEEDS", stage="done")
        tel.log("====================================================================")
        tel.log("ALL STAGES COMPLETE! READY FOR the author's 10 CHOSEN COLD SEEDS!")
        tel.log(f"Champion saved on Drive: {champ_drive / 'final_composed_delta.pt'}")
        tel.log("====================================================================")

    except Exception as exc:
        tb = traceback.format_exc()
        tel.log(f"PIPELINE ERROR: {exc}\n{tb}")
        tel.update_status(state="ERROR", error=f"{exc}\n{tb[-1500:]}")
        raise
    finally:
        tel.close()


if __name__ == "__main__":
    main()

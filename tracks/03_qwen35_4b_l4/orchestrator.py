"""Crash-proof 24-hour Colab Pro+ L4 orchestrator for Balatro <=4B optimization.

Features:
- Strict 24-hour wall-clock tracking persisted in Drive `run_state.json`.
- Clean subprocess swap between `train_worker.py` (PyTorch BF16 LoRA) and
  `rollout_worker.py` (vLLM FP8 + XGrammar), guaranteeing 0 MB leaked VRAM.
- Parallel overlap of 10-vCPU `teacher.py` data mining with GPU boot/baseline.
- Atomic Drive telemetry (`telemetry/status.json`, `telemetry/events.jsonl`),
  `control/commands.jsonl` polling, hot-patchable daemon mode, and automatic
  `google.colab.runtime.unassign()` after idle timeout or completion.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import config


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, default=str) + "\n")


def _try_unassign_colab() -> None:
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
    except Exception:
        pass


class Orchestrator:
    def __init__(
        self,
        drive_root: Path,
        src_dir: Path,
        budget_hours: float = config.TOTAL_BUDGET_HOURS,
        idle_unassign_minutes: float = 45.0,
        daemon: bool = True,
    ) -> None:
        self.drive_root = drive_root
        self.src_dir = src_dir
        self.budget_hours = budget_hours
        self.idle_unassign_minutes = idle_unassign_minutes
        self.daemon = daemon

        self.telemetry_dir = drive_root / "telemetry"
        self.control_dir = drive_root / "control"
        self.ckpt_dir = drive_root / "checkpoints"
        self.eval_dir = drive_root / "evals"
        self.export_dir = drive_root / "final_model"
        for d in (
            self.telemetry_dir,
            self.control_dir,
            self.ckpt_dir,
            self.eval_dir,
            self.export_dir,
            config.LOCAL_WORK_DIR,
            config.SHARDS_DIR,
            config.ROLLOUTS_DIR,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.state_path = drive_root / "run_state.json"
        self.status_path = self.telemetry_dir / "status.json"
        self.events_path = self.telemetry_dir / "events.jsonl"
        self.commands_path = self.control_dir / "commands.jsonl"
        self._cmd_offset = 0
        self.paused = False
        self.stop_requested = False

        self.state = self._load_or_init_state()

    def _load_or_init_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        now = time.time()
        state: Dict[str, Any] = {
            "start_ts": now,
            "completed_phases": [],
            "current_phase": "P0_BOOT_AND_MINE",
            "latest_adapter": "",
            "phase2_anchor_adapter": "",
            "best_checkpoint": "",
            "best_val_arith_mean": -1.0,
            "best_val_max_log10": 0.0,
            "candidate_checkpoints": [],
            "naneinf_count": 0,
            "last_error": "",
        }
        _atomic_write_json(self.state_path, state)
        return state

    def _save_state(self) -> None:
        _atomic_write_json(self.state_path, self.state)

    @property
    def elapsed_hours(self) -> float:
        return (time.time() - float(self.state["start_ts"])) / 3600.0

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.budget_hours * 3600.0 - (time.time() - float(self.state["start_ts"])))

    def log_event(self, event: str, **kwargs: Any) -> None:
        rec = {
            "ts": time.time(),
            "elapsed_h": round(self.elapsed_hours, 4),
            "phase": self.state.get("current_phase", ""),
            "event": event,
            **kwargs,
        }
        _append_jsonl(self.events_path, rec)
        self.write_status(last_event=event, extra=kwargs)

    def write_status(self, last_event: str = "", extra: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "ts": time.time(),
            "status": "PAUSED" if self.paused else ("STOPPED" if self.stop_requested else "RUNNING"),
            "phase": self.state.get("current_phase", ""),
            "elapsed_hours": round(self.elapsed_hours, 4),
            "remaining_hours": round(self.remaining_seconds / 3600.0, 4),
            "completed_phases": self.state.get("completed_phases", []),
            "best_val_arith_mean": self.state.get("best_val_arith_mean", 0.0),
            "best_val_max_log10": self.state.get("best_val_max_log10", 0.0),
            "best_checkpoint": self.state.get("best_checkpoint", ""),
            "naneinf_count": self.state.get("naneinf_count", 0),
            "last_event": last_event,
            "last_error": self.state.get("last_error", ""),
            "extra": extra or {},
        }
        _atomic_write_json(self.status_path, payload)

    def poll_commands(self) -> None:
        if not self.commands_path.exists():
            return
        lines = self.commands_path.read_text(encoding="utf-8").splitlines()
        new_lines = lines[self._cmd_offset :]
        self._cmd_offset = len(lines)
        for raw in new_lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                cmd = json.loads(raw)
            except Exception:
                continue
            action = str(cmd.get("cmd", "")).lower()
            if action == "pause":
                self.paused = True
                self.log_event("cmd_pause")
            elif action == "resume":
                self.paused = False
                self.log_event("cmd_resume")
            elif action == "stop":
                self.stop_requested = True
                self.log_event("cmd_stop")
            elif action == "unassign_runtime":
                self.log_event("cmd_unassign_runtime")
                _try_unassign_colab()
                sys.exit(0)
            elif action == "eval_cold_seeds":
                seeds_file = cmd.get("seeds_file", "")
                if seeds_file:
                    self._run_cold_seed_eval(Path(seeds_file))

    def _run_subprocess(self, cmd: List[str], label: str, timeout_s: Optional[float] = None) -> int:
        self.log_event("subprocess_start", label=label, cmd=" ".join(cmd))
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{self.src_dir}:{env.get('PYTHONPATH', '')}"
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(cmd, cwd=str(self.src_dir), env=env)
        t0 = time.time()
        while True:
            ret = proc.poll()
            if ret is not None:
                self.log_event("subprocess_end", label=label, returncode=ret, dur_s=round(time.time() - t0, 1))
                return ret
            self.poll_commands()
            if self.stop_requested:
                proc.terminate()
                return -1
            if timeout_s is not None and (time.time() - t0) > timeout_s:
                proc.terminate()
                self.log_event("subprocess_timeout", label=label, timeout_s=timeout_s)
                return -2
            time.sleep(5.0)

    def _ensure_merged_policy(self, adapter_dir: Optional[str] = None) -> Path:
        """Ensure `/tmp/balatro_4b_l4/merged_policy` exists for vLLM FP8 rollouts."""
        if not adapter_dir:
            return Path(config.BASE_MODEL_ID)
        if config.MERGED_POLICY_DIR.exists() and (config.MERGED_POLICY_DIR / "config.json").exists():
            return config.MERGED_POLICY_DIR
        # Quick merge-only pass via inline python subprocess (0 leaked VRAM)
        code = (
            "import torch; from transformers import AutoModelForCausalLM, AutoTokenizer; "
            "from peft import PeftModel; "
            f"m = AutoModelForCausalLM.from_pretrained({config.BASE_MODEL_ID!r}, torch_dtype=torch.bfloat16, device_map={{'': 0}}); "
            f"m = PeftModel.from_pretrained(m, {adapter_dir!r}).merge_and_unload(); "
            f"m.save_pretrained({str(config.MERGED_POLICY_DIR)!r}); "
            f"AutoTokenizer.from_pretrained({config.BASE_MODEL_ID!r}).save_pretrained({str(config.MERGED_POLICY_DIR)!r})"
        )
        rc = self._run_subprocess([sys.executable, "-c", code], label="merge_adapter_for_vllm")
        if rc != 0:
            raise RuntimeError(f"Failed to merge adapter {adapter_dir} (rc={rc})")
        return config.MERGED_POLICY_DIR

    def _run_val_100(self, tag: str, model_path: Path, adapter_path: str) -> Dict[str, Any]:
        summary_file = self.eval_dir / f"val100_{tag}.json"
        start_seed, end_seed = config.SEED_RANGES["val_100"]
        num_seeds = end_seed - start_seed + 1
        cmd = [
            sys.executable,
            "rollout_worker.py",
            "--mode",
            "eval",
            "--model-path",
            str(model_path),
            "--out-dir",
            str(self.eval_dir),
            "--summary-file",
            str(summary_file),
            "--seed-start",
            str(start_seed),
            "--num-seeds",
            str(num_seeds),
            "--max-num-seqs",
            "192",
            "--pivotal-k",
            "1",
        ]
        self._run_subprocess(cmd, label=f"val100_{tag}", timeout_s=900.0)
        if not summary_file.exists():
            return {}
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        arith = float(summary.get("arithmetic_mean_best_hand", 0.0))
        max_l = float(summary.get("log10_max", 0.0))
        naneinf = int(summary.get("naneinf_count", 0))
        self.state["naneinf_count"] = max(int(self.state.get("naneinf_count", 0)), naneinf)
        if adapter_path:
            cands = list(self.state.get("candidate_checkpoints", []))
            cands.append({"tag": tag, "adapter": adapter_path, "arith_mean": arith, "max_log10": max_l})
            # Keep top 6 by (arith_mean, max_log10)
            cands.sort(key=lambda x: (x["arith_mean"], x["max_log10"]), reverse=True)
            self.state["candidate_checkpoints"] = cands[:6]
            if arith > float(self.state.get("best_val_arith_mean", -1.0)):
                self.state["best_val_arith_mean"] = arith
                self.state["best_val_max_log10"] = max_l
                self.state["best_checkpoint"] = adapter_path
        self._save_state()
        self.log_event("val100_done", tag=tag, arith_mean=arith, max_log10=max_l, naneinf=naneinf)
        return summary

    def _run_cold_seed_eval(self, seeds_file: Path, pivotal_k: int = 4) -> None:
        best_adapter = self.state.get("best_checkpoint") or self.state.get("latest_adapter")
        model_path = self._ensure_merged_policy(best_adapter if best_adapter else None)
        summary_file = self.eval_dir / "cold_50_seeds_summary.json"
        cmd = [
            sys.executable,
            "rollout_worker.py",
            "--mode",
            "eval",
            "--model-path",
            str(model_path),
            "--out-dir",
            str(self.eval_dir),
            "--summary-file",
            str(summary_file),
            "--seeds-file",
            str(seeds_file),
            "--max-num-seqs",
            "128",
            "--pivotal-k",
            str(pivotal_k),
        ]
        self._run_subprocess(cmd, label="cold_50_seeds_eval", timeout_s=1800.0)

    def _phase_done(self, name: str) -> bool:
        return name in self.state.get("completed_phases", [])

    def _mark_done(self, name: str) -> None:
        if name not in self.state["completed_phases"]:
            self.state["completed_phases"].append(name)
        self._save_state()

    def _budget_for_phase(self, phase: str, fallback_s: float) -> float:
        deadline_h = config.PHASE_DEADLINES_H.get(phase)
        if deadline_h is None:
            return min(fallback_s, self.remaining_seconds)
        until_deadline = max(60.0, (deadline_h - self.elapsed_hours) * 3600.0)
        return min(fallback_s, until_deadline, max(60.0, self.remaining_seconds - 180.0))

    def run_all_phases(self) -> None:
        # ------------------------------------------------------------------
        # P0: 3s Jackdaw schema check + Parallel 10-vCPU Teacher Mining + Base Sanity
        # ------------------------------------------------------------------
        if not self._phase_done("P0_BOOT_AND_MINE"):
            self.state["current_phase"] = "P0_BOOT_AND_MINE"
            self._save_state()
            self.log_event("phase_start", phase="P0_BOOT_AND_MINE")

            # 1) 3-second Jackdaw schema dump to Drive
            schema_out = self.telemetry_dir / "jackdaw_schema.json"
            self._run_subprocess(
                [
                    sys.executable,
                    "-c",
                    f"import env_wrapper; env_wrapper.dump_jackdaw_schema({str(schema_out)!r})",
                ],
                label="jackdaw_schema_check",
                timeout_s=60.0,
            )

            # 2) Launch 10-vCPU teacher mining in background while GPU runs 50-seed stock baseline
            mine_budget = min(1450.0, self._budget_for_phase("P0_BOOT_AND_MINE", 1450.0))
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{self.src_dir}:{env.get('PYTHONPATH', '')}"
            teacher_proc = subprocess.Popen(
                [
                    sys.executable,
                    "teacher.py",
                    "--num-seeds",
                    "12000",
                    "--num-workers",
                    str(max(2, min(10, (os.cpu_count() or 8) - 2))),
                    "--out-dir",
                    str(config.SHARDS_DIR),
                    "--seed-start",
                    str(config.SEED_RANGES["teacher_train"][0]),
                    "--max-seconds",
                    str(int(mine_budget)),
                    "--target-examples",
                    "350000",
                ],
                cwd=str(self.src_dir),
                env=env,
            )

            # 3) Parallel GPU 50-seed stock baseline (downloads model + validates vLLM FP8 + xgrammar)
            base_summary = self.eval_dir / "baseline_50.json"
            self._run_subprocess(
                [
                    sys.executable,
                    "rollout_worker.py",
                    "--mode",
                    "baseline",
                    "--model-path",
                    config.BASE_MODEL_ID,
                    "--out-dir",
                    str(self.eval_dir),
                    "--summary-file",
                    str(base_summary),
                    "--seed-start",
                    str(config.SEED_RANGES["val_100"][0]),
                    "--num-seeds",
                    "50",
                    "--max-num-seqs",
                    "128",
                ],
                label="gpu_stock_baseline_50",
                timeout_s=mine_budget,
            )

            # Wait for 10-vCPU teacher mining to finish packing SFT shards
            teacher_proc.wait(timeout=max(60.0, mine_budget))
            self._mark_done("P0_BOOT_AND_MINE")

        # ------------------------------------------------------------------
        # P1: Curriculum SFT (Epoch 1 balanced + background rare mining -> Epoch 2 upweighted)
        # ------------------------------------------------------------------
        sft_e1_data = config.SHARDS_DIR / "sft_epoch1.jsonl"
        sft_e2_data = config.SHARDS_DIR / "sft_epoch2.jsonl"

        if not self._phase_done("P1_SFT_E1") and self.remaining_seconds > 3600:
            self.state["current_phase"] = "P1_SFT_E1"
            self._save_state()
            adapter_e1 = self.ckpt_dir / "p1_sft_e1"
            rc = self._run_subprocess(
                [
                    sys.executable,
                    "train_worker.py",
                    "--mode",
                    "sft",
                    "--data-path",
                    str(sft_e1_data),
                    "--save-adapter-dir",
                    str(adapter_e1),
                    "--merge-out-dir",
                    str(config.MERGED_POLICY_DIR),
                    "--epochs",
                    "1",
                    "--lr",
                    "1.5e-4",
                    "--metrics-out",
                    str(self.telemetry_dir / "metrics_p1_e1.json"),
                ],
                label="train_p1_sft_e1",
                timeout_s=self._budget_for_phase("P1_SFT_E1", 7200.0),
            )
            if rc == 0:
                self.state["latest_adapter"] = str(adapter_e1)
                self._run_val_100("p1_sft_e1", config.MERGED_POLICY_DIR, str(adapter_e1))
                self._mark_done("P1_SFT_E1")

        if not self._phase_done("P1_SFT_E2") and self.remaining_seconds > 3600:
            self.state["current_phase"] = "P1_SFT_E2"
            self._save_state()
            adapter_e2 = self.ckpt_dir / "p1_sft_e2"
            cmd = [
                sys.executable,
                "train_worker.py",
                "--mode",
                "sft",
                "--data-path",
                str(sft_e2_data if sft_e2_data.exists() else sft_e1_data),
                "--save-adapter-dir",
                str(adapter_e2),
                "--merge-out-dir",
                str(config.MERGED_POLICY_DIR),
                "--epochs",
                "1",
                "--lr",
                "1.0e-4",
                "--metrics-out",
                str(self.telemetry_dir / "metrics_p1_e2.json"),
            ]
            if self.state.get("latest_adapter"):
                cmd += ["--init-adapter-dir", str(self.state["latest_adapter"])]
            rc = self._run_subprocess(
                cmd,
                label="train_p1_sft_e2",
                timeout_s=self._budget_for_phase("P1_SFT_E2", 7200.0),
            )
            if rc == 0:
                self.state["latest_adapter"] = str(adapter_e2)
                self._run_val_100("p1_sft_e2", config.MERGED_POLICY_DIR, str(adapter_e2))
                self._mark_done("P1_SFT_E2")

        # ------------------------------------------------------------------
        # P2: 6 Rounds of On-Policy ReST-EM + Game.snapshot() Shop Branching
        # ------------------------------------------------------------------
        rl_seed_cursor = config.SEED_RANGES["online_rl"][0]
        for r in range(1, 7):
            phase_name = f"P2_REST_R{r}"
            if self._phase_done(phase_name) or self.remaining_seconds < 3600:
                rl_seed_cursor += 600
                continue
            self.state["current_phase"] = phase_name
            self._save_state()

            utility_mode = "early" if r <= 2 else "late"
            round_rollout_file = config.ROLLOUTS_DIR / f"rest_em_r{r}.jsonl"
            model_for_rollout = self._ensure_merged_policy(self.state.get("latest_adapter") or None)

            # 60m vLLM FP8 rollouts + shop branches
            self._run_subprocess(
                [
                    sys.executable,
                    "rollout_worker.py",
                    "--mode",
                    "rest_em",
                    "--model-path",
                    str(model_for_rollout),
                    "--out-dir",
                    str(config.ROLLOUTS_DIR),
                    "--out-file",
                    str(round_rollout_file),
                    "--seed-start",
                    str(rl_seed_cursor),
                    "--num-seeds",
                    "550",
                    "--branch-count",
                    "1000",
                    "--group-size",
                    "8",
                    "--utility",
                    utility_mode,
                    "--max-num-seqs",
                    "192",
                    "--max-seconds",
                    "3400",
                ],
                label=f"rollout_{phase_name}",
                timeout_s=3700.0,
            )
            rl_seed_cursor += 600

            # 25m BF16 LoRA ReST-EM update (70% on-policy / 30% SFT anchor)
            adapter_r = self.ckpt_dir / f"p2_rest_r{r}"
            cmd = [
                sys.executable,
                "train_worker.py",
                "--mode",
                "rest_em",
                "--data-path",
                str(round_rollout_file),
                "--anchor-path",
                str(sft_e2_data if sft_e2_data.exists() else sft_e1_data),
                "--onpolicy-ratio",
                "0.70",
                "--utility-mode",
                utility_mode,
                "--save-adapter-dir",
                str(adapter_r),
                "--merge-out-dir",
                str(config.MERGED_POLICY_DIR),
                "--epochs",
                "1",
                "--lr",
                "6e-5",
                "--metrics-out",
                str(self.telemetry_dir / f"metrics_{phase_name.lower()}.json"),
            ]
            if self.state.get("latest_adapter"):
                cmd += ["--init-adapter-dir", str(self.state["latest_adapter"])]
            rc = self._run_subprocess(cmd, label=f"train_{phase_name}", timeout_s=1800.0)
            if rc == 0:
                self.state["latest_adapter"] = str(adapter_r)
                self.state["phase2_anchor_adapter"] = str(adapter_r)
                self._run_val_100(f"p2_rest_r{r}", config.MERGED_POLICY_DIR, str(adapter_r))
                self._mark_done(phase_name)

        # ------------------------------------------------------------------
        # P3: 6 Iterations of Online Multi-Turn RLOO/GRPO (Annealed Entropic Tail)
        # ------------------------------------------------------------------
        ref_adapter = self.state.get("phase2_anchor_adapter") or self.state.get("latest_adapter")
        for it in range(1, 7):
            phase_name = f"P3_RLOO_I{it}"
            if self._phase_done(phase_name) or self.remaining_seconds < 2700:
                rl_seed_cursor += 120
                continue
            self.state["current_phase"] = phase_name
            self._save_state()

            entropic_alpha = round(0.20 + (0.30 * (it - 1) / 5.0), 3)  # 0.20 -> 0.50
            rloo_file = config.ROLLOUTS_DIR / f"rloo_i{it}.jsonl"
            model_for_rollout = self._ensure_merged_policy(self.state.get("latest_adapter") or None)

            # 55m vLLM FP8 G=8 group rollouts + shop snapshot groups
            self._run_subprocess(
                [
                    sys.executable,
                    "rollout_worker.py",
                    "--mode",
                    "rloo",
                    "--model-path",
                    str(model_for_rollout),
                    "--out-dir",
                    str(config.ROLLOUTS_DIR),
                    "--out-file",
                    str(rloo_file),
                    "--seed-start",
                    str(rl_seed_cursor),
                    "--num-seeds",
                    "80",
                    "--group-size",
                    "8",
                    "--branch-count",
                    "80",
                    "--utility",
                    "late",
                    "--max-num-seqs",
                    "192",
                    "--max-seconds",
                    "3100",
                ],
                label=f"rollout_{phase_name}",
                timeout_s=3400.0,
            )
            rl_seed_cursor += 120

            # 20m RLOO/GRPO LoRA update
            adapter_i = self.ckpt_dir / f"p3_rloo_i{it}"
            cmd = [
                sys.executable,
                "train_worker.py",
                "--mode",
                "rloo",
                "--data-path",
                str(rloo_file),
                "--save-adapter-dir",
                str(adapter_i),
                "--merge-out-dir",
                str(config.MERGED_POLICY_DIR),
                "--entropic-alpha",
                str(entropic_alpha),
                "--kl-coef",
                "0.03",
                "--lr",
                "1.5e-5",
                "--metrics-out",
                str(self.telemetry_dir / f"metrics_{phase_name.lower()}.json"),
            ]
            if self.state.get("latest_adapter"):
                cmd += ["--init-adapter-dir", str(self.state["latest_adapter"])]
            if ref_adapter:
                cmd += ["--ref-adapter-dir", str(ref_adapter)]
            rc = self._run_subprocess(cmd, label=f"train_{phase_name}", timeout_s=1500.0)
            if rc == 0:
                self.state["latest_adapter"] = str(adapter_i)
                self._run_val_100(f"p3_rloo_i{it}", config.MERGED_POLICY_DIR, str(adapter_i))
                self._mark_done(phase_name)

        # ------------------------------------------------------------------
        # P4: 200-Seed Holdout Selection across Top 4 Checkpoints
        # ------------------------------------------------------------------
        if not self._phase_done("P4_HOLDOUT_EVAL") and self.remaining_seconds > 900:
            self.state["current_phase"] = "P4_HOLDOUT_EVAL"
            self._save_state()
            cands = self.state.get("candidate_checkpoints", [])[:4]
            if not cands and self.state.get("latest_adapter"):
                cands = [{"tag": "latest", "adapter": self.state["latest_adapter"]}]

            h_start, h_end = config.SEED_RANGES["holdout_200"]
            h_num = h_end - h_start + 1
            best_holdout_arith = -1.0
            best_holdout_adapter = self.state.get("best_checkpoint", "")

            for c in cands:
                if self.remaining_seconds < 600:
                    break
                tag = c["tag"]
                adapter = c["adapter"]
                if config.MERGED_POLICY_DIR.exists():
                    shutil.rmtree(config.MERGED_POLICY_DIR, ignore_errors=True)
                mpath = self._ensure_merged_policy(adapter)
                out_sum = self.eval_dir / f"holdout200_{tag}.json"
                self._run_subprocess(
                    [
                        sys.executable,
                        "rollout_worker.py",
                        "--mode",
                        "eval",
                        "--model-path",
                        str(mpath),
                        "--out-dir",
                        str(self.eval_dir),
                        "--summary-file",
                        str(out_sum),
                        "--seed-start",
                        str(h_start),
                        "--num-seeds",
                        str(h_num),
                        "--max-num-seqs",
                        "192",
                        "--pivotal-k",
                        "1",
                    ],
                    label=f"holdout200_{tag}",
                    timeout_s=1800.0,
                )
                if out_sum.exists():
                    s = json.loads(out_sum.read_text(encoding="utf-8"))
                    arith = float(s.get("arithmetic_mean_best_hand", 0.0))
                    if arith > best_holdout_arith:
                        best_holdout_arith = arith
                        best_holdout_adapter = adapter
            if best_holdout_adapter:
                self.state["best_checkpoint"] = best_holdout_adapter
                self.state["best_val_arith_mean"] = max(best_holdout_arith, float(self.state.get("best_val_arith_mean", 0.0)))
            self._mark_done("P4_HOLDOUT_EVAL")

        # ------------------------------------------------------------------
        # P5: Merge Winning LoRA -> BF16 on Drive, Verify, Clean Shutdown
        # ------------------------------------------------------------------
        if not self._phase_done("P5_EXPORT"):
            self.state["current_phase"] = "P5_EXPORT"
            self._save_state()
            win_adapter = self.state.get("best_checkpoint") or self.state.get("latest_adapter")
            if win_adapter:
                if config.MERGED_POLICY_DIR.exists():
                    shutil.rmtree(config.MERGED_POLICY_DIR, ignore_errors=True)
                merged = self._ensure_merged_policy(win_adapter)
                final_bf16 = self.export_dir / "merged_bf16"
                if final_bf16.exists():
                    shutil.rmtree(final_bf16, ignore_errors=True)
                shutil.copytree(merged, final_bf16)
                # 5-seed cold-start verification
                self._run_subprocess(
                    [
                        sys.executable,
                        "rollout_worker.py",
                        "--mode",
                        "eval",
                        "--model-path",
                        str(final_bf16),
                        "--out-dir",
                        str(self.eval_dir),
                        "--summary-file",
                        str(self.eval_dir / "export_verify_5.json"),
                        "--seed-start",
                        "999000",
                        "--num-seeds",
                        "5",
                        "--max-num-seqs",
                        "16",
                    ],
                    label="verify_final_export",
                    timeout_s=300.0,
                )
            self._mark_done("P5_EXPORT")
            self.log_event("all_phases_complete", best_checkpoint=win_adapter)

    def run(self) -> None:
        try:
            self.run_all_phases()
        except Exception:
            tb = traceback.format_exc()
            self.state["last_error"] = tb[-4000:]
            self._save_state()
            self.log_event("fatal_error", traceback=tb[-2000:])
            if not self.daemon:
                raise

        if self.daemon:
            idle_start = time.time()
            self.log_event("daemon_idle_wait", idle_unassign_minutes=self.idle_unassign_minutes)
            while (time.time() - idle_start) < self.idle_unassign_minutes * 60.0:
                self.poll_commands()
                if self.stop_requested:
                    break
                time.sleep(15.0)
            self.log_event("daemon_idle_unassign")
            _try_unassign_colab()


def main() -> None:
    parser = argparse.ArgumentParser(description="24-hour Colab L4 Balatro <=4B orchestrator")
    parser.add_argument("--drive-root", type=str, default=str(config.DEFAULT_DRIVE_ROOT))
    parser.add_argument("--src-dir", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument("--budget-hours", type=float, default=config.TOTAL_BUDGET_HOURS)
    parser.add_argument("--idle-unassign-minutes", type=float, default=45.0)
    parser.add_argument("--no-daemon", action="store_true")
    args = parser.parse_args()

    orch = Orchestrator(
        drive_root=Path(args.drive_root),
        src_dir=Path(args.src_dir),
        budget_hours=args.budget_hours,
        idle_unassign_minutes=args.idle_unassign_minutes,
        daemon=not args.no_daemon,
    )
    orch.run()


if __name__ == "__main__":
    main()

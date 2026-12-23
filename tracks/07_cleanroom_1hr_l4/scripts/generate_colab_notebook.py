"""Generate `Balatro_Qwen2B_CleanRoom_1Hr_L4.ipynb` cleanly as valid nbformat-4 JSON."""
from __future__ import annotations

import json
from pathlib import Path

OUT_NB = Path(__file__).resolve().parent.parent / "Balatro_Qwen2B_CleanRoom_1Hr_L4.ipynb"

INTRO_MD = """# Stock `Qwen/Qwen3.5-2B` -> Balatro Champion (1-Hour Autonomous Clean-Room L4 Run)

Starts **100% fresh from bare stock `Qwen/Qwen3.5-2B`** (zero pre-trained Balatro LLM adapters or deltas) and runs our distilled 4-stage mechanistic recipe autonomously inside a 1-hour Colab Pro+ L4 timer:

1. **Stage 0 (Verify Stock 2B):** Confirms L4 GPU, `fla` Triton kernels, zero pre-trained Balatro weights, and records bare Stock-2B Scorecard v4 baseline.
2. **Stage 1 (Token-Mixer-Only Spine):** Trains ONLY the 78 Token-Mixer matrices (`0%` MLP, `r=16`, `0.5x` GDN LR, FP32 `dt_bias`) + 88-anchor cached-hidden-state Stock-KL (`1.25`) + `decision_token_weight=2.5` on `3,600` unified-schema turns.
3. **Stage 2 (Orthogonal `all10` Unimodal Policy SFT):** Merges Stage 1 out-of-place in FP32 -> BF16 and trains `all10` (`78` TM + `72` MLP, `r=32`, `lr=7.5e-5`, `decision_token_weight=3.0`, FP32 `dt_bias`) on `3,600` spotless `Ambition-exp24` Ante-8 winner turns (Two-Law split, TRUE 5c / non-contiguous, engine-exact `HalfJ <=3` with `Lv=`, live stepped `[RETRY]`, 160 English anchors).
4. **Stage 3 (On-Policy Live DAgger Polish):** Time-budgeted live rollouts on disjoint `CLNDAG` seeds mining `<80%` `preview_play` combat repairs + illegal retries + shop/pack fixes (zero self-replay!), followed by `1 epoch` `all10` polish (`Anchor A`).
5. **Stage 4 (Surgical `L13..L21` Shop+Pack CF-DPO + Exact-Delta `50/50` Soup):** Strictly within-phase Shop+Pack CF-DPO (`combat=0`, `max_pref_acc=0.68`) + exact-delta FP32 `50/50` soup (with `70/30` fallback) promoted via Scorecard v4 -> `champion_final/`.
6. **Stage 5 (Internal Verification + Ready for Your 10 Cold Seeds):** Runs pure standalone greedy verification eval (bit-exact BF16 parity + English Gate) and leaves Cell 3 ready for your 10 chosen cold seeds!

### Quick Start (2 Clicks)
1. Confirm **Runtime -> Change runtime type -> L4 GPU** (High-RAM).
2. Click **Runtime -> Run all** and approve the Google Drive mount prompt. Everything runs hands-free with live checkpoints & telemetry saved to `MyDrive/balatro_2b_cleanroom_1hr/`.
"""

CELL1_CODE = r'''#@title Cell 1: Mount Drive, Verify L4 GPU, Fast Zero-Compile Installs & Unpack Clean-Room Bundle
import json, os, shutil, subprocess, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

DRIVE_SUBFOLDER = "balatro_2b_cleanroom_1hr"  #@param {type:"string"}
REQUIRE_MIN_VRAM_GB = 20.0  #@param {type:"number"}
ENABLE_AUDIO_CHIME = True  #@param {type:"boolean"}

if ENABLE_AUDIO_CHIME:
    try:
        from IPython.display import HTML, display
        display(HTML("""<script>
        try {
          const ctx = new (window.AudioContext || window.webkitAudioContext)();
          [[523.25, 0.0, 0.14], [659.25, 0.16, 0.22]].forEach(([f, s, d]) => {
            const o = ctx.createOscillator(), g = ctx.createGain();
            o.type = 'sine'; o.frequency.value = f; g.gain.value = 0.06;
            o.connect(g); g.connect(ctx.destination);
            o.start(ctx.currentTime + s); o.stop(ctx.currentTime + s + d);
          });
        } catch (e) {}
        </script>"""))
    except Exception:
        pass

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_ROOT = Path("/content/drive/MyDrive") / DRIVE_SUBFOLDER.strip()
WORK_DIR = Path("/content/cleanroom")
HF_CACHE = Path("/content/hf_cache")
TEL_DIR = DRIVE_ROOT / "telemetry"
BUNDLES_DIR = DRIVE_ROOT / "bundles"
RPC_DIR = DRIVE_ROOT / "control" / "rpc"

for _d in (DRIVE_ROOT, WORK_DIR, HF_CACHE, TEL_DIR, RPC_DIR / "inbox", RPC_DIR / "done"):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _drive_write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2))
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass

import torch
torch.set_float32_matmul_precision("high")
cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "NO_GPU"
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else 0.0

hw_info = {
    "state": "COLAB_CELL1_INSTALLING",
    "ts": _utc_now(),
    "drive_root": str(DRIVE_ROOT),
    "work_dir": str(WORK_DIR),
    "gpu": gpu_name,
    "vram_gb": vram_gb,
    "bf16_supported": bool(cuda_ok and torch.cuda.is_bf16_supported()),
    "cpu_count": os.cpu_count(),
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_version": torch.version.cuda,
}
_drive_write_json(TEL_DIR / "status.json", hw_info)
print("Hardware:", json.dumps(hw_info, indent=2), flush=True)

if (not cuda_ok) or (vram_gb < float(REQUIRE_MIN_VRAM_GB)):
    hw_info["state"] = "GPU_MISMATCH_ERROR"
    _drive_write_json(TEL_DIR / "status.json", hw_info)
    raise RuntimeError(
        f"Expected GPU >= {REQUIRE_MIN_VRAM_GB} GB VRAM (L4/A100/H100), got {gpu_name} ({vram_gb} GB). "
        "Switch Runtime -> Change runtime type -> L4 GPU and rerun."
    )

def _pip(args_list, retries=2):
    cmd = [sys.executable, "-m", "pip", "install", "-q"] + args_list
    last = None
    for attempt in range(1, retries + 1):
        t0 = time.time()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = round(time.time() - t0, 1)
        if res.returncode == 0:
            return {"ok": True, "sec": dt, "attempt": attempt}
        tail = "\n".join(res.stdout.splitlines()[-15:])
        last = {"ok": False, "sec": dt, "attempt": attempt, "tail": tail}
        if attempt < retries:
            time.sleep(4)
    return last

install_log = {}
print("1/3 Installing jackdaw 1.3.0 Linux wheel (GitHub release)...", flush=True)
install_log["jackdaw"] = _pip([
    "https://github.com/TylerFlar/jackdaw-balatro/releases/download/v1.3.0/jackdaw-1.3.0-cp312-abi3-manylinux_2_28_x86_64.whl"
])
if not install_log["jackdaw"]["ok"]:
    raise RuntimeError(f"jackdaw install failed: {install_log['jackdaw']}")

print("2/3 Installing transformers + PEFT stack (--upgrade-strategy only-if-needed)...", flush=True)
tf_res = _pip(["--upgrade-strategy", "only-if-needed", "transformers==5.27.0", "peft>=0.15.0", "accelerate", "safetensors", "einops", "huggingface_hub"], retries=1)
if not tf_res["ok"]:
    tf_res = _pip(["--upgrade-strategy", "only-if-needed", "-U", "transformers", "peft", "accelerate", "safetensors", "einops", "huggingface_hub"], retries=2)
install_log["core"] = tf_res
if not install_log["core"]["ok"]:
    raise RuntimeError(f"Core HF stack install failed: {install_log['core']}")

print("3/4 Installing pure-Triton flash-linear-attention (--no-deps)...", flush=True)
install_log["fla"] = _pip(["git+https://github.com/fla-org/flash-linear-attention.git", "--no-deps"], retries=1)

print("4/4 Installing liger-kernel + kernels + cu130 causal-conv1d (--no-deps)...", flush=True)
install_log["liger_kernels"] = _pip(["--upgrade-strategy", "only-if-needed", "liger-kernel", "kernels"], retries=1)
install_log["causal_conv1d"] = _pip(["--only-binary=:all:", "--no-deps", "--extra-index-url", "https://wheels.astral.sh/simple/cu130/", "causal-conv1d"], retries=1)

# Unpack clean-room code & data bundles onto fast local NVMe
for bname in ("cleanroom_code.zip", "cleanroom_data.zip"):
    zp = BUNDLES_DIR / bname
    if not zp.exists():
        raise FileNotFoundError(f"Bundle not found on Drive: {zp}")
    print(f"Unpacking {zp.name} ({zp.stat().st_size / 1e6:.2f} MB) -> {WORK_DIR}...", flush=True)
    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(WORK_DIR)

os.chdir(WORK_DIR)
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

# Verify imports + FLA Triton status + clean-room CPU invariants!
import_check = {}
for mod in ("torch", "transformers", "peft", "safetensors", "einops", "jackdaw", "fla", "causal_conv1d"):
    try:
        m = __import__(mod)
        import_check[mod] = getattr(m, "__version__", "ok")
    except Exception as e:
        import_check[mod] = f"unavailable ({type(e).__name__})"

from src.train_lora_local import verify_fla_triton_status
fla_status = verify_fla_triton_status()

test_res = subprocess.run([sys.executable, str(WORK_DIR / "tests" / "test_cleanroom_invariants.py")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(test_res.stdout[-1200:], flush=True)
if test_res.returncode != 0:
    raise RuntimeError("Clean-room invariant unit tests FAILED before training!")

hw_info.update({
    "state": "COLAB_CELL1_READY",
    "ts": _utc_now(),
    "install_log": install_log,
    "imports": import_check,
    "fla_status": fla_status,
    "invariants_passed": True,
})
_drive_write_json(TEL_DIR / "status.json", hw_info)
print("Cell 1 READY! FLA Triton:", json.dumps(fla_status), flush=True)
'''

CELL2_CODE = r'''#@title Cell 2: Autonomous 1-Hour Stock-2B -> Champion Pipeline (Hands-Free!)
import os, subprocess, sys
from pathlib import Path

TOTAL_BUDGET_MIN = 56.0  #@param {type:"number"}
STAGE1_MAX_MIN = 14.0  #@param {type:"number"}
STAGE2_MAX_MIN = 31.0  #@param {type:"number"}
BATCH_SIZE = 4  #@param {type:"integer"}
GRAD_ACCUM = 4  #@param {type:"integer"}

DRIVE_ROOT = globals().get("DRIVE_ROOT", Path("/content/drive/MyDrive/balatro_2b_cleanroom_1hr"))
WORK_DIR = globals().get("WORK_DIR", Path("/content/cleanroom"))
os.chdir(WORK_DIR)

cmd = [
    sys.executable,
    str(WORK_DIR / "scripts" / "run_cleanroom_1hr.py"),
    "--drive-root", str(DRIVE_ROOT),
    "--work-root", str(WORK_DIR / "runs" / "cleanroom_1hr"),
    "--model-id", "Qwen/Qwen3.5-2B",
    "--total-budget-min", str(TOTAL_BUDGET_MIN),
    "--stage1-max-min", str(STAGE1_MAX_MIN),
    "--stage2-max-min", str(STAGE2_MAX_MIN),
    "--batch-size", str(BATCH_SIZE),
    "--grad-accum", str(GRAD_ACCUM),
]
print("Launching autonomous pipeline:\n ", " ".join(cmd), flush=True)
proc = subprocess.Popen(
    cmd,
    cwd=str(WORK_DIR),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env={**os.environ, "PYTHONUNBUFFERED": "1"},
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Autonomous pipeline exited with rc={rc}. Check {DRIVE_ROOT / 'telemetry' / 'pipeline.log'}.")
print("\n[Cell 2] Autonomous 1-hour pipeline finished cleanly! Champion ready on Drive.", flush=True)
'''

CELL3_CODE = r'''#@title Cell 3: Evaluate Champion on the author's 10 Cold Seeds (+ Optional Drive RPC Listener)
import json, os, re, shutil, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

# Paste your 10 chosen cold seeds here (comma or space separated), set RUN_COLD_EVAL_NOW = True, and run Cell 3!
# Or leave empty and tell Antigravity your 10 seeds — the Drive RPC listener below can run them automatically!
COLD_SEEDS = ""  #@param {type:"string"}
RUN_COLD_EVAL_NOW = False  #@param {type:"boolean"}
START_DRIVE_RPC_AFTER = True  #@param {type:"boolean"}
RPC_IDLE_UNASSIGN_MIN = 30.0  #@param {type:"number"}

DRIVE_ROOT = globals().get("DRIVE_ROOT", Path("/content/drive/MyDrive/balatro_2b_cleanroom_1hr"))
WORK_DIR = globals().get("WORK_DIR", Path("/content/cleanroom"))
os.chdir(WORK_DIR)

CHAMP_LOCAL = WORK_DIR / "runs" / "cleanroom_1hr" / "champion_final" / "final_composed_delta.pt"
CHAMP_DRIVE = DRIVE_ROOT / "champion_final" / "final_composed_delta.pt"
CHAMP_DELTA = CHAMP_LOCAL if CHAMP_LOCAL.exists() else CHAMP_DRIVE

def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _drive_write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2))
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass

# 1) Direct 10-Cold-Seed evaluation if seeds provided
seeds_parsed = [s.strip() for s in re.split(r"[\s,;]+", COLD_SEEDS.strip()) if s.strip()]
if RUN_COLD_EVAL_NOW and seeds_parsed:
    if not CHAMP_DELTA.exists():
        raise FileNotFoundError(f"Champion delta not found at {CHAMP_LOCAL} or {CHAMP_DRIVE}")
    out_local = WORK_DIR / "runs" / "michael_cold_eval"
    out_drive = DRIVE_ROOT / "eval_michael_cold10"
    out_local.mkdir(parents=True, exist_ok=True)
    out_drive.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(WORK_DIR / "scripts" / "eval_cleanroom.py"),
        "--run-prefix", "michael_cold10",
        "--seeds", *seeds_parsed,
        "--out-dir", str(out_local),
        "--model-id", "Qwen/Qwen3.5-2B",
        "--delta", str(CHAMP_DELTA),
        "--max-turns", "450",
        "--max-new-tokens", "320",
    ]
    print(f"Evaluating champion ({CHAMP_DELTA}) on {len(seeds_parsed)} cold seeds: {seeds_parsed}", flush=True)
    res = subprocess.run(cmd, cwd=str(WORK_DIR))
    for item in out_local.iterdir():
        if item.is_file():
            shutil.copy2(item, out_drive / item.name)
    try:
        os.sync()
    except Exception:
        pass
    if res.returncode != 0:
        raise RuntimeError(f"Cold eval failed with rc={res.returncode}")

# 2) Optional lightweight Drive RPC listener (so Antigravity can run the author's 10 cold seeds remotely or unassign!)
if START_DRIVE_RPC_AFTER:
    inbox_dir = DRIVE_ROOT / "control" / "rpc" / "inbox"
    done_dir = DRIVE_ROOT / "control" / "rpc" / "done"
    tel_dir = DRIVE_ROOT / "telemetry"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    last_activity = time.time()
    print(f"[RPC] Champion ready ({CHAMP_DELTA}). Listening on {inbox_dir} (idle auto-unassign={RPC_IDLE_UNASSIGN_MIN}m)...", flush=True)
    _drive_write_json(tel_dir / "rpc_ready.json", {"ts": _utc(), "state": "RPC_LISTENING", "champion_delta": str(CHAMP_DELTA)})

    while True:
        jobs = sorted(p for p in inbox_dir.glob("*.json") if p.is_file())
        if jobs:
            jp = jobs[0]
            last_activity = time.time()
            try:
                job = json.loads(jp.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                job = {"action": "invalid", "error": str(exc)}
            action = str(job.get("action") or "")
            resp = {"ts": _utc(), "job": jp.name, "action": action, "ok": False}

            if action == "unassign":
                resp["ok"] = True
                _drive_write_json(done_dir / jp.name, resp)
                jp.unlink(missing_ok=True)
                try:
                    os.sync()
                    from google.colab import runtime
                    runtime.unassign()
                except Exception:
                    pass
                break
            elif action == "eval_seeds":
                s_list = [str(x).strip() for x in (job.get("seeds") or []) if str(x).strip()]
                pfx = str(job.get("run_prefix") or "michael_cold10")
                out_local = WORK_DIR / "runs" / pfx
                out_drive = DRIVE_ROOT / f"eval_{pfx}"
                out_local.mkdir(parents=True, exist_ok=True)
                out_drive.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable, str(WORK_DIR / "scripts" / "eval_cleanroom.py"),
                    "--run-prefix", pfx,
                    "--seeds", *s_list,
                    "--out-dir", str(out_local),
                    "--model-id", "Qwen/Qwen3.5-2B",
                    "--delta", str(CHAMP_DELTA),
                    "--max-turns", "450", "--max-new-tokens", "320",
                ]
                proc = subprocess.run(cmd, cwd=str(WORK_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for item in out_local.iterdir():
                    if item.is_file():
                        shutil.copy2(item, out_drive / item.name)
                try:
                    os.sync()
                except Exception:
                    pass
                sum_f = out_local / f"{pfx}_summary.json"
                resp["ok"] = proc.returncode == 0
                resp["rc"] = proc.returncode
                resp["summary"] = json.loads(sum_f.read_text(encoding="utf-8")) if sum_f.exists() else None
                resp["tail"] = proc.stdout.splitlines()[-40:]
            elif action == "shell":
                cmd_s = str(job.get("cmd") or "")
                t_lim = int(job.get("timeout_s", 4200))
                log_f = tel_dir / f"rpc_{jp.stem}.log"
                tail, t0 = [], time.time()
                try:
                    proc = subprocess.Popen(
                        cmd_s, shell=True, cwd=str(WORK_DIR), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1,
                        env={**os.environ, "PYTHONUNBUFFERED": "1"},
                    )
                    with log_f.open("w", encoding="utf-8") as lf:
                        for line in proc.stdout:
                            print(line, end="", flush=True); lf.write(line); lf.flush()
                            tail.append(line.rstrip("\r\n"))
                            if len(tail) > 80: tail.pop(0)
                            if time.time() - t0 > t_lim:
                                proc.kill(); resp["error"] = f"timeout after {t_lim}s"; break
                    rc = proc.wait()
                    resp["ok"] = (rc == 0 and "error" not in resp)
                    resp["rc"] = rc
                    resp["tail"] = tail[-40:]
                except Exception as exc:
                    resp["error"] = f"{type(exc).__name__}: {exc}"
            else:
                resp["error"] = f"Unknown action: {action}"

            _drive_write_json(done_dir / jp.name, resp)
            jp.unlink(missing_ok=True)
            print(f"[RPC] Completed {jp.name} (action={action}, ok={resp['ok']})", flush=True)
        else:
            if (time.time() - last_activity) >= float(RPC_IDLE_UNASSIGN_MIN) * 60.0:
                print(f"[RPC] Idle for {RPC_IDLE_UNASSIGN_MIN}m; auto-unassigning runtime cleanly.", flush=True)
                try:
                    os.sync()
                    from google.colab import runtime
                    runtime.unassign()
                except Exception:
                    pass
                break
            time.sleep(5.0)
'''


def _to_lines(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    return lines


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "L4",
                "machine_shape": "hm",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"id": "cleanroom_intro"},
                "source": _to_lines(INTRO_MD),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "cleanroom_cell1", "cellView": "form"},
                "outputs": [],
                "source": _to_lines(CELL1_CODE),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "cleanroom_cell2", "cellView": "form"},
                "outputs": [],
                "source": _to_lines(CELL2_CODE),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": "cleanroom_cell3", "cellView": "form"},
                "outputs": [],
                "source": _to_lines(CELL3_CODE),
            },
        ],
    }
    OUT_NB.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Generated notebook: {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

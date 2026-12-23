"""Package balatro-qwen-rl bundle and build Balatro_Qwen35_2B_RL.ipynb for Google Colab L4/A100."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELL_1 = """# Cell 1: Mount Drive, unzip project bundle, and install dependencies
import os, zipfile
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
DRIVE_DIR = Path("/content/drive/MyDrive/Balatro-Qwen-RL")
WORK_DIR = Path("/content/balatro-qwen-rl")
WORK_DIR.mkdir(parents=True, exist_ok=True)

bundle_path = DRIVE_DIR / "balatro_qwen_rl_bundle.zip"
assert bundle_path.exists(), f"Bundle not found at {bundle_path}"
with zipfile.ZipFile(bundle_path, "r") as zf:
    zf.extractall(WORK_DIR)
os.chdir(WORK_DIR)
print("Unpacked project to:", WORK_DIR)

!nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

# Install jackdaw 1.3.0 Linux wheel + transformers v5 + peft + kernels
!pip install -q https://github.com/TylerFlar/jackdaw-balatro/releases/download/v1.3.0/jackdaw-1.3.0-cp312-abi3-manylinux_2_28_x86_64.whl
!pip install -q "transformers>=5.0.0" peft accelerate datasets kernels sentencepiece protobuf
# Best-effort fused Triton kernels for Qwen3.5 Gated DeltaNet layers (huge speedup on Linux L4/A100)
!pip install -q flash-linear-attention causal-conv1d || echo "Optional fused kernels skipped; transformers kernels ready"
import jackdaw, torch, transformers
print(f"Ready! torch={torch.__version__} cuda={torch.cuda.is_available()} transformers={transformers.__version__}")
"""

CELL_2 = """# Cell 2: Start Authenticated Cloudflare Quick Tunnel for Remote Agent Iteration
import json, re, secrets, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOKEN = secrets.token_urlsafe(24)
WORK_DIR = Path("/content/balatro-qwen-rl")

cf_bin = Path("/usr/local/bin/cloudflared")
if not cf_bin.exists():
    subprocess.run(
        ["curl", "-sSL", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-o", str(cf_bin)],
        check=True,
    )
    cf_bin.chmod(0o755)

class BridgeHandler(BaseHTTPRequestHandler):
    def _auth(self):
        return self.headers.get("Authorization") == f"Bearer {TOKEN}"
    def _send_json(self, code, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def log_message(self, fmt, *args):
        pass
    def do_GET(self):
        if not self._auth():
            return self._send_json(401, {"error": "unauthorized"})
        if self.path == "/health":
            return self._send_json(200, {"ok": True, "cwd": str(WORK_DIR)})
        return self._send_json(404, {"error": "not found"})
    def do_POST(self):
        if not self._auth():
            return self._send_json(401, {"error": "unauthorized"})
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        if self.path == "/exec":
            cmd = body.get("cmd", "")
            timeout = int(body.get("timeout", 120))
            cwd = body.get("cwd", str(WORK_DIR))
            try:
                p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
                return self._send_json(200, {"rc": p.returncode, "stdout": p.stdout[-16000:], "stderr": p.stderr[-8000:]})
            except subprocess.TimeoutExpired as e:
                return self._send_json(200, {"rc": -1, "timeout": True, "stdout": (e.stdout or "")[-8000:], "stderr": (e.stderr or "")[-4000:]})
        if self.path == "/write":
            fp = Path(body["path"])
            if not fp.is_absolute():
                fp = WORK_DIR / fp
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body["content"], encoding="utf-8")
            return self._send_json(200, {"ok": True, "path": str(fp)})
        if self.path == "/read":
            fp = Path(body["path"])
            if not fp.is_absolute():
                fp = WORK_DIR / fp
            return self._send_json(200, {"ok": True, "content": fp.read_text(encoding="utf-8")[-32000:]})
        return self._send_json(404, {"error": "not found"})

server = ThreadingHTTPServer(("127.0.0.1", 8765), BridgeHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()

cf_proc = subprocess.Popen(
    [str(cf_bin), "tunnel", "--url", "http://127.0.0.1:8765", "--no-autoupdate"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
tunnel_url = None
t0 = time.time()
while time.time() - t0 < 25:
    line = cf_proc.stdout.readline()
    m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", line)
    if m:
        tunnel_url = m.group(0)
        break
print("=" * 60)
print("PASTE THESE TWO LINES IN CHAT FOR ANTIGRAVITY:")
print(f"TUNNEL_URL={tunnel_url}")
print(f"TUNNEL_TOKEN={TOKEN}")
print("=" * 60)
"""

CELL_3 = """# Cell 3: Launch Fast Accuracy-First Multi-Turn GRPO on L4/A100 (auto-syncs to Google Drive)
!python -m scripts.train_grpo \\
  --run-name qwen35_2b_colab_blind_grpo_v1 \\
  --init-lora runs/qwen35_2b_shortcot_sft/lora \\
  --mode blind_gym \\
  --invalid-mode terminate \\
  --steps 150 \\
  --prompts-per-step 2 \\
  --group-size 8 \\
  --lora-r 16 --lora-alpha 32 \\
  --lr 1.2e-5 --kl-coef 0.03 \\
  --max-new-tokens 1024 \\
  --time-penalty-coef 0.0 \\
  --temperature 0.9 \\
  --save-every 15 \\
  --drive-sync-dir /content/drive/MyDrive/Balatro-Qwen-RL/checkpoints
"""

CELL_4 = """# Cell 4: Run Held-Out Benchmarks on Unseen Seeds 10000+ & Save to Drive
!python -m scripts.benchmark --agent qwen --lora-path runs/qwen35_2b_colab_blind_grpo_v1/latest_lora --mode blind_gym --episodes 50 --seed-start 10000 --batch-size 16 --max-new-tokens 1024 --out-json /content/drive/MyDrive/Balatro-Qwen-RL/checkpoints/colab_grpo_v1_blind50.json
!python -m scripts.benchmark --agent qwen --lora-path runs/qwen35_2b_colab_blind_grpo_v1/latest_lora --mode shop_gym --episodes 30 --seed-start 10000 --batch-size 16 --max-new-tokens 1024 --out-json /content/drive/MyDrive/Balatro-Qwen-RL/checkpoints/colab_grpo_v1_shop30.json
!python -m scripts.benchmark --agent qwen --lora-path runs/qwen35_2b_colab_blind_grpo_v1/latest_lora --mode full_run --episodes 20 --seed-start 10000 --batch-size 16 --max-new-tokens 1024 --out-json /content/drive/MyDrive/Balatro-Qwen-RL/checkpoints/colab_grpo_v1_full20.json
"""


def main() -> None:
    bundle = ROOT / "balatro_qwen_rl_bundle.zip"
    include_paths = [
        "src",
        "scripts",
        "data/shortcot_sft_1500.jsonl",
        "runs/qwen35_2b_shortcot_sft/lora",
    ]
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in include_paths:
            p = ROOT / rel
            if p.is_file():
                zf.write(p, rel)
            elif p.is_dir():
                for fp in p.rglob("*"):
                    if fp.is_file() and "__pycache__" not in fp.parts:
                        zf.write(fp, fp.relative_to(ROOT).as_posix())
    print(f"Created {bundle.resolve()} ({bundle.stat().st_size / 1e6:.2f} MB)")

    def _lines(s: str) -> list[str]:
        return [ln + "\n" for ln in s.rstrip("\n").splitlines()]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"name": "Balatro_Qwen35_2B_RL.ipynb", "provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Balatro Qwen3.5-2B RL (Jackdaw + Multi-Turn GRPO)\n",
                    "Runs on Colab L4 (24 GB) or A100 (40/80 GB) with Google Drive auto-checkpointing and an authenticated Cloudflare tunnel for remote agent iteration.\n",
                ],
            },
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(CELL_1)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(CELL_2)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(CELL_3)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(CELL_4)},
        ],
    }
    nb_path = ROOT / "Balatro_Qwen35_2B_RL.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Created {nb_path.resolve()}")


if __name__ == "__main__":
    main()

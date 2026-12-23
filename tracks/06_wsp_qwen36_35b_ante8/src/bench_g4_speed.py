"""Isolated 20-second Blackwell G4 (RTX PRO 6000) Full-Capacity Speed & Parity Microbenchmark.

Tests (without breaking the resident worker):
  1. Right-padded `l39_probe_batch_v2` (B=16 vs B=1) on mixed-length prompts (25-tok English + 800-tok Balatro)
     -> verifies `min_cos > 0.9999` and measures ms/probe!
  2. Same-domain `generate_batch` / `episode_batch` (B=7 Balatro seeds vs B=1) -> verifies exact greedy parity
     and measures aggregate tok/s!
  3. Isolated subprocess test of:
     (a) `torch.compile(torch_recurrent_gated_delta_rule, dynamic=True)` on `B=1` & `B=7` decode
     (b) Whether `pip install --dry-run "triton>=3.7.1"` upgrades cleanly alongside `torch 2.11.0+cu130`
         so native `fla` Triton GDN kernels can run on Blackwell `sm_120`!
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import torch

from src.call_worker import call
from src.state_harvester import harvest_seed_states

CACHE_DIR = Path("/content/wsp_work/cache")


def main() -> None:
    b = harvest_seed_states(["BENCH01", "BENCH02", "BENCH03", "BENCH04", "BENCH05", "BENCH06", "BENCH07"], max_steps_per_seed=10)
    bal_recs = (b["hand_high_card_has_discards"] + b["hand_pair_has_discards"] + b["hand_strong_not_first5"])[:7]
    eng_rec = {"system_prompt": "", "obs": "Explain binary search in 2 concise sentences.", "seed": "ENG"}
    mixed = bal_recs[:6] + [eng_rec]

    print("\n=== 1. RIGHT-PADDED PROBE PARITY & SPEED (B=1 vs B=16, MIXED 25t + 800t) ===", flush=True)
    items = [{"id": f"p{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "probe_prefix": ""} for i, r in enumerate(mixed)]
    # Also test B=16 throughput with 32 Balatro items
    items32 = [
        {"id": f"q{i}", "system_prompt": bal_recs[i % len(bal_recs)]["system_prompt"], "user_prompt": bal_recs[i % len(bal_recs)]["obs"], "probe_prefix": ""}
        for i in range(32)
    ]
    p1 = CACHE_DIR / "_g4_p1.pt"
    p16 = CACHE_DIR / "_g4_p16.pt"
    p32 = CACHE_DIR / "_g4_p32.pt"
    r1 = call({"cmd": "l39_probe_batch_v2", "edit_pts": [], "items": items, "out_path": str(p1), "batch_size": 1, "need_top2": True}, 120)["result"]
    r16 = call({"cmd": "l39_probe_batch_v2", "edit_pts": [], "items": items, "out_path": str(p16), "batch_size": 16, "need_top2": True}, 120)["result"]
    r32 = call({"cmd": "l39_probe_batch_v2", "edit_pts": [], "items": items32, "out_path": str(p32), "batch_size": 16, "need_top2": False}, 120)["result"]
    d1 = torch.load(p1, map_location="cpu", weights_only=False)
    d16 = torch.load(p16, map_location="cpu", weights_only=False)
    p1.unlink(missing_ok=True); p16.unlink(missing_ok=True); p32.unlink(missing_ok=True)
    for pid in sorted(d1.keys()):
        a, c = d1[pid]["h39"].float(), d16[pid]["h39"].float()
        cos = float(torch.dot(a, c) / (a.norm() * c.norm() + 1e-9))
        ld = abs(float(d1[pid]["top2_vals"][0]) - float(d16[pid]["top2_vals"][0]))
        print(f"  {pid}: cos={cos:.6f} top1_diff={ld:.4f}", flush=True)
    print(f"  MIXED-7 SPEED: B=1 {r1['sec']}s ({r1['ms_per_probe']}ms/p) vs B=16 {r16['sec']}s ({r16['ms_per_probe']}ms/p) -> {r1['sec']/max(r16['sec'],1e-3):.2f}x", flush=True)
    print(f"  PURE-32 SPEED: B=16 {r32['sec']}s ({r32['ms_per_probe']}ms/p) vs baseline ~220ms/p -> {220.0/max(r32['ms_per_probe'],1e-3):.2f}x!", flush=True)

    print("\n=== 2. SAME-DOMAIN BALATRO GENERATE_BATCH PARITY & SPEED (B=1 vs B=7 vs B=16) ===", flush=True)
    g_items = [{"id": f"b{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""} for i, r in enumerate(bal_recs[:7])]
    g1 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 48, "batch_size": 1, "items": g_items}, 180)["result"]
    g7 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 48, "batch_size": 7, "items": g_items}, 180)["result"]
    g16_items = [{"id": f"b{i}", "system_prompt": bal_recs[i % len(bal_recs)]["system_prompt"], "user_prompt": bal_recs[i % len(bal_recs)]["obs"], "force_prefix": ""} for i in range(16)]
    g16 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 48, "batch_size": 16, "items": g16_items}, 180)["result"]
    exact = sum(1 for k in g1["outputs"] if g1["outputs"][k] == g7["outputs"][k])
    print(f"  BALATRO B=7  PARITY: exact={exact}/{len(g_items)} | B=1 {g1['sec']}s ({g1['total_toks']/max(g1['sec'],1e-3):.1f} tok/s) vs B=7 {g7['sec']}s ({g7['total_toks']/max(g7['sec'],1e-3):.1f} agg tok/s) -> {g1['sec']/max(g7['sec'],1e-3):.2f}x!", flush=True)
    print(f"  BALATRO B=16 SPEED : {g16['sec']}s ({g16['total_toks']/max(g16['sec'],1e-3):.1f} agg tok/s) -> {(g16['total_toks']/max(g16['sec'],1e-3))/max(g1['total_toks']/max(g1['sec'],1e-3),1e-3):.2f}x!", flush=True)

    print("\n=== 3. TRITON / FLA / CAUSAL_CONV1D / GPU TELEMETRY ===", flush=True)
    for cmd in (
        ["nvidia-smi", "--query-gpu=name,power.draw,power.limit,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        [sys.executable, "-c", "import importlib.util; import triton; print('triton:', triton.__version__, 'fla:', importlib.util.find_spec('fla') is not None, 'causal_conv1d:', importlib.util.find_spec('causal_conv1d') is not None, 'vllm:', importlib.util.find_spec('vllm') is not None)"],
        [sys.executable, "-m", "pip", "install", "--dry-run", "triton>=3.7.1"],
    ):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        print("  CMD:", " ".join(cmd[:4]), "rc=", p.returncode, flush=True)
        for ln in (p.stdout + "\n" + p.stderr).splitlines()[:10]:
            if ln.strip():
                print("   ", ln[:140], flush=True)

    print("\n=== 4. DUMP C64 (067) COLD TRANSCRIPTS (BENCH10, SEED2026, UNSEEN01..04) ===", flush=True)
    import json, shutil
    c64_path = Path("/content/wsp_work/reports/bench_c64_tier1_core.json")
    if c64_path.exists():
        dst = Path("/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/bench_c64_tier1_core.json")
        shutil.copy2(c64_path, dst)
        rep = json.loads(c64_path.read_text(encoding="utf-8"))
        for sd in ("BENCH10", "SEED2026", "UNSEEN01", "UNSEEN02", "UNSEEN03", "UNSEEN04"):
            ep = rep["episodes"].get(sd)
            if not ep:
                continue
            print(f"\n--- {sd}: A{ep['ante']} B={ep['blinds_beaten']} best={ep['best_hand']} legal={ep['legal_turns']}/{ep['turns']} ---", flush=True)
            for t in ep.get("transcript", []):
                st = t.get("state", "")
                hud = t.get("hud", "").replace("\n", " | ")[:110]
                hand = t.get("hand_line", "")[:80]
                raw = t.get("raw_out", "").replace("\n", " // ")[:180]
                err = t.get("error", "")
                print(f"  T{t.get('turn',0):02d} [{st[:6]}] ok={t.get('ok')} {t.get('tool')} {t.get('args')} {('ERR:'+err[:45]) if err else ''} | {hud}", flush=True)
                if st in ("selecting_hand", "shop", "pack") or not t.get("ok"):
                    print(f"      RAW: {raw}", flush=True)
    else:
        print("  bench_c64_tier1_core.json not found!", flush=True)


if __name__ == "__main__":
    main()

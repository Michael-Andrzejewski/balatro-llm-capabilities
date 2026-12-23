"""Cycle 103 (121): Fast 2048-token test of our Ante-1-Boss-reaching `c100_spine_a50` stack
(Goodfire L20-L35 + Shared-Spine L28-L34 ALPHA in [0.50, 0.45, 0.55] + 100%-legal C97 L39)!

In C100 (118), ALPHA=0.50 reached Ante 1 Boss (The Pillar 600) at 180/600 with H=3 D=4, Two Pair Lv2 + Mad Joker (~546/hand),
and literally finished deciding 'Discard AS, 9S, 5H, 2H' on T025 at token 1530/1536!
Giving 2048 tokens (inside Worker v8e's 1x4096 CUDAGraph bucket) lets T025 close cleanly and smash into Ante 2+!
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.run_c64_fast_core import restart_worker_v5

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
C97_DIR = Path("/content/wsp_work/checkpoints/c97_gf_recomp_l39")
SP50_PT = Path("/content/wsp_work/checkpoints/c100_spine_sweep/c100_spine_a50.pt")
OUT_DIR = Path("/content/wsp_work/checkpoints/c103_a50_2048t")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    sp50 = torch.load(SP50_PT, map_location="cpu", weights_only=False)

    best_blinds, best_scale, best_pt = -1, 1.0, str(SP50_PT)
    for scale in (1.00, 0.90, 1.10):  # ALPHA = 0.50, 0.45, 0.55
        alpha = round(0.50 * scale, 2)
        if scale == 1.00:
            sp_pt = str(SP50_PT)
        else:
            sp_pt = str(OUT_DIR / f"c103_spine_a{int(alpha*100)}.pt")
            torch.save({
                "deltas": {k: (v.float() * scale).bfloat16() for k, v in sp50["deltas"].items()},
                "meta": {"description": f"C103 Spine alpha={alpha}"},
            }, sp_pt)
        edit_pts = [GF_PT, sp_pt, str(C97_DIR / "c97_router_E107.pt"), str(C97_DIR / "c97_swarm_bank_E107.pt")]
        resp = call({
            "cmd": "episode", "seed": "BENCHMRK", "run_id": f"c103_a{int(alpha*100)}_2048_benchmrk",
            "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 2048,
            "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)
        if not resp.get("ok"):
            raise RuntimeError(f"episode failed: {resp.get('error')}\n{resp.get('tb', '')}")
        res = resp["result"]
        print(
            f"  >>> [ALPHA={alpha:.2f} 2048t] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} "
            f"best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} "
            f"errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)",
            flush=True,
        )
        if res["blinds_beaten"] > best_blinds:
            best_blinds, best_scale, best_pt = res["blinds_beaten"], scale, sp_pt
            if res.get("txt_path") and Path(res["txt_path"]).exists():
                dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c103_best_a{int(alpha*100)}_benchmrk.txt"
                shutil.copy2(res["txt_path"], dst)
                print(f"  [COPIED BEST TRANSCRIPT] -> {dst}", flush=True)

    edit_pts = [GF_PT, best_pt, str(C97_DIR / "c97_router_E107.pt"), str(C97_DIR / "c97_swarm_bank_E107.pt")]
    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [BEST ALPHA={0.50*best_scale:.2f} ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C103 A50-2048T TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

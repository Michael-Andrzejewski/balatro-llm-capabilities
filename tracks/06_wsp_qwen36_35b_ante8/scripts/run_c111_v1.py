"""Cycle 111 (129): Fast 8-Layer Spine Scale Sweep (ALPHA = 0.72, 0.80, 0.90) on top of
C110's 26/29-legal, 0-truncation, 457/600 Ante-1-Boss stack!

C110 (ALPHA=0.65) played all 29 turns with ZERO forfeits, ZERO truncations, finding 2 Straights (316, 320)
and 2 non-contiguous Flushes (252, 336) to reach 457/600 on Ante 1 Boss (The Pillar 600)!
Sweeping ALPHA = 0.72, 0.80, 0.90 on our 18s 12-State Skill Gym + running BENCHMRK n=1 on the best!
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
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
SP8_65 = Path("/content/wsp_work/checkpoints/c109_spine8/c109_spine8_a65.pt")
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c111_sp8_boss")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    sp65 = torch.load(SP8_65, map_location="cpu", weights_only=False)
    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")

    gym = _build_12_skill_gym()
    g_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]

    best_sc, best_alpha, best_pt = -1, 0.72, None
    for alpha in (0.72, 0.80, 0.90):
        sc = alpha / 0.65
        sp_pt = str(OUT_DIR / f"c111_sp8_a{int(round(alpha*100))}.pt")
        torch.save({
            "deltas": {k: (v.float() * sc).bfloat16() for k, v in sp65["deltas"].items()},
            "meta": {"description": f"C111 8-Layer Spine alpha={alpha}"},
        }, sp_pt)
        e_try = [GF_PT, sp_pt, l39_r, l39_b]
        gresp = call({"cmd": "generate_batch", "items": g_items, "edit_pts": e_try, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        gouts = gresp["result"]["outputs"]
        cats, misses = {}, []
        for g in gym:
            ok, msg = _score_item(g, str(gouts.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
            if not ok: misses.append(f"{g['tag']}={msg}")
        tot_ok = sum(sum(v) for v in cats.values())
        print(f"  >>> [12-STATE SKILL GYM SP8 a={alpha:.2f}] SCORE={tot_ok:2d}/12 | " + " | ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()), flush=True)
        if misses: print(f"      MISSES: {'; '.join(misses)}", flush=True)
        if tot_ok > best_sc:
            best_sc, best_alpha, best_pt = tot_ok, alpha, sp_pt

    # Run BENCHMRK n=1 on the best alpha (and also run 2nd best if best < 3 blinds!)
    edit_pts = [GF_PT, best_pt, l39_r, l39_b]
    print(f"\n=== BENCHMRK n=1 ON BEST SP8 (a={best_alpha:.2f}, Skill Gym={best_sc}/12) ===", flush=True)
    resp = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": f"c111_sp8_a{int(round(best_alpha*100))}_benchmrk",
        "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)
    res = resp["result"]
    print(f"  >>> [BENCHMRK n=1 a={best_alpha:.2f}] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)
    if res.get("txt_path") and Path(res["txt_path"]).exists():
        dst = "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c111_n1_benchmrk.txt"
        shutil.copy2(res["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C111 SP8 BOSS PUSH TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

"""Cycle 113 (131): Recompile L39_E107 on C111 a=0.72 (558/600 on Ante 1 Boss, 0 tool errors!)
+ Sweep gentle Boss-Debuff Head scales (0.00, 0.10, 0.20) on BENCHMRK n=1 to smash past 600 into Ante 2+!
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
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
C111_A72 = Path("/content/wsp_work/checkpoints/c111_sp8_boss/c111_sp8_a72.pt")
C112_BH35 = Path("/content/wsp_work/checkpoints/c112_sp8_boss_head/c112_sp8_a72_bosshead.pt")
OUT_DIR = Path("/content/wsp_work/checkpoints/c113_boss_break")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")

    d72 = torch.load(C111_A72, map_location="cpu", weights_only=False)["deltas"]
    dbh = torch.load(C112_BH35, map_location="cpu", weights_only=False)["deltas"]
    # Exact dw_b = (C112_BH35 - C111_A72) (corresponds to scale 0.35)
    gym = _build_12_skill_gym()
    g_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]

    best_blinds, best_score_tag, best_epts = -1, "", None
    for frac, tag in ((0.20, "bh07"), (0.35, "bh12"), (0.55, "bh19")):
        sp_pt = str(OUT_DIR / f"c113_a72_{tag}.pt")
        deltas = {k: (d72[k].float() + frac * (dbh[k].float() - d72[k].float())).bfloat16() for k in d72}
        torch.save({"deltas": deltas, "meta": {"description": f"C113 a72 + {tag}"}}, sp_pt)
        e_try = [GF_PT, sp_pt, l39_r, l39_b]

        gresp = call({"cmd": "generate_batch", "items": g_items, "edit_pts": e_try, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        gouts = gresp["result"]["outputs"]
        cats = {}
        for g in gym:
            ok, _ = _score_item(g, str(gouts.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        gym_sc = sum(sum(v) for v in cats.values())
        print(f"  >>> [SKILL GYM {tag}] SCORE={gym_sc:2d}/12 | " + " | ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()), flush=True)

        resp = call({
            "cmd": "episode", "seed": "BENCHMRK", "run_id": f"c113_{tag}_benchmrk",
            "edit_pts": e_try, "enable_thinking": True, "max_new_tokens": 1536,
            "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)
        res = resp["result"]
        print(
            f"  >>> [BENCHMRK {tag}] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} "
            f"best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} "
            f"errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)",
            flush=True,
        )
        if res["blinds_beaten"] > best_blinds:
            best_blinds, best_score_tag, best_epts = res["blinds_beaten"], tag, e_try
            if res.get("txt_path") and Path(res["txt_path"]).exists():
                dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c113_best_{tag}_benchmrk.txt"
                shutil.copy2(res["txt_path"], dst)
                print(f"  [COPIED BEST TRANSCRIPT] -> {dst}", flush=True)

    e_dir = call({"cmd": "english_control", "edit_pts": best_epts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": best_epts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [BEST {best_score_tag} ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C113 BOSS BREAK TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

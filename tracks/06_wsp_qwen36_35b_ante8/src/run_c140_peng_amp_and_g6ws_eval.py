"""Cycle 140 (165): Print saved `c138_peng_amp135` 4-seed results + benchmark `raw_sft + G6_ws`
and `peng_amp135 + G6_ws` (our zero-bleed 5/5 shop guard!) on 4-seed parallel batch + Dual `ENG_LEAK`!
"""

from __future__ import annotations

import time
from pathlib import Path

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.run_c64_fast_core import restart_worker_v5

E6 = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3 = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2 = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
R125 = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_router_E107.pt"
G6 = "/content/wsp_work/checkpoints/c119_l39_g6_legality/c119_c110_plus_g6ws_E107.pt"
RAW = "/content/wsp_work/checkpoints/c137_micro_sft/c137_raw_sft.pt"
AMP = "/content/wsp_work/checkpoints/c137_micro_sft/c137_peng_amp135.pt"


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    epd = Path("/content/wsp_work/results/episodes")
    print("=== SAVED C138 PENG_AMP135 4-SEED RESULTS ===", flush=True)
    for p in sorted(epd.glob("c138_peng_amp135_*.txt")):
        lines = p.read_text(encoding="utf-8").splitlines()
        print(" ", p.name, "|", " | ".join(lines[3:6]), flush=True)

    seeds = ["BENCHMRK", "VAL01", "VAL02", "VAL03"]
    for tag, pts in (
        ("raw_sft_g6ws", [E6, GF, GM3, GT2, R125, G6, RAW]),
        ("peng_amp135_g6ws", [E6, GF, GM3, GT2, R125, G6, AMP]),
    ):
        r = call({
            "cmd": "episode_batch", "seeds": seeds, "run_prefix": f"c140_{tag}",
            "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1536,
            "max_turns": 260, "stop_on_ante8_win": False,
        }, 1000)["result"]
        eps = r.get("episodes", [])
        tot = sum(int(e.get("blinds_beaten", 0)) for e in eps)
        print(f"\n=== 4-SEED {tag} (wall={r.get('wall_sec')}s | TOT={tot} | mean={tot/4.0:.2f}/seed) ===", flush=True)
        for e in eps:
            print(f"  {e['seed']:8s}: A{e['final_ante']} b={e['blinds_beaten']} best={e['best_hand_str']} {e['termination_reason']} legal={e['legal_turns']}/{e['total_turns']}", flush=True)
        for thk in (False, True):
            el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
            print(f"  [ENG_LEAK {tag} think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c140_peng_amp_and_g6ws_eval] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

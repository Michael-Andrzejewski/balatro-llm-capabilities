"""Cycle 124 (144): Gentle-Scale Sweep of `gf_game_math` (`L21_E143 + L26_E084 + L29_E145`,
which just hit a NEW ALL-TIME RECORD `7/8` on Strategy Gym!) + `max_new_tokens=2048` (`1x4096` bucket)
Canonical Turn-0 `BENCHMRK` Push!

Tests:
  1. `gf_game_math` at gentle scales (`0.35, 0.55, 0.75`) on top of `GF_PT + BH07_PT + c110_L39`
     on BOTH 12-State Skill Gym (`batch_size=12`) and 8-State Strategy Gym (`batch_size=8`).
  2. Canonical Turn-0 `BENCHMRK` (`max_new_tokens=2048`, `retry_then_forfeit`) on:
     (a) `bh07` (clean baseline at `2048t` to measure exact impact of eliminating 1,536t truncations!),
     (b) Top `gf_game_math` scale winner!
  3. Dual `ENG_LEAK` check (`direct` + `think`).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.state_harvester import harvest_seed_states, round_robin_by_seed

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
GF_MATH_PT = Path("/content/wsp_work/checkpoints/c123_goodfire_v2/c123_gf_game_math.pt")
OUT_DIR = Path("/content/wsp_work/checkpoints/c124_gf_math_sweep")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()

    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")

    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]

    def _eval(pts: list[str], tag: str) -> tuple[int, int]:
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o1 = r1["result"]["outputs"]
        cats: dict[str, list[bool]] = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o1.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        o2 = r2["result"]["outputs"]
        st_ok = sum(int(_score_strat(g, str(o2.get(g["tag"]) or ""))[0]) for g in st_gym)
        print(f"  >>> [{tag:14s}] SKILL_GYM={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + f") | STRAT_GYM={st_ok}/{len(st_gym)}", flush=True)
        return sk_ok, st_ok

    raw_math = torch.load(GF_MATH_PT, map_location="cpu", weights_only=False)["deltas"]
    # Drop redundant L21_E129 (already 12/12 on Balatro!) and keep only the 3 newly unlocked math/game experts!
    core3 = {k: v.float() for k, v in raw_math.items() if not k.endswith(".129")}

    best_tot, best_tag, best_pts = -1, "", None
    for sc in (0.35, 0.55, 0.75):
        tag = f"gm3_{int(sc*100):02d}"
        pt = str(OUT_DIR / f"c124_{tag}.pt")
        torch.save({"deltas": {k: (sc * v).bfloat16() for k, v in core3.items()}, "meta": {"description": f"C124 {tag}"}}, pt)
        pts = [GF_PT, pt, BH07_PT, l39_r, l39_b]
        sk_ok, st_ok = _eval(pts, tag)
        if sk_ok + st_ok > best_tot:
            best_tot, best_tag, best_pts = sk_ok + st_ok, tag, pts

    # Run canonical Turn-0 BENCHMRK at max_new_tokens=2048 on BOTH bh07_base AND best gm3!
    base_pts = [GF_PT, BH07_PT, l39_r, l39_b]
    for label, pts in (("bh07_2048", base_pts), (f"{best_tag}_2048", best_pts)):
        ep = call({
            "cmd": "episode", "seed": "BENCHMRK", "run_id": f"c124_{label}_benchmrk",
            "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 2048,
            "max_turns": 500, "stop_on_ante8_win": False,
        }, 1500)["result"]
        print(
            f"  >>> [BENCHMRK {label:12s}] A{ep['final_ante']} blinds={ep['blinds_beaten']} won8={ep['won_ante8']} "
            f"best={ep['best_hand_str']} legal={ep['legal_turns']}/{ep['total_turns']} term={ep['termination_reason']} "
            f"errs={ep['error_breakdown']} | {ep['total_gen_sec']}s ({ep['tok_s']} tok/s)",
            flush=True,
        )
        if ep.get("txt_path") and Path(ep["txt_path"]).exists():
            dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c124_{label}_benchmrk.txt"
            shutil.copy2(ep["txt_path"], dst)
            print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c124_gf_math_2048] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

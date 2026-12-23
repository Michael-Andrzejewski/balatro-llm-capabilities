"""Cycle 134 (156): Gentle Early-Layer (`L5..L19`) Scale Sweep (`0.12, 0.20, 0.28`) on our
18-Expert Full-Depth Goodfire Spine (`c131_e6` + `c96` + `gm3_55` + `gt2_55` + `bh07` + `c125_L39`)!

In `c131`, `e6` peaked at the lowest tested scale `0.35` (`10/12` Skill Gym, `4/4` seeds clearing blinds,
`9` total blinds, `1,288` on `BENCHMRK`, `1,296` on `VAL02`), while `0.55`/`0.75` dropped to `5/12`.
Sweeping `(0.12, 0.20, 0.28)` targets the exact sweet spot where BOTH `SKILL_GYM >= 10/12` AND
`STRAT_GYM >= 6/8` hold simultaneously — then evaluates the winner on the 4-seed parallel batch + dual `ENG_LEAK`!
"""

from __future__ import annotations

import os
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

E6_35_PT = Path("/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt")
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c134_e6_gentle")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()

    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")
    raw35 = torch.load(E6_35_PT, map_location="cpu", weights_only=False)["deltas"]

    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]

    best_tot, best_tag, best_pts = -1, "", None
    for sc in (0.12, 0.20, 0.28):
        tag = f"e6_{int(sc*100):02d}"
        pt = str(OUT_DIR / f"c134_{tag}.pt")
        mult = sc / 0.35
        torch.save({"deltas": {k: (mult * v.float()).bfloat16() for k, v in raw35.items()}, "meta": {"description": f"C134 {tag}"}}, pt)
        pts = [pt, GF_PT, GM3_PT, GT2_PT, BH07_PT, l39_r, l39_b]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o1 = r1["result"]["outputs"]
        cats = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o1.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        o2 = r2["result"]["outputs"]
        st_ok = sum(int(_score_strat(g, str(o2.get(g["tag"]) or ""))[0]) for g in st_gym)
        print(f"  >>> [{tag}] SKILL_GYM={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + f") | STRAT_GYM={st_ok}/{len(st_gym)} | TOT={sk_ok+st_ok}/20", flush=True)
        if sk_ok + st_ok > best_tot:
            best_tot, best_tag, best_pts = sk_ok + st_ok, tag, pts

    print(f"\n=== 4-SEED PARALLEL BATCH ON WINNER: {best_tag} (tot={best_tot}/20) ===", flush=True)
    r = call({
        "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
        "run_prefix": f"c134_{best_tag}", "edit_pts": best_pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 180, "stop_on_ante8_win": False,
    }, 1000)["result"]
    print(f"  >>> [4-SEED {best_tag}] wall={r.get('wall_sec')}s", flush=True)
    tot_b = 0
    for e in r.get("episodes", []):
        tot_b += int(e.get("blinds_beaten", 0))
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    print(f"  >>> [4-SEED TOTAL BLINDS] {tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c134_e6_gentle] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

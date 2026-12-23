"""Cycle 142 (169): Audit why `r2_raw` (`31/38` Gyms, `best=316`, `94.6%` legal!) got `b=0`,
then test 2 zero-training Weight-Space Surgical Fixes on the 4-seed parallel batch (`BENCHMRK, VAL01..03`):
  1. `r2_sh_only`: Keep ONLY `L12..L39` `shared_expert.down_proj` from `c141_r2_raw` (drop `ATTN_O` L23..39
     in case `ATTN_O` shifted `blind_select` to `skip_blind`!).
  2. `soup_r1_r2`: Exact 50/50 weight-space soup of `c137_raw_sft` (11 blinds, Ante 3 b=5) + `r2_sh_only` (31/38 Gyms)!
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.run_c64_fast_core import restart_worker_v5

E6 = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3 = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2 = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
R125 = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_router_E107.pt"
B125 = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_swarm_bank_E107.pt"
R1_PT = Path("/content/wsp_work/checkpoints/c137_micro_sft/c137_raw_sft.pt")
R2_PT = Path("/content/wsp_work/checkpoints/c141_micro_sft_r2/c141_r2_raw.pt")
OUT_DIR = Path("/content/wsp_work/checkpoints/c142_r2_soup")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()

    epd = Path("/content/wsp_work/results/episodes")
    print("=== AUDIT C141 R2_RAW TURN 0..2 ===", flush=True)
    for nm in ("c141_r2_raw_benchmrk.txt", "c141_r2_raw_val01.txt"):
        p = epd / nm
        if p.exists():
            res_lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith(("TURN ", "[RESULT]"))][:10]
            print(f"--- {nm} ---", flush=True)
            for ln in res_lines:
                print(" ", ln, flush=True)

    d1 = torch.load(R1_PT, map_location="cpu", weights_only=False)["deltas"]
    d2 = torch.load(R2_PT, map_location="cpu", weights_only=False)["deltas"]

    # 1. r2_sh_only (drop self_attn.o_proj)
    d2_sh = {k: v for k, v in d2.items() if "shared_expert.down_proj" in k}
    pt_sh = str(OUT_DIR / "c142_r2_sh_only.pt")
    torch.save({"deltas": d2_sh, "meta": {"description": "C142 R2 shared_expert only"}}, pt_sh)

    # 2. 50/50 Weight-Space Soup of R1 (c137) + R2_sh_only (c141)
    all_keys = sorted(set(d1.keys()) | set(d2_sh.keys()))
    d_soup = {}
    for k in all_keys:
        if k in d1 and k in d2_sh:
            d_soup[k] = (0.5 * d1[k].float() + 0.5 * d2_sh[k].float()).bfloat16()
        elif k in d1:
            d_soup[k] = (0.5 * d1[k].float()).bfloat16()
        else:
            d_soup[k] = (0.5 * d2_sh[k].float()).bfloat16()
    pt_soup = str(OUT_DIR / "c142_soup_r1_r2sh.pt")
    torch.save({"deltas": d_soup, "meta": {"description": "C142 50/50 Soup R1 + R2_sh"}}, pt_soup)

    base = [E6, GF, GM3, GT2, R125, B125]
    seeds = ["BENCHMRK", "VAL01", "VAL02", "VAL03"]
    for tag, pt in (("r2_sh_only", pt_sh), ("soup_r1_r2sh", pt_soup)):
        pts = base + [pt]
        r = call({
            "cmd": "episode_batch", "seeds": seeds, "run_prefix": f"c142_{tag}",
            "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1536,
            "max_turns": 300, "stop_on_ante8_win": False,
        }, 1200)["result"]
        eps = r.get("episodes", [])
        tot = sum(int(e.get("blinds_beaten", 0)) for e in eps)
        print(f"\n=== 4-SEED {tag} (wall={r.get('wall_sec')}s | TOT={tot} | mean={tot/4.0:.2f}/seed) ===", flush=True)
        for e in eps:
            print(f"  {e['seed']:8s}: A{e['final_ante']} b={e['blinds_beaten']} best={e['best_hand_str']} {e['termination_reason']} legal={e['legal_turns']}/{e['total_turns']}", flush=True)
        for thk in (False, True):
            el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
            print(f"  [ENG_LEAK {tag} think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c142_r2_audit_and_soup] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

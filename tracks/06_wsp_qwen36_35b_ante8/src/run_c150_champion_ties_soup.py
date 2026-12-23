"""Cycle 150 (177): Zero-SGD Multi-Champion Full-Rank Weight-Space Soup & TIES-Merge (`c148` + `c137` + `c142`).

Combines our 3 complementary all-time champions with ZERO extra gradient steps and ZERO destructive rank truncation:
  - `c148_star_rat_raw.pt` : `VAL02` Ante 3 `b=7` (`best=4,900`), `VAL03` `b=2` (`1,152`), `LEGAL 11/12`, `0/4` forfeits!
  - `c137_raw_sft.pt`      : `11` blinds / 4 seeds, `BENCHMRK` A3 `b=5` (`1,160`), `VAL01` A2 `b=4` (`528`), `STRAT 8/8`!
  - `c142_r2_sh_only.pt`   : `VAL01` A3 `b=5`, `31/38` Gyms, `0/4` forfeits!

Tests 3 full-rank zero-SGD merges on 4 Gyms (38 items) + 4-Seed Parallel Batch (`BENCHMRK, VAL01..03`, `max_turns=350`) + Dual `ENG_LEAK`:
  1. `c150_soup_148_137`     : Full-rank 50/50 linear soup of `c148` + `c137`.
  2. `c150_ties_3champ`      : Full-rank TIES-Merge (sign-consensus across `c148`, `c137`, `c142`).
  3. `c150_soup_peng_fullr`  : Full-rank `P_eng` English-nullspace projection of `c150_soup_148_137` (1.10x norm restoration, NO rank truncation!).
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
CACHE_DIR = Path("/content/wsp_work/cache")
E6_PT = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
R125_PT = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_router_E107.pt"
B125_PT = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_swarm_bank_E107.pt"
from src.state_harvester import harvest_seed_states, round_robin_by_seed

C137_PT = "/content/wsp_work/checkpoints/c137_micro_sft/c137_raw_sft.pt"
C142_PT = "/content/wsp_work/checkpoints/c142_r2_soup/c142_r2_sh_only.pt"
C148_PT = "/content/wsp_work/checkpoints/c148_star_rationalization/c148_star_rat_raw.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c150_champion_ties_soup")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _ties_merge(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Exact TIES-Merge: elect majority sign by magnitude sum, then average only sign-agreed entries."""
    stack = torch.stack([t.float() for t in tensors], dim=0)
    sign_sum = stack.sum(dim=0)
    elected_sign = torch.sign(sign_sum)
    agree = (torch.sign(stack) == elected_sign.unsqueeze(0)) & (stack != 0)
    cnt = agree.sum(dim=0).clamp(min=1).float()
    merged = (stack * agree.float()).sum(dim=0) / cnt
    return merged.bfloat16()


def _peng_fullrank(dW: torch.Tensor, key: str, ns_U: dict, scale: float = 1.10) -> torch.Tensor:
    d = dW.float()
    if "shared_expert.down_proj" in key:
        li = int(key.split(".")[2])
        U_sh = ns_U.get(key)
        if U_sh is not None:
            Us = U_sh.float()
            d = d - (d @ Us) @ Us.T
        U_out = ns_U.get(f"model.layers.{li + 1}.mlp.gate.weight")
        if U_out is not None:
            Uo = U_out.float()
            d = d - Uo @ (Uo.T @ d)
    elif ".mlp.gate.row." in key:
        li = int(key.split(".")[2])
        U_g = ns_U.get(f"model.layers.{li}.mlp.gate.weight")
        if U_g is not None:
            Ug = U_g.float()
            d = d - Ug @ (Ug.T @ d)
    return (scale * d).bfloat16()


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()

    d137 = torch.load(C137_PT, map_location="cpu", weights_only=False)["deltas"]
    d142 = torch.load(C142_PT, map_location="cpu", weights_only=False)["deltas"]
    d148 = torch.load(C148_PT, map_location="cpu", weights_only=False)["deltas"]
    ns_U = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False).get("U", {})

    all_keys = sorted(set(d137.keys()) | set(d142.keys()) | set(d148.keys()))
    soup_148_137: dict[str, torch.Tensor] = {}
    ties_3champ: dict[str, torch.Tensor] = {}
    soup_peng_fullr: dict[str, torch.Tensor] = {}

    cos_list = []
    for k in all_keys:
        if k in d148 and k in d137:
            c = float(torch.nn.functional.cosine_similarity(d148[k].float().flatten(), d137[k].float().flatten(), dim=0).item())
            if "shared_expert" in k:
                cos_list.append((int(k.split(".")[2]), c))
            s = (0.55 * d148[k].float() + 0.45 * d137[k].float()).bfloat16()
            soup_148_137[k] = s
        elif k in d148:
            soup_148_137[k] = (0.55 * d148[k].float()).bfloat16()
        elif k in d137:
            soup_148_137[k] = (0.45 * d137[k].float()).bfloat16()

        if k in soup_148_137:
            soup_peng_fullr[k] = _peng_fullrank(soup_148_137[k], k, ns_U, scale=1.10)

        present = [d[k] for d in (d148, d137, d142) if k in d]
        if len(present) == 1:
            ties_3champ[k] = (0.5 * present[0].float()).bfloat16()
        else:
            ties_3champ[k] = _ties_merge(present)

    mean_cos = sum(c for _, c in cos_list) / max(1, len(cos_list))
    print(f"=== C150 MECHINTERP GEOMETRY: mean cos(c148, c137) across {len(cos_list)} shared_expert layers = {mean_cos:+.3f} ===", flush=True)

    p_soup = str(OUT_DIR / "c150_soup_148_137.pt")
    p_ties = str(OUT_DIR / "c150_ties_3champ.pt")
    p_peng = str(OUT_DIR / "c150_soup_peng_fullr.pt")
    torch.save({"deltas": soup_148_137, "meta": {"description": "C150 Full-Rank 55/45 Soup c148 + c137"}}, p_soup)
    torch.save({"deltas": ties_3champ, "meta": {"description": "C150 Full-Rank TIES-Merge c148 + c137 + c142"}}, p_ties)
    torch.save({"deltas": soup_peng_fullr, "meta": {"description": "C150 Full-Rank P_eng 1.10x Soup c148 + c137"}}, p_peng)

    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    ec_gym = _build_6_econ_gym(va_sh)
    leg_gym = build_12_legality_gym()
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    base = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT]
    for tag, pt in (("c150_soup148_137", p_soup), ("c150_ties_3champ", p_ties), ("c150_peng_fullr", p_peng)):
        pts = base + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        print(f"  >>> [{tag:16s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

        r = call({
            "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
            "run_prefix": tag, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 350, "stop_on_ante8_win": False,
        }, 1200)["result"]
        eps = r.get("episodes", [])
        tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
        print(f"  >>> [4-SEED {tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
        for e in eps:
            print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
        for thk in (False, True):
            el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
            print(f"  [ENG_LEAK {tag} think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c150_champion_ties_soup] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

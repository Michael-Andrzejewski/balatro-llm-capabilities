"""Cycle 144 (171): Zero-SGD Mechinterp Dissection & Augmentation of `c143_star_rl_sh.pt`.

1. Per-layer SVD dissection of `c143_star_rl_sh` (`L12..L39` `shared_expert.down_proj`)
   + cosine similarity vs `c137_raw_sft` (R1) and `c142_r2_sh_only` (R2).
2. Builds 3 zero-SGD Mechinterp-augmented checkpoints (NO extra gradient steps):
   - `c144_peng_r4_amp125`: Double-sided `P_eng` + Rank-4 SVD denoise + 1.25x norm compensation.
   - `c144_peng_r2_amp135`: Double-sided `P_eng` + Rank-2 SVD denoise + 1.35x amplification.
   - `c144_soup_star_r1`: 50/50 weight-space soup of `c143_star_rl_sh` + `c137_raw_sft` (`P_eng` + 1.20x).
3. Evaluates all 3 on the 4-Gym Suite (38 held-out VAL_SEEDS items) + 4-Seed Parallel Batch
   (`BENCHMRK, VAL01..03`, `max_turns=350`) + Dual `ENG_LEAK` (direct & thinking).
4. Prints the last 8 turns of the deepest episode for Specialist #1-#4 Ante 3-6 failure audit.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.state_harvester import round_robin_by_seed
from src.run_c64_fast_core import ensure_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ

CACHE_DIR = Path("/content/wsp_work/cache")
E6 = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3 = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2 = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
R125 = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_router_E107.pt"
B125 = "/content/wsp_work/checkpoints/c125_gf10_bh07_l39/c125_swarm_bank_E107.pt"

R1_PT = Path("/content/wsp_work/checkpoints/c137_micro_sft/c137_raw_sft.pt")
R2_PT = Path("/content/wsp_work/checkpoints/c142_r2_soup/c142_r2_sh_only.pt")
STAR_PT = Path("/content/wsp_work/checkpoints/c143_star_rl/c143_star_rl_sh.pt")
OUT_DIR = Path("/content/wsp_work/checkpoints/c144_star_mechinterp")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _peng_svd(dW: torch.Tensor, key_w: str, ns_U: dict, rank: int, scale: float) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(dW.float(), full_matrices=False)
    k = min(rank, S.shape[0])
    d = (U[:, :k] * S[:k].unsqueeze(0)) @ Vh[:k, :]
    li = int(key_w.split(".")[2])
    U_sh = ns_U.get(key_w)
    if U_sh is not None:
        Us = U_sh.float()
        d = d - (d @ Us) @ Us.T
    U_out = ns_U.get(f"model.layers.{li + 1}.mlp.gate.weight")
    if U_out is not None:
        Uo = U_out.float()
        d = d - Uo @ (Uo.T @ d)
    return (scale * d).bfloat16()


def main() -> None:
    t0 = time.perf_counter()
    ensure_worker_v5()

    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    ns_U = ns.get("U", {})

    d_star = torch.load(STAR_PT, map_location="cpu", weights_only=False)["deltas"]
    d_r1 = torch.load(R1_PT, map_location="cpu", weights_only=False)["deltas"]
    d_r2 = torch.load(R2_PT, map_location="cpu", weights_only=False)["deltas"]

    print("=== PHASE 1: MECHINTERP SVD & COSINE DISSECTION OF C143 STaR-RL ===", flush=True)
    r4_amp125: dict[str, torch.Tensor] = {}
    r2_amp135: dict[str, torch.Tensor] = {}
    soup_star_r1: dict[str, torch.Tensor] = {}
    rows = []

    for k in sorted(d_star.keys()):
        if "shared_expert.down_proj" not in k:
            continue
        li = int(k.split(".")[2])
        dw = d_star[k].float()
        _, S, _ = torch.linalg.svd(dw, full_matrices=False)
        tot_e = max(1e-12, float((S ** 2).sum().item()))
        r1_p = 100.0 * float((S[0] ** 2).item()) / tot_e
        r2_p = 100.0 * float((S[:2] ** 2).sum().item()) / tot_e
        frob = float(dw.norm().item())
        c_r1 = float(torch.nn.functional.cosine_similarity(dw.flatten(), d_r1[k].float().flatten(), dim=0).item()) if k in d_r1 else 0.0
        c_r2 = float(torch.nn.functional.cosine_similarity(dw.flatten(), d_r2[k].float().flatten(), dim=0).item()) if k in d_r2 else 0.0
        rows.append((frob, li, r1_p, r2_p, c_r1, c_r2))

        r4_amp125[k] = _peng_svd(dw, k, ns_U, rank=4, scale=1.25)
        r2_amp135[k] = _peng_svd(dw, k, ns_U, rank=2, scale=1.35)
        if k in d_r1:
            d_mix = 0.5 * dw + 0.5 * d_r1[k].float()
        else:
            d_mix = 0.5 * dw
        soup_star_r1[k] = _peng_svd(d_mix, k, ns_U, rank=4, scale=1.20)

    # Preserve any R1-only shared_expert keys (if any) in soup_star_r1
    for k, v in d_r1.items():
        if "shared_expert.down_proj" in k and k not in soup_star_r1:
            soup_star_r1[k] = _peng_svd(0.5 * v.float(), k, ns_U, rank=4, scale=1.20)

    rows.sort(reverse=True)
    print("  [TOP-10 LAYERS BY FROBENIUS NORM IN C143 STaR-RL]:", flush=True)
    for frob, li, r1_p, r2_p, c_r1, c_r2 in rows[:10]:
        print(f"    L{li:02d}: frob={frob:.4f} | r1={r1_p:4.1f}% r2={r2_p:4.1f}% | cos(R1)={c_r1:+.3f} cos(R2)={c_r2:+.3f}", flush=True)

    p_r4 = str(OUT_DIR / "c144_peng_r4_amp125.pt")
    p_r2 = str(OUT_DIR / "c144_peng_r2_amp135.pt")
    p_sp = str(OUT_DIR / "c144_soup_star_r1.pt")
    torch.save({"deltas": r4_amp125, "meta": {"description": "C144 STaR-RL P_eng Rank-4 Amp 1.25x"}}, p_r4)
    torch.save({"deltas": r2_amp135, "meta": {"description": "C144 STaR-RL P_eng Rank-2 Amp 1.35x"}}, p_r2)
    torch.save({"deltas": soup_star_r1, "meta": {"description": "C144 50/50 Soup (STaR-RL + R1) P_eng R4 1.20x"}}, p_sp)

    print("\n=== PHASE 2: 4-GYM SUITE (38 HELD-OUT VAL_SEEDS ITEMS) ===", flush=True)
    va_b = json.loads((CACHE_DIR / "v5_val_buckets.json").read_text(encoding="utf-8"))
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    ec_gym = _build_6_econ_gym(va_sh)
    leg_gym = build_12_legality_gym()
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    base = [E6, GF, GM3, GT2, R125, B125]
    candidates = [
        ("peng_r4_amp125", p_r4),
        ("peng_r2_amp135", p_r2),
        ("soup_star_r1", p_sp),
    ]
    gym_scores = []
    for tag, pt in candidates:
        pts = base + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        tot = sk_ok + st_ok + ec_ok + leg_ok
        gym_scores.append((tot, tag, pt))
        print(f"  >>> [{tag:15s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={tot}/38", flush=True)

    gym_scores.sort(reverse=True)
    print("\n=== PHASE 3: 4-SEED PARALLEL BATCH ON TOP-2 VARIANTS + DUAL ENG_LEAK ===", flush=True)
    best_ep_file = None
    best_blinds = -1
    for _, tag, pt in gym_scores[:2]:
        pts = base + [pt]
        r = call({
            "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
            "run_prefix": f"c144_{tag}", "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 350, "stop_on_ante8_win": False,
        }, 1200)["result"]
        eps = r.get("episodes", [])
        tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
        print(f"  >>> [4-SEED c144_{tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
        for e in eps:
            print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
            if int(e.get("blinds_beaten", 0)) > best_blinds:
                best_blinds = int(e.get("blinds_beaten", 0))
                best_ep_file = Path(f"/content/wsp_work/results/episodes/c144_{tag}_{str(e.get('seed')).lower()}.txt")
        for thk in (False, True):
            el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
            print(f"  [ENG_LEAK c144_{tag} think={thk}] leak={el}", flush=True)

    if best_ep_file and best_ep_file.exists():
        print(f"\n=== PHASE 4: DEEPEST EPISODE TAIL ({best_ep_file.name}, b={best_blinds}) ===", flush=True)
        lines = [ln for ln in best_ep_file.read_text(encoding="utf-8").splitlines() if ln.startswith(("TURN ", "[RESULT]", "[TOOL]", "[ERR]"))]
        for ln in lines[-16:]:
            print(" ", ln[:220], flush=True)

    print(f"\n[DONE c144_star_mechinterp] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

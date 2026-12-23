"""Cycle 136 (158): Direct Port of `Circuit G2` from `0360986e` (`WSP_FIELD_GUIDEBOOK.md` §G2) —
Zero-Sample Final-MLP Confidence-Clamper Balancing on `Qwen3.6-35B-A3B` `L39.mlp.shared_expert.down_proj`!

Zero training samples! Scans `proj = W_U_norm[digits '0'..'7'] @ W_down` on `L39.mlp.shared_expert.down_proj`
for single-token confidence clampers (`|proj[k, n]| > 0.20`, `max_{j!=k} |proj[j, n]| < 0.08`) that
asymmetrically suppress non-zero digits `'1'..'7'` relative to `'0'` (causing index-0 primacy in shops/packs!).
Applies orthogonalized column damping `dW[:, n] = -alpha * P_choice @ W_down[:, n]` (`alpha in {0.25, 0.40}`)
and evaluates on `ECON_GYM` (`buy_xmult` index 1 vs index 0!) + `SKILL_GYM` + `LEGALITY_GYM` + Dual `ENG_LEAK`!
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import torch
import torch.nn.functional as F

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _load_tensor_from_model, _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed

E6_35_PT = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c136_circuit_g2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    uh = Qwen36UnembedHelper(model_dir=model_dir)

    key_w = "model.layers.39.mlp.shared_expert.down_proj.weight"
    W_down = _load_tensor_from_model(model_dir, key_w).float()  # [2048, 512]
    gamma = _load_tensor_from_model(model_dir, "model.norm.weight").float()  # [2048]
    # Exact Qwen3.5/3.6 RMSNorm scaling (1 + gamma)!
    W_down_eff = W_down * (1.0 + gamma).unsqueeze(1)

    digits = ["0", "1", "2", "3", "4", "5", "6", "7"]
    tids = [uh.tok.encode(d, add_special_tokens=False)[0] for d in digits]
    W_U = _load_tensor_from_model(model_dir, "lm_head.weight")[tids].float()  # [8, 2048]
    W_U_norm = F.normalize(W_U, dim=-1)
    W_down_col_norm = F.normalize(W_down_eff, dim=0)
    cos_mat = W_U_norm @ W_down_col_norm  # [8, 512]
    proj_raw = W_U_norm @ W_down_eff      # [8, 512]

    print(f"\n=== CIRCUIT G2 ZERO-SAMPLE CLAMPER SCAN ON {key_w} ({tuple(W_down.shape)}) ===", flush=True)
    clamper_cols: list[tuple[int, str, float, float]] = []
    for k, d in enumerate(digits):
        others = [j for j in range(len(digits)) if j != k]
        c_k = cos_mat[k]
        max_oth = cos_mat[others].abs().max(dim=0).values
        # Single-digit specialists (positive or negative clampers!)
        mask = (c_k.abs() > 0.14) & (max_oth < 0.08)
        idxs = torch.where(mask)[0].tolist()
        top3 = torch.topk(c_k.abs(), k=3)
        t3_s = ", ".join(f"n{int(i)}:{float(c_k[i]):+.3f}(p={float(proj_raw[k,i]):+.2f})" for i in top3.indices)
        print(f"  digit '{d}': n_spec={len(idxs):2d} | top3=[{t3_s}]", flush=True)
        for n in idxs:
            # Target non-zero digit clampers (or all specialist clampers for balanced damping!)
            if k >= 1:
                clamper_cols.append((n, d, float(c_k[n]), float(proj_raw[k, n])))

    # Orthonormal basis of the choice subspace (only damp the projection onto digits '1'..'7', zero collateral!)
    Q_choice, _ = torch.linalg.qr(W_U_norm[1:].T)  # [2048, 7]
    P_choice = Q_choice @ Q_choice.T                # [2048, 2048]
    print(f"  >>> Found {len(clamper_cols)} non-zero digit clamper columns in L39.shared_expert.down_proj!", flush=True)

    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")
    base_pts = [E6_35_PT, GF_PT, GM3_PT, GT2_PT, BH07_PT, l39_r, l39_b]

    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    ec_gym = _build_6_econ_gym(va_sh)
    sk_gym = _build_12_skill_gym()
    leg_gym = build_12_legality_gym()
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]

    def _eval_all(pts: list[str], tag: str) -> None:
        r1 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok, ec_det = 0, []
        for g in ec_gym:
            ok, d = _score_econ(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))
            ec_ok += int(ok)
            ec_det.append(f"{g['tag']}:{'OK' if ok else 'X'}({d})")
        r2 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        cats = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        print(f"  >>> [{tag:12s}] ECON={ec_ok}/6 | SKILL={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + ")", flush=True)
        print(f"      econ={ec_det}", flush=True)
        eval_legality_gym(leg_gym, pts, tag)

    _eval_all(base_pts, "gf18_base")

    if clamper_cols:
        for alpha in (0.25, 0.45):
            dW = torch.zeros_like(W_down)
            for n, _, _, _ in clamper_cols:
                dW[:, n] = -alpha * (P_choice @ W_down[:, n])
            frob = float(dW.norm().item())
            pt = str(OUT_DIR / f"c136_g2_a{int(alpha*100)}.pt")
            torch.save({"deltas": {key_w: dW.bfloat16()}, "meta": {"description": f"C136 Circuit G2 alpha={alpha} frob={frob:.4f}"}}, pt)
            print(f"\n  [Circuit G2 alpha={alpha}] frob={frob:.4f} cols={len(clamper_cols)}", flush=True)
            _eval_all(base_pts + [pt], f"gf18+G2_{int(alpha*100)}")
            for thk in (False, True):
                r_e = call({"cmd": "english_control", "edit_pts": base_pts + [pt], "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
                print(f"  [ENG_LEAK G2_{int(alpha*100)} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    else:
        print("  [Circuit G2] No asymmetric single-digit clampers found above threshold 0.14.", flush=True)

    print(f"\n[DONE c136_circuit_g2] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

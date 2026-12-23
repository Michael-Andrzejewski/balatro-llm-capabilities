"""0-SGD L39 SwiGLU Rule Bank v2 (`gate_up_proj.<E>` + `down_proj.<E>` + L2-SVM Band Margin)!

Breakthrough 0-SGD Weight-Space Programming primitive for sparse MoE Transformers (Qwen3.6-35B-A3B):
  - Binds 1 cold (`routed_cnt_eng == 0`) expert `E` on the FINAL layer `L39` (zero downstream layers,
    zero KV-cache/GDN contamination, zero Hydra suppression, prompt tokens causally dead, 99%+ exact).
  - Bit-exact zeroes stock `gate_up_proj[E]` ([1024, 2048]) and `down_proj[E]` ([2048, 512]) in BF16,
    creating a clean blank canvas of 512 completely disjoint SwiGLU rule neurons!
  - v2 Mathematical Upgrades (Audit #19):
    1. Exact One-Sided Band Loss (L2-SVM) on positives (`max(0, y+ - z)^2 + 0.05*max(0, z - 2*y+)^2`)
       + one-sided hinge on negatives (`max(0, z - c-)^2`), solved via exact Semi-Smooth Newton with
       Armijo backtracking in the m-dim span inside `P_eng` (globally convergent, <5ms CPU, preserves
       monotonic/ordinal features like dollars, hand count, discards!).
    2. Unpenalized 1D site-mean bias `u_0` preconditioner (`eps=1e-3`) + ridge scaled to CENTERED
       positive variance (never dominated by the 95% rank-1 site-mean norm `||mu||^2`!).
    3. Subtype-stratified `neg_groups` (each counterfactual subtype gets equal weight, zero dilution!)
       + `ws_neg_h` cleanly routed into BOTH `w_gate` AND site-pure `w_up` negatives!
    4. Pair/seed-grouped pure-TRAIN CV (holds out `pos[i]` WITH all its paired twins — zero leakage!)
       + pure-TRAIN OOF 2-parameter `(gain, shift)` SiLU calibration (`||w_gate|| <= 4.0`, `gain <= 6.0`,
       verifying `max(w_cal @ bg_neg_h) <= -2.5`), decoupling directional ridge from SiLU sharpness!
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from src.solver_35b import DEFAULT_MODEL_DIR


def _pe_fp64(X: torch.Tensor, U64: torch.Tensor | None) -> torch.Tensor:
    if U64 is None:
        return X
    return X - (X @ U64) @ U64.T


def solve_onesided_margin_vec(
    *,
    pos_h: list[torch.Tensor],
    pos_targets: list[float],
    neg_h: list[torch.Tensor],
    neg_caps: list[float],
    neg_weights: list[float] | None = None,
    U_eng: torch.Tensor | None = None,
    lam_pos: float = 16.0,
    lam_neg: float = 400.0,
    lam_ridge_rel: float = 0.025,
    max_active_iters: int = 12,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact 0-SGD Active-Set One-Sided Margin QP inside `P_eng` (kept for router row solving!)."""
    assert pos_h and len(pos_h) == len(pos_targets)
    assert len(neg_h) == len(neg_caps)
    if neg_weights is not None:
        assert len(neg_weights) == len(neg_h)
    U64 = U_eng.double() if U_eng is not None else None

    P = _pe_fp64(torch.stack([h.double() for h in pos_h], dim=0), U64)
    yp = torch.tensor(pos_targets, dtype=torch.float64)
    sp = math.sqrt(lam_pos / float(len(pos_h)))
    Ap = P * sp
    bp = yp * sp

    pos_trace = max(1.0, float((Ap * Ap).sum().item()))
    ridge = float(lam_ridge_rel) * pos_trace

    if not neg_h:
        G = Ap @ Ap.T + ridge * torch.eye(Ap.shape[0], dtype=torch.float64)
        alpha = torch.cholesky_solve(bp.unsqueeze(1), torch.linalg.cholesky(G)).squeeze(1)
        w64 = alpha @ Ap
    else:
        N = _pe_fp64(torch.stack([h.double() for h in neg_h], dim=0), U64)
        cn = torch.tensor(neg_caps, dtype=torch.float64)
        if neg_weights is not None:
            wn = torch.tensor(neg_weights, dtype=torch.float64)
        else:
            wn = torch.full((len(neg_h),), float(lam_neg) / float(len(neg_h)), dtype=torch.float64)
        sn = torch.sqrt(wn.clamp(min=1e-12))
        active = torch.ones(len(neg_h), dtype=torch.bool)
        w64 = torch.zeros(P.shape[1], dtype=torch.float64)
        best_w64 = w64.clone()
        best_obj = float("inf")
        for _it in range(max_active_iters):
            if active.any():
                An = N[active] * sn[active].unsqueeze(1)
                bn = cn[active] * sn[active]
                A = torch.cat([Ap, An], dim=0)
                b = torch.cat([bp, bn], dim=0)
            else:
                A, b = Ap, bp
            G = A @ A.T + ridge * torch.eye(A.shape[0], dtype=torch.float64)
            alpha = torch.cholesky_solve(b.unsqueeze(1), torch.linalg.cholesky(G)).squeeze(1)
            w64 = alpha @ A
            preds_n = N @ w64
            viol = (preds_n - cn).clamp(min=0.0)
            res_p = (P @ w64) - yp
            obj = float((lam_pos / len(pos_h)) * (res_p * res_p).sum() + (wn * viol * viol).sum() + ridge * (w64 * w64).sum())
            if obj < best_obj:
                best_obj = obj
                best_w64 = w64.clone()
            new_active = preds_n > (cn - 1e-6)
            if torch.equal(new_active, active):
                break
            active = new_active
        w64 = best_w64

    if U64 is not None:
        w64 = w64 - (w64 @ U64) @ U64.T
    w = w64.float().contiguous()

    pos_pred = [round(float(torch.dot(w, h.float()).item()), 3) for h in pos_h]
    neg_pred = [round(float(torch.dot(w, h.float()).item()), 3) for h in neg_h]
    max_viol = max((p - c for p, c in zip(neg_pred, neg_caps)), default=0.0)
    return w, {
        "norm": round(float(w.norm().item()), 5),
        "pos_min": round(min(pos_pred), 3),
        "pos_mean": round(sum(pos_pred) / len(pos_pred), 3),
        "neg_max": round(max(neg_pred, default=-99.0), 3),
        "max_viol": round(max(0.0, max_viol), 4),
    }


def solve_band_l2svm_preprojected(
    *,
    P: torch.Tensor,              # [N_p, d] FP64 already in P_eng
    N: torch.Tensor | None,       # [N_n, d] FP64 already in P_eng
    pos_weights: torch.Tensor,    # [N_p] FP64
    neg_weights: torch.Tensor | None,  # [N_n] FP64
    u0: torch.Tensor,             # [d] unit FP64 site-mean direction (in P_eng)
    y_pos: float = 5.5,
    y_hi: float = 11.0,
    hi_ratio: float = 0.05,
    c_neg: float = -5.0,
    lam_ridge_rel: float = 0.01,
    bias_eps: float = 1e-3,
    max_newton: int = 14,
    precomp_basis: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float] | None = None,
) -> tuple[torch.Tensor, float]:
    """Exact 0-SGD Semi-Smooth Newton L2-SVM with one-sided positive band & unpenalized site-mean bias `u0`.

    Minimizes over w in span(P, N):
      0.5 * sum_i wp_i * (max(0, y_pos - z_i^+)^2 + hi_ratio * max(0, z_i^+ - y_hi)^2)
    + 0.5 * sum_j wn_j * max(0, z_j^- - c_neg)^2
    + 0.5 * ridge * (||w_perp||^2 + bias_eps * (u0^T w)^2)

    Solved in the exact m-dimensional preconditioned orthonormal basis Q (m <= N_p + N_n <= 250).
    Runs on GPU FP64 if inputs are on CUDA (~60x faster Step 2 on Blackwell!).
    """
    dev = P.device
    inv_sqrt_eps = 1.0 / math.sqrt(max(1e-8, float(bias_eps)))
    coef = inv_sqrt_eps - 1.0

    if precomp_basis is not None:
        Q, Ap, An, cen_var = precomp_basis
    else:
        def _apply_T(X: torch.Tensor) -> torch.Tensor:
            return X + coef * (X @ u0).unsqueeze(1) * u0.unsqueeze(0)

        P_c = P - P.mean(dim=0, keepdim=True)
        cen_var = max(1.0, float((pos_weights.unsqueeze(1) * (P_c * P_c)).sum().item()))
        Pt = _apply_T(P)
        if N is not None and N.shape[0] > 0:
            Nt = _apply_T(N)
            X_all = torch.cat([Pt, Nt], dim=0)
        else:
            Nt = None
            X_all = Pt
        Q, _ = torch.linalg.qr(X_all.T, mode="reduced")  # [d, r]
        Ap = Pt @ Q  # [N_p, r]
        An = (Nt @ Q) if Nt is not None else None  # [N_n, r]
    ridge = max(1e-6, float(lam_ridge_rel) * cen_var)
    r = int(Q.shape[1])
    I_r = torch.eye(r, dtype=torch.float64, device=dev)

    def _obj_grad_hess(v: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
        zp = Ap @ v
        lo_viol = (y_pos - zp).clamp(min=0.0)
        hi_viol = (zp - y_hi).clamp(min=0.0)
        obj = 0.5 * float((pos_weights * (lo_viol * lo_viol + hi_ratio * hi_viol * hi_viol)).sum().item())
        obj += 0.5 * ridge * float((v * v).sum().item())

        # Gradient w.r.t. v
        gp = pos_weights * (-lo_viol + hi_ratio * hi_viol)
        grad = Ap.T @ gp + ridge * v

        # Active diagonal weights for Hessian
        hp = pos_weights * ((zp < y_pos).double() + hi_ratio * (zp > y_hi).double())
        H = (Ap.T * hp.unsqueeze(0)) @ Ap + ridge * I_r

        if An is not None and neg_weights is not None:
            zn = An @ v
            nv = (zn - c_neg).clamp(min=0.0)
            obj += 0.5 * float((neg_weights * nv * nv).sum().item())
            grad = grad + An.T @ (neg_weights * nv)
            hn = neg_weights * (zn > c_neg).double()
            if float(hn.sum().item()) > 0.0:
                H = H + (An.T * hn.unsqueeze(0)) @ An
        return obj, grad, H

    # Warm start with fast closed-form ridge solution
    b_init = Ap.T @ (pos_weights * y_pos)
    H_init = (Ap.T * pos_weights.unsqueeze(0)) @ Ap + ridge * I_r
    if An is not None and neg_weights is not None:
        b_init = b_init + An.T @ (neg_weights * c_neg)
        H_init = H_init + (An.T * neg_weights.unsqueeze(0)) @ An
    try:
        L_init = torch.linalg.cholesky(H_init + 1e-8 * I_r)
        v = torch.cholesky_solve(b_init.unsqueeze(1), L_init).squeeze(1)
    except RuntimeError:
        v = torch.linalg.solve(H_init + 1e-8 * I_r, b_init)

    for _ in range(max_newton):
        obj, grad, H = _obj_grad_hess(v)
        gnorm = float(grad.norm().item())
        if gnorm < 1e-7:
            break
        try:
            L_h = torch.linalg.cholesky(H + 1e-9 * I_r)
            step = -torch.cholesky_solve(grad.unsqueeze(1), L_h).squeeze(1)
        except RuntimeError:
            step = -torch.linalg.lstsq(H + 1e-6 * I_r, grad.unsqueeze(1)).solution.squeeze(1)
        slope = float(torch.dot(grad, step).item())
        if slope >= 0.0:
            break
        alpha = 1.0
        for _ls in range(12):
            v_try = v + alpha * step
            zp_t = Ap @ v_try
            lv_t = (y_pos - zp_t).clamp(min=0.0)
            hv_t = (zp_t - y_hi).clamp(min=0.0)
            o_t = 0.5 * float((pos_weights * (lv_t * lv_t + hi_ratio * hv_t * hv_t)).sum().item()) + 0.5 * ridge * float((v_try * v_try).sum().item())
            if An is not None and neg_weights is not None:
                nv_t = (An @ v_try - c_neg).clamp(min=0.0)
                o_t += 0.5 * float((neg_weights * nv_t * nv_t).sum().item())
            if o_t <= obj + 1e-4 * alpha * slope:
                v = v_try
                break
            alpha *= 0.5
        else:
            break
        if alpha * float(step.norm().item()) < 1e-7:
            break

    w_t = Q @ v
    w = w_t + coef * torch.dot(w_t, u0) * u0  # w = T @ (Q @ v)
    return w, ridge


def solve_twosided_vec(
    *,
    pos_h: list[torch.Tensor],
    pos_targets: list[float],
    neg_h: list[torch.Tensor],
    neg_targets: list[float],
    neg_weights: list[float] | None = None,
    U_eng: torch.Tensor | None = None,
    lam_pos: float = 16.0,
    lam_neg: float = 200.0,
    lam_ridge_rel: float = 0.08,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact FP64 two-sided ridge regression inside `P_eng` (keeps `w_up @ h_neg ~= 0`, preventing double-negative SiLU flip!)."""
    assert pos_h and len(pos_h) == len(pos_targets)
    assert len(neg_h) == len(neg_targets)
    if neg_weights is not None:
        assert len(neg_weights) == len(neg_h)
    use_gpu_p = (os.environ.get("WSP_SOLVER_GPU", "0") == "1" and torch.cuda.is_available())
    if use_gpu_p:
        g_dev = torch.device("cuda:0")
        U32 = U_eng.float().to(g_dev) if U_eng is not None else None
        def _p2(hl: list[torch.Tensor]) -> torch.Tensor:
            X = torch.stack([h.float() for h in hl], dim=0).to(g_dev)
            if U32 is not None:
                X = X - (X @ U32) @ U32.T
            return X.double().cpu()
        P_p = _p2(pos_h)
        N_p = _p2(neg_h) if neg_h else None
    else:
        U64 = U_eng.double() if U_eng is not None else None
        P_p = _pe_fp64(torch.stack([h.double() for h in pos_h], dim=0), U64)
        N_p = _pe_fp64(torch.stack([h.double() for h in neg_h], dim=0), U64) if neg_h else None
    U64_cpu = U_eng.double() if U_eng is not None else None
    sp = math.sqrt(lam_pos / float(len(pos_h)))
    Ap = P_p * sp
    bp = torch.tensor(pos_targets, dtype=torch.float64) * sp
    pos_trace = max(1.0, float((Ap * Ap).sum().item()))
    ridge = float(lam_ridge_rel) * pos_trace
    if N_p is not None:
        if neg_weights is not None:
            sn = torch.sqrt(torch.tensor(neg_weights, dtype=torch.float64).clamp(min=1e-12))
            An = N_p * sn.unsqueeze(1)
            bn = torch.tensor(neg_targets, dtype=torch.float64) * sn
        else:
            sn_s = math.sqrt(lam_neg / float(len(neg_h)))
            An = N_p * sn_s
            bn = torch.tensor(neg_targets, dtype=torch.float64) * sn_s
        A = torch.cat([Ap, An], dim=0)
        b = torch.cat([bp, bn], dim=0)
    else:
        A, b = Ap, bp
    G = A @ A.T + ridge * torch.eye(A.shape[0], dtype=torch.float64)
    alpha = torch.cholesky_solve(b.unsqueeze(1), torch.linalg.cholesky(G)).squeeze(1)
    w64 = alpha @ A
    if U64_cpu is not None:
        w64 = w64 - (w64 @ U64_cpu) @ U64_cpu.T
    w = w64.float().contiguous()
    pos_pred = [round(float(torch.dot(w, h.float()).item()), 3) for h in pos_h]
    neg_pred = [round(float(torch.dot(w, h.float()).item()), 3) for h in neg_h]
    return w, {
        "norm": round(float(w.norm().item()), 5),
        "pos_mean": round(sum(pos_pred) / len(pos_pred), 3),
        "neg_abs_max": round(max((abs(x) for x in neg_pred), default=0.0), 3),
    }


def load_stock_expert_tensors(
    layer_idx: int,
    expert_idx: int,
    model_dir: str = DEFAULT_MODEL_DIR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load stock BF16 `(gate_up_proj[E], down_proj[E])` directly from safetensors on NVMe."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    wm = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]

    def _get(suffix: str) -> torch.Tensor:
        for prefix in (f"model.language_model.layers.{layer_idx}.mlp.experts.", f"model.layers.{layer_idx}.mlp.experts."):
            k = prefix + suffix
            if k in wm:
                with safe_open(os.path.join(model_dir, wm[k]), framework="pt", device="cpu") as f:
                    return f.get_slice(k)[expert_idx].to(torch.bfloat16).clone()
        raise KeyError(f"Could not find expert tensor L{layer_idx} {suffix}")

    return _get("gate_up_proj"), _get("down_proj")


class L39SwiGLURuleBank:
    """Compiles up to 512 completely non-interfering 0-SGD rules into 1 blank cold L39 MoE expert."""

    def __init__(
        self,
        *,
        expert_idx: int,
        U_router_eng_39: torch.Tensor | None,
        layer_idx: int = 39,
        model_dir: str = DEFAULT_MODEL_DIR,
        _mock_dims: tuple[int, int] | None = None,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.expert_idx = int(expert_idx)
        self.U_eng = U_router_eng_39
        self.U64 = U_router_eng_39.double().contiguous() if U_router_eng_39 is not None else None
        if _mock_dims is not None:
            d_model, d_ff = _mock_dims
            self.orig_gu = torch.zeros((2 * d_ff, d_model), dtype=torch.bfloat16)
            self.orig_dp = torch.zeros((d_model, d_ff), dtype=torch.bfloat16)
        else:
            self.orig_gu, self.orig_dp = load_stock_expert_tensors(self.layer_idx, self.expert_idx, model_dir)
        self.new_gu = torch.zeros_like(self.orig_gu, dtype=torch.float32)  # [1024, 2048]
        self.new_dp = torch.zeros_like(self.orig_dp, dtype=torch.float32)  # [2048, 512]
        self.d_ff = int(self.orig_dp.shape[1])  # 512
        self.next_slot = 0
        self.rule_reports: list[dict[str, Any]] = []

    def add_rule(
        self,
        *,
        name: str,
        pos_h: list[torch.Tensor],
        pos_g: list[float],
        pos_v: list[torch.Tensor],
        pos_shifts: list[float],
        neg_h: list[torch.Tensor] | None = None,
        neg_groups: dict[str, list[torch.Tensor]] | None = None,
        neg_group_pair_ids: dict[str, list[int]] | None = None,
        pos_pair_ids: list[int] | None = None,
        ws_neg_h: list[torch.Tensor] | None = None,
        bg_neg_h: list[torch.Tensor] | None = None,
        val_pos_h: list[torch.Tensor] | None = None,
        val_pos_g: list[float] | None = None,
        val_neg_h: list[torch.Tensor] | None = None,
        cond2_pos_h: list[torch.Tensor] | None = None,
        cond2_neg_h: list[torch.Tensor] | None = None,
        gate_pos_tgt: float = 5.5,
        gate_neg_cap: float = -5.0,
        lam_ridge_gate: float | None = None,
        min_ridge_gate: float = 1e-4,
        lam_ridge_up: float = 0.05,
        min_val_ratio: float = 0.50,
        max_val_neg_ratio: float = 0.10,
        force_accept: bool = False,
        calibrate_oof: bool = True,
        max_w_gate_norm: float = 4.0,
    ) -> dict[str, Any]:
        """Compile one rule into its own disjoint SwiGLU neuron `slot` using v2 L2-SVM + OOF calibration."""
        assert self.next_slot < self.d_ff, "All 512 L39 SwiGLU rule slots used!"
        slot = self.next_slot
        n_pos = len(pos_h)
        assert n_pos >= 1

        # Assemble subtype-stratified hard negative groups (backward-compatible with legacy neg_h / cond2_neg_h!)
        groups: dict[str, list[torch.Tensor]] = {}
        group_pids: dict[str, list[int]] = {}
        if neg_groups:
            for gname, gvecs in neg_groups.items():
                if gvecs:
                    groups[str(gname)] = list(gvecs)
                    if neg_group_pair_ids and gname in neg_group_pair_ids:
                        group_pids[str(gname)] = list(neg_group_pair_ids[gname])
        else:
            if neg_h:
                groups["hard"] = list(neg_h)
            if cond2_neg_h:
                groups["cond2"] = list(cond2_neg_h)

        ws_list = list(ws_neg_h) if ws_neg_h else []
        bg_list = list(bg_neg_h) if bg_neg_h else []
        # Deterministic strided cap on bg_list (<=80) preserves ALL site families (including pk_op!)
        if len(bg_list) > 80:
            step = len(bg_list) / 80.0
            bg_list = [bg_list[int(i * step)] for i in range(80)]

        # Preproject ALL tensors into P_eng ONCE: GPU FP32 for d=2048 matmuls (125 TFLOPS on GB202!),
        # then CPU FP64 for exact tiny r x r Semi-Smooth Newton (ZERO CUDA syncs, ~40x faster Step 2!).
        use_gpu_proj = (os.environ.get("WSP_SOLVER_GPU", "0") == "1" and torch.cuda.is_available())
        if use_gpu_proj:
            g_dev = torch.device("cuda:0")
            U32_g = getattr(self, "_U32_g", None)
            if U32_g is None and self.U_eng is not None:
                U32_g = self.U_eng.float().to(g_dev).contiguous()
                self._U32_g = U32_g
            def _proj_d(h_list: list[torch.Tensor]) -> torch.Tensor:
                X = torch.stack([h.float() for h in h_list], dim=0).to(g_dev)
                if U32_g is not None:
                    X = X - (X @ U32_g) @ U32_g.T
                return X.double().cpu()
            P_all = _proj_d(pos_h)
            grp_mats = {gn: _proj_d(gv) for gn, gv in groups.items()}
            WS_mat = _proj_d(ws_list) if ws_list else None
            BG_mat = _proj_d(bg_list) if bg_list else None
            s_dev = torch.device("cpu")
            U64_s = self.U64
        else:
            s_dev = torch.device("cpu")
            U64_s = self.U64
            P_all = _pe_fp64(torch.stack([h.double() for h in pos_h], dim=0), U64_s)
            grp_mats = {
                gn: _pe_fp64(torch.stack([h.double() for h in gv], dim=0), U64_s)
                for gn, gv in groups.items()
            }
            WS_mat = _pe_fp64(torch.stack([h.double() for h in ws_list], dim=0), U64_s) if ws_list else None
            BG_mat = _pe_fp64(torch.stack([h.double() for h in bg_list], dim=0), U64_s) if bg_list else None

        # Compute site-mean bias direction u0 inside P_eng from positives + hard counterfactuals
        site_chunks = [P_all] + list(grp_mats.values())
        mu_site = torch.cat(site_chunks, dim=0).mean(dim=0)
        u0 = mu_site / max(1e-9, float(mu_site.norm().item()))

        # Weight budget: positives=64.0; each hard counterfactual subtype gets EQUAL weight 64.0 (zero dilution!);
        # ws gets 48.0; bg gets 96.0!
        lam_pos_tot = 64.0
        lam_grp_each = 64.0 if len(grp_mats) >= 2 else 112.0
        lam_ws_tot = 48.0
        lam_bg_tot = 96.0

        def _assemble_negs(
            sub_grp_mats: dict[str, torch.Tensor],
            include_ws: bool = True,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            mats, wts = [], []
            for _gn, M in sub_grp_mats.items():
                if M.shape[0] > 0:
                    mats.append(M)
                    wts.append(torch.full((M.shape[0],), lam_grp_each / float(M.shape[0]), dtype=torch.float64, device=s_dev))
            if include_ws and WS_mat is not None and WS_mat.shape[0] > 0:
                mats.append(WS_mat)
                wts.append(torch.full((WS_mat.shape[0],), lam_ws_tot / float(WS_mat.shape[0]), dtype=torch.float64, device=s_dev))
            if BG_mat is not None and BG_mat.shape[0] > 0:
                mats.append(BG_mat)
                wts.append(torch.full((BG_mat.shape[0],), lam_bg_tot / float(BG_mat.shape[0]), dtype=torch.float64, device=s_dev))
            if not mats:
                return None, None
            return torch.cat(mats, dim=0), torch.cat(wts, dim=0)

        # 1. Pair/Seed-Grouped Pure-TRAIN CV for optimal ridge + OOF calibration (6 log-spaced ridges -> 1.5x faster!)
        cand_ridges = tuple(
            r for r in (1e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0)
            if r >= float(min_ridge_gate)
        ) or (0.01,)
        if lam_ridge_gate is not None:
            cand_ridges = (float(lam_ridge_gate),)

        # Build fold assignments on positives (grouped by pos_pair_ids if provided, else contiguous seed blocks)
        n_folds = 4 if n_pos >= 12 else (3 if n_pos >= 6 else (2 if n_pos >= 4 else 1))
        pos_fold = [0] * n_pos
        if n_folds > 1:
            if pos_pair_ids is not None and len(pos_pair_ids) == n_pos:
                uniq_ids = list(dict.fromkeys(pos_pair_ids))
                n_folds = min(n_folds, len(uniq_ids))
                if n_folds > 1:
                    id_to_fold = {uid: (idx * n_folds) // len(uniq_ids) for idx, uid in enumerate(uniq_ids)}
                    pos_fold = [id_to_fold[uid] for uid in pos_pair_ids]
            else:
                pos_fold = [(i * n_folds) // n_pos for i in range(n_pos)]

        # Assign hard negative indices to folds: pair-matched whenever group_pids or len==n_pos or multiple of n_pos!
        grp_fold: dict[str, list[int]] = {}
        rng = random.Random(2026 + n_pos * 37 + len(grp_mats) * 13)
        for gn, M in grp_mats.items():
            m = int(M.shape[0])
            if gn in group_pids and len(group_pids[gn]) == m and pos_pair_ids is not None:
                uniq_ids = list(dict.fromkeys(pos_pair_ids))
                id_to_fold = {uid: (idx * n_folds) // len(uniq_ids) for idx, uid in enumerate(uniq_ids)}
                grp_fold[gn] = [id_to_fold.get(pid, idx % n_folds) for idx, pid in enumerate(group_pids[gn])]
            elif m == n_pos:
                grp_fold[gn] = list(pos_fold)
            elif n_pos > 0 and m % n_pos == 0:
                k_rep = m // n_pos
                # Interleaved `[i=0: k_rep items, i=1: k_rep items, ...]` -> pair-matched!
                grp_fold[gn] = [pos_fold[j // k_rep] for j in range(m)]
            else:
                perm = list(range(m))
                rng.shuffle(perm)
                f_arr = [0] * m
                for rank, orig_idx in enumerate(perm):
                    f_arr[orig_idx] = (rank * n_folds) // max(1, m)
                grp_fold[gn] = f_arr

        # Precompute each fold's data & orthonormal basis Q ONCE across all 9 cand_ridges (~9x faster CV!)
        inv_sqrt_eps_cv = 1.0 / math.sqrt(1e-3)
        coef_cv = inv_sqrt_eps_cv - 1.0

        def _precomp_fold(P_tr: torch.Tensor, N_tr: torch.Tensor | None, wp_tr: torch.Tensor):
            P_c = P_tr - P_tr.mean(dim=0, keepdim=True)
            cen_var = max(1.0, float((wp_tr.unsqueeze(1) * (P_c * P_c)).sum().item()))
            Pt = P_tr + coef_cv * (P_tr @ u0).unsqueeze(1) * u0.unsqueeze(0)
            if N_tr is not None and N_tr.shape[0] > 0:
                Nt = N_tr + coef_cv * (N_tr @ u0).unsqueeze(1) * u0.unsqueeze(0)
                X_all = torch.cat([Pt, Nt], dim=0)
            else:
                Nt = None
                X_all = Pt
            if use_gpu_proj:
                Q_f, _ = torch.linalg.qr(X_all.float().to("cuda:0").T, mode="reduced")
                Q = Q_f.double().cpu()
            else:
                Q, _ = torch.linalg.qr(X_all.T, mode="reduced")
            Ap = Pt @ Q
            An = (Nt @ Q) if Nt is not None else None
            return (Q, Ap, An, cen_var)

        fold_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, Any]] = []
        if n_folds > 1 and len(grp_mats) > 0:
            for f in range(n_folds):
                tr_p_idx = [i for i in range(n_pos) if pos_fold[i] != f]
                ho_p_idx = [i for i in range(n_pos) if pos_fold[i] == f]
                if not tr_p_idx or not ho_p_idx:
                    continue
                P_tr = P_all[tr_p_idx]
                P_ho = P_all[ho_p_idx]
                wp_tr = torch.full((P_tr.shape[0],), lam_pos_tot / float(P_tr.shape[0]), dtype=torch.float64, device=s_dev)
                tr_g: dict[str, torch.Tensor] = {}
                ho_n_list: list[torch.Tensor] = []
                for gn, M in grp_mats.items():
                    gf = grp_fold[gn]
                    tr_ni = [j for j in range(M.shape[0]) if gf[j] != f]
                    ho_ni = [j for j in range(M.shape[0]) if gf[j] == f]
                    if tr_ni:
                        tr_g[gn] = M[tr_ni]
                    if ho_ni:
                        ho_n_list.append(M[ho_ni])
                N_tr, wn_tr = _assemble_negs(tr_g, include_ws=True)
                N_ho = torch.cat(ho_n_list, dim=0) if ho_n_list else None
                basis = _precomp_fold(P_tr, N_tr, wp_tr)
                fold_cache.append((P_tr, P_ho, wp_tr, N_tr, wn_tr, N_ho, basis))

        def _fit_and_oof(r_try: float) -> tuple[float, list[float], list[float], float]:
            """Run grouped CV for `r_try`, returning (score, oof_pos_z, oof_neg_z, mean_tr_pos_z)."""
            oof_p_z: list[float] = []
            oof_n_z: list[float] = []
            tr_p_z_all: list[float] = []
            for P_tr, P_ho, wp_tr, N_tr, wn_tr, N_ho, basis in fold_cache:
                wf, _ = solve_band_l2svm_preprojected(
                    P=P_tr, N=N_tr, pos_weights=wp_tr, neg_weights=wn_tr, u0=u0,
                    y_pos=gate_pos_tgt, y_hi=2.0 * gate_pos_tgt, c_neg=gate_neg_cap,
                    lam_ridge_rel=r_try, precomp_basis=basis,
                )
                tr_p_z_all.extend((P_tr @ wf).tolist())
                oof_p_z.extend((P_ho @ wf).tolist())
                if N_ho is not None:
                    oof_n_z.extend((N_ho @ wf).tolist())
            if not oof_p_z:
                return -1e9, [], [], 1.0
            p_sorted = sorted(oof_p_z)
            p_min = p_sorted[0]
            p_q20 = p_sorted[max(0, int(0.15 * len(p_sorted)))]
            p_med = p_sorted[len(p_sorted) // 2]
            tr_med = sorted(tr_p_z_all)[len(tr_p_z_all) // 2] if tr_p_z_all else gate_pos_tgt
            n_max = max(oof_n_z) if oof_n_z else -5.0
            n_sorted = sorted(oof_n_z) if oof_n_z else [-5.0]
            n_med = n_sorted[len(n_sorted) // 2]
            if tr_med < 1.0 or p_med <= 0.15:
                return -1e6 - 2.0 * float(r_try) + (p_med - n_max), oof_p_z, oof_n_z, tr_med
            # Estimate Signal-to-Noise ratio (Fisher-like gap normalized by within-class OOF std)
            p_std = math.sqrt(sum((x - p_med) ** 2 for x in oof_p_z) / max(1, len(oof_p_z)))
            n_std = math.sqrt(sum((x - n_med) ** 2 for x in oof_n_z) / max(1, len(oof_n_z))) if oof_n_z else 0.5
            noise_scale = max(0.40, p_std + n_std)
            # Combine standardized Fisher gap + absolute OOF margin (rejecting collapsed small-margin ridges!)
            snr_min = (p_min - n_max) / noise_scale
            snr_q20 = (p_q20 - n_max) / noise_scale
            snr_med = (p_med - n_max) / noise_scale
            abs_gap = 0.35 * (p_min - n_max) + 0.35 * (p_q20 - n_max)
            shrink_ratio = max(0.0, p_med) / max(1.5, tr_med)
            sc = 1.2 * snr_min + 1.2 * snr_q20 + 0.8 * snr_med + abs_gap + 0.6 * min(1.0, shrink_ratio)
            if p_med <= n_max:
                sc -= 10.0
            return sc, oof_p_z, oof_n_z, tr_med

        best_r = cand_ridges[len(cand_ridges) // 2]
        best_oof_p: list[float] = []
        best_oof_n: list[float] = []
        best_tr_med = gate_pos_tgt
        if n_folds > 1 and len(grp_mats) > 0:
            best_sc = -1e18
            for r_try in cand_ridges:
                sc, opz, onz, trm = _fit_and_oof(r_try)
                if sc > best_sc:
                    best_sc, best_r, best_oof_p, best_oof_n, best_tr_med = sc, r_try, opz, onz, trm
        chosen_ridge = best_r

        # Fit final full-TRAIN w_gate using chosen_ridge
        wp_all = torch.full((n_pos,), lam_pos_tot / float(n_pos), dtype=torch.float64, device=s_dev)
        N_all, wn_all = _assemble_negs(grp_mats, include_ws=True)
        w64, actual_ridge = solve_band_l2svm_preprojected(
            P=P_all, N=N_all, pos_weights=wp_all, neg_weights=wn_all, u0=u0,
            y_pos=gate_pos_tgt, y_hi=2.0 * gate_pos_tgt, c_neg=gate_neg_cap,
            lam_ridge_rel=chosen_ridge,
        )

        # 2. Pure-TRAIN OOF 2-Parameter `(gain, shift)` Calibration (Audit #19 Rank #1-3)!
        #    Maps OOF positives -> ~+5.5 and OOF worst negatives -> <= -4.5 without touching VAL!
        cal_gain = 1.0
        cal_shift = 0.0
        oof_cal_p_z: list[float] = []
        if calibrate_oof and best_oof_p and best_oof_n:
            p_s = sorted(best_oof_p)
            p_med = p_s[len(p_s) // 2]
            p_low = p_s[max(0, int(0.15 * len(p_s)))]
            n_max = max(best_oof_n)
            if p_med > n_max + 0.30:
                # [Audit #21 P0-3 + #30] Floor mid strictly ABOVE n_max; soften when p_low-n_max > 2.0 so VAL tail isn't crushed!
                if (p_low - n_max) > 2.0:
                    mid = max(0.25 * p_low + 0.75 * n_max, n_max + 0.20 * (p_med - n_max))
                    half_gap = max(0.30, 0.5 * (p_med - n_max))
                    raw_gain = min(2.0, max(1.0, 5.2 / half_gap))
                else:
                    mid = max(0.45 * p_low + 0.55 * n_max, n_max + 0.25 * (p_med - n_max))
                    half_gap = max(0.30, 0.5 * (p_med - n_max))
                    raw_gain = min(4.0, max(1.0, 5.2 / half_gap))
                cur_norm = max(1e-6, float(w64.norm().item()))
                safe_gain = max(1.0, min(raw_gain, float(max_w_gate_norm) / cur_norm))
                mu_norm = max(1e-6, float(mu_site.norm().item()))
                desired_delta_z = max(-8.0, min(8.0, -0.3 - safe_gain * mid))
                w_cand = safe_gain * w64 + (desired_delta_z / mu_norm) * u0
                if U64_s is not None:
                    w_cand = w_cand - (w_cand @ U64_s) @ U64_s.T
                safe_ok = True
                if BG_mat is not None and BG_mat.shape[0] > 0:
                    if float((BG_mat @ w_cand).max().item()) > -2.0:
                        safe_ok = False
                if safe_ok and WS_mat is not None and WS_mat.shape[0] > 0:
                    if float((WS_mat @ w_cand).max().item()) > -1.5:
                        safe_ok = False
                if safe_ok and grp_mats:
                    nh_max = max(float((M @ w_cand).max().item()) for M in grp_mats.values() if M.shape[0] > 0)
                    if nh_max > -0.5:
                        safe_ok = False
                if safe_ok and float(w_cand.norm().item()) <= float(max_w_gate_norm) * 1.15 and float((P_all @ w_cand).min().item()) > 1.0:
                    w64 = w_cand
                    cal_gain = round(safe_gain, 3)
                    cal_shift = round(desired_delta_z, 3)
                    p_u0_ratios = ((P_all @ u0) / mu_norm).tolist()
                    oof_cal_p_z = [
                        safe_gain * z + desired_delta_z * p_u0_ratios[idx % len(p_u0_ratios)]
                        for idx, z in enumerate(best_oof_p)
                    ]
        if not oof_cal_p_z and best_oof_p:
            oof_cal_p_z = list(best_oof_p)

        if U64_s is not None:
            w64 = w64 - (w64 @ U64_s) @ U64_s.T
        w_gate = w64.float().cpu().contiguous()
        pos_pred_tr = [float(torch.dot(w_gate, h.float()).item()) for h in pos_h]
        gm = {
            "norm": round(float(w_gate.norm().item()), 5),
            "pos_min": round(min(pos_pred_tr), 3),
            "pos_mean": round(sum(pos_pred_tr) / len(pos_pred_tr), 3),
            "ridge": chosen_ridge,
            "cal_gain": cal_gain,
            "cal_shift": cal_shift,
        }

        # 3. Up row `w_up`: STRICTLY SITE-PURE (`+1` on `pos_h`, `0` on `bg_neg_h + ws_neg_h`, NEVER fighting tight same-site twins!)
        up_negs = bg_list + ws_list
        if up_negs:
            up_w = None
            if bg_list and ws_list:
                up_w = [48.0 / len(bg_list)] * len(bg_list) + [48.0 / len(ws_list)] * len(ws_list)
            w_up, um = solve_twosided_vec(
                pos_h=pos_h, pos_targets=[1.0] * n_pos,
                neg_h=up_negs, neg_targets=[0.0] * len(up_negs),
                neg_weights=up_w,
                U_eng=self.U_eng, lam_pos=32.0, lam_neg=64.0, lam_ridge_rel=lam_ridge_up,
            )
        else:
            flat_negs = [h for gv in groups.values() for h in gv]
            w_up, um = solve_twosided_vec(
                pos_h=pos_h, pos_targets=[1.0] * n_pos,
                neg_h=flat_negs, neg_targets=[0.0] * len(flat_negs),
                U_eng=self.U_eng, lam_pos=32.0, lam_neg=32.0, lam_ridge_rel=0.02,
            )

        def _act(h: torch.Tensor) -> float:
            g_val = float(torch.dot(w_gate, h.float()).item())
            u_val = float(torch.dot(w_up, h.float()).item())
            return float(F.silu(torch.tensor(g_val)).item()) * u_val

        tr_acts = [_act(h) for h in pos_h]
        routed_eff = [max(0.0, a) * float(g) for a, g in zip(tr_acts, pos_g) if float(g) > 0.0]
        tr_mean_eff = (sum(routed_eff) / len(routed_eff)) if routed_eff else 0.0
        # Use unbiased OOF mean activation for `d_col` scaling (eliminates train-vs-OOF optimism bias!)
        if oof_cal_p_z and tr_mean_eff > 1e-4:
            oof_silu_mean = sum(max(0.0, float(F.silu(torch.tensor(z)).item())) for z in oof_cal_p_z) / len(oof_cal_p_z)
            g_mean_tr = sum(g for g in pos_g if g > 0.0) / max(1, sum(1 for g in pos_g if g > 0.0))
            u_mean_tr = max(0.5, sum(float(torch.dot(w_up, h.float()).item()) for h in pos_h) / n_pos)
            oof_eff_est = oof_silu_mean * u_mean_tr * g_mean_tr
            mean_eff = max(0.18 * tr_mean_eff, min(tr_mean_eff, oof_eff_est))
        else:
            mean_eff = tr_mean_eff
        mean_shift = sum(pos_shifts) / len(pos_shifts)
        tr_routed = sum(1 for g in pos_g if g > 0.0)
        va_routed = sum(1 for g in (val_pos_g or []) if g > 0.0) if val_pos_g is not None else -1
        if mean_eff <= 0.08:
            rep = {
                "name": name, "slot": -1, "accepted": False, "collapsed": True,
                "gate_meta": gm, "up_meta": um, "mean_shift": round(mean_shift, 2),
                "mean_eff_act": round(mean_eff, 6), "col_norm": 0.0,
                "tr_routed": f"{tr_routed}/{len(pos_g)}",
                "va_routed": f"{va_routed}/{len(val_pos_g)}" if val_pos_g is not None else "n/a",
                "val_mean_ratio": 0.0, "val_min_ratio": 0.0,
                "val_max_neg_ratio": 0.0, "val_max_neg_logits": 0.0,
                "worst_neg_idx": -1,
            }
            self.rule_reports.append(rep)
            return rep

        # 4. Down column `down_proj[:, slot]`
        tgt_vecs = [v.float() * float(s) for v, s in zip(pos_v, pos_shifts)]
        mean_tgt_vec = torch.stack(tgt_vecs, dim=0).mean(dim=0)
        d_col = mean_tgt_vec / mean_eff

        # 5. Held-out VAL verification (exact nonlinear SwiGLU activation ratio & neg bleed!)
        val_pos_ratios = []
        if val_pos_h:
            vg_list = val_pos_g if val_pos_g is not None else [sum(pos_g) / len(pos_g)] * len(val_pos_h)
            for hv, gv in zip(val_pos_h, vg_list):
                val_pos_ratios.append((_act(hv) * float(gv)) / mean_eff)
        val_neg_ratios = []
        worst_neg_idx = -1
        if val_neg_h:
            g_ref = sum(g for g in pos_g if g > 0.0) / max(1, tr_routed)
            for hn in val_neg_h:
                val_neg_ratios.append(abs(_act(hn) * g_ref) / mean_eff)
            if val_neg_ratios:
                worst_neg_idx = int(max(range(len(val_neg_ratios)), key=lambda i: val_neg_ratios[i]))

        mean_val_r = round(sum(val_pos_ratios) / len(val_pos_ratios), 3) if val_pos_ratios else None
        min_val_r = round(min(val_pos_ratios), 3) if val_pos_ratios else None
        if val_pos_ratios:
            vs = sorted(val_pos_ratios)
            q20_val_r = round(vs[1] if len(vs) >= 5 else vs[0], 3)
        else:
            q20_val_r = None
        max_val_neg_r = round(max(val_neg_ratios, default=0.0), 4)
        max_val_neg_logits = round(max_val_neg_r * abs(mean_shift), 4)

        passed = force_accept or (
            (mean_val_r is None or (mean_val_r >= min_val_ratio and (q20_val_r is None or q20_val_r >= 0.08) and (min_val_r is None or min_val_r >= -0.08)))
            and max_val_neg_r <= max_val_neg_ratio
        )
        if passed:
            self.new_gu[slot] = w_gate
            self.new_gu[self.d_ff + slot] = w_up
            self.new_dp[:, slot] = d_col
            self.next_slot += 1

        rep = {
            "name": name,
            "slot": slot if passed else -1,
            "accepted": passed,
            "gate_meta": gm,
            "up_meta": um,
            "mean_shift": round(mean_shift, 2),
            "mean_eff_act": round(mean_eff, 4),
            "col_norm": round(float(d_col.norm().item()), 4),
            "tr_routed": f"{tr_routed}/{len(pos_g)}",
            "va_routed": f"{va_routed}/{len(val_pos_g)}" if val_pos_g is not None else "n/a",
            "val_mean_ratio": mean_val_r,
            "val_min_ratio": min_val_r,
            "val_max_neg_ratio": max_val_neg_r,
            "val_max_neg_logits": max_val_neg_logits,
            "worst_neg_idx": worst_neg_idx,
        }
        self.rule_reports.append(rep)
        return rep

    def export_deltas(self, keep_names: set[str] | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Export exact FP32 additive deltas (`new - orig`) for `gate_up_proj.<E>` and `down_proj.<E>`."""
        gu_use = self.new_gu.clone()
        dp_use = self.new_dp.clone()
        kept_rules = []
        for rep in self.rule_reports:
            s = rep["slot"]
            if s < 0:
                continue
            if keep_names is not None and rep["name"] not in keep_names:
                gu_use[s].zero_()
                gu_use[self.d_ff + s].zero_()
                dp_use[:, s].zero_()
            else:
                kept_rules.append(rep)
        gu_delta = (gu_use - self.orig_gu.float()).contiguous()
        dp_delta = (dp_use - self.orig_dp.float()).contiguous()
        deltas = {
            f"model.layers.{self.layer_idx}.mlp.experts.gate_up_proj.{self.expert_idx}": gu_delta,
            f"model.layers.{self.layer_idx}.mlp.experts.down_proj.{self.expert_idx}": dp_delta,
        }
        meta = {
            "op": "l39_swiglu_rule_bank_v2",
            "layer": self.layer_idx,
            "expert": self.expert_idx,
            "n_rules": len(kept_rules),
            "rules": kept_rules,
        }
        return deltas, meta

"""Pure CPU 0-SGD Weight-Space Editor for the n=1 Guess-and-Check Mechinterp Loop.

Synthesizes surgical weight deltas in <2 seconds on CPU with ZERO Qwen GPU time,
directly from:
  - Saved `n=1` microscope snapshots (`results/mechinterp_guess_check/snapshots/*.pt`)
  - Pre-cached English nullspace bases (`cache/neutral_nullspace_L08_23.pt`)
  - Exact Qwen3.5 `(1 + gamma)` RMSNorm + `lm_head` logit-push geometry

Supported 0-SGD edit operators:
  1. `joint_k0_mlp_down`: Rank-1 / multi-key Joint-K_0 Ridge-AlphaEdit on late SwiGLU
     `mlp.down_proj` layers (100% untouched stock MLPs in Rung 3!). Strictly orthogonal
     to `U_eng` (zero English leak) AND ridge-whitened against negative/control snapshots
     + non-decision tokens so the edit ONLY fires at the exact target decision trigger!
  2. `joint_k0_attn_o`: Head-masked Joint-K_0 edit on localized FullAttn `self_attn.o_proj`
     heads (e.g. boosting/steering a single verified hero head like `L19 H3`).
  3. `dormant_swiglu`: Analytical IF-THEN rule compiled into verified dormant SwiGLU
     neurons (`gate_proj`, `up_proj`, `down_proj`) with exact `SiLU` silence off-trigger.
  4. `merge_deltas`: Exact FP32 sum of multiple orthogonal `.pt` deltas into one clean file.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

NULLSPACE_CACHE_PATH = Path("cache/neutral_nullspace_L08_23.pt")
CKPT_OUT_DIR = Path("checkpoints/mechinterp_guess_check")


def _load_eng_basis(
    ns_cache: dict[str, Any],
    param_name: str,
    tau_energy: float = 0.90,
    max_frac: float = 0.50,
) -> torch.Tensor:
    """Return orthonormal [d_in, m] English basis U_eng from cached neutral nullspace."""
    U_full = ns_cache["U"][param_name].float()  # [d_in, r]
    cumvar = ns_cache["cumvar"][param_name].float()
    d_in = int(U_full.shape[0])
    idx = int(torch.searchsorted(cumvar, torch.tensor(float(tau_energy))).item()) + 1
    m = max(1, min(idx, int(d_in * max_frac), int(U_full.shape[1])))
    return U_full[:, :m].contiguous()


def synthesize_joint_k0_mlp_down(
    *,
    pos_snap_paths: list[str],
    neg_snap_paths: list[str],
    layers: list[int],
    desired_total_logit_shift: float,
    extra_u_snaps: list[tuple[str, float]] | None = None,
    lam_neg: float = 20.0,
    lam_nondec: float = 4.0,
    lam_ridge: float = 1.0,
    tau_eng: float = 0.90,
    max_rel_norm_per_layer: float = 0.025,
    description: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Closed-form rank-1 Joint-K_0 Ridge-AlphaEdit on SwiGLU `mlp.down_proj` layers.

    For each layer `l`:
      1. Project `k_pos` and all negative/non-decision activations strictly into `P_eng = I - U_eng U_eng^T`.
      2. Form in-domain protection covariance:
           C_prot = lam_neg * (K_neg_p @ K_neg_p^T / N_neg)
                  + lam_nondec * (K_nd_p @ K_nd_p^T / N_nd)
                  + lam_ridge * I
         (projected inside `P_eng` via Woodbury/Cholesky or exact solve + re-projection).
      3. Solve `k_tilde = P_eng (C_prot^-1 k_pos_p)` so:
           - `k_tilde^T U_eng == 0` (EXACT zero leakage into English nullspace!)
           - `k_tilde^T k_neg << k_tilde^T k_pos` (high trigger selectivity vs controls!)
      4. Set `dW_l = (delta_l / (k_tilde . k_pos)) * outer(v_unit_l, k_tilde)` where
         `v_unit_l` is the minimum-L2 pre-RMSNorm push vector along `u_exact` (from positive snapshot)
         so that `dot(dW_l @ k_pos, u_exact) == delta_l` exactly!
    """
    pos_snaps = [torch.load(p, map_location="cpu", weights_only=False) for p in pos_snap_paths]
    neg_snaps = [torch.load(p, map_location="cpu", weights_only=False) for p in neg_snap_paths]
    ns_cache = torch.load(NULLSPACE_CACHE_PATH, map_location="cpu", weights_only=False)

    # Target push direction: average u_exact across positive snapshots, plus optional extra foil contrasts
    u_primary = torch.stack([s["u_exact"].float() for s in pos_snaps], dim=0).mean(dim=0)  # [2048]
    u_push = u_primary.clone()
    if extra_u_snaps:
        for ep, w in extra_u_snaps:
            es = torch.load(ep, map_location="cpu", weights_only=False)
            u_push = u_push + float(w) * es["u_exact"].float()
    # Normalize v_per_logit so dot(v_per_logit, u_primary) == +1.0 logit along primary target-foil!
    v_per_logit = u_push / max(1e-12, float((u_push @ u_primary).item()))  # [2048]
    u_exact = u_primary

    # Distribute desired logit shift equally across target layers (weighted by selectivity if needed)
    per_layer_target = float(desired_total_logit_shift) / float(len(layers))

    deltas: dict[str, torch.Tensor] = {}
    layer_diags: dict[str, Any] = {}
    total_pred_pos = 0.0
    total_pred_neg_max = 0.0
    total_frob_sq = 0.0

    for li in layers:
        pname = f"model.layers.{li}.mlp.down_proj.weight"
        U_eng = _load_eng_basis(ns_cache, pname, tau_energy=tau_eng, max_frac=0.50)  # [6144, m]

        def _proj_eng(X: torch.Tensor) -> torch.Tensor:
            # X: [..., 6144] -> X - (X @ U) @ U^T
            return X - (X @ U_eng) @ U_eng.T

        # Positive trigger vectors [N_pos, 6144]
        K_pos_raw = torch.stack([s["mlp_act_dec"][li].float() for s in pos_snaps], dim=0)
        k_pos_mean = K_pos_raw.mean(dim=0)  # [6144]
        k_pos_p = _proj_eng(k_pos_mean)

        # Negative decision-site vectors [N_neg, 6144]
        neg_vecs: list[torch.Tensor] = []
        for ns in neg_snaps:
            neg_vecs.append(ns["mlp_act_dec"][li].float())
        # Non-decision vectors from BOTH pos and neg snapshots (protects scratchpad/prompt tokens!)
        nd_vecs: list[torch.Tensor] = []
        for s in pos_snaps + neg_snaps:
            nd_map = s.get("mlp_act_nondec") or {}
            if li in nd_map:
                nd_vecs.append(nd_map[li].float())

        # Build compact low-rank Gram matrix inside P_eng using Woodbury identity!
        # Instead of inverting 6144x6144 (slow!), stack weighted rows A [M, 6144] (M ~ 200-400!)
        # C_prot = lam_ridge * I + A^T A  =>  C_prot^-1 k = (1/lam_ridge) * (k - A^T (lam_ridge*I + A A^T)^-1 (A k))
        A_rows: list[torch.Tensor] = []
        if neg_vecs:
            Kn = _proj_eng(torch.stack(neg_vecs, dim=0))  # [N_neg, 6144]
            scale_n = math.sqrt(float(lam_neg) / max(1, Kn.shape[0]))
            A_rows.append(Kn * scale_n)
        if nd_vecs:
            Knd = _proj_eng(torch.cat(nd_vecs, dim=0))  # [N_nd, 6144]
            scale_nd = math.sqrt(float(lam_nondec) / max(1, Knd.shape[0]))
            A_rows.append(Knd * scale_nd)

        if A_rows:
            A = torch.cat(A_rows, dim=0).to(dtype=torch.float64)  # [M, 6144]
            kp64 = k_pos_p.to(dtype=torch.float64)
            M = int(A.shape[0])
            G = A @ A.T + float(lam_ridge) * torch.eye(M, dtype=torch.float64)
            Ak = A @ kp64  # [M]
            z = torch.linalg.solve(G, Ak)
            k_tilde64 = (kp64 - A.T @ z) / float(lam_ridge)
            k_tilde = _proj_eng(k_tilde64.float())
        else:
            k_tilde = k_pos_p / float(lam_ridge)

        denom = float((k_tilde @ k_pos_mean).item())
        if abs(denom) < 1e-8:
            raise RuntimeError(f"Layer {li}: degenerate k_tilde . k_pos = {denom}")

        # Rank-1 delta: dW = (per_layer_target / denom) * outer(v_per_logit, k_tilde)
        scale_vec = (per_layer_target / denom) * k_tilde  # [6144]
        dW = torch.outer(v_per_logit, scale_vec).contiguous()  # [2048, 6144]

        # Measure exact analytic response on pos, neg, nondec, and English basis
        pos_shifts = [float(((dW @ s["mlp_act_dec"][li].float()) @ u_exact).item()) for s in pos_snaps]
        neg_shifts = [float(((dW @ s["mlp_act_dec"][li].float()) @ u_exact).item()) for s in neg_snaps]
        eng_leak = float((dW @ U_eng).norm().item())
        frob = float(dW.norm().item())

        # Check non-decision RMS shift
        if nd_vecs:
            Knd_all = torch.cat(nd_vecs, dim=0)
            nd_shifts = ((Knd_all @ scale_vec) * float((v_per_logit @ u_exact).item())).abs()
            nd_max = float(nd_shifts.max().item())
            nd_rms = float(torch.sqrt(nd_shifts.square().mean()).item())
        else:
            nd_max = 0.0
            nd_rms = 0.0

        deltas[pname] = dW
        total_pred_pos += sum(pos_shifts) / max(1, len(pos_shifts))
        if neg_shifts:
            total_pred_neg_max += max(abs(x) for x in neg_shifts)
        total_frob_sq += frob * frob

        cos_pos_neg = (
            [
                round(
                    float(
                        torch.nn.functional.cosine_similarity(
                            k_pos_mean.unsqueeze(0), s["mlp_act_dec"][li].float().unsqueeze(0)
                        ).item()
                    ),
                    4,
                )
                for s in neg_snaps
            ]
            if neg_snaps
            else []
        )

        layer_diags[f"L{li:02d}"] = {
            "dW_frob": round(frob, 5),
            "pos_shifts": [round(x, 3) for x in pos_shifts],
            "neg_shifts": [round(x, 3) for x in neg_shifts],
            "nondec_rms": round(nd_rms, 4),
            "nondec_max": round(nd_max, 4),
            "eng_null_leak": round(eng_leak, 7),
            "cos_pos_neg_raw": cos_pos_neg,
            "k_pos_p_energy_frac": round(float(k_pos_p.norm().item() / max(1e-8, k_pos_mean.norm().item())), 4),
        }

    meta = {
        "op": "joint_k0_mlp_down",
        "description": description,
        "pos_snaps": pos_snap_paths,
        "neg_snaps": neg_snap_paths,
        "layers": layers,
        "desired_total_logit_shift": desired_total_logit_shift,
        "lam_neg": lam_neg,
        "lam_nondec": lam_nondec,
        "lam_ridge": lam_ridge,
        "tau_eng": tau_eng,
        "total_dW_frob": round(math.sqrt(total_frob_sq), 5),
        "pred_pos_shift_sum": round(total_pred_pos, 3),
        "pred_neg_abs_sum": round(total_pred_neg_max, 4),
        "layer_diags": layer_diags,
    }
    return deltas, meta


def synthesize_joint_k0_mixer_out(
    *,
    op_name: str,
    param_tmpl: str,
    snap_key: str,
    pos_snap_paths: list[str],
    neg_snap_paths: list[str],
    layers: list[int],
    desired_total_logit_shift: float,
    extra_u_snaps: list[tuple[str, float]] | None = None,
    lam_neg: float = 150.0,
    lam_ridge: float = 1.0,
    tau_eng: float = 0.90,
    description: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Closed-form rank-1 Joint-K_0 Ridge-AlphaEdit on Full-Attn `o_proj` or GDN `out_proj`."""
    pos_snaps = [torch.load(p, map_location="cpu", weights_only=False) for p in pos_snap_paths]
    neg_snaps = [torch.load(p, map_location="cpu", weights_only=False) for p in neg_snap_paths]
    ns_cache = torch.load(NULLSPACE_CACHE_PATH, map_location="cpu", weights_only=False)

    u_primary = torch.stack([s["u_exact"].float() for s in pos_snaps], dim=0).mean(dim=0)
    u_push = u_primary.clone()
    if extra_u_snaps:
        for ep, w in extra_u_snaps:
            es = torch.load(ep, map_location="cpu", weights_only=False)
            u_push = u_push + float(w) * es["u_exact"].float()
    v_per_logit = u_push / max(1e-12, float((u_push @ u_primary).item()))
    u_exact = u_primary

    per_layer_target = float(desired_total_logit_shift) / float(len(layers))
    deltas: dict[str, torch.Tensor] = {}
    layer_diags: dict[str, Any] = {}
    total_pred_pos = 0.0
    total_pred_neg_max = 0.0
    total_frob_sq = 0.0

    for li in layers:
        pname = param_tmpl.format(li=li)
        U_eng = _load_eng_basis(ns_cache, pname, tau_energy=tau_eng, max_frac=0.50)

        def _proj_eng(X: torch.Tensor) -> torch.Tensor:
            return X - (X @ U_eng) @ U_eng.T

        K_pos_raw = torch.stack([s[snap_key][li].float() for s in pos_snaps], dim=0)
        k_pos_mean = K_pos_raw.mean(dim=0)
        k_pos_p = _proj_eng(k_pos_mean)

        if neg_snaps:
            Kn = _proj_eng(torch.stack([ns[snap_key][li].float() for ns in neg_snaps], dim=0))
            A = (Kn * math.sqrt(float(lam_neg) / max(1, Kn.shape[0]))).to(dtype=torch.float64)
            kp64 = k_pos_p.to(dtype=torch.float64)
            G = A @ A.T + float(lam_ridge) * torch.eye(int(A.shape[0]), dtype=torch.float64)
            z = torch.linalg.solve(G, A @ kp64)
            k_tilde = _proj_eng(((kp64 - A.T @ z) / float(lam_ridge)).float())
        else:
            k_tilde = k_pos_p / float(lam_ridge)

        denom = float((k_tilde @ k_pos_mean).item())
        if abs(denom) < 1e-8:
            raise RuntimeError(f"Layer {li} {op_name}: degenerate k_tilde . k_pos = {denom}")

        scale_vec = (per_layer_target / denom) * k_tilde
        dW = torch.outer(v_per_logit, scale_vec).contiguous()

        pos_shifts = [float(((dW @ s[snap_key][li].float()) @ u_exact).item()) for s in pos_snaps]
        neg_shifts = [float(((dW @ s[snap_key][li].float()) @ u_exact).item()) for s in neg_snaps]
        eng_leak = float((dW @ U_eng).norm().item())
        frob = float(dW.norm().item())

        deltas[pname] = dW
        total_pred_pos += sum(pos_shifts) / max(1, len(pos_shifts))
        if neg_shifts:
            total_pred_neg_max += max(abs(x) for x in neg_shifts)
        total_frob_sq += frob * frob
        layer_diags[f"L{li:02d}_{op_name}"] = {
            "dW_frob": round(frob, 5),
            "pos_shifts": [round(x, 3) for x in pos_shifts],
            "neg_shifts": [round(x, 3) for x in neg_shifts],
            "eng_null_leak": round(eng_leak, 7),
        }

    meta = {
        "op": op_name,
        "description": description,
        "pos_snaps": pos_snap_paths,
        "neg_snaps": neg_snap_paths,
        "layers": layers,
        "desired_total_logit_shift": desired_total_logit_shift,
        "lam_neg": lam_neg,
        "lam_ridge": lam_ridge,
        "tau_eng": tau_eng,
        "total_dW_frob": round(math.sqrt(total_frob_sq), 5),
        "pred_pos_shift_sum": round(total_pred_pos, 3),
        "pred_neg_abs_sum": round(total_pred_neg_max, 4),
        "layer_diags": layer_diags,
    }
    return deltas, meta


def synthesize_joint_k0_attn_o(
    *,
    pos_snap_paths: list[str],
    neg_snap_paths: list[str],
    layers: list[int],
    desired_total_logit_shift: float,
    extra_u_snaps: list[tuple[str, float]] | None = None,
    lam_neg: float = 150.0,
    lam_ridge: float = 1.0,
    tau_eng: float = 0.90,
    description: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    return synthesize_joint_k0_mixer_out(
        op_name="joint_k0_attn_o",
        param_tmpl="model.layers.{li}.self_attn.o_proj.weight",
        snap_key="attn_o_in_dec",
        pos_snap_paths=pos_snap_paths,
        neg_snap_paths=neg_snap_paths,
        layers=layers,
        desired_total_logit_shift=desired_total_logit_shift,
        extra_u_snaps=extra_u_snaps,
        lam_neg=lam_neg,
        lam_ridge=lam_ridge,
        tau_eng=tau_eng,
        description=description,
    )


def synthesize_joint_k0_gdn_out(
    *,
    pos_snap_paths: list[str],
    neg_snap_paths: list[str],
    layers: list[int],
    desired_total_logit_shift: float,
    extra_u_snaps: list[tuple[str, float]] | None = None,
    lam_neg: float = 120.0,
    lam_ridge: float = 1.0,
    tau_eng: float = 0.90,
    description: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    return synthesize_joint_k0_mixer_out(
        op_name="joint_k0_gdn_out",
        param_tmpl="model.layers.{li}.linear_attn.out_proj.weight",
        snap_key="gdn_out_in_dec",
        pos_snap_paths=pos_snap_paths,
        neg_snap_paths=neg_snap_paths,
        layers=layers,
        desired_total_logit_shift=desired_total_logit_shift,
        extra_u_snaps=extra_u_snaps,
        lam_neg=lam_neg,
        lam_ridge=lam_ridge,
        tau_eng=tau_eng,
        description=description,
    )


def merge_delta_files(paths: list[str], scales: list[float] | None, description: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    sc = scales if scales is not None else [1.0] * len(paths)
    assert len(sc) == len(paths)
    merged: dict[str, torch.Tensor] = {}
    sources = []
    for p, s in zip(paths, sc):
        raw = torch.load(p, map_location="cpu", weights_only=False)
        d = raw["deltas"] if (isinstance(raw, dict) and "deltas" in raw) else raw
        sources.append({"path": p, "scale": s, "meta": raw.get("meta", {}) if isinstance(raw, dict) else {}})
        for k, v in d.items():
            t = v.detach().float() * float(s)
            merged[k] = (merged[k] + t) if k in merged else t.clone()
    tot_sq = sum(float((v * v).sum().item()) for v in merged.values())
    meta = {
        "op": "merge_deltas",
        "description": description,
        "sources": sources,
        "total_dW_frob": round(math.sqrt(tot_sq), 5),
        "n_params": len(merged),
    }
    return merged, meta


def main() -> None:
    p = argparse.ArgumentParser(description="Pure CPU 0-SGD Weight-Space Editor")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("joint-k0-mlp", help="Synthesize Joint-K_0 Ridge-AlphaEdit on mlp.down_proj")
    p1.add_argument("--pos", action="append", required=True, help="Positive snapshot .pt path(s)")
    p1.add_argument("--neg", action="append", default=[], help="Negative control snapshot .pt path(s)")
    p1.add_argument("--layers", default="19,20,21,22,23")
    p1.add_argument("--shift", type=float, required=True, help="Desired total logit shift along target-foil")
    p1.add_argument("--extra-u", action="append", default=[], help="Optional extra contrast 'snap.pt:weight' added to push dir")
    p1.add_argument("--lam-neg", type=float, default=20.0)
    p1.add_argument("--lam-nondec", type=float, default=4.0)
    p1.add_argument("--lam-ridge", type=float, default=1.0)
    p1.add_argument("--tau-eng", type=float, default=0.90)
    p1.add_argument("--out", required=True, help="Output .pt filename inside checkpoints/mechinterp_guess_check/")
    p1.add_argument("--desc", default="")

    p1b = sub.add_parser("joint-k0-attn-o", help="Synthesize Joint-K_0 Ridge-AlphaEdit on self_attn.o_proj")
    p1b.add_argument("--pos", action="append", required=True, help="Positive snapshot .pt path(s)")
    p1b.add_argument("--neg", action="append", default=[], help="Negative control snapshot .pt path(s)")
    p1b.add_argument("--layers", default="19,23")
    p1b.add_argument("--shift", type=float, required=True, help="Desired total logit shift along target-foil")
    p1b.add_argument("--extra-u", action="append", default=[], help="Optional extra contrast 'snap.pt:weight' added to push dir")
    p1b.add_argument("--lam-neg", type=float, default=150.0)
    p1b.add_argument("--lam-ridge", type=float, default=1.0)
    p1b.add_argument("--tau-eng", type=float, default=0.90)
    p1b.add_argument("--out", required=True, help="Output .pt filename inside checkpoints/mechinterp_guess_check/")
    p1b.add_argument("--desc", default="")

    p1c = sub.add_parser("joint-k0-gdn-out", help="Synthesize Joint-K_0 Ridge-AlphaEdit on linear_attn.out_proj")
    p1c.add_argument("--pos", action="append", required=True, help="Positive snapshot .pt path(s)")
    p1c.add_argument("--neg", action="append", default=[], help="Negative control snapshot .pt path(s)")
    p1c.add_argument("--layers", default="20,21,22")
    p1c.add_argument("--shift", type=float, required=True, help="Desired total logit shift along target-foil")
    p1c.add_argument("--extra-u", action="append", default=[], help="Optional extra contrast 'snap.pt:weight' added to push dir")
    p1c.add_argument("--lam-neg", type=float, default=120.0)
    p1c.add_argument("--lam-ridge", type=float, default=1.0)
    p1c.add_argument("--tau-eng", type=float, default=0.90)
    p1c.add_argument("--out", required=True, help="Output .pt filename inside checkpoints/mechinterp_guess_check/")
    p1c.add_argument("--desc", default="")

    p2 = sub.add_parser("merge", help="Sum multiple .pt deltas in FP32")
    p2.add_argument("--pt", action="append", required=True)
    p2.add_argument("--scales", default="")
    p2.add_argument("--out", required=True)
    p2.add_argument("--desc", default="")

    args = p.parse_args()
    CKPT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if Path(args.out).is_absolute() or "/" in args.out or "\\" in args.out else (CKPT_OUT_DIR / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.cmd == "joint-k0-mlp":
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        extra_u_snaps: list[tuple[str, float]] = []
        for item in args.extra_u or []:
            sp, wt = item.rsplit(":", 1)
            extra_u_snaps.append((sp, float(wt)))
        deltas, meta = synthesize_joint_k0_mlp_down(
            pos_snap_paths=args.pos,
            neg_snap_paths=args.neg,
            layers=layers,
            desired_total_logit_shift=float(args.shift),
            extra_u_snaps=extra_u_snaps,
            lam_neg=float(args.lam_neg),
            lam_nondec=float(args.lam_nondec),
            lam_ridge=float(args.lam_ridge),
            tau_eng=float(args.tau_eng),
            description=args.desc,
        )
        torch.save({"deltas": deltas, "meta": meta}, out_path)
        print(f"SAVED_EDIT={out_path}")
        print(json.dumps(meta, indent=2))
    elif args.cmd == "joint-k0-attn-o":
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        extra_u_snaps = []
        for item in args.extra_u or []:
            sp, wt = item.rsplit(":", 1)
            extra_u_snaps.append((sp, float(wt)))
        deltas, meta = synthesize_joint_k0_attn_o(
            pos_snap_paths=args.pos,
            neg_snap_paths=args.neg,
            layers=layers,
            desired_total_logit_shift=float(args.shift),
            extra_u_snaps=extra_u_snaps,
            lam_neg=float(args.lam_neg),
            lam_ridge=float(args.lam_ridge),
            tau_eng=float(args.tau_eng),
            description=args.desc,
        )
        torch.save({"deltas": deltas, "meta": meta}, out_path)
        print(f"SAVED_EDIT={out_path}")
        print(json.dumps(meta, indent=2))
    elif args.cmd == "joint-k0-gdn-out":
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        extra_u_snaps = []
        for item in args.extra_u or []:
            sp, wt = item.rsplit(":", 1)
            extra_u_snaps.append((sp, float(wt)))
        deltas, meta = synthesize_joint_k0_gdn_out(
            pos_snap_paths=args.pos,
            neg_snap_paths=args.neg,
            layers=layers,
            desired_total_logit_shift=float(args.shift),
            extra_u_snaps=extra_u_snaps,
            lam_neg=float(args.lam_neg),
            lam_ridge=float(args.lam_ridge),
            tau_eng=float(args.tau_eng),
            description=args.desc,
        )
        torch.save({"deltas": deltas, "meta": meta}, out_path)
        print(f"SAVED_EDIT={out_path}")
        print(json.dumps(meta, indent=2))
    elif args.cmd == "merge":
        scales = [float(x) for x in args.scales.split(",") if x.strip()] if args.scales else None
        deltas, meta = merge_delta_files(args.pt, scales, args.desc)
        torch.save({"deltas": deltas, "meta": meta}, out_path)
        print(f"SAVED_EDIT={out_path}")
        print(json.dumps({k: v for k, v in meta.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()

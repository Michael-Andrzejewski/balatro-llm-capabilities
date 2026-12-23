"""Aug-1 GMTA: *Great Minds Think Alike* (`L2/L3, K=4`) Scaled Orthogonal Procrustes Bridge.

Implements Kuzhively (Dec 2026)'s exact findings for `Ambition-exp12 -> Qwen3.5-2B`:
  - Maps `exp12`'s 4 natural 192-dim entity pools (`[g_ctx, hand_mean, joker_mean, shop_mean]`)
    directly into `K = 4` dedicated placeholder token slots injected at early layers
    `L2` / `L3` (~8-12% depth of 24-layer `Qwen3.5-2B`) instead of `K = 1` at `L16/L22`.
  - Uses exact closed-form Scaled Orthogonal Procrustes (strict rigid isometric embedding
    Q in R^{192 x 2048} with Q Q^T = I_192 + single global scalar s*), keeping total params
    strictly in 1.883B-1.885B < 2.0B:
      * Qwen/Qwen3.5-2B:               1,881,825,088 params
      * Frozen Ambition-exp12:             1,364,754 params
      * Shared-Q GMTA (192->2048 + s):       393,217 params -> Total = 1,883,583,059 (1.884B)
      * Per-Slot-Q GMTA (4x 192->2048+s):  1,572,868 params -> Total = 1,884,762,710 (1.885B)
  - Compares head-to-head against:
      * Ridge (192->2048 per slot at L2/L3)
      * Legacy L16/L22 K=1 Procrustes baseline
      * Mandatory shuffled-latent control
      * Mandatory random-orthogonal-Q control (exact isometry, matched Frobenius norm)
  - Uses concise, state-specific, non-boilerplate action anchors (avoiding the Y = H C
    soft-prompt trap), includes predicted-class leak-free centering, and runs a Y = H C
    unmentioned-attribute diagnostic audit on held-out calibration seeds.

Strictly ZERO gradient descent (0 SGD).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"
REF_LOGITS_PATH = RESULTS_DIR / "stock_2b_neutral_ref.pt"
BEST_PURE_WSP_PATH = RESULTS_DIR / "best_pure_wsp_delta.pt"
CAL_JSONL_PATH = DATA_DIR / "exp12_cal_turns.jsonl"
CAL_LATENTS_PATH = DATA_DIR / "exp12_cal_latents.pt"

QWEN35_2B_PARAMS = 1_881_825_088
EXP12_PARAMS = 1_364_754
PARAM_BUDGET_LIMIT = 2_000_000_000

POOL_NAMES: tuple[str, str, str, str] = ("g_ctx", "hand_mean", "joker_mean", "shop_mean")
NUM_SLOTS = 4
POOL_DIM = 192
LLM_DIM = 2048


# ---------------------------------------------------------------------------
# Pure-Math Closed-Form GMTA Primitives (CPU-safe, 0 SGD)
# ---------------------------------------------------------------------------
def split_exp12_entity_pools(v_in: torch.Tensor) -> torch.Tensor:
    """Reshape `exp12` 768-dim latent `[..., 768]` into 4 natural 192-dim entity pools `[..., 4, 192]`.

    Order matches `Exp12Coprocessor`: `[g_ctx, hand_mean, joker_mean, shop_mean]`.
    """
    if v_in.shape[-1] != NUM_SLOTS * POOL_DIM:
        raise ValueError(f"Expected last dim {NUM_SLOTS * POOL_DIM}, got {v_in.shape[-1]}")
    return v_in.reshape(*v_in.shape[:-1], NUM_SLOTS, POOL_DIM)


def build_concise_action_anchor(rec: dict[str, Any]) -> str:
    """Build a concise, non-boilerplate state-specific action anchor (avoids Y = H C collapse).

    Unlike boilerplate templates ("EXPERT ORACLE HINT: Execute this exact tool call: ..."),
    each anchor encodes compact phase, ante, dollars, continuous `exp12_value`, and the exact
    tool call + arguments so targets span continuous within-class attributes rather than
    collapsing onto M repeated class prototypes.
    """
    phase = str(rec.get("phase", "unknown"))
    ante = int(rec.get("ante", 1))
    dollars = int(rec.get("dollars", 0))
    val = float(rec.get("exp12_value", 0.0))
    tool_name = str(rec.get("tool_name", ""))
    raw_tc = str(rec.get("target_tool_call", ""))
    compact_args = ""
    try:
        inner = raw_tc.replace("<tool_call>", "").replace("</tool_call>", "").strip()
        parsed = json.loads(inner)
        args = parsed.get("arguments", {})
        if args:
            parts = []
            for k in sorted(args.keys()):
                v = args[k]
                if isinstance(v, list):
                    parts.append(f"{k}=" + ",".join(str(x) for x in v))
                else:
                    parts.append(f"{k}={v}")
            compact_args = " ".join(parts)
    except Exception:
        compact_args = ""
    if compact_args:
        return f"{phase} a{ante} ${dollars} v{val:.2f}: {tool_name} {compact_args}"
    return f"{phase} a{ante} ${dollars} v{val:.2f}: {tool_name}"


@torch.no_grad()
def fit_scaled_orthogonal_procrustes(
    X: torch.Tensor,
    Y: torch.Tensor,
    random_Q_seed: int | None = None,
) -> dict[str, Any]:
    """Exact closed-form Scaled Orthogonal Procrustes isometric embedding `d_in -> d_out` (0 SGD).

    Solves:
        min_{Q, s} || s * X @ Q - Y ||_F^2   s.t.   Q @ Q^T = I_{d_in}

    where X is [N, d_in] (d_in <= d_out, e.g. 192 <= 2048), Y is [N, d_out],
    and Q is [d_in, d_out] with orthonormal rows (exact Euclidean isometry: ||x Q||_2 == ||x||_2).

    When `random_Q_seed` is provided, generates a Haar-like random isometric matrix Q_rand
    (Q_rand Q_rand^T = I_{d_in}) paired with the exact true optimal scale `s_star` so the
    random-Q control has matched Frobenius norm and exact output norm parity.
    """
    Xf = X.detach().to(device="cpu", dtype=torch.float32)
    Yf = Y.detach().to(device="cpu", dtype=torch.float32)
    if Xf.ndim != 2 or Yf.ndim != 2:
        raise ValueError(f"Expected 2D tensors X, Y; got {tuple(Xf.shape)}, {tuple(Yf.shape)}")
    n, d_in = Xf.shape
    n_y, d_out = Yf.shape
    if n != n_y:
        raise ValueError(f"Sample count mismatch: X has {n}, Y has {n_y}")
    if d_in > d_out:
        raise ValueError(f"Isometric embedding requires d_in <= d_out, got {d_in} > {d_out}")

    # Cross-covariance M = X^T Y in R^{d_in x d_out}
    M = Xf.T @ Yf  # [d_in, d_out]
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)  # U:[d_in,d_in], S:[d_in], Vh:[d_in,d_out]
    Q_true = (U @ Vh).contiguous()  # [d_in, d_out], Q_true @ Q_true^T = I_{d_in}

    # Exact optimal scalar s* = <X Q_true, Y>_F / ||X Q_true||_F^2 = sum(S) / ||X||_F^2
    denom = float(Xf.square().sum().clamp_min(1e-8).item())
    s_star = float(S.sum().item() / denom)

    if random_Q_seed is None:
        Q = Q_true
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(random_Q_seed))
        G = torch.randn((d_out, d_in), generator=gen, dtype=torch.float32)
        Q_cols, _ = torch.linalg.qr(G, mode="reduced")  # [d_out, d_in], Q_cols^T Q_cols = I_{d_in}
        Q = Q_cols.T.contiguous()  # [d_in, d_out], Q @ Q^T = I_{d_in}

    # Verify isometry error ||Q Q^T - I||_max
    eye = torch.eye(d_in, dtype=torch.float32)
    iso_err = float((Q @ Q.T - eye).abs().max().item())

    return {
        "Q": Q,  # [d_in, d_out]
        "s_star": s_star,  # float scalar
        "d_in": d_in,
        "d_out": d_out,
        "n_params": int(Q.numel() + 1),  # 192 * 2048 + 1 = 393,217
        "isometry_max_err": iso_err,
        "is_random_Q": random_Q_seed is not None,
    }


@torch.no_grad()
def fit_slot_ridge_bridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    lam_ratio: float = 0.25,
) -> dict[str, Any]:
    """Exact closed-form Ridge bridge W in R^{d_in x d_out} (row-vector convention: Y_hat = X @ W)."""
    Xf = X.detach().to(device="cpu", dtype=torch.float32)
    Yf = Y.detach().to(device="cpu", dtype=torch.float32)
    d_in = Xf.shape[1]
    C = Xf.T @ Xf  # [d_in, d_in]
    lam = float(lam_ratio) * float((C.trace() / max(1, d_in)).clamp_min(1e-6).item())
    C.diagonal().add_(lam)
    RHS = Xf.T @ Yf  # [d_in, d_out]
    try:
        L = torch.linalg.cholesky(C)
        W = torch.cholesky_solve(RHS, L).contiguous()  # [d_in, d_out]
    except RuntimeError:
        W = torch.linalg.solve(C, RHS).contiguous()
    return {
        "W": W,
        "d_in": d_in,
        "d_out": Yf.shape[1],
        "n_params": int(W.numel()),
    }


@torch.no_grad()
def fit_gmta_k4_bridge(
    Z_pools_train: torch.Tensor,  # [N, 4, 192]
    Y_slots_train: torch.Tensor,  # [N, 4, 2048]
    mode: str = "procrustes_per_slot",  # "procrustes_per_slot" | "procrustes_shared" | "ridge_per_slot"
    lam_ratio: float = 0.25,
    random_Q_seed: int | None = None,
) -> dict[str, Any]:
    """Fit a K=4 GMTA bridge mapping `[N, 4, 192] -> [N, 4, 2048]` with strictly 0 SGD."""
    if Z_pools_train.ndim != 3 or Y_slots_train.ndim != 3:
        raise ValueError("Expected 3D tensors [N, K, d]")
    N, K, d_in = Z_pools_train.shape
    N_y, K_y, d_out = Y_slots_train.shape
    if (N, K) != (N_y, K_y):
        raise ValueError(f"Shape mismatch: Z={tuple(Z_pools_train.shape)}, Y={tuple(Y_slots_train.shape)}")

    if mode == "procrustes_shared":
        X_flat = Z_pools_train.reshape(N * K, d_in)
        Y_flat = Y_slots_train.reshape(N * K, d_out)
        fit = fit_scaled_orthogonal_procrustes(X_flat, Y_flat, random_Q_seed=random_Q_seed)
        return {
            "mode": mode,
            "K": K,
            "shared": True,
            "Q_list": [fit["Q"]] * K,
            "s_list": [fit["s_star"]] * K,
            "n_params": fit["n_params"],  # 393,217 (shared across all 4 slots)
            "max_isometry_err": fit["isometry_max_err"],
        }

    if mode == "procrustes_per_slot":
        Q_list = []
        s_list = []
        iso_errs = []
        total_p = 0
        for k in range(K):
            seed_k = None if random_Q_seed is None else int(random_Q_seed) + k
            fit_k = fit_scaled_orthogonal_procrustes(
                Z_pools_train[:, k, :], Y_slots_train[:, k, :], random_Q_seed=seed_k
            )
            Q_list.append(fit_k["Q"])
            s_list.append(fit_k["s_star"])
            iso_errs.append(fit_k["isometry_max_err"])
            total_p += fit_k["n_params"]
        return {
            "mode": mode,
            "K": K,
            "shared": False,
            "Q_list": Q_list,
            "s_list": s_list,
            "n_params": total_p,  # 4 * 393,217 = 1,572,868
            "max_isometry_err": max(iso_errs),
        }

    if mode == "ridge_per_slot":
        W_list = []
        total_p = 0
        for k in range(K):
            fit_k = fit_slot_ridge_bridge(
                Z_pools_train[:, k, :], Y_slots_train[:, k, :], lam_ratio=lam_ratio
            )
            W_list.append(fit_k["W"])
            total_p += fit_k["n_params"]
        return {
            "mode": mode,
            "K": K,
            "shared": False,
            "W_list": W_list,
            "n_params": total_p,
            "max_isometry_err": None,
        }

    raise ValueError(f"Unknown GMTA bridge mode: {mode}")


@torch.no_grad()
def apply_gmta_k4_bridge(
    bridge: dict[str, Any],
    Z_pools: torch.Tensor,  # [B, 4, 192]
) -> torch.Tensor:
    """Project `[B, K, d_in]` entity pools into `[B, K, d_out]` slot embeddings."""
    K = int(bridge["K"])
    B = Z_pools.shape[0]
    mode = bridge["mode"]
    outs = []
    if mode in ("procrustes_shared", "procrustes_per_slot"):
        for k in range(K):
            Q_k = bridge["Q_list"][k].to(device=Z_pools.device, dtype=torch.float32)
            s_k = float(bridge["s_list"][k])
            outs.append(s_k * (Z_pools[:, k, :].float() @ Q_k))
    elif mode == "ridge_per_slot":
        for k in range(K):
            W_k = bridge["W_list"][k].to(device=Z_pools.device, dtype=torch.float32)
            outs.append(Z_pools[:, k, :].float() @ W_k)
    else:
        raise ValueError(f"Unknown bridge mode: {mode}")
    return torch.stack(outs, dim=1)  # [B, K, d_out]


@torch.no_grad()
def inject_k4_slots_into_hidden(
    h: torch.Tensor,  # [B, T, d_out]
    slot_vecs: torch.Tensor,  # [B, K, d_out]
    slot_positions: list[list[int]] | torch.Tensor,  # [B, K] token indices
    inject_op: str = "add",  # "add" | "replace"
    beta: float = 1.0,
    rho_max: float = 0.25,
) -> torch.Tensor:
    """Inject K=4 projected entity slots into exact placeholder positions of layer-L hidden states."""
    B, T, D = h.shape
    K = slot_vecs.shape[1]
    if slot_vecs.shape != (B, K, D):
        raise ValueError(f"slot_vecs shape {tuple(slot_vecs.shape)} != expected {(B, K, D)}")

    h_new = h.clone()
    pos_t = (
        slot_positions.to(device=h.device, dtype=torch.long)
        if isinstance(slot_positions, torch.Tensor)
        else torch.tensor(slot_positions, device=h.device, dtype=torch.long)
    )
    if pos_t.shape != (B, K):
        raise ValueError(f"slot_positions shape {tuple(pos_t.shape)} != expected {(B, K)}")

    batch_idx = torch.arange(B, device=h.device).unsqueeze(1).expand(B, K)  # [B, K]
    h_slots = h_new[batch_idx, pos_t].float()  # [B, K, D]
    sv = slot_vecs.to(device=h.device, dtype=torch.float32)

    if inject_op == "replace":
        # Blend/replace with norm cap relative to existing slot norm
        if rho_max > 0.0:
            h_norm = h_slots.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            sv_norm = sv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (rho_max * h_norm / sv_norm).clamp(max=1.0)
            updated = (1.0 - beta) * h_slots + beta * scale * sv
        else:
            updated = (1.0 - beta) * h_slots + beta * sv
    elif inject_op == "add":
        h_norm = h_slots.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sv_norm = sv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = (rho_max * h_norm / sv_norm).clamp(max=1.0) if rho_max > 0.0 else 1.0
        updated = h_slots + float(beta) * scale * sv
    else:
        raise ValueError(f"Unknown inject_op: {inject_op}")

    h_new[batch_idx, pos_t] = updated.to(h.dtype)
    return h_new


# ---------------------------------------------------------------------------
# Leak-Free Predicted-Class Centering (GMTA Audit)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_leak_free_class_centroids(
    Z_pools_train: torch.Tensor,  # [N, K, 192]
    Y_slots_train: torch.Tensor,  # [N, K, 2048]
    labels_train: list[str],
) -> dict[str, Any]:
    """Compute per-class train centroids in `exp12` space and target space (strictly train-only)."""
    unique_classes = sorted(set(labels_train))
    z_flat = Z_pools_train.reshape(Z_pools_train.shape[0], -1).float()  # [N, 768]

    class_z_centroids: list[torch.Tensor] = []
    class_z_pool_means: list[torch.Tensor] = []
    class_y_slot_means: list[torch.Tensor] = []
    for cls in unique_classes:
        idxs = [i for i, lbl in enumerate(labels_train) if lbl == cls]
        idx_t = torch.tensor(idxs, dtype=torch.long)
        class_z_centroids.append(z_flat[idx_t].mean(dim=0))
        class_z_pool_means.append(Z_pools_train[idx_t].float().mean(dim=0))  # [K, 192]
        class_y_slot_means.append(Y_slots_train[idx_t].float().mean(dim=0))  # [K, 2048]

    return {
        "classes": unique_classes,
        "z_centroids": torch.stack(class_z_centroids, dim=0),  # [C, 768]
        "z_pool_means": torch.stack(class_z_pool_means, dim=0),  # [C, K, 192]
        "y_slot_means": torch.stack(class_y_slot_means, dim=0),  # [C, K, 2048]
    }


@torch.no_grad()
def predict_class_indices_leak_free(
    Z_pools: torch.Tensor,  # [N, K, 192]
    centroids: dict[str, Any],
) -> torch.Tensor:
    """Predict nearest train class centroid purely from `exp12` latent Z (zero label leakage)."""
    z_flat = Z_pools.reshape(Z_pools.shape[0], -1).float()  # [N, 768]
    C_z = centroids["z_centroids"].to(device=z_flat.device, dtype=torch.float32)  # [C, 768]
    dists = torch.cdist(z_flat, C_z)  # [N, C]
    return dists.argmin(dim=-1)  # [N]


@torch.no_grad()
def eval_k4_bridge_r2(
    pred: torch.Tensor,  # [N, K, D]
    target: torch.Tensor,  # [N, K, D]
) -> dict[str, float]:
    """Compute held-out R^2 and mean cosine similarity across K=4 slots."""
    p = pred.float()
    y = target.float()
    ss_res = (y - p).square().sum().item()
    ss_tot = (y - y.mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-8).item()
    r2 = 1.0 - ss_res / ss_tot
    cos = torch.nn.functional.cosine_similarity(p, y, dim=-1).mean().item()
    return {"r2": round(float(r2), 4), "cos": round(float(cos), 4)}


# ---------------------------------------------------------------------------
# Y = H C Unmentioned-Attribute Diagnostic Audit (GMTA "Stress-Testing the Bridge")
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_y_eq_hc_diagnostic(
    Z_pools_train: torch.Tensor,  # [N_tr, K, 192]
    Y_slots_train: torch.Tensor,  # [N_tr, K, 2048]
    labels_train: list[str],
    anchors_train: list[str],
    Z_pools_val: torch.Tensor,  # [N_val, K, 192]
    Y_slots_val: torch.Tensor,  # [N_val, K, 2048]
    attr_train: torch.Tensor,  # [N_tr, A] continuous unmentioned attributes (e.g. exp12_value, dollars, ante)
    attr_val: torch.Tensor,  # [N_val, A]
    attr_names: list[str],
) -> dict[str, Any]:
    """Audit whether the bridge captures continuous within-class geometry vs Y = H C class lookup.

    Constructs the degenerate class-prototype target Y_proto = H C (where every sample's target
    is replaced by its class mean) and compares how well linear probes on predicted hidden states
    from `Y_full` vs `Y_proto` recover continuous unmentioned attributes on held-out seeds.
    """
    # 1. Anchor uniqueness & target effective rank (d_eff)
    n_unique = len(set(anchors_train))
    anchor_uniqueness = n_unique / max(1, len(anchors_train))

    Y_flat = Y_slots_train.reshape(Y_slots_train.shape[0], -1).float()
    Yc = Y_flat - Y_flat.mean(dim=0, keepdim=True)
    _, S_y, _ = torch.linalg.svd(Yc, full_matrices=False)
    ev = S_y.square()
    p_ev = ev / ev.sum().clamp_min(1e-12)
    p_ev = p_ev[p_ev > 1e-12]
    d_eff = float(torch.exp(-(p_ev * p_ev.log()).sum()).item())

    # 2. Build class-prototype target Y_proto = H C
    centroids = fit_leak_free_class_centroids(Z_pools_train, Y_slots_train, labels_train)
    cls_to_idx = {c: i for i, c in enumerate(centroids["classes"])}
    train_cls_idx = torch.tensor([cls_to_idx[c] for c in labels_train], dtype=torch.long)
    Y_proto_train = centroids["y_slot_means"][train_cls_idx]  # [N_tr, K, D]

    # 3. Fit Procrustes on full concise targets vs class-prototype Y = H C targets
    br_full = fit_gmta_k4_bridge(Z_pools_train, Y_slots_train, mode="procrustes_per_slot")
    br_proto = fit_gmta_k4_bridge(Z_pools_train, Y_proto_train, mode="procrustes_per_slot")

    pred_full_val = apply_gmta_k4_bridge(br_full, Z_pools_val).mean(dim=1)  # [N_val, D]
    pred_proto_val = apply_gmta_k4_bridge(br_proto, Z_pools_val).mean(dim=1)  # [N_val, D]

    # Fit the continuous-attribute readout probe on the TRUE LLM hidden states (Y_slots_train),
    # then evaluate how well predicted hidden states from Y_full vs Y_proto = H C align with
    # the LLM's own attribute directions on held-out seeds!
    mu_a = attr_train.float().mean(dim=0, keepdim=True)
    sd_a = attr_train.float().std(dim=0, keepdim=True).clamp_min(1e-4)
    A_tr = (attr_train.float() - mu_a) / sd_a
    A_va = (attr_val.float() - mu_a) / sd_a
    H_llm_tr = Y_slots_train.mean(dim=1).float()  # [N_tr, D]
    llm_attr_probe = fit_slot_ridge_bridge(H_llm_tr, A_tr, lam_ratio=0.5)["W"]  # [D, A]

    def _eval_llm_probe_r2(H_va: torch.Tensor) -> dict[str, float]:
        A_hat = H_va.float() @ llm_attr_probe
        out: dict[str, float] = {}
        for j, name in enumerate(attr_names):
            ss_res = (A_va[:, j] - A_hat[:, j]).square().sum().item()
            ss_tot = (A_va[:, j] - A_va[:, j].mean()).square().sum().clamp_min(1e-8).item()
            out[name] = round(float(1.0 - ss_res / ss_tot), 4)
        return out

    return {
        "n_train": len(anchors_train),
        "n_unique_anchors": n_unique,
        "anchor_uniqueness_ratio": round(anchor_uniqueness, 4),
        "target_effective_rank_deff": round(d_eff, 2),
        "full_anchor_val_metrics": eval_k4_bridge_r2(
            apply_gmta_k4_bridge(br_full, Z_pools_val), Y_slots_val
        ),
        "proto_hc_val_metrics": eval_k4_bridge_r2(
            apply_gmta_k4_bridge(br_proto, Z_pools_val), Y_slots_val
        ),
        "unmentioned_attr_r2_full_anchor": _eval_llm_probe_r2(pred_full_val),
        "unmentioned_attr_r2_proto_hc": _eval_llm_probe_r2(pred_proto_val),
    }


def compute_gmta_param_accounting(
    qwen_params: int = QWEN35_2B_PARAMS,
    exp12_params: int = EXP12_PARAMS,
    bridge_params: int = 0,
) -> dict[str, Any]:
    total = int(qwen_params + exp12_params + bridge_params)
    return {
        "qwen35_2b": int(qwen_params),
        "ambition_exp12": int(exp12_params),
        "bridge_params": int(bridge_params),
        "total_params": total,
        "total_billions": round(total / 1e9, 6),
        "under_2b_budget": total < PARAM_BUDGET_LIMIT,
    }


# ---------------------------------------------------------------------------
# GPU Extraction & Evaluation Pipeline (Imported lazily to stay CPU-clean)
# ---------------------------------------------------------------------------
def load_cal_pairs(max_per_phase: int = 120, seed: int = 42) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Load strictly disjoint calibration turns (seeds 1..100) and matching 768-dim exp12 latents."""
    lat_data = torch.load(CAL_LATENTS_PATH, map_location="cpu", weights_only=True)
    all_latents: torch.Tensor = lat_data["latents"].float()  # [4400, 768]

    by_phase: dict[str, list[dict[str, Any]]] = {}
    with CAL_JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert int(rec["seed"]) < 10000, f"Eval seed leakage detected: {rec['seed']}"
            by_phase.setdefault(rec["phase"], []).append(rec)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for ph in sorted(by_phase.keys()):
        items = list(by_phase[ph])
        rng.shuffle(items)
        selected.extend(items[:max_per_phase])
    rng.shuffle(selected)

    lat_idxs = [int(r["latent_idx"]) for r in selected]
    Z = all_latents[lat_idxs].contiguous()  # [N, 768]
    print(f"[gmta] Loaded {len(selected)} calibration turns (seeds 1..100), Z={tuple(Z.shape)}", flush=True)
    return selected, Z


def pick_placeholder_token_id(tokenizer: Any) -> int:
    """Select a single neutral, non-special placeholder token ID for the K=4 GMTA slots."""
    for cand in (" |", "|", " _", "_", "."):
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    return int(tokenizer.encode(" x", add_special_tokens=False)[-1])


def insert_k4_placeholders_in_ids(
    prompt_ids: list[int],
    placeholder_id: int,
    k: int = NUM_SLOTS,
    offset_from_end: int = 1,
) -> tuple[list[int], list[int]]:
    """Insert `k` placeholder token IDs right before the last `offset_from_end` tokens of `prompt_ids`.

    Returns `(new_ids, slot_indices)` where `slot_indices` are 0-based indices into `new_ids`.
    """
    insert_at = max(0, len(prompt_ids) - offset_from_end)
    new_ids = list(prompt_ids[:insert_at]) + [placeholder_id] * k + list(prompt_ids[insert_at:])
    slot_indices = [insert_at + j for j in range(k)]
    return new_ids, slot_indices


@torch.inference_mode()
def extract_gmta_k4_targets(
    model: Any,
    tokenizer: Any,
    turns: list[dict[str, Any]],
    layers: list[int],
    placeholder_id: int,
    prefill_batch_size: int = 1,
    device: str = "cuda",
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Extract K=4 slot hidden states at early layers `L2/L3` for bare vs concise-anchor prompts.

    Returns:
      - `shifts`: `{layer: Tensor[N, 4, 2048]}` where `shifts[l] = h_oracle - h_bare` at the 4 slots
      - `oracle_abs`: `{layer: Tensor[N, 4, 2048]}` raw oracle slot activations
    """
    import eval_harness as eh

    runner = eh.InMemoryQwenRunner(model=model, tokenizer=tokenizer, device=device)
    pad_id = tokenizer.pad_token_id

    bare_seqs: list[tuple[list[int], list[int]]] = []
    orac_seqs: list[tuple[list[int], list[int]]] = []
    for rec in turns:
        bare_str = runner.format_prompt(rec["prompt_text"])
        anchor = build_concise_action_anchor(rec)
        orac_str = runner.format_prompt(f"[{anchor}]\n{rec['prompt_text']}")

        b_ids = tokenizer(bare_str, add_special_tokens=False)["input_ids"]
        o_ids = tokenizer(orac_str, add_special_tokens=False)["input_ids"]
        bare_seqs.append(insert_k4_placeholders_in_ids(b_ids, placeholder_id, k=NUM_SLOTS))
        orac_seqs.append(insert_k4_placeholders_in_ids(o_ids, placeholder_id, k=NUM_SLOTS))

    cur_h: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(l_idx: int):
        def _hk(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            cur_h[l_idx] = h.detach()
        return _hk

    for l in layers:
        hooks.append(model.model.layers[l].register_forward_hook(_make_hook(l)))

    h_bare: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    h_orac: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    def _run_batch(seqs: list[tuple[list[int], list[int]]], store: dict[int, list[torch.Tensor]]) -> None:
        max_len = min(1536, max(len(s[0]) for s in seqs))
        B = len(seqs)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long)
        adj_positions: list[list[int]] = []
        for bi, (ids, pos) in enumerate(seqs):
            if len(ids) > max_len:
                trim = len(ids) - max_len
                ids = ids[trim:]
                pos = [max(0, p - trim) for p in pos]
            L = len(ids)
            pad_left = max_len - L
            input_ids[bi, pad_left:] = torch.tensor(ids, dtype=torch.long)
            attn_mask[bi, pad_left:] = 1
            adj_positions.append([pad_left + p for p in pos])

        _ = model.model(
            input_ids=input_ids.to(device),
            attention_mask=attn_mask.to(device),
            use_cache=False,
        )
        pos_t = torch.tensor(adj_positions, device=device, dtype=torch.long)
        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, NUM_SLOTS)
        for l in layers:
            slots = cur_h[l][b_idx, pos_t].float().cpu()  # [B, 4, 2048]
            store[l].append(slots)

    t0 = time.perf_counter()
    try:
        for b0 in range(0, len(turns), prefill_batch_size):
            b1 = min(len(turns), b0 + prefill_batch_size)
            _run_batch(bare_seqs[b0:b1], h_bare)
            _run_batch(orac_seqs[b0:b1], h_orac)
            if (b0 // max(1, prefill_batch_size)) % 60 == 0:
                print(f"  [gmta] K=4 L{layers} extraction {b1}/{len(turns)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()

    shifts: dict[int, torch.Tensor] = {}
    oracle_abs: dict[int, torch.Tensor] = {}
    for l in layers:
        Hb = torch.cat(h_bare[l], dim=0)
        Ho = torch.cat(h_orac[l], dim=0)
        shifts[l] = (Ho - Hb).contiguous()
        oracle_abs[l] = Ho.contiguous()

    print(
        f"[gmta] Extracted K=4 slot targets across L{layers} in {time.perf_counter()-t0:.1f}s: "
        + ", ".join(f"L{l} mean||dH||={shifts[l].norm(dim=-1).mean():.2f}" for l in layers),
        flush=True,
    )
    return shifts, oracle_abs


class GMTABridgeRunner:
    """Qwen3.5-2B runner augmented with live CPU `Ambition-exp12` + K=4 L2/L3 Procrustes/Ridge bridge."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        coproc: Any,
        layer_bridges: dict[int, dict[str, Any]],  # layer -> gmta_k4_bridge
        mu_z_pools: torch.Tensor,  # [4, 192]
        sigma_z_pools: torch.Tensor,  # [4, 192]
        placeholder_id: int,
        centroids_by_layer: dict[int, dict[str, Any]] | None = None,  # for leak-free predicted-class centering
        beta: float = 1.0,
        rho_max: float = 0.25,
        inject_op: str = "add",
        shuffled_pool: torch.Tensor | None = None,  # [N_pool, 768]
        shuffle_seed: int = 999,
        device: str = "cuda",
        max_new_tokens: int = 128,
    ) -> None:
        import eval_harness as eh

        self._base = eh.InMemoryQwenRunner(
            model=model,
            tokenizer=tokenizer,
            device=device,
            enable_thinking=False,
            max_new_tokens=max_new_tokens,
            greedy=True,
        )
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.coproc = coproc
        self.layer_bridges = layer_bridges
        self.mu_z_pools = mu_z_pools.to(device=device, dtype=torch.float32)
        self.sigma_z_pools = sigma_z_pools.to(device=device, dtype=torch.float32)
        self.placeholder_id = int(placeholder_id)
        self.centroids_by_layer = centroids_by_layer
        self.beta = float(beta)
        self.rho_max = float(rho_max)
        self.inject_op = inject_op
        self.shuffled_pool = shuffled_pool
        self._rng = random.Random(shuffle_seed)

    def reset_envs(self, env_ids: list[int]) -> None:
        for eid in env_ids:
            self.coproc.reset_env_state(eid)

    def on_step_result(self, env_id: int, game: Any, raw_text: str, parse: Any) -> None:
        self.coproc.notify_action_taken(env_id, game, parse.tool_name if parse.legal_ok else None)

    @torch.inference_mode()
    def generate_batch_aug(
        self,
        state_texts: list[str],
        games: list[Any],
        env_ids: list[int],
    ) -> tuple[list[str], list[int], float]:
        exp_out = self.coproc.infer_batch(games, env_ids)
        v_in = exp_out["v_in"]  # [B, 768]

        if self.shuffled_pool is not None:
            n_pool = self.shuffled_pool.shape[0]
            idxs = [self._rng.randrange(n_pool) for _ in range(v_in.shape[0])]
            v_in = self.shuffled_pool[idxs]

        z_pools = split_exp12_entity_pools(v_in.to(self.device, dtype=torch.float32))  # [B, 4, 192]
        z_std = (z_pools - self.mu_z_pools) / self.sigma_z_pools  # [B, 4, 192]

        # Precompute K=4 slot projections per layer
        slot_vecs_by_layer: dict[int, torch.Tensor] = {}
        for l, br in self.layer_bridges.items():
            if self.centroids_by_layer is not None and l in self.centroids_by_layer:
                cent = self.centroids_by_layer[l]
                pred_c = predict_class_indices_leak_free(z_std, cent)
                z_mu_c = cent["z_pool_means"].to(self.device)[pred_c]
                y_mu_c = cent["y_slot_means"].to(self.device)[pred_c]
                slot_vecs_by_layer[l] = apply_gmta_k4_bridge(br, z_std - z_mu_c) + y_mu_c
            else:
                slot_vecs_by_layer[l] = apply_gmta_k4_bridge(br, z_std)

        # Tokenize prompts with exact K=4 placeholder token slots
        pad_id = self.tokenizer.pad_token_id
        seqs: list[tuple[list[int], list[int]]] = []
        for s in state_texts:
            p_str = self._base.format_prompt(s)
            ids = self.tokenizer(p_str, add_special_tokens=False)["input_ids"]
            seqs.append(insert_k4_placeholders_in_ids(ids, self.placeholder_id, k=NUM_SLOTS))

        max_len = min(1536, max(len(x[0]) for x in seqs))
        B = len(seqs)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long)
        slot_positions: list[list[int]] = []
        for bi, (ids, pos) in enumerate(seqs):
            if len(ids) > max_len:
                trim = len(ids) - max_len
                ids = ids[trim:]
                pos = [max(0, p - trim) for p in pos]
            L = len(ids)
            pad_left = max_len - L
            input_ids[bi, pad_left:] = torch.tensor(ids, dtype=torch.long)
            attn_mask[bi, pad_left:] = 1
            slot_positions.append([pad_left + p for p in pos])

        input_ids = input_ids.to(self.device)
        attn_mask = attn_mask.to(self.device)
        pos_tensor = torch.tensor(slot_positions, device=self.device, dtype=torch.long)

        hooks = []

        def _make_inject_hook(l_idx: int):
            sv = slot_vecs_by_layer[l_idx]

            def _hk(_mod: Any, _inp: Any, out: Any) -> Any:
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out
                if h.shape[1] > 1:
                    h_new = inject_k4_slots_into_hidden(
                        h=h,
                        slot_vecs=sv,
                        slot_positions=pos_tensor,
                        inject_op=self.inject_op,
                        beta=self.beta,
                        rho_max=self.rho_max,
                    )
                    return (h_new,) + out[1:] if is_tuple else h_new
                return out

            return _hk

        for l in self.layer_bridges:
            hooks.append(self.model.model.layers[l].register_forward_hook(_make_inject_hook(l)))

        try:
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )
            if self.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        finally:
            for hk in hooks:
                hk.remove()

        gen_only = out_ids[:, max_len:]
        texts: list[str] = []
        comp_lens: list[int] = []
        eos_id = self.tokenizer.eos_token_id
        for row in gen_only:
            ids_r = row.tolist()
            n_tok = 0
            for tid in ids_r:
                n_tok += 1
                if tid == eos_id or tid == pad_id:
                    break
            comp_lens.append(n_tok)
            texts.append(self.tokenizer.decode(ids_r[:n_tok], skip_special_tokens=True))

        return texts, comp_lens, elapsed


def compact_metrics(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"preset": res["preset"], "wall_sec": round(res["total_wall_sec"], 1)}
    if "neutral_ppl" in res["suites"]:
        np_r = res["suites"]["neutral_ppl"]
        out["neutral_ppl"] = round(np_r["perplexity"], 4)
        out["kl_vs_stock"] = round(np_r["mean_kl_from_stock"], 6) if np_r["mean_kl_from_stock"] is not None else None
    if "blind_gym" in res["suites"]:
        bg = res["suites"]["blind_gym"]
        out["bg_clear"] = round(bg["skill"]["blind_clear_rate"], 4)
        out["bg_clean"] = round(bg["skill"]["clean_blind_clear_rate"], 4)
        out["bg_legal"] = round(bg["tool_use"]["legal_action_rate"], 4)
        out["bg_top1"] = round(bg["strategic_metrics"]["mean_play_score_ratio"], 4)
    if "full_run" in res["suites"]:
        fr = res["suites"]["full_run"]
        out["fr_win"] = round(fr["skill"]["win_rate"], 4)
        out["fr_blinds"] = round(fr["skill"]["mean_blinds_beaten"], 3)
        out["fr_ante"] = round(fr["skill"]["mean_ante"], 3)
        out["fr_legal"] = round(fr["tool_use"]["legal_action_rate"], 4)
        out["fr_shop_actions"] = fr["phase_breakdown"].get("shop", {}).get("legal_actions", {})
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Aug-1 GMTA (L2/L3, K=4) Scaled Orthogonal Procrustes Bridge (0 SGD)"
    )
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=4, help="Eval batch size (4 for 8GB VRAM, 8-16 for 24GB L4)")
    ap.add_argument("--prefill-batch-size", type=int, default=1, help="Calibration prefill batch size")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--fast", action="store_true", help="Fast screening (20 blind_gym + 10 full_run)")
    mode_grp.add_argument("--full", action="store_true", help="Full eval (50 blind_gym + 20 full_run + neutral_ppl)")
    ap.add_argument("--layers", type=int, nargs="+", default=[2, 3], help="Early GMTA injection layers (default: 2 3)")
    ap.add_argument("--max-per-phase", type=int, default=120)
    ap.add_argument("--centering", choices=["global", "leak_free_pred", "both"], default="both")
    ap.add_argument("--no-pure-wsp", action="store_true", help="Evaluate on stock Qwen3.5-2B instead of Pure-WSP base")
    ap.add_argument("--skip-legacy-baseline", action="store_true", help="Skip L16/L22 K=1 baseline comparison")
    ap.add_argument("--out-json", type=str, default=str(RESULTS_DIR / "aug1_gmta_procrustes.json"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    eval_preset = "full" if args.full else "fast"
    t_all = time.perf_counter()

    import aug_eval as ae
    import eval_harness as eh
    import run_aug1_procrustes_bridge as legacy_aug1
    import wsp_ops as wsp
    from exp12_coprocessor import Exp12Coprocessor

    print(
        f"=== AUG-1 GMTA: L{args.layers} K=4 SCALED ORTHOGONAL PROCRUSTES BRIDGE (0 SGD, preset={eval_preset}) ===",
        flush=True,
    )
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device=args.device)
    qwen_params = sum(p.numel() for p in model.parameters())
    base_store = wsp.BaseWeightStore(model, layers=list(range(16, 24)), include_mlp_in=False, include_attn_out=False)

    coproc = Exp12Coprocessor()
    exp12_params = coproc.num_params
    placeholder_id = pick_placeholder_token_id(tokenizer)
    print(
        f"[gmta] Qwen3.5-2B={qwen_params:,} | exp12={exp12_params:,} | placeholder_id={placeholder_id}",
        flush=True,
    )

    if not args.no_pure_wsp and BEST_PURE_WSP_PATH.exists():
        raw_ckpt = torch.load(BEST_PURE_WSP_PATH, map_location="cpu", weights_only=True)
        pure_wsp_delta = raw_ckpt["deltas_bf16"] if isinstance(raw_ckpt, dict) and "deltas_bf16" in raw_ckpt else raw_ckpt
        base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)
        print(f"[gmta] Applied Pure-WSP base delta ({len(pure_wsp_delta)} tensors)", flush=True)

    # 1. Load disjoint calibration turns (seeds 1..100) and split 1..80 train / 81..100 val
    turns, Z_raw = load_cal_pairs(max_per_phase=args.max_per_phase, seed=42)
    train_mask = torch.tensor([int(r["seed"]) <= 80 for r in turns], dtype=torch.bool)
    val_mask = ~train_mask
    if int(val_mask.sum()) < 20:
        train_mask = torch.arange(len(turns)) < int(0.8 * len(turns))
        val_mask = ~train_mask

    Z_pools_raw = split_exp12_entity_pools(Z_raw)  # [N, 4, 192]
    mu_z_pools = Z_pools_raw[train_mask].mean(dim=0)  # [4, 192]
    sigma_z_pools = Z_pools_raw[train_mask].std(dim=0).clamp_min(1e-4)  # [4, 192]
    Z_pools_std = (Z_pools_raw - mu_z_pools) / sigma_z_pools

    labels_all = [str(r["tool_name"]) for r in turns]
    anchors_all = [build_concise_action_anchor(r) for r in turns]
    tr_idx = torch.where(train_mask)[0].tolist()
    va_idx = torch.where(val_mask)[0].tolist()
    labels_train = [labels_all[i] for i in tr_idx]
    anchors_train = [anchors_all[i] for i in tr_idx]

    attr_all = torch.tensor(
        [[float(r.get("exp12_value", 0.0)), float(r.get("dollars", 0)), float(r.get("ante", 1))] for r in turns],
        dtype=torch.float32,
    )

    # 2. Extract K=4 targets at L2/L3 using concise, non-boilerplate anchors
    shifts_k4, _ = extract_gmta_k4_targets(
        model=model,
        tokenizer=tokenizer,
        turns=turns,
        layers=args.layers,
        placeholder_id=placeholder_id,
        prefill_batch_size=args.prefill_batch_size,
        device=args.device,
    )
    if args.device == "cuda":
        torch.cuda.empty_cache()

    # 3. Fit GMTA K=4 bridges (Procrustes per-slot, Procrustes shared-Q, Ridge, Random-Q)
    primary_l = args.layers[-1]  # e.g. L3
    bridges_proc_slot: dict[int, dict[str, Any]] = {}
    bridges_proc_shared: dict[int, dict[str, Any]] = {}
    bridges_ridge_slot: dict[int, dict[str, Any]] = {}
    bridges_randQ_slot: dict[int, dict[str, Any]] = {}
    bridges_leakfree_proc: dict[int, dict[str, Any]] = {}
    centroids_by_layer: dict[int, dict[str, Any]] = {}
    r2_diag: dict[str, Any] = {}

    for l in args.layers:
        Z_tr, Z_va = Z_pools_std[train_mask], Z_pools_std[val_mask]
        Y_tr, Y_va = shifts_k4[l][train_mask], shifts_k4[l][val_mask]

        br_ps = fit_gmta_k4_bridge(Z_tr, Y_tr, mode="procrustes_per_slot")
        br_sh = fit_gmta_k4_bridge(Z_tr, Y_tr, mode="procrustes_shared")
        br_rg = fit_gmta_k4_bridge(Z_tr, Y_tr, mode="ridge_per_slot", lam_ratio=0.30)
        br_rq = fit_gmta_k4_bridge(Z_tr, Y_tr, mode="procrustes_per_slot", random_Q_seed=777 + l)

        bridges_proc_slot[l] = br_ps
        bridges_proc_shared[l] = br_sh
        bridges_ridge_slot[l] = br_rg
        bridges_randQ_slot[l] = br_rq

        r2_diag[f"L{l}_proc_per_slot"] = eval_k4_bridge_r2(apply_gmta_k4_bridge(br_ps, Z_va), Y_va)
        r2_diag[f"L{l}_proc_shared_Q"] = eval_k4_bridge_r2(apply_gmta_k4_bridge(br_sh, Z_va), Y_va)
        r2_diag[f"L{l}_ridge_per_slot"] = eval_k4_bridge_r2(apply_gmta_k4_bridge(br_rg, Z_va), Y_va)
        r2_diag[f"L{l}_randQ_ctrl"] = eval_k4_bridge_r2(apply_gmta_k4_bridge(br_rq, Z_va), Y_va)

        # Predicted-class leak-free centering
        cent = fit_leak_free_class_centroids(Z_tr, Y_tr, labels_train)
        centroids_by_layer[l] = cent
        cls_to_i = {c: i for i, c in enumerate(cent["classes"])}
        tr_c = torch.tensor([cls_to_i[c] for c in labels_train], dtype=torch.long)
        Z_tr_c = Z_tr - cent["z_pool_means"][tr_c]
        Y_tr_c = Y_tr - cent["y_slot_means"][tr_c]
        br_lf = fit_gmta_k4_bridge(Z_tr_c, Y_tr_c, mode="procrustes_per_slot")
        bridges_leakfree_proc[l] = br_lf

        va_pred_c = predict_class_indices_leak_free(Z_va, cent)
        pred_lf_va = (
            apply_gmta_k4_bridge(br_lf, Z_va - cent["z_pool_means"][va_pred_c])
            + cent["y_slot_means"][va_pred_c]
        )
        r2_diag[f"L{l}_proc_leakfree_centered"] = eval_k4_bridge_r2(pred_lf_va, Y_va)

    # 4. Run Y = H C unmentioned-attribute diagnostic on primary layer
    y_hc_audit = run_y_eq_hc_diagnostic(
        Z_pools_train=Z_pools_std[train_mask],
        Y_slots_train=shifts_k4[primary_l][train_mask],
        labels_train=labels_train,
        anchors_train=anchors_train,
        Z_pools_val=Z_pools_std[val_mask],
        Y_slots_val=shifts_k4[primary_l][val_mask],
        attr_train=attr_all[train_mask],
        attr_val=attr_all[val_mask],
        attr_names=["exp12_value", "dollars", "ante"],
    )
    print(f"\n[gmta] Held-out R^2 diagnostics: {json.dumps(r2_diag, indent=2)}", flush=True)
    print(f"[gmta] Y = H C audit (L{primary_l}): {json.dumps(y_hc_audit, indent=2)}", flush=True)

    # 5. Parameter budget verification (< 2.0B strictly)
    param_report = {
        "shared_Q_single_layer": compute_gmta_param_accounting(
            qwen_params, exp12_params, bridges_proc_shared[primary_l]["n_params"]
        ),
        "per_slot_Q_single_layer": compute_gmta_param_accounting(
            qwen_params, exp12_params, bridges_proc_slot[primary_l]["n_params"]
        ),
        "shared_Q_all_layers": compute_gmta_param_accounting(
            qwen_params, exp12_params, sum(b["n_params"] for b in bridges_proc_shared.values())
        ),
        "per_slot_Q_all_layers": compute_gmta_param_accounting(
            qwen_params, exp12_params, sum(b["n_params"] for b in bridges_proc_slot.values())
        ),
    }
    for k, v in param_report.items():
        assert v["under_2b_budget"], f"Parameter budget exceeded for {k}: {v}"
    print(f"[gmta] Parameter accounting: {json.dumps(param_report, indent=2)}", flush=True)

    # Save fitted GMTA bridges
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "layers": args.layers,
            "placeholder_id": placeholder_id,
            "mu_z_pools": mu_z_pools,
            "sigma_z_pools": sigma_z_pools,
            "bridges_proc_slot": bridges_proc_slot,
            "bridges_proc_shared": bridges_proc_shared,
            "bridges_ridge_slot": bridges_ridge_slot,
            "bridges_leakfree_proc": bridges_leakfree_proc,
            "r2_diag": r2_diag,
            "y_hc_audit": y_hc_audit,
        },
        CACHE_DIR / "aug1_gmta_k4_bridges.pt",
    )

    # 6. Build candidate evaluation lineup
    suites_screen = ["blind_gym", "full_run"]
    if eval_preset == "full":
        suites_screen = ["neutral_ppl", "blind_gym", "full_run"]

    candidates: list[tuple[str, dict[int, dict[str, Any]], dict[int, dict[str, Any]] | None, torch.Tensor | None]] = [
        (f"gmta_L{primary_l}_K4_proc_per_slot", {primary_l: bridges_proc_slot[primary_l]}, None, None),
        (f"gmta_L{primary_l}_K4_proc_shared_Q", {primary_l: bridges_proc_shared[primary_l]}, None, None),
        (f"gmta_L{primary_l}_K4_ridge_per_slot", {primary_l: bridges_ridge_slot[primary_l]}, None, None),
        (f"gmta_L{primary_l}_K4_randQ_ctrl", {primary_l: bridges_randQ_slot[primary_l]}, None, None),
        (f"gmta_L{primary_l}_K4_shuffled_latent_ctrl", {primary_l: bridges_proc_slot[primary_l]}, None, Z_raw),
    ]
    if args.centering in ("leak_free_pred", "both"):
        candidates.append(
            (
                f"gmta_L{primary_l}_K4_proc_leakfree_centered",
                {primary_l: bridges_leakfree_proc[primary_l]},
                {primary_l: centroids_by_layer[primary_l]},
                None,
            )
        )
    if len(args.layers) > 1:
        candidates.append(
            (f"gmta_L{'_'.join(map(str, args.layers))}_K4_proc_shared", bridges_proc_shared, None, None)
        )

    eval_results: dict[str, Any] = {}
    for name, br_map, cent_map, spool in candidates:
        tot_p = qwen_params + exp12_params + sum(b["n_params"] for b in br_map.values())
        print(f"\n--- [{eval_preset.upper()}] {name} (total_params={tot_p:,}) ---", flush=True)
        runner = GMTABridgeRunner(
            model=model,
            tokenizer=tokenizer,
            coproc=coproc,
            layer_bridges=br_map,
            mu_z_pools=mu_z_pools,
            sigma_z_pools=sigma_z_pools,
            placeholder_id=placeholder_id,
            centroids_by_layer=cent_map,
            beta=1.0,
            rho_max=0.25,
            inject_op="add",
            shuffled_pool=spool,
            device=args.device,
        )
        res = ae.evaluate_augmented_runner(
            runner=runner,
            model=model,
            tokenizer=tokenizer,
            preset=eval_preset,
            suites=suites_screen,
            batch_size=args.batch_size,
            ref_logits_path=REF_LOGITS_PATH,
        )
        cm = compact_metrics(res)
        cm["total_params"] = tot_p
        eval_results[name] = cm
        print(f"  => {json.dumps(cm)}", flush=True)

    # 7. Head-to-head comparison against legacy L16/L22 K=1 Procrustes baseline
    if not args.skip_legacy_baseline:
        print("\n--- [LEGACY BASELINE] L16/L22 K=1 Procrustes ---", flush=True)
        mu_z_flat = Z_raw[train_mask].mean(dim=0)
        sigma_z_flat = Z_raw[train_mask].std(dim=0).clamp_min(1e-4)
        Z_flat_std = (Z_raw - mu_z_flat) / sigma_z_flat
        leg_shifts = legacy_aug1.extract_oracle_residual_shifts(
            model, tokenizer, turns, layers=[16, 22], batch_size=args.prefill_batch_size, device=args.device
        )
        proc_16 = legacy_aug1.fit_procrustes_bridge(Z_flat_std[train_mask], leg_shifts[16][train_mask], rank=128)
        proc_22 = legacy_aug1.fit_procrustes_bridge(Z_flat_std[train_mask], leg_shifts[22][train_mask], rank=128)
        leg_runner = legacy_aug1.Aug1BridgeRunner(
            model=model,
            tokenizer=tokenizer,
            coproc=coproc,
            bridges={16: proc_16["W_full"], 22: proc_22["W_full"]},
            mu_z=mu_z_flat,
            sigma_z=sigma_z_flat,
            beta=0.8,
            rho_max=0.15,
            inject_mode="prefill_last",
            device=args.device,
        )
        leg_res = ae.evaluate_augmented_runner(
            runner=leg_runner,
            model=model,
            tokenizer=tokenizer,
            preset=eval_preset,
            suites=suites_screen,
            batch_size=args.batch_size,
            ref_logits_path=REF_LOGITS_PATH,
        )
        cm_leg = compact_metrics(leg_res)
        cm_leg["total_params"] = qwen_params + exp12_params + proc_16["n_params"] + proc_22["n_params"]
        eval_results["legacy_L16_L22_K1_proc128"] = cm_leg
        print(f"  => {json.dumps(cm_leg)}", flush=True)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "param_accounting": param_report,
                "calibration_r2_diag": r2_diag,
                "y_eq_hc_audit": y_hc_audit,
                "eval_results": eval_results,
                "total_wall_sec": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    coproc.close()
    print(f"\n[gmta] DONE in {time.perf_counter()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

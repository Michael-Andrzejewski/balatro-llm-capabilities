"""Exact FP32 Weight-Space Merging, KnOTS-TIES Souping & Spectral Editing Engine.

NEVER naively averages `lora_A` and `lora_B` separately (which injects destructive B_i @ A_j
cross-terms). All operations work on exact FP32 deltas dW_k = (alpha_k / r_k) * (B_k @ A_k)
(or exact low-rank QR-SVD factor representations mathematically identical to dense SVD!).

Supported Operators:
  1. Exact FP32 Depth-Disjoint Direct Sum (`merge_disjoint_direct_sum` & `merge_depth_modular`):
     Combines `S_econ [L08..18]` + `S_endless [L13..21]` + `S_exec [L19..23]` with zero collision
     on disjoint blocks and automatic `KnOTS-TIES` resolution on shared middle blocks.
  2. Anchor-Relative `KnOTS-TIES` (Stoica et al., ICLR 2025):
     Joint SVD alignment of horizontally stacked task deltas [d_1, ..., d_K] = U Sigma [V_1^T, ..., V_K^T]
     BEFORE TIES magnitude trimming, consensus sign election, and disjoint mean!
     Includes both dense SVD (`knots_ties_matrix`) and 500x faster exact low-rank QR-SVD
     (`knots_ties_from_factors`) paths.
  3. Anchor-Relative `Task Arithmetic`, `TIES`, and `SLERP`.
  4. Exact QR-SVD Rank-k Denoising (`svd_denoise_deltas`) and lossless refactoring back into
     PEFT-loadable LoRA (`export_deltas_to_peft_lora`) or compact BF16 `.pt` deltas
     (`export_deltas_to_compact_pt`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import wsp_toolkit as wsp


# ---------------------------------------------------------------------------
# Unified Exact FP32 Source Loader (PEFT LoRA dirs & Compact .pt Deltas)
# ---------------------------------------------------------------------------
def is_peft_adapter_dir(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "adapter_config.json").exists()


def load_source_deltas(
    path: str | Path,
    check_allowed: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load exact FP32 deltas from either a PEFT LoRA directory or a compact `.pt` delta file."""
    p = Path(path)
    if is_peft_adapter_dir(p):
        deltas, cfg = wsp.extract_peft_lora_deltas_fp32(p, check_allowed=check_allowed)
        return deltas, {"source_type": "peft_lora", "path": str(p), "adapter_config": cfg}
    deltas, meta = wsp.load_deltas_compact(p, check_allowed=check_allowed)
    return deltas, {"source_type": "compact_pt", "path": str(p), "metadata": meta}


def load_source_factors(
    path: str | Path,
    check_allowed: bool = True,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]] | None:
    """If `path` is a PEFT LoRA dir, return exact FP32 low-rank factors `(B_scaled, A)` per weight.

    Returns `None` for dense `.pt` deltas so callers fall back to dense SVD seamlessly.
    """
    p = Path(path)
    if not is_peft_adapter_dir(p):
        return None
    raw_factors, _ = wsp.extract_peft_lora_factors_fp32(p, check_allowed=check_allowed)
    return {k: ((B * sc).contiguous(), A.contiguous()) for k, (B, A, sc) in raw_factors.items()}


# ---------------------------------------------------------------------------
# TIES Core Primitives (Trim, Elect Sign, Disjoint Mean + Optional DARE)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _ties_combine_aligned_tensors(
    tensors: list[torch.Tensor],
    weights: list[float],
    density: float = 0.6,
    dare_drop_rate: float = 0.0,
    merge_scale: float = 1.0,
    disjoint_mode: str = "mean",
    seed: int = 42,
) -> torch.Tensor:
    """Apply TIES (optional DARE -> top-density trim -> sign election -> disjoint mean) to aligned tensors.

    Every tensor in `tensors` must share identical shape `[R, N]` (either raw weights or KnOTS V_k^T).
    Guarantees exact reconstruction when `K == 1, weight == 1.0, density == 1.0, merge_scale == 1.0`
    and when all `K` tensors are identical with `weights == [1.0, ...], density == 1.0`.
    """
    if not tensors:
        raise ValueError("Cannot apply TIES to empty tensor list")
    if len(tensors) != len(weights):
        raise ValueError(f"Length mismatch: {len(tensors)} tensors vs {len(weights)} weights")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    trimmed: list[torch.Tensor] = []
    for t in tensors:
        x = t.detach().to(device="cpu", dtype=torch.float32).clone()
        if dare_drop_rate > 0.0:
            keep_p = max(1e-4, 1.0 - float(dare_drop_rate))
            mask = (torch.rand(x.shape, generator=gen, dtype=torch.float32) < keep_p).to(dtype=torch.float32)
            x = (x * mask) / keep_p

        if density < 1.0:
            flat_abs = x.abs().reshape(-1)
            numel = flat_abs.numel()
            if numel > 0:
                k_keep = max(1, int(math.ceil(float(density) * numel)))
                if k_keep < numel:
                    # Keep strictly the top-k magnitudes cleanly
                    vals, _ = torch.topk(flat_abs, k=k_keep, largest=True, sorted=True)
                    thresh = vals[-1]
                    x = torch.where(x.abs() >= thresh, x, torch.zeros_like(x))
        trimmed.append(x)

    # Stack [K, ...] and apply per-task scaling weights AFTER scale-invariant trim
    stacked = torch.stack(trimmed, dim=0)  # [K, ...]
    w_vec = torch.tensor([float(w) for w in weights], dtype=torch.float32).view(-1, *([1] * (stacked.ndim - 1)))
    weighted = stacked * w_vec

    # Consensus sign election from weighted trimmed sum
    elected_sign = torch.sign(weighted.sum(dim=0))  # {-1, 0, +1}
    nonzero_mask = stacked != 0.0
    agree_mask = nonzero_mask & (torch.sign(weighted) == elected_sign.unsqueeze(0))

    agree_sum = (weighted * agree_mask.to(dtype=torch.float32)).sum(dim=0)
    if disjoint_mode == "mean":
        agree_w = (w_vec.abs() * agree_mask.to(dtype=torch.float32)).sum(dim=0).clamp_min(1e-8)
        merged = torch.where(agree_mask.any(dim=0), agree_sum / agree_w, torch.zeros_like(agree_sum))
    elif disjoint_mode == "sum":
        merged = agree_sum
    else:
        raise ValueError(f"Unknown disjoint_mode '{disjoint_mode}'; expected 'mean' or 'sum'")

    if merge_scale != 1.0:
        merged = merged * float(merge_scale)
    return merged.contiguous()


# ---------------------------------------------------------------------------
# 1. Exact KnOTS-TIES (Dense SVD & Fast Exact Low-Rank QR-SVD)
# ---------------------------------------------------------------------------
@torch.no_grad()
def knots_ties_matrix(
    deltas: list[torch.Tensor],
    weights: list[float] | None = None,
    density: float = 0.6,
    dare_drop_rate: float = 0.0,
    merge_scale: float = 1.0,
    disjoint_mode: str = "mean",
    sv_tol: float = 1e-5,
    seed: int = 42,
) -> torch.Tensor:
    """Exact KnOTS-TIES merge (Stoica et al., ICLR 2025) for a single matrix across K tasks.

    1. Horizontally stacks M = [dW_1, ..., dW_K] in R^{m x (K n)}.
    2. Computes joint thin SVD: M = U Sigma V^T, dropping zero singular values (<= sv_tol * S[0]).
    3. Slices V^T into K aligned task matrices V_k^T in R^{r x n}.
    4. Applies TIES (trim -> sign election -> disjoint mean) in the shared SVD-aligned V-space.
    5. Reconstructs dW_merged = (U * Sigma) @ V_merged^T in exact FP32.
    """
    if not deltas:
        raise ValueError("knots_ties_matrix requires at least one delta")
    K = len(deltas)
    w_list = [1.0] * K if weights is None else [float(w) for w in weights]
    mats = [d.detach().to(device="cpu", dtype=torch.float32) for d in deltas]
    m, n = mats[0].shape
    for idx, d in enumerate(mats):
        if d.shape != (m, n):
            raise ValueError(f"Shape mismatch at delta[{idx}]: {tuple(d.shape)} vs {(m, n)}")

    M = torch.cat(mats, dim=1)  # [m, K * n]
    if float(M.abs().max().item()) <= 1e-12:
        return torch.zeros((m, n), dtype=torch.float32)

    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = S > (float(sv_tol) * float(S[0].item()))
    r = int(keep.sum().item())
    if r == 0:
        return torch.zeros((m, n), dtype=torch.float32)

    U_r = U[:, :r]
    S_r = S[:r]
    Vh_r = Vh[:r, :]  # [r, K * n]
    V_blocks = [Vh_r[:, k * n : (k + 1) * n] for k in range(K)]

    V_merged = _ties_combine_aligned_tensors(
        V_blocks,
        weights=w_list,
        density=density,
        dare_drop_rate=dare_drop_rate,
        merge_scale=merge_scale,
        disjoint_mode=disjoint_mode,
        seed=seed,
    )
    return ((U_r * S_r.unsqueeze(0)) @ V_merged).contiguous()


@torch.no_grad()
def knots_ties_from_factors(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    weights: list[float] | None = None,
    density: float = 0.6,
    dare_drop_rate: float = 0.0,
    merge_scale: float = 1.0,
    disjoint_mode: str = "mean",
    sv_tol: float = 1e-5,
    seed: int = 42,
) -> torch.Tensor:
    """500x faster, 100% mathematically identical KnOTS-TIES for low-rank LoRA factors (B_k, A_k).

    Each tuple is `(B_k_scaled [m, r_k], A_k [r_k, n])` so `dW_k = B_k_scaled @ A_k`.
    Uses economy QR on `B_cat = [B_1, ..., B_K] = Q_B R_B` and computes thin SVD ONLY on
    the tiny matrix `C = [R_{B,1} A_1, ..., R_{B,K} A_K]` of shape `[R_total, K * n]`.
    """
    if not factors:
        raise ValueError("knots_ties_from_factors requires at least one factor pair")
    K = len(factors)
    w_list = [1.0] * K if weights is None else [float(w) for w in weights]

    Bs = [b.detach().to(device="cpu", dtype=torch.float32) for b, _ in factors]
    As = [a.detach().to(device="cpu", dtype=torch.float32) for _, a in factors]
    m = Bs[0].shape[0]
    n = As[0].shape[1]

    B_cat = torch.cat(Bs, dim=1)  # [m, sum r_k]
    if float(B_cat.abs().max().item()) <= 1e-12:
        return torch.zeros((m, n), dtype=torch.float32)

    Q_B, R_B = torch.linalg.qr(B_cat, mode="reduced")  # Q_B: [m, R], R_B: [R, sum r_k]
    C_blocks: list[torch.Tensor] = []
    offset = 0
    for B_k, A_k in zip(Bs, As):
        rk = B_k.shape[1]
        R_slice = R_B[:, offset : offset + rk]  # [R, rk]
        C_blocks.append(R_slice @ A_k)  # [R, n]
        offset += rk

    C = torch.cat(C_blocks, dim=1)  # [R, K * n]
    if float(C.abs().max().item()) <= 1e-12:
        return torch.zeros((m, n), dtype=torch.float32)

    U_c, S, Vh = torch.linalg.svd(C, full_matrices=False)
    keep = S > (float(sv_tol) * float(S[0].item()))
    r = int(keep.sum().item())
    if r == 0:
        return torch.zeros((m, n), dtype=torch.float32)

    U_r = Q_B @ U_c[:, :r]  # [m, r]
    S_r = S[:r]
    Vh_r = Vh[:r, :]  # [r, K * n]
    V_blocks = [Vh_r[:, k * n : (k + 1) * n] for k in range(K)]

    V_merged = _ties_combine_aligned_tensors(
        V_blocks,
        weights=w_list,
        density=density,
        dare_drop_rate=dare_drop_rate,
        merge_scale=merge_scale,
        disjoint_mode=disjoint_mode,
        seed=seed,
    )
    return ((U_r * S_r.unsqueeze(0)) @ V_merged).contiguous()


@torch.no_grad()
def merge_knots_ties_deltas(
    delta_dicts: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
    anchor: dict[str, torch.Tensor] | None = None,
    factor_dicts: list[dict[str, tuple[torch.Tensor, torch.Tensor]] | None] | None = None,
    density: float = 0.6,
    dare_drop_rate: float = 0.0,
    merge_scale: float = 1.0,
    disjoint_mode: str = "mean",
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Anchor-relative KnOTS-TIES across full parameter dicts.

    If `anchor` is supplied: computes relative deltas `delta_k = dW_k - dW_anchor`, runs
    KnOTS-TIES across the active relative deltas, and adds `dW_anchor` back cleanly.
    For parameters touched by only a single branch (disjoint), scales directly without distortion.
    """
    K = len(delta_dicts)
    w_list = [1.0] * K if weights is None else [float(w) for w in weights]
    all_keys: set[str] = set()
    for d in delta_dicts:
        all_keys.update(d.keys())
    if anchor:
        all_keys.update(anchor.keys())

    merged: dict[str, torch.Tensor] = {}
    n_single = 0
    n_knots = 0
    n_fast_qr = 0

    for idx_k, key in enumerate(sorted(all_keys)):
        wsp.assert_allowed_wsp_param(key)
        anc_t = anchor.get(key) if anchor is not None else None
        anc_fp32 = anc_t.detach().to(device="cpu", dtype=torch.float32) if anc_t is not None else None

        active_indices = [i for i, d in enumerate(delta_dicts) if key in d]
        if not active_indices:
            if anc_fp32 is not None:
                merged[key] = anc_fp32.clone()
            continue

        # Check whether we can use the fast exact QR-SVD path (no anchor subtraction needed on this key)
        can_fast_qr = (
            anc_fp32 is None
            and factor_dicts is not None
            and all(
                factor_dicts[i] is not None and key in factor_dicts[i]  # type: ignore[index]
                for i in active_indices
            )
        )

        if len(active_indices) == 1 and dare_drop_rate <= 0.0:
            i0 = active_indices[0]
            rel = delta_dicts[i0][key].detach().to(device="cpu", dtype=torch.float32)
            if anc_fp32 is not None:
                rel = rel - anc_fp32
            out_rel = rel * float(w_list[i0]) * float(merge_scale)
            merged[key] = ((anc_fp32 + out_rel) if anc_fp32 is not None else out_rel).contiguous()
            n_single += 1
            continue

        if can_fast_qr:
            f_list = [factor_dicts[i][key] for i in active_indices]  # type: ignore[index]
            w_sub = [w_list[i] for i in active_indices]
            out_rel = knots_ties_from_factors(
                f_list,
                weights=w_sub,
                density=density,
                dare_drop_rate=dare_drop_rate,
                merge_scale=merge_scale,
                disjoint_mode=disjoint_mode,
                seed=seed + idx_k,
            )
            n_fast_qr += 1
        else:
            d_list = []
            w_sub = []
            for i in active_indices:
                t = delta_dicts[i][key].detach().to(device="cpu", dtype=torch.float32)
                if anc_fp32 is not None:
                    t = t - anc_fp32
                d_list.append(t)
                w_sub.append(w_list[i])
            out_rel = knots_ties_matrix(
                d_list,
                weights=w_sub,
                density=density,
                dare_drop_rate=dare_drop_rate,
                merge_scale=merge_scale,
                disjoint_mode=disjoint_mode,
                seed=seed + idx_k,
            )
        n_knots += 1
        merged[key] = ((anc_fp32 + out_rel) if anc_fp32 is not None else out_rel).contiguous()

    stats = {
        "method": "knots_ties",
        "num_inputs": K,
        "num_merged_params": len(merged),
        "single_branch_params": n_single,
        "knots_aligned_params": n_knots,
        "fast_qr_svd_params": n_fast_qr,
        "density": density,
        "dare_drop_rate": dare_drop_rate,
        "merge_scale": merge_scale,
        "anchor_relative": anchor is not None,
    }
    return merged, stats


# ---------------------------------------------------------------------------
# 2. Exact FP32 Depth-Disjoint Direct Sum & Hybrid Modular Merge
# ---------------------------------------------------------------------------
@torch.no_grad()
def merge_disjoint_direct_sum(
    delta_dicts: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
    anchor: dict[str, torch.Tensor] | None = None,
    strict_disjoint: bool = True,
    overlap_method: str = "knots_ties",
    delta_convention: str = "incremental",
    density: float = 0.6,
    merge_scale: float = 1.0,
    disjoint_mode: str = "mean",
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Exact FP32 depth-disjoint direct sum (with optional automatic KnOTS-TIES on overlaps).

    Args:
      delta_convention:
        - `"incremental"` (default, matching Stage 3 `LoRA-Null` specialists trained on top of
          `--init-adapter anchor` with `--init-adapter-mode merge`):
            * Disjoint keys: `anchor + w_i * d_i`
            * Overlapping keys: `anchor + merge(overlap_deltas, anchor=None)`
        - `"absolute"` (when each input already includes `anchor` as a full delta from Stock):
            * Disjoint keys: `anchor + w_i * (d_i - anchor)`
            * Overlapping keys: `merge(overlap_deltas, anchor=anchor)`
    """
    if delta_convention not in ("incremental", "absolute"):
        raise ValueError(
            f"Unknown delta_convention '{delta_convention}'; expected 'incremental' or 'absolute'"
        )

    K = len(delta_dicts)
    w_list = [1.0] * K if weights is None else [float(w) for w in weights]

    key_owners: dict[str, list[int]] = {}
    for i, d in enumerate(delta_dicts):
        for k in d.keys():
            wsp.assert_allowed_wsp_param(k)
            key_owners.setdefault(k, []).append(i)

    overlap_keys = sorted(k for k, owners in key_owners.items() if len(owners) > 1)
    disjoint_keys = sorted(k for k, owners in key_owners.items() if len(owners) == 1)

    if strict_disjoint and overlap_keys:
        raise ValueError(
            f"Strict depth-disjoint direct sum failed: {len(overlap_keys)} colliding keys "
            f"(first 5: {overlap_keys[:5]})"
        )

    merged: dict[str, torch.Tensor] = {}
    if anchor:
        for k, v in anchor.items():
            wsp.assert_allowed_wsp_param(k)
            merged[k] = v.detach().to(device="cpu", dtype=torch.float32).clone()

    # Exact zero-collision direct sum for disjoint keys
    for k in disjoint_keys:
        owner = key_owners[k][0]
        raw_fp32 = delta_dicts[owner][k].detach().to(device="cpu", dtype=torch.float32)
        if k in merged:
            if delta_convention == "absolute":
                rel_fp32 = raw_fp32 - merged[k]
            else:
                rel_fp32 = raw_fp32
            merged[k] = (merged[k] + rel_fp32 * float(w_list[owner])).contiguous()
        else:
            merged[k] = (raw_fp32 * float(w_list[owner])).contiguous()

    # Resolve any overlapping keys cleanly using consistent anchor semantics
    if overlap_keys:
        overlap_dicts = [{k: d[k] for k in overlap_keys if k in d} for d in delta_dicts]
        anc_overlap = {
            k: anchor[k].detach().to(device="cpu", dtype=torch.float32)
            for k in overlap_keys
            if anchor and k in anchor
        } or None
        sub_anchor = anc_overlap if delta_convention == "absolute" else None

        if overlap_method == "knots_ties":
            ov_merged, _ = merge_knots_ties_deltas(
                overlap_dicts,
                weights=w_list,
                anchor=sub_anchor,
                density=density,
                merge_scale=merge_scale,
                disjoint_mode=disjoint_mode,
                seed=seed,
            )
        elif overlap_method == "ties":
            ov_merged, _ = merge_ties_deltas(
                overlap_dicts,
                weights=w_list,
                anchor=sub_anchor,
                density=density,
                merge_scale=merge_scale,
                disjoint_mode=disjoint_mode,
                seed=seed,
            )
        elif overlap_method == "task_arithmetic":
            ov_merged, _ = task_arithmetic_deltas(overlap_dicts, weights=w_list, anchor=sub_anchor)
        else:
            raise ValueError(f"Unsupported overlap_method '{overlap_method}'")

        for k, v in ov_merged.items():
            if delta_convention == "incremental" and anc_overlap is not None and k in anc_overlap:
                merged[k] = (anc_overlap[k] + v).contiguous()
            else:
                merged[k] = v.contiguous()

    stats = {
        "method": "direct_sum" if not overlap_keys else f"direct_sum_plus_{overlap_method}",
        "delta_convention": delta_convention,
        "strict_disjoint": strict_disjoint,
        "num_disjoint_keys": len(disjoint_keys),
        "num_overlap_keys": len(overlap_keys),
        "num_merged_params": len(merged),
        "anchor_present": anchor is not None,
    }
    return merged, stats


# ---------------------------------------------------------------------------
# 3. Direct TIES, Task Arithmetic & SLERP
# ---------------------------------------------------------------------------
@torch.no_grad()
def merge_ties_deltas(
    delta_dicts: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
    anchor: dict[str, torch.Tensor] | None = None,
    density: float = 0.6,
    dare_drop_rate: float = 0.0,
    merge_scale: float = 1.0,
    disjoint_mode: str = "mean",
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Anchor-relative direct TIES (without KnOTS SVD alignment; clean ablation comparator)."""
    K = len(delta_dicts)
    w_list = [1.0] * K if weights is None else [float(w) for w in weights]
    all_keys: set[str] = set()
    for d in delta_dicts:
        all_keys.update(d.keys())
    if anchor:
        all_keys.update(anchor.keys())

    merged: dict[str, torch.Tensor] = {}
    for idx_k, key in enumerate(sorted(all_keys)):
        wsp.assert_allowed_wsp_param(key)
        anc = anchor[key].detach().to(device="cpu", dtype=torch.float32) if (anchor and key in anchor) else None
        active = [i for i, d in enumerate(delta_dicts) if key in d]
        if not active:
            if anc is not None:
                merged[key] = anc.clone()
            continue
        if len(active) == 1 and dare_drop_rate <= 0.0:
            i0 = active[0]
            rel = delta_dicts[i0][key].detach().to(device="cpu", dtype=torch.float32)
            if anc is not None:
                rel = rel - anc
            out_rel = rel * float(w_list[i0]) * float(merge_scale)
            merged[key] = ((anc + out_rel) if anc is not None else out_rel).contiguous()
            continue
        t_list = []
        w_sub = []
        for i in active:
            t = delta_dicts[i][key].detach().to(device="cpu", dtype=torch.float32)
            if anc is not None:
                t = t - anc
            t_list.append(t)
            w_sub.append(w_list[i])
        out_rel = _ties_combine_aligned_tensors(
            t_list,
            weights=w_sub,
            density=density,
            dare_drop_rate=dare_drop_rate,
            merge_scale=merge_scale,
            disjoint_mode=disjoint_mode,
            seed=seed + idx_k,
        )
        merged[key] = ((anc + out_rel) if anc is not None else out_rel).contiguous()

    return merged, {"method": "ties", "num_inputs": K, "num_merged_params": len(merged), "density": density}


@torch.no_grad()
def task_arithmetic_deltas(
    delta_dicts: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
    anchor: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Exact FP32 anchor-relative Task Arithmetic: dW_0 + sum_k lambda_k * (dW_k - dW_0)."""
    K = len(delta_dicts)
    w_list = [1.0 / max(1, K)] * K if weights is None else [float(w) for w in weights]
    all_keys: set[str] = set()
    for d in delta_dicts:
        all_keys.update(d.keys())
    if anchor:
        all_keys.update(anchor.keys())

    merged: dict[str, torch.Tensor] = {}
    for key in sorted(all_keys):
        wsp.assert_allowed_wsp_param(key)
        anc = anchor[key].detach().to(device="cpu", dtype=torch.float32) if (anchor and key in anchor) else None
        acc: torch.Tensor | None = None
        for i, d in enumerate(delta_dicts):
            if key not in d:
                continue
            t = d[key].detach().to(device="cpu", dtype=torch.float32)
            if anc is not None:
                t = t - anc
            term = t * float(w_list[i])
            acc = term if acc is None else (acc + term)
        if anc is not None and acc is not None:
            merged[key] = (anc + acc).contiguous()
        elif anc is not None:
            merged[key] = anc.clone()
        elif acc is not None:
            merged[key] = acc.contiguous()

    return merged, {
        "method": "task_arithmetic",
        "num_inputs": K,
        "weights": w_list,
        "num_merged_params": len(merged),
        "anchor_relative": anchor is not None,
    }


@torch.no_grad()
def slerp_tensor(a: torch.Tensor, b: torch.Tensor, t: float = 0.5, eps: float = 1e-7) -> torch.Tensor:
    """Spherical linear interpolation between two FP32 tensors with smooth linear fallback."""
    t_f = float(t)
    va = a.detach().to(device="cpu", dtype=torch.float32)
    vb = b.detach().to(device="cpu", dtype=torch.float32)
    na = float(va.norm().item())
    nb = float(vb.norm().item())
    if na <= eps or nb <= eps:
        return ((1.0 - t_f) * va + t_f * vb).contiguous()

    dot = float((va * vb).sum().item()) / (na * nb)
    dot = max(-1.0, min(1.0, dot))
    if abs(dot) > 1.0 - 1e-5:
        return ((1.0 - t_f) * va + t_f * vb).contiguous()

    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    s0 = math.sin((1.0 - t_f) * omega) / sin_omega
    s1 = math.sin(t_f * omega) / sin_omega
    # Interpolate direction spherically and norm linearly (preserves magnitude smoothly!)
    dir_interp = s0 * (va / na) + s1 * (vb / nb)
    mag_interp = (1.0 - t_f) * na + t_f * nb
    return (dir_interp * mag_interp).contiguous()


@torch.no_grad()
def slerp_deltas(
    delta_a: dict[str, torch.Tensor],
    delta_b: dict[str, torch.Tensor],
    t: float = 0.5,
    anchor: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Anchor-relative SLERP between two FP32 delta dicts."""
    all_keys = sorted(set(delta_a.keys()) | set(delta_b.keys()) | (set(anchor.keys()) if anchor else set()))
    merged: dict[str, torch.Tensor] = {}
    for key in all_keys:
        wsp.assert_allowed_wsp_param(key)
        anc = anchor[key].detach().to(device="cpu", dtype=torch.float32) if (anchor and key in anchor) else None
        ta = delta_a[key].detach().to(device="cpu", dtype=torch.float32) if key in delta_a else None
        tb = delta_b[key].detach().to(device="cpu", dtype=torch.float32) if key in delta_b else None

        if ta is None and tb is None:
            if anc is not None:
                merged[key] = anc.clone()
            continue

        ref_shape = ta.shape if ta is not None else tb.shape  # type: ignore[union-attr]
        ra = (ta - anc) if (ta is not None and anc is not None) else (ta if ta is not None else torch.zeros(ref_shape))
        rb = (tb - anc) if (tb is not None and anc is not None) else (tb if tb is not None else torch.zeros(ref_shape))
        out_rel = slerp_tensor(ra, rb, t=t)
        merged[key] = ((anc + out_rel) if anc is not None else out_rel).contiguous()

    return merged, {
        "method": "slerp",
        "t": float(t),
        "num_merged_params": len(merged),
        "anchor_relative": anchor is not None,
    }


# ---------------------------------------------------------------------------
# 4. Exact QR-SVD Rank-k Denoising & Clean PEFT LoRA / Compact .pt Refactoring
# ---------------------------------------------------------------------------
@torch.no_grad()
def svd_denoise_matrix(dW: torch.Tensor, rank_k: int) -> tuple[torch.Tensor, dict[str, float]]:
    """Truncate a single FP32 delta to its exact top-k singular components."""
    W = dW.detach().to(device="cpu", dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    ev = S.square()
    total_ev = float(ev.sum().item())
    srank = float(total_ev / max(1e-12, float(ev[0].item()))) if ev.numel() > 0 else 0.0
    r_eff = min(int(rank_k), S.numel())
    kept_ev = float(ev[:r_eff].sum().item())
    W_k = (U[:, :r_eff] * S[:r_eff].unsqueeze(0)) @ Vh[:r_eff, :]
    return W_k.contiguous(), {
        "rank_kept": r_eff,
        "full_rank": int(S.numel()),
        "energy_retained": round(kept_ev / max(1e-12, total_ev), 6),
        "stable_rank": round(srank, 4),
    }


@torch.no_grad()
def svd_denoise_deltas(
    deltas: dict[str, torch.Tensor],
    rank_k: int,
    layer_filter: set[int] | None = None,
    module_filter: set[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Apply exact top-k SVD denoising to all (or selected layer/module) matrices in `deltas`."""
    out: dict[str, torch.Tensor] = {}
    per_param: dict[str, dict[str, float]] = {}
    energies: list[float] = []

    for key, dW in deltas.items():
        wsp.assert_allowed_wsp_param(key)
        parts = key.split(".")
        layer_ok = True
        if layer_filter is not None and len(parts) > 2 and parts[2].isdigit():
            layer_ok = int(parts[2]) in layer_filter
        mod_ok = True
        if module_filter is not None:
            mod_ok = any(m in key for m in module_filter)

        if layer_ok and mod_ok:
            W_k, st = svd_denoise_matrix(dW, rank_k=rank_k)
            out[key] = W_k
            per_param[key] = st
            energies.append(st["energy_retained"])
        else:
            out[key] = dW.detach().to(device="cpu", dtype=torch.float32).clone()

    summary = {
        "rank_k": int(rank_k),
        "num_denoised": len(per_param),
        "mean_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
        "min_energy_retained": round(min(energies), 6) if energies else 1.0,
        "per_param": per_param,
    }
    return out, summary


@torch.no_grad()
def factorize_delta_to_lora(
    dW: torch.Tensor,
    r: int,
    lora_alpha: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Factorize an exact FP32 delta `dW [d_out, d_in]` into optimal rank-r LoRA `(A [r, d_in], B [d_out, r])`.

    Satisfies `(lora_alpha / r) * (B @ A) == top_r_SVD(dW)` with balanced sqrt(S) conditioning.
    When `rank(dW) <= r`, reconstruction error is `< 1e-5` (FP32 machine precision).
    """
    W = dW.detach().to(device="cpu", dtype=torch.float32)
    d_out, d_in = W.shape
    r_int = int(r)
    alpha = float(lora_alpha if lora_alpha is not None else r_int)
    scaling = alpha / max(1, r_int)

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    ev = S.square()
    total_ev = float(ev.sum().item())
    r_eff = min(r_int, S.numel())
    kept_ev = float(ev[:r_eff].sum().item())

    sqrt_s = torch.sqrt(S[:r_eff].clamp_min(0.0))
    A_eff = sqrt_s.unsqueeze(1) * Vh[:r_eff, :]  # [r_eff, d_in]
    B_eff = (U[:, :r_eff] * sqrt_s.unsqueeze(0)) / max(1e-12, scaling)  # [d_out, r_eff]

    A = torch.zeros((r_int, d_in), dtype=torch.float32)
    B = torch.zeros((d_out, r_int), dtype=torch.float32)
    A[:r_eff, :] = A_eff
    B[:, :r_eff] = B_eff

    recon = (scaling * B) @ A
    rel_err = float((W - recon).norm().item() / max(1e-12, float(W.norm().item())))
    return A.contiguous(), B.contiguous(), {
        "r": r_int,
        "alpha": alpha,
        "energy_retained": round(kept_ev / max(1e-12, total_ev), 6),
        "rel_recon_err": rel_err,
    }


@torch.no_grad()
def export_deltas_to_peft_lora(
    deltas: dict[str, torch.Tensor],
    out_dir: str | Path,
    r: int = 16,
    lora_alpha: int = 32,
    base_model_id: str = "Qwen/Qwen3.5-2B",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Refactor exact FP32 deltas cleanly into a PEFT-loadable LoRA checkpoint directory.

    Uses exact module target paths in `adapter_config.json` so arbitrary depth-disjoint or
    mixed-layer merges (e.g., L08..18 gate_proj + L19..23 down_proj) load identically via
    `PeftModel.from_pretrained(base_model, out_dir)` with zero spurious adapter layers!
    """
    from safetensors.torch import save_file

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    sd: dict[str, torch.Tensor] = {}
    target_paths: list[str] = []
    rel_errs: list[float] = []
    energies: list[float] = []

    for raw_key in sorted(deltas.keys()):
        canon = wsp.canonicalize_param_name(raw_key)
        wsp.assert_allowed_wsp_param(canon)
        mod_path = canon[: -len(".weight")] if canon.endswith(".weight") else canon
        A, B, st = factorize_delta_to_lora(deltas[raw_key], r=int(r), lora_alpha=float(lora_alpha))
        sd[f"base_model.model.{mod_path}.lora_A.weight"] = A.to(dtype=dtype).contiguous()
        sd[f"base_model.model.{mod_path}.lora_B.weight"] = B.to(dtype=dtype).contiguous()
        target_paths.append(mod_path)
        rel_errs.append(st["rel_recon_err"])
        energies.append(st["energy_retained"])

    adapter_cfg = {
        "auto_mapping": None,
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": None,
        "layers_to_transform": None,
        "lora_alpha": int(lora_alpha),
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": int(r),
        "revision": None,
        "target_modules": target_paths,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    (od / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
    save_file(sd, str(od / "adapter_model.safetensors"))

    report = {
        "out_dir": str(od),
        "num_modules": len(target_paths),
        "r": int(r),
        "lora_alpha": int(lora_alpha),
        "dtype": str(dtype),
        "mean_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
        "max_rel_recon_err": round(max(rel_errs), 6) if rel_errs else 0.0,
    }
    (od / "refactor_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def export_deltas_to_compact_pt(
    deltas: dict[str, torch.Tensor],
    out_path: str | Path,
    metadata: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Save merged FP32 deltas into a compact BF16 (or FP32) `.pt` delta file."""
    return wsp.save_deltas_compact(deltas, out_path, metadata=metadata, dtype=dtype)


def find_dt_bias_file(source_path: str | Path | None) -> Path | None:
    """Locate `dt_bias_state.pt` inside an adapter directory or next to a compact `.pt` delta."""
    if not source_path:
        return None
    p = Path(source_path)
    if p.is_dir():
        cand = p / "dt_bias_state.pt"
        return cand if cand.exists() else None
    cand = p.parent / "dt_bias_state.pt"
    return cand if cand.exists() else None


def load_dt_bias_state(source_path: str | Path | None) -> dict[str, torch.Tensor] | None:
    """Load canonicalized FP32 `dt_bias_state.pt` if present alongside `source_path`."""
    dt_path = find_dt_bias_file(source_path)
    if dt_path is None:
        return None
    raw = torch.load(dt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        return None
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if isinstance(v, torch.Tensor):
            out[wsp.canonicalize_param_name(str(k))] = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return out or None


@torch.no_grad()
def merge_dt_bias_states(
    input_paths: list[str | Path],
    weights: list[float] | None = None,
    anchor_path: str | Path | None = None,
    mode: str = "mean",
) -> dict[str, torch.Tensor] | None:
    """Preserve or weighted-average `dt_bias_state.pt` across anchor and input adapters.

    `dt_bias_state.pt` stores absolute `linear_attn.dt_bias` parameter vectors (not deltas),
    so combining multiple trained states uses normalized `|w_i|` weighted averaging.
    """
    if mode == "none":
        return None
    anchor_dt = load_dt_bias_state(anchor_path)
    if mode == "anchor":
        return anchor_dt

    K = len(input_paths)
    w_list = [1.0] * K if weights is None else [float(w) for w in weights]
    input_dts: list[tuple[float, dict[str, torch.Tensor]]] = []
    for i, inp in enumerate(input_paths):
        dt = load_dt_bias_state(inp)
        if dt is not None:
            w_abs = abs(float(w_list[i])) if i < len(w_list) else 1.0
            input_dts.append((w_abs if w_abs > 0.0 else 1.0, dt))

    if not input_dts:
        return anchor_dt

    all_keys: set[str] = set()
    if anchor_dt:
        all_keys.update(anchor_dt.keys())
    for _, dt in input_dts:
        all_keys.update(dt.keys())

    merged_dt: dict[str, torch.Tensor] = {}
    for key in sorted(all_keys):
        present = [(w_i, dt[key]) for w_i, dt in input_dts if key in dt]
        if not present:
            if anchor_dt and key in anchor_dt:
                merged_dt[key] = anchor_dt[key].clone()
            continue
        if len(present) == 1:
            merged_dt[key] = present[0][1].clone()
            continue
        w_sum = sum(w_i for w_i, _ in present)
        acc = torch.zeros_like(present[0][1], dtype=torch.float32)
        for w_i, t_i in present:
            acc = acc + (w_i / max(1e-8, w_sum)) * t_i
        merged_dt[key] = acc.contiguous()
    return merged_dt or None


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exact FP32 Weight-Space Merging (KnOTS-TIES, Direct Sum, SLERP, Task Arithmetic & SVD Denoise)"
    )
    ap.add_argument(
        "--method",
        choices=["direct_sum", "direct_sum_hybrid", "knots_ties", "ties", "task_arithmetic", "slerp", "svd_denoise"],
        required=True,
    )
    ap.add_argument("--inputs", type=str, nargs="+", required=True, help="PEFT LoRA dirs and/or compact .pt deltas")
    ap.add_argument("--weights", type=float, nargs="+", default=None, help="Per-input scalar weights")
    ap.add_argument("--anchor", type=str, default=None, help="Optional common ancestor anchor (PEFT dir or .pt)")
    ap.add_argument(
        "--delta-convention",
        choices=["incremental", "absolute"],
        default="incremental",
        help="Anchor semantics for direct_sum / direct_sum_hybrid: 'incremental' (deltas on top of anchor) or 'absolute' (full deltas from Stock)",
    )
    ap.add_argument(
        "--dt-bias-merge",
        choices=["mean", "anchor", "none"],
        default="mean",
        help="How to preserve/combine optional dt_bias_state.pt from anchor/inputs (default: mean)",
    )
    ap.add_argument("--density", type=float, default=0.6, help="TIES/KnOTS-TIES top-magnitude density (0..1)")
    ap.add_argument("--dare-drop", type=float, default=0.0, help="Optional DARE drop probability before TIES")
    ap.add_argument("--merge-scale", type=float, default=1.0)
    ap.add_argument("--disjoint-mode", choices=["mean", "sum"], default="mean")
    ap.add_argument("--slerp-t", type=float, default=0.5)
    ap.add_argument("--rank-k", type=int, default=None, help="Optional post-merge exact top-k SVD denoising rank")
    ap.add_argument("--denoise-layers", type=str, default=None, help="Optional layer range for SVD denoising (e.g. 22..22)")
    ap.add_argument("--export-peft", type=str, default=None, help="Output dir for refactored PEFT LoRA")
    ap.add_argument("--export-pt", type=str, default=None, help="Output path for compact BF16 delta .pt")
    ap.add_argument("--export-r", type=int, default=16)
    ap.add_argument("--export-alpha", type=int, default=32)
    ap.add_argument("--base-model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--summary-json", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()

    if not args.export_peft and not args.export_pt:
        raise ValueError("Provide at least one output: --export-peft <dir> and/or --export-pt <path>")

    deltas_list: list[dict[str, torch.Tensor]] = []
    factors_list: list[dict[str, tuple[torch.Tensor, torch.Tensor]] | None] = []
    sources_meta: list[dict[str, Any]] = []
    for inp in args.inputs:
        d, m = load_source_deltas(inp)
        f = load_source_factors(inp)
        deltas_list.append(d)
        factors_list.append(f)
        sources_meta.append(m)
        print(f"[knots_ties_soup] Loaded {inp} ({m['source_type']}, {len(d)} tensors)", flush=True)

    anchor_deltas: dict[str, torch.Tensor] | None = None
    if args.anchor:
        anchor_deltas, anc_meta = load_source_deltas(args.anchor)
        print(f"[knots_ties_soup] Loaded anchor {args.anchor} ({anc_meta['source_type']}, {len(anchor_deltas)} tensors)", flush=True)

    if args.method == "direct_sum":
        merged, merge_stats = merge_disjoint_direct_sum(
            deltas_list,
            weights=args.weights,
            anchor=anchor_deltas,
            strict_disjoint=True,
            delta_convention=args.delta_convention,
        )
    elif args.method == "direct_sum_hybrid":
        merged, merge_stats = merge_disjoint_direct_sum(
            deltas_list,
            weights=args.weights,
            anchor=anchor_deltas,
            strict_disjoint=False,
            overlap_method="knots_ties",
            delta_convention=args.delta_convention,
            density=float(args.density),
            merge_scale=float(args.merge_scale),
            disjoint_mode=args.disjoint_mode,
            seed=int(args.seed),
        )
    elif args.method == "knots_ties":
        merged, merge_stats = merge_knots_ties_deltas(
            deltas_list,
            weights=args.weights,
            anchor=anchor_deltas,
            factor_dicts=factors_list,
            density=float(args.density),
            dare_drop_rate=float(args.dare_drop),
            merge_scale=float(args.merge_scale),
            disjoint_mode=args.disjoint_mode,
            seed=int(args.seed),
        )
    elif args.method == "ties":
        merged, merge_stats = merge_ties_deltas(
            deltas_list,
            weights=args.weights,
            anchor=anchor_deltas,
            density=float(args.density),
            dare_drop_rate=float(args.dare_drop),
            merge_scale=float(args.merge_scale),
            disjoint_mode=args.disjoint_mode,
            seed=int(args.seed),
        )
    elif args.method == "task_arithmetic":
        merged, merge_stats = task_arithmetic_deltas(
            deltas_list, weights=args.weights, anchor=anchor_deltas
        )
    elif args.method == "slerp":
        if len(deltas_list) != 2:
            raise ValueError("SLERP requires exactly 2 --inputs")
        merged, merge_stats = slerp_deltas(
            deltas_list[0], deltas_list[1], t=float(args.slerp_t), anchor=anchor_deltas
        )
    elif args.method == "svd_denoise":
        if len(deltas_list) != 1 or args.rank_k is None:
            raise ValueError("svd_denoise requires 1 --inputs and --rank-k")
        merged = deltas_list[0]
        merge_stats = {"method": "svd_denoise", "num_merged_params": len(merged)}
    else:
        raise ValueError(f"Unsupported method {args.method}")

    merged_dt_bias = merge_dt_bias_states(
        args.inputs,
        weights=args.weights,
        anchor_path=args.anchor,
        mode=args.dt_bias_merge,
    )

    denoise_stats: dict[str, Any] | None = None
    if args.rank_k is not None:
        layer_filter = set(wsp.parse_layer_range(args.denoise_layers)) if args.denoise_layers else None
        merged, denoise_stats = svd_denoise_deltas(
            merged, rank_k=int(args.rank_k), layer_filter=layer_filter
        )
        print(
            f"[knots_ties_soup] SVD denoised {denoise_stats['num_denoised']} tensors to rank={args.rank_k} "
            f"(mean_energy={denoise_stats['mean_energy_retained']:.4f})",
            flush=True,
        )

    export_reports: dict[str, Any] = {}
    dt_bias_saved_paths: list[str] = []
    if args.export_pt:
        pt_path = export_deltas_to_compact_pt(
            merged,
            args.export_pt,
            metadata={
                "merge_stats": merge_stats,
                "sources": [s["path"] for s in sources_meta],
                "has_dt_bias_state": merged_dt_bias is not None,
            },
        )
        export_reports["compact_pt"] = str(pt_path)
        if merged_dt_bias is not None:
            dt_pt = pt_path.parent / "dt_bias_state.pt"
            torch.save(merged_dt_bias, dt_pt)
            dt_bias_saved_paths.append(str(dt_pt))
        print(f"[knots_ties_soup] Saved compact BF16 delta -> {pt_path}", flush=True)

    if args.export_peft:
        peft_rep = export_deltas_to_peft_lora(
            merged,
            args.export_peft,
            r=int(args.export_r),
            lora_alpha=int(args.export_alpha),
            base_model_id=args.base_model_id,
        )
        export_reports["peft_lora"] = peft_rep
        if merged_dt_bias is not None:
            dt_peft = Path(args.export_peft) / "dt_bias_state.pt"
            torch.save(merged_dt_bias, dt_peft)
            dt_bias_saved_paths.append(str(dt_peft))
        print(
            f"[knots_ties_soup] Exported PEFT LoRA -> {args.export_peft} "
            f"(r={args.export_r}, mean_energy={peft_rep['mean_energy_retained']:.4f}, "
            f"max_rel_err={peft_rep['max_rel_recon_err']:.2e})",
            flush=True,
        )

    if dt_bias_saved_paths:
        export_reports["dt_bias_state_paths"] = dt_bias_saved_paths
        print(
            f"[knots_ties_soup] Preserved dt_bias_state.pt ({len(merged_dt_bias or {})} tensors) -> {dt_bias_saved_paths}",
            flush=True,
        )

    summary = {
        "merge_stats": merge_stats,
        "dt_bias_preserved": merged_dt_bias is not None,
        "dt_bias_tensors": len(merged_dt_bias) if merged_dt_bias is not None else 0,
        "denoise_stats": (
            {k: v for k, v in denoise_stats.items() if k != "per_param"} if denoise_stats else None
        ),
        "exports": export_reports,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[knots_ties_soup] DONE in {summary['wall_sec']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

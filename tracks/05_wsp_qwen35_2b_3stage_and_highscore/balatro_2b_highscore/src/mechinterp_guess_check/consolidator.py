"""Game-Agnostic Multi-Component Joint-OLS Weight-Space Consolidator (0-SGD).

Implements the unified closed-form WSP recipe distilled from empirical Qwen3.5-2B
experiments and 2024-2026 literature (AlphaEdit, BetaEdit, The Labyrinth and the Thread,
Compiling Activation Steering into Weights, ENCORE MPES, PRUNE):

  1. Stream-loads thin activations (`attn_o_in_dec`, `gdn_out_in_dec`, `mlp_act_dec`,
     plus capped `mlp_act_nondec`) so RAM stays tiny and CPU stays gentle.
  2. Prints a per-component cosine separability diagnostic (`o_proj` vs `GDN out_proj`
     vs `MLP down_proj`) against the closest hard negatives.
  3. Solves a SINGLE joint multi-output, multi-behavior closed-form OLS problem per
     parameter tensor inside the exact English null-space `P_eng = I - U_eng U_eng^T`:
        min_{dW P_eng = dW} sum_i w_i ||dW k_i - r_i||^2
                          + sum_j w_neg_j ||dW k_neg_j||^2
                          + (lam_nd / Q) sum_q ||dW k_nd_q||^2
                          + lam_ridge ||dW||_F^2
     Because `r_i` is a full residual-stream vector (e.g. `open - pass`, `voucher - pass`,
     `use - pass`, `buy - pass`), multiple distinct behaviors are mutually orthogonalized
     in one solve, eliminating constructive `-W_pass` interference across stacked leaves.
  4. Reports per-layer Frobenius norm, effective rank, top singular values, exact linear
     shifts on every positive, and exact linear bleed on every negative.
"""

from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

from src.mechinterp_guess_check.editor import NULLSPACE_CACHE_PATH, _load_eng_basis


DEFAULT_ATTN_LAYERS = (15, 19, 23)
DEFAULT_GDN_LAYERS = (18, 20, 21, 22)
DEFAULT_MLP_LAYERS = (18, 19, 20, 21, 22, 23)


class QwenUnembedHelper:
    """Loads exact Qwen3.5 `(1 + gamma)` RMSNorm + token unembedding rows on CPU."""

    def __init__(self, model_id: str = "Qwen/Qwen3.5-2B") -> None:
        idx_path = hf_hub_download(model_id, "model.safetensors.index.json", local_files_only=True)
        wm = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
        self.epath = hf_hub_download(model_id, wm["model.language_model.embed_tokens.weight"], local_files_only=True)
        self.npath = hf_hub_download(model_id, wm["model.language_model.norm.weight"], local_files_only=True)
        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        with safe_open(self.npath, framework="pt", device="cpu") as f:
            self.gamma = f.get_tensor("model.language_model.norm.weight").float()
        self._row_cache: dict[str, torch.Tensor] = {}

    def token_vec(self, token_str: str) -> torch.Tensor:
        if token_str not in self._row_cache:
            ids = self.tok.encode(token_str, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Token {token_str!r} does not map to a single ID: {ids}")
            with safe_open(self.epath, framework="pt", device="cpu") as f:
                sl = f.get_slice("model.language_model.embed_tokens.weight")
                self._row_cache[token_str] = sl[ids[0], :].float().clone()
        return self._row_cache[token_str]

    def u_pair(self, rms_final: float, pos_tok: str, neg_tok: str) -> torch.Tensor:
        return ((1.0 + self.gamma) * (self.token_vec(pos_tok) - self.token_vec(neg_tok))) / float(rms_final)

    def v_push_per_logit(
        self,
        rms_final: float,
        target_tok: str,
        foil_weights: dict[str, float],
        primary_foil: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(v_per_logit, u_primary)` where `dot(v_per_logit, u_primary) == +1.0`."""
        wt = self.token_vec(target_tok)
        p_foil = primary_foil or max(foil_weights.items(), key=lambda kv: kv[1])[0]
        u_primary = ((1.0 + self.gamma) * (wt - self.token_vec(p_foil))) / float(rms_final)
        u_mix = torch.zeros_like(u_primary)
        for ftok, fw in foil_weights.items():
            u_mix = u_mix + float(fw) * ((1.0 + self.gamma) * (wt - self.token_vec(ftok))) / float(rms_final)
        denom = float(torch.dot(u_mix, u_primary).item())
        if denom <= 1e-12:
            raise ValueError(f"Degenerate push direction for {target_tok} vs {foil_weights}")
        return (u_mix / denom).contiguous(), u_primary.contiguous()


@dataclass
class ThinSnap:
    name: str
    path: str
    rms_final: float
    final_margin: float
    target_str: str
    foil_str: str
    u_exact: torch.Tensor
    mlp: dict[int, torch.Tensor]
    attn: dict[int, torch.Tensor]
    gdn: dict[int, torch.Tensor]
    nd: dict[int, torch.Tensor] = field(default_factory=dict)


def load_thin_snap(
    path: str,
    *,
    name: str | None = None,
    mlp_layers: tuple[int, ...] = DEFAULT_MLP_LAYERS,
    attn_layers: tuple[int, ...] = DEFAULT_ATTN_LAYERS,
    gdn_layers: tuple[int, ...] = DEFAULT_GDN_LAYERS,
    keep_nondec: bool = False,
    nondec_cap: int = 32,
) -> ThinSnap:
    """Stream-load only the compact decision/nondec vectors from a microscope `.pt` snapshot."""
    sn = torch.load(path, map_location="cpu", weights_only=False)
    ao = sn.get("attn_o_in_dec") or {}
    go = sn.get("gdn_out_in_dec") or {}
    nd_out: dict[int, torch.Tensor] = {}
    if keep_nondec:
        mnd = sn.get("mlp_act_nondec") or {}
        for li in mlp_layers:
            if li in mnd and mnd[li].shape[0] > 0:
                X = mnd[li].float()
                if X.shape[0] > nondec_cap:
                    idx = torch.linspace(0, X.shape[0] - 1, nondec_cap).long()
                    X = X[idx]
                nd_out[li] = X.clone()
    thin = ThinSnap(
        name=name or os.path.basename(path),
        path=path,
        rms_final=float(sn["rms_final"]),
        final_margin=float(sn.get("final_margin", 0.0)),
        target_str=str(sn.get("target_str", "")),
        foil_str=str(sn.get("foil_str", "")),
        u_exact=sn["u_exact"].float().clone(),
        mlp={li: sn["mlp_act_dec"][li].float().clone() for li in mlp_layers},
        attn={li: ao[li].float().clone() for li in attn_layers if li in ao},
        gdn={li: go[li].float().clone() for li in gdn_layers if li in go},
        nd=nd_out,
    )
    del sn
    return thin


def get_comp_vec(th: ThinSnap, kind: str, li: int) -> torch.Tensor | None:
    if kind == "attn":
        return th.attn.get(li)
    if kind == "gdn":
        return th.gdn.get(li)
    return th.mlp.get(li)


def eval_deltas_on_thin(deltas: dict[str, torch.Tensor], th: ThinSnap, u: torch.Tensor | None = None) -> float:
    u_vec = th.u_exact if u is None else u.float()
    tot = 0.0
    for k, w in deltas.items():
        li = int(k.split(".")[2])
        if "mlp.down_proj" in k and li in th.mlp:
            tot += float(torch.dot(w.float() @ th.mlp[li], u_vec))
        elif "self_attn.o_proj" in k and li in th.attn:
            tot += float(torch.dot(w.float() @ th.attn[li], u_vec))
        elif "linear_attn.out_proj" in k and li in th.gdn:
            tot += float(torch.dot(w.float() @ th.gdn[li], u_vec))
    return tot


def cosine_separability_report(
    pos_snaps: list[ThinSnap],
    neg_snaps: list[ThinSnap],
    components: list[tuple[str, int]],
) -> list[dict[str, Any]]:
    """Measure pos-pos cohesion vs worst-case (max) pos-neg cosine on each candidate component."""
    rows: list[dict[str, Any]] = []
    for kind, li in components:
        pvecs = [get_comp_vec(s, kind, li) for s in pos_snaps]
        if any(v is None for v in pvecs):
            continue
        p_norm = [v / (v.norm() + 1e-8) for v in pvecs]  # type: ignore[union-attr]
        if len(p_norm) >= 2:
            pp = [
                float(torch.dot(p_norm[i], p_norm[j]))
                for i in range(len(p_norm))
                for j in range(i + 1, len(p_norm))
            ]
            min_pp = min(pp)
            mean_pp = sum(pp) / len(pp)
        else:
            min_pp = 1.0
            mean_pp = 1.0

        max_pn = -1.0
        worst_neg = ""
        for ns in neg_snaps:
            nv = get_comp_vec(ns, kind, li)
            if nv is None:
                continue
            nv_n = nv / (nv.norm() + 1e-8)
            for pv in p_norm:
                c = float(torch.dot(pv, nv_n))
                if c > max_pn:
                    max_pn = c
                    worst_neg = ns.name
        rows.append(
            {
                "kind": kind,
                "layer": li,
                "mean_pp": round(mean_pp, 3),
                "min_pp": round(min_pp, 3),
                "max_pn": round(max_pn, 3),
                "gap": round(mean_pp - max_pn, 3),
                "worst_neg": worst_neg,
            }
        )
    return rows


@dataclass
class PosConstraint:
    snap: ThinSnap
    v_per_logit: torch.Tensor
    u_eval: torch.Tensor
    desired_shift: float
    weight: float = 1.0
    label: str = ""


@dataclass
class NegConstraint:
    snap: ThinSnap
    weight: float = 1.0
    u_eval: torch.Tensor | None = None
    label: str = ""


def solve_joint_multicomponent_wsp(
    *,
    pos_constraints: list[PosConstraint],
    neg_constraints: list[NegConstraint],
    layer_plan: list[tuple[str, int, str, float]],
    ns_cache: dict[str, Any] | None = None,
    lam_pos: float = 16.0,
    lam_neg: float = 600.0,
    lam_nondec: float = 16.0,
    lam_ridge: float = 1.0,
    tau_eng: float = 0.90,
    max_eng_frac: float = 0.50,
    auto_optimal_fracs: bool = False,
    max_layer_frac: float = 0.25,
    description: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Solve one joint multi-behavior, multi-output closed-form OLS delta per layer in `layer_plan`.

    Each entry in `layer_plan` is `(kind, layer_idx, param_name, fraction)` where
    `kind in ("attn", "gdn", "mlp")`.
    When `auto_optimal_fracs=True`, the input fractions are ignored and replaced by the exact
    Cauchy-Schwarz / Lagrange global minimum-Frobenius allocation `f_l* = (1 / c_l^2) / sum(1 / c_k^2)`
    (clamped at `max_layer_frac` and renormalized), where `c_l = ||dW_l(1)||_F` is each component's
    unit-shift Frobenius cost. Because each layer's OLS is linear in `fraction`, this requires
    ZERO extra matrix solves!
    """
    if not auto_optimal_fracs:
        frac_sum = sum(f for _, _, _, f in layer_plan)
        if abs(frac_sum - 1.0) > 1e-5:
            raise ValueError(f"layer_plan fractions must sum to 1.0, got {frac_sum}")

    if ns_cache is None:
        ns_cache = torch.load(NULLSPACE_CACHE_PATH, map_location="cpu", weights_only=False)

    unit_solutions: list[tuple[str, int, str, float, torch.Tensor, int, int, int]] = []

    for kind, li, pname, frac in layer_plan:
        U_eng = _load_eng_basis(ns_cache, pname, tau_energy=tau_eng, max_frac=max_eng_frac)

        def _pe(X: torch.Tensor) -> torch.Tensor:
            return X - (X @ U_eng) @ U_eng.T

        pos_k_list: list[torch.Tensor] = []
        pos_r_list: list[torch.Tensor] = []
        for pc in pos_constraints:
            kv = get_comp_vec(pc.snap, kind, li)
            if kv is None:
                continue
            sw = math.sqrt(lam_pos * float(pc.weight))
            pos_k_list.append(kv * sw)
            # Solve at unit fraction (1.0); scale after optimal allocation!
            pos_r_list.append((pc.v_per_logit * float(pc.desired_shift)) * sw)

        if not pos_k_list:
            continue

        K_pos = _pe(torch.stack(pos_k_list, dim=0))  # [M, d_in]
        R_pos = torch.stack(pos_r_list, dim=0)  # [M, d_out]
        d_out = int(R_pos.shape[1])

        rows_A = [K_pos]
        rows_B = [R_pos]

        # Weighted hard negative constraints
        neg_k_raw: list[torch.Tensor] = []
        neg_w_raw: list[float] = []
        for nc in neg_constraints:
            kv = get_comp_vec(nc.snap, kind, li)
            if kv is None:
                continue
            neg_k_raw.append(kv)
            neg_w_raw.append(float(nc.weight))
        if neg_k_raw:
            w_sum = sum(neg_w_raw)
            Kn = _pe(torch.stack(neg_k_raw, dim=0))
            w_sqrt = torch.tensor(
                [math.sqrt(lam_neg * w / w_sum) for w in neg_w_raw], dtype=torch.float32
            ).unsqueeze(1)
            rows_A.append(Kn * w_sqrt)
            rows_B.append(torch.zeros((len(neg_k_raw), d_out), dtype=torch.float32))

        # Dense non-decision token protection on MLP down_proj
        n_nd_rows = 0
        if kind == "mlp" and lam_nondec > 0.0:
            seen_paths: set[str] = set()
            nd_chunks: list[torch.Tensor] = []
            for pc in pos_constraints:
                if pc.snap.path not in seen_paths and li in pc.snap.nd:
                    seen_paths.add(pc.snap.path)
                    nd_chunks.append(pc.snap.nd[li])
            for nc in neg_constraints:
                if nc.snap.path not in seen_paths and li in nc.snap.nd:
                    seen_paths.add(nc.snap.path)
                    nd_chunks.append(nc.snap.nd[li])
            if nd_chunks:
                Knd = _pe(torch.cat(nd_chunks, dim=0))
                n_nd_rows = int(Knd.shape[0])
                rows_A.append(Knd * math.sqrt(lam_nondec / float(n_nd_rows)))
                rows_B.append(torch.zeros((n_nd_rows, d_out), dtype=torch.float32))

        A = torch.cat(rows_A, dim=0).to(torch.float64)  # [R, d_in]
        B = torch.cat(rows_B, dim=0).to(torch.float64)  # [R, d_out]
        R_tot = int(A.shape[0])
        G = A @ A.T + float(lam_ridge) * torch.eye(R_tot, dtype=torch.float64)
        alpha = torch.linalg.solve(G, B)  # [R, d_out]
        # Exact null-space hygiene in the small R_tot-row factor (since (alpha^T A) P = alpha^T (A P))
        A_clean = _pe(A.float()).to(torch.float64)
        dW_unit = (alpha.T @ A_clean).float().contiguous()  # [d_out, d_in]
        # Exact singular values of dW_unit via tiny rank-<=R_tot Gram/QR (50x faster than d_out x d_out eigvalsh!)
        if R_tot < min(d_out, int(A_clean.shape[1])):
            # dW_unit dW_unit^T has the same non-zero eigenvalues as (A_clean A_clean^T)^{1/2} (alpha alpha^T) (A_clean A_clean^T)^{1/2}
            # Even cleaner & exact: thin QR of A_clean^T -> R_A [R, R], thin QR of alpha -> R_B [R, R], svdvals(R_B @ R_A^T)
            R_A = torch.linalg.qr(A_clean.T, mode="r").R  # [R, R], A_clean.T = Q_A @ R_A
            R_B = torch.linalg.qr(alpha.T, mode="r").R  # [R, R], alpha.T = Q_B @ R_B
            unit_svs = torch.linalg.svdvals(R_B @ R_A.T).float()
        else:
            ev = torch.linalg.eigvalsh(dW_unit @ dW_unit.T).clamp(min=0.0).flip(0)
            unit_svs = torch.sqrt(ev)
        unit_solutions.append((kind, li, pname, float(frac), dW_unit, unit_svs, len(pos_k_list), len(neg_k_raw), n_nd_rows))
        del A, A_clean, B, G, alpha

    # Compute final fractions (either fixed or exact Lagrange inverse-variance minimum-Frobenius)
    if auto_optimal_fracs and unit_solutions:
        unit_costs = [max(1e-6, float(item[4].norm().item())) for item in unit_solutions]
        inv_var = [1.0 / (c * c) for c in unit_costs]
        # Iterative water-filling clamp to respect max_layer_frac cleanly
        cap = max(float(max_layer_frac), 1.0 / len(unit_solutions) + 1e-6)
        fixed: dict[int, float] = {}
        while True:
            rem_mass = 1.0 - sum(fixed.values())
            free_idxs = [idx for idx in range(len(unit_solutions)) if idx not in fixed]
            free_iv_sum = sum(inv_var[idx] for idx in free_idxs)
            over = []
            for idx in free_idxs:
                f_cand = rem_mass * inv_var[idx] / free_iv_sum
                if f_cand > cap + 1e-9:
                    over.append(idx)
            if not over:
                final_fracs = [
                    fixed[idx] if idx in fixed else (rem_mass * inv_var[idx] / free_iv_sum)
                    for idx in range(len(unit_solutions))
                ]
                break
            for idx in over:
                fixed[idx] = cap
    else:
        final_fracs = [item[3] for item in unit_solutions]

    deltas: dict[str, torch.Tensor] = {}
    layer_diags: dict[str, Any] = {}
    tot_frob_sq = 0.0
    resolved_plan: list[tuple[str, int, str, float]] = []

    for (kind, li, pname, _, dW_unit, unit_svs, n_pos, n_neg, n_nd), frac in zip(unit_solutions, final_fracs):
        unit_c = float(dW_unit.norm().item())
        dW = (dW_unit * float(frac)).contiguous()
        frob = float(dW.norm().item())
        tot_frob_sq += frob * frob
        svs = unit_svs * abs(float(frac))
        evals = svs * svs
        p = evals / (evals.sum() + 1e-12)
        p = p[p > 1e-9]
        eff_r = float(torch.exp(-(p * torch.log(p)).sum()).item()) if p.numel() > 0 else 0.0

        deltas[pname] = dW.to(torch.float16)
        resolved_plan.append((kind, li, pname, round(float(frac), 5)))
        layer_diags[f"L{li}_{kind}"] = {
            "param": pname,
            "frac": round(float(frac), 4),
            "unit_cost": round(unit_c, 3),
            "frob": round(frob, 5),
            "eff_rank": round(eff_r, 2),
            "top_sv": [round(float(x), 4) for x in svs[:4]],
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_nd": n_nd,
        }
        del dW
    del unit_solutions
    gc.collect()

    pos_report = []
    for pc in pos_constraints:
        sh = eval_deltas_on_thin(deltas, pc.snap, pc.u_eval)
        pos_report.append(
            {
                "label": pc.label or pc.snap.name,
                "target_shift": round(float(pc.desired_shift), 2),
                "pred_shift": round(sh, 3),
            }
        )

    neg_report = []
    max_abs_bleed = 0.0
    for nc in neg_constraints:
        bl = eval_deltas_on_thin(deltas, nc.snap, nc.u_eval)
        max_abs_bleed = max(max_abs_bleed, abs(bl))
        neg_report.append({"label": nc.label or nc.snap.name, "pred_bleed": round(bl, 5)})

    meta = {
        "op": "joint_multicomponent_ols",
        "description": description,
        "layer_plan": resolved_plan,
        "auto_optimal_fracs": bool(auto_optimal_fracs),
        "lam_pos": lam_pos,
        "lam_neg": lam_neg,
        "lam_nondec": lam_nondec,
        "lam_ridge": lam_ridge,
        "tau_eng": tau_eng,
        "total_dW_frob": round(math.sqrt(tot_frob_sq), 5),
        "max_abs_neg_bleed": round(max_abs_bleed, 5),
        "layer_diags": layer_diags,
        "pos_report": pos_report,
        "neg_report": neg_report,
        "pos_snaps": [pc.snap.path for pc in pos_constraints],
        "neg_snaps": [nc.snap.path for nc in neg_constraints],
    }
    return deltas, meta

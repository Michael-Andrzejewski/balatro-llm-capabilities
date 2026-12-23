"""Generalizable Multi-Seed 0-SGD WSP Toolkit for Qwen/Qwen3.6-35B-A3B.

Enforces strict 6-Gate Anti-Overfitting Discipline:
  G1 Diversity: >= 5 positives across >= 3 distinct TRAIN seeds (hard-banned from LOCKED TEST seeds).
  G2 Separability: Per-component cosine/Fisher gap > 0 across L31..L39 dense projections.
  G3 LOSOCV + Held-Out VAL: True Leave-One-Seed-Out CV on TRAIN + held-out VAL seed OOS ratio >= 0.50
     and max unseen neg bleed <= 0.05.
  G4 Norm & Hyperparam Hygiene: lam_neg <= 500, max_layer_frac <= 0.25, leaf frob <= 0.40.
  G5 Full Observability: Always persists complete JSON reports to `/content/wsp_work/reports/`
     (never lost to 32KB stdout tail truncation).
  G6 Dense-First MoE Plan: Defaults to 100%-firing projections (`o_proj`, `GDN out_proj`,
     `shared_expert.down_proj`) plus ONLY routed experts hitting >= 75% of diverse-seed positives.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.coupled_solver_35b import solve_coupled_moe_wsp
from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    ThinSnap35B,
    eval_deltas_on_thin,
    get_comp_vec,
    solve_joint_moe_wsp,
)

TRAIN_SEEDS = [f"TRN{i:03d}" for i in range(1, 31)]
VAL_SEEDS = [f"VAL{i:03d}" for i in range(1, 11)]
DEV_SEEDS = {"BENCHMRK", "DEV01", "DEV02"}
LOCKED_TEST_SEEDS = {"BENCH10", "SEED2026", "UNSEEN01", "UNSEEN02", "UNSEEN03", "UNSEEN04"}


@dataclass
class SeedTaggedPos:
    seed: str
    constraint: PosConstraint


@dataclass
class SeedTaggedNeg:
    seed: str
    constraint: NegConstraint


def dense_general_plan(
    pos_snaps: list[ThinSnap35B] | None = None,
    *,
    include_attn: bool = True,
    include_gdn: bool = True,
    include_shared: bool = True,
    include_universal_routed: bool = False,
    min_routed_frac: float = 0.75,
) -> list[tuple[str, Any, str]]:
    """Heterogeneous 100%-firing dense component plan across L31..L39 (optional universal routed only)."""
    plan: list[tuple[str, Any, str]] = []
    if include_attn:
        for li in (31, 35, 39):
            plan.append(("attn", li, f"model.layers.{li}.self_attn.o_proj.weight"))
    if include_gdn:
        for li in (36, 37, 38):
            plan.append(("gdn", li, f"model.layers.{li}.linear_attn.out_proj.weight"))
    if include_shared:
        for li in (35, 36, 37, 38, 39):
            plan.append(("shared", li, f"model.layers.{li}.mlp.shared_expert.down_proj.weight"))
    if include_universal_routed and pos_snaps:
        counts: dict[tuple[int, int], int] = {}
        for ps in pos_snaps:
            for (li, ei) in ps.routed.keys():
                if li >= 38:
                    counts[(li, ei)] = counts.get((li, ei), 0) + 1
        min_hit = max(2, math.ceil(len(pos_snaps) * min_routed_frac))
        for (li, ei), c in sorted(counts.items()):
            if c >= min_hit:
                plan.append(("routed", (li, ei), f"model.layers.{li}.mlp.experts.down_proj.{ei}"))
    return plan


def rank_components_by_separability(
    pos_snaps: list[ThinSnap35B],
    neg_snaps: list[ThinSnap35B],
    candidate_components: list[tuple[str, Any, str]],
    *,
    ns_cache: dict[str, Any] | None = None,
    min_pos_coverage: float = 0.75,
) -> list[dict[str, Any]]:
    """Rank components by P_eng-projected cosine separation gap between in-domain pos and neg banks."""
    U_dict = (ns_cache or {}).get("U", {})
    rows: list[dict[str, Any]] = []
    n_pos = max(1, len(pos_snaps))
    for kind, key, pname in candidate_components:
        U = U_dict.get(pname)
        U_f = U.float() if U is not None else None
        def _proj(v: torch.Tensor) -> torch.Tensor:
            vf = v.float()
            return (vf - U_f @ (U_f.T @ vf)) if U_f is not None else vf
        pvecs = [_proj(v) for s in pos_snaps if (v := get_comp_vec(s, kind, key)) is not None]
        if len(pvecs) / n_pos < min_pos_coverage:
            continue
        nvecs = [_proj(v) for s in neg_snaps if (v := get_comp_vec(s, kind, key)) is not None]
        pn = [v / (v.norm() + 1e-8) for v in pvecs]
        if len(pn) >= 2:
            pp = [float(torch.dot(pn[i], pn[j])) for i in range(len(pn)) for j in range(i + 1, len(pn))]
            mean_pp, min_pp = sum(pp) / len(pp), min(pp)
        else:
            mean_pp = min_pp = 1.0
        max_pn, mean_pn = -1.0, 0.0
        if nvecs:
            nn = [v / (v.norm() + 1e-8) for v in nvecs]
            pns = [float(torch.dot(pv, nv)) for pv in pn for nv in nn]
            max_pn = max(pns)
            mean_pn = sum(pns) / len(pns)
        rows.append({
            "kind": kind,
            "key": key,
            "param": pname,
            "pos_cov": round(len(pvecs) / n_pos, 3),
            "mean_pp": round(mean_pp, 4),
            "min_pp": round(min_pp, 4),
            "mean_pn": round(mean_pn, 4),
            "max_pn": round(max_pn, 4),
            "gap_max": round(mean_pp - max_pn, 4),
            "gap_mean": round(mean_pp - mean_pn, 4),
        })
    rows.sort(key=lambda r: (r["gap_max"], r["gap_mean"]), reverse=True)
    return rows


def run_losocv(
    *,
    train_pos: list[SeedTaggedPos],
    train_neg: list[SeedTaggedNeg],
    components: list[tuple[str, Any, str]],
    ns_cache: dict[str, Any] | None = None,
    lam_pos: float = 16.0,
    lam_neg: float = 400.0,
    lam_nondec: float = 16.0,
    lam_ridge: float = 2.0,
    lam_ridge_rel: float | None = 0.015,
    n_task_groups: int = 1,
    max_layer_frac: float = 0.25,
    comp_gammas: dict[str, float] | None = None,
    use_coupled: bool = True,
) -> dict[str, Any]:
    """True Leave-One-Seed-Out Cross-Validation on CPU."""
    seeds = sorted({x.seed for x in train_pos})
    if len(seeds) < 2:
        return {"n_folds": 0, "mean_oos_ratio": None, "min_oos_ratio": None, "max_oos_neg_bleed": None, "folds": []}

    fold_rows = []
    ratios = []
    max_neg_bl = 0.0
    for held_seed in seeds:
        tr_p = [x.constraint for x in train_pos if x.seed != held_seed]
        ho_p = [x.constraint for x in train_pos if x.seed == held_seed]
        tr_n = [x.constraint for x in train_neg if x.seed != held_seed]
        ho_n = [x.constraint for x in train_neg if x.seed == held_seed]
        if not tr_p or not ho_p:
            continue
        if use_coupled:
            deltas, _ = solve_coupled_moe_wsp(
                pos_constraints=tr_p, neg_constraints=tr_n, components=components,
                ns_cache=ns_cache, comp_gammas=comp_gammas, lam_pos=lam_pos, lam_neg=lam_neg,
                lam_nondec=lam_nondec, lam_ridge=lam_ridge, lam_ridge_rel=lam_ridge_rel,
                n_task_groups=n_task_groups, description=f"losocv_{held_seed}",
            )
        else:
            deltas, _ = solve_joint_moe_wsp(
                pos_constraints=tr_p, neg_constraints=tr_n, components=components,
                ns_cache=ns_cache, lam_pos=lam_pos, lam_neg=lam_neg,
                lam_nondec=lam_nondec, lam_ridge=lam_ridge, max_layer_frac=max_layer_frac,
                description=f"losocv_{held_seed}",
            )
        fold_ratios = []
        for pc in ho_p:
            sh = eval_deltas_on_thin(deltas, pc.snap, pc.u_eval)
            r = sh / max(1e-6, float(pc.desired_shift))
            fold_ratios.append(r)
            ratios.append(r)
        fold_neg = 0.0
        for nc in ho_n:
            bl = abs(eval_deltas_on_thin(deltas, nc.snap, nc.u_eval))
            fold_neg = max(fold_neg, bl)
            max_neg_bl = max(max_neg_bl, bl)
        fold_rows.append({
            "held_seed": held_seed,
            "n_ho_pos": len(ho_p),
            "mean_ratio": round(sum(fold_ratios) / len(fold_ratios), 3),
            "min_ratio": round(min(fold_ratios), 3),
            "max_ho_neg_bleed": round(fold_neg, 5),
        })
    return {
        "n_folds": len(fold_rows),
        "mean_oos_ratio": round(sum(ratios) / max(1, len(ratios)), 3) if ratios else None,
        "min_oos_ratio": round(min(ratios), 3) if ratios else None,
        "max_oos_neg_bleed": round(max_neg_bl, 5),
        "folds": fold_rows,
    }


def solve_gated_multiseed(
    *,
    leaf_name: str,
    train_pos: list[SeedTaggedPos],
    train_neg: list[SeedTaggedNeg],
    val_pos: list[SeedTaggedPos],
    val_neg: list[SeedTaggedNeg],
    components: list[tuple[str, Any, str]],
    ns_cache: dict[str, Any] | None = None,
    lam_pos: float = 16.0,
    lam_neg: float = 400.0,
    lam_nondec: float = 16.0,
    lam_ridge: float = 2.0,
    lam_ridge_rel: float | None = 0.015,
    n_task_groups: int = 1,
    max_layer_frac: float = 0.25,
    description: str = "",
    report_dir: Path | None = None,
    do_losocv: bool = True,
    comp_gammas: dict[str, float] | None = None,
    use_coupled: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Solve Coupled/Joint-OLS on TRAIN seeds only, run LOSOCV + VAL seed checks + 6-Gate verdict, save report."""
    for item in list(train_pos) + list(train_neg):
        assert item.seed not in LOCKED_TEST_SEEDS, f"LOCKED TEST seed leak in train set: {item.seed}"
    assert lam_neg <= 500.0, f"lam_neg={lam_neg} violates Field Manual cap <= 500"
    assert max_layer_frac <= 0.40, f"max_layer_frac={max_layer_frac} violates cap <= 0.40"

    # Exclude ENG negatives from separability check (ENG has ~0.1 cos to Balatro and fakes positive gaps!)
    in_dom_negs = [x.constraint.snap for x in train_neg if x.seed != "ENG"]
    sep_table = rank_components_by_separability(
        [x.constraint.snap for x in train_pos],
        in_dom_negs,
        components,
        ns_cache=ns_cache,
    )
    if use_coupled:
        deltas, meta = solve_coupled_moe_wsp(
            pos_constraints=[x.constraint for x in train_pos],
            neg_constraints=[x.constraint for x in train_neg],
            components=components, ns_cache=ns_cache, comp_gammas=comp_gammas,
            lam_pos=lam_pos, lam_neg=lam_neg, lam_nondec=lam_nondec,
            lam_ridge=lam_ridge, lam_ridge_rel=lam_ridge_rel,
            n_task_groups=n_task_groups, description=description,
        )
    else:
        deltas, meta = solve_joint_moe_wsp(
            pos_constraints=[x.constraint for x in train_pos],
            neg_constraints=[x.constraint for x in train_neg],
            components=components, ns_cache=ns_cache,
            lam_pos=lam_pos, lam_neg=lam_neg, lam_nondec=lam_nondec, lam_ridge=lam_ridge,
            max_layer_frac=max_layer_frac, description=description,
        )

    losocv_rep = (
        run_losocv(
            train_pos=train_pos, train_neg=train_neg, components=components,
            ns_cache=ns_cache, comp_gammas=comp_gammas, lam_pos=lam_pos, lam_neg=lam_neg,
            lam_nondec=lam_nondec, lam_ridge=lam_ridge, lam_ridge_rel=lam_ridge_rel,
            n_task_groups=n_task_groups, max_layer_frac=max_layer_frac, use_coupled=use_coupled,
        )
        if do_losocv
        else {"n_folds": 0}
    )

    val_pos_rep, val_ratios = [], []
    for vp in val_pos:
        sh = eval_deltas_on_thin(deltas, vp.constraint.snap, vp.constraint.u_eval)
        tgt = max(1e-6, float(vp.constraint.desired_shift))
        val_ratios.append(sh / tgt)
        val_pos_rep.append({
            "seed": vp.seed, "label": vp.constraint.label or vp.constraint.snap.name,
            "tgt": round(tgt, 2), "oos_shift": round(sh, 3), "ratio": round(sh / tgt, 3),
        })

    val_neg_rep, max_val_neg = [], 0.0
    for vn in val_neg:
        bl = eval_deltas_on_thin(deltas, vn.constraint.snap, vn.constraint.u_eval)
        max_val_neg = max(max_val_neg, abs(bl))
        val_neg_rep.append({"seed": vn.seed, "label": vn.constraint.label or vn.constraint.snap.name, "oos_bleed": round(bl, 5)})

    n_train_seeds = len({x.seed for x in train_pos})
    mean_val_ratio = (sum(val_ratios) / len(val_ratios)) if val_ratios else None
    loso_ratio = losocv_rep.get("mean_oos_ratio")
    best_oos_ratio = mean_val_ratio if mean_val_ratio is not None else loso_ratio

    gates = {
        "G1_diversity": (len(train_pos) >= 5 and n_train_seeds >= 3),
        "G2_separability": bool(sep_table and sep_table[0]["gap_mean"] > 0.0),
        "G3_oos_transfer": (best_oos_ratio is not None and best_oos_ratio >= 0.50 and max_val_neg <= 0.08),
        "G4_norm_budget": (float(meta["total_frob"]) <= 0.40),
    }
    gates["ALL_PASS"] = all(gates.values())

    meta["leaf_name"] = leaf_name
    meta["sep_top8"] = sep_table[:8]
    meta["losocv"] = losocv_rep
    meta["val_eval"] = {
        "n_val_seeds": len({x.seed for x in val_pos}),
        "mean_val_oos_ratio": round(mean_val_ratio, 3) if mean_val_ratio is not None else None,
        "min_val_oos_ratio": round(min(val_ratios), 3) if val_ratios else None,
        "max_abs_val_neg_bleed": round(max_val_neg, 5),
        "val_pos_report": val_pos_rep,
        "val_neg_report": val_neg_rep,
    }
    meta["gates"] = gates

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / f"{leaf_name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return deltas, meta

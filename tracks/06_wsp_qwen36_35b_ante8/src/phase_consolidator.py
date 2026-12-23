"""Zero-Interference Joint Phase Consolidator & Op 3D Condition-Gated Cold MoE Expert Binder.

Provides two core 0-SGD primitives for clean scaling past Ante 8 -> Endless:
  1. `consolidate_phase_constraints`: Solves MULTIPLE behavioral constraint groups (e.g. Scratchpad +
     High-Card Discard + Discard-[3..7] + Combat Consumables inside `E_hand`, or 5/5 No-Buy + Sub-$30
     Reroll + xMult Slot-1 + Buffoon Priority + Vouchers inside `E_shop`) in ONE SINGLE FP64 Coupled
     Block-Gram solve — eliminating cross-leaf additive interference and cutting total Frobenius norm!
  2. `bind_condition_expert`: Binds a dedicated cold (`routed_cnt_eng == 0`) L38..L39 expert to a
     specific rare/high-leverage Balatro condition (`Verdant Leaf`, `The Psychic`, `Baron+Mime`,
     `Retcon Boss Select`) via `mlp.gate.row.<E>`, strictly keeping `g_e == 0.0` (outside top-8)
     on 100% of normal Ante 1-8 turns and English!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.build_phase_isolated_moe import find_cold_experts
from src.coupled_solver_35b import solve_router_gate_row
from src.multiseed_wsp import SeedTaggedNeg, SeedTaggedPos, solve_gated_multiseed


def consolidate_phase_constraints(
    *,
    leaf_name: str,
    groups: list[dict[str, Any]],
    eng_negs: list[SeedTaggedNeg],
    components: list[tuple[str, Any, str]],
    ns_cache: dict[str, Any],
    report_dir: Path,
    lam_pos: float = 16.0,
    lam_neg: float = 400.0,
    lam_nondec: float = 16.0,
    lam_ridge_rel: float = 0.015,
    comp_gammas: dict[str, float] | None = None,
    description: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Jointly solve multiple constraint groups in one coupled block-Gram solve with balanced group weights.

    Each item in `groups` is a dict:
      {"name": str, "train_pos": list[SeedTaggedPos], "train_neg": list[SeedTaggedNeg],
       "val_pos": list[SeedTaggedPos], "val_neg": list[SeedTaggedNeg], "group_weight": float (default 1.0)}
    """
    all_tr_p: list[SeedTaggedPos] = []
    all_tr_n: list[SeedTaggedNeg] = []
    all_va_p: list[SeedTaggedPos] = []
    all_va_n: list[SeedTaggedNeg] = []

    for g in groups:
        gw = float(g.get("group_weight", 1.0))
        tp = g["train_pos"]
        tn = g["train_neg"]
        # Normalize within-group weight so every behavioral rule gets fair share regardless of sample count!
        p_norm = max(1e-8, sum(float(x.constraint.weight) for x in tp))
        for x in tp:
            x.constraint.weight = gw * float(x.constraint.weight) / p_norm
            all_tr_p.append(x)
        if tn:
            n_norm = max(1e-8, sum(float(x.constraint.weight) for x in tn))
            for x in tn:
                x.constraint.weight = gw * float(x.constraint.weight) / n_norm
                all_tr_n.append(x)
        all_va_p.extend(g.get("val_pos") or [])
        all_va_n.extend(g.get("val_neg") or [])

    # Add English negatives at modest balanced weight
    eng_w = 0.25 / max(1, len(eng_negs))
    for en in eng_negs:
        en.constraint.weight = eng_w
        all_tr_n.append(en)

    return solve_gated_multiseed(
        leaf_name=leaf_name,
        train_pos=all_tr_p,
        train_neg=all_tr_n,
        val_pos=all_va_p,
        val_neg=all_va_n,
        components=components,
        ns_cache=ns_cache,
        comp_gammas=comp_gammas,
        lam_pos=lam_pos,
        lam_neg=lam_neg,
        lam_nondec=lam_nondec,
        lam_ridge_rel=lam_ridge_rel,
        description=description or f"Consolidated multi-rule phase leaf ({len(groups)} groups)",
        report_dir=report_dir,
        do_losocv=False,  # Fast consolidated solve; per-group VAL evaluation checked directly!
        use_coupled=True,
    )


def bind_condition_experts(
    *,
    cond_name: str,
    layers: list[int],
    ns_cache: dict[str, Any],
    reserved_experts: set[tuple[int, int]],
    pos_snaps_tr: list[dict[str, Any]],
    neg_snaps_tr: list[dict[str, Any]],
    pos_snaps_va: list[dict[str, Any]],
    neg_snaps_va: list[dict[str, Any]],
    target_rank_k: int = 3,
    margin_pad: float = 0.8,
) -> tuple[dict[str, torch.Tensor], list[tuple[int, int]], dict[str, Any]]:
    """Op 3D: Bind 1 cold (`eng_cnt==0`) expert per layer in `layers` exclusively to a rare Balatro condition."""
    U_dict = ns_cache.get("U", {})
    cold_map = find_cold_experts(ns_cache, layers)
    deltas: dict[str, torch.Tensor] = {}
    bound: list[tuple[int, int]] = []
    rows: list[dict[str, Any]] = []

    for li in layers:
        avail = [e for e in cold_map[li] if (li, e) not in reserved_experts]
        assert avail, f"No cold experts left at L{li} for {cond_name}"
        best_e = max(avail, key=lambda e: sum(float(s["z"][li][e].item()) for s in pos_snaps_tr) / max(1, len(pos_snaps_tr)))
        pos_h = [s["h"][li] for s in pos_snaps_tr]
        pos_sh = [
            max(2.0, float(torch.topk(s["z"][li], k=target_rank_k).values[-1].item() - s["z"][li][best_e].item()) + margin_pad)
            for s in pos_snaps_tr
        ]
        neg_h = [s["h"][li] for s in neg_snaps_tr]
        dw, rm = solve_router_gate_row(
            layer_idx=li, expert_idx=best_e,
            pos_h=pos_h, pos_shifts=pos_sh, neg_h=neg_h,
            U_router_eng=U_dict.get(f"model.layers.{li}.mlp.gate.weight"),
            lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.02,
        )
        vp = sum(1 for s in pos_snaps_va if best_e in torch.topk(s["z"][li] + torch.eye(256)[best_e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
        vn = sum(1 for s in neg_snaps_va if best_e in torch.topk(s["z"][li] + torch.eye(256)[best_e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
        deltas[f"model.layers.{li}.mlp.gate.row.{best_e}"] = dw.to(torch.float16)
        bound.append((li, best_e))
        reserved_experts.add((li, best_e))
        rows.append({
            "cond": cond_name, "layer": li, "expert": best_e,
            "row_norm": rm["row_norm"],
            "val_pos_top8": f"{vp}/{len(pos_snaps_va)}",
            "val_neg_top8": f"{vn}/{len(neg_snaps_va)}",
            "max_neg": rm["max_neg_bleed"],
        })
    return deltas, bound, {"cond": cond_name, "bound": bound, "rows": rows}

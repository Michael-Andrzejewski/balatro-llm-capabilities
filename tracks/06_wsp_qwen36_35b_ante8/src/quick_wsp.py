"""High-velocity batch WSP driver for Colab 35B-A3B.

Runs inside a single Colab shell RPC:
  - Batch microscope capture (live or skip_gen) on lists of replay turns / custom prompts
  - CPU cosine-separability + LOOCV + Joint-OLS synthesis (L39 zero-Hydra or L35..39)
  - Batch 1-by-1 live verification + English control
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch

from src.call_worker import call as call_worker
from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    Qwen36UnembedHelper,
    default_l39_plan,
    default_late_plan,
    eval_deltas_on_thin,
    load_thin_snap,
    solve_joint_moe_wsp,
)


def batch_microscope(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for sp in specs:
        req = {"cmd": "microscope", **sp}
        resp = call_worker(req, timeout_s=300.0)
        if not resp.get("ok"):
            raise RuntimeError(f"Microscope failed on {sp.get('run_id')}: {resp.get('error')}\n{resp.get('tb')}")
        r = resp["result"]
        print(
            f"[MIC] {r['run_id']:30s} | margin={r['margin']:+7.3f} | dla={r['dla_check']} | "
            f"fwd={r['fwd_sec']}s gen={r['gen_sec']}s | {r['parse_summary'][:90]}",
            flush=True,
        )
        results.append(r)
    return results


def build_and_audit_edit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a 0-SGD WSP edit from a declarative JSON spec with automatic LOOCV & bleed audit.

    `cfg` keys:
      out_path: str
      description: str
      mode: "orth_pure_pos" | "orth_neg_ban" | "orth_pair"
      plan: "l39" | "l39_routed" | "late" | "late_routed" | custom list
      pos: list of {snap, target_tok, foil_tok?, protect_toks?, shift, weight?, label?}
      neg: list of {snap, weight?, label?, u_target?, u_foil?}
      lam_pos, lam_neg, lam_nondec, lam_ridge, max_layer_frac
      run_loocv: bool
    """
    uh = Qwen36UnembedHelper()
    mode = str(cfg.get("mode", "orth_pair"))
    nondec_cap = int(cfg.get("nondec_cap", 48))

    pos_cs: list[PosConstraint] = []
    for p in cfg["pos"]:
        th = load_thin_snap(p["snap"], name=p.get("label"), keep_nondec=True, nondec_cap=nondec_cap)
        prot = list(p.get("protect_toks") or [])
        if mode == "orth_pure_pos":
            v, u = uh.v_orth_pure_pos(th.rms_final, p["target_tok"], prot)
        elif mode == "orth_neg_ban":
            v, u = uh.v_orth_neg_ban(th.rms_final, p["bad_tok"], prot)
        else:
            v, u = uh.v_orth_pair(th.rms_final, p["target_tok"], p["foil_tok"], prot)
        pos_cs.append(
            PosConstraint(
                snap=th,
                v_per_logit=v,
                u_eval=u,
                desired_shift=float(p["shift"]),
                weight=float(p.get("weight", 1.0)),
                label=str(p.get("label") or th.name),
            )
        )

    neg_cs: list[NegConstraint] = []
    for n in cfg.get("neg") or []:
        th = load_thin_snap(n["snap"], name=n.get("label"), keep_nondec=True, nondec_cap=nondec_cap)
        u_ev = None
        if n.get("u_target") and n.get("u_foil"):
            u_ev = uh.u_pair(th.rms_final, n["u_target"], n["u_foil"])
        elif pos_cs:
            # Evaluate bleed along the first positive's target direction scaled by this snap's rms
            p0 = cfg["pos"][0]
            if mode == "orth_pure_pos":
                u_ev = uh.w_tok(th.rms_final, p0["target_tok"])
            elif mode == "orth_neg_ban":
                u_ev = -uh.w_tok(th.rms_final, p0["bad_tok"])
            else:
                u_ev = uh.u_pair(th.rms_final, p0["target_tok"], p0["foil_tok"])
        neg_cs.append(NegConstraint(snap=th, weight=float(n.get("weight", 1.0)), u_eval=u_ev, label=str(n.get("label") or th.name)))

    pos_snaps = [pc.snap for pc in pos_cs]
    plan_spec = cfg.get("plan", "l39_routed")
    if plan_spec == "l39":
        comps = default_l39_plan(pos_snaps, include_routed=False)
    elif plan_spec == "l39_routed":
        comps = default_l39_plan(pos_snaps, include_routed=True)
    elif plan_spec == "late":
        comps = default_late_plan(pos_snaps, include_routed=False)
    elif plan_spec == "late_routed":
        comps = default_late_plan(pos_snaps, include_routed=True)
    else:
        comps = [(c[0], tuple(c[1]) if isinstance(c[1], list) else c[1], c[2]) for c in plan_spec]

    solve_kw = dict(
        lam_pos=float(cfg.get("lam_pos", 16.0)),
        lam_neg=float(cfg.get("lam_neg", 400.0)),
        lam_nondec=float(cfg.get("lam_nondec", 16.0)),
        lam_ridge=float(cfg.get("lam_ridge", 2.0)),
        max_layer_frac=float(cfg.get("max_layer_frac", 0.35)),
        description=str(cfg.get("description", "")),
    )

    deltas, meta = solve_joint_moe_wsp(
        pos_constraints=pos_cs,
        neg_constraints=neg_cs,
        components=comps,
        **solve_kw,
    )

    # Optional LOOCV if >= 2 positives
    loocv_rep = []
    if cfg.get("run_loocv", True) and len(pos_cs) >= 2:
        for hold_i in range(len(pos_cs)):
            tr_pos = [pc for i, pc in enumerate(pos_cs) if i != hold_i]
            d_loo, m_loo = solve_joint_moe_wsp(
                pos_constraints=tr_pos,
                neg_constraints=neg_cs,
                components=comps,
                **solve_kw,
            )
            oos = eval_deltas_on_thin(d_loo, pos_cs[hold_i].snap, pos_cs[hold_i].u_eval)
            loocv_rep.append({"held_out": pos_cs[hold_i].label, "oos_shift": round(oos, 3), "max_neg": m_loo["max_abs_neg_bleed"]})
    meta["loocv"] = loocv_rep

    out_path = Path(cfg["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"deltas": deltas, "meta": meta}, out_path)
    print(f"SAVED {out_path} | frob={meta['total_frob']} | max_neg={meta['max_abs_neg_bleed']} | n_comp={len(deltas)}")
    print("  POS:", meta["pos_report"])
    print("  NEG:", meta["neg_report"][:8])
    if loocv_rep:
        print("  LOOCV:", loocv_rep)
    return meta


if __name__ == "__main__":
    action = sys.argv[1]
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")) if Path(sys.argv[2]).is_file() else json.loads(sys.argv[2])
    if action == "batch_mic":
        batch_microscope(spec)
    elif action == "build":
        build_and_audit_edit(spec)

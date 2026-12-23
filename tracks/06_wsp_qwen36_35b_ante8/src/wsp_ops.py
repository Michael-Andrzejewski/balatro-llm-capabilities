"""Fast CLI utilities for Colab 35B-A3B WSP speedrun:
  1. `summarize_ep <jsonl>`: Compact turn-by-turn breakdown + legality/error/score/shop/hand audit.
  2. `cos_sep`: Per-component cosine separability table across L31..L39 (attn, gdn, shared, L39 routed).
  3. `attr`: Exact linear leaf attribution of any list of `.pt` edit files onto a snapshot `.pt`.
  4. `merge`: Exact FP32 sum of multiple `.pt` edit files into one consolidated `.pt` with frob report.
  5. `loocv`: Leave-one-out OOS transfer check on CPU before touching GPU.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    Qwen36UnembedHelper,
    ThinSnap35B,
    default_l39_plan,
    default_late_plan,
    eval_deltas_on_thin,
    get_comp_vec,
    load_thin_snap,
    solve_joint_moe_wsp,
)


def summarize_ep(jsonl_path: str) -> None:
    recs = [json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    hdr = next((r for r in recs if r.get("type") == "episode_header"), {})
    turns = [r for r in recs if r.get("type") == "turn"]
    summ = next((r for r in recs if r.get("type") in ("episode_footer", "episode_summary")), {})
    print(f"=== EPISODE SUMMARY: {Path(jsonl_path).name} (seed={hdr.get('seed')}) ===")
    print(f"  term={summ.get('termination_reason')} | ante={summ.get('final_ante')} | blinds={summ.get('blinds_beaten')} | won_ante8={summ.get('won_ante8')} | best={summ.get('best_hand_str')}")
    print(f"  turns={len(turns)} | legal={summ.get('legal_turns')}/{summ.get('total_model_turns')} | errs={summ.get('error_breakdown')}")
    print("--- TURN TABLE ---")
    for i, tr in enumerate(turns):
        pr = tr.get("parse_result") or {}
        sd = tr.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        er = f" ERR({pr.get('error_type')}:{pr.get('error_msg')})" if not tr.get("legal") else ""
        print(f"T{i:03d} A{tr.get('ante')} R{tr.get('round')} {str(tr.get('phase'))[:11]:11s} ${str(tr.get('dollars','-')):>3s} | ok={int(bool(tr.get('legal')))} tok={str(tr.get('completion_tokens','-')):>4s} {str(pr.get('tool_name')):<15s} {str(pr.get('arguments')):<28s}{sc}{er}")


def cos_sep(pos_paths: list[str], neg_paths: list[str]) -> None:
    pos = [load_thin_snap(p, keep_nondec=False) for p in pos_paths]
    neg = [load_thin_snap(p, keep_nondec=False) for p in neg_paths]
    comps = default_late_plan(pos, include_routed=True)
    print(f"{'COMP':22s} | {'mean_pp':>7s} | {'min_pp':>7s} | {'max_pn':>7s} | {'gap':>7s} | worst_neg")
    print("-" * 80)
    for kind, key, _pname in comps:
        pvecs = [get_comp_vec(s, kind, key) for s in pos]
        if any(v is None for v in pvecs):
            continue
        pn = [v / (v.norm() + 1e-8) for v in pvecs]  # type: ignore[union-attr]
        if len(pn) >= 2:
            pp = [float(torch.dot(pn[i], pn[j])) for i in range(len(pn)) for j in range(i + 1, len(pn))]
            mean_pp, min_pp = sum(pp) / len(pp), min(pp)
        else:
            mean_pp = min_pp = 1.0
        max_pn, wneg = -1.0, ""
        for ns in neg:
            nv = get_comp_vec(ns, kind, key)
            if nv is None:
                continue
            nvn = nv / (nv.norm() + 1e-8)
            for pv in pn:
                c = float(torch.dot(pv, nvn))
                if c > max_pn:
                    max_pn, wneg = c, ns.name
        print(f"{f'{kind}_{key}':22s} | {mean_pp:7.3f} | {min_pp:7.3f} | {max_pn:7.3f} | {mean_pp - max_pn:+7.3f} | {wneg}")


def attr_leaves(snap_path: str, edit_pts: list[str], target_tok: str | None = None, foil_tok: str | None = None) -> None:
    th = load_thin_snap(snap_path, keep_nondec=False)
    u = th.u_exact
    if target_tok and foil_tok:
        uh = Qwen36UnembedHelper()
        u = uh.u_pair(th.rms_final, target_tok, foil_tok)
    tot = 0.0
    print(f"=== LEAF ATTRIBUTION on {th.name} (live_margin={th.final_margin:+.3f}) ===")
    for ep in edit_pts:
        raw = torch.load(ep, map_location="cpu", weights_only=False)
        d = raw["deltas"] if (isinstance(raw, dict) and "deltas" in raw) else raw
        sh = eval_deltas_on_thin(d, th, u)
        tot += sh
        print(f"  {Path(ep).name:45s} : {sh:+8.4f}")
    print(f"  {'TOTAL':45s} : {tot:+8.4f}  (est_base={th.final_margin - tot:+.4f})")


def merge_edits(out_path: str, edit_pts: list[str], desc: str = "") -> None:
    merged: dict[str, torch.Tensor] = {}
    sources = []
    for ep in edit_pts:
        raw = torch.load(ep, map_location="cpu", weights_only=False)
        d = raw["deltas"] if (isinstance(raw, dict) and "deltas" in raw) else raw
        m = raw.get("meta", {}) if isinstance(raw, dict) else {}
        sources.append({"path": ep, "desc": m.get("description", ""), "frob": m.get("total_frob")})
        for k, v in d.items():
            t = v.detach().float()
            merged[k] = (merged[k] + t) if k in merged else t.clone()
    tot_sq = sum(float((v * v).sum().item()) for v in merged.values())
    out_d = {k: v.to(torch.float16).contiguous() for k, v in merged.items()}
    meta = {
        "op": "merged_35b_wsp",
        "description": desc,
        "n_leaves": len(edit_pts),
        "n_tensors": len(out_d),
        "total_frob": round(math.sqrt(tot_sq), 5),
        "sources": sources,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"deltas": out_d, "meta": meta}, out_path)
    print(f"MERGED -> {out_path} | leaves={len(edit_pts)} tensors={len(out_d)} frob={meta['total_frob']}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "summarize_ep":
        summarize_ep(sys.argv[2])
    elif cmd == "cos_sep":
        sep_idx = sys.argv.index("--neg")
        cos_sep(sys.argv[2:sep_idx], sys.argv[sep_idx + 1 :])
    elif cmd == "attr":
        attr_leaves(sys.argv[2], sys.argv[3:])
    elif cmd == "merge":
        merge_edits(sys.argv[2], sys.argv[3:])

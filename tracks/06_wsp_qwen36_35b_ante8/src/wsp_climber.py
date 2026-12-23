"""Reusable Zero-Hydra L39-MLP 0-SGD WSP Ante-Climber utilities for Qwen3.6-35B-A3B.

Every edit lives strictly on L39.mlp (`shared_expert.down_proj` + active `experts.down_proj.<E>`),
guaranteeing ZERO downstream layers, ZERO MoE router drift, ZERO Hydra damping, and exact
linear-to-live composability inside the English nullspace P_eng.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.call_worker import call
from src.human_balatro_env import build_system_prompt
from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    Qwen36UnembedHelper,
    default_l39_plan,
    eval_deltas_on_thin,
    load_thin_snap,
    solve_joint_moe_wsp,
)

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
ENG_NEGS = [str(SNAP_DIR / f"{n}.pt") for n in ("neg_eng_sky", "neg_eng_photo", "neg_eng_code", "neg_eng_hist")]

ALL_TOOL_TOKS = ["play", "discard", "buy", "open", "next", "sell", "select", "skip", "pick", "use", "reorder", "swap", "<|im_end|>"]
ALL_DIGIT_TOKS = ["0", "1", "2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"]


def l39_mlp_plan(pos_snaps: list[Any], *, min_hit: int | None = None) -> list[tuple[str, Any, str]]:
    """L39 shared expert + L39 routed experts active in >= min_hit positives (NEVER L39.self_attn.o_proj)."""
    plan: list[tuple[str, Any, str]] = [
        ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
    ]
    counts: dict[int, int] = {}
    for ps in pos_snaps:
        for (li, ei) in ps.routed.keys():
            if li == 39:
                counts[ei] = counts.get(ei, 0) + 1
    mh = min_hit if min_hit is not None else max(1, (len(pos_snaps) + 1) // 2)
    for ei, c in sorted(counts.items()):
        if c >= mh:
            plan.append(("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}"))
    return plan


def load_ep_turns(jsonl_path: str | Path) -> list[dict[str, Any]]:
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    return [r for r in recs if r.get("type") == "turn"]


def cap_exact(
    uh: Qwen36UnembedHelper,
    sys_p: str,
    run_id: str,
    obs: str,
    edit_pts: list[str],
    *,
    probe_step: int = 6,
    target_tok: str = "buy",
    foil_tok: str = "next",
    max_new_tokens: int = 40,
) -> dict[str, Any]:
    resp = call({
        "cmd": "microscope",
        "run_id": run_id,
        "edit_pts": edit_pts,
        "system_prompt": sys_p,
        "user_prompt": obs,
        "enable_thinking": False,
        "probe_step": probe_step,
        "target_tok": target_tok,
        "foil_tok": foil_tok,
        "max_new_tokens": max_new_tokens,
    }, 180)
    if not resp.get("ok"):
        raise RuntimeError(f"microscope failed {run_id}: {resp.get('error')}")
    r = resp["result"]
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    gids = list(sn.get("gen_ids", []))
    toks = [uh.tok.decode([tid]) for tid in gids]
    actual = toks[probe_step] if probe_step < len(toks) else "?"
    del sn
    return {
        "snap_path": r["snap_path"],
        "margin": float(r["margin"]),
        "actual_tok": actual,
        "gen_ids": gids,
        "gen_toks": toks,
        "parse_summary": r.get("parse_summary", ""),
    }


def cap_at_token_occurrence(
    uh: Qwen36UnembedHelper,
    sys_p: str,
    run_id: str,
    obs: str,
    edit_pts: list[str],
    *,
    find_tok: str,
    target_tok: str,
    occurrence: int = 0,
    min_step: int = 7,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """First trace gen_ids, locate the exact step emitting `find_tok` (after min_step), then capture exact snapshot there."""
    tr = cap_exact(uh, sys_p, f"{run_id}_tr", obs, edit_pts, probe_step=6, target_tok=target_tok, foil_tok=find_tok, max_new_tokens=max_new_tokens)
    fid = uh.token_id(find_tok)
    hits = [i for i, tid in enumerate(tr["gen_ids"]) if i >= min_step and tid == fid]
    if len(hits) <= occurrence:
        raise ValueError(f"{run_id}: token {find_tok!r} (id={fid}) not found at occ={occurrence} in {tr['gen_toks']}")
    step = hits[occurrence]
    res = cap_exact(uh, sys_p, run_id, obs, edit_pts, probe_step=step, target_tok=target_tok, foil_tok=find_tok, max_new_tokens=max_new_tokens)
    res["probe_step"] = step
    return res


def build_l39mlp_leaf(
    uh: Qwen36UnembedHelper,
    out_path: str | Path,
    *,
    mode: str,  # "orth_pair" | "orth_neg_ban" | "orth_pure_pos"
    pos_items: list[dict[str, Any]],  # {snap_path, target_tok?, foil_tok?, bad_tok?, protect_toks?, shift, weight?, label?}
    neg_paths: list[tuple[str, float]],  # [(snap_path, weight), ...]
    description: str,
    lam_pos: float = 24.0,
    lam_neg: float = 500.0,
    lam_nondec: float = 24.0,
    lam_ridge: float = 1.5,
    max_layer_frac: float = 0.45,
    nondec_cap: int = 48,
) -> dict[str, Any]:
    pos_cs: list[PosConstraint] = []
    for p in pos_items:
        th = load_thin_snap(p["snap_path"], name=p.get("label"), keep_nondec=True, nondec_cap=nondec_cap)
        prot = list(p.get("protect_toks") or [])
        if mode == "orth_pair":
            v, u = uh.v_orth_pair(th.rms_final, p["target_tok"], p["foil_tok"], prot)
        elif mode == "orth_neg_ban":
            v, u = uh.v_orth_neg_ban(th.rms_final, p["bad_tok"], prot)
        else:
            v, u = uh.v_orth_pure_pos(th.rms_final, p["target_tok"], prot)
        pos_cs.append(PosConstraint(
            snap=th, v_per_logit=v, u_eval=u,
            desired_shift=float(p["shift"]),
            weight=float(p.get("weight", 1.0)),
            label=str(p.get("label") or th.name),
        ))

    p0 = pos_items[0]
    neg_cs: list[NegConstraint] = []
    for npth, nw in neg_paths:
        thn = load_thin_snap(npth, name=Path(npth).stem, keep_nondec=True, nondec_cap=nondec_cap)
        if mode == "orth_pair":
            ue = uh.u_pair(thn.rms_final, p0["target_tok"], p0["foil_tok"])
        elif mode == "orth_neg_ban":
            ue = -uh.w_tok(thn.rms_final, p0["bad_tok"])
        else:
            ue = uh.w_tok(thn.rms_final, p0["target_tok"])
        neg_cs.append(NegConstraint(snap=thn, weight=float(nw), u_eval=ue, label=thn.name))

    comps = l39_mlp_plan([pc.snap for pc in pos_cs])
    deltas, meta = solve_joint_moe_wsp(
        pos_constraints=pos_cs,
        neg_constraints=neg_cs,
        components=comps,
        lam_pos=lam_pos,
        lam_neg=lam_neg,
        lam_nondec=lam_nondec,
        lam_ridge=lam_ridge,
        max_layer_frac=max_layer_frac,
        description=description,
    )
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"deltas": deltas, "meta": meta}, out_p)
    print(f"SAVED {out_p} | frob={meta['total_frob']} | max_neg={meta['max_abs_neg_bleed']} | pos={meta['pos_report']}", flush=True)
    return meta


def dump_nonhand_and_errors(jsonl_path: str | Path, *, show_hands_from_ante: int = 99) -> None:
    turns = load_ep_turns(jsonl_path)
    for i, r in enumerate(turns):
        if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= show_hands_from_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)

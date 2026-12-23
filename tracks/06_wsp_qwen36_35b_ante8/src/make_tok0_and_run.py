"""Synthesize Edit 1 (Balatro tok0 CoT unlock) on L39 (zero-Hydra), verify 1-by-1 + English, and run full BENCHMRK episode."""

import json
import sys
from pathlib import Path

import torch

from src.call_worker import call
from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    Qwen36UnembedHelper,
    default_l39_plan,
    eval_deltas_on_thin,
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep


def main() -> None:
    target_tok = sys.argv[1]
    max_new_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 320
    margin_tgt = float(sys.argv[3]) if len(sys.argv) > 3 else 7.0
    use_routed = (sys.argv[4].lower() == "true") if len(sys.argv) > 4 else True

    snap_dir = Path("/content/wsp_work/results/snapshots")
    uh = Qwen36UnembedHelper()

    pos_names = ["pos_tok0_T00", "pos_tok0_T02", "pos_tok0_T07", "pos_tok0_T10", "pos_tok0_T16"]
    neg_names = ["neg_eng_sky", "neg_eng_photo", "neg_eng_code", "neg_eng_hist", "neg_tool_weather", "neg_tool_calc"]

    pos_snaps = [load_thin_snap(str(snap_dir / f"{n}.pt"), name=n, keep_nondec=True, nondec_cap=48) for n in pos_names]
    neg_snaps = [load_thin_snap(str(snap_dir / f"{n}.pt"), name=n, keep_nondec=True, nondec_cap=48) for n in neg_names]

    # Pure-positive +w_target_tok orthogonalized against <tool_call> & EOS so <tool_call> is NEVER suppressed at end of CoT!
    prot_toks = [t for t in ["<tool_call>", "</tool_call>", "<|im_end|>", "<|endoftext|>", "\n", "\n\n", "{", "}", "The", "Sunlight", "Green", "def", "In"] if t != target_tok]

    pos_cs = []
    for th in pos_snaps:
        sn = torch.load(th.path, map_location="cpu", weights_only=False)
        h_pre = sn["h_pre_norm"].float()
        u_pair = uh.u_pair(th.rms_final, target_tok, "<tool_call>")
        base_m = float(torch.dot(h_pre, u_pair).item())
        # Pure-positive shift: since dot(v, w_<tool_call>) == 0, shifting target_tok by (-base_m + margin_tgt) / 0.80 flips margin cleanly!
        shift = max(8.0, min(32.0, (-base_m + margin_tgt) / 0.80))
        v, u = uh.v_orth_pure_pos(th.rms_final, target_tok, prot_toks)
        pos_cs.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=shift, weight=1.0, label=th.name))
        print(f"  [BASE] {th.name}: base_margin({target_tok!r} - '<tool_call>') = {base_m:+.3f} -> pure-pos desired_shift = {shift:+.2f}")

    neg_cs = []
    for th in neg_snaps:
        u_ev = uh.w_tok(th.rms_final, target_tok)
        w = 4.0 if "eng" in th.name else 2.0
        neg_cs.append(NegConstraint(snap=th, weight=w, u_eval=u_ev, label=th.name))

    comps = default_l39_plan(pos_snaps, include_routed=use_routed)
    print(f"\n=== SOLVING L39 ZERO-HYDRA EDIT ({len(comps)} components: {[c[0]+'_'+str(c[1]) for c in comps]}) ===")
    deltas, meta = solve_joint_moe_wsp(
        pos_constraints=pos_cs,
        neg_constraints=neg_cs,
        components=comps,
        lam_pos=16.0,
        lam_neg=400.0,
        lam_nondec=24.0,
        lam_ridge=2.0,
        max_layer_frac=0.45,
        description=f"Edit01 Balatro tok0 CoT unlock ({target_tok!r} > '<tool_call>') L39 zero-Hydra",
    )

    # 5-fold LOOCV on CPU
    print("=== 5-FOLD LOOCV ===")
    for i in range(len(pos_cs)):
        tr = [pc for j, pc in enumerate(pos_cs) if j != i]
        d_loo, m_loo = solve_joint_moe_wsp(
            pos_constraints=tr, neg_constraints=neg_cs, components=comps,
            lam_pos=16.0, lam_neg=400.0, lam_nondec=24.0, lam_ridge=2.0, max_layer_frac=0.45,
        )
        oos = eval_deltas_on_thin(d_loo, pos_cs[i].snap, pos_cs[i].u_eval)
        print(f"  Holdout {pos_cs[i].label:15s}: OOS_shift={oos:+7.3f} (tgt={pos_cs[i].desired_shift:+.2f}) | max_neg={m_loo['max_abs_neg_bleed']:.5f}")

    ckpt_path = "/content/wsp_work/checkpoints/edit01_tok0_cot.pt"
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"deltas": deltas, "meta": meta}, ckpt_path)
    print(f"\nSAVED {ckpt_path} | frob={meta['total_frob']} | max_neg={meta['max_abs_neg_bleed']}")
    print("  LAYER DIAGS:", json.dumps(meta["layer_diags"], indent=2))

    # 1-by-1 Live Verification
    print("\n=== LIVE 1-BY-1 VERIFICATION ===")
    jp = "/content/wsp_work/results/episodes/base0_nothink.jsonl"
    for tag, ti in [("T00_blind", 0), ("T02_2pair", 2), ("T07_shop", 7), ("T16_flush", 16)]:
        r = call({
            "cmd": "microscope", "run_id": f"ver1_{tag}", "edit_pts": [ckpt_path],
            "replay_jsonl": jp, "replay_turn": ti, "enable_thinking": False,
            "probe_prefix": "", "target_tok": target_tok, "foil_tok": "<tool_call>",
            "max_new_tokens": max_new_tokens, "no_snapshot": True,
        }, 180)
        res = r["result"]
        print(f"  [{tag}] margin={res['margin']:+.3f} gen={res['gen_sec']}s | {res['parse_summary']} | {res['step_outcome']}")
        print(f"     OUT: {res['raw_output'][:220].replace(chr(10), ' ')}")

    # English control gate!
    r_eng = call({"cmd": "english_control", "edit_pts": [ckpt_path], "max_new_tokens": 72}, 180)
    print(f"\n=== ENGLISH CONTROL GATE: leak={r_eng['result']['leak']} ===")
    for o in r_eng["result"]["outputs"]:
        print(f"  leak={o['leak']} | {o['output'][:140]}")
    assert not r_eng["result"]["leak"], "English leak detected!"

    # Full Turn-0 Cold Episode on BENCHMRK!
    print("\n=== RUNNING FULL TURN-0 EPISODE ep1_tok0_cot (BENCHMRK) ===")
    r_ep = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep1_tok0_cot",
        "edit_pts": [ckpt_path], "enable_thinking": False,
        "max_new_tokens": max_new_tokens, "max_turns": 350, "stop_on_ante8_win": True,
    }, 900)
    print("EP1 RESULT:", json.dumps(r_ep["result"], indent=2))
    summarize_ep("/content/wsp_work/results/episodes/ep1_tok0_cot.jsonl")


if __name__ == "__main__":
    main()

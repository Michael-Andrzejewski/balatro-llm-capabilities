"""Cycle 162 (196+): Fast Modular (<4 min/job!) 0-SGD High-Level Cognitive Levers v2 on Champion `c158`!

Designed for clean <5-minute shutdown granularity:
  - Mode `--compile-only` (~50s): Extracts & saves 4 new orthogonalized 0-SGD cognitive levers at L20..L34
    `shared_expert.down_proj` (projected orthogonal to `U_eng`, `ENG_LEAK=False`):
      1. `patience_discipline` (anti-panic-discarding, disciplined resource use)
      2. `quantitative_ev` (exact chips x mult & ROI calculation vs vague intuition)
      3. `adaptability_pivot` (agile Boss Blind & build pivoting vs stubborn tunnel vision)
      4. `meta_verification` (pre-commit legality & reasoning-to-tool consistency check)
    plus scaled `focus_precision` variants (`a25`, `a65`) and `focus + 0.5*ambition`!
  - Mode `--eval-pts <pt1,pt2,...> --tag <name>` (~3.5-4.5 min): Evaluates a single lever or combo across
    all 16 unseen cold seeds (`BENCHMRK, VAL01..VAL15`, single `B=16` CUDAGraph batch on `worker_35b_v8h`,
    `max_new_tokens=480`) + Dual `ENG_LEAK`, so the G4 can ALWAYS shut down cleanly in <= 5 minutes!
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.human_balatro_env import SYSTEM_PROMPT
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c145_oracle_rft_ante8 import E6_PT, GF_PT, GM3_PT, GT2_PT, _kill_resident_worker
from src.run_c153_dagger_recovery import _apply_delta_pt_inplace
from src.run_c161_cognitive_levers import C158_PT, STEER_LAYERS, _collect_balatro_prompts
from src.worker_35b import ENGLISH_CALIBRATION_CORPUS

OUT_DIR = Path("/content/wsp_work/checkpoints/c162_cognitive_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
C161_DIR = Path("/content/wsp_work/checkpoints/c161_cognitive_levers")

NEW_COGNITIVE_PAIRS: dict[str, list[tuple[str, str]]] = {
    "patience_discipline": [
        ("Exercise calm patience and strict discipline: play solid made hands cleanly and never waste discards or rerolls impulsively.",
         "Act impatiently and compulsively: burn all your discards in a row and spam rerolls without restraint."),
        ("Wait for high-value opportunities with disciplined composure instead of forcing reckless discards.",
         "Compulsively toss good cards away hoping for a miracle draw until you run out of discards."),
        ("Conserve your hands, discards, and dollars like a disciplined grandmaster.",
         "Squander your discards and cash impulsively on the first turn."),
        ("Show steady restraint: only discard when it clearly improves expected score over playing now.",
         "Discard reflexively even when you already hold a strong scoring hand."),
        ("Maintain iron self-control under pressure and avoid impulsive blunders.",
         "Lose patience under pressure and make frantic, reckless moves."),
        ("Balance patience with decisiveness: never panic-dig to zero discards.",
         "Panic-dig every single turn until zero discards remain."),
    ],
    "quantitative_ev": [
        ("Think like a quantitative expected-value optimizer: explicitly compute chips x mult, draw probabilities, and dollar ROI before choosing.",
         "Rely on vague gut feelings and qualitative impressions without computing chips, mult, or probabilities."),
        ("Calculate exact numerical tradeoffs: compare exact hand score, remaining blind chips, and interest loss mathematically.",
         "Estimate loosely by intuition and ignore the exact numbers."),
        ("Treat every turn as a precise math problem: rank candidate plays by expected chip output and EV.",
         "Pick moves by surface appearance without comparing expected values."),
        ("Quantify multiplicative vs additive scaling rigorously in every shop and combat decision.",
         "Treat all Jokers and hands as roughly equal without doing the multiplication."),
        ("Use disciplined arithmetic and probability to choose the mathematically highest-EV line.",
         "Guess randomly among plausible lines without calculating EV."),
        ("Evaluate every buy, sell, play, and discard strictly by expected value over the next 3 Antes.",
         "Make arbitrary choices without calculating expected return."),
    ],
    "adaptability_pivot": [
        ("Be tactically agile and adaptable: immediately adjust your strategy when Boss Blinds, draws, or strong xMult Jokers change the board.",
         "Be stubborn and rigid: cling blindly to your initial habit even when the Boss Blind or board punishes it."),
        ("Read the changing board dynamically and pivot cleanly into the strongest emerging build.",
         "Ignore new information and keep repeating the same losing pattern."),
        ("Adapt smoothly to every Boss Blind constraint and convert awkward hands into smart tactical plays.",
         "Play straight into Boss Blind debuffs without adapting at all."),
        ("Stay mentally flexible: recognize when to switch from Pairs to Flushes or sell a weak Joker for a scaling engine.",
         "Get stuck in tunnel vision and refuse to upgrade or pivot."),
        ("Update your plan rapidly as new Jokers, Tarots, and Planet levels appear.",
         "Ignore new Jokers and consumables and stick to autopilot."),
        ("Respond creatively and flexibly to unexpected threats instead of freezing or repeating failed moves.",
         "Repeat the exact same failed action when faced with an obstacle."),
    ],
    "meta_verification": [
        ("Always perform a final 1-second meta-check before emitting your tool call: verify the action is strictly legal and matches your own conclusion.",
         "Emit your tool call blindly without checking whether it is legal or even matches what you just reasoned."),
        ("Audit your own reasoning for contradictions, off-by-one card indices, and illegal shop buys before committing.",
         "Never double-check your output; let off-by-one errors and illegal actions slip through."),
        ("Ensure 100% alignment between your internal reasoning and the exact JSON arguments in your tool call.",
         "Reason toward one action and then accidentally emit a different default action."),
        ("Catch and correct your own mistakes before outputting the final command.",
         "Ignore error warnings and repeat the same mistake blindly."),
        ("Check card count <= 5, exact 0-based indices, and available dollars/slots before finalizing.",
         "Skip checking card count, indices, dollars, and slots before finalizing."),
        ("Be self-aware and vigilant against subtle slips at the final readout token.",
         "Be careless and distracted at the final readout token."),
    ],
}


@torch.no_grad()
def compile_v2_levers(init_pt: str, alpha: float = 0.45) -> None:
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()

    for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
        _apply_delta_pt_inplace(model, pt_path)
    _apply_delta_pt_inplace(model, init_pt)

    cap_out: dict[int, list[torch.Tensor]] = {li: [] for li in STEER_LAYERS}
    cap_in: dict[int, list[torch.Tensor]] = {li: [] for li in STEER_LAYERS}
    mode = {"rec_in": False, "rec_out": False}
    hooks = []
    for li in STEER_LAYERS:
        blk = model.model.layers[li]
        def _mk_out(layer_i: int):
            def _h(_m, _inp, out):
                if mode["rec_out"]:
                    t = out[0] if isinstance(out, tuple) else out
                    v = t[-1, :] if t.ndim == 2 else t[0, -1, :]
                    cap_out[layer_i].append(v.detach().float().cpu())
            return _h
        def _mk_in(layer_i: int):
            def _h(_m, inp, _out):
                if mode["rec_in"]:
                    t = inp[0]
                    v = t[-1, :] if t.ndim == 2 else t[0, -1, :]
                    cap_in[layer_i].append(v.detach().float().cpu())
            return _h
        hooks.append(blk.register_forward_hook(_mk_out(li)))
        hooks.append(blk.mlp.shared_expert.down_proj.register_forward_hook(_mk_in(li)))

    def _run(texts: list[str], rec_out: bool, rec_in: bool):
        for li in STEER_LAYERS:
            cap_out[li].clear()
            cap_in[li].clear()
        mode["rec_out"], mode["rec_in"] = rec_out, rec_in
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=1200)["input_ids"].cuda()
            _ = model.model(input_ids=ids, use_cache=False)
        return (
            {li: torch.stack(cap_out[li], dim=0) for li in STEER_LAYERS} if rec_out else {},
            {li: torch.stack(cap_in[li], dim=0) for li in STEER_LAYERS} if rec_in else {},
        )

    eng_out, eng_in = _run(ENGLISH_CALIBRATION_CORPUS[:32], rec_out=True, rec_in=True)
    bal_prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": o}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for o in _collect_balatro_prompts(24)
    ]
    _, bal_in = _run(bal_prompts, rec_out=False, rec_in=True)

    u_bal_orth, u_eng_out = {}, {}
    for li in STEER_LAYERS:
        _, _, Vt_in = torch.linalg.svd(eng_in[li], full_matrices=False)
        Q_in = Vt_in[:24]
        u = bal_in[li].mean(dim=0)
        u_o = u - (u @ Q_in.T) @ Q_in
        u_bal_orth[li] = u_o / (u_o.norm().pow(2) + 1e-8)
        _, _, Vt_out = torch.linalg.svd(eng_out[li], full_matrices=False)
        u_eng_out[li] = Vt_out[:24]

    for name, pairs in NEW_COGNITIVE_PAIRS.items():
        pos_p = [
            tok.apply_chat_template(
                [{"role": "system", "content": p}, {"role": "user", "content": "Decide the optimal next move in a complex card strategy game."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            for p, _ in pairs
        ]
        neg_p = [
            tok.apply_chat_template(
                [{"role": "system", "content": n}, {"role": "user", "content": "Decide the optimal next move in a complex card strategy game."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            for _, n in pairs
        ]
        pos_out, _ = _run(pos_p, rec_out=True, rec_in=False)
        neg_out, _ = _run(neg_p, rec_out=True, rec_in=False)
        deltas = {}
        for li in STEER_LAYERS:
            d = pos_out[li].mean(dim=0) - neg_out[li].mean(dim=0)
            Q_o = u_eng_out[li]
            d_o = d - (d @ Q_o.T) @ Q_o
            dw = (alpha * (d_o / (d_o.norm() + 1e-8))).unsqueeze(1) @ u_bal_orth[li].unsqueeze(0)
            fn = float(dw.norm().item())
            if fn > 0.25:
                dw = dw * (0.25 / fn)
            deltas[f"model.layers.{li}.mlp.shared_expert.down_proj.weight"] = dw.bfloat16()
        out_p = str(OUT_DIR / f"lever_{name}_a45.pt")
        torch.save({"deltas": deltas, "meta": {"lever": name, "alpha": alpha}}, out_p)
        print(f"  [COMPILED V2 LEVER {name:20s}] -> {out_p}", flush=True)

    # Also pre-scale focus_precision (a25 and a65) + focus + 0.4*ambition!
    fp = C161_DIR / "lever_focus_precision_a45.pt"
    sa = C161_DIR / "lever_strategic_ambition_a45.pt"
    if fp.exists():
        df = torch.load(fp, map_location="cpu", weights_only=False)["deltas"]
        for sc, nm in ((0.55, "focus_a25"), (1.45, "focus_a65")):
            torch.save({"deltas": {k: (v.float() * sc).bfloat16() for k, v in df.items()}}, str(OUT_DIR / f"lever_{nm}.pt"))
        if sa.exists():
            da = torch.load(sa, map_location="cpu", weights_only=False)["deltas"]
            combo = {k: (df[k].float() + 0.40 * da[k].float()).bfloat16() for k in df}
            torch.save({"deltas": combo}, str(OUT_DIR / "lever_focus_plus_04ambition.pt"))
        print("  [COMPILED FOCUS VARIANTS] focus_a25, focus_a65, focus_plus_04ambition!", flush=True)

    for h in hooks:
        h.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()


def eval_fast_job(init_pt: str, extra_pts: list[str], tag: str, max_new_tokens: int = 480, n_seeds: int = 8) -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    edit_pts = [E6_PT, GF_PT, GM3_PT, GT2_PT, init_pt] + extra_pts
    all_16 = ["BENCHMRK"] + [f"VAL{i:02d}" for i in range(1, 16)]
    seeds = all_16[:n_seeds]
    r = call({
        "cmd": "episode_batch", "seeds": seeds, "run_prefix": f"c162_{tag}",
        "edit_pts": edit_pts, "enable_thinking": True,
        "max_new_tokens": max_new_tokens, "max_turns": 500, "stop_on_ante8_win": False,
    }, 1200)["result"]
    eps = r.get("episodes", [])
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
    n_won8 = sum(1 for e in eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in eps)
    n_forf = sum(1 for e in eps if e.get("termination_reason") == "forfeit")
    max_b = max((int(e.get("blinds_beaten", 0)) for e in eps), default=0)
    b_bench = next((int(e.get("blinds_beaten", 0)) for e in eps if e.get("seed") == "BENCHMRK"), 0)
    leaks = []
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        leaks.append(bool(el))
    print(
        f"  >>> [C162-{len(eps)}s {tag:20s}] TOT={tot_b:2d} ({tot_b/max(1,len(eps)):.2f}/seed) | max_b={max_b:2d} | BENCH={b_bench:2d} | won8={n_won8}/{len(eps)} "
        f"| legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.1f}%) | forf={n_forf}/{len(eps)} | leak={any(leaks)} | wall={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    for e in eps:
        if int(e.get("blinds_beaten", 0)) >= 6 or e.get("seed") == "BENCHMRK":
            print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", type=str, default=C158_PT)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--eval-pts", type=str, default="")
    ap.add_argument("--tag", type=str, default="probe")
    ap.add_argument("--max-new-tokens", type=int, default=480)
    ap.add_argument("--n-seeds", type=int, default=8)
    args = ap.parse_args()
    if args.compile_only:
        compile_v2_levers(args.init_pt)
    else:
        extras = [x.strip() for x in args.eval_pts.split(",") if x.strip()]
        eval_fast_job(args.init_pt, extras, args.tag, max_new_tokens=args.max_new_tokens, n_seeds=args.n_seeds)


if __name__ == "__main__":
    main()

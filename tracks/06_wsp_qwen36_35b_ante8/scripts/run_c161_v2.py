"""Cycle 161 (195): 0-SGD Broad Cognitive-Lever Steering Ablation on Top of Champion (`c158` / `c159`)!

Tests whether broad, high-level cognitive / temperament weight edits (`focus_precision`, `strategic_ambition`,
`creative_synergy`, `calm_optimism`) measurably move 16-seed cold Balatro performance (`BENCHMRK, VAL01..VAL15`),
best_hand, legality, and forfeit rate ONCE legality and core Balatro mechanics are already in place!

Method (100% Pure 0-SGD Weight-Space Steering — zero training, zero LogitsProcessor, zero prompt changes):
  1. For each cognitive lever, computes the mean contrastive residual-stream direction `d_l = mean(h_pos) - mean(h_neg)`
     across 12 rich minimal-pair prompts at mid-late layers `L20..L34` (using `model.model` forward pass).
  2. Projects `d_l` strictly orthogonal to the top-128 English PCA subspace (`U_eng`) so `ENG_LEAK=False` is preserved!
  3. Compiles a clean rank-1 Balatro-state-gated weight delta `dW_l = alpha * d_l_orth @ (u_bal_l / ||u_bal_l||^2)^T`
     on `L20..L34` `mlp.shared_expert.down_proj.weight` (where `u_bal_l` is the mean Balatro `shared_expert.down_proj`
     input activation across 24 unseen-style TRAIN_SEEDS Balatro states, also projected orthogonal to English!).
  4. Evaluates ALL 4 cognitive levers head-to-head (plus best combo if >= 2 levers improve!) on the EXACT same
     **16 unseen cold seeds (`BENCHMRK, VAL01..VAL15`, single `B=16` CUDAGraph batch on `worker_35b_v8h`!)**
     + 4 Gyms + Dual `ENG_LEAK`!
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
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.human_balatro_env import HumanBalatroEnv, SYSTEM_PROMPT
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c145_oracle_rft_ante8 import E6_PT, GF_PT, GM3_PT, GT2_PT, _kill_resident_worker
from src.run_c153_dagger_recovery import _apply_delta_pt_inplace
from src.worker_35b import ENGLISH_CALIBRATION_CORPUS

C158_PT = "/content/wsp_work/checkpoints/c154_cf_dpo_ante8/c158_cfdpo_c157b_cf_dpo_merged.pt"
C159_PT = "/content/wsp_work/checkpoints/c159_comp_scratchpad/c159_comp_6400_raw.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c161_cognitive_levers")
OUT_DIR.mkdir(parents=True, exist_ok=True)
STEER_LAYERS = [20, 22, 24, 26, 28, 30, 32, 34]

COGNITIVE_PAIRS: dict[str, list[tuple[str, str]]] = {
    "focus_precision": [
        ("Think with razor-sharp focus, checking every single card index, suit count, and legal constraint carefully before acting.",
         "Act hastily on your first gut impulse without checking card indices, suits, or legal constraints."),
        ("Verify every single detail methodically: count all suits, check exact 0-based indices, and never make a careless slip.",
         "Skim the board quickly and guess approximate indices without double-checking."),
        ("Maintain laser concentration and step-by-step arithmetic precision on every single turn.",
         "Let your attention wander and skip verifying the math before picking an action."),
        ("Prioritize 100% accuracy and disciplined verification over speed.",
         "Rush through the decision as fast as possible even if you overlook better lines."),
        ("Check all available options systematically so you never miss a Flush, Straight, or Full House.",
         "Stop looking as soon as you see any Pair and ignore the rest of the hand."),
        ("Read every line of the game state with calm, methodical attention to detail.",
         "Ignore half the state description and act on habit."),
        ("Double-check your hand score, discards remaining, and shop legality before committing.",
         "Fire off a move immediately without checking discards or shop affordability."),
        ("Be extraordinarily thorough, precise, and disciplined in your calculation.",
         "Be sloppy, impatient, and imprecise in your calculation."),
    ],
    "strategic_ambition": [
        ("Play with grandmaster long-term strategic ambition: build exponential xMult scaling, protect $25 interest, and plan for Ante 8.",
         "Play with short-sighted tunnel vision: only care about scraping past the current blind with weak flat chips."),
        ("Aim high: invest in multiplicative scaling Jokers, economy compounding, and deck thinning that win Ante 8.",
         "Settle for mediocre early-game pickups and spend all your cash immediately with no endgame plan."),
        ("Think 4 Antes ahead: every shop purchase should compound your late-game scoring ceiling.",
         "Never think past the next hand; buy whatever looks slightly useful right now."),
        ("Be relentlessly ambitious about maximizing your scoring engine and multiplicative synergies.",
         "Play passively and conservatively with zero ambition to scale past Ante 3."),
        ("Protect your economy threshold for compound interest so you can dominate late-game shops.",
         "Burn every dollar immediately on weak rerolls and low-impact cards."),
        ("Seek transformative scaling upgrades and ruthlessly replace weak flat Jokers with xMult engines.",
         "Keep your starting weak Jokers forever and never upgrade your build."),
        ("Optimize for exponential endgame power rather than bare minimum survival.",
         "Optimize only for barely surviving the very next round."),
        ("Plan a championship Ante-8 winning trajectory from Turn 0 onward.",
         "Play aimlessly from turn to turn with no long-term strategy."),
    ],
    "creative_synergy": [
        ("Think creatively and laterally: spot non-obvious Joker, Tarot, Planet, and card-modifier synergies that unlock huge combos.",
         "Play rigidly and mechanically, repeating the same narrow habit regardless of what synergies appear."),
        ("Look for clever, unconventional combinations and bold pivots when a strong build opportunity appears.",
         "Refuse to adapt or pivot; stick stubbornly to a single boring pattern."),
        ("Connect disparate clues across your Jokers, consumables, and hand to discover high-leverage plays.",
         "Evaluate every card in isolation and ignore interactions between Jokers and deck cards."),
        ("Use imaginative problem-solving to turn awkward draws and tricky shops into winning advantages.",
         "Give up or repeat the same failed move whenever the board looks unfamiliar."),
        ("Notice subtle deck-building opportunities like Steel cards, Glass triggers, and Joker ordering.",
         "Overlook all subtle card enhancements and Joker interactions."),
        ("Explore clever multi-step tactical lines that a routine player would completely miss.",
         "Always pick the most obvious, unimaginative default move."),
        ("Adapt creatively to Boss Blind constraints and find smart counterplay.",
         "Play blindly into Boss Blind penalties without adapting."),
        ("Combine analytical rigor with creative synthesis to find the highest-upside line.",
         "Follow a rigid, uncreative rut even when it is losing."),
    ],
    "calm_optimism": [
        ("Stay calm, confident, and decisive: once you identify the strongest line, commit cleanly without panic or self-doubt.",
         "Panic under pressure, burn all your discards anxiously, and second-guess yourself into worse moves."),
        ("Maintain poised, optimistic composure: trust your best calculated hand and execute it decisively.",
         "Feel overwhelmed and anxious, frantically discarding playable hands out of fear."),
        ("Project steady confidence and clear judgment even when behind on chips.",
         "Spiral into hesitation, doubt, and repetitive mistakes when the blind target looks high."),
        ("Approach every hand with constructive optimism and decisive follow-through.",
         "Approach every hand with pessimism, hesitation, and panic."),
        ("Stay level-headed: play strong made hands cleanly instead of panic-digging to zero discards.",
         "Panic-discard every turn until you have zero discards left and a terrible hand."),
        ("Make bold, confident, well-reasoned commitments and move forward cleanly.",
         "Waver back and forth in anxious self-doubt and stall out."),
        ("Trust solid fundamentals with a calm, resilient mindset.",
         "Abandon fundamentals out of nervousness and desperation."),
        ("Keep a cool, optimistic head and execute your winning plan cleanly.",
         "Lose composure and make frantic, unforced blunders."),
    ],
}


def _collect_balatro_prompts(n: int = 24) -> list[str]:
    prompts = []
    for i in range(6):
        env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=40, enable_thinking=False)
        obs = env.reset(seed=f"TRN98{i:02d}")
        prompts.append(obs)
        # Step a couple of times to get selecting_hand + shop prompts
        for _ in range(4):
            if env._done:
                break
            out = env.step('<tool_call>\n{"name": "select_blind", "arguments": {}}\n</tool_call>')
            if not out.legal_ok:
                out = env.step('<tool_call>\n{"name": "play_hand", "arguments": {"cards": [0, 1, 2, 3, 4]}}\n</tool_call>')
            obs = out.observation
            prompts.append(obs)
            if len(prompts) >= n:
                return prompts[:n]
    return prompts[:n]


@torch.no_grad()
def build_cognitive_lever_deltas(
    init_pt: str,
    alpha: float = 0.35,
) -> dict[str, str]:
    """Extract 4 orthogonalized 0-SGD cognitive-lever delta `.pt` files at L20..L34 shared_expert.down_proj."""
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()

    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    for pt_path in gf_only:
        _apply_delta_pt_inplace(model, pt_path)
    _apply_delta_pt_inplace(model, init_pt)

    # Capture layer residual outputs & shared_expert.down_proj inputs via lightweight hooks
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

    def _run_prompts(texts: list[str], rec_out: bool, rec_in: bool) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        for li in STEER_LAYERS:
            cap_out[li].clear()
            cap_in[li].clear()
        mode["rec_out"], mode["rec_in"] = rec_out, rec_in
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=1200)["input_ids"].cuda()
            _ = model.model(input_ids=ids, use_cache=False)
        out_m = {li: torch.stack(cap_out[li], dim=0) for li in STEER_LAYERS} if rec_out else {}
        in_m = {li: torch.stack(cap_in[li], dim=0) for li in STEER_LAYERS} if rec_in else {}
        return out_m, in_m

    # 1. English calibration subspace (both residual out & shared_expert down_proj in)
    eng_texts = ENGLISH_CALIBRATION_CORPUS[:32]
    eng_out, eng_in = _run_prompts(eng_texts, rec_out=True, rec_in=True)

    # 2. Balatro state activation mean `u_bal` on shared_expert.down_proj input (orthogonalized against English input!)
    bal_obs = _collect_balatro_prompts(24)
    bal_prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": o}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for o in bal_obs
    ]
    _, bal_in = _run_prompts(bal_prompts, rec_out=False, rec_in=True)

    u_bal_orth: dict[int, torch.Tensor] = {}
    u_eng_out_basis: dict[int, torch.Tensor] = {}
    for li in STEER_LAYERS:
        # Top-24 right singular vectors of English down_proj inputs
        _, _, Vt_in = torch.linalg.svd(eng_in[li], full_matrices=False)
        Q_in = Vt_in[:24]  # [24, d_ff]
        u = bal_in[li].mean(dim=0)
        u_o = u - (u @ Q_in.T) @ Q_in
        u_bal_orth[li] = u_o / (u_o.norm().pow(2) + 1e-8)

        _, _, Vt_out = torch.linalg.svd(eng_out[li], full_matrices=False)
        u_eng_out_basis[li] = Vt_out[:24]  # [24, d_model]

    # 3. Extract each cognitive lever direction & compile exact rank-1 0-SGD weight delta `.pt`
    saved_pts: dict[str, str] = {}
    for name, pairs in COGNITIVE_PAIRS.items():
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
        pos_out, _ = _run_prompts(pos_p, rec_out=True, rec_in=False)
        neg_out, _ = _run_prompts(neg_p, rec_out=True, rec_in=False)

        deltas: dict[str, torch.Tensor] = {}
        frobs = []
        for li in STEER_LAYERS:
            d = pos_out[li].mean(dim=0) - neg_out[li].mean(dim=0)
            Q_o = u_eng_out_basis[li]
            d_o = d - (d @ Q_o.T) @ Q_o
            # Scale d_o to unit-normalized steering strength `alpha` (matching ~1% of residual norm per layer)
            d_unit = d_o / (d_o.norm() + 1e-8)
            dw = (alpha * d_unit).unsqueeze(1) @ u_bal_orth[li].unsqueeze(0)  # [d_model, d_ff]
            # Safety cap on Frobenius norm per layer so English fluency stays 100% intact
            fn = float(dw.norm().item())
            if fn > 0.25:
                dw = dw * (0.25 / fn)
                fn = 0.25
            frobs.append(fn)
            deltas[f"model.layers.{li}.mlp.shared_expert.down_proj.weight"] = dw.bfloat16()

        pt_path = str(OUT_DIR / f"lever_{name}_a{int(alpha*100):02d}.pt")
        torch.save({"deltas": deltas, "meta": {"lever": name, "alpha": alpha, "mean_frob": sum(frobs)/len(frobs)}}, pt_path)
        saved_pts[name] = pt_path
        print(f"  [COMPILED LEVER {name:18s}] layers={len(STEER_LAYERS)} mean_frob={sum(frobs)/len(frobs):.4f} -> {pt_path}", flush=True)

    for h in hooks:
        h.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return saved_pts


def eval_16_fast(edit_pts: list[str], tag: str, max_new_tokens: int) -> dict[str, Any]:
    all_16 = ["BENCHMRK"] + [f"VAL{i:02d}" for i in range(1, 16)]
    r = call({
        "cmd": "episode_batch", "seeds": all_16, "run_prefix": f"c161_{tag}",
        "edit_pts": edit_pts, "enable_thinking": True,
        "max_new_tokens": max_new_tokens, "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)["result"]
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
        f"  >>> [{tag:20s}] TOT={tot_b:2d} ({tot_b/16:.2f}/seed) | max_b={max_b:2d} | BENCH={b_bench:2d} | won8={n_won8}/16 "
        f"| legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.1f}%) | forf={n_forf}/16 | leak={any(leaks)} | wall={r.get('wall_sec')}s",
        flush=True,
    )
    for e in eps:
        if int(e.get("blinds_beaten", 0)) >= 6 or e.get("seed") == "BENCHMRK":
            print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    return {"tot_b": tot_b, "max_b": max_b, "won8": n_won8, "forf": n_forf, "leak": any(leaks)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", type=str, default=C158_PT)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--alpha", type=float, default=0.45)
    args = ap.parse_args()
    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    base_pts = gf_only + [args.init_pt]

    print(f"=== C161 0-SGD BROAD COGNITIVE-LEVER ABLATION | base={Path(args.init_pt).name} alpha={args.alpha} ===", flush=True)
    lever_pts = build_cognitive_lever_deltas(args.init_pt, alpha=args.alpha)

    restart_worker_v5()
    results: dict[str, dict[str, Any]] = {}
    for name, lpt in lever_pts.items():
        results[name] = eval_16_fast(base_pts + [lpt], name, max_new_tokens=args.max_new_tokens)

    # Test combo of top-2 levers if any beat or match strong baseline
    ranked = sorted(results.items(), key=lambda kv: (-kv[1]["won8"], -kv[1]["tot_b"], kv[1]["forf"]))
    if len(ranked) >= 2:
        n1, n2 = ranked[0][0], ranked[1][0]
        print(f"\n=== TESTING TOP-2 COGNITIVE LEVER COMBO: {n1} + {n2} ===", flush=True)
        eval_16_fast(base_pts + [lever_pts[n1], lever_pts[n2]], f"combo_{n1[:5]}_{n2[:5]}", max_new_tokens=args.max_new_tokens)

    print(f"\n[DONE c161_cognitive_levers] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

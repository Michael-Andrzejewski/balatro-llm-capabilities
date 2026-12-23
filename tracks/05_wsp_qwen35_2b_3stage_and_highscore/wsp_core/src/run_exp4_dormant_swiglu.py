"""Exp 4: Dormant-SwiGLU Analytical Symbolic Rule Compiler (0 SGD, 0 extra params).

Discovers dormant SwiGLU neurons in L18, L20, L22 (verifying near-zero neutral_ppl impact
when zeroed), and analytically compiles 5 high-fidelity `exp12` IF-THEN symbolic rules
into 30 disjoint dormant neurons (0.02% of MLP neurons, 0 extra parameters):
  R1: `blind_select` -> `select_blind` (suppress `sell_card` / `blind_select` / `skip_blind`) [L22]
  R2: `pack_opening` -> `pick_pack` (suppress `skip_pack`) [L22]
  R3: `selecting_hand` with `[CLEARS]` -> `play_hand` (suppress `discard`) [L20]
  R4: `shop` when `buy_card` not in LEGAL TOOLS -> `next_round` (suppress `buy_card`) [L20]
  R5: `shop` when Money < $25 & exp12 exits -> `next_round` (suppress `reroll` / `buy_card`) [L18]

Tests both standalone and composed on top of best Exp 3 AlphaEdit delta.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import eval_harness as eh
import wsp_ops as wsp

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
REF_LOGITS_PATH = RESULTS_DIR / "stock_2b_neutral_ref.pt"
CAL_JSONL_PATH = DATA_DIR / "exp12_cal_turns.jsonl"


def first_token_id(tokenizer: Any, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"Empty tokenization for {text!r}")
    return int(ids[0])


@torch.inference_mode()
def collect_pre_mlp_states(
    model: Any,
    tokenizer: Any,
    runner: eh.InMemoryQwenRunner,
    turns: list[dict[str, Any]],
    layers: list[int],
    device: str = "cuda",
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Collect pre-MLP RMSNormed inputs (input to mlp.gate_proj) at tool-name token
    for each turn, plus neutral corpus tokens as negative anchors."""
    X_turns: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    X_neut: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    cur_x: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(l_idx: int):
        def _hk(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            cur_x[l_idx] = inputs[0].detach()  # [B, T, 2048]
        return _hk

    for l in layers:
        hooks.append(model.model.layers[l].mlp.gate_proj.register_forward_pre_hook(_make_hook(l)))

    tool_prefix = '<tool_call>\n{"name": "'
    try:
        # 1. Balatro calibration turns at tool-name token
        for rec in turns:
            p_str = runner.format_prompt(rec["prompt_text"]) + tool_prefix
            enc = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to(device)
            _ = model.model(**enc, use_cache=False)
            for l in layers:
                X_turns[l].append(cur_x[l][0, -1].to(device="cpu", dtype=torch.float32))

        # 2. Neutral corpus tokens (off-trigger negatives)
        for sent in wsp.GENERAL_CALIBRATION_CORPUS[:32]:
            enc = tokenizer(sent, return_tensors="pt", add_special_tokens=True).to(device)
            _ = model.model(**enc, use_cache=False)
            T = enc["input_ids"].shape[1]
            # Sample 4 evenly spaced non-BOS positions per sentence
            idxs = [max(1, int(T * f)) for f in (0.25, 0.5, 0.75, 0.95)]
            for l in layers:
                for pos in idxs:
                    if pos < T:
                        X_neut[l].append(cur_x[l][0, pos].to(device="cpu", dtype=torch.float32))
    finally:
        for hk in hooks:
            hk.remove()

    return (
        {l: torch.stack(X_turns[l], dim=1) for l in layers},  # [2048, N_turns]
        {l: torch.stack(X_neut[l], dim=1) for l in layers},   # [2048, N_neut]
    )


def build_payload_vector(
    model: Any,
    tokenizer: Any,
    good_words: list[str],
    bad_words: list[str],
    target_norm: float = 2.0,
) -> torch.Tensor:
    """RMSNorm-adjusted unembedding push vector (1 + gamma_final) * (mean W_U[good] - mean W_U[bad])."""
    W_U = model.lm_head.weight.detach().float().cpu()
    gamma_p1 = 1.0 + model.model.norm.weight.detach().float().cpu()
    w_good = torch.stack([W_U[first_token_id(tokenizer, w)] for w in good_words], dim=0).mean(dim=0)
    w_bad = torch.stack([W_U[first_token_id(tokenizer, w)] for w in bad_words], dim=0).mean(dim=0)
    u = gamma_p1 * (w_good - w_bad)
    u = u / u.norm().clamp_min(1e-8)
    return u * float(target_norm)


def summarize_eval(label: str, res: dict[str, Any]) -> dict[str, Any]:
    np_res = res["suites"].get("neutral_ppl", {})
    bg = res["suites"].get("blind_gym", {})
    fr = res["suites"].get("full_run", {})
    row = {
        "label": label,
        "neutral_ppl": round(np_res.get("perplexity", 0.0), 4),
        "neutral_kl": round(np_res.get("mean_kl_from_stock", 0.0) or 0.0, 6),
        "bg_clear": round(bg.get("skill", {}).get("blind_clear_rate", 0.0), 4),
        "bg_clean": round(bg.get("skill", {}).get("clean_blind_clear_rate", 0.0), 4),
        "bg_legal": round(bg.get("tool_use", {}).get("legal_action_rate", 0.0), 4),
        "fr_blinds": round(fr.get("skill", {}).get("mean_blinds_beaten", 0.0), 4),
        "fr_ante": round(fr.get("skill", {}).get("mean_ante", 0.0), 4),
        "fr_legal": round(fr.get("tool_use", {}).get("legal_action_rate", 0.0), 4),
        "fr_win": round(fr.get("skill", {}).get("win_rate", 0.0), 4),
        "fr_errors": fr.get("tool_use", {}).get("illegal_detail_breakdown", {}),
        "fr_shop_actions": fr.get("phase_breakdown", {}).get("shop", {}).get("legal_actions", {}),
        "fr_blind_actions": fr.get("phase_breakdown", {}).get("blind_select", {}).get("legal_actions", {}),
    }
    print(
        f"  >>> [{label}] PPL={row['neutral_ppl']:.3f} KL={row['neutral_kl']:.5f} "
        f"| BG clear={100*row['bg_clear']:.1f}% clean={100*row['bg_clean']:.1f}% legal={100*row['bg_legal']:.1f}% "
        f"| FR blinds={row['fr_blinds']:.2f} ante={row['fr_ante']:.2f} legal={100*row['fr_legal']:.1f}%",
        flush=True,
    )
    return row


def main() -> None:
    print("[exp4] Loading Qwen/Qwen3.5-2B in BF16...", flush=True)
    model, tokenizer = eh.load_qwen_model()
    layers = [18, 20, 22]
    store = wsp.BaseWeightStore(model, layers=list(range(12, 24)))
    runner = eh.InMemoryQwenRunner(model, tokenizer, greedy=True)

    # 1. Discover dormant neurons in L18, L20, L22
    t0 = time.perf_counter()
    dormant = wsp.find_dormant_neurons(model, tokenizer, layers=layers, top_m=64)
    print(f"[exp4] Found 64 dormant neurons/layer in {time.perf_counter()-t0:.1f}s", flush=True)

    # Verify zeroing all 64 dormant neurons per layer has ~0 neutral_ppl impact
    zero_deltas: dict[str, torch.Tensor] = {}
    for l in layers:
        dW_d = torch.zeros_like(store.get_base(f"model.layers.{l}.mlp.down_proj.weight"))
        dW_d[:, dormant[l]] = -store.get_base(f"model.layers.{l}.mlp.down_proj.weight")[:, dormant[l]]
        zero_deltas[f"model.layers.{l}.mlp.down_proj.weight"] = dW_d
    store.apply_deltas(model, zero_deltas, restore_first=True)
    np_zero = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
    print(
        f"[exp4] Dormant-zero verification (192 neurons zeroed): "
        f"PPL={np_zero['perplexity']:.4f} (stock 8.678), KL={np_zero['mean_kl_from_stock']:.6f}",
        flush=True,
    )
    store.restore(model)

    # 2. Load balanced calibration turns (disjoint seeds 1..100)
    by_phase: dict[str, list[dict[str, Any]]] = {}
    with CAL_JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            assert int(rec["seed"]) < 10000
            by_phase.setdefault(rec["phase"], []).append(rec)
    rng = random.Random(42)
    turns: list[dict[str, Any]] = []
    for ph in sorted(by_phase):
        items = list(by_phase[ph])
        rng.shuffle(items)
        turns.extend(items[:100])

    # 3. Extract pre-MLP activations at tool-name token + neutral negatives
    t0 = time.perf_counter()
    X_turns, X_neut = collect_pre_mlp_states(model, tokenizer, runner, turns, layers)
    print(f"[exp4] Extracted pre-MLP states ({len(turns)} turns + {X_neut[22].shape[1]} neutral) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 4. Build rule masks
    idx_blind = [i for i, r in enumerate(turns) if r["phase"] == "blind_select"]
    idx_pack = [i for i, r in enumerate(turns) if r["phase"] == "pack_opening"]
    idx_clears = [i for i, r in enumerate(turns) if r["phase"] == "selecting_hand" and "[CLEARS]" in r["prompt_text"]]
    idx_shop_nobuy = [
        i for i, r in enumerate(turns)
        if r["phase"] == "shop" and "buy_card" not in r["prompt_text"].split("LEGAL TOOLS:")[-1]
    ]
    idx_shop_low_exit = [
        i for i, r in enumerate(turns)
        if r["phase"] == "shop" and int(r["dollars"]) < 25 and r["tool_name"] == "next_round"
    ]
    all_idx = set(range(len(turns)))

    rule_specs = [
        ("R1_blind_select", 22, dormant[22][:6].tolist(), idx_blind, ["select"], ["sell", "blind", "skip"], 3.0),
        ("R2_pack_pick", 22, dormant[22][6:12].tolist(), idx_pack, ["pick"], ["skip"], 3.0),
        ("R3_clears_play", 20, dormant[20][:6].tolist(), idx_clears, ["play"], ["discard"], 2.5),
        ("R4_shop_nobuy_exit", 20, dormant[20][6:12].tolist(), idx_shop_nobuy, ["next"], ["buy"], 3.0),
        ("R5_shop_floor25", 18, dormant[18][:6].tolist(), idx_shop_low_exit, ["next"], ["reroll", "buy"], 2.5),
    ]

    results_log: list[dict[str, Any]] = []
    best_deltas: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_label = ""

    for payload_scale in [1.0, 2.0]:
        tag = f"exp4_dormant_5rules_ps{payload_scale}"
        print(f"\n=== {tag} ===", flush=True)
        deltas: dict[str, torch.Tensor] = {}
        for l in layers:
            for m in ("gate_proj", "up_proj", "down_proj"):
                pn = f"model.layers.{l}.mlp.{m}.weight"
                deltas[pn] = torch.zeros_like(store.get_base(pn))

        for rname, l, neurons, pos_idx, good_w, bad_w, pnorm in rule_specs:
            if len(pos_idx) < 8:
                print(f"  [skip {rname}] only {len(pos_idx)} positive examples", flush=True)
                continue
            neg_idx = sorted(all_idx - set(pos_idx))
            X_pos = X_turns[l][:, pos_idx]
            X_neg = torch.cat([X_turns[l][:, neg_idx], X_neut[l]], dim=1)
            payload = build_payload_vector(model, tokenizer, good_w, bad_w, target_norm=pnorm)
            dWg, dWu, dWd = wsp.compile_dormant_swiglu_rule(
                X_pos=X_pos,
                X_neg=X_neg,
                payload_vec=payload,
                neuron_indices=neurons,
                W_gate_base=store.get_base(f"model.layers.{l}.mlp.gate_proj.weight"),
                W_up_base=store.get_base(f"model.layers.{l}.mlp.up_proj.weight"),
                W_down_base=store.get_base(f"model.layers.{l}.mlp.down_proj.weight"),
                lam_d=1.0,
                gate_scale=3.0,
                margin_shift=0.55,
                payload_scale=payload_scale,
            )
            deltas[f"model.layers.{l}.mlp.gate_proj.weight"] += dWg
            deltas[f"model.layers.{l}.mlp.up_proj.weight"] += dWu
            deltas[f"model.layers.{l}.mlp.down_proj.weight"] += dWd
            print(f"  [compiled {rname}] L{l} neurons={neurons} n_pos={len(pos_idx)}", flush=True)

        store.apply_deltas(model, deltas, restore_first=True)
        np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
        print(f"  [{tag}] PPL={np_check['perplexity']:.4f} KL={np_check['mean_kl_from_stock']:.6f}", flush=True)
        res = eh.evaluate_model(model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
        row = summarize_eval(tag, res)
        results_log.append(row)
        sc = row["fr_blinds"] + 2.0 * row["bg_clear"]
        if sc > best_score:
            best_score = sc
            best_deltas = deltas
            best_label = tag

    # Also test composing best Exp 4 dormant rules ON TOP OF best Exp 3 AlphaEdit delta if available!
    exp3_delta_path = CACHE_DIR / "best_exp3_delta.pt"
    if exp3_delta_path.exists() and best_deltas is not None:
        tag = "exp4_plus_exp3_combined"
        print(f"\n=== {tag} ===", flush=True)
        exp3_d, exp3_meta = wsp.load_deltas_compact(exp3_delta_path)
        combined: dict[str, torch.Tensor] = {k: v.clone() for k, v in exp3_d.items()}
        for k, v in best_deltas.items():
            if k in combined:
                combined[k] = combined[k] + v
            else:
                combined[k] = v.clone()
        store.apply_deltas(model, combined, restore_first=True)
        np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
        print(f"  [{tag}] (on top of {exp3_meta.get('label')}) PPL={np_check['perplexity']:.4f} KL={np_check['mean_kl_from_stock']:.6f}", flush=True)
        res = eh.evaluate_model(model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
        row = summarize_eval(tag, res)
        results_log.append(row)
        wsp.save_deltas_compact(combined, CACHE_DIR / "best_exp4_plus_exp3_delta.pt", {"label": tag})

    store.restore(model)
    out_path = RESULTS_DIR / "exp4_dormant_swiglu_fast.json"
    out_path.write_text(json.dumps(results_log, indent=2), encoding="utf-8")
    if best_deltas is not None:
        wsp.save_deltas_compact(best_deltas, CACHE_DIR / "best_exp4_delta.pt", {"label": best_label})
    print(f"\n[exp4] Saved Exp 4 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

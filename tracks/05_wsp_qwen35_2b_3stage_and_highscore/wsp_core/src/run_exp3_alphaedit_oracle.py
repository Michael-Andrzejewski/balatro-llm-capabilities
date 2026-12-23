"""Exp 3: Direct Multi-Layer AlphaEdit `Ambition-exp12` Oracle Compilation (0 SGD, 0 extra params).

Compiles `exp12`'s exact winning-run actions from disjoint calibration seeds `1..100`
(`data/exp12_cal_turns.jsonl`) directly into `Qwen/Qwen3.5-2B`'s `mlp.down_proj` layers
(`L15..L23`) via exact closed-form null-space least squares (`AlphaEdit` dual/primal
Cholesky solver) at EVERY diverging token inside `<tool_call>...</tool_call>`.

Features:
  - Batched (`bs=8`) teacher-forced extraction for fast iteration (~10-15s per pass)
  - Exact RMSNorm-adjusted top-k negative logit-push targets `v*`
  - Optional zero-target retention anchors on already-correct Balatro decision tokens
  - Compares simultaneous multi-layer write vs sequential bottom-up residual write
  - Sweeps layer sets, regularization `lam_ratio`, target scaling `alpha`, and null-space `tau`
  - Enforces strict `neutral_ppl` kill gate (`dPPL <= +10%`, `KL <= 0.10`, target `<= +5%` / `<= 0.05`)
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
NULLSPACE_CACHE_PATH = CACHE_DIR / "nullspace_L12_L23.pt"
CAL_JSONL_PATH = DATA_DIR / "exp12_cal_turns.jsonl"


def load_cal_turns(jsonl_path: Path, max_per_phase: int = 450, seed: int = 42) -> list[dict[str, Any]]:
    by_phase: dict[str, list[dict[str, Any]]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert int(rec["seed"]) < 10000, f"Eval seed leakage: {rec['seed']}"
            by_phase.setdefault(rec["phase"], []).append(rec)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for ph in sorted(by_phase.keys()):
        items = list(by_phase[ph])
        rng.shuffle(items)
        selected.extend(items[:max_per_phase])
    rng.shuffle(selected)
    counts = {}
    for x in selected:
        counts[x["phase"]] = counts.get(x["phase"], 0) + 1
    print(f"[exp3] Loaded {len(selected)} balanced cal turns: {counts}", flush=True)
    return selected


def pretokenize_turns(
    tokenizer: Any,
    runner: eh.InMemoryQwenRunner,
    turns: list[dict[str, Any]],
) -> list[tuple[list[int], int]]:
    """Return list of (full_token_ids, prompt_len) for fast batched forward passes."""
    items: list[tuple[list[int], int]] = []
    for rec in turns:
        p_str = runner.format_prompt(rec["prompt_text"])
        tc_str = rec["target_tool_call"]
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(p_str + tc_str, add_special_tokens=False)["input_ids"]
        if len(full_ids) > len(p_ids) + 1:
            items.append((full_ids, len(p_ids)))
    return items


@torch.inference_mode()
def extract_oracle_kv_batched(
    model: Any,
    tokenizer: Any,
    tokenized_turns: list[tuple[list[int], int]],
    target_layers: list[int],
    batch_size: int = 4,
    target_margin: float = 4.5,
    max_delta_margin: float = 9.0,
    max_rel_norm: float = 0.20,
    top_k_neg: int = 3,
    include_anchor_frac: float = 0.10,
    max_tokens_total: int = 6000,
    device: str = "cuda",
) -> tuple[dict[int, torch.Tensor], torch.Tensor, dict[str, int]]:
    """Batched teacher-forced extraction of (K_l, V_star) at every diverging token in target_tool_call."""
    lm_head_w = model.lm_head.weight.detach()
    final_norm_w = model.model.norm.weight.detach()
    pad_id = tokenizer.pad_token_id

    K_buf: dict[int, list[torch.Tensor]] = {l: [] for l in target_layers}
    V_buf: list[torch.Tensor] = []

    cur_k: dict[int, torch.Tensor] = {}
    cur_h_final: list[torch.Tensor] = []
    hooks = []

    def _make_k_hook(l_idx: int):
        def _hk(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            cur_k[l_idx] = inputs[0].detach()  # [B, T, 6144]
        return _hk

    def _final_h_hook(_mod: Any, _inputs: Any, output: Any) -> None:
        h = output[0] if isinstance(output, tuple) else output
        cur_h_final.clear()
        cur_h_final.append(h.detach())  # [B, T, 2048]

    for l in target_layers:
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_k_hook(l)))
    hooks.append(model.model.layers[-1].register_forward_hook(_final_h_hook))

    rng = random.Random(123)
    n_div = 0
    n_anchor = 0
    n_total_tc_toks = 0

    try:
        for b_start in range(0, len(tokenized_turns), batch_size):
            batch = tokenized_turns[b_start : b_start + batch_size]
            max_len = max(len(x[0]) for x in batch)
            B = len(batch)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long)
            for bi, (ids, _) in enumerate(batch):
                L = len(ids)
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, :L] = 1

            base_out = model.model(
                input_ids=input_ids.to(device),
                attention_mask=attn_mask.to(device),
                use_cache=False,
            )
            h_normed = base_out.last_hidden_state  # [B, T, 2048] (already post-model.norm)
            h_fin = cur_h_final[0]  # [B, T, 2048] (pre-model.norm)

            for bi, (ids, p_len) in enumerate(batch):
                L = len(ids)
                # Compute lm_head logits ONLY on the ~25 tool_call positions (saves 3+ GB VRAM!)
                tc_logits = model.lm_head(h_normed[bi, p_len - 1 : L - 1])  # [T_tc, V]
                for idx_tc, pos in enumerate(range(p_len - 1, L - 1)):
                    n_total_tc_toks += 1
                    t_pos = ids[pos + 1]
                    l_pos = tc_logits[idx_tc]
                    t_pred = int(l_pos.argmax().item())
                    if t_pred != t_pos:
                        v_star = wsp.compute_logit_push_target(
                            h_final=h_fin[bi, pos],
                            lm_head_weight=lm_head_w,
                            final_norm_weight=final_norm_w,
                            pos_token_id=t_pos,
                            neg_token_id=t_pred,
                            logits_vec=l_pos,
                            target_margin=target_margin,
                            max_delta_margin=max_delta_margin,
                            alpha=1.0,
                            max_rel_norm=max_rel_norm,
                            top_k_neg=top_k_neg,
                        )
                        V_buf.append(v_star)
                        for l in target_layers:
                            K_buf[l].append(cur_k[l][bi, pos].to(device="cpu", dtype=torch.float32))
                        n_div += 1
                    elif include_anchor_frac > 0.0 and rng.random() < include_anchor_frac:
                        V_buf.append(torch.zeros(h_fin.shape[-1], dtype=torch.float32))
                        for l in target_layers:
                            K_buf[l].append(cur_k[l][bi, pos].to(device="cpu", dtype=torch.float32))
                        n_anchor += 1

                    if len(V_buf) >= max_tokens_total:
                        break
                if len(V_buf) >= max_tokens_total:
                    break
            if len(V_buf) >= max_tokens_total:
                break
    finally:
        for hk in hooks:
            hk.remove()

    K_mat = {l: torch.stack(K_buf[l], dim=1) for l in target_layers}  # [6144, N]
    V_mat = torch.stack(V_buf, dim=1)  # [2048, N]
    stats = {
        "n_div": n_div,
        "n_anchor": n_anchor,
        "n_total_tc_toks": n_total_tc_toks,
        "token_acc_before": round(1.0 - n_div / max(1, n_total_tc_toks), 4),
    }
    return K_mat, V_mat, stats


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
        "bg_top1_ratio": round(bg.get("strategic_metrics", {}).get("mean_play_score_ratio", 0.0), 4),
        "fr_blinds": round(fr.get("skill", {}).get("mean_blinds_beaten", 0.0), 4),
        "fr_ante": round(fr.get("skill", {}).get("mean_ante", 0.0), 4),
        "fr_legal": round(fr.get("tool_use", {}).get("legal_action_rate", 0.0), 4),
        "fr_win": round(fr.get("skill", {}).get("win_rate", 0.0), 4),
        "fr_errors": fr.get("tool_use", {}).get("illegal_detail_breakdown", {}),
        "fr_shop_actions": fr.get("phase_breakdown", {}).get("shop", {}).get("legal_actions", {}),
        "fr_blind_actions": fr.get("phase_breakdown", {}).get("blind_select", {}).get("legal_actions", {}),
        "fr_hand_actions": fr.get("phase_breakdown", {}).get("selecting_hand", {}).get("legal_actions", {}),
    }
    print(
        f"  >>> [{label}] PPL={row['neutral_ppl']:.3f} KL={row['neutral_kl']:.5f} "
        f"| BG clear={100*row['bg_clear']:.1f}% clean={100*row['bg_clean']:.1f}% legal={100*row['bg_legal']:.1f}% "
        f"| FR blinds={row['fr_blinds']:.2f} ante={row['fr_ante']:.2f} legal={100*row['fr_legal']:.1f}%",
        flush=True,
    )
    return row


def main() -> None:
    print("[exp3] Loading Qwen/Qwen3.5-2B in BF16...", flush=True)
    model, tokenizer = eh.load_qwen_model()
    store = wsp.BaseWeightStore(model, layers=list(range(12, 24)))
    ns_cache = wsp.build_or_load_nullspace(model, tokenizer, NULLSPACE_CACHE_PATH)
    runner = eh.InMemoryQwenRunner(model, tokenizer, greedy=True)

    turns = load_cal_turns(CAL_JSONL_PATH, max_per_phase=160, seed=42)
    tokenized = pretokenize_turns(tokenizer, runner, turns)
    print(f"[exp3] Pretokenized {len(tokenized)} turns", flush=True)

    all_layers = [15, 16, 17, 18, 19, 20, 21, 22, 23]

    # Single batched extraction on Stock for simultaneous configs
    t0 = time.perf_counter()
    K_stock, V_stock, st0 = extract_oracle_kv_batched(
        model, tokenizer, tokenized, all_layers, batch_size=4, include_anchor_frac=0.08, max_tokens_total=5500
    )
    print(f"[exp3] Stock extraction ({time.perf_counter()-t0:.1f}s): {st0}", flush=True)

    results_log: list[dict[str, Any]] = []
    best_score = -1.0
    best_deltas: dict[str, torch.Tensor] | None = None
    best_label = ""

    # ------------------------------------------------------------------
    # Part 1: Simultaneous Multi-Layer AlphaEdit Sweep
    # ------------------------------------------------------------------
    configs = [
        # (name, layers, lam_ratio, alpha_total, tau)
        ("exp3_sim_L16_22_lam02_a12", [16, 18, 20, 22], 0.20, 1.2, 0.90),
        ("exp3_sim_L16_23_lam015_a14", [16, 17, 18, 19, 20, 21, 22, 23], 0.15, 1.4, 0.90),
        ("exp3_sim_L15_23_lam01_a16", [15, 16, 17, 18, 19, 20, 21, 22, 23], 0.10, 1.6, 0.90),
        ("exp3_sim_L15_23_lam005_a18_t85", [15, 16, 17, 18, 19, 20, 21, 22, 23], 0.05, 1.8, 0.85),
    ]

    for tag, layers, lam_ratio, alpha_total, tau in configs:
        print(f"\n=== {tag} ===", flush=True)
        # Linearly increasing layer weights (later layers carry slightly more logit-push load)
        raw_w = [1.0 + 0.25 * i for i in range(len(layers))]
        w_sum = sum(raw_w)
        deltas: dict[str, torch.Tensor] = {}
        for l, rw in zip(layers, raw_w):
            share = alpha_total * (rw / w_sum)
            U_m = wsp.get_U_m(ns_cache, l, tau=tau)
            dW = wsp.alphaedit_closed_form_write(
                K_stock[l], share * V_stock, U_m=U_m, lam_ratio=lam_ratio, device="cuda"
            )
            deltas[f"model.layers.{l}.mlp.down_proj.weight"] = dW

        rel = store.apply_deltas(model, deltas, restore_first=True)
        np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
        print(
            f"  [{tag}] max_rel={max(rel.values()):.4f} | PPL={np_check['perplexity']:.3f} "
            f"| KL={np_check['mean_kl_from_stock']:.5f}",
            flush=True,
        )
        if np_check["perplexity"] > 8.678 * 1.10 or (np_check["mean_kl_from_stock"] or 0.0) > 0.10:
            print(f"  [{tag}] SKIPPED: exceeded neutral_ppl/KL kill gate", flush=True)
            continue

        res = eh.evaluate_model(model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
        row = summarize_eval(tag, res)
        row["max_rel_norm"] = round(max(rel.values()), 5)
        results_log.append(row)
        sc = row["fr_blinds"] + 2.0 * row["bg_clear"] + 0.5 * row["fr_legal"]
        if sc > best_score:
            best_score = sc
            best_deltas = deltas
            best_label = tag

    # ------------------------------------------------------------------
    # Part 2: Sequential Bottom-Up Multi-Layer AlphaEdit (Zero Overshoot)
    # ------------------------------------------------------------------
    seq_tokenized = tokenized[:320]
    for seq_tag, seq_layers, lam_ratio, step_alpha, tau in [
        ("exp3_seq_L16_22_lam015_sa050", [16, 18, 20, 22], 0.15, 0.50, 0.90),
        ("exp3_seq_L16_23_lam01_sa045", [16, 19, 21, 22, 23], 0.10, 0.45, 0.90),
    ]:
        print(f"\n=== {seq_tag} (Sequential Bottom-Up on {len(seq_tokenized)} turns) ===", flush=True)
        store.restore(model)
        seq_deltas: dict[str, torch.Tensor] = {}
        for l in seq_layers:
            K_cur, V_cur, st_cur = extract_oracle_kv_batched(
                model, tokenizer, seq_tokenized, [l], batch_size=4, include_anchor_frac=0.08, max_tokens_total=4000
            )
            U_m = wsp.get_U_m(ns_cache, l, tau=tau)
            dW = wsp.alphaedit_closed_form_write(
                K_cur[l], step_alpha * V_cur, U_m=U_m, lam_ratio=lam_ratio, device="cuda"
            )
            seq_deltas[f"model.layers.{l}.mlp.down_proj.weight"] = dW
            store.apply_deltas(model, seq_deltas, restore_first=True)
            print(f"    -> committed L{l}: token_acc_before={st_cur['token_acc_before']:.4f}, n_div={st_cur['n_div']}", flush=True)

        np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
        print(f"  [{seq_tag}] PPL={np_check['perplexity']:.3f} | KL={np_check['mean_kl_from_stock']:.5f}", flush=True)
        if np_check["perplexity"] > 8.678 * 1.10 or (np_check["mean_kl_from_stock"] or 0.0) > 0.10:
            print(f"  [{seq_tag}] SKIPPED: exceeded kill gate", flush=True)
            continue

        res = eh.evaluate_model(model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
        row = summarize_eval(seq_tag, res)
        results_log.append(row)
        sc = row["fr_blinds"] + 2.0 * row["bg_clear"] + 0.5 * row["fr_legal"]
        if sc > best_score:
            best_score = sc
            best_deltas = seq_deltas
            best_label = seq_tag

    store.restore(model)
    out_path = RESULTS_DIR / "exp3_alphaedit_oracle_fast.json"
    out_path.write_text(json.dumps(results_log, indent=2), encoding="utf-8")
    if best_deltas is not None:
        wsp.save_deltas_compact(best_deltas, CACHE_DIR / "best_exp3_delta.pt", {"label": best_label})
    print(f"\n[exp3] Saved Exp 3 results to {out_path} (best={best_label})", flush=True)


if __name__ == "__main__":
    main()

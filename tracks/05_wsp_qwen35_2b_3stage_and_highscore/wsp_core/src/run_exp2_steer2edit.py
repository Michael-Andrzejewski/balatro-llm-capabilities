"""Exp 2: Steer2Edit Context-Distillation Folding on Qwen/Qwen3.5-2B (0 SGD, 0 extra params).

Batched (`bs=8`) implementation for fast iteration (~15s per extraction pass).
Folds teacher-prompt residual shifts dH_l = H_cond,l - H_bare,l into L14..L22
mlp.down_proj (and tests attention writers o_proj / out_proj) via null-space
AlphaEdit so the bare-prompted 2B model executes exp12's strategy natively.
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

EXP12_PLAYBOOK = (
    "\n\nSTRATEGIC PLAYBOOK (strictly follow):\n"
    "1. NEVER skip blinds: in blind_select, always call select_blind. NEVER sell your jokers in blind_select.\n"
    "2. NEVER skip packs: in pack_opening, always call pick_pack on the best card (Mercury/Uranus/strong Joker).\n"
    "3. In selecting_hand: ALWAYS copy the EXACT card indices from TOP PLAYS (exact) 1) — never output [0,1,2,3,4,5,6,7]. "
    "If [CLEARS] appears in TOP PLAYS, immediately play_hand those exact indices. "
    "In Ante 1-3, if best play is weak and Discards > 0, discard 3-5 non-scoring junk cards.\n"
    "4. In shop: ONLY call tools listed in LEGAL TOOLS. If buy_card is not legal or unaffordable, call open_booster "
    "(if affordable) or next_round. Prioritize Mercury (Pair), Uranus (Two Pair), econ Tarots (Hermit, Temperance), "
    "and strong Jokers (Card Sharp, Cavendish, The Duo, Supernova, Green Joker, Stuntman, Abstract, Raised Fist, "
    "Blue Joker, Spare Trousers, Gros Michel, Jolly, Ramen, Banner, Blueprint). Open Buffoon/Celestial/Arcana boosters. "
    "Only reroll if Money >= $30 (keep $25 interest floor); otherwise call next_round.\n"
)


def load_balanced_cal_turns(jsonl_path: Path, max_per_phase: int = 80, seed: int = 42) -> list[dict[str, Any]]:
    by_phase: dict[str, list[dict[str, Any]]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert int(rec["seed"]) < 10000, f"Leakage detected: seed={rec['seed']}"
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
    print(f"[exp2] Loaded {len(selected)} balanced cal turns: {counts}", flush=True)
    return selected


def format_chat(tokenizer: Any, system_text: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _get_decision_positions(tokenizer: Any, prompt_str: str, tc_str: str) -> tuple[list[int], list[int]]:
    """Return (full_token_ids, decision_pos_indices) in a SINGLE forward pass per turn!
    Decision positions:
      - p_len - 1 (generation boundary right before <tool_call>)
      - token right after '{"name": "' (tool-name decision)
      - token right after '"cards": [' or '"index": ' (argument decision)
    """
    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(prompt_str + tc_str, add_special_tokens=False)["input_ids"]
    p_len = len(p_ids)
    positions = [p_len - 1]

    for marker in ('{"name": "', '"cards": [', '"index": '):
        idx = tc_str.find(marker)
        if idx != -1:
            pref_ids = tokenizer(prompt_str + tc_str[: idx + len(marker)], add_special_tokens=False)["input_ids"]
            pos = len(pref_ids) - 1
            if 0 <= pos < len(full_ids) and pos not in positions:
                positions.append(pos)
    return full_ids, positions


@torch.inference_mode()
def extract_batched_states(
    model: Any,
    tokenizer: Any,
    items: list[tuple[list[int], list[int]]],
    layers: list[int],
    capture_k_down: bool = False,
    capture_k_attn: bool = False,
    batch_size: int = 4,
    device: str = "cuda",
) -> dict[str, dict[int, torch.Tensor]]:
    """Single batched forward pass per turn extracting H_l (and optionally K_down_l, K_attn_l)
    at all decision positions simultaneously!"""
    pad_id = tokenizer.pad_token_id
    H_buf: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    Kd_buf: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    Ka_buf: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    cur_h: dict[int, torch.Tensor] = {}
    cur_kd: dict[int, torch.Tensor] = {}
    cur_ka: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_h(l_idx: int):
        def _hk(_m: Any, _in: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            cur_h[l_idx] = h.detach()
        return _hk

    def _make_kd(l_idx: int):
        def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            cur_kd[l_idx] = inp[0].detach()
        return _hk

    def _make_ka(l_idx: int):
        def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            cur_ka[l_idx] = inp[0].detach()
        return _hk

    for l in layers:
        hooks.append(model.model.layers[l].register_forward_hook(_make_h(l)))
        if capture_k_down:
            hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_kd(l)))
        if capture_k_attn:
            mod = model.model.layers[l].self_attn.o_proj if l in wsp.GQA_LAYERS else model.model.layers[l].linear_attn.out_proj
            hooks.append(mod.register_forward_pre_hook(_make_ka(l)))

    try:
        for b0 in range(0, len(items), batch_size):
            batch = items[b0 : b0 + batch_size]
            max_len = max(len(x[0]) for x in batch)
            B = len(batch)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long)
            for bi, (ids, _) in enumerate(batch):
                L = len(ids)
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, :L] = 1

            _ = model.model(input_ids=input_ids.to(device), attention_mask=attn_mask.to(device), use_cache=False)

            for bi, (_, pos_list) in enumerate(batch):
                for pos in pos_list:
                    for l in layers:
                        H_buf[l].append(cur_h[l][bi, pos].to(device="cpu", dtype=torch.float32))
                        if capture_k_down:
                            Kd_buf[l].append(cur_kd[l][bi, pos].to(device="cpu", dtype=torch.float32))
                        if capture_k_attn:
                            Ka_buf[l].append(cur_ka[l][bi, pos].to(device="cpu", dtype=torch.float32))
    finally:
        for hk in hooks:
            hk.remove()

    out: dict[str, dict[int, torch.Tensor]] = {"H": {l: torch.stack(H_buf[l], dim=1) for l in layers}}
    if capture_k_down:
        out["Kd"] = {l: torch.stack(Kd_buf[l], dim=1) for l in layers}
    if capture_k_attn:
        out["Ka"] = {l: torch.stack(Ka_buf[l], dim=1) for l in layers}
    return out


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
    print("[exp2] Loading Qwen/Qwen3.5-2B in BF16...", flush=True)
    model, tokenizer = eh.load_qwen_model()
    store = wsp.BaseWeightStore(model, layers=list(range(12, 24)))
    ns_cache = wsp.build_or_load_nullspace(model, tokenizer, NULLSPACE_CACHE_PATH)

    turns = load_balanced_cal_turns(CAL_JSONL_PATH, max_per_phase=50, seed=42)
    layers = [14, 16, 18, 20, 22]

    # Pretokenize bare, playbook, and oracle-hint turns (single forward pass per turn!)
    bare_items = [
        _get_decision_positions(tokenizer, format_chat(tokenizer, eh.SYSTEM_PROMPT, r["prompt_text"]), r["target_tool_call"])
        for r in turns
    ]
    pb_items = [
        _get_decision_positions(
            tokenizer, format_chat(tokenizer, eh.SYSTEM_PROMPT + EXP12_PLAYBOOK, r["prompt_text"]), r["target_tool_call"]
        )
        for r in turns
    ]
    hint_items = [
        _get_decision_positions(
            tokenizer,
            format_chat(
                tokenizer,
                eh.SYSTEM_PROMPT + EXP12_PLAYBOOK + f"\n\nORACLE HINT: Exact optimal action:\n{r['target_tool_call']}\n",
                r["prompt_text"],
            ),
            r["target_tool_call"],
        )
        for r in turns
    ]

    t0 = time.perf_counter()
    bare_data = extract_batched_states(model, tokenizer, bare_items, layers, capture_k_down=True, capture_k_attn=True)
    pb_data = extract_batched_states(model, tokenizer, pb_items, layers)
    hint_data = extract_batched_states(model, tokenizer, hint_items, layers)
    print(
        f"[exp2] Extracted bare + playbook + oracle-hint ({bare_data['H'][20].shape[1]} decision tokens) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    results_log: list[dict[str, Any]] = []
    best_score = -1.0
    best_deltas: dict[str, torch.Tensor] | None = None
    best_label = ""

    # 1. Simultaneous & Sequential Steer2Edit on Playbook (WSP-B) and Oracle-Hint (WSP-B+)
    for mode_name, H_cond in [("playbook", pb_data["H"]), ("oracle_hint", hint_data["H"])]:
        # A) Fast simultaneous multi-layer folding (with conservative per-layer alpha)
        for alpha, lam_ratio, also_attn in [
            (0.25, 0.30, False),
            (0.40, 0.20, False),
            (0.30, 0.30, True),
        ]:
            if mode_name == "oracle_hint" and also_attn:
                continue
            tag = f"exp2_{mode_name}_sim_a{alpha}_lam{lam_ratio}{'_attn' if also_attn else ''}"
            print(f"\n=== {tag} ===", flush=True)
            deltas: dict[str, torch.Tensor] = {}
            for l in layers:
                dH = H_cond[l] - bare_data["H"][l]
                U_m = wsp.get_U_m(ns_cache, l, tau=0.90)
                mlp_share = 0.7 if also_attn else 1.0
                deltas[f"model.layers.{l}.mlp.down_proj.weight"] = wsp.alphaedit_closed_form_write(
                    bare_data["Kd"][l], (alpha * mlp_share) * dH, U_m=U_m, lam_ratio=lam_ratio, device="cuda"
                )
                if also_attn:
                    B_l = wsp.get_benign_basis(ns_cache, l, k_b=64)
                    deltas[f"model.layers.{l}.{wsp.get_attn_writer_name(l)}.weight"] = wsp.alphaedit_closed_form_write(
                        bare_data["Ka"][l], (alpha * 0.3) * dH, U_m=B_l, lam_ratio=0.5, device="cuda"
                    )

            rel = store.apply_deltas(model, deltas, restore_first=True)
            np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
            print(
                f"  [{tag}] max_rel={max(rel.values()):.4f} | PPL={np_check['perplexity']:.3f} | KL={np_check['mean_kl_from_stock']:.5f}",
                flush=True,
            )
            if np_check["perplexity"] > 8.678 * 1.12 or (np_check["mean_kl_from_stock"] or 0.0) > 0.12:
                print(f"  [{tag}] SKIPPED: exceeded kill gate", flush=True)
                continue
            res = eh.evaluate_model(model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
            row = summarize_eval(tag, res)
            results_log.append(row)
            sc = row["fr_blinds"] + 2.0 * row["bg_clear"] + 0.5 * row["fr_legal"]
            if sc > best_score:
                best_score = sc
                best_deltas = deltas
                best_label = tag

        # B) Sequential bottom-up folding (1 batched pass per layer -> ~10s per layer)
        tag = f"exp2_{mode_name}_seq_a0.5_lam0.25"
        print(f"\n=== {tag} ===", flush=True)
        store.restore(model)
        seq_deltas: dict[str, torch.Tensor] = {}
        for l in layers:
            cur_bare = extract_batched_states(model, tokenizer, bare_items, [l], capture_k_down=True)
            dH_rem = H_cond[l] - cur_bare["H"][l]
            U_m = wsp.get_U_m(ns_cache, l, tau=0.90)
            seq_deltas[f"model.layers.{l}.mlp.down_proj.weight"] = wsp.alphaedit_closed_form_write(
                cur_bare["Kd"][l], 0.5 * dH_rem, U_m=U_m, lam_ratio=0.25, device="cuda"
            )
            store.apply_deltas(model, seq_deltas, restore_first=True)

        np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
        print(f"  [{tag}] PPL={np_check['perplexity']:.3f} | KL={np_check['mean_kl_from_stock']:.5f}", flush=True)
        if np_check["perplexity"] <= 8.678 * 1.12 and (np_check["mean_kl_from_stock"] or 0.0) <= 0.12:
            res = eh.evaluate_model(model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
            row = summarize_eval(tag, res)
            results_log.append(row)
            sc = row["fr_blinds"] + 2.0 * row["bg_clear"] + 0.5 * row["fr_legal"]
            if sc > best_score:
                best_score = sc
                best_deltas = seq_deltas
                best_label = tag

    store.restore(model)
    out_path = RESULTS_DIR / "exp2_steer2edit_fast.json"
    out_path.write_text(json.dumps(results_log, indent=2), encoding="utf-8")
    if best_deltas is not None:
        wsp.save_deltas_compact(best_deltas, CACHE_DIR / "best_exp2_delta.pt", {"label": best_label})
    print(f"\n[exp2] Saved Exp 2 results to {out_path} (best={best_label})", flush=True)


if __name__ == "__main__":
    main()

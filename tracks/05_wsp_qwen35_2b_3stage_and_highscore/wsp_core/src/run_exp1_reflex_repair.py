"""Exp 1: Pure-WSP Failure-Reflex Repair on Qwen/Qwen3.5-2B (0 SGD, 0 extra params).

Targets the exact P0/P1 defects from results/stock_2b_autopsy.md using strictly
disjoint calibration seeds (1..40 for blind_gym, 1..15 for full_run):
  - I1: `[0, 1, 2, ...]` counting reflex in `selecting_hand` -> copy TOP PLAYS (exact) 1)
  - I2: Illegal/unaffordable `buy_card(0)` in `shop` -> `open_booster` (if affordable) or `next_round`
  - I3: `unknown_tool:blind_select` and `sell_card(jokers, 0)` in `blind_select` -> `select_blind`

Tests:
  - Exp 1A: Purified Projected Orthogonalization (WSP-A) on L16..L22 writers
  - Exp 1B: Sequential Null-Space AlphaEdit Reflex Repair on L16..L22 mlp.down_proj
  - Exp 1C: Combined Exp 1A + Exp 1B (if complementary)
"""

from __future__ import annotations

import json
import re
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
REF_LOGITS_PATH = RESULTS_DIR / "stock_2b_neutral_ref.pt"
NULLSPACE_CACHE_PATH = CACHE_DIR / "nullspace_L12_L23.pt"
EXP1_CAL_PATH = CACHE_DIR / "exp1_cal_pairs.json"


def _make_tool_call_str(name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments})
    return f"<tool_call>\n{payload}\n</tool_call>"


def _extract_affordable_booster_idx(obs: str) -> int | None:
    """Return first affordable booster index if open_booster is legal in obs."""
    if "open_booster" not in obs:
        return None
    m_money = re.search(r"Money:\s*\$(\d+)", obs)
    if not m_money:
        return None
    dollars = int(m_money.group(1))
    m_boost = re.search(r"BOOSTERS:\s*(.+)", obs)
    if not m_boost or "empty" in m_boost.group(1):
        return None
    # e.g. [0] Buffoon Pack ($4); [1] Celestial Pack ($4)
    for m in re.finditer(r"\[(\d+)\]\s*([^\($]+?)\s*\(\$(\d+)\)", m_boost.group(1)):
        idx = int(m.group(1))
        cost = int(m.group(3))
        if cost <= dollars:
            return idx
    return None


def collect_exp1_calibration_pairs(
    runner: eh.InMemoryQwenRunner,
    cache_path: Path = EXP1_CAL_PATH,
    force_rebuild: bool = False,
) -> list[dict[str, Any]]:
    """Collect Stock 2B failure & clean reference pairs on DISJOINT seeds 1..40 (NEVER 10000+)."""
    if cache_path.exists() and not force_rebuild:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("[exp1] Collecting disjoint calibration trajectories (seeds 1..40 blind_gym, 1..16 full_run)...", flush=True)
    pairs: list[dict[str, Any]] = []

    def _run_suite(mode: str, n_eps: int, seed_start: int) -> None:
        bs = 8
        for b_start in range(0, n_eps, bs):
            b_end = min(n_eps, b_start + bs)
            seeds = [seed_start + b_start + i for i in range(b_end - b_start)]
            envs = [eh.BalatroSkillEnv(mode=mode, invalid_action_mode="fallback") for _ in seeds]
            obs_list = [env.reset(s) for env, s in zip(envs, seeds)]
            while True:
                active = [i for i, e in enumerate(envs) if not e.done]
                if not active:
                    break
                batch_obs = [obs_list[i] for i in active]
                texts, _, _ = runner.generate_batch(batch_obs)
                for idx, txt in zip(active, texts):
                    env = envs[idx]
                    g = env.game
                    assert g is not None
                    phase = str(g.phase)
                    obs = obs_list[idx]
                    out = env.step(txt)
                    obs_list[idx] = out.observation
                    p = out.parse

                    if phase == "selecting_hand":
                        top_plays = eh._parse_top_plays_from_obs(obs)
                        if not top_plays:
                            continue
                        top1_cards = list(top_plays[0]["cards"])
                        target_tc = _make_tool_call_str("play_hand", {"cards": top1_cards})
                        is_bad = False
                        if not p.legal_ok:
                            is_bad = True
                        elif p.tool_name == "play_hand":
                            played = list(getattr(p.action, "card_indices", []))
                            if sorted(played) != sorted(top1_cards):
                                is_bad = True
                        pairs.append(
                            {
                                "category": "I1_hand_copy",
                                "is_failure": is_bad,
                                "phase": phase,
                                "seed": seeds[idx],
                                "obs": obs,
                                "stock_output": txt.strip(),
                                "target_tool_call": target_tc,
                            }
                        )

                    elif phase == "shop":
                        # Check illegal buy_card or valid shop exit/booster
                        legal_line = ""
                        for line in obs.splitlines():
                            if line.startswith("LEGAL TOOLS:"):
                                legal_line = line
                                break
                        buy_legal = "buy_card" in legal_line
                        if not p.legal_ok and p.tool_name == "buy_card":
                            b_idx = _extract_affordable_booster_idx(obs)
                            if b_idx is not None:
                                target_tc = _make_tool_call_str("open_booster", {"index": b_idx})
                            else:
                                target_tc = _make_tool_call_str("next_round", {})
                            pairs.append(
                                {
                                    "category": "I2_shop_illegal_buy",
                                    "is_failure": True,
                                    "phase": phase,
                                    "seed": seeds[idx],
                                    "obs": obs,
                                    "stock_output": txt.strip(),
                                    "target_tool_call": target_tc,
                                }
                            )
                        elif not buy_legal and p.legal_ok:
                            pairs.append(
                                {
                                    "category": "I2_shop_illegal_buy",
                                    "is_failure": False,
                                    "phase": phase,
                                    "seed": seeds[idx],
                                    "obs": obs,
                                    "stock_output": txt.strip(),
                                    "target_tool_call": txt.strip(),
                                }
                            )
                        elif p.legal_ok and p.tool_name == "buy_card":
                            # Also add booster-opening examples when booster is affordable & money low
                            b_idx = _extract_affordable_booster_idx(obs)
                            if b_idx is not None and "SHOP CARDS: empty" in obs:
                                target_tc = _make_tool_call_str("open_booster", {"index": b_idx})
                                pairs.append(
                                    {
                                        "category": "I2_shop_illegal_buy",
                                        "is_failure": True,
                                        "phase": phase,
                                        "seed": seeds[idx],
                                        "obs": obs,
                                        "stock_output": txt.strip(),
                                        "target_tool_call": target_tc,
                                    }
                                )

                    elif phase == "blind_select":
                        target_tc = _make_tool_call_str("select_blind", {})
                        is_bad = (not p.legal_ok) or (p.tool_name in ("sell_card", "skip_blind"))
                        pairs.append(
                            {
                                "category": "I3_blind_select",
                                "is_failure": is_bad,
                                "phase": phase,
                                "seed": seeds[idx],
                                "obs": obs,
                                "stock_output": txt.strip(),
                                "target_tool_call": target_tc,
                            }
                        )

    _run_suite("blind_gym", n_eps=32, seed_start=1)
    _run_suite("full_run", n_eps=16, seed_start=1)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(pairs), encoding="utf-8")
    n_fail = sum(1 for x in pairs if x["is_failure"])
    by_cat = {}
    for x in pairs:
        k = f"{x['category']}:{'fail' if x['is_failure'] else 'ok'}"
        by_cat[k] = by_cat.get(k, 0) + 1
    print(f"[exp1] Collected {len(pairs)} pairs ({n_fail} failures) in {time.perf_counter()-t0:.1f}s: {by_cat}", flush=True)
    return pairs


@torch.inference_mode()
def extract_diverging_token_data(
    model: Any,
    tokenizer: Any,
    runner: eh.InMemoryQwenRunner,
    pairs: list[dict[str, Any]],
    target_layers: list[int],
    device: str = "cuda",
    max_per_cat: int = 120,
) -> dict[str, Any]:
    """Single teacher-forced pass per failure pair to extract:
      - Exact diverging token positions inside `target_tool_call` where argmax(logits) != target_tok
      - K_l [6144, N_div] inputs to mlp.down_proj at each layer
      - V_star [2048, N_div] exact RMSNorm-adjusted logit-push targets
      - Contrast residual vectors H_fail[l] vs H_ok[l] for Projected Orthogonalization (Exp 1A)
    """
    lm_head_w = model.lm_head.weight.detach()
    final_norm_w = model.model.norm.weight.detach()

    # Cap per category to stay balanced
    fail_by_cat: dict[str, list[dict[str, Any]]] = {}
    ok_by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in pairs:
        cat = rec["category"]
        if rec["is_failure"]:
            fail_by_cat.setdefault(cat, []).append(rec)
        else:
            ok_by_cat.setdefault(cat, []).append(rec)

    selected_fails: list[dict[str, Any]] = []
    selected_oks: list[dict[str, Any]] = []
    for cat, items in fail_by_cat.items():
        selected_fails.extend(items[:max_per_cat])
    for cat, items in ok_by_cat.items():
        selected_oks.extend(items[: min(max_per_cat, 64)])

    K_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in target_layers}
    V_star_list: list[torch.Tensor] = []
    H_fail_by_cat: dict[str, dict[int, list[torch.Tensor]]] = {
        cat: {l: [] for l in target_layers} for cat in fail_by_cat
    }
    H_ok_by_cat: dict[str, dict[int, list[torch.Tensor]]] = {
        cat: {l: [] for l in target_layers} for cat in fail_by_cat
    }

    # Capture hooks
    cur_k: dict[int, torch.Tensor] = {}
    cur_h: dict[int, torch.Tensor] = {}
    cur_h_final: list[torch.Tensor] = []

    hooks = []

    def _make_k_hook(l_idx: int):
        def _hk(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            cur_k[l_idx] = inputs[0].detach()  # [1, T, 6144]
        return _hk

    def _make_h_hook(l_idx: int):
        def _hk(_mod: Any, _inputs: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            cur_h[l_idx] = h.detach()  # [1, T, 2048]
        return _hk

    def _final_h_hook(_mod: Any, _inputs: Any, output: Any) -> None:
        h = output[0] if isinstance(output, tuple) else output
        cur_h_final.clear()
        cur_h_final.append(h.detach())

    for l in target_layers:
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_k_hook(l)))
        hooks.append(model.model.layers[l].register_forward_hook(_make_h_hook(l)))
    hooks.append(model.model.layers[-1].register_forward_hook(_final_h_hook))

    n_div_tokens = 0
    try:
        # 1. Process failure examples -> collect K_l, V_star, and H_fail
        for rec in selected_fails:
            prompt_str = runner.format_prompt(rec["obs"])
            full_str = prompt_str + rec["target_tool_call"]
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(full_str, return_tensors="pt", add_special_tokens=False).to(device)
            input_ids = full_enc["input_ids"]
            p_len = len(prompt_ids)
            if input_ids.shape[1] <= p_len + 1:
                continue

            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0]  # [T, V]
            h_fin = cur_h_final[0][0]  # [T, 2048]

            # Check every token position predicting the target_tool_call
            first_div_recorded = False
            for pos in range(p_len - 1, input_ids.shape[1] - 1):
                target_tok = int(input_ids[0, pos + 1].item())
                pred_tok = int(logits[pos].argmax().item())
                if pred_tok != target_tok:
                    v_star = wsp.compute_logit_push_target(
                        h_final=h_fin[pos],
                        lm_head_weight=lm_head_w,
                        final_norm_weight=final_norm_w,
                        pos_token_id=target_tok,
                        neg_token_id=pred_tok,
                        logits_vec=logits[pos],
                        target_margin=4.0,
                        max_delta_margin=8.0,
                        alpha=1.0,
                        max_rel_norm=0.18,
                        top_k_neg=3,
                    )
                    V_star_list.append(v_star)
                    for l in target_layers:
                        K_by_layer[l].append(cur_k[l][0, pos].to(device="cpu", dtype=torch.float32))
                    n_div_tokens += 1
                    if not first_div_recorded:
                        cat = rec["category"]
                        for l in target_layers:
                            H_fail_by_cat[cat][l].append(cur_h[l][0, pos].to(device="cpu", dtype=torch.float32))
                        first_div_recorded = True

        # 2. Process clean examples -> collect H_ok at first argument/tool token
        for rec in selected_oks:
            cat = rec["category"]
            if cat not in H_ok_by_cat:
                continue
            prompt_str = runner.format_prompt(rec["obs"])
            full_str = prompt_str + rec["target_tool_call"]
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(full_str, return_tensors="pt", add_special_tokens=False).to(device)
            input_ids = full_enc["input_ids"]
            p_len = len(prompt_ids)
            if input_ids.shape[1] <= p_len + 6:
                continue
            _ = model(input_ids=input_ids, use_cache=False)
            # Sample the tool-name token (~p_len+4) or cards-arg token (~p_len+10)
            sample_pos = min(input_ids.shape[1] - 2, p_len + (10 if cat == "I1_hand_copy" else 4))
            for l in target_layers:
                H_ok_by_cat[cat][l].append(cur_h[l][0, sample_pos].to(device="cpu", dtype=torch.float32))
    finally:
        for hk in hooks:
            hk.remove()

    K_mat = {l: torch.stack(K_by_layer[l], dim=1) for l in target_layers}  # [6144, N]
    V_mat = torch.stack(V_star_list, dim=1)  # [2048, N]
    print(f"[exp1] Extracted {n_div_tokens} exact diverging tokens across {len(selected_fails)} failure states", flush=True)
    return {
        "K": K_mat,
        "V_star": V_mat,
        "H_fail_by_cat": H_fail_by_cat,
        "H_ok_by_cat": H_ok_by_cat,
        "n_div": n_div_tokens,
    }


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
    print("[exp1] Loading Qwen/Qwen3.5-2B in BF16...", flush=True)
    model, tokenizer = eh.load_qwen_model()
    store = wsp.BaseWeightStore(model, layers=list(range(12, 24)))
    ns_cache = wsp.build_or_load_nullspace(model, tokenizer, NULLSPACE_CACHE_PATH)
    runner = eh.InMemoryQwenRunner(model, tokenizer, greedy=True)

    # 1. Collect disjoint calibration pairs (seeds 1..40)
    pairs = collect_exp1_calibration_pairs(runner)

    # 2. Extract diverging tokens + contrast directions
    target_layers = [16, 18, 20, 22]
    data = extract_diverging_token_data(model, tokenizer, runner, pairs, target_layers)

    results_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Exp 1A: Purified Projected Orthogonalization (WSP-A)
    # ------------------------------------------------------------------
    print("\n=== Exp 1A: Purified Projected Orthogonalization (L16, L18, L20, L22) ===", flush=True)
    deltas_1a: dict[str, torch.Tensor] = {}
    for l in [18, 20, 22]:
        raw_dirs: list[torch.Tensor] = []
        for cat in data["H_fail_by_cat"]:
            hf = data["H_fail_by_cat"][cat][l]
            ho = data["H_ok_by_cat"][cat][l]
            if len(hf) >= 4 and len(ho) >= 4:
                r = torch.stack(hf, dim=0).mean(dim=0) - torch.stack(ho, dim=0).mean(dim=0)
                raw_dirs.append(r)
        if not raw_dirs:
            continue
        B_l = wsp.get_benign_basis(ns_cache, l, k_b=32)
        R_perp = wsp.purify_directions(raw_dirs, benign_B=B_l)
        for sub in (f"model.layers.{l}.mlp.down_proj.weight", f"model.layers.{l}.{wsp.get_attn_writer_name(l)}.weight"):
            deltas_1a[sub] = wsp.compute_projected_abliteration_delta(
                store.get_base(sub), R_perp, gamma=0.65, preserve_col_norms=True
            )

    rel_1a = store.apply_deltas(model, deltas_1a, restore_first=True)
    print(f"  [exp1a] Applied to {len(deltas_1a)} tensors, max rel norm={max(rel_1a.values()):.4f}", flush=True)
    res_1a = eh.evaluate_model(
        model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False, verbose=True
    )
    results_log.append(summarize_eval("exp1a_proj_orth_g065", res_1a))

    # ------------------------------------------------------------------
    # Exp 1B: Closed-Form Null-Space AlphaEdit Failure-Reflex Repair
    # ------------------------------------------------------------------
    for lam_ratio, alpha_scale, tau in [
        (0.5, 0.8, 0.90),
        (0.2, 1.0, 0.90),
        (0.1, 1.2, 0.85),
    ]:
        tag = f"exp1b_ae_lam{lam_ratio}_a{alpha_scale}_tau{tau}"
        print(f"\n=== {tag} ===", flush=True)
        store.restore(model)
        # Distribute logit-push target across [16, 18, 20, 22]
        layer_weights = {16: 0.15, 18: 0.25, 20: 0.30, 22: 0.35}
        deltas_1b: dict[str, torch.Tensor] = {}
        for l, w in layer_weights.items():
            U_m = wsp.get_U_m(ns_cache, l, tau=tau)
            K_l = data["K"][l]
            R_l = (w * alpha_scale) * data["V_star"]
            dW = wsp.alphaedit_closed_form_write(K_l, R_l, U_m=U_m, lam_ratio=lam_ratio, device="cuda")
            deltas_1b[f"model.layers.{l}.mlp.down_proj.weight"] = dW

        rel_1b = store.apply_deltas(model, deltas_1b, restore_first=True)
        print(f"  [{tag}] max rel norm={max(rel_1b.values()):.4f}", flush=True)
        # Quick neutral PPL kill-gate check before full eval
        np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
        print(
            f"  [{tag}] neutral_ppl={np_check['perplexity']:.3f} (stock 8.678), "
            f"KL={np_check['mean_kl_from_stock']:.5f}",
            flush=True,
        )
        if np_check["perplexity"] > 8.678 * 1.15 or (np_check["mean_kl_from_stock"] or 0.0) > 0.15:
            print(f"  [{tag}] SKIPPED eval: exceeded kill gate!", flush=True)
            continue
        res_1b = eh.evaluate_model(
            model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False, verbose=True
        )
        results_log.append(summarize_eval(tag, res_1b))

    store.restore(model)
    out_path = RESULTS_DIR / "exp1_reflex_repair_fast.json"
    out_path.write_text(json.dumps(results_log, indent=2), encoding="utf-8")
    print(f"\n[exp1] Saved Exp 1 summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()

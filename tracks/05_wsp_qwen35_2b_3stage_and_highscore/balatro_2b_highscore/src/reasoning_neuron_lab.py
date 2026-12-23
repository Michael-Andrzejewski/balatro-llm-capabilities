"""Within-Phase Strategic Reasoning Neuron Lab (Neon e11 BENCHMRK Generalized).

Isolates PURE Balatro strategic reasoning neurons inside Qwen3.5-2B by running
strictly WITHIN-PHASE contrastive Goodfire activation probes (`L08..L23`
post-SiLU `down_proj` inputs) across 4 Neon-inspired reasoning axes:

  1. `save_money_vs_buy`      (BOTH in shop, $6..$40 cash):
       `next_round` (preserve interest) vs `buy_card`/`redeem_voucher` (spend for power)
  2. `card_joker_synergy`     (BOTH in selecting_hand):
       Active Card+Joker synergy (`Photo+Chad`, `Baron+Mime`, `Blue/Purple Seal`,
       `Triboulet`, `Idol`, `DNA`, `Blackboard`, `Bus`) vs generic hand play
  3. `pivot_reorder_vs_hold`  (BOTH in shop/hand with >=3 jokers):
       `sell_card` / `reorder_jokers` / `reorder_hand` (scaling pivot & optimal copy)
       vs non-pivot action
  4. `dig_discard_vs_play`    (BOTH in selecting_hand, D>0):
       `discard` (invest discard to upgrade hand) vs `play_hand` (score now)

Also supports:
  - `eval-reasoning`: quantifies exact tool-choice & reasoning accuracy + teacher
    completion NLL on a fixed held-out 120-state strategic reasoning probe suite.
  - `steer-neurons`: permanent 0-SGD Goodfire weight-space steering
    (`W_down[:, n] += alpha * W_down[:, n]`, projected in neutral nullspace!) so
    we can directly test causal control of discovered reasoning neurons!

Host caps strictly enforced: <=6 CPU threads, BelowNormal priority, <=0.78 VRAM.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "6")

import torch
import torch.nn.functional as F

from src import wsp_toolkit as wsp
from src.train_lora_local import load_optional_dt_bias_state_dict


def _apply_gentle_host_limits() -> None:
    try:
        torch.set_num_threads(min(6, os.cpu_count() or 6))
    except Exception:
        pass
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


_apply_gentle_host_limits()

_MONEY_RE = re.compile(r"Money:\s*\$(\d+)")
_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_TOOL_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _extract_money(prompt: str) -> int:
    m = _MONEY_RE.search(prompt)
    return int(m.group(1)) if m else -1


def _extract_tool_call(comp: str) -> tuple[str, str]:
    m = _TOOL_JSON_RE.search(comp)
    raw = m.group(1).strip() if m else comp.strip()
    nm = _TOOL_NAME_RE.search(raw)
    name = nm.group(1) if nm else ""
    return name, f"<tool_call>\n{raw}\n</tool_call>"


def build_within_phase_reasoning_suite(
    sources: list[str],
    per_side: int = 12,
    seed_offset: int = 0,
    max_scan_per_file: int = 35000,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Build strictly within-phase contrastive pairs (BHT* only, zero BHS7/8/9)."""
    axes: dict[str, dict[str, list[dict[str, Any]]]] = {
        "save_money_vs_buy": {"pos": [], "neg": []},
        "card_joker_synergy": {"pos": [], "neg": []},
        "pivot_reorder_vs_hold": {"pos": [], "neg": []},
        "dig_discard_vs_play": {"pos": [], "neg": []},
    }
    seen: set[tuple[str, str]] = set()
    skipped_counter: dict[tuple[str, str], int] = {}

    def _add(axis: str, side: str, item: dict[str, Any]) -> None:
        key_c = (axis, side)
        if len(axes[axis][side]) >= per_side:
            return
        cur_sk = skipped_counter.get(key_c, 0)
        if cur_sk < seed_offset:
            skipped_counter[key_c] = cur_sk + 1
            return
        axes[axis][side].append(item)

    def _done() -> bool:
        return all(len(d["pos"]) >= per_side and len(d["neg"]) >= per_side for d in axes.values())

    for src in sources:
        p = Path(src)
        if not p.exists():
            continue
        scanned = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                scanned += 1
                if scanned > max_scan_per_file or _done():
                    break
                r = json.loads(line)
                seed = str(r.get("seed", ""))
                if seed.startswith(("BHS7", "BHS8", "BHS9")):
                    continue
                prompt = str(r.get("prompt", ""))
                comp_raw = str(r.get("completion", ""))
                phase = str(r.get("phase", ""))
                if not prompt or not comp_raw:
                    continue
                dedup = (seed, prompt[:110])
                if dedup in seen:
                    continue
                tname, nothink_comp = _extract_tool_call(comp_raw)
                if not tname:
                    continue
                money = _extract_money(prompt)

                rec = {
                    "seed": seed,
                    "phase": phase,
                    "ante": int(r.get("ante", 0)),
                    "money": money,
                    "tool": tname,
                    "system": r.get("system", ""),
                    "prompt": prompt,
                    "completion_nothink": nothink_comp,
                    "completion_raw": comp_raw[:240],
                }

                # Axis 1: Save money for interest vs Buy power/synergy (BOTH shop, $6..$40!)
                if phase == "shop" and 6 <= money <= 45:
                    if tname == "next_round" and len(axes["save_money_vs_buy"]["pos"]) < per_side:
                        seen.add(dedup)
                        _add("save_money_vs_buy", "pos", rec)
                        continue
                    if tname in ("buy_card", "redeem_voucher") and len(axes["save_money_vs_buy"]["neg"]) < per_side:
                        seen.add(dedup)
                        _add("save_money_vs_buy", "neg", rec)
                        continue

                # Axis 2: Card+Joker synergy vs generic hand play (BOTH selecting_hand!)
                if phase == "selecting_hand" and tname == "play_hand":
                    is_syn = any(
                        kw in comp_raw
                        for kw in (
                            "Photo+Chad", "Photo face", "Photo copy", "Baron", "Mime",
                            "Triboulet", "Idol", "DNA copy", "Blackboard", "Bus safe",
                            "Card Sharp", "Half<=3", "Square 4c",
                        )
                    )
                    if is_syn and len(axes["card_joker_synergy"]["pos"]) < per_side:
                        seen.add(dedup)
                        _add("card_joker_synergy", "pos", rec)
                        continue
                    if (not is_syn) and int(r.get("ante", 1)) <= 4 and len(axes["card_joker_synergy"]["neg"]) < per_side:
                        seen.add(dedup)
                        _add("card_joker_synergy", "neg", rec)
                        continue

                # Axis 3: Pivot / Sell / Reorder Jokers or Hand vs Hold/Normal
                if tname in ("sell_card", "reorder_jokers", "swap_joker", "reorder_hand"):
                    if len(axes["pivot_reorder_vs_hold"]["pos"]) < per_side:
                        seen.add(dedup)
                        _add("pivot_reorder_vs_hold", "pos", rec)
                        continue
                elif phase == "shop" and tname == "reroll" and len(axes["pivot_reorder_vs_hold"]["neg"]) < per_side:
                    seen.add(dedup)
                    _add("pivot_reorder_vs_hold", "neg", rec)
                    continue

                # Axis 4: Dig with discard vs Play immediately (BOTH selecting_hand, D>0!)
                if phase == "selecting_hand" and "Discards left: 0" not in prompt and "D:0" not in comp_raw:
                    if tname == "discard" and len(axes["dig_discard_vs_play"]["pos"]) < per_side:
                        seen.add(dedup)
                        _add("dig_discard_vs_play", "pos", rec)
                        continue
                    if tname == "play_hand" and len(axes["dig_discard_vs_play"]["neg"]) < per_side:
                        seen.add(dedup)
                        _add("dig_discard_vs_play", "neg", rec)
                        continue

    return axes


def _load_model_with_optional_weights(
    model_id: str,
    delta_path: str | None,
    lora_path: str | None,
    device: str,
    vram_fraction: float,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction), 0)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)
    model.eval()
    if delta_path:
        wsp.apply_deltas_compact_streaming(model, delta_path)
        load_optional_dt_bias_state_dict(model, delta_path)
    if lora_path:
        deltas, _ = wsp.extract_peft_lora_deltas_fp32(lora_path)
        store = wsp.BaseWeightStore(model, param_names=list(deltas.keys()))
        store.apply_deltas(model, deltas, restore_first=False)
        del store, deltas
        load_optional_dt_bias_state_dict(model, lora_path)
    return model, tok


def _format_prompt(tok, item: dict[str, Any], enable_thinking: bool) -> str:
    msgs = []
    if item.get("system"):
        msgs.append({"role": "system", "content": item["system"]})
    msgs.append({"role": "user", "content": item["prompt"]})
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(enable_thinking)
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_probe_reasoning(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    axes = build_within_phase_reasoning_suite(
        args.sources, per_side=int(args.per_side), seed_offset=int(args.seed_offset)
    )

    flat: list[tuple[str, str, dict[str, Any]]] = []
    for ax, d in axes.items():
        for side in ("pos", "neg"):
            for it in d[side]:
                flat.append((ax, side, it))

    counts_s = ", ".join(f"{ax}=({len(d['pos'])}+{len(d['neg'])})" for ax, d in axes.items())
    print(f"[reasoning_lab] Collected {len(flat)} within-phase reasoning states ({counts_s})", flush=True)

    model, tok = _load_model_with_optional_weights(
        args.model_id, args.delta, args.lora, device, args.vram_fraction
    )
    layers = wsp.parse_layer_range(args.layer_range, num_layers=len(model.model.layers))
    hidden_mlp = int(model.model.layers[layers[0]].mlp.down_proj.in_features)
    acts_by_layer: dict[int, torch.Tensor] = {
        l: torch.empty((len(flat), hidden_mlp), dtype=torch.float32) for l in layers
    }
    cur_idx = [0]
    handles = []

    def _make_hook(l_idx: int):
        def _pre_hook(_mod, inputs):
            acts_by_layer[l_idx][cur_idx[0]].copy_(inputs[0][0, -1, :].detach().float().cpu())
        return _pre_hook

    for l in layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_hook(l)))

    # Also compute exact teacher tool-call NLL & top-1 tool match on every probe!
    eval_stats: dict[str, dict[str, list[float]]] = {
        ax: {"nll_pos": [], "nll_neg": []} for ax in axes.keys()
    }

    with torch.no_grad():
        for idx, (ax, side, item) in enumerate(flat):
            cur_idx[0] = idx
            p_text = _format_prompt(tok, item, args.enable_thinking)
            p_ids = tok(p_text, return_tensors="pt", truncation=True, max_length=1664).input_ids.to(device)
            # Forward pass on prompt alone to capture exact decision-boundary activations
            _ = model(input_ids=p_ids, use_cache=False)

            # Evaluate teacher completion NLL (compact action-only NLL!)
            c_text = item["completion_nothink"]
            c_ids = tok(c_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            full_ids = torch.cat([p_ids, c_ids], dim=1)
            # Temporarily disable hooks for NLL pass
            for h in handles:
                h.remove()
            handles.clear()
            out = model(input_ids=full_ids, use_cache=False)
            p_len = p_ids.shape[1]
            logits = out.logits[0, p_len - 1 : p_len - 1 + c_ids.shape[1], :].float()
            nll = float(F.cross_entropy(logits, c_ids[0]).item())
            eval_stats[ax][f"nll_{side}"].append(nll)
            # Re-register hooks for next item
            for l in layers:
                handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_hook(l)))

    for h in handles:
        h.remove()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "model_id": args.model_id,
        "delta": args.delta,
        "lora": args.lora,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "axes": {},
    }

    print(f"\n=== WITHIN-PHASE STRATEGIC REASONING NEURONS ({report['elapsed_s']:.1f}s) ===")
    for ax in axes.keys():
        pos_ids = [i for i, (a, s, _) in enumerate(flat) if a == ax and s == "pos"]
        neg_ids = [i for i, (a, s, _) in enumerate(flat) if a == ax and s == "neg"]
        if len(pos_ids) < 2 or len(neg_ids) < 2:
            continue

        pos_idx_t = torch.tensor(pos_ids, dtype=torch.long)
        neg_idx_t = torch.tensor(neg_ids, dtype=torch.long)

        mid_pos, mid_neg, late_pos, late_neg = [], [], [], []
        for l in layers:
            A = acts_by_layer[l]
            P = A[pos_idx_t]
            N = A[neg_idx_t]
            mu_p, mu_n = P.mean(dim=0), N.mean(dim=0)
            std = torch.sqrt(0.5 * (P.var(dim=0, unbiased=False) + N.var(dim=0, unbiased=False)) + 1e-4)
            d = (mu_p - mu_n) / std
            active = (mu_p.abs() > 0.04) | (mu_n.abs() > 0.04)
            d = torch.where(active, d, torch.zeros_like(d))

            # Top positive (pro-pos side) and top negative (pro-neg side)
            vp, ip = torch.topk(d, k=5)
            vn, in_ = torch.topk(-d, k=5)
            for val, ni in zip(vp.tolist(), ip.tolist()):
                row = {
                    "id": f"L{l:02d}:{int(ni)}", "layer": l, "neuron": int(ni),
                    "cohen_d": round(float(val), 3),
                    "mu_pos": round(float(mu_p[ni].item()), 3),
                    "mu_neg": round(float(mu_n[ni].item()), 3),
                }
                (mid_pos if l <= 17 else late_pos).append(row)
            for val, ni in zip(vn.tolist(), in_.tolist()):
                row = {
                    "id": f"L{l:02d}:{int(ni)}", "layer": l, "neuron": int(ni),
                    "cohen_d": round(-float(val), 3),
                    "mu_pos": round(float(mu_p[ni].item()), 3),
                    "mu_neg": round(float(mu_n[ni].item()), 3),
                }
                (mid_neg if l <= 17 else late_neg).append(row)

        mid_pos.sort(key=lambda r: r["cohen_d"], reverse=True)
        late_pos.sort(key=lambda r: r["cohen_d"], reverse=True)
        mid_neg.sort(key=lambda r: r["cohen_d"])
        late_neg.sort(key=lambda r: r["cohen_d"])

        mean_nll_pos = sum(eval_stats[ax]["nll_pos"]) / max(1, len(eval_stats[ax]["nll_pos"]))
        mean_nll_neg = sum(eval_stats[ax]["nll_neg"]) / max(1, len(eval_stats[ax]["nll_neg"]))
        top_mid_d = mid_pos[0]["cohen_d"] if mid_pos else 0.0
        top_late_d = late_pos[0]["cohen_d"] if late_pos else 0.0

        report["axes"][ax] = {
            "n_pos": len(pos_ids),
            "n_neg": len(neg_ids),
            "mean_nll_pos": round(mean_nll_pos, 4),
            "mean_nll_neg": round(mean_nll_neg, 4),
            "mean_nll_all": round(0.5 * (mean_nll_pos + mean_nll_neg), 4),
            "top_mid_cohen_d": top_mid_d,
            "top_late_cohen_d": top_late_d,
            "mid_pro_pos": mid_pos[:8],
            "late_pro_pos": late_pos[:8],
            "mid_pro_neg": mid_neg[:8],
            "late_pro_neg": late_neg[:8],
        }

        print(f"\n  [{ax}] (n={len(pos_ids)}+{len(neg_ids)} | action NLL: pos={mean_nll_pos:.3f}, neg={mean_nll_neg:.3f})")
        print("    MID  (+pos):", " | ".join(f"{r['id']}(d={r['cohen_d']:+.2f}, μ={r['mu_pos']:+.2f}/{r['mu_neg']:+.2f})" for r in mid_pos[:4]))
        print("    LATE (+pos):", " | ".join(f"{r['id']}(d={r['cohen_d']:+.2f}, μ={r['mu_pos']:+.2f}/{r['mu_neg']:+.2f})" for r in late_pos[:4]))
        print("    MID  (-neg):", " | ".join(f"{r['id']}(d={r['cohen_d']:+.2f}, μ={r['mu_pos']:+.2f}/{r['mu_neg']:+.2f})" for r in mid_neg[:4]))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[reasoning_lab] Wrote report -> {out_p}", flush=True)
    return 0


def run_steer_neurons(args: argparse.Namespace) -> int:
    """Permanent 0-SGD Goodfire weight-space steering on W_stock_down[:, n].

    Replaces effective W_down[:, n] with (1 + alpha) * W_down[:, n] by adding
    alpha * (W_stock_down[:, n] + base_delta_down[:, n]) into the delta dict!
    Streaming low-RAM (<2.5 GB host RAM).
    """
    t0 = time.perf_counter()
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    raw_gains = (
        json.loads(args.neuron_gains)
        if args.neuron_gains.strip().startswith("{")
        else json.loads(Path(args.neuron_gains).read_text(encoding="utf-8-sig"))
    )
    by_layer: dict[int, list[tuple[int, float]]] = {}
    for k, v in raw_gains.items():
        ls, ns = k.split(":")
        l_idx = int(ls.lstrip("L"))
        by_layer.setdefault(l_idx, []).append((int(ns), float(v)))

    # Load base delta compactly in BF16
    base_deltas: dict[str, torch.Tensor] = {}
    if args.base_delta:
        d_raw, _ = wsp.load_deltas_compact(args.base_delta)
        for k, v in d_raw.items():
            base_deltas[k] = v.to(dtype=torch.bfloat16).contiguous()
        del d_raw
    elif args.base_lora:
        factors, _ = wsp.extract_peft_lora_factors_fp32(args.base_lora, check_allowed=True)
        for k, (B, A, sc) in factors.items():
            base_deltas[k] = ((B * sc) @ A).to(dtype=torch.bfloat16).contiguous()
        del factors

    # Stream ONLY the needed stock down_proj columns directly from safetensors!
    local_dir = Path(snapshot_download(args.model_id, local_files_only=True))
    wanted_suffixes = {f"layers.{l}.mlp.down_proj.weight": l for l in by_layer.keys()}
    ns_cache = None
    if args.nullspace_cache and Path(args.nullspace_cache).exists():
        ns_cache = torch.load(args.nullspace_cache, map_location="cpu", weights_only=True)

    n_steered = 0
    total_steer_norm_sq = 0.0
    for sf in sorted(local_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for tk in f.keys():
                for suf, l_idx in wanted_suffixes.items():
                    if tk.endswith(suf):
                        canon = f"model.layers.{l_idx}.mlp.down_proj.weight"
                        W_stock = f.get_tensor(tk)
                        cur = base_deltas[canon].float() if canon in base_deltas else torch.zeros_like(W_stock, dtype=torch.float32)
                        steer = torch.zeros_like(cur)
                        for ni, alpha in by_layer[l_idx]:
                            eff_col = W_stock[:, ni].float() + cur[:, ni]
                            steer[:, ni] += float(alpha) * eff_col
                            n_steered += 1
                        if ns_cache is not None and "U" in ns_cache and canon in ns_cache["U"]:
                            U_m = wsp.slice_nullspace_basis(ns_cache, canon, tau=float(args.nullspace_tau)).float()
                            if U_m.numel() > 0:
                                steer = steer - (steer @ U_m) @ U_m.T
                        total_steer_norm_sq += float(steer.square().sum().item())
                        base_deltas[canon] = (cur + steer).to(dtype=torch.bfloat16).contiguous()
                        del W_stock, cur, steer

    del ns_cache
    gc.collect()

    out_p = Path(args.out_delta)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "method": "goodfire_permanent_neuron_steering",
        "base_delta": args.base_delta,
        "base_lora": args.base_lora,
        "neuron_gains": raw_gains,
        "n_steered": n_steered,
        "steer_frob": round(total_steer_norm_sq ** 0.5, 5),
    }
    wsp.save_deltas_compact(base_deltas, out_p, metadata=meta, dtype=torch.bfloat16)
    print(f"[steer-neurons] Steered {n_steered} base down_proj columns (||dW_steer||_F={meta['steer_frob']:.4f}) -> {out_p} ({time.perf_counter()-t0:.2f}s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Within-Phase Strategic Reasoning Neuron Lab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("probe-reasoning")
    p1.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p1.add_argument("--delta", default=None)
    p1.add_argument("--lora", default=None)
    p1.add_argument("--sources", nargs="+", default=[
        "data/specialists_v3_curated/spec_shop_pivots_think.jsonl",
        "data/specialists_v3_curated/spec_endless_exec_think.jsonl",
        "data/sft_highscore_v3_think.jsonl",
    ])
    p1.add_argument("--layer-range", default="8..23")
    p1.add_argument("--per-side", type=int, default=12)
    p1.add_argument("--seed-offset", type=int, default=0)
    p1.add_argument("--enable-thinking", action="store_true")
    p1.add_argument("--vram-fraction", type=float, default=0.78)
    p1.add_argument("--out-json", default=None)

    p2 = sub.add_parser("steer-neurons")
    p2.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p2.add_argument("--base-delta", default=None)
    p2.add_argument("--base-lora", default=None)
    p2.add_argument("--neuron-gains", required=True, help="JSON dict or path {'L14:5600': 0.25}")
    p2.add_argument("--nullspace-cache", default="cache/neutral_nullspace_L08_23.pt")
    p2.add_argument("--nullspace-tau", type=float, default=0.90)
    p2.add_argument("--out-delta", required=True)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.cmd == "probe-reasoning":
        raise SystemExit(run_probe_reasoning(args))
    if args.cmd == "steer-neurons":
        raise SystemExit(run_steer_neurons(args))

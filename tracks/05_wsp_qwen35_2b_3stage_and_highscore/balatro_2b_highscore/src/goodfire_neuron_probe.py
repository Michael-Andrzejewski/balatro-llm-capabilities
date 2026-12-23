"""Lightweight Goodfire-style activation prober for Qwen3.5-2B Balatro MLP neurons.

Hooks `layers.{L}.mlp.down_proj` pre-forward inputs (= post-SiLU SwiGLU neuron
activations `SiLU(gate_proj(x)) * up_proj(x)`) across contrasting real Balatro
game states, computes per-neuron selectivity (Cohen's d / contrast) across both
MID (`L08..L17`) and LATE (`L18..L23`) layers, and optionally cross-references
with a 10-step `probe-diff` JSON to highlight mid-layer strategy neurons that
weight-space logit-lens alone cannot label!

Strictly respects host caps (`<=6` CPU threads, Windows BelowNormal priority,
VRAM fraction cap, `<100 MB` RAM overhead).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "6")

import torch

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
            h = k32.GetCurrentProcess()
            k32.SetPriorityClass(h, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass


_apply_gentle_host_limits()


DEFAULT_CONCEPTS = (
    "flush_5",
    "straight_5",
    "pair_or_2p",
    "draw_discard",
    "d0_play_only",
    "shop_buy_joker",
    "endless_synergy",
)


def build_contrastive_probes(
    sources: list[str],
    per_concept: int = 8,
    max_scan: int = 40000,
) -> dict[str, list[dict[str, Any]]]:
    """Extract clean, balanced real Balatro decision states (BHT* train seeds only)."""
    buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in DEFAULT_CONCEPTS}
    seen: set[tuple[str, str]] = set()
    scanned = 0

    for src in sources:
        p = Path(src)
        if not p.exists():
            continue
        file_scanned = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                file_scanned += 1
                if file_scanned > max_scan:
                    break
                r = json.loads(line)
                seed = str(r.get("seed", ""))
                # Strictly forbid touching eval splits BHS7/8/9
                if seed.startswith(("BHS7", "BHS8", "BHS9")):
                    continue
                prompt = str(r.get("prompt", ""))
                comp = str(r.get("completion", ""))
                phase = str(r.get("phase", ""))
                if not prompt or not comp:
                    continue
                key = (seed, prompt[:96])
                if key in seen:
                    continue

                concept: str | None = None
                if phase == "selecting_hand":
                    if "D:0 (play only)" in comp or ("Discards left: 0" in prompt and '"play_hand"' in comp):
                        concept = "d0_play_only"
                    elif any(k in comp for k in ("Photo+Chad", "Baron", "Mime", "Triboulet", "Idol", "DNA copy")):
                        concept = "endless_synergy"
                    elif '"name":"discard"' in comp and len(buckets["draw_discard"]) < per_concept:
                        concept = "draw_discard"
                    elif '"name":"play_hand"' in comp:
                        if "Flush " in comp and "Flush Five" not in comp and "Straight Flush" not in comp:
                            concept = "flush_5"
                        elif "Straight " in comp:
                            concept = "straight_5"
                        elif any(x in comp for x in ("Two Pair", "Full House", "Three of a Kind")):
                            concept = "pair_or_2p"
                elif phase == "shop":
                    if '"name":"buy_card"' in comp:
                        concept = "shop_buy_joker"

                if concept is not None and len(buckets[concept]) < per_concept:
                    seen.add(key)
                    buckets[concept].append({
                        "concept": concept,
                        "seed": seed,
                        "phase": phase,
                        "system": r.get("system", ""),
                        "prompt": prompt,
                        "completion": comp[:160],
                    })
                if all(len(v) >= per_concept for v in buckets.values()):
                    break
        if all(len(v) >= per_concept for v in buckets.values()):
            break

    return {k: v for k, v in buckets.items() if v}


def run_probe_acts(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), 0)

    buckets = build_contrastive_probes(args.sources, per_concept=int(args.per_concept))
    flat_items: list[dict[str, Any]] = []
    for c, rows in buckets.items():
        flat_items.extend(rows)
    if not flat_items:
        print("[goodfire_probe] No probe items found.")
        return 1

    counts_s = ", ".join(f"{k}={len(v)}" for k, v in buckets.items())
    print(f"[goodfire_probe] Collected {len(flat_items)} Balatro probe states ({counts_s})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)
    model.eval()

    if args.delta:
        deltas, _ = wsp.load_deltas_compact(args.delta)
        store = wsp.BaseWeightStore(model, param_names=list(deltas.keys()))
        store.apply_deltas(model, deltas, restore_first=False)
        del store, deltas
        load_optional_dt_bias_state_dict(model, args.delta)
    if args.lora:
        deltas, _ = wsp.extract_peft_lora_deltas_fp32(args.lora)
        store = wsp.BaseWeightStore(model, param_names=list(deltas.keys()))
        store.apply_deltas(model, deltas, restore_first=False)
        del store, deltas
        load_optional_dt_bias_state_dict(model, args.lora)

    layers = wsp.parse_layer_range(args.layer_range, num_layers=len(model.model.layers))
    n_items = len(flat_items)
    hidden_mlp = int(model.model.layers[layers[0]].mlp.down_proj.in_features)

    # Store [n_items, hidden_mlp] FP32 activations per layer on CPU (~1.2 MB per layer for 48 items!)
    acts_by_layer: dict[int, torch.Tensor] = {
        l: torch.empty((n_items, hidden_mlp), dtype=torch.float32) for l in layers
    }
    cur_idx = [0]
    handles = []

    def _make_hook(layer_idx: int):
        def _pre_hook(_mod, inputs):
            # inputs[0]: [1, T, hidden_mlp] = post-SiLU SwiGLU neuron activations
            h = inputs[0][0, -1, :].detach().float().cpu()
            acts_by_layer[layer_idx][cur_idx[0]].copy_(h)
        return _pre_hook

    for l in layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_hook(l)))

    with torch.no_grad():
        for idx, item in enumerate(flat_items):
            cur_idx[0] = idx
            msgs = []
            if item.get("system"):
                msgs.append({"role": "system", "content": item["system"]})
            msgs.append({"role": "user", "content": item["prompt"]})
            try:
                text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(args.enable_thinking)
                )
            except TypeError:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=1792).to(device)
            _ = model(**enc, use_cache=False)

    for h in handles:
        h.remove()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Optional cross-reference with probe-diff JSON to flag neurons that ALSO moved in ML steps!
    moved_set: dict[tuple[int, int], float] = {}
    if args.probe_diff_json and Path(args.probe_diff_json).exists():
        pd = json.loads(Path(args.probe_diff_json).read_text(encoding="utf-8-sig"))
        for row in pd.get("top_neurons", []):
            moved_set[(int(row["layer"]), int(row["neuron"]))] = float(row.get("combined_norm", 0.0))

    # Compute per-concept Cohen's d selectivity across every neuron in L08..L23
    concepts = [item["concept"] for item in flat_items]
    report: dict[str, Any] = {
        "model_id": args.model_id,
        "delta": args.delta,
        "lora": args.lora,
        "layers": layers,
        "n_items": n_items,
        "concept_counts": {k: len(v) for k, v in buckets.items()},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "concepts": {},
    }

    print(f"\n=== GOODFIRE-STYLE ACTIVATION PROBE ({report['elapsed_s']:.1f}s, {n_items} real Balatro states) ===")
    for cname in buckets.keys():
        pos_mask = torch.tensor([c == cname for c in concepts], dtype=torch.bool)
        neg_mask = ~pos_mask
        if int(pos_mask.sum()) < 2 or int(neg_mask.sum()) < 2:
            continue

        mid_hits: list[dict[str, Any]] = []
        late_hits: list[dict[str, Any]] = []

        for l in layers:
            A = acts_by_layer[l]  # [N, H]
            pos = A[pos_mask]
            neg = A[neg_mask]
            mu_p = pos.mean(dim=0)
            mu_n = neg.mean(dim=0)
            var_p = pos.var(dim=0, unbiased=False)
            var_n = neg.var(dim=0, unbiased=False)
            pooled_std = torch.sqrt(0.5 * (var_p + var_n) + 1e-4)
            cohen_d = (mu_p - mu_n) / pooled_std
            # Require genuinely active positive firing (avoid near-zero noise division)
            cohen_d = torch.where(mu_p.abs() > 0.05, cohen_d, torch.zeros_like(cohen_d))

            vals, idxs = torch.topk(cohen_d, k=6)
            for dv, ni in zip(vals.tolist(), idxs.tolist()):
                rec = {
                    "layer": l,
                    "neuron": int(ni),
                    "id": f"L{l:02d}:{int(ni)}",
                    "cohen_d": round(float(dv), 3),
                    "mean_pos": round(float(mu_p[ni].item()), 3),
                    "mean_neg": round(float(mu_n[ni].item()), 3),
                    "moved_in_diff": round(moved_set.get((l, int(ni)), 0.0), 5),
                }
                if l <= 17:
                    mid_hits.append(rec)
                else:
                    late_hits.append(rec)

        mid_hits.sort(key=lambda r: r["cohen_d"], reverse=True)
        late_hits.sort(key=lambda r: r["cohen_d"], reverse=True)
        top_mid = mid_hits[: int(args.top_k)]
        top_late = late_hits[: int(args.top_k)]
        report["concepts"][cname] = {"mid_L08_17": top_mid, "late_L18_23": top_late}

        m_str = " | ".join(
            f"{r['id']}(d={r['cohen_d']:+.2f}, μ={r['mean_pos']:+.2f} vs {r['mean_neg']:+.2f})"
            for r in top_mid[:4]
        )
        l_str = " | ".join(
            f"{r['id']}(d={r['cohen_d']:+.2f}, μ={r['mean_pos']:+.2f} vs {r['mean_neg']:+.2f})"
            for r in top_late[:4]
        )
        print(f"  [{cname:15s}] MID : {m_str}")
        print(f"  {'':17s} LATE: {l_str}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[goodfire_probe] Wrote report -> {out_p}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Goodfire-style activation prober for Qwen3.5-2B Balatro MLP neurons")
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--delta", default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--sources", nargs="+", default=[
        "data/sft_highscore_v3_think.jsonl",
        "data/specialists_v3_curated/spec_poker_drills_think.jsonl",
        "data/specialists_v3_curated/spec_shop_pivots_think.jsonl",
    ])
    ap.add_argument("--layer-range", default="8..23")
    ap.add_argument("--per-concept", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--vram-fraction", type=float, default=0.78)
    ap.add_argument("--probe-diff-json", default=None)
    ap.add_argument("--out-json", default=None)
    return ap


if __name__ == "__main__":
    raise SystemExit(run_probe_acts(build_parser().parse_args()))

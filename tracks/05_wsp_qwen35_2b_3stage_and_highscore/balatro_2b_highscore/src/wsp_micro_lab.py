"""Interactive 10-Step Micro-SFT -> Deep Neuron Diff -> Manual WSP -> Head-to-Head Lab.

Designed for tight iterative weight-space programming on Qwen/Qwen3.5-2B:
  1. `probe-diff`: Deeply compares an incremental 10-step ML update against its base
     (per-layer/per-module spectral rank, top-k SVD energy, top moved MLP neurons,
     logit-lens token meanings of top moved neurons via lm_head, GDN `dt_bias`
     memory-horizon shifts, and live activation shifts on real Balatro turns).
  2. `craft-edit`: Manually builds a 0-SGD weight-space edit from our analysis:
     - Per-band (`L00..07`, `L08..18`, `L19..23`) & per-module scaling/extrapolation
     - Exact FP32 top-k SVD / cumulative-energy tail denoising
     - Top-K MLP neuron sparsity filtering or explicit `(layer, neuron)` boosts/ablations
     - Optional neutral null-space projection (`P_l = I - U_m U_m^T`)
     - Explicit GDN `dt_bias` sculpting (`--dt-scale`, `--dt-neg-only`)
     - Exact composition onto any existing `--base-delta` / `--base-lora` + `dt_bias`
       so the output `.pt` + `dt_bias_state.pt` is directly standalone for `eval_highscore.py`!
  3. `compare-n1`: Runs 2+ checkpoints side-by-side on the exact same seed(s) (`n=1..5`)
     and prints turn-by-turn `<think>` + `<tool_call>` + hand score diffs.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128" if sys.platform == "win32" else "expandable_segments:True,max_split_size_mb:128",
)

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

# Keep host desktop responsive: cap PyTorch CPU threads well below 80% of 32 threads
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
torch.set_num_threads(6)
if sys.platform == "win32":
    try:
        import ctypes
        # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import eval_highscore as eh
from src import wsp_toolkit as wsp
from src.human_balatro_env import HumanBalatroEnv, build_system_prompt


# ---------------------------------------------------------------------------
# Helpers: Delta Extraction, Layer/Module Parsing, dt_bias Loading
# ---------------------------------------------------------------------------
def _parse_layer_and_module(param_name: str) -> tuple[int, str]:
    canon = wsp.canonicalize_param_name(param_name)
    parts = canon.split(".")
    layer_idx = -1
    mod = canon
    if len(parts) >= 5 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        layer_idx = int(parts[2])
        mod = parts[-2]
    return layer_idx, mod


def _layer_band(layer_idx: int) -> str:
    if layer_idx < 8:
        return "early"
    if layer_idx <= 18:
        return "mid"
    return "late"


def _load_any_deltas_fp32(
    lora_path: str | None = None,
    wsp_delta: str | None = None,
    wsp_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    if lora_path:
        d_lora, _ = wsp.extract_peft_lora_deltas_fp32(lora_path, check_allowed=True)
        for k, v in d_lora.items():
            out[k] = v.float().clone()
    if wsp_delta:
        d_wsp, _ = wsp.load_deltas_compact(wsp_delta, check_allowed=True)
        for k, v in d_wsp.items():
            scaled = v.float() * float(wsp_scale)
            if k in out:
                out[k] = out[k] + scaled
            else:
                out[k] = scaled
    return out


def _find_dt_bias_near(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    cands = [p / "dt_bias_state.pt", p.parent / "dt_bias_state.pt"] if p.is_dir() else [p.parent / "dt_bias_state.pt"]
    for c in cands:
        if c.exists():
            return c
    return None


def _load_dt_bias_fp32(path: Path | None) -> dict[str, torch.Tensor]:
    if path is None or not path.exists():
        return {}
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {wsp.canonicalize_param_name(k): v.detach().float().cpu().clone() for k, v in raw.items()}


def _load_stock_dt_bias_fp32(model_id: str = "Qwen/Qwen3.5-2B") -> dict[str, torch.Tensor]:
    """Read Stock Qwen3.5-2B `dt_bias` tensors directly from local safetensors cache (fast, CPU-only)."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    local_dir = Path(snapshot_download(model_id, local_files_only=True))
    dt_map: dict[str, torch.Tensor] = {}
    for sf in sorted(local_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if "linear_attn.dt_bias" in k:
                    canon = wsp.canonicalize_param_name(k)
                    if canon.startswith("model.language_model."):
                        canon = "model." + canon[len("model.language_model."):]
                    dt_map[canon] = f.get_tensor(k).float().clone()
    return dt_map


def _load_stock_lm_head_and_norm(model_id: str = "Qwen/Qwen3.5-2B") -> tuple[torch.Tensor, torch.Tensor]:
    """Read Stock `embed_tokens` (tied lm_head) and final RMSNorm weight directly from safetensors."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    local_dir = Path(snapshot_download(model_id, local_files_only=True))
    lm_w = None
    norm_w = None
    for sf in sorted(local_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith("lm_head.weight"):
                    lm_w = f.get_tensor(k).float()
                elif lm_w is None and k.endswith("embed_tokens.weight"):
                    lm_w = f.get_tensor(k).float()
                elif k.endswith("model.norm.weight") or k.endswith("language_model.norm.weight"):
                    norm_w = f.get_tensor(k).float()
    if lm_w is None:
        raise RuntimeError("Could not locate lm_head/embed_tokens in local HF cache")
    if norm_w is None:
        norm_w = torch.zeros(lm_w.shape[1], dtype=torch.float32)
    return lm_w, norm_w


def _load_stock_down_proj_cols(
    model_id: str,
    layer_neurons: dict[int, list[int]],
) -> dict[tuple[int, int], torch.Tensor]:
    """Load exact Stock `mlp.down_proj` columns for selected `(layer, neuron_idx)` pairs."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    local_dir = Path(snapshot_download(model_id, local_files_only=True))
    cols: dict[tuple[int, int], torch.Tensor] = {}
    wanted = {f"layers.{l}.mlp.down_proj.weight": (l, nlist) for l, nlist in layer_neurons.items() if nlist}
    for sf in sorted(local_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                for suffix, (l_idx, nlist) in wanted.items():
                    if k.endswith(suffix):
                        W = f.get_tensor(k)
                        for n in nlist:
                            cols[(l_idx, n)] = W[:, n].float().clone()
    return cols


# ---------------------------------------------------------------------------
# Subcommand 1: `probe-diff` — Deep Weight, Spectral, Neuron Logit-Lens & dt_bias Audit
# ---------------------------------------------------------------------------
def _fast_svdvals_for_delta(
    k: str,
    dW: torch.Tensor,
    lora_factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
) -> torch.Tensor:
    """Exact singular values in <5ms via QR-SVD when low-rank LoRA factors are available."""
    if lora_factors is not None and k in lora_factors:
        B, A, sc = lora_factors[k]
        # dW = (sc * B) @ A; exact non-zero singular values = svdvals(R_B @ R_A^T)
        _, rb = torch.linalg.qr((B * sc).float(), mode="reduced")
        _, ra = torch.linalg.qr(A.T.float(), mode="reduced")
        return torch.linalg.svdvals(rb @ ra.T)
    return torch.linalg.svdvals(dW.float())


def run_probe_diff(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    base_deltas = _load_any_deltas_fp32(args.base_lora, args.base_delta)
    ml_factors = None
    if args.ml_lora and args.ml_is_incremental and not args.ml_delta:
        ml_factors, _ = wsp.extract_peft_lora_factors_fp32(args.ml_lora, check_allowed=True)
    ml_deltas = _load_any_deltas_fp32(args.ml_lora, args.ml_delta)

    # If --ml-is-incremental, ml_deltas IS already dW = W_ml - W_base; else subtract base_deltas
    if args.ml_is_incremental:
        diff_deltas = {k: v.clone() for k, v in ml_deltas.items()}
    else:
        all_keys = sorted(set(base_deltas.keys()) | set(ml_deltas.keys()))
        diff_deltas = {}
        for k in all_keys:
            d = ml_deltas.get(k, torch.zeros_like(base_deltas[k])) - base_deltas.get(k, torch.zeros_like(ml_deltas[k]))
            if float(d.norm().item()) > 1e-10:
                diff_deltas[k] = d

    # Per-module & per-band spectral breakdown
    mod_stats: dict[str, list[dict[str, float]]] = defaultdict(list)
    band_energy: dict[str, float] = defaultdict(float)
    layer_energy: dict[int, float] = defaultdict(float)
    layer_srank: dict[int, list[float]] = defaultdict(list)

    # Combined MLP neuron movement per layer (gate + up row norms + down col norms)
    mlp_neuron_score: dict[int, torch.Tensor] = {}
    mlp_gate_norm: dict[int, torch.Tensor] = {}
    mlp_down_norm: dict[int, torch.Tensor] = {}
    mlp_down_delta: dict[int, torch.Tensor] = {}

    per_tensor_rows: list[dict[str, Any]] = []
    for k, dW in sorted(diff_deltas.items()):
        l_idx, mod = _parse_layer_and_module(k)
        frob = float(torch.linalg.matrix_norm(dW, ord="fro").item())
        if frob < 1e-10:
            continue
        S = _fast_svdvals_for_delta(k, dW, ml_factors)
        sv2 = S.square()
        tot = float(sv2.sum().item())
        s1 = float(S[0].item())
        srank = float(tot / max(s1 * s1, 1e-12))
        e1 = float(sv2[:1].sum().item() / max(tot, 1e-12))
        e4 = float(sv2[:4].sum().item() / max(tot, 1e-12))
        e8 = float(sv2[:8].sum().item() / max(tot, 1e-12))

        # Cosine alignment with base delta if both exist
        cos_base = None
        if k in base_deltas:
            b = base_deltas[k]
            bn = float(b.norm().item())
            if bn > 1e-10:
                cos_base = float((dW * b).sum().item() / (frob * bn))

        mod_stats[mod].append({"frob": frob, "srank": srank, "e1": e1, "e4": e4, "e8": e8, "cos_base": cos_base})
        band_energy[_layer_band(l_idx)] += frob * frob
        layer_energy[l_idx] += frob * frob
        layer_srank[l_idx].append(srank)

        per_tensor_rows.append({
            "param": k, "layer": l_idx, "mod": mod, "frob": round(frob, 5),
            "srank": round(srank, 2), "e1": round(e1, 4), "e4": round(e4, 4),
            "cos_base": round(cos_base, 4) if cos_base is not None else None,
        })

        if mod == "gate_proj":
            rn = dW.norm(dim=1)  # [6144]
            mlp_gate_norm[l_idx] = rn
            mlp_neuron_score[l_idx] = mlp_neuron_score.get(l_idx, torch.zeros_like(rn)) + rn.square()
        elif mod == "up_proj":
            rn = dW.norm(dim=1)
            mlp_neuron_score[l_idx] = mlp_neuron_score.get(l_idx, torch.zeros_like(rn)) + rn.square()
        elif mod == "down_proj":
            cn = dW.norm(dim=0)  # [6144]
            mlp_down_norm[l_idx] = cn
            mlp_down_delta[l_idx] = dW
            mlp_neuron_score[l_idx] = mlp_neuron_score.get(l_idx, torch.zeros_like(cn)) + cn.square()

    # Global top-K moved MLP neurons across all layers
    top_neurons: list[dict[str, Any]] = []
    for l_idx, sc2 in mlp_neuron_score.items():
        sc = sc2.sqrt()
        k_take = min(12, int(sc.numel()))
        vals, idxs = torch.topk(sc, k=k_take)
        for val, n_i in zip(vals.tolist(), idxs.tolist()):
            g_v = float(mlp_gate_norm[l_idx][n_i].item()) if l_idx in mlp_gate_norm else 0.0
            d_v = float(mlp_down_norm[l_idx][n_i].item()) if l_idx in mlp_down_norm else 0.0
            top_neurons.append({
                "layer": l_idx, "band": _layer_band(l_idx), "neuron": int(n_i),
                "combined_norm": round(val, 5), "gate_norm": round(g_v, 5), "down_norm": round(d_v, 5),
            })
    top_neurons.sort(key=lambda r: r["combined_norm"], reverse=True)
    top_global = top_neurons[: args.top_neurons]

    # Logit-lens interpretation of top moved neurons (both Stock W_down[:, n] AND delta dW_down[:, n]!)
    if not args.skip_logit_lens and top_global:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        lm_w, norm_w = _load_stock_lm_head_and_norm(args.model_id)
        eff_scale = (1.0 + norm_w)  # Qwen3.5 zero-centered RMSNorm!
        by_layer: dict[int, list[int]] = defaultdict(list)
        for r in top_global:
            by_layer[r["layer"]].append(r["neuron"])
        stock_cols = _load_stock_down_proj_cols(args.model_id, by_layer)

        for r in top_global:
            l_idx, n_i = r["layer"], r["neuron"]
            # Base neuron concept via Stock down_proj column
            if (l_idx, n_i) in stock_cols:
                v_stock = stock_cols[(l_idx, n_i)]
                v_stock = v_stock / v_stock.norm().clamp_min(1e-8)
                logits_s = lm_w @ (v_stock * eff_scale)
                top_pos = torch.topk(logits_s, k=6).indices.tolist()
                top_neg = torch.topk(-logits_s, k=4).indices.tolist()
                r["base_neuron_promotes"] = [tok.decode([tid]).replace("\n", "\\n") for tid in top_pos]
                r["base_neuron_suppresses"] = [tok.decode([tid]).replace("\n", "\\n") for tid in top_neg]
            # Delta direction added to down_proj[:, n] by the 10 ML steps
            if l_idx in mlp_down_delta:
                v_d = mlp_down_delta[l_idx][:, n_i]
                dn = float(v_d.norm().item())
                if dn > 1e-8:
                    logits_d = lm_w @ ((v_d / dn) * eff_scale)
                    top_dp = torch.topk(logits_d, k=6).indices.tolist()
                    r["delta_down_promotes"] = [tok.decode([tid]).replace("\n", "\\n") for tid in top_dp]

    # dt_bias shift analysis
    base_dt_path = _find_dt_bias_near(args.base_lora or args.base_delta)
    ml_dt_path = _find_dt_bias_near(args.ml_lora or args.ml_delta)
    base_dt = _load_dt_bias_fp32(base_dt_path) if base_dt_path else _load_stock_dt_bias_fp32(args.model_id)
    ml_dt = _load_dt_bias_fp32(ml_dt_path) if ml_dt_path else {}
    dt_report: list[dict[str, Any]] = []
    if ml_dt:
        for k in sorted(ml_dt.keys()):
            if k in base_dt:
                delta_dt = ml_dt[k] - base_dt[k]
                l_idx, _ = _parse_layer_and_module(k)
                n_longer = int((delta_dt < -1e-5).sum().item())
                n_shorter = int((delta_dt > 1e-5).sum().item())
                dt_report.append({
                    "layer": l_idx,
                    "mean_delta": round(float(delta_dt.mean().item()), 5),
                    "min_delta": round(float(delta_dt.min().item()), 5),
                    "max_delta": round(float(delta_dt.max().item()), 5),
                    "l2_norm": round(float(delta_dt.norm().item()), 5),
                    "heads_longer_mem": n_longer,
                    "heads_shorter_mem": n_shorter,
                })

    tot_e = sum(band_energy.values()) or 1e-12
    summary = {
        "total_frob": round(math.sqrt(tot_e), 5),
        "num_nonzero_tensors": len(per_tensor_rows),
        "band_energy_share": {b: round(band_energy.get(b, 0.0) / tot_e, 4) for b in ("early", "mid", "late")},
        "module_summary": {
            m: {
                "count": len(rows),
                "total_frob": round(math.sqrt(sum(x["frob"] ** 2 for x in rows)), 5),
                "mean_srank": round(sum(x["srank"] for x in rows) / len(rows), 2),
                "mean_e1": round(sum(x["e1"] for x in rows) / len(rows), 4),
                "mean_e4": round(sum(x["e4"] for x in rows) / len(rows), 4),
                "mean_cos_base": (
                    round(sum(x["cos_base"] for x in rows if x["cos_base"] is not None) / max(1, sum(1 for x in rows if x["cos_base"] is not None)), 4)
                    if any(x["cos_base"] is not None for x in rows)
                    else None
                ),
            }
            for m, rows in sorted(mod_stats.items())
        },
        "layer_frob": {f"L{l:02d}": round(math.sqrt(layer_energy[l]), 5) for l in sorted(layer_energy.keys())},
        "layer_mean_srank": {f"L{l:02d}": round(sum(v) / len(v), 2) for l, v in sorted(layer_srank.items())},
        "top_moved_neurons": top_global,
        "dt_bias_shifts": dt_report,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Pretty console report
    print(f"\n=== DEEP WEIGHT & NEURON DIFF ({summary['wall_sec']}s) ===")
    print(f"Total ||dW||_F = {summary['total_frob']:.4f} across {summary['num_nonzero_tensors']} tensors")
    print(f"Depth energy   : early(L00..07)={summary['band_energy_share']['early']*100:.1f}% | mid(L08..18)={summary['band_energy_share']['mid']*100:.1f}% | late(L19..23)={summary['band_energy_share']['late']*100:.1f}%")
    print("\n--- Per-Module Spectral Rank & Alignment ---")
    for m, s in summary["module_summary"].items():
        cb = f" | cos_base={s['mean_cos_base']:+.3f}" if s["mean_cos_base"] is not None else ""
        print(f"  {m:12s} | ||dW||_F={s['total_frob']:.4f} | srank={s['mean_srank']:4.2f} | E1={s['mean_e1']*100:4.1f}% E4={s['mean_e4']*100:4.1f}%{cb}")
    print(f"\n--- Top {len(top_global)} Moved MLP Neurons (with Logit-Lens Concepts) ---")
    for r in top_global[:20]:
        bp = ",".join(r.get("base_neuron_promotes", [])[:4])
        dp = ",".join(r.get("delta_down_promotes", [])[:4])
        print(f"  L{r['layer']:02d} ({r['band']:5s}) N#{r['neuron']:4d} | norm={r['combined_norm']:.4f} (g={r['gate_norm']:.4f} d={r['down_norm']:.4f}) | base->[{bp}] | dDown->[{dp}]")
    if dt_report:
        tot_l = sum(x["heads_longer_mem"] for x in dt_report)
        tot_s = sum(x["heads_shorter_mem"] for x in dt_report)
        mean_all = sum(x["mean_delta"] for x in dt_report) / len(dt_report)
        print(f"\n--- GDN dt_bias Memory Shifts (18L / 288 heads): mean={mean_all:+.5f} | longer_mem={tot_l} heads | shorter_mem={tot_s} heads ---")
        for x in sorted(dt_report, key=lambda d: d["l2_norm"], reverse=True)[:8]:
            print(f"  L{x['layer']:02d} | mean={x['mean_delta']:+.5f} range=[{x['min_delta']:+.5f}, {x['max_delta']:+.5f}] | L2={x['l2_norm']:.5f} | longer={x['heads_longer_mem']} shorter={x['heads_shorter_mem']}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: `craft-edit` — Hand-Crafted 0-SGD Weight-Space Surgery
# ---------------------------------------------------------------------------
def _parse_kv_floats(spec: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _load_any_deltas_bf16(
    lora_path: str | None = None,
    wsp_delta: str | None = None,
    wsp_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Load deltas compactly in BF16 (~1.4 GB max instead of ~4 GB FP32) streaming one tensor at a time."""
    out: dict[str, torch.Tensor] = {}
    if lora_path:
        factors, _ = wsp.extract_peft_lora_factors_fp32(lora_path, check_allowed=True)
        for k, (B, A, sc) in factors.items():
            out[k] = ((B * sc) @ A).to(dtype=torch.bfloat16).contiguous()
        del factors
    if wsp_delta:
        payload = torch.load(Path(wsp_delta), map_location="cpu", weights_only=True)
        raw = (
            payload.get("deltas_bf16")
            or payload.get("deltas_fp32")
            or payload.get("deltas")
            or payload
        )
        for k, v in raw.items():
            if not isinstance(v, torch.Tensor):
                continue
            canon = wsp.canonicalize_param_name(k)
            wsp.assert_allowed_wsp_param(canon)
            val_fp32 = v.detach().float() * float(wsp_scale)
            if canon in out:
                out[canon] = (out[canon].float() + val_fp32).to(dtype=torch.bfloat16).contiguous()
            else:
                out[canon] = val_fp32.to(dtype=torch.bfloat16).contiguous()
        del payload, raw
    gc.collect()
    return out


def run_craft_edit(args: argparse.Namespace) -> int:
    """Streaming low-RAM (<3.5 GB host RAM) 0-SGD manual weight-space editor."""
    t0 = time.perf_counter()

    # Load compact LoRA factors (~60-125 MB!) or BF16 base deltas (~1.4 GB max)
    base_factors = (
        wsp.extract_peft_lora_factors_fp32(args.base_lora, check_allowed=True)[0]
        if (args.base_lora and not args.base_delta)
        else None
    )
    base_bf16 = (
        None
        if base_factors is not None
        else _load_any_deltas_bf16(args.base_lora, args.base_delta)
    )

    ml_factors = (
        wsp.extract_peft_lora_factors_fp32(args.ml_lora, check_allowed=True)[0]
        if (args.ml_lora and args.ml_is_incremental and not args.ml_delta)
        else None
    )
    ml_bf16 = (
        None
        if ml_factors is not None
        else _load_any_deltas_bf16(args.ml_lora, args.ml_delta)
    )

    all_step_keys = sorted(
        ml_factors.keys()
        if ml_factors is not None
        else (
            ml_bf16.keys()
            if args.ml_is_incremental
            else (set((base_factors or base_bf16 or {}).keys()) | set((ml_bf16 or {}).keys()))
        )
    )
    all_out_keys = sorted(set((base_factors or base_bf16 or {}).keys()) | set(all_step_keys))

    def _get_base_fp32(k: str) -> torch.Tensor | None:
        if base_factors is not None:
            if k not in base_factors:
                return None
            B, A, sc = base_factors[k]
            return (B * sc) @ A
        if base_bf16 is not None and k in base_bf16:
            return base_bf16[k].float()
        return None

    def _get_step_fp32(k: str) -> torch.Tensor | None:
        if ml_factors is not None:
            if k not in ml_factors:
                return None
            B, A, sc = ml_factors[k]
            return (B * sc) @ A
        if args.ml_is_incremental:
            return ml_bf16[k].float() if (ml_bf16 is not None and k in ml_bf16) else None
        b = _get_base_fp32(k)
        m = ml_bf16[k].float() if (ml_bf16 is not None and k in ml_bf16) else None
        if b is None and m is None:
            return None
        if b is None:
            return m
        if m is None:
            return -b
        return m - b

    band_scales = {"early": 1.0, "mid": 1.0, "late": 1.0}
    band_scales.update(_parse_kv_floats(args.band_scales))
    mod_scales = _parse_kv_floats(args.module_scales)
    layer_scales = {int(k.lstrip("L")): v for k, v in _parse_kv_floats(args.layer_scales).items()}

    neuron_boosts: dict[tuple[int, int], float] = {}
    if args.neuron_boosts:
        raw_nb = (
            json.loads(args.neuron_boosts)
            if args.neuron_boosts.strip().startswith("{")
            else json.loads(Path(args.neuron_boosts).read_text(encoding="utf-8-sig"))
        )
        for k, v in raw_nb.items():
            ls, ns = k.split(":")
            neuron_boosts[(int(ls.lstrip("L")), int(ns))] = float(v)

    ns_cache = None
    if args.nullspace_cache and Path(args.nullspace_cache).exists():
        ns_cache = torch.load(args.nullspace_cache, map_location="cpu", weights_only=True)

    # Pre-compute top-K MLP neuron mask per layer streaming one tensor at a time if requested
    keep_mlp_mask: dict[int, torch.Tensor] = {}
    if args.top_mlp_neurons > 0:
        scores: dict[int, torch.Tensor] = {}
        for k in all_step_keys:
            l_idx, mod = _parse_layer_and_module(k)
            if mod not in ("gate_proj", "up_proj", "down_proj"):
                continue
            dW = _get_step_fp32(k)
            if dW is None:
                continue
            if mod in ("gate_proj", "up_proj"):
                rn = dW.norm(dim=1)
                scores[l_idx] = scores.get(l_idx, torch.zeros_like(rn)) + rn.square()
            else:
                cn = dW.norm(dim=0)
                scores[l_idx] = scores.get(l_idx, torch.zeros_like(cn)) + cn.square()
            del dW
        for l_idx, sc2 in scores.items():
            k_keep = min(int(args.top_mlp_neurons), int(sc2.numel()))
            top_idx = torch.topk(sc2, k=k_keep).indices
            mask = torch.zeros(sc2.numel(), dtype=torch.float32)
            mask[top_idx] = 1.0
            keep_mlp_mask[l_idx] = mask

    composed_bf16: dict[str, torch.Tensor] = {}
    rand_composed_bf16: dict[str, torch.Tensor] | None = {} if args.out_randctrl else None
    rng = torch.Generator().manual_seed(int(args.seed))
    raw_frob_sq = 0.0
    step_frob_sq = 0.0

    for k in all_out_keys:
        base_t = _get_base_fp32(k)
        step_t = _get_step_fp32(k)
        crafted_t = None

        if step_t is not None:
            rn = float(step_t.norm().item())
            if rn > 1e-10:
                raw_frob_sq += rn * rn
                l_idx, mod = _parse_layer_and_module(k)
                scale = (
                    float(args.global_scale)
                    * band_scales.get(_layer_band(l_idx), 1.0)
                    * mod_scales.get(mod, 1.0)
                    * layer_scales.get(l_idx, 1.0)
                )
                if abs(scale) >= 1e-10:
                    dW = step_t
                    if l_idx in keep_mlp_mask and mod in ("gate_proj", "up_proj", "down_proj"):
                        m = keep_mlp_mask[l_idx]
                        dW = dW * (m[:, None] if mod in ("gate_proj", "up_proj") else m[None, :])

                    if args.top_k_svd > 0 or (0.0 < args.energy_tau < 1.0):
                        use_fast_qr = (
                            ml_factors is not None
                            and k in ml_factors
                            and not (l_idx in keep_mlp_mask and mod in ("gate_proj", "up_proj", "down_proj"))
                        )
                        if use_fast_qr:
                            B_f, A_f, sc_f = ml_factors[k]
                            Qb, Rb = torch.linalg.qr((B_f * sc_f).float(), mode="reduced")
                            Qa, Ra = torch.linalg.qr(A_f.T.float(), mode="reduced")
                            u_s, S, vh_s = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
                            U = Qb @ u_s
                            Vh = vh_s @ Qa.T
                        else:
                            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
                        keep_r = int(S.numel())
                        if 0.0 < args.energy_tau < 1.0:
                            sv2 = S.square()
                            cum = torch.cumsum(sv2, dim=0) / sv2.sum().clamp_min(1e-12)
                            idx = int(torch.searchsorted(cum, torch.tensor(float(args.energy_tau))).item()) + 1
                            keep_r = min(keep_r, max(1, idx))
                        if args.top_k_svd > 0:
                            keep_r = min(keep_r, int(args.top_k_svd))
                        dW = (U[:, :keep_r] * S[:keep_r]) @ Vh[:keep_r, :]

                    if neuron_boosts and mod in ("gate_proj", "up_proj", "down_proj"):
                        for (nl, ni), mult in neuron_boosts.items():
                            if nl == l_idx:
                                if mod in ("gate_proj", "up_proj"):
                                    dW[ni, :] *= mult
                                else:
                                    dW[:, ni] *= mult

                    dW = dW * scale

                    U_m = None
                    if ns_cache is not None and "U" in ns_cache and k in ns_cache["U"]:
                        U_m = wsp.slice_nullspace_basis(ns_cache, k, tau=float(args.nullspace_tau)).float()
                        if U_m.numel() > 0:
                            dW = dW - (dW @ U_m) @ U_m.T

                    dn = float(dW.norm().item())
                    if dn > 1e-10:
                        crafted_t = dW
                        step_frob_sq += dn * dn

                        if rand_composed_bf16 is not None:
                            g = torch.randn(dW.shape, generator=rng, dtype=torch.float32)
                            if U_m is not None and U_m.numel() > 0:
                                g = g - (g @ U_m) @ U_m.T
                            gn = float(g.norm().item())
                            r_step = g * (dn / max(gn, 1e-10))
                            r_tot = (base_t + r_step) if base_t is not None else r_step
                            rand_composed_bf16[k] = r_tot.to(dtype=torch.bfloat16).contiguous()
                            del g, r_step, r_tot
                    del U_m

        if base_t is not None and crafted_t is not None:
            composed_bf16[k] = (base_t + crafted_t).to(dtype=torch.bfloat16).contiguous()
        elif base_t is not None:
            composed_bf16[k] = base_t.to(dtype=torch.bfloat16).contiguous()
            if rand_composed_bf16 is not None and k not in rand_composed_bf16:
                rand_composed_bf16[k] = composed_bf16[k]
        elif crafted_t is not None:
            composed_bf16[k] = crafted_t.to(dtype=torch.bfloat16).contiguous()

        del base_t, step_t, crafted_t

    del ns_cache, base_factors, base_bf16, ml_factors, ml_bf16
    gc.collect()

    out_path = Path(args.out_delta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "method": "wsp_micro_lab_craft_edit",
        "base_lora": args.base_lora,
        "base_delta": args.base_delta,
        "ml_lora": args.ml_lora,
        "global_scale": float(args.global_scale),
        "band_scales": band_scales,
        "module_scales": mod_scales,
        "top_k_svd": int(args.top_k_svd),
        "energy_tau": float(args.energy_tau),
        "top_mlp_neurons": int(args.top_mlp_neurons),
        "nullspace_cache": args.nullspace_cache,
        "nullspace_tau": float(args.nullspace_tau),
        "dt_scale": float(args.dt_scale),
        "dt_neg_only": bool(args.dt_neg_only),
    }
    wsp.save_deltas_compact(composed_bf16, out_path, metadata=meta, dtype=torch.bfloat16)
    n_tensors = len(composed_bf16)
    del composed_bf16
    gc.collect()

    base_dt_path = _find_dt_bias_near(args.base_lora or args.base_delta)
    ml_dt_path = _find_dt_bias_near(args.ml_lora or args.ml_delta)
    base_dt = _load_dt_bias_fp32(base_dt_path) if base_dt_path else _load_stock_dt_bias_fp32(args.model_id)
    ml_dt = _load_dt_bias_fp32(ml_dt_path) if ml_dt_path else {}
    if base_dt or ml_dt:
        crafted_dt: dict[str, torch.Tensor] = {}
        for k in sorted(set(base_dt.keys()) | set(ml_dt.keys())):
            b = base_dt.get(k)
            m = ml_dt.get(k)
            if b is not None and m is not None:
                delta = m - b
                if args.dt_neg_only:
                    delta = torch.clamp(delta, max=0.0)
                crafted_dt[k] = (b + float(args.dt_scale) * delta).clone()
            elif b is not None:
                crafted_dt[k] = b.clone()
            elif m is not None:
                crafted_dt[k] = m.clone()
        torch.save(crafted_dt, out_path.parent / "dt_bias_state.pt")

    raw_frob = math.sqrt(raw_frob_sq)
    step_frob = math.sqrt(step_frob_sq)
    print(f"[craft-edit] Saved standalone delta -> {out_path} ({time.perf_counter()-t0:.2f}s)")
    print(f"  raw_step ||dW||_F = {raw_frob:.4f} -> crafted_step ||dW||_F = {step_frob:.4f} (ratio={step_frob/max(raw_frob,1e-8):.2f}x) | tensors={n_tensors}")

    if args.out_randctrl and rand_composed_bf16 is not None:
        rc_path = Path(args.out_randctrl)
        rc_path.parent.mkdir(parents=True, exist_ok=True)
        wsp.save_deltas_compact(rand_composed_bf16, rc_path, metadata={**meta, "variant": "matched_norm_randctrl"}, dtype=torch.bfloat16)
        if base_dt:
            torch.save(base_dt, rc_path.parent / "dt_bias_state.pt")
        print(f"[craft-edit] Saved matched-norm random control -> {rc_path}")
        del rand_composed_bf16
        gc.collect()
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: `compare-n1` — Side-by-Side Deep n=1 Transcript & Output Reader
# ---------------------------------------------------------------------------
def _run_single_model_on_seeds(
    label: str,
    model_id: str,
    seeds: list[str],
    lora_path: str | None,
    wsp_delta: str | None,
    enable_thinking: bool,
    max_new_tokens: int,
    max_turns: int,
    stake: int,
) -> list[dict[str, Any]]:
    torch.cuda.set_per_process_memory_fraction(0.78, 0)
    model, tok, _ = eh.load_qwen_model(
        model_id,
        lora_path=lora_path,
        wsp_delta_path=wsp_delta,
        wsp_scale=1.0,
        device="cuda",
        dtype_name="bfloat16",
        use_kernels=False,
    )
    runner = eh.InMemoryQwenRunner(
        model, tok, device="cuda",
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
        temperature=0.0, top_p=1.0,
    )
    sys_prompt = build_system_prompt(enable_macros=True)
    results = []
    for sd in seeds:
        env = HumanBalatroEnv(
            back="b_red", stake=stake, endless=True,
            max_turns=max_turns, enable_macros=True,
            enable_thinking=enable_thinking,
        )
        obs = env.reset(seed=sd, decoding={"enable_thinking": enable_thinking, "max_new_tokens": max_new_tokens})
        turns_log = []
        while not env.done:
            phase_before = env.phase
            ante_before = env.ante
            out = runner.generate_batch([obs], [sys_prompt])
            raw = out.texts[0]
            step_res = env.step(raw, prompt_tokens=out.prompt_tokens[0], completion_tokens=out.completion_tokens[0])
            hand_line = next((ln for ln in obs.splitlines() if ln.startswith("HAND (")), "")
            jok_line = next((ln for ln in obs.splitlines() if ln.startswith("HUD:")), "")
            turns_log.append({
                "t": len(turns_log),
                "ante": ante_before,
                "phase": phase_before,
                "hand": hand_line,
                "hud": jok_line,
                "raw": raw,
                "legal": bool(step_res.legal_ok),
                "best": str(env.best_hand_decimal),
                "chips": step_res.record.get("round_chips") if isinstance(step_res.record, dict) else 0,
            })
            obs = step_res.observation
        results.append({
            "label": label,
            "seed": sd,
            "best_hand": str(env.best_hand_decimal),
            "final_ante": int(env.ante),
            "blinds_beaten": int(env.blinds_beaten),
            "turns": len(turns_log),
            "legal_rate": sum(1 for x in turns_log if x["legal"]) / max(1, len(turns_log)),
            "trace": turns_log,
        })
    del runner, model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_compare_n1(args: argparse.Namespace) -> int:
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    specs = []
    for item in args.model:
        # Format: label:lora=<path> OR label:delta=<path> OR label:stock
        label, rest = item.split(":", 1)
        lp, dp = None, None
        if rest.startswith("lora="):
            lp = rest[5:]
        elif rest.startswith("delta="):
            dp = rest[6:]
        specs.append((label, lp, dp))

    all_res: dict[str, list[dict[str, Any]]] = {}
    for label, lp, dp in specs:
        all_res[label] = _run_single_model_on_seeds(
            label=label, model_id=args.model_id, seeds=seeds,
            lora_path=lp, wsp_delta=dp,
            enable_thinking=bool(args.enable_thinking),
            max_new_tokens=int(args.max_new_tokens),
            max_turns=int(args.max_turns),
            stake=int(args.stake),
        )

    print("\n================ HEAD-TO-HEAD n=1 SUMMARY ================")
    for i, sd in enumerate(seeds):
        print(f"\n--- Seed {sd} ---")
        for label, _, _ in specs:
            r = all_res[label][i]
            print(f"  {label:20s} | best={r['best_hand']:>12s} | A{r['final_ante']} ({r['blinds_beaten']} blinds) | turns={r['turns']:3d} | legal={r['legal_rate']*100:5.1f}%")
        if args.print_turns > 0:
            for label, _, _ in specs:
                r = all_res[label][i]
                print(f"\n  [{label} first {args.print_turns} turns on {sd}]")
                for tr in r["trace"][: args.print_turns]:
                    raw_oneline = tr["raw"].replace("\n", " \\n ")
                    print(f"    t={tr['t']:02d} A{tr['ante']} {tr['phase']:14s} | best={tr['best']:>8s} | {raw_oneline[:160]}")
                    if tr["hand"]:
                        print(f"       {tr['hand'][:130]}")

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(all_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="10-Step Micro-SFT -> Deep Neuron Diff -> Manual WSP -> Head-to-Head Lab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("probe-diff")
    p1.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p1.add_argument("--base-lora", default=None)
    p1.add_argument("--base-delta", default=None)
    p1.add_argument("--ml-lora", default=None)
    p1.add_argument("--ml-delta", default=None)
    p1.add_argument("--ml-is-incremental", action="store_true")
    p1.add_argument("--top-neurons", type=int, default=24)
    p1.add_argument("--skip-logit-lens", action="store_true")
    p1.add_argument("--out-json", default=None)

    p2 = sub.add_parser("craft-edit")
    p2.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p2.add_argument("--base-lora", default=None)
    p2.add_argument("--base-delta", default=None)
    p2.add_argument("--ml-lora", default=None)
    p2.add_argument("--ml-delta", default=None)
    p2.add_argument("--ml-is-incremental", action="store_true")
    p2.add_argument("--global-scale", type=float, default=1.0)
    p2.add_argument("--band-scales", type=str, default=None, help="e.g. early=0.5,mid=2.0,late=2.0")
    p2.add_argument("--module-scales", type=str, default=None, help="e.g. gate_proj=2.5,down_proj=2.0,in_proj_z=1.5")
    p2.add_argument("--layer-scales", type=str, default=None, help="e.g. L14=2.5,L19=2.0")
    p2.add_argument("--top-k-svd", type=int, default=0, help="Keep top-k singular values of step delta (0=all)")
    p2.add_argument("--energy-tau", type=float, default=0.0, help="Keep min singular values capturing energy tau (0=off)")
    p2.add_argument("--top-mlp-neurons", type=int, default=0, help="Keep only top-K moved MLP neurons per layer (0=all)")
    p2.add_argument("--neuron-boosts", type=str, default=None, help="JSON dict or path of {'L14:4218': 3.0}")
    p2.add_argument("--nullspace-cache", type=str, default=None)
    p2.add_argument("--nullspace-tau", type=float, default=0.90)
    p2.add_argument("--dt-scale", type=float, default=1.0)
    p2.add_argument("--dt-neg-only", action="store_true")
    p2.add_argument("--out-delta", required=True)
    p2.add_argument("--out-randctrl", default=None)
    p2.add_argument("--seed", type=int, default=42)

    p3 = sub.add_parser("compare-n1")
    p3.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p3.add_argument("--model", action="append", required=True, help="label:lora=PATH or label:delta=PATH or label:stock")
    p3.add_argument("--seeds", default="BHS70000")
    p3.add_argument("--stake", type=int, default=1)
    p3.add_argument("--enable-thinking", action="store_true")
    p3.add_argument("--max-new-tokens", type=int, default=160)
    p3.add_argument("--max-turns", type=int, default=120)
    p3.add_argument("--print-turns", type=int, default=14)
    p3.add_argument("--out-json", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "probe-diff":
        return run_probe_diff(args)
    if args.cmd == "craft-edit":
        return run_craft_edit(args)
    if args.cmd == "compare-n1":
        return run_compare_n1(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

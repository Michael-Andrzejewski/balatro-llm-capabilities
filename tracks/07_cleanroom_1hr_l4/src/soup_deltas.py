"""Exact-Delta Anchor-Stabilized LoRA / WSP Souping Utility (FP32 exact -> BF16).

Averages exact weight deltas `W - W_base` (and optional `dt_bias_state.pt`) across 2+ branches
sharing a common anchor, NEVER averaging raw `lora_A`/`lora_B` factor matrices!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_toolkit as wsp


def _load_delta(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    return wsp.load_deltas_compact(path, check_allowed=True)


def _load_dt_bias(delta_path: Path) -> dict[str, torch.Tensor] | None:
    p = delta_path.parent / "dt_bias_state.pt"
    if not p.exists():
        return None
    raw = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        return None
    return {str(k): v.detach().float().clone() for k, v in raw.items() if isinstance(v, torch.Tensor)}


def soup_delta_files(
    deltas: list[str | Path],
    weights: list[float],
    out_path: str | Path,
    *,
    normalize: bool = True,
) -> dict[str, Any]:
    if len(deltas) != len(weights):
        raise ValueError("deltas and weights must have equal length")

    ws = [float(w) for w in weights]
    if normalize:
        s = sum(ws)
        if abs(s) < 1e-12:
            raise ValueError("Sum of weights is zero")
        ws = [w / s for w in ws]

    loaded = []
    all_keys: set[str] = set()
    dt_maps = []
    all_dt_keys: set[str] = set()
    for p_str in deltas:
        p = Path(p_str)
        d, meta = _load_delta(p)
        loaded.append((p, d, meta))
        all_keys.update(d.keys())
        dt = _load_dt_bias(p)
        dt_maps.append(dt)
        if dt:
            all_dt_keys.update(dt.keys())

    out_deltas: dict[str, torch.Tensor] = {}
    tot_frob_sq = 0.0
    for k in sorted(all_keys):
        acc: torch.Tensor | None = None
        for (_, d, _), w in zip(loaded, ws):
            if k in d:
                t = d[k].float() * w
                acc = t if acc is None else (acc + t)
        if acc is not None:
            tot_frob_sq += float(acc.pow(2).sum().item())
            out_deltas[k] = acc.to(torch.bfloat16)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta_out: dict[str, Any] = {
        "source": "soup_deltas",
        "inputs": [{"path": str(p), "weight": w} for (p, _, _), w in zip(loaded, ws)],
        "num_tensors": len(out_deltas),
        "total_frob": round(math.sqrt(tot_frob_sq), 4),
    }
    wsp.save_deltas_compact(out_deltas, out_p, metadata=meta_out, dtype=torch.bfloat16)

    if all_dt_keys:
        out_dt: dict[str, torch.Tensor] = {}
        for k in sorted(all_dt_keys):
            acc_dt: torch.Tensor | None = None
            w_sum = 0.0
            for dt, w in zip(dt_maps, ws):
                if dt and k in dt:
                    acc_dt = (dt[k] * w) if acc_dt is None else (acc_dt + dt[k] * w)
                    w_sum += w
            if acc_dt is not None and abs(w_sum) > 1e-12:
                out_dt[k] = (acc_dt / w_sum).to(torch.float32)
        dt_out_path = out_p.parent / "dt_bias_state.pt"
        torch.save(out_dt, dt_out_path)
        meta_out["dt_bias_path"] = str(dt_out_path)
        meta_out["dt_bias_tensors"] = len(out_dt)

    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact-Delta FP32 LoRA/WSP Souping")
    ap.add_argument("--deltas", type=str, nargs="+", required=True)
    ap.add_argument("--weights", type=float, nargs="+", required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--normalize", action="store_true")
    args = ap.parse_args()
    meta_out = soup_delta_files(args.deltas, args.weights, args.out, normalize=args.normalize)
    print(f"[soup_deltas] Saved {args.out} | {json.dumps(meta_out)}", flush=True)


if __name__ == "__main__":
    main()

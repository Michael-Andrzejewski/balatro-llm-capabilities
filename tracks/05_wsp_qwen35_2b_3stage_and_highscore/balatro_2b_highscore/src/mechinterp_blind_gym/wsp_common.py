"""Shared backbone for Hardened 3-Stage 0-SGD Weight-Space Programming (WSP) on Qwen3.5-2B.

Guarantees across ALL stages:
  - Strict <= 50% host resource caps (`OMP_NUM_THREADS=2`, `BelowNormal`, `vram_fraction=0.72`,
    adaptive GPU duty sleep `duty_sleep_ratio >= 1.25`).
  - Lean RAM footprint: single BF16 model resident on GPU; original base weights stashed only
    for modified modules (< 1 GB CPU RAM) for instant 0.2s in-place weight swapping.
  - Exact 64-sentence zero-overlap 4-Part Joint Kill Gate (`english_gate_64.json`) computing
    EXACT full-248k-vocab FP32 `KL(p_stock || p_edit)` using only ~7 MB of cached `h_stock`!
  - Exact paired McNemar's test (exact two-sided binomial p-value on discordant pairs) +
    Wilson 95% confidence intervals + paired bootstrap 95% CI.
  - Exact thin-QR SVD energy denoising (`energy_tau` in `[0, 1]`) and LoRA delta extraction.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from src.mechinterp_blind_gym.all13_gym import ALL_13_HANDS
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    build_prompt_text,
    grade_pred_13,
    throttle_gpu,
)

GQA_LAYERS: list[int] = [3, 7, 11, 15, 19, 23]
GDN_LAYERS: list[int] = [l for l in range(24) if l not in GQA_LAYERS]
DATA_DIR = Path("data/mechinterp_blind_gym")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_english_gate_64() -> list[str]:
    obj = json.loads((DATA_DIR / "english_gate_64.json").read_text(encoding="utf-8"))
    sents = obj["sentences"]
    assert len(sents) == 64
    return sents


# ---------------------------------------------------------------------------
# Exact Paired Statistics (McNemar exact binomial + Wilson 95% CI + Bootstrap)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar(base_ok: list[bool], cand_ok: list[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test on binary outcomes `(base_ok, cand_ok)`."""
    assert len(base_ok) == len(cand_ok)
    n = len(base_ok)
    n11 = sum(1 for a, b in zip(base_ok, cand_ok) if a and b)
    n10 = sum(1 for a, b in zip(base_ok, cand_ok) if a and (not b))  # regressions
    n01 = sum(1 for a, b in zip(base_ok, cand_ok) if (not a) and b)  # improvements
    n00 = n - n11 - n10 - n01
    disc = n10 + n01
    if disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        # Exact two-sided binomial p = 2 * sum_{i=0..k} C(disc, i) * 0.5^disc
        log2_n = disc * math.log(0.5)
        tail = sum(math.exp(math.lgamma(disc + 1) - math.lgamma(i + 1) - math.lgamma(disc - i + 1) + log2_n) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": n,
        "both_ok": n11,
        "base_only_regressions": n10,
        "cand_only_improvements": n01,
        "both_fail": n00,
        "delta_count": n01 - n10,
        "delta_rate": round((n01 - n10) / max(1, n), 4),
        "mcnemar_exact_p": round(p_val, 6),
    }


def paired_bootstrap_ci(
    base_ok: list[bool], cand_ok: list[bool], n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    a = np.asarray(base_ok, dtype=np.float64)
    b = np.asarray(cand_ok, dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (round(float(lo), 4), round(float(hi), 4))


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    sorted_x = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def pearson_and_spearman(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> dict[str, float | None]:
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    if len(ax) < 3 or np.std(ax) <= 1e-12 or np.std(ay) <= 1e-12:
        return {"pearson_r": None, "spearman_rho": None}
    pr = float(np.corrcoef(ax, ay)[0, 1])
    rx = _avg_ranks(ax)
    ry = _avg_ranks(ay)
    sr = float(np.corrcoef(rx, ry)[0, 1]) if (np.std(rx) > 1e-12 and np.std(ry) > 1e-12) else None
    return {
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4) if sr is not None else None,
    }


# ---------------------------------------------------------------------------
# Fast LoRA Delta Extraction, SVD Energy Denoising & In-Place Weight Swapping
# ---------------------------------------------------------------------------
def extract_lora_factors(adapter_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Extract exact `(A, B, scale)` factors on CPU FP32 keyed by canonical model parameter name
    e.g. `model.layers.15.self_attn.o_proj.weight`."""
    ad = Path(adapter_dir)
    st_path = ad / "adapter_model.safetensors"
    sd = load_file(str(st_path), device="cpu") if st_path.exists() else torch.load(
        ad / "adapter_model.bin", map_location="cpu", weights_only=True
    )
    cfg = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(r)

    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in sd.items():
        if ".lora_A." in k:
            base = k.split(".lora_A.")[0]
            pairs[base]["A"] = v.float()
        elif ".lora_B." in k:
            base = k.split(".lora_B.")[0]
            pairs[base]["B"] = v.float()

    out: dict[str, dict[str, Any]] = {}
    for raw_base, ab in sorted(pairs.items()):
        # Strip `base_model.model.` prefix so keys match `model.named_parameters()` (`model.layers...weight`)
        canon = re.sub(r"^base_model\.model\.", "", raw_base)
        if not canon.endswith(".weight"):
            canon = canon + ".weight"
        m = re.search(r"layers\.(\d+)\.(.+)\.weight$", canon)
        l_idx = int(m.group(1)) if m else -1
        mod_suffix = m.group(2) if m else canon
        out[canon] = {
            "A": ab["A"],
            "B": ab["B"],
            "scale": scale,
            "r": r,
            "layer": l_idx,
            "module": mod_suffix,
            "is_gqa": l_idx in GQA_LAYERS,
        }
    return out


def lora_factor_svd_denoise(
    A: torch.Tensor,
    B: torch.Tensor,
    scale: float,
    *,
    energy_tau: float | None = None,
    rank_cap: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute exact SVD of `scale * (B @ A)` via thin QR in `[r, r]`, optionally denoise by
    cumulative squared singular value energy `energy_tau` or hard `rank_cap`, and return dense FP32 dW."""
    Qb, Rb = torch.linalg.qr(B.float(), mode="reduced")  # Qb:[out,r], Rb:[r,r]
    Qa, Ra = torch.linalg.qr(A.float().T, mode="reduced")  # Qa:[in,r], Ra:[r,r]
    M = (scale * Rb) @ Ra.T  # [r, r]
    U_m, s, Vh_m = torch.linalg.svd(M, full_matrices=False)
    e = s * s
    e_tot = float(e.sum().item()) + 1e-12
    p = e / e_tot
    p_nz = p[p > 1e-12]
    erank = float(torch.exp(-(p_nz * torch.log(p_nz)).sum()).item())
    cum_e = torch.cumsum(e, dim=0) / e_tot

    k_keep = int(len(s))
    if energy_tau is not None and energy_tau < 1.0:
        idx = int(torch.searchsorted(cum_e, torch.tensor(float(energy_tau))).item())
        k_keep = min(int(len(s)), max(1, idx + 1))
    if rank_cap is not None:
        k_keep = min(k_keep, max(1, int(rank_cap)))

    U_full = Qb @ U_m[:, :k_keep]
    Vh_full = Vh_m[:k_keep, :] @ Qa.T
    dW = (U_full * s[:k_keep].unsqueeze(0)) @ Vh_full
    retained = float(e[:k_keep].sum().item() / e_tot)
    return dW, {
        "orig_r": int(len(s)),
        "kept_r": k_keep,
        "erank": round(erank, 3),
        "retained_energy": round(retained, 4),
        "orig_frob": round(float(torch.linalg.norm(s).item()), 5),
        "kept_frob": round(float(torch.linalg.norm(s[:k_keep]).item()), 5),
    }


class WeightStash:
    """Stashes original BF16 weights on CPU for targeted modules only (< 1 GB) for instant 0.2s edits."""

    def __init__(self, model: Any, param_names: list[str] | set[str]):
        self.model = model
        self.param_map: dict[str, torch.nn.Parameter] = dict(model.named_parameters())
        self.orig_cpu: dict[str, torch.Tensor] = {}
        for name in sorted(set(param_names)):
            if name not in self.param_map:
                raise KeyError(f"Parameter not found in model: {name}")
            self.orig_cpu[name] = self.param_map[name].detach().to(device="cpu").clone()

    @torch.no_grad()
    def restore_all(self) -> None:
        for name, orig in self.orig_cpu.items():
            p = self.param_map[name]
            p.data.copy_(orig.to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def apply_deltas_from_base(self, deltas: dict[str, torch.Tensor]) -> dict[str, float]:
        """Restore all stashed params to base, then add FP32 `deltas` and cast back to BF16."""
        self.restore_all()
        total_sq = 0.0
        n_mod = 0
        for name, dW in deltas.items():
            if name not in self.orig_cpu:
                # Lazily stash any newly touched param
                self.orig_cpu[name] = self.param_map[name].detach().to(device="cpu").clone()
            p = self.param_map[name]
            base_f32 = self.orig_cpu[name].to(device=p.device, dtype=torch.float32)
            d_gpu = dW.to(device=p.device, dtype=torch.float32)
            total_sq += float((d_gpu * d_gpu).sum().item())
            p.data.copy_((base_f32 + d_gpu).to(dtype=p.dtype))
            n_mod += 1
        return {"n_modified": n_mod, "total_delta_frob": round(math.sqrt(total_sq), 5)}


# ---------------------------------------------------------------------------
# Exact 64-Sentence Zero-Overlap Kill Gate (Only ~7 MB CPU RAM!)
# ---------------------------------------------------------------------------
class EnglishKillGate64:
    """Exact full-248k-vocab FP32 `KL(p_stock || p_edit)`, PPL, PPL ratio, and top-1 agreement
    on `english_gate_64.json`, storing only ~7 MB of stock final hidden states on CPU."""

    def __init__(self, stock_model: Any, tok: Any, device: str, duty_sleep_ratio: float = 1.25):
        self.tok = tok
        self.device = device
        self.duty_sleep_ratio = duty_sleep_ratio
        self.sentences = load_english_gate_64()
        self.cached: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.stock_ppl = 0.0
        self.total_tokens = 0
        self._lm_head_sig = self._weight_sig(stock_model.lm_head.weight)
        self._build_stock_cache(stock_model)

    @staticmethod
    def _weight_sig(w: torch.Tensor) -> tuple[float, float]:
        s1 = 0.0
        s2 = 0.0
        wd = w.detach()
        for i in range(0, wd.shape[0], 4096):
            c = wd[i : i + 4096].float()
            s1 += float(c.sum().item())
            s2 += float((c * c).sum().item())
        return (s1, s2)

    @torch.no_grad()
    def _build_stock_cache(self, stock_model: Any) -> None:
        stock_model.eval()
        total_nll = 0.0
        total_toks = 0
        for sent in self.sentences:
            enc = self.tok(sent, return_tensors="pt").to(self.device)
            ids = enc["input_ids"]
            tg0 = time.perf_counter()
            out = stock_model.model(input_ids=ids, use_cache=False, return_dict=True)
            h = out.last_hidden_state[0, :-1, :].detach()  # [T-1, 2048] BF16
            logits = stock_model.lm_head(h).float()
            lp = F.log_softmax(logits, dim=-1)
            nll = float(F.nll_loss(lp, ids[0, 1:], reduction="sum").item())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=self.duty_sleep_ratio, min_sleep=0.015)
            total_nll += nll
            total_toks += int(ids.shape[1] - 1)
            self.cached.append((ids.cpu(), h.cpu()))
        self.total_tokens = total_toks
        self.stock_ppl = math.exp(total_nll / max(1, total_toks))

    @torch.no_grad()
    def evaluate(self, model: Any) -> dict[str, Any]:
        cur_sig = self._weight_sig(model.lm_head.weight)
        assert abs(cur_sig[0] - self._lm_head_sig[0]) <= 1e-2 and abs(cur_sig[1] - self._lm_head_sig[1]) <= 1e-1, (
            f"lm_head.weight changed ({self._lm_head_sig} -> {cur_sig}); cached h_stock invalid!"
        )
        model.eval()
        total_nll = 0.0
        total_kl = 0.0
        top1_agree = 0
        total_toks = 0
        for ids_cpu, h_stock_cpu in self.cached:
            ids = ids_cpu.to(self.device)
            h_stock = h_stock_cpu.to(self.device)
            tg0 = time.perf_counter()
            out = model.model(input_ids=ids, use_cache=False, return_dict=True)
            h_edit = out.last_hidden_state[0, :-1, :]
            logits_edit = model.lm_head(h_edit).float()
            logits_stock = model.lm_head(h_stock).float()
            lp_edit = F.log_softmax(logits_edit, dim=-1)
            lp_stock = F.log_softmax(logits_stock, dim=-1)
            nll = float(F.nll_loss(lp_edit, ids[0, 1:], reduction="sum").item())
            kl = float(F.kl_div(lp_edit, lp_stock, log_target=True, reduction="sum").item())
            agree = int((logits_edit.argmax(dim=-1) == logits_stock.argmax(dim=-1)).sum().item())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=self.duty_sleep_ratio, min_sleep=0.015)
            n_t = int(ids.shape[1] - 1)
            total_nll += nll
            total_kl += kl
            top1_agree += agree
            total_toks += n_t

        ppl = math.exp(total_nll / max(1, total_toks))
        ppl_ratio = ppl / max(1e-9, self.stock_ppl)
        mean_kl = total_kl / max(1, total_toks)
        t1 = top1_agree / max(1, total_toks)
        return {
            "n_sentences": len(self.sentences),
            "n_tokens": total_toks,
            "stock_ppl": round(self.stock_ppl, 4),
            "edit_ppl": round(ppl, 4),
            "ppl_ratio": round(ppl_ratio, 5),
            "kl_vs_stock": round(mean_kl, 6),
            "top1_agree": round(t1, 5),
            "pass_kl_001": bool(mean_kl < 0.01),
            "pass_ppl_103": bool(0.95 <= ppl_ratio <= 1.03),
            "pass_top1_95": bool(t1 >= 0.95),
        }


# ---------------------------------------------------------------------------
# Fast Locked-Path Greedy Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_all13_greedy(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    format_mode: str = "sort_chain",
    batch_size: int = 1,
    max_new_tokens: int = 256,
    duty_sleep_ratio: float = 1.25,
    prompt_override_fn: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = sorted({int(x) for x in (tok.eos_token_id, tok.pad_token_id) if x is not None})

    prompts = [
        prompt_override_fn(tok, r) if prompt_override_fn is not None else build_prompt_text(tok, r, format_mode=format_mode)
        for r in rows
    ]
    raw_outs: list[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i : i + batch_size]
        enc = tok(bp, return_tensors="pt", padding=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        tg0 = time.perf_counter()
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)
        for b in range(len(bp)):
            raw_outs.append(tok.decode(out_ids[b, in_len:], skip_special_tokens=True))

    tok.padding_side = prev_pad
    wall_s = time.perf_counter() - t0

    recs: list[dict[str, Any]] = []
    by_ht: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "opt": 0, "all3": 0, "legal": 0})
    n_legal = n_opt = n_all3 = n_idx = n_claim = 0
    for r, raw in zip(rows, raw_outs):
        gr = grade_pred_13(r, raw)
        ht = r["best_hand_type"]
        by_ht[ht]["n"] += 1
        if gr["valid_json"]:
            n_legal += 1
            by_ht[ht]["legal"] += 1
        if gr["exact_opt_score"]:
            n_opt += 1
            by_ht[ht]["opt"] += 1
        if gr["exact_all_three"]:
            n_all3 += 1
            by_ht[ht]["all3"] += 1
        if gr["exact_scoring_indices"]:
            n_idx += 1
        if gr["claimed_matches_opt"]:
            n_claim += 1
        recs.append({"id": r["id"], "best_hand_type": ht, "raw": raw, **gr})

    n = len(rows)
    summary = {
        "n": n,
        "legal_rate": round(n_legal / max(1, n), 4),
        "exact_opt_score_rate": round(n_opt / max(1, n), 4),
        "exact_opt_score_count": n_opt,
        "exact_opt_ci95": list(wilson_ci(n_opt, n)),
        "exact_scoring_indices_rate": round(n_idx / max(1, n), 4),
        "claimed_matches_opt_rate": round(n_claim / max(1, n), 4),
        "exact_all_three_rate": round(n_all3 / max(1, n), 4),
        "exact_all_three_count": n_all3,
        "wall_sec": round(wall_s, 1),
        "per_hand_type": {
            ht: {
                "n": by_ht[ht]["n"],
                "opt": by_ht[ht]["opt"],
                "opt_rate": round(by_ht[ht]["opt"] / max(1, by_ht[ht]["n"]), 4),
                "all3": by_ht[ht]["all3"],
                "legal": by_ht[ht]["legal"],
            }
            for ht in ALL_13_HANDS
            if ht in by_ht
        },
    }
    return summary, recs

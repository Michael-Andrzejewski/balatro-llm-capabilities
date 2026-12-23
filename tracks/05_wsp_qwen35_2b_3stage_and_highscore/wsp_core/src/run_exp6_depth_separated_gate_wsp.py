"""Exp 6: Depth-Separated `mlp.gate_proj` + `linear_attn.in_proj_z` Pure-WSP (0 SGD, 0 Extra Params).

Implements the exact mechanistic discovery from `mechinterp_adapters/adapter_comparison_report.md`:
  - **Shop edits** routed to **`L08..L18`**:
      * `mlp.gate_proj` (`6144x2048`): 42% of SFT energy, ultra rank-1 (`srank=1.25-1.75`),
        where Shop and Blind subspaces are nearly disjoint (`1.7x-2.3x` random).
      * `linear_attn.in_proj_z` (`2048x2048` on GDN layers in `L08..L18`): GDN output gate
        (`srank=1.29-1.90`), ideal for low-rank closed-form gating edits.
  - **Blind edits** kept in **`L19..L23` `mlp.down_proj`** (`2048x6144`): where 0-SGD AlphaEdit
    already matched `blind_grpo_v3` at `20x-56x` random and achieved `96%` `blind_gym`.
  - **Strictly forbidden / avoided**:
      * Freezes `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `lm_head`, `embed_tokens`.
      * Explicitly avoids high-rank distributed `linear_attn.out_proj` (`srank=6.15`, up to `10.10`).
  - **0 SGD, 0 Extra Params**: Pure closed-form contrastive rank-k / AlphaEdit null-space updates,
    with matched-norm null-space random control and strict `neutral_ppl` / `KL_vs_stock` kill gates.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import wsp_ops as wsp

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
REF_LOGITS_PATH = RESULTS_DIR / "stock_2b_neutral_ref.pt"
BEST_PURE_WSP_PATH = RESULTS_DIR / "best_pure_wsp_delta.pt"
CAL_JSONL_PATH = DATA_DIR / "exp12_cal_turns.jsonl"
GATE_NULLSPACE_CACHE_PATH = CACHE_DIR / "nullspace_exp6_L08_L23.pt"

# Architectural routing from adapter_comparison_report.md
SHOP_LAYERS: list[int] = list(range(8, 19))  # L08..L18
SHOP_GDN_LAYERS: list[int] = [l for l in SHOP_LAYERS if l not in wsp.GQA_LAYERS]
BLIND_LAYERS: list[int] = list(range(19, 24))  # L19..L23

EXP6_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = wsp.FORBIDDEN_SUBSTRINGS + (
    "linear_attn.out_proj",
)


def assert_exp6_allowed_param(name: str) -> None:
    """Enforce Exp-6 safety: forbid GDN recurrence bottlenecks, embeddings, and high-rank out_proj."""
    for bad in EXP6_FORBIDDEN_SUBSTRINGS:
        if bad in name:
            raise ValueError(f"Exp-6 forbidden parameter targeted: {name} (contains '{bad}')")


# ---------------------------------------------------------------------------
# Pure-Math Closed-Form Rank-k Null-Space Primitives (CPU-safe, 0 SGD)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_rank_k_nullspace_update(
    K: torch.Tensor,  # [d_in, N] bare input activations
    R: torch.Tensor,  # [d_out, N] contrastive target shifts (oracle - bare)
    U_m: torch.Tensor | None = None,  # [d_in, m] orthonormal neutral subspace basis
    rank_k: int | None = 4,  # None for full-rank AlphaEdit, int for top-k SVD truncation
    lam_ratio: float = 0.25,
    scale: float = 1.0,
    max_rel_norm: float | None = None,
    W_base_norm: float | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Exact closed-form contrastive rank-k / AlphaEdit null-space update (0 SGD).

    1. Solves the exact AlphaEdit null-space ridge problem:
         dW_full = argmin_{dW U_m = 0} ||dW K - R||_F^2 + lam ||dW||_F^2
    2. If `rank_k` is given, truncates `dW_full` to its exact top-k SVD:
         dW_k = U[:, :k] diag(S[:k]) V[:, :k]^T
       Because every row of dW_full lies in null(U_m^T), every right singular vector v_i
       also satisfies v_i^T U_m = 0, so dW_k U_m = 0 holds to machine precision!
    3. Applies optional scalar `scale` and relative Frobenius norm cap.
    """
    dW = wsp.alphaedit_closed_form_write(
        K=K,
        R=R,
        U_m=U_m,
        lam_ratio=lam_ratio,
        device=device,
    )  # [d_out, d_in] FP32 on CPU

    if rank_k is not None and rank_k > 0:
        r_eff = min(int(rank_k), dW.shape[0], dW.shape[1])
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        dW = (U[:, :r_eff] * S[:r_eff].unsqueeze(0)) @ Vh[:r_eff, :]

    if scale != 1.0:
        dW = dW * float(scale)

    if max_rel_norm is not None and W_base_norm is not None and W_base_norm > 1e-8:
        cur_norm = float(dW.norm().item())
        cap = float(max_rel_norm) * float(W_base_norm)
        if cur_norm > cap and cur_norm > 1e-12:
            dW = dW * (cap / cur_norm)

    return dW.contiguous()


@torch.no_grad()
def make_depth_separated_random_control(
    deltas: dict[str, torch.Tensor],
    nullspace_bases: dict[str, torch.Tensor] | None = None,  # param_name -> U_m [d_in, m]
    ranks_by_param: dict[str, int | None] | None = None,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Generate matched-Frobenius-norm random perturbations in the exact same neutral null space.

    For each edited parameter `name`:
      - Samples i.i.d. Gaussian noise R of the exact same shape.
      - Projects R into the exact same right null space P = I - U_m U_m^T (so ||R_proj U_m|| == 0).
      - If `ranks_by_param[name]` is an int k, truncates to top-k SVD (still preserving null space!).
      - Rescales so ||R_ctrl||_F == ||dW||_F to machine precision (<1e-6).
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rand_deltas: dict[str, torch.Tensor] = {}

    for name, dW in deltas.items():
        assert_exp6_allowed_param(name)
        dW_cpu = dW.detach().to(device="cpu", dtype=torch.float32)
        target_norm = float(dW_cpu.norm().item())
        if target_norm <= 1e-12:
            rand_deltas[name] = torch.zeros_like(dW_cpu)
            continue

        R = torch.randn(dW_cpu.shape, generator=gen, dtype=torch.float32)

        if nullspace_bases is not None and name in nullspace_bases:
            U_m = nullspace_bases[name].to(device="cpu", dtype=torch.float32)
            if U_m.shape[1] > 0:
                R = R - (R @ U_m) @ U_m.T

        rank_k = ranks_by_param.get(name) if ranks_by_param is not None else None
        if rank_k is not None and rank_k > 0:
            r_eff = min(int(rank_k), R.shape[0], R.shape[1])
            U, S, Vh = torch.linalg.svd(R, full_matrices=False)
            R = (U[:, :r_eff] * S[:r_eff].unsqueeze(0)) @ Vh[:r_eff, :]

        r_norm = float(R.norm().item())
        if r_norm <= 1e-12:
            rand_deltas[name] = torch.zeros_like(dW_cpu)
        else:
            rand_deltas[name] = (R * (target_norm / r_norm)).contiguous()

    return rand_deltas


def check_neutral_kill_gate(
    neutral_ppl: float,
    stock_ppl: float,
    kl_vs_stock: float | None,
    max_dppl_pct: float = 10.0,
    max_kl: float = 0.10,
    warn_dppl_pct: float = 5.0,
    warn_kl: float = 0.05,
) -> dict[str, Any]:
    """Evaluate strict neutral_ppl & KL_vs_stock collateral-damage kill gates."""
    dppl_pct = 100.0 * (float(neutral_ppl) - float(stock_ppl)) / max(1e-8, float(stock_ppl))
    kl_val = float(kl_vs_stock) if kl_vs_stock is not None else 0.0
    killed = (dppl_pct > max_dppl_pct) or (kl_val > max_kl)
    warn = (not killed) and ((dppl_pct > warn_dppl_pct) or (kl_val > warn_kl))
    status = "KILL" if killed else ("WARN" if warn else "PASS")
    return {
        "status": status,
        "passed": not killed,
        "dppl_pct": round(dppl_pct, 3),
        "kl_vs_stock": round(kl_val, 6),
        "max_dppl_pct": max_dppl_pct,
        "max_kl": max_kl,
    }


def extract_blind_slice_from_ckpt(
    ckpt_path: Path = BEST_PURE_WSP_PATH,
    blind_layers: list[int] = BLIND_LAYERS,
) -> dict[str, torch.Tensor]:
    """Load ONLY the `L19..L23` `mlp.down_proj.weight` slice from the winning 0-SGD Pure-WSP delta."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    deltas = raw["deltas_bf16"] if isinstance(raw, dict) and "deltas_bf16" in raw else raw
    allowed_names = {f"model.layers.{l}.mlp.down_proj.weight" for l in blind_layers}
    out: dict[str, torch.Tensor] = {}
    for name, ten in deltas.items():
        if name in allowed_names:
            assert_exp6_allowed_param(name)
            out[name] = ten.detach().to(device="cpu", dtype=torch.float32).clone()
    return out


# ---------------------------------------------------------------------------
# GPU Null-Space Cache & Contrastive Extraction Pipeline
# ---------------------------------------------------------------------------
def build_concise_shop_hint(rec: dict[str, Any]) -> str:
    """Compact non-boilerplate shop oracle hint for contrastive gate/in_proj_z shift extraction."""
    return f"SHOP ACTION: {rec['target_tool_call']}\n\n{rec['prompt_text']}"


@torch.inference_mode()
def build_or_load_exp6_nullspace(
    model: Any,
    tokenizer: Any,
    cache_path: Path = GATE_NULLSPACE_CACHE_PATH,
    shop_layers: list[int] = SHOP_LAYERS,
    blind_layers: list[int] = BLIND_LAYERS,
    max_tokens: int = 2048,
    max_rank_2048: int = 1024,
    max_rank_6144: int = 1536,
    batch_size: int = 4,
    device: str = "cuda",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Collect neutral input principal subspaces for:
      - `L08..L18` `mlp.gate_proj` (2048-dim input)
      - `L08..L18` GDN `linear_attn.in_proj_z` (2048-dim input)
      - `L19..L23` `mlp.down_proj` (6144-dim input)
    """
    if cache_path.exists() and not force_rebuild:
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    gdn_shop_layers = [l for l in shop_layers if l not in wsp.GQA_LAYERS]
    texts = wsp.GENERAL_CALIBRATION_CORPUS
    t0 = time.perf_counter()
    print(
        f"[exp6] Building neutral null-space cache for gate_proj L{shop_layers[0]}..L{shop_layers[-1]}, "
        f"in_proj_z ({len(gdn_shop_layers)} GDN layers), down_proj L{blind_layers[0]}..L{blind_layers[-1]}...",
        flush=True,
    )

    bufs: dict[str, list[torch.Tensor]] = {}
    hooks = []
    mask_holder: list[torch.Tensor] = []

    def _reg_pre_hook(mod: Any, param_name: str) -> None:
        bufs[param_name] = []

        def _hk(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach()
            valid = x[mask_holder[0]].to(device="cpu", dtype=torch.float32)
            bufs[param_name].append(valid)

        hooks.append(mod.register_forward_pre_hook(_hk))

    for l in shop_layers:
        _reg_pre_hook(model.model.layers[l].mlp.gate_proj, f"model.layers.{l}.mlp.gate_proj.weight")
    for l in gdn_shop_layers:
        _reg_pre_hook(
            model.model.layers[l].linear_attn.in_proj_z,
            f"model.layers.{l}.linear_attn.in_proj_z.weight",
        )
    for l in blind_layers:
        _reg_pre_hook(model.model.layers[l].mlp.down_proj, f"model.layers.{l}.mlp.down_proj.weight")

    prev_pad = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        collected = 0
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)
            mask = enc["attention_mask"].bool()
            if mask.shape[1] > 1:
                mask[:, 0] = False
            mask_holder.clear()
            mask_holder.append(mask)
            _ = model.model(**enc, use_cache=False)
            collected += int(mask.sum().item())
            if collected >= max_tokens:
                break
    finally:
        for hk in hooks:
            hk.remove()
        tokenizer.padding_side = prev_pad

    first_key = next(iter(bufs.keys()))
    n_total = sum(t.shape[0] for t in bufs[first_key])
    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(n_total, generator=gen)[:max_tokens] if n_total > max_tokens else None

    U_dict: dict[str, torch.Tensor] = {}
    cumvar_dict: dict[str, torch.Tensor] = {}
    for pname, chunks in bufs.items():
        K0 = torch.cat(chunks, dim=0)
        chunks.clear()
        if perm is not None:
            K0 = K0[perm]
        K0_t = K0.T.to(device=device, dtype=torch.float32)
        U, S, _ = torch.linalg.svd(K0_t, full_matrices=False)
        ev = S.square()
        cumvar = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
        max_r = max_rank_6144 if K0_t.shape[0] > 3000 else max_rank_2048
        r = min(max_r, U.shape[1])
        U_dict[pname] = U[:, :r].to(device="cpu", dtype=torch.float16).contiguous()
        cumvar_dict[pname] = cumvar[:r].to(device="cpu", dtype=torch.float32).contiguous()
        del K0_t, U, S, ev, cumvar

    if device == "cuda":
        torch.cuda.empty_cache()

    res = {
        "U": U_dict,
        "cumvar": cumvar_dict,
        "n_tokens": int(perm.numel()) if perm is not None else n_total,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, cache_path)
    print(f"[exp6] Cached Exp-6 null-space ({len(U_dict)} params) to {cache_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return res


def slice_nullspace_basis(ns_cache: dict[str, Any], param_name: str, tau: float) -> torch.Tensor:
    """Slice neutral subspace basis U_m [d_in, m] FP32 capturing variance fraction `tau`."""
    U_all = ns_cache["U"][param_name]
    if tau <= 0.0:
        return torch.empty((U_all.shape[0], 0), dtype=torch.float32)
    cumvar = ns_cache["cumvar"][param_name]
    idx = torch.searchsorted(cumvar, torch.tensor(float(tau)))
    m = int(min(U_all.shape[1], max(1, int(idx.item()) + 1)))
    return U_all[:, :m].to(dtype=torch.float32)


def load_phase_cal_turns(
    phases: set[str],
    max_per_phase: int = 180,
    seed: int = 42,
) -> list[dict[str, Any]]:
    by_phase: dict[str, list[dict[str, Any]]] = {}
    with CAL_JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert int(rec["seed"]) < 10000, f"Eval seed leakage: {rec['seed']}"
            if rec["phase"] in phases:
                by_phase.setdefault(rec["phase"], []).append(rec)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for ph in sorted(by_phase.keys()):
        items = list(by_phase[ph])
        rng.shuffle(items)
        selected.extend(items[:max_per_phase])
    rng.shuffle(selected)
    print(f"[exp6] Loaded {len(selected)} calibration turns for phases={sorted(phases)}", flush=True)
    return selected


@torch.inference_mode()
def extract_shop_gate_contrastive_kv(
    model: Any,
    tokenizer: Any,
    shop_turns: list[dict[str, Any]],
    shop_layers: list[int] = SHOP_LAYERS,
    prefill_batch_size: int = 1,
    device: str = "cuda",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Extract contrastive (K_bare, R_shift) pairs at the decision token for:
      - `L08..L18` `mlp.gate_proj`
      - `L08..L18` GDN `linear_attn.in_proj_z`

    For each module `W`:
      K_bare = x_bare (module input on bare shop prompt)
      R_shift = y_oracle - y_bare (module pre-activation output shift under shop oracle hint)
    """
    import eval_harness as eh

    runner = eh.InMemoryQwenRunner(model=model, tokenizer=tokenizer, device=device)
    gdn_shop_layers = [l for l in shop_layers if l not in wsp.GQA_LAYERS]
    prefix = '<tool_call>\n{"name": "'

    bare_prompts = [runner.format_prompt(r["prompt_text"]) + prefix for r in shop_turns]
    orac_prompts = [runner.format_prompt(build_concise_shop_hint(r)) + prefix for r in shop_turns]

    target_mods: dict[str, Any] = {}
    for l in shop_layers:
        pname = f"model.layers.{l}.mlp.gate_proj.weight"
        assert_exp6_allowed_param(pname)
        target_mods[pname] = model.model.layers[l].mlp.gate_proj
    for l in gdn_shop_layers:
        pname = f"model.layers.{l}.linear_attn.in_proj_z.weight"
        assert_exp6_allowed_param(pname)
        target_mods[pname] = model.model.layers[l].linear_attn.in_proj_z

    cur_in: dict[str, torch.Tensor] = {}
    cur_out: dict[str, torch.Tensor] = {}
    hooks = []

    for pname, mod in target_mods.items():
        def _make_hk(k_name: str):
            def _hk(_m: Any, inputs: tuple[torch.Tensor, ...], output: Any) -> None:
                x = inputs[0][:, -1, :].detach().float().cpu()
                y = (output[0] if isinstance(output, tuple) else output)[:, -1, :].detach().float().cpu()
                cur_in[k_name] = x
                cur_out[k_name] = y
            return _hk
        hooks.append(mod.register_forward_hook(_make_hk(pname)))

    K_buf: dict[str, list[torch.Tensor]] = {p: [] for p in target_mods}
    Y_bare_buf: dict[str, list[torch.Tensor]] = {p: [] for p in target_mods}
    Y_orac_buf: dict[str, list[torch.Tensor]] = {p: [] for p in target_mods}

    tokenizer.padding_side = "left"
    t0 = time.perf_counter()
    try:
        for b0 in range(0, len(shop_turns), prefill_batch_size):
            b1 = min(len(shop_turns), b0 + prefill_batch_size)
            enc_b = tokenizer(
                bare_prompts[b0:b1], return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(device)
            _ = model.model(**enc_b, use_cache=False)
            for p in target_mods:
                K_buf[p].append(cur_in[p])
                Y_bare_buf[p].append(cur_out[p])

            enc_o = tokenizer(
                orac_prompts[b0:b1], return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(device)
            _ = model.model(**enc_o, use_cache=False)
            for p in target_mods:
                Y_orac_buf[p].append(cur_out[p])

            if (b0 // max(1, prefill_batch_size)) % 60 == 0:
                print(f"  [exp6] Shop contrastive extraction {b1}/{len(shop_turns)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()

    K_mat: dict[str, torch.Tensor] = {}
    R_mat: dict[str, torch.Tensor] = {}
    for p in target_mods:
        K_mat[p] = torch.cat(K_buf[p], dim=0).T.contiguous()  # [d_in, N]
        Yb = torch.cat(Y_bare_buf[p], dim=0)
        Yo = torch.cat(Y_orac_buf[p], dim=0)
        R_mat[p] = (Yo - Yb).T.contiguous()  # [d_out, N]

    print(
        f"[exp6] Extracted Shop contrastive (K, R) for {len(target_mods)} modules "
        f"({len(shop_turns)} turns) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return K_mat, R_mat


def summarize_eval(label: str, res: dict[str, Any], stock_ppl: float) -> dict[str, Any]:
    np_res = res["suites"].get("neutral_ppl", {})
    bg = res["suites"].get("blind_gym", {})
    fr = res["suites"].get("full_run", {})
    ppl = float(np_res.get("perplexity", stock_ppl))
    kl = np_res.get("mean_kl_from_stock", 0.0)
    gate = check_neutral_kill_gate(ppl, stock_ppl, kl)
    row = {
        "label": label,
        "kill_gate": gate,
        "neutral_ppl": round(ppl, 4),
        "neutral_kl": round(float(kl or 0.0), 6),
        "bg_clear": round(bg.get("skill", {}).get("blind_clear_rate", 0.0), 4),
        "bg_clean": round(bg.get("skill", {}).get("clean_blind_clear_rate", 0.0), 4),
        "bg_legal": round(bg.get("tool_use", {}).get("legal_action_rate", 0.0), 4),
        "fr_blinds": round(fr.get("skill", {}).get("mean_blinds_beaten", 0.0), 4),
        "fr_ante": round(fr.get("skill", {}).get("mean_ante", 0.0), 4),
        "fr_legal": round(fr.get("tool_use", {}).get("legal_action_rate", 0.0), 4),
        "fr_win": round(fr.get("skill", {}).get("win_rate", 0.0), 4),
        "fr_shop_actions": fr.get("phase_breakdown", {}).get("shop", {}).get("legal_actions", {}),
    }
    print(
        f"  >>> [{label}] [{gate['status']}] PPL={row['neutral_ppl']:.3f} ({gate['dppl_pct']:+.2f}%) "
        f"KL={row['neutral_kl']:.5f} | BG clear={100*row['bg_clear']:.1f}% | "
        f"FR blinds={row['fr_blinds']:.2f} ante={row['fr_ante']:.2f} legal={100*row['fr_legal']:.1f}%",
        flush=True,
    )
    return row


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp 6: Depth-Separated mlp.gate_proj + linear_attn.in_proj_z Pure-WSP (0 SGD, 0 Extra Params)"
    )
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=4, help="Eval batch size (4 for 8GB VRAM, 8-16 for 24GB L4)")
    ap.add_argument("--prefill-batch-size", type=int, default=1, help="Calibration prefill batch size")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--fast", action="store_true", help="Fast screening (20 blind_gym + 10 full_run + neutral_ppl)")
    mode_grp.add_argument("--full", action="store_true", help="Full eval (50 blind_gym + 20 full_run + neutral_ppl)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 4], help="Top-k SVD ranks for gate_proj & in_proj_z")
    ap.add_argument("--tau", type=float, default=0.90, help="Neutral null-space variance retention threshold")
    ap.add_argument("--lam-ratio", type=float, default=0.35, help="AlphaEdit ridge regularization ratio")
    ap.add_argument("--shop-scale", type=float, default=0.6, help="Scalar multiplier for Shop gate_proj/in_proj_z deltas")
    ap.add_argument("--max-rel-norm", type=float, default=0.03, help="Max ||dW||_F / ||W_base||_F per Shop matrix")
    ap.add_argument("--max-shop-turns", type=int, default=180)
    ap.add_argument("--blind-source", choices=["ckpt", "fresh"], default="ckpt")
    ap.add_argument("--out-json", type=str, default=str(RESULTS_DIR / "exp6_depth_separated_gate_wsp.json"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    eval_preset = "full" if args.full else "fast"
    t_all = time.perf_counter()

    import eval_harness as eh
    import run_exp3_alphaedit_oracle as exp3

    print(
        f"=== EXP 6: DEPTH-SEPARATED GATE_PROJ + IN_PROJ_Z PURE-WSP (0 SGD, 0 EXTRA PARAMS, preset={eval_preset}) ===",
        flush=True,
    )
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device=args.device)
    store = wsp.BaseWeightStore(model, layers=list(range(8, 24)), include_mlp_in=True, include_attn_out=False)

    # Stock neutral PPL baseline for kill-gate reference
    stock_np = eh.evaluate_neutral_ppl(
        model=model, tokenizer=tokenizer, device=args.device, ref_logits_path=REF_LOGITS_PATH
    )
    stock_ppl = float(stock_np["perplexity"])
    print(f"[exp6] Stock neutral_ppl={stock_ppl:.4f}", flush=True)

    # 1. Build or load Exp-6 neutral null-space cache (L08..L18 gate_proj & in_proj_z, L19..L23 down_proj)
    ns_cache = build_or_load_exp6_nullspace(
        model=model,
        tokenizer=tokenizer,
        cache_path=GATE_NULLSPACE_CACHE_PATH,
        shop_layers=SHOP_LAYERS,
        blind_layers=BLIND_LAYERS,
        batch_size=max(1, args.prefill_batch_size),
        device=args.device,
    )

    # 2. Obtain Blind deltas in L19..L23 mlp.down_proj
    if args.blind_source == "ckpt" and BEST_PURE_WSP_PATH.exists():
        blind_deltas = extract_blind_slice_from_ckpt(BEST_PURE_WSP_PATH, BLIND_LAYERS)
        print(f"[exp6] Loaded L19..L23 Blind mlp.down_proj slice from {BEST_PURE_WSP_PATH.name} ({len(blind_deltas)} tensors)", flush=True)
    else:
        blind_turns = load_phase_cal_turns({"selecting_hand", "blind_select"}, max_per_phase=160, seed=42)
        runner_tmp = eh.InMemoryQwenRunner(model, tokenizer, device=args.device, greedy=True)
        tok_blind = exp3.pretokenize_turns(tokenizer, runner_tmp, blind_turns)
        K_b, V_b, _ = exp3.extract_oracle_kv_batched(
            model, tokenizer, tok_blind, BLIND_LAYERS, batch_size=args.batch_size, device=args.device
        )
        blind_deltas = {}
        for l in BLIND_LAYERS:
            pname = f"model.layers.{l}.mlp.down_proj.weight"
            U_m = slice_nullspace_basis(ns_cache, pname, args.tau)
            blind_deltas[pname] = compute_rank_k_nullspace_update(
                K=K_b[l],
                R=V_b / float(len(BLIND_LAYERS)),
                U_m=U_m,
                rank_k=None,
                lam_ratio=0.25,
                device=args.device,
            )

    # 3. Extract Shop contrastive (K, R) on L08..L18 gate_proj + GDN in_proj_z
    shop_turns = load_phase_cal_turns({"shop", "pack_opening"}, max_per_phase=args.max_shop_turns, seed=42)
    K_shop, R_shop = extract_shop_gate_contrastive_kv(
        model=model,
        tokenizer=tokenizer,
        shop_turns=shop_turns,
        shop_layers=SHOP_LAYERS,
        prefill_batch_size=args.prefill_batch_size,
        device=args.device,
    )
    if args.device == "cuda":
        torch.cuda.empty_cache()

    # Precompute base weight norms and null-space bases for all edited params
    all_ns_bases: dict[str, torch.Tensor] = {}
    base_norms: dict[str, float] = {}
    for pname in list(K_shop.keys()) + list(blind_deltas.keys()):
        all_ns_bases[pname] = slice_nullspace_basis(ns_cache, pname, args.tau)
        p = wsp.get_param_by_name(model, pname)
        base_norms[pname] = float(p.detach().float().norm().item())

    # 4. Build & evaluate depth-separated candidates + matched-norm random control
    eval_rows: list[dict[str, Any]] = []
    best_deltas: dict[str, torch.Tensor] | None = None
    best_ranks: dict[str, int | None] | None = None
    best_score = (-1.0, -1.0)
    best_label = ""

    # Baseline: L19..L23 Blind-only down_proj
    store.apply_deltas(model, blind_deltas, restore_first=True)
    res_blind_only = eh.evaluate_model(
        model=model,
        tokenizer=tokenizer,
        preset=eval_preset,
        suites=["neutral_ppl", "blind_gym", "full_run"],
        batch_size=args.batch_size,
        ref_logits_path=REF_LOGITS_PATH,
        collect_samples=False,
    )
    eval_rows.append(summarize_eval("blind_L19_L23_down_only", res_blind_only, stock_ppl))

    for rank_k in args.ranks:
        for mode_tag, include_z in [(f"gate_only_r{rank_k}", False), (f"gate_plus_inprojz_r{rank_k}", True)]:
            composed = dict(blind_deltas)
            ranks_map: dict[str, int | None] = {p: None for p in blind_deltas}
            for pname in K_shop:
                if (not include_z) and ("in_proj_z" in pname):
                    continue
                dW_s = compute_rank_k_nullspace_update(
                    K=K_shop[pname],
                    R=R_shop[pname],
                    U_m=all_ns_bases[pname],
                    rank_k=rank_k,
                    lam_ratio=args.lam_ratio,
                    scale=args.shop_scale,
                    max_rel_norm=args.max_rel_norm,
                    W_base_norm=base_norms[pname],
                    device=args.device,
                )
                composed[pname] = dW_s
                ranks_map[pname] = rank_k

            label = f"exp6_depth_sep_{mode_tag}"
            rel_norms = store.apply_deltas(model, composed, restore_first=True)
            print(
                f"\n--- [{eval_preset.upper()}] {label} ({len(composed)} tensors, "
                f"mean rel_norm={sum(rel_norms.values())/len(rel_norms):.5f}) ---",
                flush=True,
            )
            # First check neutral_ppl kill gate before running full Balatro eval
            np_check = eh.evaluate_neutral_ppl(
                model=model, tokenizer=tokenizer, device=args.device, ref_logits_path=REF_LOGITS_PATH
            )
            gate = check_neutral_kill_gate(
                np_check["perplexity"], stock_ppl, np_check["mean_kl_from_stock"]
            )
            if not gate["passed"]:
                print(f"  [KILL GATE TRIGGERED] {label}: {gate} -> skipping Balatro suites", flush=True)
                eval_rows.append({"label": label, "kill_gate": gate, "skipped_balatro": True})
                continue

            res = eh.evaluate_model(
                model=model,
                tokenizer=tokenizer,
                preset=eval_preset,
                suites=["neutral_ppl", "blind_gym", "full_run"],
                batch_size=args.batch_size,
                ref_logits_path=REF_LOGITS_PATH,
                collect_samples=False,
            )
            row = summarize_eval(label, res, stock_ppl)
            eval_rows.append(row)
            sc = (row["fr_blinds"], row["bg_clear"])
            if sc > best_score:
                best_score = sc
                best_deltas = composed
                best_ranks = ranks_map
                best_label = label

    # 5. Mandatory Matched-Norm Random Control for the best passing depth-separated config
    if best_deltas is not None:
        rand_deltas = make_depth_separated_random_control(
            deltas=best_deltas,
            nullspace_bases=all_ns_bases,
            ranks_by_param=best_ranks,
            seed=2026,
        )
        store.apply_deltas(model, rand_deltas, restore_first=True)
        print(f"\n--- [{eval_preset.upper()}] {best_label}_matched_norm_rand_ctrl ---", flush=True)
        res_ctrl = eh.evaluate_model(
            model=model,
            tokenizer=tokenizer,
            preset=eval_preset,
            suites=["neutral_ppl", "blind_gym", "full_run"],
            batch_size=args.batch_size,
            ref_logits_path=REF_LOGITS_PATH,
            collect_samples=False,
        )
        eval_rows.append(summarize_eval(f"{best_label}_matched_norm_rand_ctrl", res_ctrl, stock_ppl))

        # Save winning 0-SGD depth-separated delta
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "label": best_label,
                "deltas_bf16": {k: v.to(torch.bfloat16) for k, v in best_deltas.items()},
                "shop_layers": SHOP_LAYERS,
                "shop_gdn_layers": SHOP_GDN_LAYERS,
                "blind_layers": BLIND_LAYERS,
            },
            RESULTS_DIR / "exp6_best_depth_separated_delta.pt",
        )

    store.restore(model)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "stock_neutral_ppl": round(stock_ppl, 4),
                "shop_layers": SHOP_LAYERS,
                "shop_gdn_layers": SHOP_GDN_LAYERS,
                "blind_layers": BLIND_LAYERS,
                "best_label": best_label,
                "eval_rows": eval_rows,
                "total_wall_sec": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[exp6] DONE in {time.perf_counter()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

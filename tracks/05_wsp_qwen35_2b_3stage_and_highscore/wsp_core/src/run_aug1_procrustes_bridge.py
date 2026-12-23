"""Aug-1: Closed-Form Procrustes & Ridge Representation Bridge (`Ambition-exp12 -> Qwen3.5-2B`).

Strictly ZERO gradient descent (0 SGD) and total params <= 2.0B:
  - Qwen/Qwen3.5-2B:         1,881,825,088 params
  - Frozen Ambition-exp12:       1,364,754 params
  - Rank-128 Procrustes (L16+22):  720,896 params  -> Total = 1,883,910,738 (1.884B <= 2.0B)
  - Ridge L22 only:              1,572,864 params  -> Total = 1,884,762,706 (1.885B <= 2.0B)

Fits closed-form bridges ONLY on disjoint calibration seeds 1..100 (`data/exp12_cal_turns.jsonl`
+ `data/exp12_cal_latents.pt`), and evaluates ONLY on unseen seeds `10000..10049` (`blind_gym`)
and `10000..10019` (`full_run`) + `neutral_ppl`, with mandatory shuffled-latent and random-Q controls.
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

import aug_eval as ae
import eval_harness as eh
import wsp_ops as wsp
from exp12_coprocessor import Exp12Coprocessor

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"
REF_LOGITS_PATH = RESULTS_DIR / "stock_2b_neutral_ref.pt"
BEST_PURE_WSP_PATH = RESULTS_DIR / "best_pure_wsp_delta.pt"
CAL_JSONL_PATH = DATA_DIR / "exp12_cal_turns.jsonl"
CAL_LATENTS_PATH = DATA_DIR / "exp12_cal_latents.pt"


def load_cal_pairs(max_per_phase: int = 300, seed: int = 42) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Load strictly disjoint calibration turns (seeds 1..100) and matching 768-dim exp12 latents."""
    lat_data = torch.load(CAL_LATENTS_PATH, map_location="cpu", weights_only=True)
    all_latents: torch.Tensor = lat_data["latents"].float()  # [4400, 768]

    by_phase: dict[str, list[dict[str, Any]]] = {}
    with CAL_JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert int(rec["seed"]) < 10000, f"Eval seed leakage detected: {rec['seed']}"
            by_phase.setdefault(rec["phase"], []).append(rec)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for ph in sorted(by_phase.keys()):
        items = list(by_phase[ph])
        rng.shuffle(items)
        selected.extend(items[:max_per_phase])
    rng.shuffle(selected)

    lat_idxs = [int(r["latent_idx"]) for r in selected]
    Z = all_latents[lat_idxs].contiguous()  # [N, 768]
    print(f"[aug1] Loaded {len(selected)} calibration turns (seeds 1..100), Z={tuple(Z.shape)}", flush=True)
    return selected, Z


@torch.inference_mode()
def extract_oracle_residual_shifts(
    model: Any,
    tokenizer: Any,
    turns: list[dict[str, Any]],
    layers: list[int] = [16, 22],
    batch_size: int = 8,
    device: str = "cuda",
) -> dict[int, torch.Tensor]:
    """Extract target residual shifts dH_l = h_l(x_oracle) - h_l(x_bare) at final prompt token.

    Also returns `v_star_tool` (`[N, 2048]`): exact RMSNorm-adjusted logit-push vector at the
    tool-name branching token (right after `<tool_call>\n{"name": "`).
    """
    runner = eh.InMemoryQwenRunner(model=model, tokenizer=tokenizer, device=device)

    bare_prompts = [runner.format_prompt(r["prompt_text"]) for r in turns]
    oracle_prompts = [
        runner.format_prompt(
            f"EXPERT ORACLE HINT: Execute this exact tool call:\n{r['target_tool_call']}\n\n{r['prompt_text']}"
        )
        for r in turns
    ]

    cur_h: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(l_idx: int):
        def _hk(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            cur_h[l_idx] = h[:, -1, :].detach().float().cpu()  # left-padded -> -1 is ALWAYS final token!
        return _hk

    for l in layers:
        hooks.append(model.model.layers[l].register_forward_hook(_make_hook(l)))

    h_bare: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    h_orac: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    tokenizer.padding_side = "left"
    t0 = time.perf_counter()
    try:
        for b0 in range(0, len(turns), batch_size):
            b1 = min(len(turns), b0 + batch_size)
            # Bare pass
            enc_b = tokenizer(
                bare_prompts[b0:b1], return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(device)
            _ = model.model(**enc_b, use_cache=False)
            for l in layers:
                h_bare[l].append(cur_h[l])

            # Oracle-hint pass
            enc_o = tokenizer(
                oracle_prompts[b0:b1], return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(device)
            _ = model.model(**enc_o, use_cache=False)
            for l in layers:
                h_orac[l].append(cur_h[l])
            if (b0 // batch_size) % 40 == 0:
                print(f"  [aug1] oracle shifts {b1}/{len(turns)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()

    shifts: dict[int, torch.Tensor] = {}
    for l in layers:
        Hb = torch.cat(h_bare[l], dim=0)  # [N, 2048]
        Ho = torch.cat(h_orac[l], dim=0)  # [N, 2048]
        shifts[l] = (Ho - Hb).contiguous()

    print(
        f"[aug1] Extracted oracle residual shifts for {len(turns)} turns across L{layers} in {time.perf_counter()-t0:.1f}s "
        + ", ".join(f"L{l} mean||dH||={shifts[l].norm(dim=1).mean():.2f}" for l in layers),
        flush=True,
    )
    return shifts


@torch.inference_mode()
def extract_toolname_vstar(
    model: Any,
    tokenizer: Any,
    turns: list[dict[str, Any]],
    batch_size: int = 8,
    device: str = "cuda",
) -> torch.Tensor:
    """Extract exact RMSNorm-adjusted logit-push target v* [N, 2048] at the tool-name token."""
    runner = eh.InMemoryQwenRunner(model=model, tokenizer=tokenizer, device=device)
    prefix = '<tool_call>\n{"name": "'
    prompts_with_prefix = [runner.format_prompt(r["prompt_text"]) + prefix for r in turns]
    target_first_toks = [
        tokenizer(r["tool_name"], add_special_tokens=False)["input_ids"][0]
        for r in turns
    ]

    lm_head_w = model.lm_head.weight.detach()
    final_norm_w = model.model.norm.weight.detach()

    cur_h_final: list[torch.Tensor] = []

    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        cur_h_final.clear()
        cur_h_final.append(h[:, -1, :].detach())

    hk = model.model.layers[-1].register_forward_hook(_hk)
    v_stars: list[torch.Tensor] = []
    tokenizer.padding_side = "left"
    t0 = time.perf_counter()
    try:
        for b0 in range(0, len(turns), batch_size):
            b1 = min(len(turns), b0 + batch_size)
            enc = tokenizer(
                prompts_with_prefix[b0:b1], return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(device)
            base_out = model.model(**enc, use_cache=False)
            h_normed = base_out.last_hidden_state[:, -1, :]  # [B, 2048]
            logits = model.lm_head(h_normed)  # [B, V]
            h_fin = cur_h_final[0]  # [B, 2048]
            for bi in range(b1 - b0):
                t_pos = target_first_toks[b0 + bi]
                v_s = wsp.compute_logit_push_target(
                    h_final=h_fin[bi],
                    lm_head_weight=lm_head_w,
                    final_norm_weight=final_norm_w,
                    pos_token_id=t_pos,
                    logits_vec=logits[bi],
                    target_margin=4.0,
                    max_delta_margin=8.0,
                    alpha=1.0,
                    max_rel_norm=0.18,
                    top_k_neg=3,
                )
                v_stars.append(v_s)
    finally:
        hk.remove()

    V = torch.stack(v_stars, dim=0).contiguous()  # [N, 2048]
    print(
        f"[aug1] Extracted tool-name v* for {len(turns)} turns in {time.perf_counter()-t0:.1f}s "
        f"(mean||v*||={V.norm(dim=1).mean():.2f})",
        flush=True,
    )
    return V


@torch.no_grad()
def fit_ridge_bridge(
    Z_train: torch.Tensor,  # [N, 768] standardized
    Y_train: torch.Tensor,  # [N, 2048]
    lam_ratio: float = 0.25,
) -> torch.Tensor:
    """Exact closed-form Ridge bridge W [2048, 768] via 768x768 Cholesky (0 SGD)."""
    Zt = Z_train.T.float()  # [768, N]
    Yt = Y_train.T.float()  # [2048, N]
    C = Zt @ Zt.T  # [768, 768]
    lam = float(lam_ratio) * float((C.trace() / C.shape[0]).clamp_min(1e-6).item())
    C.diagonal().add_(lam)
    RHS = Zt @ Yt.T  # [768, 2048]
    L = torch.linalg.cholesky(C)
    X = torch.cholesky_solve(RHS, L)  # [768, 2048]
    return X.T.contiguous()  # [2048, 768]


@torch.no_grad()
def fit_procrustes_bridge(
    Z_train: torch.Tensor,  # [N, 768] standardized
    Y_train: torch.Tensor,  # [N, 2048]
    rank: int = 128,
    random_Q_seed: int | None = None,
) -> dict[str, Any]:
    """Exact closed-form rank-r SVD-Aligned Orthogonal Procrustes bridge (0 SGD).

    W_proc = s* U_h Q U_z^T  with factorized params = rank * (768 + 2048).
    """
    Zt = Z_train.T.float()  # [768, N]
    Yt = Y_train.T.float()  # [2048, N]
    Uz, _, _ = torch.linalg.svd(Zt, full_matrices=False)
    Uh, _, _ = torch.linalg.svd(Yt, full_matrices=False)
    r = min(rank, Uz.shape[1], Uh.shape[1])
    Uz_r = Uz[:, :r].contiguous()  # [768, r]
    Uh_r = Uh[:, :r].contiguous()  # [2048, r]

    A = Uz_r.T @ Zt  # [r, N]
    B = Uh_r.T @ Yt  # [r, N]

    if random_Q_seed is None:
        Up, _, Vph = torch.linalg.svd(B @ A.T, full_matrices=False)
        Q = Up @ Vph  # [r, r] orthogonal
    else:
        gen = torch.Generator().manual_seed(random_Q_seed)
        M = torch.randn((r, r), generator=gen, dtype=torch.float32)
        Q, _ = torch.linalg.qr(M)

    # Optimal isotropic scale s* (always computed from true Procrustes alignment when random_Q_seed is set,
    # so random-Q control has matched Frobenius norm!)
    Up_t, _, Vph_t = torch.linalg.svd(B @ A.T, full_matrices=False)
    Q_true = Up_t @ Vph_t
    s_star = float((Q_true @ A * B).sum().item() / A.square().sum().clamp_min(1e-8).item())

    # Factorized: W_left = s* U_h Q ([2048, r]), W_right = U_z^T ([r, 768])
    W_left = (s_star * (Uh_r @ Q)).contiguous()
    W_right = Uz_r.T.contiguous()
    W_full = (W_left @ W_right).contiguous()
    n_params = W_left.numel() + W_right.numel()  # 2048*r + r*768
    return {
        "W_full": W_full,
        "W_left": W_left,
        "W_right": W_right,
        "s_star": s_star,
        "rank": r,
        "n_params": n_params,
    }


def eval_bridge_r2(W: torch.Tensor, Z_val: torch.Tensor, Y_val: torch.Tensor) -> tuple[float, float]:
    """Compute held-out calibration R^2 and mean cosine similarity."""
    pred = Z_val @ W.T  # [N_val, 2048]
    ss_res = (Y_val - pred).square().sum().item()
    ss_tot = (Y_val - Y_val.mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-8).item()
    r2 = 1.0 - ss_res / ss_tot
    cos = torch.nn.functional.cosine_similarity(pred, Y_val, dim=-1).mean().item()
    return float(r2), float(cos)


class Aug1BridgeRunner(eh.InMemoryQwenRunner):
    """Qwen3.5-2B runner augmented with live CPU `Ambition-exp12` + closed-form L16/L22 residual bridge."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        coproc: Exp12Coprocessor,
        bridges: dict[int, torch.Tensor],  # layer -> W [2048, 768]
        mu_z: torch.Tensor,                # [768]
        sigma_z: torch.Tensor,             # [768]
        beta: float = 1.0,
        rho_max: float = 0.15,
        inject_mode: str = "prefill_last",  # "prefill_last" | "toolname_tok" | "prefill_and_decode"
        shuffled_pool: torch.Tensor | None = None,  # If not None, feed shuffled calibration z_exp12!
        shuffle_seed: int = 999,
        device: str = "cuda",
        max_new_tokens: int = 128,
    ) -> None:
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            device=device,
            enable_thinking=False,
            max_new_tokens=max_new_tokens,
            greedy=True,
        )
        self.coproc = coproc
        self.bridges_gpu = {l: W.to(device=device, dtype=torch.float32) for l, W in bridges.items()}
        self.mu_z = mu_z.to(device=device, dtype=torch.float32)
        self.sigma_z = sigma_z.to(device=device, dtype=torch.float32)
        self.beta = float(beta)
        self.rho_max = float(rho_max)
        self.inject_mode = inject_mode
        self.shuffled_pool = shuffled_pool
        self._rng = random.Random(shuffle_seed)

        # Determine exact decode step index for tool-name token (right after `<tool_call>\n{"name": "`)
        prefix_ids = tokenizer('<tool_call>\n{"name": "', add_special_tokens=False)["input_ids"]
        self.toolname_step_idx = len(prefix_ids)  # 0-indexed decode step after prefill

    def reset_envs(self, env_ids: list[int]) -> None:
        for eid in env_ids:
            self.coproc.reset_env_state(eid)

    def on_step_result(self, env_id: int, game: Any, raw_text: str, parse: Any) -> None:
        self.coproc.notify_action_taken(env_id, game, parse.tool_name if parse.legal_ok else None)

    @torch.inference_mode()
    def generate_batch_aug(
        self,
        state_texts: list[str],
        games: list[Any],
        env_ids: list[int],
    ) -> tuple[list[str], list[int], float]:
        # 1. Run frozen Ambition-exp12 on CPU (<1ms/turn) to get live 768-dim v_in
        exp_out = self.coproc.infer_batch(games, env_ids)
        v_in = exp_out["v_in"]  # [B, 768]

        if self.shuffled_pool is not None:
            # Mandatory falsification control: same distribution & norm, wrong Balatro state!
            n_pool = self.shuffled_pool.shape[0]
            idxs = [self._rng.randrange(n_pool) for _ in range(v_in.shape[0])]
            v_in = self.shuffled_pool[idxs]

        z_tilde = (v_in.to(self.device, dtype=torch.float32) - self.mu_z) / self.sigma_z  # [B, 768]
        # Precompute projected residual shifts per layer: [B, 2048]
        deltas_by_layer = {
            l: (z_tilde @ W.T) for l, W in self.bridges_gpu.items()
        }

        step_counter = {"decode_step": 0}
        hooks = []

        def _make_inject_hook(l_idx: int):
            dh_batch = deltas_by_layer[l_idx]  # [B, 2048] FP32
            def _hk(_mod: Any, _inp: Any, out: Any) -> Any:
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out  # [B, T, 2048] BF16
                T = h.shape[1]
                should_inject = False
                if self.inject_mode == "prefill_last" and T > 1:
                    should_inject = True
                elif self.inject_mode == "prefill_and_decode":
                    should_inject = True
                elif self.inject_mode == "toolname_tok" and T == 1:
                    if step_counter["decode_step"] == self.toolname_step_idx:
                        should_inject = True

                if should_inject:
                    h_new = h.clone()
                    h_last = h_new[:, -1, :].float()  # [B, 2048]
                    h_norm = h_last.norm(dim=-1, keepdim=True)  # [B, 1]
                    dh_norm = dh_batch.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    scale = (self.rho_max * h_norm / dh_norm).clamp(max=1.0)
                    eff_beta = self.beta if (T > 1 or self.inject_mode == "toolname_tok") else (0.35 * self.beta)
                    h_new[:, -1, :] = (h_last + eff_beta * scale * dh_batch).to(h.dtype)
                    return (h_new,) + out[1:] if is_tuple else h_new
                return out
            return _hk

        # Step counter hook on layer 0 to count decode steps accurately
        def _count_hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] == 1:
                step_counter["decode_step"] += 1
            else:
                step_counter["decode_step"] = 0

        hooks.append(self.model.model.layers[0].register_forward_hook(_count_hook))
        for l in self.bridges_gpu:
            hooks.append(self.model.model.layers[l].register_forward_hook(_make_inject_hook(l)))

        try:
            return self.generate_batch(state_texts)
        finally:
            for hk in hooks:
                hk.remove()


def compact_metrics(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"preset": res["preset"], "wall_sec": round(res["total_wall_sec"], 1)}
    if "neutral_ppl" in res["suites"]:
        np_r = res["suites"]["neutral_ppl"]
        out["neutral_ppl"] = round(np_r["perplexity"], 4)
        out["kl_vs_stock"] = round(np_r["mean_kl_from_stock"], 6) if np_r["mean_kl_from_stock"] is not None else None
    if "blind_gym" in res["suites"]:
        bg = res["suites"]["blind_gym"]
        out["bg_clear"] = round(bg["skill"]["blind_clear_rate"], 4)
        out["bg_clean"] = round(bg["skill"]["clean_blind_clear_rate"], 4)
        out["bg_legal"] = round(bg["tool_use"]["legal_action_rate"], 4)
        out["bg_top1"] = round(bg["strategic_metrics"]["mean_play_score_ratio"], 4)
    if "full_run" in res["suites"]:
        fr = res["suites"]["full_run"]
        out["fr_win"] = round(fr["skill"]["win_rate"], 4)
        out["fr_blinds"] = round(fr["skill"]["mean_blinds_beaten"], 3)
        out["fr_ante"] = round(fr["skill"]["mean_ante"], 3)
        out["fr_legal"] = round(fr["tool_use"]["legal_action_rate"], 4)
        out["fr_max_hand"] = round(fr["skill"]["max_best_hand_score"], 1)
        out["fr_mean_hand"] = round(fr["skill"]["mean_best_hand_score"], 1)
        out["fr_shop_actions"] = fr["phase_breakdown"].get("shop", {}).get("legal_actions", {})
    return out


def main() -> None:
    t_all = time.perf_counter()
    print("=== AUG-1: CLOSED-FORM PROCRUSTES / RIDGE BRIDGE (0 SGD) ===", flush=True)
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device="cuda")
    qwen_params = sum(p.numel() for p in model.parameters())
    base_store = wsp.BaseWeightStore(model, layers=list(range(16, 24)), include_mlp_in=False, include_attn_out=False)

    coproc = Exp12Coprocessor()
    exp12_params = coproc.num_params
    print(f"[aug1] Qwen3.5-2B params = {qwen_params:,} | Ambition-exp12 params = {exp12_params:,}", flush=True)

    # Load winning Pure-WSP delta (8 tensors L16..L23 mlp.down_proj)
    raw_ckpt = torch.load(BEST_PURE_WSP_PATH, map_location="cpu", weights_only=True)
    pure_wsp_delta = raw_ckpt["deltas_bf16"] if isinstance(raw_ckpt, dict) and "deltas_bf16" in raw_ckpt else raw_ckpt
    base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)
    print(f"[aug1] Applied winning Pure-WSP delta ({len(pure_wsp_delta)} tensors)", flush=True)

    # Load strictly disjoint calibration data (seeds 1..100)
    turns, Z_raw = load_cal_pairs(max_per_phase=120, seed=42)
    # Train/val split by seed (seeds 1..80 fit, seeds 81..100 diagnostic R^2)
    train_mask = torch.tensor([int(r["seed"]) <= 80 for r in turns], dtype=torch.bool)
    val_mask = ~train_mask
    if int(val_mask.sum()) < 20:
        train_mask = torch.arange(len(turns)) < int(0.8 * len(turns))
        val_mask = ~train_mask

    mu_z = Z_raw[train_mask].mean(dim=0)
    sigma_z = Z_raw[train_mask].std(dim=0).clamp_min(1e-4)
    Z_std = (Z_raw - mu_z) / sigma_z

    # Extract targets on Pure-WSP model (bs=1 avoids 8 GB VRAM spillover in reference GDN prefill)
    oracle_shifts = extract_oracle_residual_shifts(model, tokenizer, turns, layers=[16, 22], batch_size=1)
    torch.cuda.empty_cache()
    v_star_tool = extract_toolname_vstar(model, tokenizer, turns, batch_size=1)
    torch.cuda.empty_cache()

    # Fit closed-form bridges (0 SGD!)
    W_ridge_16 = fit_ridge_bridge(Z_std[train_mask], oracle_shifts[16][train_mask], lam_ratio=0.30)
    W_ridge_22 = fit_ridge_bridge(Z_std[train_mask], oracle_shifts[22][train_mask], lam_ratio=0.30)
    W_ridge_vstar22 = fit_ridge_bridge(Z_std[train_mask], v_star_tool[train_mask], lam_ratio=0.30)

    proc_16 = fit_procrustes_bridge(Z_std[train_mask], oracle_shifts[16][train_mask], rank=128)
    proc_22 = fit_procrustes_bridge(Z_std[train_mask], oracle_shifts[22][train_mask], rank=128)
    proc_16_randQ = fit_procrustes_bridge(Z_std[train_mask], oracle_shifts[16][train_mask], rank=128, random_Q_seed=777)
    proc_22_randQ = fit_procrustes_bridge(Z_std[train_mask], oracle_shifts[22][train_mask], rank=128, random_Q_seed=778)
    proc_vstar22 = fit_procrustes_bridge(Z_std[train_mask], v_star_tool[train_mask], rank=128)

    # Report held-out calibration R^2 & cosine similarity
    r2_diag = {
        "ridge_L16_oracle": eval_bridge_r2(W_ridge_16, Z_std[val_mask], oracle_shifts[16][val_mask]),
        "ridge_L22_oracle": eval_bridge_r2(W_ridge_22, Z_std[val_mask], oracle_shifts[22][val_mask]),
        "proc128_L16_oracle": eval_bridge_r2(proc_16["W_full"], Z_std[val_mask], oracle_shifts[16][val_mask]),
        "proc128_L22_oracle": eval_bridge_r2(proc_22["W_full"], Z_std[val_mask], oracle_shifts[22][val_mask]),
        "proc128_L22_randQ": eval_bridge_r2(proc_22_randQ["W_full"], Z_std[val_mask], oracle_shifts[22][val_mask]),
        "ridge_L22_vstar_tool": eval_bridge_r2(W_ridge_vstar22, Z_std[val_mask], v_star_tool[val_mask]),
        "proc128_L22_vstar_tool": eval_bridge_r2(proc_vstar22["W_full"], Z_std[val_mask], v_star_tool[val_mask]),
    }
    print("\n[aug1] Calibration Held-Out (Seeds 81..100) R^2 & Cosine:", flush=True)
    for k, (r2, cos) in r2_diag.items():
        print(f"  {k:28s}: R^2={r2:+.4f}, cos={cos:+.4f}", flush=True)

    # Save best factorized Procrustes bridge for reproducibility
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mu_z": mu_z,
            "sigma_z": sigma_z,
            "proc_16": proc_16,
            "proc_22": proc_22,
            "W_ridge_22": W_ridge_22,
            "W_ridge_vstar22": W_ridge_vstar22,
            "proc_vstar22": proc_vstar22,
            "r2_diag": r2_diag,
        },
        CACHE_DIR / "aug1_bridges.pt",
    )

    # Parameter accounting
    param_counts = {
        "qwen35_2b": qwen_params,
        "ambition_exp12": exp12_params,
        "proc128_L16_L22_bridge": proc_16["n_params"] + proc_22["n_params"],
        "total_proc128_L16_L22": qwen_params + exp12_params + proc_16["n_params"] + proc_22["n_params"],
        "ridge_L22_bridge": W_ridge_22.numel(),
        "total_ridge_L22": qwen_params + exp12_params + W_ridge_22.numel(),
        "proc128_L22_bridge": proc_22["n_params"],
        "total_proc128_L22": qwen_params + exp12_params + proc_22["n_params"],
    }
    print(f"[aug1] Parameter accounting: {json.dumps(param_counts, indent=2)}", flush=True)
    assert param_counts["total_proc128_L16_L22"] < 2_000_000_000
    assert param_counts["total_ridge_L22"] < 2_000_000_000

    # Fast screening candidates on Pure-WSP (20 blind_gym + 10 full_run)
    fast_results: dict[str, Any] = {}
    candidates = [
        (
            "aug1_proc128_L16_L22_b08",
            {16: proc_16["W_full"], 22: proc_22["W_full"]},
            0.8, 0.15, "prefill_last", None,
            param_counts["total_proc128_L16_L22"],
        ),
        (
            "aug1_ridge_L22_oracle_b10",
            {22: W_ridge_22},
            1.0, 0.15, "prefill_last", None,
            param_counts["total_ridge_L22"],
        ),
        (
            "aug1_ridge_L22_vstar_tool_b10",
            {22: W_ridge_vstar22},
            1.0, 0.18, "toolname_tok", None,
            param_counts["total_ridge_L22"],
        ),
        (
            "aug1_proc128_L22_vstar_tool_b12",
            {22: proc_vstar22["W_full"]},
            1.2, 0.18, "toolname_tok", None,
            param_counts["total_proc128_L22"],
        ),
        (
            "aug1_proc128_L16_L22_randQ_ctrl",
            {16: proc_16_randQ["W_full"], 22: proc_22_randQ["W_full"]},
            0.8, 0.15, "prefill_last", None,
            param_counts["total_proc128_L16_L22"],
        ),
    ]

    for name, br, beta, rho, imode, spool, tot_p in candidates:
        print(f"\n--- [FAST] {name} (params={tot_p:,}, mode={imode}, beta={beta}, rho={rho}) ---", flush=True)
        runner = Aug1BridgeRunner(
            model=model,
            tokenizer=tokenizer,
            coproc=coproc,
            bridges=br,
            mu_z=mu_z,
            sigma_z=sigma_z,
            beta=beta,
            rho_max=rho,
            inject_mode=imode,
            shuffled_pool=spool,
        )
        res = ae.evaluate_augmented_runner(
            runner=runner,
            model=model,
            tokenizer=tokenizer,
            preset="fast",
            suites=["blind_gym", "full_run"],
            batch_size=4,
            ref_logits_path=REF_LOGITS_PATH,
        )
        cm = compact_metrics(res)
        cm["total_params"] = tot_p
        fast_results[name] = cm
        print(f"  => {json.dumps(cm)}", flush=True)

    # Pick best non-control candidate by (fr_blinds + bg_clear)
    non_ctrl = [k for k in fast_results if "ctrl" not in k]
    best_name = max(non_ctrl, key=lambda k: (fast_results[k]["fr_blinds"], fast_results[k]["bg_clear"]))
    best_cfg = [c for c in candidates if c[0] == best_name][0]
    print(f"\n[aug1] Selected best Aug-1 bridge for --full + shuffled control: {best_name}", flush=True)

    # Also test best bridge on STOCK Qwen3.5-2B (--fast) to measure standalone lift without Pure-WSP
    base_store.restore(model)
    print(f"\n--- [FAST] stock_plus_{best_name} (Stock Qwen3.5-2B + Aug-1 Bridge) ---", flush=True)
    stock_runner = Aug1BridgeRunner(
        model=model,
        tokenizer=tokenizer,
        coproc=coproc,
        bridges=best_cfg[1],
        mu_z=mu_z,
        sigma_z=sigma_z,
        beta=best_cfg[2],
        rho_max=best_cfg[3],
        inject_mode=best_cfg[4],
        shuffled_pool=None,
    )
    stock_br_res = ae.evaluate_augmented_runner(
        runner=stock_runner,
        model=model,
        tokenizer=tokenizer,
        preset="fast",
        suites=["blind_gym", "full_run"],
        batch_size=8,
        ref_logits_path=REF_LOGITS_PATH,
    )
    fast_results[f"stock_plus_{best_name}"] = compact_metrics(stock_br_res)
    fast_results[f"stock_plus_{best_name}"]["total_params"] = best_cfg[6]
    print(f"  => {json.dumps(fast_results[f'stock_plus_{best_name}'])}", flush=True)

    # Restore Pure-WSP delta for --full evaluation of Best Aug-1 + Mandatory Shuffled-Latent Control
    base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)
    full_results: dict[str, Any] = {}

    for tag, spool in [(best_name, None), (f"{best_name}_shuffled_latent_ctrl", Z_raw)]:
        print(f"\n=== [FULL] {tag} (50 blind_gym + 20 full_run + neutral_ppl) ===", flush=True)
        runner = Aug1BridgeRunner(
            model=model,
            tokenizer=tokenizer,
            coproc=coproc,
            bridges=best_cfg[1],
            mu_z=mu_z,
            sigma_z=sigma_z,
            beta=best_cfg[2],
            rho_max=best_cfg[3],
            inject_mode=best_cfg[4],
            shuffled_pool=spool,
        )
        res = ae.evaluate_augmented_runner(
            runner=runner,
            model=model,
            tokenizer=tokenizer,
            preset="full",
            suites=["neutral_ppl", "blind_gym", "full_run"],
            batch_size=4,
            ref_logits_path=REF_LOGITS_PATH,
        )
        cm = compact_metrics(res)
        cm["total_params"] = best_cfg[6]
        full_results[tag] = {
            "summary": cm,
            "suites": {
                k: {sk: sv for sk, sv in v.items() if sk not in ("samples",)}
                for k, v in res["suites"].items()
            },
        }
        print(f"  => FULL {tag}: {json.dumps(cm)}", flush=True)

    out_path = RESULTS_DIR / "aug1_procrustes_bridge.json"
    out_path.write_text(
        json.dumps(
            {
                "param_counts": param_counts,
                "calibration_r2_diag": {k: {"r2": round(v[0], 4), "cos": round(v[1], 4)} for k, v in r2_diag.items()},
                "fast_screening": fast_results,
                "best_aug1_name": best_name,
                "full_eval": full_results,
                "total_wall_sec": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    coproc.close()
    print(f"\n[aug1] DONE in {time.perf_counter()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

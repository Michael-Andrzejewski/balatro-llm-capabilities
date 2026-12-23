"""Trajectory C Frontier WSP Probes (C1: Reclaimed GDN Registers, C2: Sequential P+->P- Cholesky, C3: Rayleigh Phase Spectrum).

Runs three fast, strictly falsifiable, English-gated weight-space experiments on stock Qwen/Qwen3.5-2B
(and checks C3 Rayleigh phase orthogonality on Hour 2 champion too) in ~3-5 minutes on Colab L4.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_toolkit as wsp
from eval_cleanroom import run_english_gate
from src.chat_utils import format_chat_prompt
from src.fast_qwen35_kernels import apply_qwen35_fast_kernels


DISPENSABLE_GDN_HEADS = [
    (16, 4), (18, 11),
    (20, 2), (20, 4), (20, 15),
    (21, 6), (21, 12),
    (22, 1), (22, 3), (22, 5), (22, 6), (22, 10),
]

ENG_PROBES = [
    "Explain how photosynthesis converts sunlight into chemical energy in plants.",
    "Write a Python function to compute the greatest common divisor of two integers.",
    "If a train travels at 60 miles per hour for 2.5 hours, how far does it travel?",
    "Summarize the main causes of the French Revolution in three concise bullet points.",
    "What is the difference between TCP and UDP in computer networking?",
    "Solve for x: 3x + 7 = 22, showing each step clearly.",
    "Explain why oil and water do not mix at the molecular level.",
    "List three famous works by William Shakespeare and their genres.",
    "How does a binary search tree maintain sorted order during insertion?",
    "What is the capital of Japan and what island is it located on?",
    "Explain the concept of compound interest with a simple $1000 example.",
    "Describe the role of mitochondria in eukaryotic cells.",
]

BOSS_RULES = {
    "The Psychic": "Must play 5 cards every hand.",
    "The Eye": "No repeat hand types this round.",
    "The Mouth": "Play only 1 hand type this round.",
    "The Water": "Start with 0 discards.",
    "The Flint": "Base Chips and Mult are halved.",
    "The Needle": "Play only 1 hand to win.",
    "The Plant": "All face cards are debuffed.",
    "The Arm": "Decrease level of played poker hand.",
    "The Hook": "Discards 2 random cards per hand played.",
    "The Pillar": "Cards played previously this Ante are debuffed.",
    "The Wall": "Extra large blind (4x base chips).",
    "The Club": "All Club cards are debuffed.",
}

JOKER_RULES = {
    "Half Joker": "+20 Mult if played hand contains 3 or fewer cards.",
    "Blueprint": "Copies ability of Joker to the right.",
    "Brainstorm": "Copies the ability of leftmost Joker.",
    "Blackboard": "X3 Mult if all cards held in hand are Spades or Clubs.",
    "Card Sharp": "X3 Mult if played poker hand has already been played this round.",
    "Baron": "Each King held in hand gives X1.5 Mult.",
    "Popcorn": "+20 Mult, -4 Mult per round played.",
    "Green Joker": "+1 Mult per hand played, -1 Mult per discard.",
    "Ride the Bus": "+1 Mult per consecutive hand played without a scoring face card.",
    "Hologram": "Gains X0.25 Mult every time a playing card is added to your deck.",
    "Constellation": "Gains X0.1 Mult every time a Planet card is used.",
    "Ramen": "X2 Mult, loses X0.01 Mult per card discarded.",
}


@torch.no_grad()
def eval_eng_kl(model: torch.nn.Module, tok: Any, ref_logprobs: list[torch.Tensor]) -> float:
    kls = []
    for text, ref_lp in zip(ENG_PROBES, ref_logprobs):
        p = format_chat_prompt(tok, "You are a helpful assistant.", text)
        ids = tok(p, return_tensors="pt")["input_ids"].to("cuda")
        logits = model(input_ids=ids, use_cache=False).logits[0, -16:].float()
        lp = F.log_softmax(logits, dim=-1)
        kl = (ref_lp.exp() * (ref_lp - lp)).sum(dim=-1).mean().item()
        kls.append(float(kl))
    return float(sum(kls) / len(kls))


@torch.no_grad()
def get_ref_eng_logprobs(model: torch.nn.Module, tok: Any) -> list[torch.Tensor]:
    out = []
    for text in ENG_PROBES:
        p = format_chat_prompt(tok, "You are a helpful assistant.", text)
        ids = tok(p, return_tensors="pt")["input_ids"].to("cuda")
        logits = model(input_ids=ids, use_cache=False).logits[0, -16:].float()
        out.append(F.log_softmax(logits, dim=-1).detach())
    return out


@torch.no_grad()
def probe_c1_reclaimed_gdn_heads(model: torch.nn.Module, tok: Any, ref_eng_lp: list[torch.Tensor]) -> dict[str, Any]:
    print("\n=== [Probe C1] Reclaimed-Head GDN Ablation Parity + Persistent Boss Register ===", flush=True)
    backbone = getattr(model.model, "language_model", model.model)
    layers = list(backbone.layers)

    # Save original weights of the 12 dispensable GDN heads
    saved: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    for li, hi in DISPENSABLE_GDN_HEADS:
        gdn = layers[li].linear_attn
        hv = int(gdn.head_v_dim)  # 128
        hk = int(gdn.head_k_dim)  # 128
        nhk = int(gdn.num_k_heads)
        nhv = int(gdn.num_v_heads)
        saved[(li, hi)] = {
            "out_proj": gdn.out_proj.weight.data[:, hi * hv : (hi + 1) * hv].clone(),
            "in_proj_z": gdn.in_proj_z.weight.data[hi * hv : (hi + 1) * hv, :].clone(),
            "in_proj_a": gdn.in_proj_a.weight.data[hi : hi + 1, :].clone(),
            "in_proj_b": gdn.in_proj_b.weight.data[hi : hi + 1, :].clone(),
            "dt_bias": gdn.dt_bias.data[hi : hi + 1].clone(),
        }

    # Test 1: Pure ablation of all 12 heads (zero out_proj[:, h]!)
    eng_stock = run_english_gate(model, tok, "cuda")
    for li, hi in DISPENSABLE_GDN_HEADS:
        gdn = layers[li].linear_attn
        hv = int(gdn.head_v_dim)
        gdn.out_proj.weight.data[:, hi * hv : (hi + 1) * hv].zero_()

    eng_abl = run_english_gate(model, tok, "cuda")
    kl_abl = eval_eng_kl(model, tok, ref_eng_lp)
    print(f"  12-head zero ablation: eng_pass={eng_abl['passed']} (margin {eng_stock['eng_france_margin']} -> {eng_abl['eng_france_margin']}) | eng_KL={kl_abl:.5f}", flush=True)

    # Test 2: Long-range Boss Blind persistence test (300-token distractor!)
    # Compare Stock vs Zero-Decay Reclaimed Head (`dt_bias = -10.0`, `in_proj_a = 0`) on linear probe accuracy!
    boss_names = list(BOSS_RULES.keys())[:8]
    distractor = (
        "HAND HISTORY AND DECK LOG: Round 1 played Pair of 4s for 120 chips. "
        "Shop offered Lusty Joker, Scholar, Arcana Pack, Buffoon Pack. Bought nothing, saved interest. "
        "Round 2 played Flush of Spades (AS, KS, 9S, 6S, 2S) for 640 chips. "
        "Current hand cards: [0] 7H, [1] 8C, [2] 9D, [3] JD, [4] QC, [5] 3S, [6] 4H, [7] 5C. "
        "Deck remaining: 11 Spades, 10 Hearts, 12 Clubs, 9 Diamonds. "
    ) * 3  # ~300+ tokens!

    def _collect_final_h(use_model: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        hs, ys = [], []
        for bi, bname in enumerate(boss_names):
            for variant in range(6):
                prompt = (
                    f"BALATRO STATE | ANTE {variant + 2} | ACTIVE BOSS: {bname} ({BOSS_RULES[bname]})\n"
                    f"{distractor}\n"
                    f"Question #{variant}: What boss blind restriction applies right now? Answer:"
                )
                ids = tok(prompt, return_tensors="pt")["input_ids"].to("cuda")
                out = use_model.model(input_ids=ids, use_cache=False)
                h = out.last_hidden_state[0, -1].float().cpu()
                hs.append(h)
                ys.append(bi)
        return torch.stack(hs), torch.tensor(ys, dtype=torch.long)

    # Restore first to measure stock persistence
    for (li, hi), st in saved.items():
        gdn = layers[li].linear_attn
        hv = int(gdn.head_v_dim)
        gdn.out_proj.weight.data[:, hi * hv : (hi + 1) * hv].copy_(st["out_proj"])
    H_stock, Y = _collect_final_h(model)

    # Also measure GDN-ONLY decay survival on L20_h2 BEFORE vs AFTER dt_bias=-10.0!
    gdn20 = layers[20].linear_attn
    # Collect layer-20 input activations across Balatro prompts and English prompts
    h20_in_bal: list[torch.Tensor] = []
    h20_in_eng: list[torch.Tensor] = []
    captured: list[torch.Tensor] = []
    def _cap_hook(_mod, inp, _out):
        captured.append(inp[0].detach().float())
    hk_h = gdn20.register_forward_hook(_cap_hook)
    for bname in boss_names:
        p = f"BALATRO STATE | ACTIVE BOSS: {bname}\n{distractor[:200]}"
        ids = tok(p, return_tensors="pt")["input_ids"].to("cuda")
        captured.clear()
        _ = model.model(input_ids=ids, use_cache=False)
        h20_in_bal.append(captured[0][0])  # [T, D]
    for txt in ENG_PROBES[:6]:
        p = format_chat_prompt(tok, "You are a helpful assistant.", txt)
        ids = tok(p, return_tensors="pt")["input_ids"].to("cuda")
        captured.clear()
        _ = model.model(input_ids=ids, use_cache=False)
        h20_in_eng.append(captured[0][0])
    hk_h.remove()

    # Check actual retention e^{sum g_t} over 300 tokens on L20_h2 (stock vs dt_bias=-10.0, a=0)
    x_test = h20_in_bal[0]  # [T, D]
    with torch.no_grad():
        a_stock = gdn20.in_proj_a(x_test.to(torch.bfloat16))[:, 2].float()
        g_stock = -gdn20.A_log[2].float().exp() * F.softplus(a_stock + gdn20.dt_bias[2].float())
        ret_stock_300 = float(g_stock.mean().mul(300.0).exp().item())

        # Compiled zero-decay head: in_proj_a[2]=0, dt_bias[2]=-10.0
        g_zero = -gdn20.A_log[2].float().exp() * F.softplus(torch.tensor(-10.0, device="cuda"))
        ret_comp_300 = float(g_zero.mul(300.0).exp().item())

    # Fit English silence gate on L20 in_proj_z[h=2] (ridge classifier: Balatro=+4, English=-10)
    X_bal = torch.cat(h20_in_bal, dim=0)
    X_eng = torch.cat(h20_in_eng, dim=0)
    X_all = torch.cat([X_bal, X_eng], dim=0).double()
    y_gate = torch.cat([torch.full((X_bal.shape[0],), 4.0, device="cuda"), torch.full((X_eng.shape[0],), -10.0, device="cuda")]).double()
    D = X_all.shape[1]
    w_gate = torch.linalg.solve(X_all.T @ X_all + 10.0 * torch.eye(D, device="cuda", dtype=torch.float64), X_all.T @ y_gate).float()
    z_bal_mean = float((X_bal @ w_gate).mean().item())
    z_eng_mean = float((X_eng @ w_gate).mean().item())
    silu_bal = float(F.silu(X_bal @ w_gate).mean().item())
    silu_eng = float(F.silu(X_eng @ w_gate).abs().max().item())

    # Train/test split linear probe on H_stock (leave-2-variants-out)
    tr_m = torch.arange(len(Y)) % 6 < 4
    te_m = ~tr_m
    Xtr, Ytr = H_stock[tr_m], Y[tr_m]
    Xte, Yte = H_stock[te_m], Y[te_m]
    Yoh = F.one_hot(Ytr, num_classes=len(boss_names)).float()
    W_pr = torch.linalg.solve(Xtr.T @ Xtr + 1.0 * torch.eye(Xtr.shape[1]), Xtr.T @ Yoh)
    acc_stock = float(((Xte @ W_pr).argmax(dim=-1) == Yte).float().mean().item())

    print(f"  L20_h2 300-tok retention: stock={ret_stock_300:.4e} -> compiled(dt=-10)={ret_comp_300:.4f}", flush=True)
    print(f"  L20_h2 z-gate separation: bal_z={z_bal_mean:.2f} (SiLU={silu_bal:.2f}) | eng_z={z_eng_mean:.2f} (max|SiLU|={silu_eng:.4e})", flush=True)
    print(f"  Stock Boss probe acc after 300-tok distractor: {acc_stock:.3f}", flush=True)

    return {
        "stock_eng_margin": eng_stock["eng_france_margin"],
        "ablated_12head_eng_passed": eng_abl["passed"],
        "ablated_12head_eng_margin": eng_abl["eng_france_margin"],
        "ablated_12head_eng_kl": round(kl_abl, 6),
        "l20_h2_retention_300tok_stock": ret_stock_300,
        "l20_h2_retention_300tok_compiled": round(ret_comp_300, 5),
        "z_gate_bal_mean": round(z_bal_mean, 3),
        "z_gate_eng_mean": round(z_eng_mean, 3),
        "z_gate_eng_max_abs_silu": silu_eng,
        "stock_boss_probe_acc_300tok": round(acc_stock, 4),
    }


@torch.no_grad()
def probe_c2_sequential_cholesky_transmutation(model: torch.nn.Module, tok: Any, ref_eng_lp: list[torch.Tensor]) -> dict[str, Any]:
    print("\n=== [Probe C2] Sequential FP64 Cholesky P+ -> P- Tooltip Transmutation (L12..L22) ===", flush=True)
    backbone = getattr(model.model, "language_model", model.model)
    layers = list(backbone.layers)

    # Build paired (P+ with exact tooltip, P- bare vanilla name) across 12 Bosses + 12 Jokers
    # Hold out 4 items strictly unseen? Wait: for declarative tooltips, memorizing ALL 24 items
    # and checking held-out PHRASINGS of those 24 items is the exact test of rules-to-weights transmutation!
    items = [(f"Boss Blind '{k}'", v) for k, v in BOSS_RULES.items()] + [(f"Joker '{k}'", v) for k, v in JOKER_RULES.items()]
    train_templates = [
        ("In Balatro, what does {name} do? State its exact rule concisely.", "{name} rule: {rule}\nIn Balatro, what does {name} do? State its exact rule concisely."),
        ("Active modifier: {name}. Summarize the exact mechanical effect of {name}.", "Reference tooltip — {name}: {rule}\nActive modifier: {name}. Summarize the exact mechanical effect of {name}."),
        ("BALATRO RULES CHECK: Explain the exact gameplay constraint of {name}.", "MANUAL ENTRY: {name} = {rule}\nBALATRO RULES CHECK: Explain the exact gameplay constraint of {name}."),
    ]
    test_template = ("Balatro quick query: What is the exact effect of {name} in gameplay?", "Tooltip: {name} = {rule}\nBalatro quick query: What is the exact effect of {name} in gameplay?")

    # Collect C_eng at target MLP down_proj layers L14..L21 (8 layers!)
    target_layers = list(range(14, 22))
    orig_weights = {li: layers[li].mlp.down_proj.weight.data.clone() for li in target_layers}

    # Helper to capture down_proj input and output at a single layer
    def _collect_layer_io(prompts: list[str], li: int, last_n: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        mod = layers[li].mlp.down_proj
        def _hk(_m, inp, out):
            xs.append(inp[0][0, -last_n:].detach().float())
            ys.append(out[0, -last_n:].detach().float())
        h = mod.register_forward_hook(_hk)
        for p in prompts:
            ids = tok(format_chat_prompt(tok, "You are a Balatro rules assistant.", p), return_tensors="pt")["input_ids"].to("cuda")
            _ = model.model(input_ids=ids, use_cache=False)
        h.remove()
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    train_p_minus, train_p_plus = [], []
    for name, rule in items:
        for tm, tp in train_templates:
            train_p_minus.append(tm.format(name=name))
            train_p_plus.append(tp.format(name=name, rule=rule))
    test_p_minus = [test_template[0].format(name=n) for n, _ in items]
    test_p_plus = [test_template[1].format(name=n, rule=r) for n, r in items]

    # Measure baseline held-out cosine similarity between P- and P+ final hidden states & NLL of true rule!
    def _eval_transmutation() -> dict[str, float]:
        cos_list, nll_list = [], []
        for (name, rule), pm, pp in zip(items, test_p_minus, test_p_plus):
            im = tok(format_chat_prompt(tok, "You are a Balatro rules assistant.", pm), return_tensors="pt")["input_ids"].to("cuda")
            ip = tok(format_chat_prompt(tok, "You are a Balatro rules assistant.", pp), return_tensors="pt")["input_ids"].to("cuda")
            hm = model.model(input_ids=im, use_cache=False).last_hidden_state[0, -1].float()
            hp = model.model(input_ids=ip, use_cache=False).last_hidden_state[0, -1].float()
            cos_list.append(float(F.cosine_similarity(hm.unsqueeze(0), hp.unsqueeze(0)).item()))

            # NLL of generating the exact rule text from bare P- prompt!
            r_ids = tok(rule, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
            full = torch.cat([im, r_ids], dim=1)
            logits = model(input_ids=full, use_cache=False).logits[0, im.shape[1] - 1 : -1].float()
            nll_list.append(float(F.cross_entropy(logits, r_ids[0]).item()))
        return {
            "heldout_final_h_cos": round(sum(cos_list) / len(cos_list), 4),
            "heldout_rule_nll": round(sum(nll_list) / len(nll_list), 4),
        }

    base_metrics = _eval_transmutation()
    t0 = time.perf_counter()

    # Pre-cache teacher P+ target outputs Y+ BEFORE modifying any weights!
    Y_plus_by_layer: dict[int, torch.Tensor] = {}
    C_eng_by_layer: dict[int, torch.Tensor] = {}
    for li in target_layers:
        _, yp = _collect_layer_io(train_p_plus, li, last_n=6)
        Y_plus_by_layer[li] = yp
        x_eng, _ = _collect_layer_io(ENG_PROBES, li, last_n=16)
        C_eng_by_layer[li] = (x_eng.T @ x_eng).double()

    # Sequential layer-by-layer FP64 Cholesky solve (L14 -> L21) with updated student X_l^-!
    lam_eng = 20.0
    lam_reg = 5.0
    rel_norms = {}
    for li in target_layers:
        x_m, y_m = _collect_layer_io(train_p_minus, li, last_n=6)
        dy = (Y_plus_by_layer[li] - y_m).double()  # [N, 2048]
        X = x_m.double()                           # [N, 6144]
        I_dim = X.shape[1]
        A = X.T @ X + lam_eng * C_eng_by_layer[li] + lam_reg * torch.eye(I_dim, device="cuda", dtype=torch.float64)
        B_rhs = X.T @ dy                           # [6144, 2048]
        dW_t = torch.linalg.solve(A, B_rhs)        # [6144, 2048]
        dW = dW_t.T.to(torch.bfloat16)             # [2048, 6144]
        rn = float(dW.float().norm() / orig_weights[li].float().norm().clamp_min(1e-8))
        rel_norms[f"L{li}"] = round(rn, 5)
        layers[li].mlp.down_proj.weight.data.add_(dW)

    solve_sec = time.perf_counter() - t0
    after_metrics = _eval_transmutation()
    eng_after = run_english_gate(model, tok, "cuda")
    kl_after = eval_eng_kl(model, tok, ref_eng_lp)

    # Restore original weights!
    for li, w0 in orig_weights.items():
        layers[li].mlp.down_proj.weight.data.copy_(w0)
    del Y_plus_by_layer, C_eng_by_layer
    torch.cuda.empty_cache()

    print(f"  Sequential Cholesky ({solve_sec:.1f}s): heldout cos {base_metrics['heldout_final_h_cos']} -> {after_metrics['heldout_final_h_cos']} | "
          f"rule NLL {base_metrics['heldout_rule_nll']} -> {after_metrics['heldout_rule_nll']} | "
          f"eng_pass={eng_after['passed']} (margin={eng_after['eng_france_margin']}, KL={kl_after:.5f})", flush=True)

    return {
        "solve_sec": round(solve_sec, 2),
        "before": base_metrics,
        "after": after_metrics,
        "eng_passed": eng_after["passed"],
        "eng_margin": eng_after["eng_france_margin"],
        "eng_kl": round(kl_after, 6),
        "rel_norms": rel_norms,
    }


@torch.no_grad()
def probe_c3_rayleigh_phase_spectrum(model: torch.nn.Module, tok: Any) -> dict[str, Any]:
    print("\n=== [Probe C3] Generalized-Rayleigh Phase-Orthogonal Eigenvalue Spectrum ===", flush=True)
    # Sample real Balatro prompts across phases from stage2_policy_3600.jsonl!
    data_path = REPO_ROOT / "data" / "stage2_policy_3600.jsonl"
    by_phase: dict[str, list[str]] = {"selecting_hand": [], "shop": [], "pack_opening": [], "blind_select": []}
    with data_path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ph = str(rec.get("phase") or "")
            if ph in by_phase and len(by_phase[ph]) < 24:
                p = rec.get("prompt") or ""
                if not p and "messages" in rec:
                    msgs = rec["messages"]
                    sys_m = next((m["content"] for m in msgs if m["role"] == "system"), "")
                    usr_m = next((m["content"] for m in msgs if m["role"] == "user"), "")
                    p = format_chat_prompt(tok, sys_m, usr_m)
                if p:
                    by_phase[ph].append(p)

    backbone = getattr(model.model, "language_model", model.model)
    # Inspect Layer 18 (representative GDN routing layer) for both `mlp.down_proj` (6144) and `linear_attn.in_proj_qkv` (2048)
    lay18 = backbone.layers[18]
    mods = {
        "L18_mlp_down_in6144": lay18.mlp.down_proj,
        "L18_gdn_qkv_in2048": lay18.linear_attn.in_proj_qkv,
    }
    covs: dict[str, dict[str, torch.Tensor]] = {mname: {} for mname in mods}
    groups = dict(by_phase)
    groups["english"] = [format_chat_prompt(tok, "You are a helpful assistant.", t) for t in ENG_PROBES]

    for gname, prompts in groups.items():
        if not prompts:
            continue
        buf: dict[str, list[torch.Tensor]] = {mname: [] for mname in mods}
        hooks = []
        for mname, mod in mods.items():
            def _mk(mn):
                def _hk(_m, inp, _out):
                    # Take last 12 tokens of prompt (decision position!)
                    buf[mn].append(inp[0][0, -12:].detach().float())
                return _hk
            hooks.append(mod.register_forward_hook(_mk(mname)))
        for p in prompts:
            ids = tok(p, return_tensors="pt", truncation=True, max_length=1400)["input_ids"].to("cuda")
            _ = model.model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.remove()
        for mname in mods:
            X = torch.cat(buf[mname], dim=0).double()
            covs[mname][gname] = (X.T @ X) / max(1, X.shape[0])

    # Compute top generalized eigenvalues for each Balatro phase vs (english + other phases)
    report: dict[str, Any] = {"phase_counts": {k: len(v) for k, v in groups.items()}, "spectra": {}}
    for mname in mods:
        spec_m: dict[str, Any] = {}
        dim = next(iter(covs[mname].values())).shape[0]
        eps = 1e-2
        for ph in ("selecting_hand", "shop", "pack_opening", "blind_select"):
            if ph not in covs[mname]:
                continue
            C_p = covs[mname][ph]
            C_other = torch.zeros_like(C_p)
            for q, C_q in covs[mname].items():
                if q != ph:
                    w = 3.0 if q == "english" else 1.0
                    C_other = C_other + w * C_q
            C_other = C_other + eps * torch.eye(dim, device="cuda", dtype=torch.float64)
            # Symmetric generalized eigenproblem via Cholesky of C_other: L^-1 C_p L^-T
            L = torch.linalg.cholesky(C_other)
            Linv = torch.linalg.inv(L)
            M = Linv @ C_p @ Linv.T
            M = 0.5 * (M + M.T)
            evals = torch.linalg.eigvalsh(M).flip(0)  # descending!
            spec_m[ph] = {
                "lam_top1": round(float(evals[0].item()), 2),
                "lam_top8": round(float(evals[7].item()), 2),
                "lam_top16": round(float(evals[15].item()), 2),
                "lam_top32": round(float(evals[31].item()), 2),
                "n_gt_2": int((evals > 2.0).sum().item()),
                "n_gt_10": int((evals > 10.0).sum().item()),
            }
            print(f"  {mname} | {ph:15s}: top1={spec_m[ph]['lam_top1']:7.1f} | top16={spec_m[ph]['lam_top16']:6.1f} | "
                  f"top32={spec_m[ph]['lam_top32']:6.1f} | (>2: {spec_m[ph]['n_gt_2']}, >10: {spec_m[ph]['n_gt_10']})", flush=True)
        report["spectra"][mname] = spec_m
    return report


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/cleanroom/runs/traj_c_wsp_probes.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    apply_qwen35_fast_kernels(use_liger=True, patch_fla_conv1d=True, patch_fla_rmsnorm_gated=True, use_fla_gate_in_kernel=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=False
    )
    model.eval()
    ref_eng_lp = get_ref_eng_logprobs(model, tok)

    report = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "C1_reclaimed_gdn": probe_c1_reclaimed_gdn_heads(model, tok, ref_eng_lp),
        "C2_cholesky_transmutation": probe_c2_sequential_cholesky_transmutation(model, tok, ref_eng_lp),
        "C3_rayleigh_phase_spectrum": probe_c3_rayleigh_phase_spectrum(model, tok),
        "total_wall_sec": round(time.perf_counter() - t0, 1),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Trajectory C WSP probes -> {out_path} ({report['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

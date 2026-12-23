"""Single-Sample (n=1) Extreme-Information Mechinterp Microscope for Qwen/Qwen3.5-2B.

Designed strictly for the author's Guess-and-Check n=1 protocol:
  - Evaluates EXACTLY ONE (n=1) scenario per invocation (zero batching, zero sweeps).
  - Runs unconstrained greedy generation (`do_sample=False`, zero LogitsProcessor) with
    complete token-by-token probability, entropy, and top-6 competitor logging.
  - Verifies exact tool-call parsing and real `jackdaw` `Legality.VANILLA` stepping.
  - Runs ONE single hooked forward pass (<0.3s) at the key decision position to capture:
      1. Exact top-12 vocab logits & target-vs-foil margin
      2. 24-layer Logit Lens (`L00..L23`) using Qwen3.5's exact `(1 + gamma)` RMSNorm
      3. 24-layer Component DLA (`TokenMixer` GDN/FullAttn vs `SwiGLU MLP`) + exact linearity check
      4. Per-Head DLA across all 48 FullAttn heads AND all 288 GDN heads
      5. Per-Neuron SwiGLU DLA across all 24 * 6,144 = 147,456 neurons (top suppressors & promoters)
      6. Exact Rung-3 LoRA (`dW_r3`) direct residual DLA per layer/module (`o_proj` & `out_proj`)
      7. FullAttn Prompt-Section Attention Map (`L11, L15, L19, L23`) from decision token to prompt blocks
  - Persists:
      * Complete human-readable log -> `results/mechinterp_guess_check/logs/<run_id>.txt`
      * Compact FP32 activation snapshot -> `results/mechinterp_guess_check/snapshots/<run_id>.pt`
        (so subsequent 0-SGD weight edits can be synthesized on CPU with ZERO extra Qwen runtime!)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Avoid slow failed Triton/TCC sandbox compiles; preserve 100% exact PyTorch parity
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
sys.modules["fla"] = None  # type: ignore[assignment]

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


class GentleDutyCycleCriteria(StoppingCriteria):
    """Read-only per-token GPU yield hook (zero logit modification) to keep GPU <= 50% with zero lag spikes."""

    def __init__(self, target_gpu_frac: float = 0.40, min_sleep_sec: float = 0.025, max_sleep_sec: float = 0.055) -> None:
        self.target_gpu_frac = float(target_gpu_frac)
        self.min_sleep_sec = float(min_sleep_sec)
        self.max_sleep_sec = float(max_sleep_sec)
        self._last_resume = time.perf_counter()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if self.target_gpu_frac <= 0.0 or self.target_gpu_frac >= 0.99:
            return False
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        dt_active = max(0.005, min(0.060, now - self._last_resume))
        dt_sleep = dt_active * (1.0 - self.target_gpu_frac) / self.target_gpu_frac
        dt_sleep = max(self.min_sleep_sec, min(self.max_sleep_sec, dt_sleep))
        time.sleep(dt_sleep)
        self._last_resume = time.perf_counter()
        return False

from src.human_balatro_env import parse_tool_call, render_player_view
from src.ladder.eval_rung2 import _format_chat_prompt, _get_eos_ids
from src.mechinterp_blind_gym.train_surgical_13 import apply_low_resource_limits
from src.mechinterp_blind_gym.wsp_common import GQA_LAYERS, extract_lora_factors
from src.mechinterp_guess_check.scenarios import ALL_SCENARIOS, Scenario, build_scenario
from src.wsp_toolkit import canonicalize_param_name

MODEL_ID = "Qwen/Qwen3.5-2B"
DEFAULT_R3_ADAPTER = "checkpoints/ladder/rung3_tm_v2_wsp_a60"
OUT_ROOT = Path("results/mechinterp_guess_check")


def _decode_tok(tok: Any, tid: int) -> str:
    return repr(tok.decode([int(tid)], skip_special_tokens=False))


def _resolve_single_token_id(tok: Any, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Empty tokenization for {text!r}")
    return int(ids[0])


def _load_model_with_edits(
    *,
    use_stock: bool,
    adapter_dir: str,
    r3_scale: float,
    r3_drop_layers: set[int],
    edit_pts: list[str],
    device: str,
) -> tuple[Any, Any, dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map=device,
        use_kernels=False,
    )
    model.eval()
    param_map = dict(model.named_parameters())

    r3_deltas_cpu: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {
        "base": "stock" if use_stock else adapter_dir,
        "r3_scale": r3_scale,
        "r3_drop_layers": sorted(r3_drop_layers),
        "edit_pts": list(edit_pts),
        "applied_edits": [],
    }

    # 1. Merge Rung-3 token-mixer adapter in FP32 -> BF16 (unless --stock)
    if not use_stock and r3_scale != 0.0:
        factors = extract_lora_factors(adapter_dir)
        total_sq = 0.0
        n_mod = 0
        with torch.no_grad():
            for pname, info in factors.items():
                if info["layer"] in r3_drop_layers:
                    continue
                dW = (info["B"] * (float(info["scale"]) * float(r3_scale))) @ info["A"]
                p = param_map[pname]
                w_new = p.detach().float() + dW.to(device=p.device, dtype=torch.float32)
                p.data.copy_(w_new.to(dtype=p.dtype))
                total_sq += float((dW * dW).sum().item())
                n_mod += 1
                # Keep output-projection deltas on CPU for direct Rung-3 DLA attribution!
                if pname.endswith("o_proj.weight") or pname.endswith("out_proj.weight"):
                    r3_deltas_cpu[pname] = dW.cpu()
        meta["r3_n_mod"] = n_mod
        meta["r3_frob"] = round(math.sqrt(total_sq), 5)

    # 2. Stack any 0-SGD .pt weight-delta files in FP32 -> BF16
    for ep in edit_pts:
        raw = torch.load(ep, map_location="cpu", weights_only=False)
        deltas = raw["deltas"] if (isinstance(raw, dict) and "deltas" in raw) else raw
        ep_meta = raw.get("meta", {}) if isinstance(raw, dict) else {}
        tot_sq = 0.0
        n_ep = 0
        with torch.no_grad():
            for raw_name, dW in deltas.items():
                canon = canonicalize_param_name(raw_name)
                p = param_map[canon]
                d_gpu = dW.detach().to(device=p.device, dtype=torch.float32)
                p.data.copy_((p.detach().float() + d_gpu).to(dtype=p.dtype))
                tot_sq += float((d_gpu * d_gpu).sum().item())
                n_ep += 1
        meta["applied_edits"].append(
            {
                "path": ep,
                "n_mod": n_ep,
                "frob": round(math.sqrt(tot_sq), 5),
                "desc": ep_meta.get("description", ""),
            }
        )

    meta["load_sec"] = round(time.perf_counter() - t0, 2)
    return model, tok, r3_deltas_cpu, meta


def _segment_prompt_tokens(tok: Any, full_ids: list[int], prompt_len: int) -> list[tuple[str, int, int]]:
    """Map token ranges of the prompt + prefix to semantic Balatro sections for attention readout."""
    pieces = [tok.decode([tid], skip_special_tokens=False) for tid in full_ids]
    cum_pos: list[int] = []
    acc = 0
    for s in pieces:
        cum_pos.append(acc)
        acc += len(s)
    full_str = "".join(pieces)

    # Locate section headers inside the user prompt
    markers = [
        ("SYSTEM", "<|im_start|>system"),
        ("BALATRO_HDR", "BALATRO |"),
        ("BLINDS_BOSS", "UPCOMING BOSS:"),
        ("BLINDS_BOSS", "ACTIVE BLIND:"),
        ("DECK", "DECK ("),
        ("HAND_LEVELS", "HAND LEVELS:"),
        ("LAST_PLAY", "LAST PLAY:"),
        ("CONSUMABLES", "CONSUMABLES ("),
        ("SHOP_VOUCHERS", "SHOP VOUCHERS:"),
        ("SHOP_BOOSTERS", "SHOP BOOSTERS:"),
        ("JOKERS", "JOKERS ("),
        ("SHOP_CARDS", "SHOP CARDS:"),
        ("PACK", "PACK ("),
        ("HAND", "HAND ("),
        ("HUD", "HUD: "),
        ("LEGAL_TOOLS", "LEGAL TOOLS:"),
        ("ASST_START", "<|im_start|>assistant"),
    ]
    found: list[tuple[int, str]] = []
    for label, needle in markers:
        idx = full_str.find(needle)
        if idx != -1:
            # Find first token index >= idx
            t_idx = 0
            for ti, cpos in enumerate(cum_pos):
                if cpos >= idx:
                    t_idx = ti
                    break
            found.append((t_idx, label))

    found.sort(key=lambda x: x[0])
    # Deduplicate same start index
    dedup: list[tuple[int, str]] = []
    for ti, lb in found:
        if dedup and dedup[-1][0] == ti:
            dedup[-1] = (ti, lb)
        else:
            dedup.append((ti, lb))

    spans: list[tuple[str, int, int]] = []
    for k, (st, lb) in enumerate(dedup):
        en = dedup[k + 1][0] if (k + 1 < len(dedup)) else len(full_ids)
        if en > st:
            if lb == "ASST_START" and len(full_ids) > prompt_len:
                if prompt_len > st:
                    spans.append(("ASST_HDR", st, prompt_len))
                spans.append(("GEN_PREFIX", prompt_len, len(full_ids)))
            else:
                spans.append((lb, st, en))
    return spans


def _auto_detect_probe_prefix(sc: Scenario, raw_output: str) -> tuple[str, str]:
    """Choose the highest-leverage decision token prefix automatically from the generated trace."""
    # 1. If in shop and model wrote `| Plan=` or `| Act=`, zoom right onto `| Plan=` (or `| Act=`)!
    if sc.pv is not None:
        ph = str(sc.pv.get("phase") or "")
        if ph == "shop":
            m_act = re.search(r"\| Act=", raw_output)
            m_plan = re.search(r"\| Plan=", raw_output)
            if m_plan:
                return raw_output[: m_plan.end()], "auto:shop_Plan="
            if m_act:
                return raw_output[: m_act.end()], "auto:shop_Act="
        elif ph == "pack_opening":
            m_plan = re.search(r"\| Plan=", raw_output)
            if m_plan:
                return raw_output[: m_plan.end()], "auto:pack_Plan="
            m_act = re.search(r"\| Act=", raw_output)
            if m_act:
                return raw_output[: m_act.end()], "auto:pack_Act="
            m_name = re.search(r'\{\s*"name"\s*:\s*"', raw_output)
            if m_name and raw_output.lstrip().startswith("<tool_call>"):
                return raw_output[: m_name.end()], "auto:pack_tool_name"
            return "", "auto:pack_tok0"
        elif ph == "selecting_hand":
            m_act = re.search(r"\| Act=", raw_output)
            if m_act:
                return raw_output[: m_act.end()], "auto:hand_Act="
            m_name = re.search(r'\{\s*"name"\s*:\s*"', raw_output)
            if m_name:
                return raw_output[: m_name.end()], "auto:hand_tool_name"
    return "", "auto:tok0"


def _default_target_token(sc: Scenario, prefix: str) -> str:
    if not sc.expected_tools:
        return "The"
    t0 = sc.expected_tools[0]
    if prefix.endswith("| Plan=") or prefix.endswith("| Act="):
        return t0.split("_")[0]  # e.g. "open", "redeem", "use", "pick"
    if prefix.endswith('{"name":"') or prefix.endswith('"name": "'):
        return t0.split("_")[0]
    if sc.pv is not None and str(sc.pv.get("phase")) == "pack_opening" and prefix == "":
        return "<tool_call>"
    return t0.split("_")[0]


@torch.no_grad()
def run_microscope_on_model(
    model: Any,
    tok: Any,
    r3_deltas_cpu: dict[str, torch.Tensor],
    load_meta: dict[str, Any],
    sc: Any,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    enable_thinking = bool(getattr(args, "enable_thinking", False))
    prompt_str = _format_chat_prompt(tok, sc.system_prompt, sc.user_prompt, enable_thinking=enable_thinking)
    enc = tok(prompt_str, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])
    eos_ids = _get_eos_ids(tok)

    # ------------------------------------------------------------------
    # PHASE 1: Unconstrained Greedy n=1 Generation + Per-Token Trace
    # ------------------------------------------------------------------
    gen_sec = 0.0
    gen_ids: list[int] = []
    raw_output = ""
    tok_trace_lines: list[str] = []
    high_entropy_steps: list[tuple[int, str, float, str]] = []
    if not args.skip_gen:
        gen_prompt_str = prompt_str + (args.force_prefix.replace("\\n", "\n") if args.force_prefix else "")
        gen_enc = tok(gen_prompt_str, return_tensors="pt").to(device)
        forced_append_str = ""
        if args.force_append_toks:
            f_pieces = [x for x in args.force_append_toks.split("|") if x != ""]
            f_ids = [_resolve_single_token_id(tok, piece) for piece in f_pieces]
            gen_enc["input_ids"] = torch.cat(
                [gen_enc["input_ids"], torch.tensor([f_ids], dtype=torch.long, device=device)],
                dim=1,
            )
            gen_enc["attention_mask"] = torch.ones_like(gen_enc["input_ids"])
            forced_append_str = "".join(f_pieces)
        gen_in_len = int(gen_enc["input_ids"].shape[1])
        t_gen0 = time.perf_counter()
        duty_frac = float(getattr(args, "gpu_duty_frac", 0.35))
        stop_list = StoppingCriteriaList([GentleDutyCycleCriteria(target_gpu_frac=duty_frac)]) if duty_frac < 0.99 else None
        gen_out = model.generate(
            **gen_enc,
            max_new_tokens=int(args.max_new_tokens),
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=stop_list,
            return_dict_in_generate=True,
            output_scores=True,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gen_sec = round(time.perf_counter() - t_gen0, 2)

        gen_ids = gen_out.sequences[0, gen_in_len:].tolist()
        if enable_thinking:
            raw_tail = tok.decode(gen_ids, skip_special_tokens=False)
            for _eos_tok in ("<|im_end|>", "<|endoftext|>"):
                raw_tail = raw_tail.replace(_eos_tok, "")
        else:
            raw_tail = tok.decode(gen_ids, skip_special_tokens=True)
        raw_output = (args.force_prefix.replace("\\n", "\n") if args.force_prefix else "") + forced_append_str + raw_tail

        for step_i, (tid, score_vec) in enumerate(zip(gen_ids, gen_out.scores)):
            logits = score_vec[0].float()
            probs = F.softmax(logits, dim=-1)
            logp = F.log_softmax(logits, dim=-1)
            ent = float(-(probs * logp).sum().item())
            top_vals, top_ids = torch.topk(logits, k=6)
            top_probs = probs[top_ids]
            chosen_p = float(probs[tid].item())
            chosen_l = float(logits[tid].item())
            comps = []
            for rv, rp, rid in zip(top_vals.tolist(), top_probs.tolist(), top_ids.tolist()):
                if int(rid) == int(tid):
                    continue
                comps.append(f"{_decode_tok(tok, rid)}({rp:.3f},dL={rv - chosen_l:+.2f})")
            t_str = _decode_tok(tok, tid)
            line = (
                f"  t={step_i:03d} id={tid:6d} {t_str:16s} p={chosen_p:.3f} H={ent:.2f} | "
                + " ".join(comps[:4])
            )
            tok_trace_lines.append(line)
            if ent >= 0.35:
                high_entropy_steps.append((step_i, t_str, ent, comps[0] if comps else ""))
        del gen_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Validate action on real jackdaw engine
    parse_summary = "SKIPPED (--skip-gen)" if args.skip_gen else "N/A (non-Balatro scenario)"
    step_outcome_text = ""
    if (not args.skip_gen) and sc.game is not None and sc.pv is not None and sc.legal_actions is not None:
        pr = parse_tool_call(raw_output, sc.pv, sc.legal_actions, enable_macros=True)
        matched_expected = bool(pr.legal_ok and pr.tool_name in sc.expected_tools)
        parse_summary = (
            f"format_ok={pr.format_ok} legal_ok={pr.legal_ok} tool={pr.tool_name} "
            f"args={pr.arguments} err={pr.error_type} ({pr.error_msg}) | "
            f"MATCHES_EXPECTED({sc.expected_tools})={matched_expected}"
        )
        if pr.legal_ok and pr.vanilla_actions:
            try:
                for va in pr.vanilla_actions:
                    sc.game.step(va)
                pv_after = sc.game.player_view(sc.episode_key)
                sh_after = pv_after.get("phase")
                dol_after = (pv_after.get("game") or {}).get("dollars")
                j_after = [j.get("key") for j in (pv_after.get("jokers") or [])]
                c_after = [c.get("key") for c in (pv_after.get("consumables") or [])]
                pk_after = pv_after.get("pack")
                extra = ""
                if pk_after:
                    extra = f" | PACK={pk_after.get('kind')}:{[c.get('key') for c in (pk_after.get('cards') or [])]}"
                if pv_after.get("last_score"):
                    extra += f" | LAST_SCORE={pv_after.get('last_score')}"
                step_outcome_text = (
                    f"STEPPED_OK -> phase={sh_after} $={dol_after} jokers={j_after} cons={c_after}{extra}"
                )
            except Exception as exc:
                step_outcome_text = f"STEP_EXCEPTION: {exc}"
    elif not args.skip_gen:
        has_leak = ("<tool_call>" in raw_output) or ("</tool_call>" in raw_output) or raw_output.lstrip().startswith("R: ")
        parse_summary = f"ENGLISH_CONTROL | leak={has_leak} | len_chars={len(raw_output)}"

    # ------------------------------------------------------------------
    # PHASE 2: Single-Forward White-Box Mechinterp Reading (<0.3s!)
    # ------------------------------------------------------------------
    probe_ids: torch.Tensor
    if args.probe_step is not None and gen_ids:
        k_step = max(0, min(int(args.probe_step), len(gen_ids)))
        probe_mode = f"gen_step:{k_step}"
        prefix_ids = gen_ids[:k_step]
        probe_prefix = tok.decode(prefix_ids, skip_special_tokens=False)
        if prefix_ids:
            extra_t = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            probe_ids = torch.cat([enc["input_ids"], extra_t], dim=1)
        else:
            probe_ids = enc["input_ids"]
    else:
        if args.probe_prefix is not None:
            probe_prefix = args.probe_prefix.replace("\\n", "\n")
            probe_mode = "explicit"
        else:
            probe_prefix, probe_mode = _auto_detect_probe_prefix(sc, raw_output)

        matched_gen_ids: list[int] | None = None
        if gen_ids and (not args.force_prefix) and probe_prefix:
            for k in range(1, len(gen_ids) + 1):
                if tok.decode(gen_ids[:k], skip_special_tokens=(not enable_thinking)) == probe_prefix:
                    matched_gen_ids = gen_ids[:k]
                    probe_mode += f":exact_gen[:{k}]"
                    break

        if matched_gen_ids is not None:
            probe_ids = torch.cat(
                [enc["input_ids"], torch.tensor([matched_gen_ids], dtype=torch.long, device=device)],
                dim=1,
            )
        else:
            full_probe_str = prompt_str + probe_prefix
            probe_ids = tok(full_probe_str, return_tensors="pt").to(device)["input_ids"]

    if args.probe_append_toks:
        append_pieces = [x for x in args.probe_append_toks.split("|") if x != ""]
        append_ids = [_resolve_single_token_id(tok, piece) for piece in append_pieces]
        probe_ids = torch.cat(
            [probe_ids, torch.tensor([append_ids], dtype=torch.long, device=device)],
            dim=1,
        )
        probe_prefix = probe_prefix + "".join(append_pieces)
        probe_mode += f"+append({append_pieces})"

    seq_len = int(probe_ids.shape[1])
    dec_pos = seq_len - 1

    # Capture hooks across all 24 layers
    n_layers = len(model.model.layers)
    resid_after_layer: list[torch.Tensor] = [torch.empty(0)] * n_layers
    mixer_delta: list[torch.Tensor] = [torch.empty(0)] * n_layers
    mlp_delta: list[torch.Tensor] = [torch.empty(0)] * n_layers
    mlp_in_dec: list[torch.Tensor] = [torch.empty(0)] * n_layers      # [2048] input to gate_proj/up_proj
    mlp_act_dec: list[torch.Tensor] = [torch.empty(0)] * n_layers     # [6144] input to down_proj
    mlp_act_nondec: list[torch.Tensor] = [torch.empty(0)] * n_layers  # [M, 6144] non-decision tokens for K_neg
    mlp_in_nondec: list[torch.Tensor] = [torch.empty(0)] * n_layers   # [M, 2048] non-decision tokens for K_neg
    attn_o_in_dec: dict[int, torch.Tensor] = {}                       # [2048] input to self_attn.o_proj
    gdn_out_in_dec: dict[int, torch.Tensor] = {}                      # [2048] input to linear_attn.out_proj
    full_attn_weights: dict[int, torch.Tensor] = {}                   # [n_heads, seq_len] at dec_pos
    embed_dec_box: list[torch.Tensor] = []
    h_pre_norm_box: list[torch.Tensor] = []

    # Subsample non-decision positions (exclude pos 0 sink and dec_pos; up to 96 evenly spaced tokens)
    nondec_idx = [i for i in range(1, max(1, dec_pos))]
    if len(nondec_idx) > 96:
        stride = len(nondec_idx) / 96.0
        nondec_idx = [nondec_idx[int(k * stride)] for k in range(96)]
    nondec_t = torch.tensor(nondec_idx, dtype=torch.long, device=device)

    hooks = []
    hooks.append(
        model.model.embed_tokens.register_forward_hook(
            lambda _m, _i, out: embed_dec_box.append(out[0, dec_pos].detach().float().cpu())
        )
    )
    hooks.append(
        model.model.norm.register_forward_pre_hook(
            lambda _m, inp: h_pre_norm_box.append(inp[0][0, dec_pos].detach().float().cpu())
        )
    )

    for l_idx in range(n_layers):
        blk = model.model.layers[l_idx]

        def _mk_layer_hook(li: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                resid_after_layer[li] = h[0, dec_pos].detach().float().cpu()
            return _hk

        def _mk_mlp_hook(li: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                mlp_delta[li] = out[0, dec_pos].detach().float().cpu()
            return _hk

        def _mk_mlp_in_hook(li: int):
            def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0][0].detach()
                mlp_in_dec[li] = x[dec_pos].float().cpu()
                if len(nondec_idx) > 0:
                    mlp_in_nondec[li] = x[nondec_t].float().cpu()
            return _hk

        def _mk_mlp_act_hook(li: int):
            def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0][0].detach()
                mlp_act_dec[li] = x[dec_pos].float().cpu()
                if len(nondec_idx) > 0:
                    mlp_act_nondec[li] = x[nondec_t].float().cpu()
            return _hk

        hooks.append(blk.register_forward_hook(_mk_layer_hook(l_idx)))
        hooks.append(blk.mlp.register_forward_hook(_mk_mlp_hook(l_idx)))
        mlp_in_mod = getattr(blk.mlp, "gate_proj", getattr(blk.mlp, "gate_up_proj", blk.mlp))
        hooks.append(mlp_in_mod.register_forward_pre_hook(_mk_mlp_in_hook(l_idx)))
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_mk_mlp_act_hook(l_idx)))

        if blk.block_type == "full_attention":
            def _mk_attn_hook(li: int):
                def _hk(_m: Any, _i: Any, out: Any) -> None:
                    h_out, aw = out
                    mixer_delta[li] = h_out[0, dec_pos].detach().float().cpu()
                    if aw is not None:
                        # aw: [1, n_heads, seq_len, seq_len]
                        full_attn_weights[li] = aw[0, :, dec_pos, :].detach().float().cpu()
                return _hk

            def _mk_o_in_hook(li: int):
                def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    attn_o_in_dec[li] = inp[0][0, dec_pos].detach().float().cpu()
                return _hk

            hooks.append(blk.self_attn.register_forward_hook(_mk_attn_hook(l_idx)))
            hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(_mk_o_in_hook(l_idx)))
        else:
            def _mk_gdn_hook(li: int):
                def _hk(_m: Any, _i: Any, out: Any) -> None:
                    mixer_delta[li] = out[0, dec_pos].detach().float().cpu()
                return _hk

            def _mk_gdn_in_hook(li: int):
                def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    gdn_out_in_dec[li] = inp[0][0, dec_pos].detach().float().cpu()
                return _hk

            hooks.append(blk.linear_attn.register_forward_hook(_mk_gdn_hook(l_idx)))
            hooks.append(blk.linear_attn.out_proj.register_forward_pre_hook(_mk_gdn_in_hook(l_idx)))

    # Temporarily switch to eager attention ONLY for this 1 single forward pass to read exact attn_weights!
    prev_attn_impl = getattr(model.config, "_attn_implementation", "sdpa")
    t_fwd0 = time.perf_counter()
    try:
        model.config._attn_implementation = "eager"
        out_probe = model.model(input_ids=probe_ids, use_cache=False, return_dict=True)
        h_final_normed = out_probe.last_hidden_state[0, dec_pos].detach()
        logits_dec = model.lm_head(h_final_normed).float().cpu()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        model.config._attn_implementation = prev_attn_impl
        for hk in hooks:
            hk.remove()
    fwd_sec = round(time.perf_counter() - t_fwd0, 2)

    # Resolve target and foil token IDs
    probs_dec = F.softmax(logits_dec, dim=-1)
    top12_vals, top12_ids = torch.topk(logits_dec, k=12)
    top1_id = int(top12_ids[0].item())

    target_str = args.target_tok if args.target_tok is not None else _default_target_token(sc, probe_prefix)
    target_id = _resolve_single_token_id(tok, target_str)
    if args.foil_tok is not None:
        foil_id = _resolve_single_token_id(tok, args.foil_tok)
    else:
        foil_id = top1_id if top1_id != target_id else int(top12_ids[1].item())

    target_logit = float(logits_dec[target_id].item())
    foil_logit = float(logits_dec[foil_id].item())
    final_margin = target_logit - foil_logit

    # Exact Qwen3.5 RMSNorm linearization at dec_pos:
    # logit(t) - logit(f) = (h_pre / rms_final) * (1 + gamma) . (W_lm[t] - W_lm[f])
    h_pre = h_pre_norm_box[0]  # [2048] FP32 CPU
    gamma_plus_1 = (1.0 + model.model.norm.weight.detach().float().cpu())  # [2048]
    rms_final = float(torch.sqrt(h_pre.square().mean() + 1e-6).item())
    w_lm_tgt = model.lm_head.weight[target_id].detach().float().cpu()
    w_lm_foil = model.lm_head.weight[foil_id].detach().float().cpu()
    u_diff = gamma_plus_1 * (w_lm_tgt - w_lm_foil)  # [2048]
    u_exact = u_diff / rms_final                    # dot(delta_h, u_exact) == exact logit diff contribution!

    # 1. 24-layer Logit Lens (apply exact final RMSNorm + lm_head on GPU in 1 tiny batched call)
    resid_stack = torch.stack(resid_after_layer, dim=0)  # [24, 2048]
    r_rms = torch.sqrt(resid_stack.square().mean(dim=-1, keepdim=True) + 1e-6)
    r_normed = (resid_stack / r_rms) * gamma_plus_1.unsqueeze(0)
    lens_logits = model.lm_head(r_normed.to(device=device, dtype=model.lm_head.weight.dtype)).float().cpu()

    lens_lines: list[str] = []
    for li in range(n_layers):
        lvec = lens_logits[li]
        lt = float(lvec[target_id].item())
        lf = float(lvec[foil_id].item())
        t3_v, t3_i = torch.topk(lvec, k=3)
        t3_s = " ".join(f"{_decode_tok(tok, idx)}({val:.1f})" for val, idx in zip(t3_v.tolist(), t3_i.tolist()))
        btype = "ATTN" if li in GQA_LAYERS else "GDN "
        lens_lines.append(
            f"  L{li:02d} ({btype}) | margin={lt - lf:+7.2f} (tgt={lt:+6.2f}, foil={lf:+6.2f}) | top3: {t3_s}"
        )

    # 2. 24-layer Exact Component DLA (Mixer vs MLP)
    embed_dla = float((embed_dec_box[0] @ u_exact).item())
    dla_lines: list[str] = []
    sum_mix = 0.0
    sum_mlp = 0.0
    for li in range(n_layers):
        dm = float((mixer_delta[li] @ u_exact).item())
        dp = float((mlp_delta[li] @ u_exact).item())
        sum_mix += dm
        sum_mlp += dp
        tot = dm + dp
        bar_n = min(20, int(abs(tot) * 3.0))
        bar = ("+" if tot >= 0 else "-") * bar_n
        btype = "ATTN" if li in GQA_LAYERS else "GDN "
        dla_lines.append(
            f"  L{li:02d} ({btype}) | mixer={dm:+7.3f} | mlp={dp:+7.3f} | total={tot:+7.3f} | {bar}"
        )
    dla_total = embed_dla + sum_mix + sum_mlp

    # 3. Per-Head DLA (All 48 FullAttn heads + All 288 GDN heads)
    attn_head_dlas: list[tuple[float, int, int]] = []
    for li in sorted(attn_o_in_dec.keys()):
        W_o = model.model.layers[li].self_attn.o_proj.weight.detach().float().cpu()  # [2048, 2048]
        x_o = attn_o_in_dec[li]  # [2048]
        n_h = int(model.config.num_attention_heads)
        hd = W_o.shape[1] // n_h
        # head h contributes W_o[:, h*hd:(h+1)*hd] @ x_o[h*hd:(h+1)*hd]
        v_o = W_o.T @ u_exact  # [2048]
        prod = x_o * v_o
        for h_i in range(n_h):
            val = float(prod[h_i * hd : (h_i + 1) * hd].sum().item())
            attn_head_dlas.append((val, li, h_i))
    attn_head_dlas.sort(key=lambda x: x[0])

    gdn_head_dlas: list[tuple[float, int, int]] = []
    for li in sorted(gdn_out_in_dec.keys()):
        W_out = model.model.layers[li].linear_attn.out_proj.weight.detach().float().cpu()  # [2048, 2048]
        x_out = gdn_out_in_dec[li]
        n_h = 16  # Qwen3.5-2B GDN has 16 value heads * 128 = 2048
        hd = W_out.shape[1] // n_h
        v_out = W_out.T @ u_exact
        prod = x_out * v_out
        for h_i in range(n_h):
            val = float(prod[h_i * hd : (h_i + 1) * hd].sum().item())
            gdn_head_dlas.append((val, li, h_i))
    gdn_head_dlas.sort(key=lambda x: x[0])

    # 4. Exact Per-Neuron SwiGLU DLA across ALL 24 * 6144 = 147,456 neurons!
    neuron_records: list[tuple[float, int, int, float]] = []  # (dla, layer, neuron_idx, act)
    for li in range(n_layers):
        W_down = model.model.layers[li].mlp.down_proj.weight.detach().float().cpu()  # [2048, 6144]
        a_l = mlp_act_dec[li]  # [6144]
        w_dot_u = W_down.T @ u_exact  # [6144]
        c_l = a_l * w_dot_u
        # Keep top 8 pos and top 8 neg per layer to merge globally
        neg_v, neg_i = torch.topk(c_l, k=8, largest=False)
        pos_v, pos_i = torch.topk(c_l, k=8, largest=True)
        for val, ni in zip(neg_v.tolist(), neg_i.tolist()):
            neuron_records.append((float(val), li, int(ni), float(a_l[ni].item())))
        for val, ni in zip(pos_v.tolist(), pos_i.tolist()):
            neuron_records.append((float(val), li, int(ni), float(a_l[ni].item())))
    neuron_records.sort(key=lambda x: x[0])

    # 5. Direct Rung-3 LoRA Output-Projection DLA (`dW_r3[o_proj/out_proj] @ x · u_exact`)
    r3_dla_records: list[tuple[float, int, str]] = []
    r3_total_direct = 0.0
    for pname, dW in r3_deltas_cpu.items():
        li = int(pname.split(".")[2])
        if pname.endswith("o_proj.weight") and li in attn_o_in_dec:
            val = float(((dW @ attn_o_in_dec[li]) @ u_exact).item())
            r3_dla_records.append((val, li, "self_attn.o_proj"))
            r3_total_direct += val
        elif pname.endswith("out_proj.weight") and li in gdn_out_in_dec:
            val = float(((dW @ gdn_out_in_dec[li]) @ u_exact).item())
            r3_dla_records.append((val, li, "linear_attn.out_proj"))
            r3_total_direct += val
    r3_dla_records.sort(key=lambda x: x[0])

    # 6. FullAttn Prompt-Section Attention Map (`L11, L15, L19, L23`)
    spans = _segment_prompt_tokens(tok, probe_ids[0].tolist(), prompt_len)
    attn_map_lines: list[str] = []
    # Focus on top 8 FullAttn heads by |DLA| in L11, L15, L19, L23
    late_attn_heads = [h for h in attn_head_dlas if h[1] in (11, 15, 19, 23)]
    late_attn_heads.sort(key=lambda x: abs(x[0]), reverse=True)
    for dla_v, li, hi in late_attn_heads[:8]:
        if li not in full_attn_weights:
            continue
        aw = full_attn_weights[li][hi]  # [seq_len]
        sec_scores = []
        for lb, st, en in spans:
            mass = float(aw[st:en].sum().item())
            if mass >= 0.02:
                sec_scores.append((mass, lb))
        sec_scores.sort(reverse=True)
        sec_str = " ".join(f"{lb}:{m:.2f}" for m, lb in sec_scores[:6])
        attn_map_lines.append(f"  L{li:02d} H{hi} (DLA={dla_v:+6.3f}) -> {sec_str}")

    # ------------------------------------------------------------------
    # Assemble Complete Human-Readable Log & Save Snapshot
    # ------------------------------------------------------------------
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "snapshots").mkdir(parents=True, exist_ok=True)

    run_id = args.run_id or f"{sc.name}_{'stock' if args.stock else 'r3'}_{int(time.time())}"
    log_path = OUT_ROOT / "logs" / f"{run_id}.txt"
    snap_path = OUT_ROOT / "snapshots" / f"{run_id}.pt"

    lines: list[str] = []
    lines.append("=" * 96)
    lines.append(f"N=1 MECHINTERP MICROSCOPE LOG :: {run_id}")
    lines.append("=" * 96)
    lines.append(f"Scenario      : {sc.name}  [{sc.rung}]")
    lines.append(f"Description   : {sc.description}")
    lines.append(f"Gold Hint     : {sc.gold_hint}")
    lines.append(f"Model / Edits : {json.dumps(load_meta)}")
    lines.append(f"Timing (s)    : load={load_meta['load_sec']}s | gen={gen_sec}s ({len(gen_ids)} toks) | microscope_fwd={fwd_sec}s | prompt_toks={prompt_len}")
    lines.append("")
    lines.append("--- VERBATIM USER PROMPT ---")
    lines.append(sc.user_prompt)
    lines.append("")
    lines.append("--- FULL RAW GENERATED OUTPUT ---")
    lines.append(raw_output)
    lines.append("")
    lines.append("--- ENGINE VALIDATION & OUTCOME ---")
    lines.append(f"Parse : {parse_summary}")
    if step_outcome_text:
        lines.append(f"Step  : {step_outcome_text}")
    lines.append("")
    lines.append(f"--- HIGH-ENTROPY BIFURCATION TOKENS (H >= 0.35, count={len(high_entropy_steps)}) ---")
    for st, ts, hv, c0 in high_entropy_steps:
        lines.append(f"  t={st:03d} chosen={ts:14s} H={hv:.2f} runner_up={c0}")
    lines.append("")
    lines.append(f"--- COMPLETE PER-TOKEN GENERATION TRACE ({len(gen_ids)} tokens) ---")
    lines.extend(tok_trace_lines)
    lines.append("")
    lines.append("=" * 96)
    lines.append(f"WHITE-BOX MICROSCOPE AT DECISION SITE ({probe_mode}, seq_len={seq_len}, dec_pos={dec_pos})")
    lines.append(f"Probe Prefix  : {probe_prefix!r}")
    tail_toks = [(int(tid), _decode_tok(tok, int(tid))) for tid in probe_ids[0, max(prompt_len, seq_len - 8):].tolist()]
    lines.append(f"Probe Tail IDs: {tail_toks}")
    lines.append(f"Target Token  : {_decode_tok(tok, target_id)} (id={target_id}) logit={target_logit:+.3f} p={float(probs_dec[target_id]):.5f}")
    lines.append(f"Foil Token    : {_decode_tok(tok, foil_id)} (id={foil_id}) logit={foil_logit:+.3f} p={float(probs_dec[foil_id]):.5f}")
    lines.append(f"EXACT MARGIN  : target - foil = {final_margin:+.3f}  (rms_final={rms_final:.3f}, ||u_exact||={float(u_exact.norm()):.3f})")
    lines.append("=" * 96)
    lines.append("--- TOP-12 VOCAB LOGITS AT DECISION SITE ---")
    for rank_i, (lv, lid) in enumerate(zip(top12_vals.tolist(), top12_ids.tolist()), 1):
        lines.append(
            f"  #{rank_i:02d} {_decode_tok(tok, lid):18s} id={lid:6d} logit={lv:+7.3f} p={float(probs_dec[lid]):.5f}"
        )
    lines.append("")
    lines.append("--- 24-LAYER LOGIT LENS (EXACT QWEN3.5 (1+gamma) RMSNORM) ---")
    lines.extend(lens_lines)
    lines.append("")
    lines.append(f"--- 24-LAYER COMPONENT DLA (embed={embed_dla:+.3f} + mixer={sum_mix:+.3f} + mlp={sum_mlp:+.3f} = {dla_total:+.3f} vs exact {final_margin:+.3f}) ---")
    lines.extend(dla_lines)
    lines.append("")
    lines.append("--- FULL-ATTENTION HEAD DLA (48 heads: top 8 suppressors / top 8 promoters) ---")
    lines.append("  Suppressors (push FOIL): " + "  ".join(f"L{l:02d}H{h}({v:+.3f})" for v, l, h in attn_head_dlas[:8]))
    lines.append("  Promoters   (push TGT) : " + "  ".join(f"L{l:02d}H{h}({v:+.3f})" for v, l, h in reversed(attn_head_dlas[-8:])))
    lines.append("")
    lines.append("--- GDN HEAD DLA (288 heads: top 8 suppressors / top 8 promoters) ---")
    lines.append("  Suppressors (push FOIL): " + "  ".join(f"L{l:02d}H{h}({v:+.3f})" for v, l, h in gdn_head_dlas[:8]))
    lines.append("  Promoters   (push TGT) : " + "  ".join(f"L{l:02d}H{h}({v:+.3f})" for v, l, h in reversed(gdn_head_dlas[-8:])))
    lines.append("")
    lines.append("--- SWIGLU NEURON DLA (147,456 neurons: top 12 suppressors / top 12 promoters) ---")
    lines.append("  Top Suppressors (push FOIL):")
    for v, l, ni, act_v in neuron_records[:12]:
        lines.append(f"    L{l:02d} N{ni:4d} | dla={v:+7.3f} | act={act_v:+7.3f}")
    lines.append("  Top Promoters (push TARGET):")
    for v, l, ni, act_v in reversed(neuron_records[-12:]):
        lines.append(f"    L{l:02d} N{ni:4d} | dla={v:+7.3f} | act={act_v:+7.3f}")
    lines.append("")
    if r3_dla_records:
        lines.append(f"--- RUNG-3 LORA DIRECT OUTPUT-PROJ DLA (sum={r3_total_direct:+.3f} across 24 o_proj/out_proj) ---")
        lines.append("  Strongest R3 LoRA Suppressors: " + "  ".join(f"L{l:02d}({m.split('.')[1]}:{v:+.3f})" for v, l, m in r3_dla_records[:8]))
        lines.append("  Strongest R3 LoRA Promoters  : " + "  ".join(f"L{l:02d}({m.split('.')[1]}:{v:+.3f})" for v, l, m in reversed(r3_dla_records[-6:])))
        lines.append("")
    lines.append("--- FULL-ATTENTION PROMPT-SECTION ATTENTION MAP (Top 8 active L11/15/19/23 heads) ---")
    lines.extend(attn_map_lines)
    lines.append("")
    lines.append("=" * 96)

    full_log_text = "\n".join(lines) + "\n"
    log_path.write_text(full_log_text, encoding="utf-8")

    if not args.no_snapshot:
        snap = {
            "run_id": run_id,
            "scenario": sc.name,
            "rung": sc.rung,
            "load_meta": load_meta,
            "raw_output": raw_output,
            "gen_ids": gen_ids,
            "probe_prefix": probe_prefix,
            "probe_mode": probe_mode,
            "target_id": target_id,
            "target_str": _decode_tok(tok, target_id),
            "foil_id": foil_id,
            "foil_str": _decode_tok(tok, foil_id),
            "final_margin": final_margin,
            "rms_final": rms_final,
            "h_pre_norm": h_pre.half(),
            "u_exact": u_exact.float(),
            "u_diff": u_diff.float(),
            "resid_by_layer": resid_stack.half(),                  # [24, 2048]
            "mlp_in_dec": torch.stack(mlp_in_dec, dim=0).half(),   # [24, 2048]
            "mlp_act_dec": torch.stack(mlp_act_dec, dim=0).half(), # [24, 6144]
            "mlp_in_nondec": {li: mlp_in_nondec[li].half() for li in range(n_layers) if mlp_in_nondec[li].numel() > 0},
            "mlp_act_nondec": {li: mlp_act_nondec[li].half() for li in range(n_layers) if mlp_act_nondec[li].numel() > 0},
            "attn_o_in_dec": {li: t.half() for li, t in attn_o_in_dec.items()},
            "gdn_out_in_dec": {li: t.half() for li, t in gdn_out_in_dec.items()},
        }
        torch.save(snap, snap_path)

    print(f"SAVED_LOG={log_path}")
    if not args.no_snapshot:
        print(f"SAVED_SNAPSHOT={snap_path}")
    print(f"TIMING load={load_meta['load_sec']}s gen={gen_sec}s fwd={fwd_sec}s | margin={final_margin:+.3f} | {parse_summary}")

    return {
        "run_id": run_id,
        "log_path": str(log_path),
        "snap_path": str(snap_path) if not args.no_snapshot else None,
        "load_sec": load_meta.get("load_sec", 0.0),
        "gen_sec": gen_sec,
        "fwd_sec": fwd_sec,
        "gen_toks": len(gen_ids),
        "margin": final_margin,
        "parse_summary": parse_summary,
        "step_outcome": step_outcome_text,
    }


@torch.no_grad()
def run_microscope(args: argparse.Namespace) -> None:
    apply_low_resource_limits(vram_fraction=0.78)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sc = build_scenario(args.scenario)
    r3_drop = (
        {int(x) for x in args.r3_drop_layers.split(",") if x.strip()}
        if args.r3_drop_layers
        else set()
    )
    edit_pts = [p.strip() for p in (args.edit_pt or []) if p.strip()]

    model, tok, r3_deltas_cpu, load_meta = _load_model_with_edits(
        use_stock=bool(args.stock),
        adapter_dir=args.adapter_dir,
        r3_scale=float(args.r3_scale),
        r3_drop_layers=r3_drop,
        edit_pts=edit_pts,
        device=device,
    )
    run_microscope_on_model(model, tok, r3_deltas_cpu, load_meta, sc, args, device)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="n=1 Extreme-Information Mechinterp Microscope")
    p.add_argument("--scenario", required=True, choices=ALL_SCENARIOS)
    p.add_argument("--run-id", default=None)
    p.add_argument("--stock", action="store_true", help="Run pure Stock Qwen3.5-2B instead of Rung 3")
    p.add_argument("--adapter-dir", default=DEFAULT_R3_ADAPTER)
    p.add_argument("--r3-scale", type=float, default=1.0)
    p.add_argument("--r3-drop-layers", default="", help="Comma-separated layer indices to drop from R3 LoRA")
    p.add_argument("--edit-pt", action="append", default=[], help="0-SGD .pt weight delta file (repeatable)")
    p.add_argument("--probe-prefix", default=None, help="Explicit assistant prefix for 1-pass microscope")
    p.add_argument("--probe-step", type=int, default=None, help="Exact gen_ids[:k] step to probe (zero BPE mismatch)")
    p.add_argument("--probe-append-toks", default=None, help="Pipe-delimited single tokens appended to probe_ids (e.g. 'pick|[|0')")
    p.add_argument("--force-prefix", default=None, help="Optional forced-prefix oracle check during gen")
    p.add_argument("--force-append-toks", default=None, help="Pipe-delimited single tokens appended to force-prefix without BPE merge")
    p.add_argument("--skip-gen", action="store_true", help="Run ONLY the 0.2s single-forward microscope")
    p.add_argument("--target-tok", default=None, help="Explicit desired next token at decision site")
    p.add_argument("--foil-tok", default=None, help="Explicit foil token (default: top-1 predicted)")
    p.add_argument("--max-new-tokens", type=int, default=240)
    p.add_argument("--no-snapshot", action="store_true")
    args = p.parse_args()
    run_microscope(args)


if __name__ == "__main__":
    main()

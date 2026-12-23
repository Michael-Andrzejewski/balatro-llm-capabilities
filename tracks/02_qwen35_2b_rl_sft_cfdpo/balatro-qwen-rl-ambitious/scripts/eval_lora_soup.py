"""Exact-Delta LoRA Greedy Model Soup Evaluator & Stacked-Rank PEFT Exporter.

Evaluates promoted Stage-1 Tree-RFT LoRA checkpoints on VAL50 (15000..15049),
builds a greedy uniform weight-space soup by computing exact FP32 deltas
  W_soup = W_0 + (1/K) * sum_i (alpha_i / r_i) * (B_i @ A_i)
(NEVER averaging lora_A and lora_B separately), and evaluates the winning soup
ONCE on untouched COLD TEST50 (20000..20049).

Exports the winning K-checkpoint soup mathematically identically as a standard
PEFT adapter with r = sum(r_i), lora_alpha = sum(r_i) by vertically stacking A_i
and horizontally stacking (scale_i / K) * B_i (zero truncation error!).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_ambitious_rft import AmbitiousVLLMEngine, play_games_rolling


def _load_lora_pairs(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, Any]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(r)
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        clean = k
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        if clean.endswith(".lora_A.weight"):
            base_w = clean[: -len(".lora_A.weight")] + ".weight"
            a_map[base_w] = v.float()
        elif clean.endswith(".lora_B.weight"):
            base_w = clean[: -len(".lora_B.weight")] + ".weight"
            b_map[base_w] = v.float()
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for wk in a_map:
        if wk in b_map:
            pairs[wk] = (a_map[wk], b_map[wk], scale)
    return pairs, cfg


def _sync_soup_weights(
    engine: AmbitiousVLLMEngine,
    base_target_weights: dict[str, torch.Tensor],
    selected_pairs: list[dict[str, tuple[torch.Tensor, torch.Tensor, float]]],
) -> None:
    t0 = time.perf_counter()
    k = float(len(selected_pairs))
    updates: list[tuple[str, torch.Tensor]] = []
    for wk, w0 in base_target_weights.items():
        delta = torch.zeros_like(w0, dtype=torch.float32)
        for pairs in selected_pairs:
            if wk in pairs:
                A, B, sc = pairs[wk]
                delta.addmm_(B, A, alpha=sc / k)
        vkey = ("language_model." + wk) if (engine._needs_lm_prefix and not wk.startswith("language_model.")) else wk
        updates.append((vkey, (w0.float() + delta).to(torch.bfloat16)))
    engine._vllm_model.load_weights(updates)
    print(f"[Soup] Synced {len(updates)} exact-delta tensors (K={int(k)}) in {time.perf_counter()-t0:.2f}s", flush=True)


def _export_stacked_peft(
    out_dir: Path,
    selected_dirs: list[Path],
    selected_pairs: list[dict[str, tuple[torch.Tensor, torch.Tensor, float]]],
    base_cfg: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    k = float(len(selected_pairs))
    real = [(d, p) for d, p in zip(selected_dirs, selected_pairs) if p]
    if not real:
        if manifest["init_lora"] != "None":
            (out_dir / "base_meta.json").write_text(
                json.dumps({"init_lora": str(manifest["init_lora"])}, indent=2), encoding="utf-8"
            )
        (out_dir / "soup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[Soup] BASE_IDENTITY won alone -> wrote manifest only to {out_dir}", flush=True)
        return

    total_r = 0
    for d, _p in real:
        c = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
        total_r += int(c["r"])

    stacked_sd: dict[str, torch.Tensor] = {}
    all_keys = sorted(real[0][1].keys())
    for wk in all_keys:
        prefix = "base_model.model." + wk[: -len(".weight")]
        a_list = []
        b_list = []
        for _d, pairs in real:
            A, B, sc = pairs[wk]
            a_list.append(A.to(torch.bfloat16))
            b_list.append((B * (sc / k)).to(torch.bfloat16))
        stacked_sd[prefix + ".lora_A.weight"] = torch.cat(a_list, dim=0).contiguous()
        stacked_sd[prefix + ".lora_B.weight"] = torch.cat(b_list, dim=1).contiguous()

    cfg = dict(base_cfg)
    cfg["r"] = total_r
    cfg["lora_alpha"] = total_r  # scaling = 1.0 -> exact (1/K) * sum(sc_i * B_i @ A_i)
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file(stacked_sd, str(out_dir / "adapter_model.safetensors"))
    if manifest["init_lora"] != "None":
        (out_dir / "base_meta.json").write_text(
            json.dumps({"init_lora": str(manifest["init_lora"])}, indent=2), encoding="utf-8"
        )
    (out_dir / "soup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Soup] Exported exact stacked PEFT (r={total_r}, K={int(k)}, real={len(real)}) -> {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    p.add_argument("--init-lora", type=Path, default=None)
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--val-seed-start", type=int, default=15000)
    p.add_argument("--val-seeds", type=int, default=100)
    p.add_argument("--test-seed-start", type=int, default=20000)
    p.add_argument("--test-seeds", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--gpu-mem-util", type=float, default=0.80)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--include-base", action="store_true", default=False)
    p.add_argument("--skip-single-test", action="store_true", default=False)
    args = p.parse_args()

    # Validate candidate dirs and load CPU LoRA tensors
    cand_dirs = [d for d in args.candidates if (d / "adapter_model.safetensors").exists()]
    assert cand_dirs, "No valid candidate LoRA directories found!"
    print(f"[Soup] Loaded {len(cand_dirs)} candidates: {[d.name for d in cand_dirs]}", flush=True)

    cand_data: list[tuple[Path, dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, Any]]] = []
    for d in cand_dirs:
        pairs, cfg = _load_lora_pairs(d)
        cand_data.append((d, pairs, cfg))
    target_wkeys = set(cand_data[0][1].keys())
    if args.include_base:
        cand_data.append((Path("BASE_IDENTITY"), {}, {}))
        print("[Soup] Added BASE_IDENTITY (zero-delta init_lora) as shrinkage candidate.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    hf_base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False
    )

    def _merge_chain(m: Any, ldir: Path) -> Any:
        mp = ldir / "base_meta.json"
        if mp.exists():
            parent = json.loads(mp.read_text(encoding="utf-8-sig")).get("init_lora")
            if parent:
                m = _merge_chain(m, Path(parent))
        print(f"[Soup] Merging adapter {ldir}...", flush=True)
        return PeftModel.from_pretrained(m, str(ldir)).merge_and_unload()

    if args.init_lora is not None:
        print(f"[Soup] Merging init_lora chain {args.init_lora} into {args.model} on CPU...", flush=True)
        hf_merged = _merge_chain(hf_base, args.init_lora)
    else:
        print(f"[Soup] Using raw base {args.model} (standalone SFT LoRA soup mode)...", flush=True)
        hf_merged = hf_base

    # 2) Boot vLLM alone on GPU (full VRAM!) and push full merged base weights once
    engine = AmbitiousVLLMEngine(args.model, gpu_mem_util=args.gpu_mem_util, max_num_seqs=args.max_num_seqs)
    full_weights: list[tuple[str, torch.Tensor]] = []
    base_target_weights: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    for name, param in hf_merged.named_parameters(remove_duplicate=False):
        vkey = ("language_model." + name) if (engine._needs_lm_prefix and not name.startswith("language_model.")) else name
        if vkey in seen:
            continue
        seen.add(vkey)
        t_cpu = param.detach().to(torch.bfloat16).cpu()
        full_weights.append((vkey, t_cpu))
        if name in target_wkeys:
            base_target_weights[name] = t_cpu.clone()
    engine._vllm_model.load_weights(full_weights)
    del hf_merged, hf_base, full_weights
    gc.collect()
    print(f"[Soup] Base weights pushed; retained {len(base_target_weights)} target tensors on CPU.", flush=True)

    # 3) Score every individual candidate on VAL50
    val_seeds = list(range(args.val_seed_start, args.val_seed_start + args.val_seeds))
    scored: list[tuple[tuple[float, float], int, dict[str, Any]]] = []
    for idx, (d, pairs, _cfg) in enumerate(cand_data):
        _sync_soup_weights(engine, base_target_weights, [pairs])
        res = play_games_rolling(
            engine, tokenizer, val_seeds,
            shop_temp=0.0, hand_temp=0.0,
            max_new_tokens=args.max_new_tokens,
            invalid_action_mode="terminate",
            max_concurrent=len(val_seeds),
            record_traces=False,
        )
        key = (float(res["win_rate"]), float(res["mean_blinds"]))
        print(f"  [INDIV VAL50] {d.name}: WR={res['win_rate']:.1%} | blinds={res['mean_blinds']:.2f} | legal={res['legal_rate']:.1%}", flush=True)
        scored.append((key, idx, res))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_single_key, best_single_idx, best_single_val = scored[0]
    selected_idxs = [best_single_idx]
    best_key = best_single_key
    best_val = best_single_val
    print(f"[Soup] Seeded greedy soup with {cand_data[best_single_idx][0].name} (VAL50 WR={best_key[0]:.1%}, blinds={best_key[1]:.2f})", flush=True)

    # 4) Greedy soup additions on VAL50 ONLY (with lossless max_deaths_abort)
    for _k, idx, _r in scored[1:]:
        trial = selected_idxs + [idx]
        _sync_soup_weights(engine, base_target_weights, [cand_data[i][1] for i in trial])
        best_wins_int = int(round(best_key[0] * len(val_seeds)))
        max_deaths_allow = max(0, len(val_seeds) - best_wins_int)
        res = play_games_rolling(
            engine, tokenizer, val_seeds,
            shop_temp=0.0, hand_temp=0.0,
            max_new_tokens=args.max_new_tokens,
            invalid_action_mode="terminate",
            max_concurrent=len(val_seeds),
            record_traces=False,
            max_deaths_abort=max_deaths_allow,
        )
        key = (float(res["win_rate"]), float(res["mean_blinds"]))
        dname = cand_data[idx][0].name
        if not res.get("aborted", False) and key > best_key:
            selected_idxs = trial
            best_key = key
            best_val = res
            print(f"  [ACCEPT +{dname}] VAL50 WR={res['win_rate']:.1%} | blinds={res['mean_blinds']:.2f} (K={len(selected_idxs)})", flush=True)
        else:
            ab = " [ABORTED]" if res.get("aborted", False) else ""
            print(f"  [REJECT +{dname}]{ab} VAL50 WR={res['win_rate']:.1%} | blinds={res['mean_blinds']:.2f}", flush=True)

    # 5) Single final evaluation on untouched COLD TEST50
    test_seeds = list(range(args.test_seed_start, args.test_seed_start + args.test_seeds))
    single_test: dict[str, Any] = {}
    if not args.skip_single_test and test_seeds:
        _sync_soup_weights(engine, base_target_weights, [cand_data[best_single_idx][1]])
        single_test = play_games_rolling(
            engine, tokenizer, test_seeds,
            shop_temp=0.0, hand_temp=0.0,
            max_new_tokens=args.max_new_tokens,
            invalid_action_mode="terminate",
            max_concurrent=len(test_seeds),
            record_traces=False,
        )
        print(
            f"[FINAL COLD TEST50 — BEST SINGLE ({cand_data[best_single_idx][0].name})] "
            f"WR={single_test['win_rate']:.1%} | blinds={single_test['mean_blinds']:.2f} | legal={single_test['legal_rate']:.1%}",
            flush=True,
        )

    if test_seeds and (len(selected_idxs) > 1 or args.skip_single_test):
        _sync_soup_weights(engine, base_target_weights, [cand_data[i][1] for i in selected_idxs])
        soup_test = play_games_rolling(
            engine, tokenizer, test_seeds,
            shop_temp=0.0, hand_temp=0.0,
            max_new_tokens=args.max_new_tokens,
            invalid_action_mode="terminate",
            max_concurrent=len(test_seeds),
            record_traces=False,
        )
    else:
        soup_test = single_test
    if test_seeds:
        print(
            f"[FINAL COLD TEST50 — GREEDY SOUP (K={len(selected_idxs)})] "
            f"WR={soup_test['win_rate']:.1%} | blinds={soup_test['mean_blinds']:.2f} | legal={soup_test['legal_rate']:.1%}",
            flush=True,
        )

    real_cfgs = [cand_data[i][2] for i in selected_idxs if cand_data[i][2]]
    export_cfg = real_cfgs[0] if real_cfgs else {}
    manifest = {
        "init_lora": str(args.init_lora),
        "selected_checkpoints": [str(cand_data[i][0]) for i in selected_idxs],
        "best_single": str(cand_data[best_single_idx][0]),
        "val50_best_single": best_single_val,
        "val50_soup": best_val,
        "cold_test50_best_single": single_test,
        "cold_test50_soup": soup_test,
    }
    _export_stacked_peft(
        args.out_dir,
        [cand_data[i][0] for i in selected_idxs],
        [cand_data[i][1] for i in selected_idxs],
        export_cfg,
        manifest,
    )


if __name__ == "__main__":
    main()

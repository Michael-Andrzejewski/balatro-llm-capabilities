"""Pure Qwen Self-Play Expert Iteration (vLLM Harvest -> Positive-Only RFT -> Strict Unseen-Seed Ratchet).

100% Qwen-native (zero non-LLM teacher, zero noisy negative gradients):
For each round r = 1..rounds:
  1. Sync champion weights into in-process BF16 vLLM (out-of-place, zero BF16 base drift, max_model_len=1536).
  2. Play `num_games` disjoint training seeds (20000+) in parallel at `temperature` (e.g. 0.45).
  3. Keep ONLY 100% verified Ante-8 winning trajectories (plus top Ante>=6 runs only if wins < min_wins).
  4. Sleep vLLM (level=2) -> run 1-epoch positive-only RFT (completion-only lm_head + liger-kernel) on Qwen's own wins!
  5. Wake vLLM -> run exact greedy 20-seed unseen benchmark (10000-10019) in ~4 minutes!
  6. Strict ratchet: promote & sync to Drive ONLY if unseen (win_rate, mean_blinds) strictly improves!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_grpo import format_chat_prompt
from src.skill_envs import BalatroSkillEnv


class FastVLLMEngine:
    """In-process BF16 vLLM with max_model_len=1536 and zero-drift out-of-place weight sync."""

    def __init__(self, model_id: str, gpu_mem_util: float = 0.50, max_num_seqs: int = 64) -> None:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.llm = LLM(
            model=model_id,
            dtype="bfloat16",
            kv_cache_dtype="auto",
            max_model_len=1536,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_mem_util,
            enable_sleep_mode=True,
            enable_prefix_caching=False,
            trust_remote_code=True,
        )
        self._vllm_model = self._locate_model()
        vkeys = [k for k, _ in self._vllm_model.named_parameters()]
        self._needs_lm_prefix = any(k.startswith("language_model.") for k in vkeys)
        self._full_synced = False
        print(f"[vLLM] Ready! keys={len(vkeys)} | lm_prefix={self._needs_lm_prefix}", flush=True)

    def _locate_model(self) -> Any:
        eng = self.llm.llm_engine
        for path in (
            lambda e: e.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model,
            lambda e: e.engine_core.model_executor.driver_worker.worker.model_runner.model,
            lambda e: e.model_executor.driver_worker.model_runner.model,
        ):
            try:
                m = path(eng)
                if m is not None and hasattr(m, "load_weights"):
                    return m
            except Exception:
                continue
        raise RuntimeError("Could not locate in-process vLLM model_runner.model")

    @torch.no_grad()
    def sync_from_peft(self, peft_model: Any) -> int:
        """Out-of-place W_base + scale * (B @ A) sync — ZERO BF16 rounding drift in base_model!"""
        t0 = time.perf_counter()
        peft_model.eval()
        base = peft_model.base_model.model
        weights: list[tuple[str, torch.Tensor]] = []
        lora_mods: dict[str, Any] = {}
        for name, mod in base.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in getattr(mod, "lora_A", {}):
                lora_mods[name] = mod

        for name, param in base.named_parameters():
            if "lora_" in name:
                continue
            clean = name.replace(".base_layer", "")
            mod_name = name.rsplit(".base_layer.weight", 1)[0] if name.endswith(".base_layer.weight") else ""
            if mod_name and mod_name in lora_mods:
                m = lora_mods[mod_name]
                A = m.lora_A["default"].weight.detach().float()
                B = m.lora_B["default"].weight.detach().float()
                sc = float(m.scaling["default"])
                w_merged = (param.detach().float() + (B @ A) * sc).to(param.dtype)
                key = ("language_model." + clean) if (self._needs_lm_prefix and not clean.startswith("language_model.")) else clean
                weights.append((key, w_merged))
            elif not self._full_synced:
                key = ("language_model." + clean) if (self._needs_lm_prefix and not clean.startswith("language_model.")) else clean
                weights.append((key, param.detach()))

        loaded = self._vllm_model.load_weights(weights)
        self._full_synced = True
        n_loaded = len(loaded) if isinstance(loaded, (set, list, tuple)) else len(weights)
        print(f"[vLLM] Out-of-place synced {n_loaded} BF16 tensors in {time.perf_counter()-t0:.2f}s", flush=True)
        return n_loaded

    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
    ) -> tuple[list[list[int]], list[list[int]]]:
        sp = self._SamplingParams(
            max_tokens=max_new_tokens,
            temperature=0.0 if temperature <= 1e-5 else float(temperature),
            top_p=1.0 if temperature <= 1e-5 else 0.95,
            top_k=-1 if temperature <= 1e-5 else 20,
            stop=["</tool_call>"],
            include_stop_str_in_output=True,
        )
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        return [list(o.prompt_token_ids) for o in outs], [list(o.outputs[0].token_ids) for o in outs]

    def sleep(self) -> None:
        self.llm.sleep(level=2)
        torch.cuda.empty_cache()

    def wake_up(self) -> None:
        self.llm.wake_up()
        self._full_synced = False


def play_games_vllm(
    engine: FastVLLMEngine,
    tokenizer: Any,
    seeds: list[int],
    temperature: float,
    max_new_tokens: int,
    max_turns: int = 250,
    invalid_action_mode: str = "fallback",
    chunk_size: int = 64,
    record_traces: bool = True,
) -> dict[str, Any]:
    """Run `len(seeds)` full_run Balatro games in chunks of `chunk_size` parallel envs on vLLM."""
    t0 = time.perf_counter()
    total_toks = 0
    total_gen_sec = 0.0
    total_turns = 0
    legal_ok = 0
    fmt_ok = 0
    all_blinds: list[int] = []
    all_antes: list[int] = []
    all_wins: list[bool] = []
    all_best_scores: list[float] = []
    winning_traces: list[tuple[list[int], list[int]]] = []
    deep_traces: list[tuple[int, list[tuple[list[int], list[int]]]]] = []

    eos_id = tokenizer.eos_token_id

    for start in range(0, len(seeds), chunk_size):
        batch_seeds = seeds[start : start + chunk_size]
        envs = [
            BalatroSkillEnv(mode="full_run", max_turns=max_turns, invalid_action_mode=invalid_action_mode)
            for _ in batch_seeds
        ]
        obs_list = [e.reset(s) for e, s in zip(envs, batch_seeds)]
        traces: list[list[tuple[list[int], list[int]]]] = [[] for _ in batch_seeds]

        while True:
            active = [i for i, e in enumerate(envs) if not e.done]
            if not active:
                break
            prompts = [format_chat_prompt(tokenizer, obs_list[i], enable_thinking=False) for i in active]
            tg0 = time.perf_counter()
            p_rows, r_rows = engine.generate(prompts, max_new_tokens=max_new_tokens, temperature=temperature)
            total_gen_sec += time.perf_counter() - tg0

            for row_idx, env_idx in enumerate(active):
                p_ids = p_rows[row_idx]
                r_ids = r_rows[row_idx] or [eos_id]
                total_toks += len(r_ids)
                text = tokenizer.decode(r_ids, skip_special_tokens=True)
                out = envs[env_idx].step(text)
                obs_list[env_idx] = out.observation
                total_turns += 1
                if out.parse.legal_ok:
                    legal_ok += 1
                if out.parse.format_ok:
                    fmt_ok += 1
                if record_traces and out.parse.legal_ok and out.parse.format_ok:
                    comp = r_ids if (eos_id is None or r_ids[-1] == eos_id) else (r_ids + [eos_id])
                    traces[env_idx].append((p_ids, comp))

        for i, e in enumerate(envs):
            all_blinds.append(e.blinds_beaten)
            all_antes.append(int(e.game.ante))
            all_wins.append(bool(e.game.won))
            all_best_scores.append(float(e.best_hand_score))
            if record_traces:
                if e.game.won:
                    winning_traces.extend(traces[i])
                elif int(e.game.ante) >= 6:
                    deep_traces.append((e.blinds_beaten, traces[i]))

    return {
        "n": len(seeds),
        "win_rate": sum(all_wins) / max(1, len(all_wins)),
        "wins": sum(all_wins),
        "mean_blinds": statistics.mean(all_blinds) if all_blinds else 0.0,
        "mean_ante": statistics.mean(all_antes) if all_antes else 0.0,
        "max_hand": max(all_best_scores) if all_best_scores else 0.0,
        "legal_rate": legal_ok / max(1, total_turns),
        "format_rate": fmt_ok / max(1, total_turns),
        "tok_per_sec": total_toks / max(1e-6, total_gen_sec),
        "wall_sec": time.perf_counter() - t0,
        "winning_turns": winning_traces,
        "deep_runs": deep_traces,
    }


def run_positive_rft(
    model: Any,
    optimizer: Any,
    samples: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: str,
    batch_size: int = 8,
    grad_accum: int = 2,
    max_len: int = 1280,
    seed: int = 42,
) -> float:
    """Clean 1-epoch positive-only cross-entropy RFT on Qwen's own verified winning turns."""
    rng = random.Random(seed)
    encoded: list[tuple[list[int], list[int]]] = []
    for p_ids, c_ids in samples:
        full_ids = (p_ids + c_ids)[:max_len]
        labels = ([-100] * len(p_ids) + c_ids)[:max_len]
        if any(t != -100 for t in labels):
            encoded.append((full_ids, labels))
    if not encoded:
        return 0.0

    rng.shuffle(encoded)
    mega = batch_size * 32
    batches: list[list[tuple[list[int], list[int]]]] = []
    for mi in range(0, len(encoded), mega):
        chunk = sorted(encoded[mi : mi + mega], key=lambda x: len(x[0]))
        for bi in range(0, len(chunk), batch_size):
            batches.append(chunk[bi : bi + batch_size])
    rng.shuffle(batches)

    causal_lm = model.base_model.model
    backbone = causal_lm.model
    lm_head = causal_lm.lm_head

    model.train()
    optimizer.zero_grad(set_to_none=True)
    tot_loss = 0.0
    n_upd = 0
    accum = 0.0
    micro = 0

    for batch_items in batches:
        max_l = max(len(x[0]) for x in batch_items)
        inp = torch.tensor([x[0] + [pad_id] * (max_l - len(x[0])) for x in batch_items], dtype=torch.long, device=device)
        attn = torch.tensor([[1] * len(x[0]) + [0] * (max_l - len(x[0])) for x in batch_items], dtype=torch.long, device=device)
        lbl = torch.tensor([x[1] + [-100] * (max_l - len(x[1])) for x in batch_items], dtype=torch.long, device=device)
        shift_lbl = lbl[:, 1:]
        vm = shift_lbl != -100
        if not vm.any():
            del inp, attn, lbl
            continue
        bb_out = backbone(input_ids=inp, attention_mask=attn, use_cache=False)
        shift_h = bb_out.last_hidden_state[:, :-1, :][vm]
        ce = F.cross_entropy(lm_head(shift_h).float(), shift_lbl[vm])
        (ce / grad_accum).backward()
        accum += float(ce.item()) / grad_accum
        del bb_out, shift_h, ce, inp, attn, lbl
        micro += 1
        if micro % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            tot_loss += accum
            n_upd += 1
            accum = 0.0

    if micro % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tot_loss += accum
        n_upd += 1

    return tot_loss / max(1, n_upd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="qwen35_2b_v4_selfplay_rft")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-lora", type=str, required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--games-per-round", type=int, default=128)
    ap.add_argument("--eval-seeds", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.45)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    args = ap.parse_args()

    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "selfplay_log.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
            apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
            print("[SelfPlay-RFT] Applied liger-kernel to Qwen3.5!", flush=True)
        except Exception as e:
            print(f"[SelfPlay-RFT] liger-kernel skipped ({e})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    print(f"[SelfPlay-RFT] Merging init LoRA {args.init_lora}...", flush=True)
    base = PeftModel.from_pretrained(base, args.init_lora).merge_and_unload()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    gdn_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." in n]
    oth_p = [p for n, p in model.named_parameters() if p.requires_grad and "linear_attn." not in n]
    optimizer = torch.optim.AdamW(
        [{"params": oth_p, "lr": args.lr}, {"params": gdn_p, "lr": args.lr * args.gdn_lr_mult}],
        lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=(device == "cuda"),
    )

    engine = FastVLLMEngine(args.model_id, gpu_mem_util=0.50, max_num_seqs=64)
    engine.sync_from_peft(model)

    eval_seed_list = list(range(10000, 10000 + args.eval_seeds))
    print(f"\n=== ROUND 0: EXACT UNSEEN GREEDY BASELINE ({args.eval_seeds} seeds 10000+) ===", flush=True)
    base_ev = play_games_vllm(
        engine, tokenizer, eval_seed_list, temperature=0.0, max_new_tokens=args.max_new_tokens,
        chunk_size=args.eval_seeds, record_traces=False,
    )
    champ_score = (base_ev["win_rate"], base_ev["mean_blinds"])
    champ_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    print(
        f"[R0 BASELINE] win={100*base_ev['win_rate']:5.1f}% ({base_ev['wins']}/{base_ev['n']}) "
        f"| blinds={base_ev['mean_blinds']:.2f} | ante={base_ev['mean_ante']:.2f} "
        f"| maxH={int(base_ev['max_hand']):,} | legal={100*base_ev['legal_rate']:.2f}% "
        f"| tok/s={base_ev['tok_per_sec']:.1f} ({base_ev['wall_sec']:.1f}s)",
        flush=True,
    )

    replay_wins: list[tuple[list[int], list[int]]] = []

    for r in range(1, args.rounds + 1):
        tr0 = time.perf_counter()
        train_seeds = list(range(20000 + (r - 1) * 1000, 20000 + (r - 1) * 1000 + args.games_per_round))
        print(f"\n=== ROUND {r}/{args.rounds}: SELF-PLAY HARVEST ({args.games_per_round} seeds, T={args.temperature}) ===", flush=True)
        harv = play_games_vllm(
            engine, tokenizer, train_seeds, temperature=args.temperature,
            max_new_tokens=args.max_new_tokens, chunk_size=64, record_traces=True,
        )
        new_win_turns = harv["winning_turns"]
        print(
            f"[R{r} HARVEST] wins={harv['wins']}/{harv['n']} ({100*harv['win_rate']:.1f}%) "
            f"| blinds={harv['mean_blinds']:.2f} | maxH={int(harv['max_hand']):,} "
            f"| win_turns={len(new_win_turns)} | tok/s={harv['tok_per_sec']:.1f} ({harv['wall_sec']:.1f}s)",
            flush=True,
        )

        # Keep growing replay buffer of Qwen's own verified Ante-8 winning turns (capped at 12k freshest)
        replay_wins.extend(new_win_turns)
        if len(replay_wins) > 12000:
            replay_wins = replay_wins[-12000:]

        train_pool = list(new_win_turns)
        # Mix 30% prior verified wins to prevent forgetting across rounds
        if len(replay_wins) > len(new_win_turns):
            older = replay_wins[: len(replay_wins) - len(new_win_turns)]
            k_old = min(len(older), max(500, int(0.35 * len(new_win_turns))))
            train_pool.extend(random.Random(r).sample(older, k_old))
        # Fallback if a round had very few wins: include top Ante>=6 runs
        if len(train_pool) < 800 and harv["deep_runs"]:
            deep_sorted = sorted(harv["deep_runs"], key=lambda x: -x[0])
            for _, trs in deep_sorted[:10]:
                train_pool.extend(trs)

        engine.sleep()
        t_rft0 = time.perf_counter()
        rft_loss = run_positive_rft(
            model, optimizer, train_pool, tokenizer.pad_token_id, device,
            batch_size=args.batch_size, grad_accum=args.grad_accum, seed=42 + r,
        )
        rft_sec = time.perf_counter() - t_rft0
        print(f"[R{r} RFT] trained on {len(train_pool)} verified Qwen turns | loss={rft_loss:.4f} ({rft_sec:.1f}s)", flush=True)

        engine.wake_up()
        engine.sync_from_peft(model)
        ev = play_games_vllm(
            engine, tokenizer, eval_seed_list, temperature=0.0, max_new_tokens=args.max_new_tokens,
            chunk_size=args.eval_seeds, record_traces=False,
        )
        new_score = (ev["win_rate"], ev["mean_blinds"])
        promoted = (ev["win_rate"] > champ_score[0]) or (
            ev["win_rate"] == champ_score[0] and ev["mean_blinds"] > champ_score[1]
        )
        if promoted:
            champ_score = new_score
            champ_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
            ckpt = run_dir / "best_lora"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            (ckpt / "base_meta.json").write_text(
                json.dumps({"init_lora": str(Path(args.init_lora).resolve())}), encoding="utf-8"
            )
            if args.drive_sync_dir:
                dst = Path(args.drive_sync_dir) / args.run_name
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(ckpt, dst / "best_lora", dirs_exist_ok=True)
            status = "PROMOTED NEW CHAMPION!"
        else:
            # Strict ratchet: restore champion LoRA weights so we NEVER regress!
            sd = model.state_dict()
            for k, v in champ_lora_state.items():
                sd[k].copy_(v.to(device))
            engine.sync_from_peft(model)
            status = "KEPT CHAMPION (rolled back)"

        rec = {
            "round": r,
            "harvest_wins": harv["wins"],
            "harvest_wr": harv["win_rate"],
            "harvest_blinds": harv["mean_blinds"],
            "rft_turns": len(train_pool),
            "rft_loss": rft_loss,
            "eval_wr": ev["win_rate"],
            "eval_wins": ev["wins"],
            "eval_blinds": ev["mean_blinds"],
            "eval_ante": ev["mean_ante"],
            "eval_max_hand": ev["max_hand"],
            "eval_legal": ev["legal_rate"],
            "promoted": promoted,
            "champ_wr": champ_score[0],
            "champ_blinds": champ_score[1],
            "round_sec": time.perf_counter() - tr0,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if args.drive_sync_dir:
            dst = Path(args.drive_sync_dir) / args.run_name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_path, dst / "selfplay_log.jsonl")

        print(
            f"[R{r} EVAL] win={100*ev['win_rate']:5.1f}% ({ev['wins']}/{ev['n']}) "
            f"| blinds={ev['mean_blinds']:.2f} | ante={ev['mean_ante']:.2f} "
            f"| maxH={int(ev['max_hand']):,} | legal={100*ev['legal_rate']:.2f}% "
            f"| {status} (round={rec['round_sec']/60:.1f}m)",
            flush=True,
        )


if __name__ == "__main__":
    main()

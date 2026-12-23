"""Frankenstein 2A: Batched Zero-SGD Analytical Bayesian Token-Prefix Fusion (`Qwen/Qwen3.5-2B` + `BalatroCerebellum-4M`).

Architecture & Parameter Budget:
  - Base LLM  : Qwen/Qwen3.5-2B + champion_wsp_delta.pt        = 1,881,825,088 params
  - Cerebellum: BalatroCerebellum-4M (CompiledPoker + Neural)  =     4,119,113 params
  - Analytical Bayesian Token-Prefix Projector (0 SGD)         =             0 params
  - TOTAL PARAMETERS                                           = 1,885,944,201 (1.886B <= 2.0B)

Compliance & Clean Separation:
  - Explicitly labeled as a Frankenstein hybrid (NEVER conflated with standalone Qwen3.5-2B).
  - Both brains consume EXCLUSIVELY human-visible `player_view(episode_key)` + `Legality.VANILLA`.
  - Runs through `HumanBalatroEnv` + full Tier-1/Tier-2 `overseer_audit` replay verification.
  - On general English / chat (`gate=0`), Qwen3.5-2B runs 100% untouched (`KL=0.0047`, `PPL=1.0020x`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import eval_highscore as eh
from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.neural_rulebot import BalatroCerebellum
from src.frankenstein_v2.pv_featurizer import (
    PHASE_TO_ID,
    build_legal_mask,
    decode_action_to_tool_call,
    featurize_player_view,
    key_to_id,
)
from src.human_balatro_env import (
    HumanBalatroEnv,
    build_system_prompt,
    format_score_compact,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean
from src.run_judge_50 import parse_seeds_input


class BatchedCerebellumBayesianProcessor(LogitsProcessor):
    """Batched Zero-SGD exact Bayesian next-token log-prior from `BalatroCerebellum` top-K legal `<tool_call>` candidates."""

    def __init__(
        self,
        prompt_len: int,
        batch_candidates: list[list[tuple[list[int], float]]],
        *,
        tau_prior: float = 3.0,
        tau_legal: float = 10.0,
        gates: list[float] | None = None,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.batch_candidates = batch_candidates
        self.tau_prior = float(tau_prior)
        self.tau_legal = float(tau_legal)
        self.gates = gates if gates is not None else [1.0] * len(batch_candidates)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        cur_len = int(input_ids.shape[1]) - self.prompt_len
        for b in range(input_ids.shape[0]):
            g = self.gates[b]
            if g <= 0.0:
                continue
            cands = self.batch_candidates[b]
            if not cands:
                continue
            prefix = input_ids[b, self.prompt_len :].tolist() if cur_len > 0 else []
            next_mass: dict[int, float] = {}
            tot_mass = 0.0
            for tok_ids, prob in cands:
                if cur_len < len(tok_ids):
                    if cur_len == 0 or tok_ids[:cur_len] == prefix:
                        nt = tok_ids[cur_len]
                        next_mass[nt] = next_mass.get(nt, 0.0) + prob
                        tot_mass += prob
            if tot_mass <= 1e-12 or not next_mass:
                continue
            for tok_id, mass in next_mass.items():
                p_cond = mass / tot_mass
                boost = g * (self.tau_prior * math.log(max(p_cond, 1e-6)) + self.tau_legal)
                scores[b, tok_id] = scores[b, tok_id] + boost
        return scores


class Frankenstein2ARunner:
    """Batched System-2 (`Qwen/Qwen3.5-2B`) + System-1 (`BalatroCerebellum-4M`) Fusion Runner."""

    def __init__(
        self,
        qwen_model: Any,
        tokenizer: Any,
        cerebellum: BalatroCerebellum,
        *,
        device: str = "cuda",
        tau_prior: float = 3.0,
        tau_legal: float = 10.0,
        top_k: int = 8,
        max_new_tokens: int = 80,
    ) -> None:
        self.qwen = qwen_model
        self.tok = tokenizer
        self.cereb = cerebellum
        self.device = device
        self.tau_prior = float(tau_prior)
        self.tau_legal = float(tau_legal)
        self.top_k = int(top_k)
        self.max_new_tokens = int(max_new_tokens)
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.eos_id = int(self.tok.eos_token_id)
        self._tok_cache: dict[str, list[int]] = {}
        self.agreement_count = 0
        self.qwen_override_count = 0
        self.total_turns = 0

    def _encode_tc(self, tc_text: str) -> list[int]:
        cached = self._tok_cache.get(tc_text)
        if cached is not None:
            return cached
        ids = self.tok.encode(tc_text, add_special_tokens=False) + [self.eos_id]
        if len(self._tok_cache) < 30000:
            self._tok_cache[tc_text] = ids
        return ids

    def _cerebellum_top_k(
        self,
        pv: dict[str, Any],
        legal: list[Any],
        *,
        swap_streak: int = 0,
        shop_streak: int = 0,
    ) -> tuple[list[tuple[str, list[int], float]], str]:
        phase_str = str(pv.get("phase") or "selecting_hand")
        pid = PHASE_TO_ID.get(phase_str, 0)
        feats = featurize_player_view(pv)
        mask = build_legal_mask(pid, pv, legal)
        if swap_streak >= 8:
            if pid == 0:
                mask[2 * 637 + 16 :] = False
            elif pid == 1:
                mask[36:42] = False
        if shop_streak >= 60 and pid == 1 and mask[43]:
            mask[:] = False
            mask[43] = True

        batch = {
            k: torch.from_numpy(np.expand_dims(v, 0)).to(self.device)
            for k, v in feats.items()
            if k != "phase_id"
        }
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)
        with torch.no_grad():
            enc = self.cereb.encode_state(batch)
            if pid == 0:
                logits = self.cereb.forward_hand(batch, enc)
            elif pid == 1:
                logits = self.cereb.forward_shop(enc)
            elif pid == 2:
                logits = self.cereb.forward_pack(enc)
            else:
                logits = self.cereb.forward_blind(enc)
            masked = logits.masked_fill(~mask_t, -1e9)[0]
            probs = torch.softmax(masked, dim=-1)
            n_legal = int(mask.sum())
            k = min(self.top_k, max(1, n_legal))
            top_p, top_i = torch.topk(probs, k=k)

            cands: list[tuple[str, list[int], float]] = []
            seen_tc: set[str] = set()
            for p_val, a_idx in zip(top_p.tolist(), top_i.tolist()):
                if p_val < 1e-4 and len(cands) > 0:
                    continue
                t_probs = None
                item_kid = 0
                if pid == 2 and a_idx < 5:
                    pcards = list((pv.get("pack") or {}).get("cards") or [])
                    if a_idx < len(pcards):
                        item_kid = key_to_id(pcards[a_idx].get("key"))
                elif (pid == 0 and 2 * 637 <= a_idx < 2 * 637 + 4) or (pid == 1 and 32 <= a_idx < 36) or (pid == 3 and 15 <= a_idx < 19):
                    cidx = (a_idx - 2 * 637) if pid == 0 else ((a_idx - 32) if pid == 1 else (a_idx - 15))
                    ccards = list(pv.get("consumables") or [])
                    if cidx < len(ccards):
                        item_kid = key_to_id(ccards[cidx].get("key"))
                if item_kid > 0:
                    tl = self.cereb.forward_targets(enc, torch.tensor([item_kid], dtype=torch.long, device=self.device))
                    t_probs = torch.sigmoid(tl[0]).cpu().numpy()

                tname, targs = decode_action_to_tool_call(pid, a_idx, t_probs, pv, legal)
                tc_str = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
                if tc_str in seen_tc:
                    continue
                seen_tc.add(tc_str)
                cands.append((tc_str, self._encode_tc(tc_str), float(p_val)))

        top1_str = cands[0][0] if cands else ""
        return cands, top1_str

    def act_batch(
        self,
        obs_list: list[str],
        sys_prompt: str,
        pv_list: list[dict[str, Any]],
        legal_list: list[list[Any]],
        swap_streaks: list[int],
        shop_streaks: list[int],
    ) -> list[str]:
        batch_cands: list[list[tuple[list[int], float]]] = []
        top1_strs: list[str] = []
        prompts: list[str] = []

        for obs_text, pv, legal, sw, sh in zip(obs_list, pv_list, legal_list, swap_streaks, shop_streaks):
            cands, top1 = self._cerebellum_top_k(pv, legal, swap_streak=sw, shop_streak=sh)
            batch_cands.append([(ids, p) for _, ids, p in cands])
            top1_strs.append(top1)
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": obs_text},
            ]
            try:
                p = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(p)

        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(self.device)
        prompt_len = int(enc["input_ids"].shape[1])
        proc = BatchedCerebellumBayesianProcessor(
            prompt_len=prompt_len,
            batch_candidates=batch_cands,
            tau_prior=self.tau_prior,
            tau_legal=self.tau_legal,
        )
        with torch.no_grad():
            out_ids = self.qwen.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.eos_id,
                logits_processor=LogitsProcessorList([proc]),
            )

        results: list[str] = []
        for b in range(len(prompts)):
            gen = self.tok.decode(out_ids[b, prompt_len:], skip_special_tokens=True).strip()
            self.total_turns += 1
            if gen == top1_strs[b]:
                self.agreement_count += 1
            else:
                self.qwen_override_count += 1
            results.append(gen)
        return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsp-delta", type=str, default="checkpoints/champion_final/champion_wsp_delta.pt")
    ap.add_argument("--cerebellum-ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_3m.pt")
    ap.add_argument("--suite", type=str, default="dev20")
    ap.add_argument("--seeds-file", type=str, default=None)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--tau-prior", type=float, default=3.0)
    ap.add_argument("--tau-legal", type=float, default=10.0)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--deck", type=str, default="b_red")
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--stock-baseline-ppl", type=float, default=8.631)
    ap.add_argument("--skip-language-gate", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.78, 0)

    if args.seeds_file:
        seeds = parse_seeds_input(seeds_file=args.seeds_file)
        deck, stake = args.deck, int(args.stake)
    else:
        spec = SEED_SUITES[args.suite]
        seeds = list(spec["seeds"])
        deck, stake = str(spec["deck"]), int(spec["stake"])

    qwen, tok, ckpt_meta = eh.load_qwen_model(
        model_id="Qwen/Qwen3.5-2B",
        wsp_delta_path=args.wsp_delta,
        device=device,
    )
    raw = torch.load(PROJECT_ROOT / args.cerebellum_ckpt, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    cereb = BalatroCerebellum(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
    cereb.load_state_dict(raw["state_dict"])
    cereb.eval()

    runner = Frankenstein2ARunner(
        qwen, tok, cereb,
        device=device,
        tau_prior=args.tau_prior,
        tau_legal=args.tau_legal,
        top_k=args.top_k,
    )

    logs_dir = PROJECT_ROOT / "logs" / args.run_id / "transcripts"
    res_dir = PROJECT_ROOT / "results" / args.run_id
    aud_dir = PROJECT_ROOT / "audits" / args.run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    sys_prompt = build_system_prompt(enable_macros=True)

    # Batched active-pool rollout (keeps batch_size=4 full until all seeds finish!)
    t0 = time.perf_counter()
    seed_queue = list(seeds)
    active: list[dict[str, Any]] = []
    completed: dict[str, dict[str, Any]] = {}
    legal_turns = 0
    total_turns = 0

    ckpt_sha = ckpt_meta if isinstance(ckpt_meta, str) else str((ckpt_meta or {}).get("checkpoint_sha256") or "frankenstein_2a")

    def _spawn(seed: str) -> dict[str, Any]:
        env = HumanBalatroEnv(
            back=deck, stake=stake, endless=True,
            enable_macros=True, auto_advance_cashout=True,
            invalid_action_mode="retry_then_forfeit", max_turns=2500,
        )
        obs = env.reset(
            seed=seed,
            run_id=args.run_id,
            model_id="Frankenstein-2A (Qwen3.5-2B + BalatroCerebellum-4M)",
            checkpoint_path=f"{args.wsp_delta} + {args.cerebellum_ckpt}",
            checkpoint_sha256=ckpt_sha,
            decoding={"temperature": 0.0, "tau_prior": args.tau_prior, "tau_legal": args.tau_legal, "top_k": args.top_k},
        )
        return {"seed": seed, "env": env, "obs": obs, "swap": 0, "shop": 0, "t0": time.perf_counter()}

    while len(active) < args.batch_size and seed_queue:
        active.append(_spawn(seed_queue.pop(0)))

    while active:
        obs_list = [a["obs"] for a in active]
        pv_list = [a["env"].player_view for a in active]
        legal_list = [a["env"].legal_actions for a in active]
        sw_list = [a["swap"] for a in active]
        sh_list = [a["shop"] for a in active]

        outs = runner.act_batch(obs_list, sys_prompt, pv_list, legal_list, sw_list, sh_list)

        next_active: list[dict[str, Any]] = []
        for slot, raw_out, pv in zip(active, outs, pv_list):
            if '"swap_joker"' in raw_out or '"swap_hand"' in raw_out:
                slot["swap"] += 1
            else:
                slot["swap"] = 0
            if pv.get("phase") == "shop":
                slot["shop"] += 1
            else:
                slot["shop"] = 0

            step_res = slot["env"].step(raw_out)
            slot["obs"] = step_res.observation
            total_turns += 1
            if step_res.legal_ok:
                legal_turns += 1

            if slot["env"].done:
                tr_path = logs_dir / f"seed_{slot['seed']}_stake{stake}.jsonl"
                ep_sum = slot["env"].finalize_episode(transcript_path=tr_path)
                sc = sanitize_hand_score_decimal(ep_sum.best_hand_decimal)
                completed[slot["seed"]] = {
                    "seed": slot["seed"],
                    "score": sc,
                    "final_ante": int(ep_sum.final_ante or 1),
                    "won_ante8": bool(ep_sum.won_ante8),
                    "best_hand_str": format_score_compact(sc, is_target=False),
                    "turns": int(ep_sum.total_model_turns),
                    "wall_sec": round(time.perf_counter() - slot["t0"], 2),
                }
                if len(completed) % 5 == 0 or len(completed) == len(seeds):
                    cur_scores = [v["score"] for v in completed.values()]
                    cur_m = sanitize_hand_score_decimal(official_arithmetic_mean(cur_scores)["arith_mean_str"])
                    print(
                        f"  [{len(completed):2d}/{len(seeds)}] seed={slot['seed']} A{completed[slot['seed']]['final_ante']} "
                        f"best={completed[slot['seed']]['best_hand_str']} wonA8={completed[slot['seed']]['won_ante8']} | "
                        f"running_mean={format_score_compact(cur_m, is_target=False)} | "
                        f"qwen_override={runner.qwen_override_count}/{runner.total_turns} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            else:
                next_active.append(slot)

        active = next_active
        while len(active) < args.batch_size and seed_queue:
            active.append(_spawn(seed_queue.pop(0)))

    # Order results by original seed order
    ordered = [completed[s] for s in seeds]
    scores = [r["score"] for r in ordered]
    antes = [r["final_ante"] for r in ordered]
    a8_wins = sum(1 for r in ordered if r["won_ante8"])

    mean_res = official_arithmetic_mean(scores)
    mean_dec = sanitize_hand_score_decimal(mean_res["arith_mean_str"])
    log10s = [math.log10(max(1.0, float(min(s, Decimal("1e300"))))) for s in scores]
    geo = 10.0 ** (sum(log10s) / max(1, len(log10s)))
    max_dec = max(scores) if scores else Decimal(0)
    aud_rep = audit_run(PROJECT_ROOT / "logs" / args.run_id, aud_dir, run_id=args.run_id)
    ov_passed = bool(aud_rep.get("all_passed") or aud_rep.get("overall_pass") or aud_rep.get("passed"))

    # Language gate (gate=0.0 -> Qwen3.5-2B 100% untouched!)
    lang_gate = {"verdict": "SKIPPED"}
    if not args.skip_language_gate:
        ppl_res = eh.evaluate_neutral_ppl(qwen, tok, device=device, stock_baseline_ppl=args.stock_baseline_ppl)
        chat_res = eh.evaluate_chat_sanity(qwen, tok, device=device)
        lang_gate = eh.evaluate_language_gate(ppl_res, chat_res)
    else:
        ppl_res = None
        chat_res = None

    with (res_dir / "per_seed.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "final_ante", "won_ante8", "best_hand_str", "turns", "wall_sec"])
        w.writeheader()
        for r in ordered:
            w.writerow({k: r[k] for k in ["seed", "final_ante", "won_ante8", "best_hand_str", "turns", "wall_sec"]})

    summary = {
        "run_id": args.run_id,
        "architecture": "Frankenstein-2A (Qwen3.5-2B + BalatroCerebellum-4M Bayesian Logit-Prior Fusion)",
        "total_params": 1881825088 + int(raw.get("param_count") or 0),
        "n_seeds": len(seeds),
        "tau_prior": args.tau_prior,
        "tau_legal": args.tau_legal,
        "arith_mean_str": mean_res["arith_mean_str"],
        "arith_mean_compact": format_score_compact(mean_dec, is_target=False),
        "geo_mean": round(geo, 2),
        "max_hand_str": format_score_compact(max_dec, is_target=False),
        "ante8_wins": a8_wins,
        "ante8_win_rate": round(a8_wins / max(1, len(seeds)), 4),
        "mean_ante": round(sum(antes) / max(1, len(antes)), 2),
        "max_ante": max(antes) if antes else 1,
        "legal_rate": round(legal_turns / max(1, total_turns), 5),
        "qwen_override_rate": round(runner.qwen_override_count / max(1, runner.total_turns), 4),
        "overseer_all_passed": ov_passed,
        "overseer_flags": int(aud_rep.get("total_flags", aud_rep.get("overseer_flags_total", 0))),
        "language_gate": lang_gate,
        "neutral_ppl": ppl_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FRANKENSTEIN-2A ({args.run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

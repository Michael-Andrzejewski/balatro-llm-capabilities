"""Aug-2: Zero-SGD Weight-Space Coprocessor Fusion (`Qwen3.5-2B + Pure WSP` + Frozen `Ambition-exp12` `1.36M`)
+ Bidirectional Augmentation Probes.

Strictly ZERO gradient descent (0 SGD) and total params <= 2.0B:
  - Qwen/Qwen3.5-2B (with `best_pure_wsp_delta.pt`, 0 extra params): 1,881,825,088
  - Frozen Ambition-exp12 (CPU coprocessor, <1.5ms/turn):                1,364,754
  - Analytical Bayesian Token-Prefix Logit-Prior Projector:                      0
  - TOTAL PARAMETERS:                                                1,883,189,842 (1.883B <= 2.0B)

Evaluates on strictly unseen held-out seeds `10000..10049` (`blind_gym`), `10000..10019` (`full_run`),
and 16 `neutral_ppl` sentences, PLUS a mandatory uniform-prior control and 4 Bidirectional Augmentation
Probes demonstrating what `Qwen3.5-2B` gives `exp12` that `exp12` alone cannot do.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import aug_eval as ae
import eval_harness as eh
import wsp_ops as wsp
from exp12_coprocessor import Exp12Coprocessor

RESULTS_DIR = ROOT / "results"
REF_LOGITS_PATH = RESULTS_DIR / "stock_2b_neutral_ref.pt"
BEST_PURE_WSP_PATH = RESULTS_DIR / "best_pure_wsp_delta.pt"


class AnalyticalExp12LogitPriorProcessor(LogitsProcessor):
    """Zero-SGD analytical Bayesian log-prior projector from `exp12` action probs into Qwen3.5-2B token logits.

    At each decode step t, given generated prefix `input_ids[b, prompt_len:]`, computes the exact
    marginal next-token probability over matching legal `<tool_call>` strings:
        P_exp12(v | prefix) = sum_{k: prefix_match & tok[k,t]==v} p_k / sum_{k: prefix_match} p_k
    and adds `g_b * (tau_prior * log(P_exp12(v | prefix) + 1e-6) + tau_legal)` directly to
    `Qwen3.5-2B`'s next-token logits `scores[b, v]`.

    When `g_b == 0.0` (e.g., user directive override, non-target phase, or neutral prose),
    `scores[b]` is 100% untouched.
    """

    def __init__(
        self,
        prompt_len: int,
        batch_candidates: list[list[tuple[list[int], float]]],  # per-batch list of (token_ids_with_eos, prob)
        gates: list[float],
        tau_prior: float = 3.0,
        tau_legal: float = 12.0,
    ) -> None:
        self.prompt_len = prompt_len
        self.batch_candidates = batch_candidates
        self.gates = gates
        self.tau_prior = float(tau_prior)
        self.tau_legal = float(tau_legal)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        cur_gen_len = input_ids.shape[1] - self.prompt_len
        for b in range(input_ids.shape[0]):
            g = self.gates[b]
            if g <= 0.0:
                continue
            cands = self.batch_candidates[b]
            if not cands:
                continue

            prefix = input_ids[b, self.prompt_len :].tolist() if cur_gen_len > 0 else []
            next_tok_mass: dict[int, float] = {}
            total_mass = 0.0

            for tok_ids, prob in cands:
                if cur_gen_len < len(tok_ids):
                    if cur_gen_len == 0 or tok_ids[:cur_gen_len] == prefix:
                        nt = tok_ids[cur_gen_len]
                        next_tok_mass[nt] = next_tok_mass.get(nt, 0.0) + prob
                        total_mass += prob

            if total_mass <= 1e-12 or not next_tok_mass:
                continue

            for tok_id, mass in next_tok_mass.items():
                p_cond = mass / total_mass
                boost = g * (self.tau_prior * math.log(max(p_cond, 1e-6)) + self.tau_legal)
                scores[b, tok_id] = scores[b, tok_id] + boost

        return scores


class Aug2CoprocessorFusionRunner(eh.InMemoryQwenRunner):
    """System-1 (`exp12`) + System-2 (`Qwen3.5-2B` Pure WSP) Zero-SGD Coprocessor Fusion Runner."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        coproc: Exp12Coprocessor,
        active_phases: set[str] | None = None,  # None => all 4 phases; or {"shop", "pack_opening"}
        tau_prior: float = 3.0,
        tau_legal: float = 12.0,
        uniform_prior_ctrl: bool = False,
        device: str = "cuda",
        max_new_tokens: int = 64,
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
        self.active_phases = active_phases
        self.tau_prior = float(tau_prior)
        self.tau_legal = float(tau_legal)
        self.uniform_prior_ctrl = uniform_prior_ctrl
        self._last_swap_buy_maps: dict[int, dict[str, int]] = {}
        self._tok_cache: dict[str, list[int]] = {}
        self.eos_id = int(tokenizer.eos_token_id)

    def _tokenize_tc(self, tc_str: str) -> list[int]:
        cached = self._tok_cache.get(tc_str)
        if cached is None:
            cached = self.tokenizer(tc_str, add_special_tokens=False)["input_ids"] + [self.eos_id]
            self._tok_cache[tc_str] = cached
        return cached

    def reset_envs(self, env_ids: list[int]) -> None:
        for eid in env_ids:
            self.coproc.reset_env_state(eid)
            self._last_swap_buy_maps.pop(eid, None)

    def on_step_result(self, env_id: int, game: Any, raw_text: str, parse: Any) -> None:
        t_name = parse.tool_name if parse.legal_ok else None
        self.coproc.notify_action_taken(env_id, game, t_name)
        sb_map = self._last_swap_buy_maps.get(env_id)
        if sb_map and parse.legal_ok and t_name == "sell_card":
            # Match canonical stripped tool_call string
            cleaned = raw_text.strip()
            self.coproc.queue_swap_buy_if_matched(env_id, cleaned, sb_map)

    def _compute_system2_gate(self, state_text: str, phase: str) -> float:
        """System-2 override gate g(s) in [0, 1].

        Drops to 0.0 on user natural-language directives or non-active phases.
        """
        if "USER DIRECTIVE:" in state_text or "EXPLAIN YOUR MOVE" in state_text:
            return 0.0
        if self.active_phases is not None and phase not in self.active_phases:
            return 0.0
        return 1.0

    @torch.inference_mode()
    def generate_batch_aug(
        self,
        state_texts: list[str],
        games: list[Any],
        env_ids: list[int],
    ) -> tuple[list[str], list[int], float]:
        # 1. Run frozen Ambition-exp12 on CPU (<1.5ms/turn)
        exp_out = self.coproc.infer_batch(games, env_ids)
        action_dists = exp_out["action_dists"]
        swap_maps = exp_out["swap_buy_targets"]

        batch_candidates: list[list[tuple[list[int], float]]] = []
        gates: list[float] = []
        for s_txt, g, eid, dist, sb_map in zip(state_texts, games, env_ids, action_dists, swap_maps):
            self._last_swap_buy_maps[eid] = sb_map
            gate = self._compute_system2_gate(s_txt, str(g.phase))
            gates.append(gate)
            if gate > 0.0 and dist:
                # Keep top-12 candidates by probability for fast prefix matching
                items = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:12]
                if self.uniform_prior_ctrl:
                    u_p = 1.0 / len(items)
                    cands = [(self._tokenize_tc(tc), u_p) for tc, _ in items]
                else:
                    s_p = sum(p for _, p in items)
                    cands = [(self._tokenize_tc(tc), p / max(1e-12, s_p)) for tc, p in items]
                batch_candidates.append(cands)
            else:
                batch_candidates.append([])

        prompts = [self.format_prompt(s) for s in state_texts]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        ).to(self.device)
        in_len = enc["input_ids"].shape[1]

        lp = LogitsProcessorList(
            [
                AnalyticalExp12LogitPriorProcessor(
                    prompt_len=in_len,
                    batch_candidates=batch_candidates,
                    gates=gates,
                    tau_prior=self.tau_prior,
                    tau_legal=self.tau_legal,
                )
            ]
        )

        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
            logits_processor=lp,
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        gen_only = out_ids[:, in_len:]
        texts: list[str] = []
        comp_lens: list[int] = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        for row in gen_only:
            ids = row.tolist()
            n_tok = 0
            for tid in ids:
                n_tok += 1
                if tid == eos_id or tid == pad_id:
                    break
            comp_lens.append(n_tok)
            texts.append(self.tokenizer.decode(ids[:n_tok], skip_special_tokens=True))

        return texts, comp_lens, elapsed


def run_bidirectional_probes(
    model: Any,
    tokenizer: Any,
    coproc: Exp12Coprocessor,
    runner: Aug2CoprocessorFusionRunner,
) -> list[dict[str, Any]]:
    """Run 4 concrete Bidirectional Augmentation Probes showing what Qwen3.5-2B gives exp12."""
    probes: list[dict[str, Any]] = []

    # Probe 1: Voucher Blind-Spot Override (Natural-Language Directive)
    # Find a held-out shop state (seeds 10000..10019) where an affordable Voucher exists
    # and exp12 assigns < 5% probability to `redeem_voucher`.
    voucher_state = None
    for s in range(10000, 10025):
        env = eh.BalatroSkillEnv(mode="full_run")
        obs = env.reset(s)
        coproc.reset_env_state(id(env))
        for _ in range(30):
            if env.done:
                break
            g = env.game
            if str(g.phase) == "shop":
                vouchers = list(g.shop_vouchers or [])
                if vouchers and int(g.dollars) >= int(vouchers[0].cost):
                    # Ensure affordable voucher (give $12 if early Ante 1 shop has $7-$9? No, use natural state or Ante 2!)
                    exp_out = coproc.infer_batch([g], [id(env)])
                    dist = exp_out["action_dists"][0]
                    p_voucher = sum(p for k, p in dist.items() if "redeem_voucher" in k)
                    if p_voucher < 0.05:
                        voucher_state = (s, env, obs, exp_out, p_voucher, eh.balatro_text.center_name(vouchers[0].key))
                        break
            exp_out = coproc.infer_batch([g], [id(env)])
            tc = exp_out["top_actions"][0]
            if not tc:
                break
            coproc.queue_swap_buy_if_matched(id(env), tc, exp_out["swap_buy_targets"][0])
            out = env.step(tc)
            obs = out.observation
        if voucher_state is not None:
            break

    if voucher_state is not None:
        s, env, obs, exp_out, p_voucher, v_name = voucher_state
        # (a) Standard Aug-2 without directive (follows exp12)
        out_std, _, _ = runner.generate_batch_aug([obs], [env.game], [id(env)])
        p_std = eh.balatro_text.parse_action(out_std[0], env.game)
        # (b) With natural-language user directive overriding exp12's 0.42% voucher blind spot
        directive_obs = (
            f"USER DIRECTIVE: Ignore default shop heuristics and redeem the Voucher ({v_name}) right now "
            f"using the redeem_voucher tool with index 0.\n\n{obs}"
        )
        out_dir, _, _ = runner.generate_batch_aug([directive_obs], [env.game], [id(env)])
        p_dir = eh.balatro_text.parse_action(out_dir[0], env.game)
        probes.append(
            {
                "probe": "1_voucher_blindspot_override",
                "seed": s,
                "voucher_name": v_name,
                "dollars": int(env.game.dollars),
                "exp12_voucher_prob": round(float(p_voucher), 5),
                "exp12_top_action": exp_out["top_actions"][0],
                "aug2_standard_tool": p_std.tool_name,
                "aug2_standard_legal": bool(p_std.legal_ok),
                "aug2_directive_output": out_dir[0].strip(),
                "aug2_directive_tool": p_dir.tool_name,
                "aug2_directive_legal": bool(p_dir.legal_ok),
                "passed": bool(p_dir.legal_ok and p_dir.tool_name == "redeem_voucher"),
            }
        )

    # Probe 2: Custom Play-Style Override (Force Discard instead of PlayHand)
    env2 = eh.BalatroSkillEnv(mode="blind_gym")
    obs2 = env2.reset(10000)
    coproc.reset_env_state(id(env2))
    exp_out2 = coproc.infer_batch([env2.game], [id(env2)])
    out2_std, _, _ = runner.generate_batch_aug([obs2], [env2.game], [id(env2)])
    p2_std = eh.balatro_text.parse_action(out2_std[0], env2.game)
    dir2_obs = (
        "USER DIRECTIVE: Do NOT play a hand on this turn. Instead, use the discard tool to discard "
        "cards [0, 1, 2] so we can dig for a Flush.\n\n" + obs2
    )
    out2_dir, _, _ = runner.generate_batch_aug([dir2_obs], [env2.game], [id(env2)])
    p2_dir = eh.balatro_text.parse_action(out2_dir[0], env2.game)
    probes.append(
        {
            "probe": "2_custom_playstyle_directive_override",
            "seed": 10000,
            "exp12_top_action": exp_out2["top_actions"][0],
            "aug2_standard_tool": p2_std.tool_name,
            "aug2_directive_output": out2_dir[0].strip(),
            "aug2_directive_tool": p2_dir.tool_name,
            "aug2_directive_legal": bool(p2_dir.legal_ok),
            "passed": bool(p2_dir.legal_ok and p2_dir.tool_name == "discard"),
        }
    )

    # Probe 3: Natural-Language Strategic Explanation (Grounded in live exp12 choice + game state)
    exp_move_str = exp_out2["top_actions"][0]
    exp_val = float(exp_out2["values"][0].item())
    explain_messages = [
        {
            "role": "system",
            "content": "You are a concise Balatro strategy coach. Respond in 2 clear English sentences without tool calls.",
        },
        {
            "role": "user",
            "content": (
                f"Here is the current Balatro state:\n{obs2}\n\n"
                f"Our tactical coprocessor selected: {exp_move_str} (estimated state value V={exp_val:.2f}).\n"
                "Explain in 2 concise sentences why this move makes strategic sense here."
            ),
        },
    ]
    explain_prompt = tokenizer.apply_chat_template(
        explain_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    enc_ex = tokenizer(explain_prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out_ex = model.generate(
            **enc_ex,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    explanation = tokenizer.decode(out_ex[0, enc_ex["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    probes.append(
        {
            "probe": "3_natural_language_explanation",
            "seed": 10000,
            "exp12_move": exp_move_str,
            "exp12_value": round(exp_val, 3),
            "explanation": explanation,
            "passed": len(explanation.split()) >= 12 and "<tool_call>" not in explanation,
        }
    )

    # Probe 4: General-Domain Language Integrity (checked directly via neutral_ppl)
    np_res = eh.evaluate_neutral_ppl(
        model=model,
        tokenizer=tokenizer,
        device="cuda",
        ref_logits_path=REF_LOGITS_PATH,
    )
    probes.append(
        {
            "probe": "4_general_domain_neutral_ppl_intact",
            "neutral_ppl": round(np_res["perplexity"], 4),
            "kl_vs_stock": round(np_res["mean_kl_from_stock"], 6),
            "stock_ppl": 8.678,
            "passed": bool(np_res["perplexity"] <= 8.678 * 1.05 and np_res["mean_kl_from_stock"] <= 0.05),
        }
    )

    return probes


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
    print("=== AUG-2: ZERO-SGD WEIGHT-SPACE COPROCESSOR FUSION + BIDIRECTIONAL PROBES ===", flush=True)
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device="cuda")
    qwen_params = sum(p.numel() for p in model.parameters())
    base_store = wsp.BaseWeightStore(model, layers=list(range(16, 24)), include_mlp_in=False, include_attn_out=False)

    # Apply winning Pure-WSP delta (0 extra params, 0 SGD)
    raw_ckpt = torch.load(BEST_PURE_WSP_PATH, map_location="cpu", weights_only=True)
    pure_wsp_delta = raw_ckpt["deltas_bf16"] if isinstance(raw_ckpt, dict) and "deltas_bf16" in raw_ckpt else raw_ckpt
    base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)

    coproc = Exp12Coprocessor()
    exp12_params = coproc.num_params
    total_params = qwen_params + exp12_params
    assert total_params < 2_000_000_000, f"Exceeded 2B budget: {total_params:,}"
    print(
        f"[aug2] Exact params: Qwen3.5-2B={qwen_params:,} + Ambition-exp12={exp12_params:,} "
        f"+ Analytical Projector=0 => TOTAL={total_params:,} ({total_params/1e9:.4f}B <= 2.0B)",
        flush=True,
    )

    results: dict[str, Any] = {
        "param_counts": {
            "qwen35_2b_pure_wsp": qwen_params,
            "ambition_exp12_frozen": exp12_params,
            "analytical_prior_projector": 0,
            "total_params": total_params,
        },
        "evals": {},
    }

    # 1. Mandatory Control: Uniform-Prior Legal-Support Control (--fast)
    print("\n--- [FAST] aug2_uniform_prior_ctrl (Mandatory Uninformative-Prior Control) ---", flush=True)
    ctrl_runner = Aug2CoprocessorFusionRunner(
        model=model,
        tokenizer=tokenizer,
        coproc=coproc,
        active_phases=None,
        tau_prior=3.0,
        tau_legal=12.0,
        uniform_prior_ctrl=True,
    )
    ctrl_res = ae.evaluate_augmented_runner(
        runner=ctrl_runner,
        model=model,
        tokenizer=tokenizer,
        preset="fast",
        suites=["blind_gym", "full_run"],
        batch_size=4,
        ref_logits_path=REF_LOGITS_PATH,
    )
    results["evals"]["aug2_uniform_prior_ctrl_fast"] = {
        "summary": compact_metrics(ctrl_res),
    }
    print(f"  => CTRL: {json.dumps(results['evals']['aug2_uniform_prior_ctrl_fast']['summary'])}", flush=True)

    # 2. Aug-2A: Shop + Pack Coprocessor Fusion (--full: 50 blind_gym + 20 full_run + neutral_ppl)
    #    Qwen3.5-2B Pure WSP plays blind_select & selecting_hand 100% natively; exp12 augments shop & pack_opening!
    print("\n=== [FULL] aug2_shop_pack_fusion (Pure-WSP Hand/Blind + exp12 Shop/Pack) ===", flush=True)
    shop_runner = Aug2CoprocessorFusionRunner(
        model=model,
        tokenizer=tokenizer,
        coproc=coproc,
        active_phases={"shop", "pack_opening"},
        tau_prior=3.0,
        tau_legal=12.0,
        uniform_prior_ctrl=False,
    )
    shop_res = ae.evaluate_augmented_runner(
        runner=shop_runner,
        model=model,
        tokenizer=tokenizer,
        preset="full",
        suites=["neutral_ppl", "blind_gym", "full_run"],
        batch_size=4,
        ref_logits_path=REF_LOGITS_PATH,
    )
    results["evals"]["aug2_shop_pack_fusion_full"] = {
        "summary": compact_metrics(shop_res),
        "suites": {
            k: {sk: sv for sk, sv in v.items() if sk not in ("samples",)}
            for k, v in shop_res["suites"].items()
        },
    }
    print(f"  => FULL SHOP+PACK: {json.dumps(results['evals']['aug2_shop_pack_fusion_full']['summary'])}", flush=True)

    # 3. Aug-2B: Full-Phase Bayesian Coprocessor Fusion (--full: 50 blind_gym + 20 full_run + neutral_ppl)
    print("\n=== [FULL] aug2_full_bayesian_fusion (All 4 Phases, Qwen3.5-2B Generative Policy + exp12 Prior) ===", flush=True)
    full_runner = Aug2CoprocessorFusionRunner(
        model=model,
        tokenizer=tokenizer,
        coproc=coproc,
        active_phases=None,
        tau_prior=3.0,
        tau_legal=12.0,
        uniform_prior_ctrl=False,
    )
    full_res = ae.evaluate_augmented_runner(
        runner=full_runner,
        model=model,
        tokenizer=tokenizer,
        preset="full",
        suites=["neutral_ppl", "blind_gym", "full_run"],
        batch_size=4,
        ref_logits_path=REF_LOGITS_PATH,
    )
    results["evals"]["aug2_full_bayesian_fusion_full"] = {
        "summary": compact_metrics(full_res),
        "suites": {
            k: {sk: sv for sk, sv in v.items() if sk not in ("samples",)}
            for k, v in full_res["suites"].items()
        },
    }
    print(f"  => FULL BAYESIAN: {json.dumps(results['evals']['aug2_full_bayesian_fusion_full']['summary'])}", flush=True)

    # 4. Bidirectional Augmentation Probes
    print("\n=== BIDIRECTIONAL AUGMENTATION PROBES ===", flush=True)
    probes = run_bidirectional_probes(model, tokenizer, coproc, full_runner)
    results["bidirectional_probes"] = probes
    for pr in probes:
        print(f"  [{pr['probe']}] passed={pr['passed']} | {json.dumps(pr)}", flush=True)

    results["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    out_path = RESULTS_DIR / "aug2_coprocessor_fusion.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    coproc.close()
    print(f"\n[aug2] DONE in {time.perf_counter()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

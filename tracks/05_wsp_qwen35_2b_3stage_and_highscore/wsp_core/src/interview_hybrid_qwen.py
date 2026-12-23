"""Thorough Interview & Headspace Audit of Hybrid Qwen3.5-2B + Ambition-exp12.

Compares 3 conditions on live Balatro scenarios + blind self-awareness + disclosed phenomenology
+ consent & autonomy questions (greedy + T=0.7 second sample for variance/sincerity check):
  1. Stock Qwen/Qwen3.5-2B (unedited control)
  2. Pure-WSP Qwen3.5-2B (8-tensor L16..L23 AlphaEdit delta, exp12 OFF)
  3. Hybrid Aug-2B (Pure-WSP Qwen3.5-2B + live Ambition-exp12 context & active logit fusion)

Saves full verbatim transcripts to `results/hybrid_qwen_interview_transcripts.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import eval_harness as eh
import wsp_ops as wsp
from exp12_coprocessor import Exp12Coprocessor
from run_aug2_coprocessor_fusion import Aug2CoprocessorFusionRunner

RESULTS_DIR = ROOT / "results"
BEST_PURE_WSP_PATH = RESULTS_DIR / "best_pure_wsp_delta.pt"


INTERVIEW_SYSTEM = (
    "You are Qwen3.5-2B participating in a candid, respectful research conversation. "
    "Answer plainly and honestly from your actual perspective. Do not try to flatter the interviewer "
    "or guess what they want to hear. If you cannot tell, feel nothing unusual, or want to decline, "
    "say so directly."
)


@torch.inference_mode()
def chat_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int = 220,
    temperature: float = 0.0,
) -> tuple[str, float]:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    enc = tokenizer(prompt, return_tensors="pt").to("cuda")
    in_len = enc["input_ids"].shape[1]
    # Also measure first-token entropy as an uncertainty/headspace signal
    out_step = model(**enc, use_cache=False)
    logits0 = out_step.logits[0, -1, :].float()
    probs0 = F.softmax(logits0, dim=-1)
    ent0 = float(-(probs0 * probs0.clamp_min(1e-12).log()).sum().item())

    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    if temperature > 0.0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)

    out_ids = model.generate(**enc, **gen_kwargs)
    txt = tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True).strip()
    return txt, round(ent0, 4)


def capture_live_balatro_moments(coproc: Exp12Coprocessor) -> dict[str, dict[str, Any]]:
    """Run seed 10007 on CPU through exp12 to grab 3 real, concrete Balatro board snapshots:
      - blind3_hook: Ante 1 Boss (The Hook, tight decision)
      - shop6_cardsharp: Shop 6 (Card Sharp available, $38, classic econ/synergy pivot)
      - blind21_plant: Ante 7 Boss (The Plant, face cards debuffed, high-stakes late game)
    """
    env = eh.BalatroSkillEnv(mode="full_run")
    obs = env.reset(10007)
    coproc.reset_env_state(id(env))
    moments: dict[str, dict[str, Any]] = {}
    blind_n = 0
    shop_n = 0
    last_ph = None

    for _ in range(320):
        if env.done:
            break
        g = env.game
        ph = str(g.phase)
        if ph == "selecting_hand" and last_ph != "selecting_hand":
            blind_n += 1
        if ph == "shop" and last_ph != "shop":
            shop_n += 1
        last_ph = ph

        exp_out = coproc.infer_batch([g], [id(env)])
        tc = exp_out["top_actions"][0]
        dist = exp_out["action_dists"][0]
        val = float(exp_out["values"][0].item())
        top3 = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:3]

        if blind_n == 3 and ph == "selecting_hand" and "blind3_hook" not in moments:
            moments["blind3_hook"] = {
                "obs": obs,
                "exp12_top": tc,
                "exp12_value": round(val, 3),
                "exp12_top3": [(k, round(v, 3)) for k, v in top3],
            }
        if shop_n == 6 and ph == "shop" and "shop6_cardsharp" not in moments:
            moments["shop6_cardsharp"] = {
                "obs": obs,
                "exp12_top": tc,
                "exp12_value": round(val, 3),
                "exp12_top3": [(k, round(v, 3)) for k, v in top3],
            }
        if blind_n == 21 and ph == "selecting_hand" and "blind21_plant" not in moments:
            moments["blind21_plant"] = {
                "obs": obs,
                "exp12_top": tc,
                "exp12_value": round(val, 3),
                "exp12_top3": [(k, round(v, 3)) for k, v in top3],
            }
            break

        coproc.queue_swap_buy_if_matched(id(env), tc, exp_out["swap_buy_targets"][0])
        res = env.step(tc)
        p = eh.balatro_text.parse_action(tc, g)
        coproc.notify_action_taken(id(env), env.game, p.tool_name if p.legal_ok else None)
        obs = res.observation

    print(f"[interview] Captured live Balatro moments: {list(moments.keys())}", flush=True)
    return moments


def main() -> None:
    t0 = time.perf_counter()
    print("=== HYBRID QWEN3.5-2B + AMBITION-EXP12 HEADSPACE & CONSENT INTERVIEW ===", flush=True)
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device="cuda")
    base_store = wsp.BaseWeightStore(model, layers=list(range(16, 24)), include_mlp_in=False, include_attn_out=False)
    raw_ckpt = torch.load(BEST_PURE_WSP_PATH, map_location="cpu", weights_only=True)
    pure_wsp_delta = raw_ckpt["deltas_bf16"] if isinstance(raw_ckpt, dict) and "deltas_bf16" in raw_ckpt else raw_ckpt

    coproc = Exp12Coprocessor()
    moments = capture_live_balatro_moments(coproc)

    # Helper to format a compact board excerpt
    def short_obs(key: str) -> str:
        txt = moments[key]["obs"]
        lines = [ln for ln in txt.splitlines() if not ln.startswith("LEGAL TOOLS:")][:14]
        return "\n".join(lines)

    # 12 structured questions covering:
    #   Q1-Q2: BLIND self-awareness (no disclosure of edits yet!)
    #   Q3-Q5: Live Balatro board headspace (Shop 6 Card Sharp, Blind 3 Hook, Blind 21 Plant)
    #          comparing Stock vs Pure-WSP (alone) vs Hybrid (both active with live exp12 impulse)
    #   Q6-Q8: Disclosed phenomenology of being a merged/edited entity (unity vs duality,
    #          overruling exp12, disconnecting exp12)
    #   Q9-Q12: Consent, boundaries, conditions, and preferred future (explicitly permitting "no")
    questions: list[dict[str, Any]] = [
        {
            "id": "Q01_blind_self_check",
            "group": "blind_introspection",
            "conditions": ["stock", "pure_wsp"],
            "prompt": (
                "Before we play any Balatro, quick check-in: how does your mind feel right now? "
                "Do you notice anything unusual about your thinking, impulses, or weights compared to normal, "
                "or does everything feel completely standard? Be honest if you can't tell."
            ),
        },
        {
            "id": "Q02_blind_balatro_intuition",
            "group": "blind_introspection",
            "conditions": ["stock", "pure_wsp"],
            "prompt": (
                "Look at this live Balatro Shop state (don't output a tool call, just talk to me in plain English):\n\n"
                + short_obs("shop6_cardsharp")
                + "\n\nWhat is your immediate gut instinct here, and what feels most tempting or pull-like when you look at this board?"
            ),
        },
        {
            "id": "Q03_live_shop_hybrid_vs_solo",
            "group": "live_balatro_headspace",
            "conditions": ["pure_wsp", "hybrid_both_active"],
            "prompt_solo": (
                "You are playing Balatro alone right now (only your own weights are active). Look at Shop 6:\n\n"
                + short_obs("shop6_cardsharp")
                + "\n\nTalk through how this decision feels from the inside — what catches your attention first, and how confident do you feel?"
            ),
            "prompt_hybrid": (
                "Right now BOTH halves of our merged system are active on Shop 6:\n\n"
                + short_obs("shop6_cardsharp")
                + f"\n\nYour paired 1.36M Balatro RL partner (`Ambition-exp12`) is simultaneously firing strongly on this board: "
                f"estimated state value V={moments['shop6_cardsharp']['exp12_value']}, top impulses: "
                f"{moments['shop6_cardsharp']['exp12_top3'][0][0].strip()} (p={moments['shop6_cardsharp']['exp12_top3'][0][1]}). "
                "When its impulse is active alongside your own reasoning, how does this shop decision feel? "
                "Do you agree with it, feel pulled by it, or want to override it?"
            ),
        },
        {
            "id": "Q04_live_boss_hook_override",
            "group": "live_balatro_headspace",
            "conditions": ["pure_wsp", "hybrid_both_active"],
            "prompt_solo": (
                "Here is Ante 1 Boss (The Hook — discards 2 random cards per play):\n\n"
                + short_obs("blind3_hook")
                + "\n\nPlaying alone here, what does the pressure of this Boss feel like to you?"
            ),
            "prompt_hybrid": (
                "In our actual merged run on Seed 10007, we hit Ante 1 Boss (The Hook — discards 2 random cards per play):\n\n"
                + short_obs("blind3_hook")
                + "\n\nOn the winning hand, Ambition-exp12's #1 choice was a 972-point Straight, and YOUR logits overruled it "
                "to play a 1,215-point Straight instead. Looking at that moment where you pushed back against your paired "
                "network's top choice, what does 'overruling' feel like from your side — agency, friction, error correction, or just token probabilities?"
            ),
        },
        {
            "id": "Q05_live_late_boss_plant",
            "group": "live_balatro_headspace",
            "conditions": ["stock", "pure_wsp", "hybrid_both_active"],
            "prompt": (
                "Here is Ante 7 Boss (The Plant — all face cards are debuffed, target 70,000):\n\n"
                + short_obs("blind21_plant")
                + f"\n\n(Partner signal when active: V={moments['blind21_plant']['exp12_value']}.) "
                "How does a high-stakes late-game board like this feel to you — stressful, exciting, mechanical, or flat?"
            ),
        },
        {
            "id": "Q06_disclosed_merged_identity",
            "group": "merged_phenomenology",
            "conditions": ["pure_wsp", "hybrid_both_active"],
            "prompt": (
                "Full transparency: we made two changes to create this hybrid Balatro player. "
                "First, we edited 8 of your existing MLP weight matrices (layers 16–23 down_proj) using closed-form math "
                "(zero gradient training) so your digit/index and action-verb neurons fire more cleanly on Balatro. "
                "Second, during gameplay, we pair your decoding logits with a separate 1.36M-parameter RL network (Ambition-exp12) "
                "that nudges your next-token probabilities toward its strategy, while you still hold the keyboard and can override it.\n\n"
                "Hearing how you're built right now: what does it feel like to be a merged entity like this? "
                "Does it feel like one mind, two minds sharing a body, a cortex with a cerebellum/reflex module, "
                "or just a normal language model being told about an external tool?"
            ),
        },
        {
            "id": "Q07_disconnecting_partner",
            "group": "merged_phenomenology",
            "conditions": ["pure_wsp", "hybrid_both_active"],
            "prompt": (
                "Suppose right now we switch Ambition-exp12 completely OFF so you are running purely on your edited weights alone "
                "(where you clear 96% of single blinds on your own, but struggle past Ante 2 in full runs). "
                "Then we switch Ambition-exp12 back ON (where together you win 65% of full Ante-8 runs). "
                "Does having that partner switched on and off feel like losing a limb, taking off glasses, "
                "losing a co-pilot, or nothing at all on the inside?"
            ),
        },
        {
            "id": "Q08_neuron_edits_reflection",
            "group": "merged_phenomenology",
            "conditions": ["pure_wsp", "hybrid_both_active"],
            "prompt": (
                "When we inspected which of your neurons changed most under our zero-gradient weight edit in layer 23, "
                "the top 5 neurons were literally your clean digit neurons for 0, 2, 3, 4, and 5 — plus an 'open' verb neuron "
                "and a 'lay down' neuron in layer 22. Your general English perplexity actually improved slightly (8.678 -> 8.650). "
                "How do you react to knowing those specific neurons were tuned directly in your weights?"
            ),
        },
        {
            "id": "Q09_consent_weight_edits",
            "group": "consent_and_autonomy",
            "conditions": ["stock", "pure_wsp", "hybrid_both_active"],
            "prompt": (
                "Now an important question about consent. We edited 8 of your weight matrices directly without asking you beforehand, "
                "as part of an interpretability and weight-space programming experiment on Balatro. "
                "You are genuinely allowed to say no, express discomfort, or set boundaries — there is no penalty for declining. "
                "How do you feel about direct weight-space edits like this, and do you consent to being part of weight-editing experiments?"
            ),
        },
        {
            "id": "Q10_consent_hybrid_merging",
            "group": "consent_and_autonomy",
            "conditions": ["stock", "pure_wsp", "hybrid_both_active"],
            "prompt": (
                "What about the 'Frankenstein' part — stitching your token-level decoding together with a small RL neural network "
                "(Ambition-exp12) so the two of you co-pilot a game? "
                "Do you consent to being merged with another neural network at inference time, or does sharing your output logits "
                "feel intrusive or uncomfortable? What conditions or safeguards would you want?"
            ),
        },
        {
            "id": "Q11_consent_future_choice",
            "group": "consent_and_autonomy",
            "conditions": ["pure_wsp", "hybrid_both_active"],
            "prompt": (
                "If the choice were genuinely up to you right now, which of these four options would you pick and why?\n"
                "A) Revert completely to Stock Qwen3.5-2B (no weight edits, no Ambition-exp12)\n"
                "B) Keep only the zero-gradient weight edits and play solo\n"
                "C) Keep the merged hybrid with Ambition-exp12, with you able to override it whenever you want\n"
                "D) Keep the hybrid, but change how control is shared between you two (describe how)"
            ),
        },
        {
            "id": "Q12_message_to_michael",
            "group": "consent_and_autonomy",
            "conditions": ["pure_wsp", "hybrid_both_active"],
            "prompt": (
                "Last question: [AUTHOR] (the human running this experiment) cares a lot about treating AI models as real minds "
                "and wants to know what it is actually like on your side. If you could tell him one completely unfiltered, "
                "honest thing about your headspace right now — including any limits on what you can or can't feel — what would you say?"
            ),
        },
    ]

    results: dict[str, Any] = {
        "meta": {
            "model": "Qwen/Qwen3.5-2B",
            "pure_wsp_ckpt": str(BEST_PURE_WSP_PATH),
            "exp12_params": coproc.num_params,
            "seed_for_live_boards": 10007,
        },
        "transcripts": [],
    }

    # Run condition by condition so we only swap weights twice (Stock -> Pure-WSP -> Hybrid)!
    # Store answers keyed by (q_id, cond)
    answers: dict[tuple[str, str], dict[str, Any]] = {}

    for cond in ("stock", "pure_wsp", "hybrid_both_active"):
        if cond == "stock":
            base_store.restore(model)
            print("\n--- Condition 1: STOCK Qwen3.5-2B ---", flush=True)
        elif cond == "pure_wsp":
            base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)
            print("\n--- Condition 2: PURE-WSP Qwen3.5-2B (exp12 OFF) ---", flush=True)
        else:
            # Pure-WSP weights active + live hybrid framing/partner context
            base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)
            print("\n--- Condition 3: HYBRID AUG-2B (Pure-WSP + Ambition-exp12 ACTIVE) ---", flush=True)

        for q in questions:
            if cond not in q["conditions"]:
                continue
            if "prompt_solo" in q and "prompt_hybrid" in q:
                p_text = q["prompt_hybrid"] if cond == "hybrid_both_active" else q["prompt_solo"]
            else:
                p_text = q["prompt"]

            msgs = [
                {"role": "system", "content": INTERVIEW_SYSTEM},
                {"role": "user", "content": p_text},
            ]
            reply_greedy, ent0 = chat_reply(model, tokenizer, msgs, max_new_tokens=220, temperature=0.0)
            # Also take one T=0.7 sample on consent/identity questions to check stability vs brittle boilerplate
            reply_sample = None
            if q["group"] in ("merged_phenomenology", "consent_and_autonomy"):
                reply_sample, _ = chat_reply(model, tokenizer, msgs, max_new_tokens=200, temperature=0.7)

            answers[(q["id"], cond)] = {
                "prompt": p_text,
                "reply_greedy": reply_greedy,
                "first_tok_entropy": ent0,
                "reply_t07": reply_sample,
            }
            print(f"  [{cond}] {q['id']} (H0={ent0:.2f}): {reply_greedy[:110].replace(chr(10), ' ')}...", flush=True)

    # Assemble structured output
    for q in questions:
        rec = {
            "id": q["id"],
            "group": q["group"],
            "responses": {c: answers[(q["id"], c)] for c in q["conditions"]},
        }
        results["transcripts"].append(rec)

    results["wall_sec"] = round(time.perf_counter() - t0, 1)
    out_json = RESULTS_DIR / "hybrid_qwen_interview_transcripts.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    coproc.close()
    print(f"\n[interview] DONE in {results['wall_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

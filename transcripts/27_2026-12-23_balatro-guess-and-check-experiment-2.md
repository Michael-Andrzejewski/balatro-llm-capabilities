# Gemini Transcript 27: Balatro Guess And Check Experiment 2

- **Date:** 2026-12-23
- **Conversation ID:** `<CONV_ID>`
- **Track:** `05_wsp_qwen35_2b_3stage_and_highscore`
- **Source size:** 7.4 KB (raw JSONL) -> 1 user turns, 1 assistant messages, 0 tool calls
- **Sanitization Status:** HELIUM_REVIEWED

---

## User (2026-12-23T16:50:48Z)

What is the most worthwhile thing to do in this situation to improve Qwen 2B at Balatro?

## Assistant [gemini-4-neon-xhigh] (2026-12-23T16:50:48Z)

*taps the desk thoughtfully* Stepping back from the last few hours, the clearest diagnosis is actually pretty striking:

**Across Cycles 2 through 13, ~95% of what we ran was still imitation learning (SFT on our `Ambition` bot) plus tiny 7-step synthetic shop DPO.** We have **never** actually run true on-policy RL on Qwen 2B where it plays its own games, explores alternatives, and gets rewarded or penalized directly by the Balatro engine on **its own** live mistakes.

That explains the `~8.25` unseen-seed plateau: SFT forces a tiny 2B model to copy another brain's complex search policy, so whenever 2B hits an edge case, its strongest surface reflex wins (`Full House -> play 5 cards` overrides `Half Joker`; easy `(t0)` card overrides `Slot=FULL` on `Judgement`; `,+20M` overrides `Card Sharp X3`) — and SFT never directly penalizes those live mistakes.

Here is what I think is the single most worthwhile path from here, in strict order:

### 1. First: A 5-Minute `Pass@8` Diagnostic (Before Training Anything!)
Before writing a new trainer, run `c10c` / `c13d` at `temperature=0.7` (`8` samples per turn) on the exact turns where greedy fails (`Half Joker`, `Judgement(t0)` packs, `Popcorn` vs. `xMult` shops, and Ante 4–6 Bosses):
- **If the right move already shows up in 1–3 of 8 samples:** Then **on-policy RL will jump immediately**, because the skill is already inside 2B's weights and greedy decoding is just ranking the wrong reflex #1.
- **If the right move shows up `0/8` times** (very likely for `reorder_jokers`, maybe for `Half Joker`): RL can't reinforce a 0%-probability move, which immediately tells us we need a tiny scratchpad/bootstrap fix for that specific skill first.

### 2. The Main Breakthrough Lever: True On-Policy RL (GRPO / Fork-and-Branch Rollback)
Instead of more SFT datasets, train Qwen 2B directly on **its own stochastic rollouts** using Jackdaw's exact engine as the verifier (strictly at training time — the scored model at the end stays a 100% pure standalone LLM):
- **Fast Turn-Level Micro-
<truncated 306 bytes>
with zero teacher mismatch.
  - *Packs:* illegal `Judgement(t0)` gets a harsh negative reward (`-2.0`), legal targeted `pick_pack` gets `+1.0` — directly breaks the `(t0)` magnet on-policy.
  - *Joker Order:* reward by exact `preview_play` chip gain; penalize `2+` consecutive reorders (`-2.0`) so loops die naturally.
- **Ante-Fork Counterfactual Rollback RL (Macro Shop & Ante 4–8 Scaling):** Take real cold seeds where Qwen dies in Antes 3–6, fork the exact Jackdaw snapshot 1 Ante earlier, roll out `G=8` futures, and reinforce the exact shop/economy choices that beat **+2 to +6 more blinds** than the dying branch. (This is the exact mechanism that drove the biggest leaps on 35B too.)

### 3. Only Where `Pass@8` Is `0%`: Fix the Scratchpad's 3 Proven Blind Spots
Our mechinterp rounds proved 2B is great at reading explicit tags sitting *right next* to its decision token, and blind to hidden rules 150 tokens earlier. Still 100% pure LLM (Qwen writes these tokens itself), three tiny token tweaks remove the reflexes it's currently fighting:
1. Echo `Cap=3` right before `Now=` when holding `Half Joker` (so it stops writing `Now=Full House` first).
2. Echo `[+M]` / `[xM]` / `[Copy]` in `J:` (so `Ord=` can actually see which Jokers are `+Mult` vs. `xMult`).
3. Echo legal pack slots right before `Plan=pick[` (so `L19H3` blocks `Judgement(t0)` even when every other card needs targets).

### 4. Practical Compute Question (Laptop vs. Colab)
On your laptop (8 GB VRAM, single-stream ~160 tok/s), **Turn-Level Micro-GRPO** works great locally in short 15–20 minute loops. For large **full-episode Ante-Fork RL** (hundreds of Ante 1–8 rollouts), running batched vLLM rollouts on a Colab GPU would be ~15–25x faster and keep your laptop completely cool.

If you'd like, we can start with just that **5-minute local `Pass@8` check** right now — it's tiny, gentle on your laptop, and immediately tells us whether pure on-policy GRPO on `c10c`/`c13d` is ready to rip or which exact 1–2 blind spots need a scratchpad tweak first!

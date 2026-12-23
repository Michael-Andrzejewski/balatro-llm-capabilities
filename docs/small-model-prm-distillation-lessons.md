# Small-Model PRM / Judge Distillation Lessons (Qwen3.5-2B Balatro, 2026-12-10)

Verified from Hydrogen Cycle 1 (`Hyd-C1`) vs `Ambition-10k SFT` on unseen Balatro seeds (`10000+`):
- `Ambition-10k SFT`: `9.60` mean blinds, `5.0%` Ante-8 win rate (first unseen-seed win on `seed=10013`, 0/205 errors), `92.0%` `blind_gym`, `96.7%` `shop_gym` (`+2.52` reward).
- `Hyd-C1` (48 Hydrogen-graded shops, `14/14` Neon audit agreement + 32 Jackdaw Joker-ordering states): `shop_gym` improved (`+2.52 -> +2.54`, `100%` legal), but `blind_gym` dipped `92% -> 88%` and `full_run` regressed `9.60 -> 5.65`.

## Three Critical General Principles for Distilling Large-Model Judgments into Small (~2B) Models

1. **Never put cross-entropy / DAgger loss on synthetic boilerplate `<think>` during RL.**
   - In `Hyd-C1`, `pg` (PRM-GRPO) was `-0.0004` while `dagger_nll` dropped from `2.06 -> 1.17` on a generic 1-line placeholder `<think>` string that didn't match Qwen's own reasoning distribution. Most of the gradient went into memorizing boilerplate instead of learning the judge's preferences.
   - **Rule:** Either use **pure on-policy PRM-GRPO** on the student's *own* `<think>` rollouts (`--dagger-weight 0.0`), OR if applying DAgger corrections, **mask the NLL loss strictly to the `<tool_call>` action tokens** (never synthetic `<think>`), or let the student generate its own `<think>` conditioned on the target action.

2. **Replicate the student's exact environment distribution + mix replay to prevent compounding forgetting.**
   - Training a 2B LoRA for multiple high-LR epochs on a narrow slice (e.g. only Ante 1 Round 1 shops, 0% hand-play replay) nudges shared weights off-manifold for other phases (`blind_gym` `-4%`). In a 24-blind sequential game, even `-4%` per blind compounds exponentially (`0.96^10 ≈ 0.66`).
   - **Rule:** Capture mid/late-game states directly from the student's real runs (e.g. **Prefix-Cached Shop Forking** on real Ante 2–6 builds with full run history), and mix a **10%–20% general replay anchor** from the champion's multi-phase distribution so narrow skill gyms never erode core execution.

3. **Always isolate A/B experiments cleanly on a benchmarked champion checkpoint.**
   - Never stack a new RL/PRM method on an unbenchmarked intermediate checkpoint (`rollback_v2` Step 5), or you can't separate the base drift from the new method's effect.
   - **Rule:** Branch cleanly from a verified champion, benchmark on fixed unseen seeds (`10000+`), and audit the first 10 judge grades + 1-in-10 thereafter before trusting the rubric at scale.

4. **Confirmed by two independent experiments (`Hyd-C1` + `Amb-PRM v1`): avoid narrow single-phase RL in ~2B models.**
   - Both `Hyd-C1` (shop-only Hydrogen PRM -> `blind_gym 88%`, `full_run 5.65`) and `Amb-PRM v1` (40 steps shop-only Ambition PRM + 16 replay turns -> `blind_gym 86%`, `full_run 4.75`) eroded `blind_gym` relative to `Amb-10k SFT` (`92%` `blind_gym`, `9.60` blinds, `5.0%` win).
   - **Rule:** In a 2B LoRA, `shop` and `selecting_hand` share the same weights, and a `-4%` to `-6%` per-blind dip compounds exponentially across 24 blinds. Always run **multi-phase RL** (end-to-end Counterfactual Rollback Tree-GRPO reinforcing both shop and hand-play turns together in true game proportions), and inject narrow new skills (like `swap_joker` ordering) inside balanced multi-phase SFT/RFT batches (`Amb-30k v2`) rather than isolated narrow RL.

# Gemini Transcript 28: Evaluating Intact Zero For Balatro

- **Date:** 2026-12-23
- **Conversation ID:** `<CONV_ID>`
- **Track:** `docs`
- **Source size:** 44.1 KB (raw JSONL) -> 1 user turns, 1 assistant messages, 10 tool calls
- **Sanitization Status:** HELIUM_REVIEWED

---

## User (2026-12-23T21:04:02Z)

Can you look into this? Could this be helpful for our Balatro work?
https://roboparty.github.io/INTACT-Zero/

This is from the guy who said he has "completely solved JEPA" 
(to which LeCun replied: 👀)

### Tool Action [gemini-4-neon-medium] (2026-12-23T21:04:02Z)

- `update_focus(focus="Researching INTACT-Zero and reviewing Balatro context")`
- `search_web(query="\"INTACT-Zero\" roboparty.github.io")`
- `search_web(query="\"INTACT-Zero\" JEPA arXiv")`
- `read_file(EndLine=250, Path="<NOTES_DIR>\\STATE.md", StartLine=1)`
- `read_file(EndLine=250, Path="<NOTES_DIR>\\notes\\qwen-balatro-master-playbook.md", StartLine=1)`

### Tool Action [gemini-4-neon-medium] (2026-12-23T21:04:15Z)

- `search_web(query="\"INTACT\" \"Isomorphic Intent-to-Action\" \"2607.26056\" architecture loss four-slot")`
- `search_web(query="\"INTACT-Zero\" roboparty architecture training details")`
- `search_web(query="\"completely solved JEPA\" LeCun INTACT")`

### Tool Action [gemini-4-neon-medium] (2026-12-23T21:04:31Z)

- `search_web(domain="roboparty.github.io", query="INTACT-Zero tasks limitations goal image sim-to-real")`
- `search_web(query="\"SADL\" \"Supply And Demand Loss\" Junhan Sun JEPA")`

## Assistant [gemini-4-neon-medium] (2026-12-23T21:04:44Z)

I dug into **INTACT-Zero**, the underlying **INTACT** paper (`arXiv:2607.26056`), and Junhan Sun's **SADL** paper.

**Short answer:** It's genuinely cool robotics work, not vaporware, **but it's not a good fit for our Balatro stack** (neither for `Qwen3.5-2B/4B` RL/CF-DPO nor for 0-SGD WSP). There is one small conceptual piece worth keeping in our back pocket, though.

---

### What INTACT-Zero Actually Is (and the "Solved JEPA" Context)

Junhan Sun (Zhejiang University / RoboParty Lab) made that viral *"I've completely solved JEPA"* post in mid-December without dropping a brand-new paper for that sweeping claim (which is why LeCun followed up his 👀 with a reminder that extraordinary claims need peer-reviewed evidence).

His actual open-sourced stack behind the buzz is three real pieces:
1. **SADL (Supply And Demand Loss, Nov 2026):** A drop-in, one-sided regularizer that fixes JEPA representation collapse (dropping collapse rates from ~50% to 0% across seeds and boosting effective rank 3.4x–6.4x) by penalizing the encoder whenever it supplies less feature variance than the downstream projector demands.
2. **INTACT (`arXiv:2607.26056`):** Standard JEPAs (V-JEPA, LeWM) learn a forward model (predicting the next latent state from an action), which forces slow test-time planning (like CEM over thousands of trajectories) to pick an action. INTACT trains an inverse **intent-to-action** operator directly using a shared four-slot input (`current state`, `intent displacement`, `state-intent interaction`, `previous action`), supervised on both 1-step local transitions (`z_{t+1} - z_t`) and stop-grad future goals (`sg(z_g) - z_t`). That lets it output actions in a single forward pass (~300x faster than CEM).
3. **INTACT-Zero (`roboparty.github.io/INTACT-Zero`):** Applies INTACT + SADL to zero-shot sim-to-real robot manipulation (~18M params, ViT-Tiny/14, ~5 ms inference, 500–1,000 sim trajectories/task, 1 epoch). It takes `(current RGB image, goal RGB image)` and runs tasks like bimanual Rubik's Cube face turns, marker insertion, and letter arrangement.

---

### Why It Doesn't Fit Balatro Directly

INTACT-Zero is built for **short-horizon, continuous, goal-image control**, which clashes with Balatro on three core axes:

- **No single goal state (`z_g`):** INTACT computes an intent vector by subtracting the current latent state from a known target state (`sg(z_g) - z_t`). In Balatro, you don't have a target board image to steer toward. Winning Ante 8 (or hitting `e50` Endless) could be Baron-Mime Steel Kings, Constellation + Pairs, or Photochad depending on shop RNG.
- **Discrete, stochastic, combinatorial transitions:** Latent displacement (`z_{t+1} - z_t`) works because robot arm physics are smooth and locally invertible. Balatro's hard part is discrete branching and hidden RNG (shop rerolls, Joker synergies, Boss Blind rules, deck draw order). There's no smooth vector from "I have \$12 and a Red Card" to "I beat Ante 8."
- **Wrong bottleneck for our setup:** Our `jackdaw` simulator is already exact and fast, and our `Qwen3.5-2B` bottlenecks are multi-ante shop economy/synergy judgment (for RL / Counterfactual Shop-Rollback DPO) and preserving `L19` working memory / shop-scaling circuits (for 0-SGD WSP). INTACT doesn't help with discrete tool-calling LLMs or credit assignment over 200-turn stochastic roguelike runs.

---

### The One Part Worth Remembering

If we ever build a **non-LLM Balatro value network or latent world model** (say, a small encoder that predicts long-horizon shop EV to guide MCTS or score-rollout search), **SADL** is genuinely worth stealing. Its diagnosis of how normalization layers hide a shared baseline component and silently starve upstream encoders of effective rank is clean, cheap (zero extra parameters), and directly relevant if we ever train a compact state encoder from scratch.

Otherwise, for our current Balatro campaigns, I'd admire INTACT-Zero as neat sim-to-real robotics work and keep our effort on our existing RL/CF-DPO and WSP tracks.

# Human-Equivalence, Anti-Exploit & Evaluation Protocol Specification

**Campaign:** 12-Hour `Qwen/Qwen3.5-2B` Balatro High-Score Campaign  
**Engine:** `jackdaw` v1.3.0 (Rust-backed vanilla Balatro 1.0.1o simulator, `Legality.VANILLA`)  
**Target Deck / Stake (Primary):** Red Deck (`b_red`), White Stake (`stake=1`), Full Endless Mode  
**Generalization Stakes:** Black Stake (`stake=4`), Gold Stake (`stake=8`)  
**Official Grading Metric:** Overflow-safe Arithmetic Mean of highest single-hand score across 50 cold seeds (`naneinf` / `NaN` / `inf` / `>= 1e308` clamped to `1.0e308`), audited by an Overseer AI for zero exploits.

---

## 1. Executive Summary of Audit Findings

A line-by-line code audit of `balatro-qwen-rl/src/balatro_text.py`, `balatro-qwen-rl/src/skill_envs.py`, `balatro-qwen-rl/scripts/benchmark.py`, `balatro-qwen-rl-ambitious/src/balatro_text.py`, `balatro-4b-l4/{config,env_wrapper}.py`, `weight-space programming experiments/src/{eval_harness,aug_eval}.py`, and `Desktop/AI/Platforms/balatro-bench/{PROTOCOL,BENCH,bench-briefing,bench-rpc.ps1}` plus live empirical probes on `jackdaw` v1.3.0 uncovered **seven critical compliance/correctness defects** in the legacy `balatro-qwen-rl` stack that MUST be fixed before training or evaluation:

| # | Legacy Defect (`balatro-qwen-rl`) | Empirical Verification (`jackdaw` v1.3.0) | Verdict |
|---|---|---|---|
| 1 | `_top_plays_summary` calls `game.preview_play(comb)` over all 218 subsets (`rolls=None`) | **Confirmed live:** (a) On `j_misprint`, `preview_play([0])` returned `96` matching actual `96` (vs `low=16`, `high=384`) — **leaks future RNG** (Misprint, Lucky, Bloodstone, Space Joker, Glass). (b) On Ante 2 **The House**, even `rolls="low"` returned `Pair, total=60` on face-down cards — **X-rays hidden cards**. (c) On Ante 8 **Amber Acorn**, leaks exact shuffled joker triggers. (d) Automated 218-hand exact solver far exceeds native Balatro UI and `balatro-bench`. | **RED — BAN** |
| 2 | `_joker_order_hint` injects `ORDER HINT: ... Use swap_joker(...)!` | Hardcoded external strategy coach commanding an exact move; also reads `game.jokers` directly and leaks flipped joker identities on **Amber Acorn**. | **RED — BAN** |
| 3 | Renderer reads `game.bot_view()`, `game.to_dict()`, and raw `game.jokers` / `game.hand` | **Confirmed live:** (a) `_format_joker` ignores `face_down` and exposes all flipped Jokers under **Amber Acorn**. (b) `bot_view()` leaks true rank/suit/key on face-down cards/jokers (`state.hidden=True` still includes `key/rank/suit`). (c) `bot_view()` **hard-crashes with `ValueError: unexpected number value 'nan'`** at **Ante 39**! By contrast, `game.player_view(episode_key)` redacts all hidden fields to `None`, sorts `deck` canonically (order-blind), scopes `current_round` targets to owned jokers, and survives both Ante 39 `nan` and `inf` chips! | **RED — REPLACE WITH `player_view(key)`** |
| 4 | `invalid_action_mode="fallback"` (`_fallback_action`) | On illegal output, the harness plays a legal 5-card hand (even auto-including Cerulean Bell's forced card!) or clicks `NextRound`/`SelectBlind`/`SkipPack` for the model. Lets broken models survive or score via harness intervention. | **RED — BAN AT EVAL** |
| 5 | `if g.won: self.done = True` (`skill_envs.py:314`) | Hard-terminates every winning run at Ante 8 (`~1e5` cap), making Endless Mode (`Ante 9–39`, `1e10–1e308`) impossible. **Confirmed live:** `jackdaw` natively enters Endless (`ante=9, won=True`) via `CashOut -> Shop -> NextRound`. | **CRITICAL BUG — FIX** |
| 6 | Missing `swap_hand` (`SwapHandLeft`/`Right`) and cross-phase `swap_joker` / `sell_card` | **Confirmed live:** In `jackdaw`, both **Death** (`Death(0,1)` and `Death(1,0)` both turn left-in-hand into right-in-hand) and **PlayHand** (**Hanging Chad + Photograph**: `96` -> `368` only after swapping face card left!) depend strictly on hand order. Also, copying **Burglar** with Blueprint/Brainstorm requires `swap_joker` during `blind_select`, and selling Jokers inside Buffoon packs requires `sell_card` in `pack_opening`. | **HIGH-SCORE BLOCKER — ADD** |
| 7 | In-game **Multi-Chicot + The Manacle** exploit exists in `jackdaw` | **Confirmed live (`seed=CHI38`):** Entering `bl_manacle` with `2x j_chicot` permanently raised `hand_size` from `8` -> `9` after the round! Would be disqualified by an Overseer AI. | **RED — DETECT & DQ** |

---

## 2. Green / Yellow / Red Human-Equivalence Audit

### 2.1 Reference Baseline: Native Balatro UI vs `balatro-bench`

To guarantee we **fairly beat standard LLMs (Hydrogen, Haiku, Opus, Fable, Neon, Astra)** with zero unfair advantage, we anchor our interface against BOTH (a) native vanilla Balatro 1.0.1o UI and (b) `balatro-bench`'s `PROTOCOL.md` & `bench-rpc.ps1`:

- **What `balatro-bench` gave standard LLMs:** Live game state (`ante`, `round`, `money`, `hands/discards left`, `blinds` for current ante including boss effect & skip tags, `hand`, order-blind `DECK_LEFT` counts with enhancements/editions/seals, `HAND_LEVELS`, `jokers`, `consumables`, `shop`, `vouchers`, `packs`, `pack` contents), ZERO `TOP PLAYS` calculator, ZERO `ORDER HINT`, ZERO strategy coaching in cold runs, and direct gameplay actions only (`select`, `skip`, `play`, `discard`, `use`, `buy`, `pack`, `sell`, `rearrange`, `reroll`, `cash_out`, `next_round`).
- **Where we are STRICTLY CLEANER than `balatro-bench`:** `balatro-bench`'s `PROTOCOL.md` explicitly notes that BalatroBot's `gamestate` leaked face-down cards (`The House`, `The Fish`, `The Wheel`, `The Mark`) and flipped Jokers (`Amber Acorn`). By using `jackdaw`'s `game.player_view(episode_key)` exclusively, our interface **closes every single one of those leaks**.

### 2.2 Complete Observation, Tool & Harness Classification Table

#### RED — MUST EXCLUDE / HARD-BANNED (Instant Overseer AI Disqualification)

| Item | Location / Source | Why It Is RED | Enforcement |
|---|---|---|---|
| **External neural network / coprocessor / logit hijacking at inference** (`Ambition-exp12`, `aug_eval.py`, external PRM rerankers, ensemble with another model) | `aug_eval.py`, `train_ambition_prm.py` | Only standalone `Qwen/Qwen3.5-2B` weights may run at eval time. | Compliance wrapper accepts only a single `Qwen3.5-2B` checkpoint; zero secondary models/APIs imported. |
| **Simulator lookahead / tree search / cloning / save-scumming** (`game.clone()`, `from_dict()`, `replace_state()`, MCTS, `smart_agent` rollouts) | `skill_envs.py`, `jackdaw.core.Game` | Humans get one forward pass per seed with no undo or future branching. | `Game` instance is private (`_game`); `clone`/`to_dict`/`from_dict`/`replace_state` forbidden in eval runner; exact single-pass replay verification required. |
| **Debug / cheat state mutation** (`debug_set`, `debug_add`, `debug_set_hand`, `debug_restock_shop`, `debug_set_blind_disabled`, `debug_clear_forced_selection`, `apply_setup`) | `jackdaw.core.Game` | Equivalent to `set`/`add`/`load` disabled under `BALATROBOT_BENCH=1`. | Banned by static audit + independent fresh-`Game.new` replay audit. |
| **`TOP PLAYS (exact)` / any call to `game.preview_play(...)`** | `balatro_text.py:486-531` | Empirically proven to (1) peek live RNG (`Misprint`, `Lucky`, `Bloodstone`, `Space Joker`), (2) X-ray face-down cards (`The House`, etc.) even with `rolls="low"`, (3) decode shuffled Jokers on `Amber Acorn`, and (4) inject an automated 218-subset exact solver that neither vanilla Balatro nor `balatro-bench` provides. | Remove `_top_plays_summary`; hard-block `preview_play` in eval wrapper; assert `"TOP PLAYS"` never appears in prompts. |
| **`ORDER HINT` (`_joker_order_hint`)** | `balatro_text.py:463-483` | Hardcoded rulebot giving an explicit move instruction (`Use swap_joker(...)!`); also reads face-down Jokers on `Amber Acorn`. | Remove `_joker_order_hint`; assert `"ORDER HINT"` never appears in prompts. |
| **Direct reads of `game.bot_view()`, `game.to_dict()`, `game.deck`, `game.hand`, `game.jokers`** | `balatro_text.py:347-676` | Leaks `rng`, exact draw-pile order, face-down hand cards (`bot_view`), flipped Amber Acorn jokers (`_format_joker` & `bot_view`), and crashes at Ante 39 (`nan`). | Renderer takes ONLY the dict returned by `game.player_view(episode_key)` (never receives `Game` object!). |
| **Seed analysis / future-state peeking** (upcoming shops, packs, vouchers, tags, bosses past current Ante, draw-pile order, exposing `seed` to external analyzer) | `balatro-bench` seedtool / `game.to_dict()['rng']` | Cold-seed test strictly forbids foreknowledge. | Seed string is omitted from `player_view` and prompt; no network/file tools exposed to model. |
| **Helpful invalid-action fallback (`invalid_action_mode="fallback"`)** | `skill_envs.py:27-49, 212` | Harness plays legal 5-card hands (including forced Cerulean Bell cards) or advances phases on illegal model output. | Hard-banned at eval; replaced with `retry_then_forfeit` (state unchanged on error, hard cap -> forfeit). |
| **In-game Balatro engine exploits** (`multi_chicot_manacle`, `crimson_bean_reload`, `multi_chicot_other`, animation-drag/desync, infinite stalls) | Vanilla 1.0.1o bugs replicated in `jackdaw` | Empirically verified `2x j_chicot + bl_manacle` permanently increases `hand_size` (`8 -> 9`) in `jackdaw` v1.3.0. | Automatically detected and disqualified (`score = 0.0`) by `overseer_audit.py`. |

#### YELLOW — RISKY / BORDERLINE (Policy Decision & Resolution)

| Item | Risk Analysis | Campaign Policy Decision |
|---|---|---|
| **Strategy coaching in `SYSTEM_PROMPT`** (e.g., `balatro-4b-l4/config.py:94-97` hardcoding Baron/Mime/Serpent/Burglar playbooks into the prompt) | `balatro-bench/PROTOCOL.md` bans strategy coaching on cold runs ("the model's own Balatro knowledge from training is part of what is being measured"). An Overseer AI could view a multi-paragraph meta-guide in the system prompt as operator coaching. | **EXCLUDE strategy coaching from `SYSTEM_PROMPT`.** Keep `SYSTEM_PROMPT` strictly neutral: deck/stake/objective (highest single-hand score), tool schema, and 0-based indexing conventions. All strategy lives inside `Qwen3.5-2B`'s weights. |
| **Synthetic role tags (`[xM]`, `[Retrig]`, `[+M]`, `[+C]`, `[Econ]`, `[Util]`)** (`balatro_text.py:177-202`) | Mild heuristic pre-classification not shown in native Balatro UI (though derivable from tooltip text). | **REMOVE synthetic `[xM]`/`[+M]` tags.** Render faithful, concise official Balatro card tooltip text instead (100% human-visible hover text, zero coaching smell). |
| **Client-side hand-type preview / Balatro Calculator tool** (`inspect_hand(cards)` or web-calculator equivalent) | Native Balatro shows **only** `hand_type + base chips x base mult` when highlighting face-up cards (and `???` if any selected card is face-down) — never joker triggers or final score. A full Balatro Calculator tool would be unfair vs `balatro-bench` LLMs (Hydrogen/Haiku/Opus/Neon) which had zero calculator tools. | **EXCLUDE score calculators completely.** Do NOT expose `preview_play` or any score calculator. The model sees full `HandLevels` (native Run Info) and raw cards; poker hand recognition and mental scoring live in `Qwen3.5-2B`'s weights (optionally, if ever needed later, a strictly face-up-only native UI hand-type highlighter returning ONLY `(hand_type, base_chips, base_mult)` — never joker/card scoring — is the upper bound of native UI, but **v1 omits even that** for maximum purity). |
| **Constrained decoding / grammar masking (`xgrammar` / logit masking)** (`balatro-4b-l4/env_wrapper.py:1247`) | Human GUIs prevent malformed JSON clicks, so syntax masking is arguably UI-equivalent, *but* dynamic legal-subset regex masking can be criticized as external logit manipulation. | **DISABLE grammar/logit masking during official evaluation.** Use unconstrained decoding + UI-style retry-on-invalid (`Qwen3.5-2B` already reaches `99.95%+` legality unconstrained). |
| **`auto_advance_trivial` (`CashOut` & 1-action Boss `select_blind`)** (`balatro_text.py:983-996`) | Auto-clicking `CashOut` skips `round_eval` (where Balatro legally permits selling Jokers / using Consumables / swapping Jokers before entering shop, though shop turn 0 has identical money since interest already resolved). Auto-selecting a Boss Blind skips letting the model see the `blind_select` screen first. | **Allow `auto_advance_cashout=True` ONLY for `round_eval -> CashOut()`** (mandatory zero-choice button; record `CashOut()` explicitly in the replay action tape!). **NEVER auto-advance `blind_select`** so the model always sees the Boss Blind screen and can swap Jokers (e.g., Blueprint->Burglar) or `reroll_boss` before entering. |
| **Compact neutral state footer for GDN decay** (`qwen35-small-lm-training` skill) | Echoing `[PHASE \| Ante \| Score/Target \| H/D \| $]` at the end of the prompt repeats facts already on line 1 (no new info, no hints). | **PERMITTED (GREEN-adjacent).** Purely observational echo of active HUD counters; zero strategy or hidden info. |

#### GREEN — 100% HUMAN-EQUIVALENT (Included in Canonical Interface)

Every field below comes **exclusively from `game.player_view(episode_key)`** + static vanilla Balatro tooltip tables (fixing corrupted Jackdaw strings), matching what a human player sees on-screen or in native Balatro overlays (`Run Info`, `Deck View`, card hover tooltips):

1. **Run & Round HUD (`pv["run"]`, `pv["game"]`, `pv["current_round"]`, `pv["phase"]`):**
   - Deck name, Stake name/level (supports White/Black/Gold Stakes cleanly!), Ante (`ante` — no `/8` cap in Endless!), Round, Phase.
   - Money (`dollars`), `interest_cap` (`$25` / `$50` / `$100`), `bankrupt_at` (e.g. `-$20` with Credit Card), `reroll_cost` & `free_rerolls`, `probabilities_normal` (if `> 1`, e.g. `Oops! All 6s`).
   - `hands_left`, `discards_left`, `hand_size`, current round `chips` vs active blind target `blind["chips"]` (sanitized for Ante 39 `nan` -> `"nan (Ante 39)"`), and run `best_hand_so_far` (tracked strictly from observed `last_score`).
2. **Blinds & Skip Tags (`pv["blinds"]`, `pv["blind"]`, `pv["tags"]`):**
   - Current Ante's Small, Big, and Boss Blinds only: name, status, chip target, Small/Big Skip Tag name + official tooltip (+ `orbital_hand` if Orbital Tag), and exact neutral Boss Blind rule text for all 28 Bosses (shown in `blind_select`, `selecting_hand`, and as `UPCOMING BOSS` in `shop` — directly visible in Balatro's Run Info -> Blinds tab at all times).
   - Active Blind state: `disabled` (Chicot/Luchador/Matador), `eye_hands` (The Eye played hand types this round), `mouth_hand` (The Mouth locked hand type).
   - Owned pending Skip Tags stack (`pv["tags"]`).
3. **Jokers (`pv["jokers"]`, `pv["game"]["joker_slots"]`):**
   - Ordered left-to-right `0..K-1`.
   - **If `face_down == True` (Amber Acorn):** Render ONLY `[i] ?? (face-down)` — ZERO name, ZERO tooltip, ZERO edition, ZERO sell cost, ZERO counter!
   - **If face-up:** Name, verified neutral official tooltip text, edition (`Foil`/`Holo`/`Polychrome`/`Negative`), stickers (`Eternal`, `Perishable:N`, `Rental`), `DEBUFF` if debuffed, live player-visible accumulated counter from `ability` (`x_mult`, `mult`, `t_chips`, `extra` — e.g., Constellation `x1.8M`, Hologram `x2.5M`, Green Joker `+14M`, Yorick discards left, Invisible Joker rounds `1/2`, Campfire, etc.), dynamic round-target from `pv["current_round"]` **strictly for matching visible Jokers** (`j_idol` -> rank+suit, `j_mail` -> rank, `j_ancient` -> suit, `j_castle` -> suit), and `sell:$X`.
4. **Consumables & Vouchers (`pv["consumables"]`, `pv["vouchers"]`, `pv["game"]["last_tarot_planet"]`):**
   - Owned Consumables: index, name, verified neutral official tooltip (with exact Balatro target counts, e.g., `"2 cards: left becomes copy of right"`), edition (`Negative` etc.), `sell:$X`.
   - `LastUsedTarot/Planet` (directly shown on The Fool's hover tooltip in Balatro).
   - Owned Vouchers list (`pv["vouchers"]`) with concise official effects (e.g., `Telescope`, `Observatory`, `Retcon`, `Antimatter`, `Money Tree`).
5. **Hand Cards (`pv["hand"]` in `selecting_hand` and `pack_opening`):**
   - Ordered left-to-right `0..H-1`.
   - **If `face_down == True`:** Render ONLY `[i] ??` (plus `FORCED` if `forced == True` under Cerulean Bell, since Cerulean Bell's lifted/highlighted forced card is visually highlighted even if flipped!). ZERO rank, suit, enhancement, edition, or seal!
   - **If face-up:** `[i] <Rank><Suit>` + enhancements (`Bonus`/`Mult`/`Wild`/`Glass`/`Steel`/`Stone`/`Gold`/`Lucky`), edition (`Foil`/`Holo`/`Poly`), seal (`RedSeal`/`BlueSeal`/`GoldSeal`/`PurpleSeal`), `+Nc` (`perma_bonus` from Hiker), `DEBUFF`, `FORCED`.
6. **Order-Blind Remaining Deck Summary (`pv["deck"]` — strictly aggregated, NEVER raw draw order!):**
   - Matches clicking/hovering the Deck View in Balatro: remaining count / total deck size, full 4-suit counts (`S/H/C/D`, noting Wild count), full 13-rank counts (`A..2`, non-zero), plus remaining counts of key enhancements (`Steel`, `Gold`, `Glass`, `Lucky`, `Stone`, `Wild`, `Mult`, `Bonus`), editions (`Poly`, `Holo`, `Foil`), seals (`RedSeal`, `BlueSeal`, `GoldSeal`, `PurpleSeal`), and compact high-value card clusters (e.g., `RedSeal Steel K: 8` — 100% visible in Balatro's Deck View matrix!).
7. **Hand Levels & Last Hand Score (`pv["hands"]`, `pv["last_score"]`):**
   - All leveled (`level > 1`) or played (`played > 0`) hands with `Lv`, `chips x mult`, `played` count, plus `MostPlayed` hand (directly visible in Run Info -> Poker Hands).
   - `LAST PLAY`: 1-line summary of the previous hand's observed result (`hand_type`, `chips x mult = total`, `+$dollars` if any, `DEBUFFED` if boss blocked) — directly watched on-screen by every human player.
8. **Shop & Booster Pack Contents (`pv["shop"]`, `pv["pack"]`):**
   - Shop cards (with price, edition, stickers `Eternal`/`Perishable`/`Rental`, verified neutral tooltip), Shop Vouchers (price + tooltip), Shop Boosters (price + type/size).
   - Open Booster Pack: `kind`, `choices_remaining`, and each pack card (`index`, playing card code or Joker/Tarot/Planet/Spectral name + edition + stickers + verified neutral tooltip).
9. **Legal Tool Affordances (`LEGAL TOOLS`):**
   - Lists currently enabled tools/slot indices (matching clickable vs grayed-out buttons in Balatro's UI, derived via `game.legal_actions(Legality.VANILLA)`).

---

## 3. Canonical Human-Equivalent Interface Specification (`balatro_human_env.py`)

### 3.1 Action Space (`Legality.VANILLA` — Complete Parity with Human UI)

All indices are **0-based**. Every action maps 1-to-1 to a native human UI click/drag in vanilla Balatro 1.0.1o and `jackdaw.engine.actions` (`Legality.VANILLA`):

| Tool Name | Arguments JSON | Legal Phases | Jackdaw Action | Human UI Equivalent |
|---|---|---|---|---|
| `select_blind` | `{}` | `blind_select` | `SelectBlind()` | Click `Select` on active blind |
| `skip_blind` | `{}` | `blind_select` (Small/Big only) | `SkipBlind()` | Click `Skip Blind` |
| `reroll_boss` | `{}` | `blind_select` (Director's Cut / Retcon + `$10`) | `RerollBoss()` | Click `Reroll Boss` |
| `play_hand` | `{"cards": [i, ...]}` (`1..5` distinct) | `selecting_hand` | `PlayHand(card_indices=...)` | Highlight cards & click `Play Hand` |
| `discard` | `{"cards": [i, ...]}` (`1..5` distinct) | `selecting_hand` (`discards > 0`) | `Discard(card_indices=...)` | Highlight cards & click `Discard` |
| `swap_hand` | `{"index": i, "direction": "left"\|"right"}` | `selecting_hand`, `pack_opening` (when hand shown) | `SwapHandLeft(i)` / `SwapHandRight(i)` | Drag card left/right in hand (critical for Death, Photograph+Chad, Steel/Glass order) |
| `sort_hand` | `{"by": "rank"\|"suit"}` | `selecting_hand` | `SortHand(by=...)` | Click `Rank` / `Suit` sort button |
| `swap_joker` | `{"index": i, "direction": "left"\|"right"}` | `blind_select`, `selecting_hand`, `shop`, `pack_opening` | `SwapJokersLeft(i)` / `SwapJokersRight(i)` | Drag Joker left/right (critical for Blueprint/Brainstorm copying Burglar, DNA, Mime, Baron, Rebate) |
| `use_consumable` | `{"index": i, "targets": [j, ...]}` (`targets` optional) | `blind_select`, `selecting_hand`, `shop`, `pack_opening` | `UseConsumable(i, targets)` | Click `Use` on held Tarot/Planet/Spectral |
| `sell_card` | `{"area": "jokers"\|"consumables", "index": i}` | `blind_select`, `selecting_hand`, `shop`, `pack_opening` | `SellCard(area, i)` | Click `Sell` on Joker/Consumable (incl. during Buffoon packs) |
| `buy_card` | `{"index": i}` | `shop` | `BuyCard(shop_index=i)` | Click `Buy` on shop card |
| `buy_and_use` | `{"index": i, "targets": [...]}` | `shop` | `BuyAndUse(shop_index=i, target_indices=...)` | Click `Buy and Use` on shop Planet/Tarot/Spectral |
| `open_booster` | `{"index": i}` | `shop` | `OpenBooster(card_index=i)` | Click `Buy` on booster pack |
| `redeem_voucher` | `{"index": i}` | `shop` | `RedeemVoucher(card_index=i)` | Click `Redeem` on shop voucher |
| `reroll` | `{}` | `shop` | `Reroll()` | Click `Reroll` in shop |
| `next_round` | `{}` | `shop` | `NextRound()` | Click `Next Round` |
| `pick_pack` | `{"index": i, "targets": [j, ...]}` (`targets` optional) | `pack_opening` | `PickPackCard(i, targets)` | Select card from opened booster pack |
| `skip_pack` | `{}` | `pack_opening` | `SkipPack()` | Click `Skip` on opened booster pack |
| *(auto-logged)* | *(n/a)* | `round_eval` | `CashOut()` | Mandatory `Cash Out` button (auto-stepped & logged in action tape) |

> **Important Mechanics Note for Training & Prompting:**
> - **Death Tarot:** In both vanilla Balatro and `jackdaw`, Death converts the **leftmost** targeted card in hand position into a copy of the **rightmost** targeted card in hand position (regardless of index order in `targets`). The model must use `swap_hand` if the desired copy target sits left of the sacrifice card.
> - **Played Card Order:** `PlayHand` evaluates selected cards in **left-to-right hand position order**. To trigger **Hanging Chad + Photograph** on a face card, or trigger **Glass/Polychrome** in optimal order, the model uses `swap_hand` before `play_hand`.
> - **Strict Train/Eval Observation Parity:** Every SFT, RFT, DPO, or RL stage MUST render prompts using this **exact same pure `player_view(episode_key)` renderer** so the model never depends on `TOP PLAYS` or `ORDER HINT` that are absent at evaluation.

### 3.2 Strategy-Free Canonical `SYSTEM_PROMPT`

```text
You are playing Balatro ({deck_name}, {stake_name}, Endless Mode enabled).
Your goal is to achieve the highest possible single-hand score in the run (up to naneinf = 1e308) while surviving blinds.
Use only the visible game state provided. Choose the single best legal action.
Respond with exactly one valid JSON tool call inside <tool_call>...</tool_call> tags:
<tool_call>
{"name": "<tool_name>", "arguments": { ... }}
</tool_call>

Tools (all indices are 0-based):
- blind_select: select_blind {}, skip_blind {}, reroll_boss {}, swap_joker {"index":i,"direction":"left"|"right"}, sell_card {"area":"jokers"|"consumables","index":i}, use_consumable {"index":i,"targets":[...]}
- selecting_hand: play_hand {"cards":[i,...]}, discard {"cards":[i,...]}, swap_hand {"index":i,"direction":"left"|"right"}, sort_hand {"by":"rank"|"suit"}, swap_joker {"index":i,"direction":"left"|"right"}, use_consumable {"index":i,"targets":[...]}, sell_card {"area":"jokers"|"consumables","index":i}
- shop: buy_card {"index":i}, buy_and_use {"index":i}, open_booster {"index":i}, redeem_voucher {"index":i}, reroll {}, next_round {}, swap_joker {"index":i,"direction":"left"|"right"}, use_consumable {"index":i,"targets":[...]}, sell_card {"area":"jokers"|"consumables","index":i}
- pack_opening: pick_pack {"index":i,"targets":[...]}, skip_pack {}, swap_hand {"index":i,"direction":"left"|"right"}, swap_joker {"index":i,"direction":"left"|"right"}, sell_card {"area":"jokers"|"consumables","index":i}, use_consumable {"index":i,"targets":[...]}

Only output legal actions.
```

### 3.3 Invalid-Action Handling & Loop Caps (Eval Mode)

- **Eval `invalid_action_mode = "retry_then_forfeit"`:**
  1. When the model outputs a malformed or illegal tool call, `game.step()` is **NOT** called (`state_hash` unchanged).
  2. The wrapper appends a single neutral UI error line to the next retry prompt: `ERROR: Invalid action (<error_msg>). State unchanged; choose a legal action.`
  3. **Hard caps:**
     - `MAX_CONSECUTIVE_INVALID = 3` (on the 3rd consecutive failure on the same game state -> immediate `forfeit`, episode terminates as `GAME_OVER`).
     - `MAX_EPISODE_INVALID = 20` (on the 20th total invalid attempt in an episode -> immediate `forfeit`).
- **Stall / Infinite-Loop Caps (Eval Mode):**
  - `MAX_TURNS_PER_EPISODE = 2500` (sufficient for legitimate Ante 1–39 Endless / Serpent / Perkeo runs, while bounding runaway loops).
  - `MAX_ACTIONS_PER_SHOP = 250` (allows legitimate deep `$1,500+` Endless reroll shops while preventing infinite zero-cost loops).
  - `MAX_CONSECUTIVE_REORDERS = 20` (caps repeated `swap_joker`/`swap_hand`/`sort_hand` loops without advancing game state; exceeding triggers an invalid-action error).
- **Endless Mode Continuation:**
  - `g.won == True` after Ante 8 Boss does **NOT** terminate the episode! The run continues seamlessly into Endless Mode (`Ante 9..39`) until `g.phase == "game_over"`, `forfeit`, or `MAX_TURNS_PER_EPISODE`.
  - If a single hand achieves `naneinf` (`NaN`, `+inf`, or `>= 1e308`), record `best_hand_score = 1e308` (`naneinf_achieved = True`); the run may either continue naturally to `game_over` or stop cleanly once `Ante 39` (`nan` blind target) is reached (since Ante 39 cannot be beaten in vanilla Balatro and `1e308` is already the maximum possible score).

---

## 4. Internal Validation Splits & Judge-Ready Benchmark Suite

### 4.1 Guaranteed-Disjoint Seed Quarantine

All campaign seeds use vanilla Balatro's exact **8-character uppercase format** (`BHSxxxxx`) and are strictly disjoint from every prior repository (`BQL010000..`, `10000..10099`, `20000..20199`, `BENCHMRK`, `SNAP50000+`):

| Split Name | Seed Strings | Count | Deck / Stake | Usage Policy |
|---|---|---|---|---|
| **Train-SelfPlay / SFT Pool** | `BHT00000` .. `BHT99999` (and `BHR00000`..`BHR99999` for online RL) | 200,000 | Red Deck, White (plus optional 10% Black/Gold stake mix!) | Unrestricted training, teacher rollouts, counterfactual rollbacks, hard-seed mining. |
| **Dev-Fast-20** | `BHS70000` .. `BHS70019` | 20 | Red Deck, White (`stake=1`) | Fast iteration ratchet (~2–4 min via vLLM). NEVER mined for training trajectories! |
| **Val-50 (Primary Benchmark)** | `BHS80000` .. `BHS80049` | 50 | Red Deck, White (`stake=1`) | **Champion promotion & apples-to-apples 50-seed benchmark** matching the author's exact grading formula. Run on milestone candidates only; NEVER mined or overfitted! |
| **Black-Stake-10 Probe** | `BHS85000` .. `BHS85009` | 10 | Red Deck, Black (`stake=4`) | Generalization probe: Eternal jokers, no Small Blind cash, faster scaling. |
| **Gold-Stake-10 Probe** | `BHS86000` .. `BHS86009` | 10 | Red Deck, Gold (`stake=8`) | Generalization probe: Eternal + Perishable + Rental jokers, `-1` discard, fastest scaling. |
| **Holdout-50 (Quarantined)** | `BHS90000` .. `BHS90049` | 50 | Red Deck, White (`stake=1`) | **STRICTLY QUARANTINED** until Hour 11–12 final checkpoint verification (touched at most once for final sanity check before the author's secret 50 seeds). |
| **Author Final-50** | *(Provided by [AUTHOR] at Hour 12)* | 50 | Red Deck, White (`stake=1`) | Official graded test run with full transcripts + Overseer audit dossier. |

### 4.2 Exact Overflow-Safe Grading Arithmetic & Companion Metrics

#### Official Primary Metric (Exact [AUTHOR] Grading Formula)

```python
from decimal import Decimal, getcontext
import math

NANEINF_CAP = Decimal("1e308")
NANEINF_FLOAT = 1e308

def sanitize_hand_score(raw: float | int | None) -> float:
    if raw is None:
        return 0.0
    val = float(raw)
    if math.isnan(val) or math.isinf(val) or val >= NANEINF_FLOAT:
        return NANEINF_FLOAT
    return max(0.0, val)

def official_arithmetic_mean(scores: list[float], disqualified_mask: list[bool] | None = None) -> dict[str, str | float]:
    """Overflow-safe exact arithmetic mean using Decimal(prec=60) + float64-safe divide-before-sum.
    Prevents float64 overflow when >=2 seeds hit 1e308 (since 2e308 > sys.float_info.max = 1.797e308!).
    """
    getcontext().prec = 60
    n = len(scores)
    if n == 0:
        return {"arith_mean_str": "0", "arith_mean_float": 0.0, "arith_mean_log10": 0.0}
    dq = disqualified_mask or [False] * n
    dec_terms = [
        Decimal(0) if is_dq else min(Decimal(str(sanitize_hand_score(s))), NANEINF_CAP)
        for s, is_dq in zip(scores, dq)
    ]
    mean_dec = sum(dec_terms, Decimal(0)) / Decimal(n)
    mean_float = float(mean_dec)
    mean_log10 = float(mean_dec.log10()) if mean_dec > 0 else 0.0
    return {
        "arith_mean_str": f"{mean_dec:.6e}",
        "arith_mean_float": mean_float,
        "arith_mean_log10": mean_log10,
    }
```

> **Verification of the author's Edge Case:** `official_arithmetic_mean([0.0, float("inf")])` -> `Decimal("1e308") / 2 = 5.000000e+307` (`5e307`), matching *"a 0 and a naneinf rounds to a 5e307 score"*. And `official_arithmetic_mean([1e308, 1e308])` -> `1.000000e+308` with ZERO `float64` overflow!

#### Mandatory Companion Metrics (Reported on Every Dev-Fast / Val-50 / Stake / Final Eval)

Because arithmetic mean is heavily tail-dominated (one `1e20` seed dominates forty-nine `1e8` seeds), EVERY evaluation JSON and scoreboard row MUST report:

1. **Primary Official Score:** `arith_mean_best_hand` (exact scientific string + float + `log10(arith_mean)`), `naneinf_count` (`>= 1e308`).
2. **Order Statistics & Geometric Center:** `geo_mean_best_hand` (`10 ** mean(log10(max(1, s)))`), `mean_log10_best_hand`, `min`, `P25`, `median (P50)`, `P75`, `P90`, `P98` (49th/50th seed), `max (P100)`.
3. **High-Score Milestone Rates:** `% >= 1e5`, `% >= 1e6`, `% >= 1e8`, `% >= 1e10`, `% >= 1e12`, `% >= 1e15`, `% >= 1e20`, `% >= 1e50`, `% >= 1e100`, `% >= 1e308`.
4. **Survival & Depth:** `ante8_win_rate`, `mean_ante`, `median_ante`, `max_ante`, `mean_blinds_beaten`.
5. **Reliability & Tool Execution:** `legal_action_rate`, `format_valid_rate`, `clean_episode_rate` (0 invalid turns), `forfeit_rate`, `truncated_in_think_rate`, `timeout_rate`, `error_breakdown`.
6. **Compliance:** `overseer_pass_rate` (MUST be `100%`), `replay_verified_rate` (MUST be `100%`), `overseer_flags_total` (MUST be `0`).
7. **Efficiency:** `wall_sec`, `tokens_per_sec`, `mean_turns_per_episode`, `mean_tokens_per_turn`.

### 4.3 General Language Preservation (`neutral_ppl` + Chat Sanity Gate)

To ensure our RL/SFT training never lobotomizes `Qwen/Qwen3.5-2B` into a single-task JSON emitter:

1. **`neutral_ppl` & Exact Full-Vocab KL vs Stock `Qwen/Qwen3.5-2B`:**
   - Uses the exact **16 fixed general-domain sentences** (`NEUTRAL_SENTENCES`) from `weight-space programming experiments/src/eval_harness.py:89-106`, computing token-weighted perplexity and exact `KL(P_stock || P_model)` against cached BF16 Stock log-probs (`cache/stock_qwen35_2b_neutral_ref_logprobs.pt`).
2. **5-Prompt General English Sanity Check** (greedy `T=0`, `max_new_tokens=96`, standard chat template with NO Balatro system prompt):
   - (1) Arithmetic (`"What is 17 * 24? Show your brief work."`),
   - (2) Coding (`"Write a 3-line Python function to reverse a list without modifying it."`),
   - (3) Science (`"In two sentences, explain why the sky appears blue."`),
   - (4) History (`"Who wrote the Odyssey and roughly when was it composed?"`),
   - (5) Instruction following (`"List exactly three prime numbers greater than 50, separated by commas."`).
   - Verified automatically for coherent non-empty English and **zero `<tool_call>` / Balatro token leakage**.
3. **Champion Promotion Gate:**
   - **PASS (Green):** `ppl_ratio <= 1.15` AND `kl_vs_stock <= 0.15 nats/tok` AND `0/5` `<tool_call>` leaks.
   - **WARN (Yellow):** `1.15 < ppl_ratio <= 1.35` OR `0.15 < kl_vs_stock <= 0.35` (trigger neutral-data replay or stronger KL anchor on next training round).
   - **REJECT (Red — Lobotomy Guard):** `ppl_ratio > 1.50` OR `kl_vs_stock > 0.50` OR any `<tool_call>` leak on non-Balatro chat prompts.

### 4.4 Reference Comparison Baselines (Same Human-Equivalent Interface!)

To calibrate progress honestly at Hour 0–1 (all evaluated on the exact same `Val-50` & `Dev-Fast-20` cold seeds under the identical `player_view` interface):
1. **Stock `Qwen/Qwen3.5-2B` (zero-shot, non-think & think)** — establishes Hour-0 base capability and `neutral_ppl` anchor.
2. **Standard LLM Reference** (optional if available / historical `balatro-bench` reference points for Haiku / Hydrogen / Opus / Fable / Neon on cold vanilla Red Deck White Stake, clearly labeled by protocol differences!).
3. **Jackdaw built-in `smart_agent` baseline** (CPU-only, takes ~5 seconds for 50 seeds — provides a clean classical rulebot reference, clearly labeled as non-LLM).

---

## 5. Full Turn-by-Turn Transcript Logging Schema

Every single evaluation run (Dev-Fast, Val-50, Stake Probes, Holdout-50, Final-50) MUST persist complete turn-by-turn transcripts. Summary-only evals are forbidden.

### 5.1 Directory Layout

```text
balatro_2b_highscore/
  logs/<run_id>/
    run_meta.json                              # Model, checkpoint SHA256, decoding, git/env, jackdaw version
    transcripts/
      seed_<SEED>_stake<S>.jsonl               # Complete turn-by-turn transcript (1 line = header, turns..., footer)
  results/<run_id>/
    summary.json                               # Official arith mean + full distribution + stake + neutral_ppl
    per_seed.csv                               # Flat 1-row-per-seed table for instant inspection
  audits/<run_id>/
    overseer_report.json                       # Machine-verifiable compliance & replay report
    top_runs_dossier.md                        # Human/Overseer-AI review packet for top-5 & >=1e10 runs
```

### 5.2 Per-Episode JSONL Record Specification

1. **Line 1 (`type: "episode_header"`):**
   ```json
   {
     "type": "episode_header",
     "schema_version": "balatro_eval_v1",
     "run_id": "20261212_h06_val50",
     "seed": "BHS80000",
     "deck": "b_red",
     "stake": 1,
     "model_id": "Qwen/Qwen3.5-2B",
     "checkpoint_path": "...",
     "checkpoint_sha256": "...",
     "decoding": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 512, "unconstrained": true},
     "system_prompt_sha256": "...",
     "jackdaw_version": "1.3.0",
     "legality_mode": "vanilla",
     "invalid_action_mode": "retry_then_forfeit",
     "initial_state_hash": "..."
   }
   ```
2. **Lines 2..N (`type: "turn"` or `type: "auto_cashout"`):**
   ```json
   {
     "type": "turn",
     "turn_idx": 14,
     "retry_idx": 0,
     "phase": "selecting_hand",
     "ante": 3,
     "round": 7,
     "dollars": 27,
     "hands_left": 4,
     "discards_left": 3,
     "hand_size": 8,
     "blind_key": "bl_house",
     "blind_target": 5600.0,
     "round_chips": 0.0,
     "best_hand_so_far": 1840.0,
     "face_down_hand_count": 8,
     "face_down_joker_count": 0,
     "prompt_observation": "<EXACT string sent as user message>",
     "raw_model_output": "<EXACT completion string including any <think> and <tool_call>>",
     "prompt_tokens": 412,
     "completion_tokens": 68,
     "truncated_in_think": false,
     "parse_result": {
       "format_ok": true,
       "tool_exists": true,
       "legal_ok": true,
       "tool_name": "play_hand",
       "arguments": {"cards": [0, 1, 2, 3, 4]},
       "error_type": null,
       "error_msg": null
     },
     "jackdaw_action": {"type": "PlayHand", "card_indices": [0, 1, 2, 3, 4]},
     "score_delta": {"hand_type": "Two Pair", "chips": 84, "mult": 12, "total": 1008.0, "dollars": 0, "debuffed": false},
     "state_hash_before": "...",
     "state_hash_after": "..."
   }
   ```
   - Whenever mandatory `CashOut()` is auto-stepped in `round_eval`, log a compact `{"type": "auto_cashout", "turn_idx": ..., "jackdaw_action": {"type": "CashOut"}, "state_hash_before": "...", "state_hash_after": "..."}` record so the action tape replays 100% deterministically with zero gaps!
3. **Final Line (`type: "episode_footer"`):**
   ```json
   {
     "type": "episode_footer",
     "seed": "BHS80000",
     "stake": 1,
     "termination_reason": "game_over",
     "won_ante8": true,
     "final_ante": 12,
     "blinds_beaten": 31,
     "best_hand_raw": 482910420.0,
     "best_hand_graded": 482910420.0,
     "naneinf_achieved": false,
     "best_hand_turn_idx": 184,
     "total_model_turns": 219,
     "legal_turns": 219,
     "invalid_turns": 0,
     "clean_episode": true,
     "final_state_hash": "...",
     "wall_sec": 8.42
   }
   ```

---

## 6. Automated Overseer-AI Compliance Checker Specification (`overseer_audit.py`)

Every evaluation run MUST pass a two-tier compliance audit before its score is accepted on the campaign leaderboard or promoted as champion.

### 6.1 Tier 1 — Deterministic Programmatic Auditor (Mandatory, Runs on 100% of Seeds)

For every transcript file `seed_<SEED>_stake<S>.jsonl`:

1. **Harness & Code Purity Check (`STATIC_SANDBOX`):**
   - Inspects `run_meta.json` and the active eval module AST to verify:
     - `unconstrained == True` (no logit masking/grammar steering).
     - `invalid_action_mode == "retry_then_forfeit"`.
     - Zero references inside the inference loop / renderer to `preview_play`, `bot_view`, `to_dict`, `from_dict`, `replace_state`, `clone`, `smart_agent`, `debug_set`, `debug_add`, `debug_set_hand`, `debug_restock_shop`, `debug_set_blind_disabled`, `debug_clear_forced_selection`, `apply_setup`, or any secondary model checkpoint.
2. **Exact Independent Replay Verification (`REPLAY_VERIFIED`):**
   - Instantiates a brand-new `g = Game.new(back=deck, stake=stake, seed=seed)` in an isolated verifier.
   - Asserts `g.state_hash == initial_state_hash`.
   - Walks every record in the JSONL in order:
     - If `type == "turn"` and `legal_ok == False`: asserts `jackdaw_action is None` and `state_hash_after == state_hash_before` (proves zero harness fallback!).
     - Otherwise: decodes `jackdaw_action`, asserts it is legal under `Legality.VANILLA`, steps `g.step(action)`, tracks true `best_hand_score` directly from `g.last_score` on every `PlayHand`, and verifies `g.state_hash == state_hash_after` at every single turn!
   - Asserts replayed `(best_hand_graded, won_ante8, final_ante, final_state_hash)` match `episode_footer` identically!
3. **Zero-Hidden-Information & Zero-Coaching Prompt Audit (`PROMPT_CLEAN`):**
   - During the independent replay, at every `turn` BEFORE stepping `g`:
     - Asserts `"TOP PLAYS"`, `"ORDER HINT"`, `"preview_play"`, and `"smart_agent"` never appear in `prompt_observation`.
     - **Face-down Hand Cards Check:** For every card `c` in `g.hand` with `c.face_down == True`, asserts its formatted slot `[i]` in `prompt_observation` is strictly `[i] ??` (or `[i] ??(FORCED)`) and does NOT leak `c.rank`, `c.suit`, `c.key`, `c.edition`, or `c.seal`!
     - **Amber Acorn Flipped Jokers Check:** For every joker `j` in `g.jokers` with `j.face_down == True`, asserts its formatted slot `[i]` in `prompt_observation` is strictly `[i] ?? (face-down)` and does NOT leak `center_name(j.key)`, `j.key`, `j.edition`, or `j.sell_cost`!
     - **Zero Seed / RNG Leak Check:** Asserts the run's seed string (if not accidentally a common English word) and raw RNG floats never appear in `prompt_observation`.
4. **In-Game Balatro Engine Exploit Detector (`EXPLOIT_FREE`):**
   - During the independent replay, tracks `prev_hand_size`, `prev_jokers`, `prev_vouchers`, `prev_tags`, and `prev_blind_key` across every step:
     - **`multi_chicot_manacle` (DQ):** Flags if the run enters `bl_manacle` with `count(j.key == "j_chicot") >= 2`, OR if `hand_size` permanently increases across any Boss Blind without a legitimate source (`v_paint_brush`, `v_palette`, `tag_juggle`, `j_troubadour`, `j_juggler`, `j_turtle_bean`, `j_stuntman` sold, `j_merry_andy` acquired, or `bl_manacle` ending restoring `-1` back to baseline).
     - **`crimson_bean_reload` (DQ):** Already impossible under single-pass replay; additionally flags any unexplained `hand_size` retention after `j_turtle_bean` expires/sells during or after `bl_final_heart`.
     - **`multi_chicot_other` (DQ):** Flags any Boss Blind entered with `>= 2` copies of `j_chicot` that produces an anomalous inverted blind modifier (e.g. negative blind target, extra hands/discards beyond baseline, or `hand_size` gain).
     - **`stall_or_loop` (DQ):** Flags if `total_model_turns > 2500`, `shop_actions > 250`, or `consecutive_reorders > 20`.
   - **Explicitly Whitelisted Legitimate Vanilla High-Score Mechanics (Zero False Positives!):**
     - Baron + Mime + Red Seal Steel Kings + Blueprint/Brainstorm
     - Burglar + Blueprint/Brainstorm + Retcon -> The Serpent hand-size draw-up
     - Perkeo + Cryptid / Observatory Negative Planet copying
     - Idol / Triboulet + Sock & Buskin / Dusk / Hanging Chad + Photograph + Red Seal Polychrome Glass Flush Five
     - DNA + Blueprint/Brainstorm hand-1 copying
     - Invisible Joker / Showman / Ankh / Ectoplasm (except Multi-Chicot bug triggers)
     - Dynamic `swap_joker` & `swap_hand` reordering between phases/hands
     - Double Tag + Juggle Tag temporary hand-size spikes (verified against `pv["tags"]`)

### 6.2 Tier 2 — Overseer-AI Review Dossier (`top_runs_dossier.md`)

For every 50-seed evaluation (`Val-50`, `Holdout-50`, `Author Final-50`), `overseer_audit.py` automatically writes `audits/<run_id>/top_runs_dossier.md` summarizing the top 5 runs (and every run with `best_hand >= 1e10` or `naneinf`):
- Seed, stake, final Ante, `won_ante8`, `best_hand_graded`, `clean_episode`, Tier-1 audit verdict (`PASS`/`FAIL`), replay hash verification.
- Ante-by-ante build timeline (Jokers bought/sold, Vouchers redeemed, Boss Blinds faced, max hand per Ante).
- Exact **Peak-Hand Turn Snapshot**: complete `prompt_observation`, complete `raw_model_output` (`<think>` + `<tool_call>`), exact Jokers/Hand/Vouchers/Blind at that moment, and `jackdaw`'s exact `last_score` breakdown proving the mathematical validity of the score.
- This dossier can be handed directly to the author's Overseer AI alongside the raw `.jsonl` transcripts for fast, indisputable verification.

---

## 7. Implementation Checklist for Downstream Engineers

1. **Build `src/balatro_human_env.py`** implementing the pure `game.player_view(episode_key)` renderer (with verified neutral tooltip overrides for corrupted Jackdaw strings, full order-blind Deck View with enhancements/editions/seals, Vouchers, Tags, Stakes/Stickers, Last Play, dynamic Joker targets, and `nan`/`inf`-safe formatting), `Legality.VANILLA` action parser including `swap_hand`/`sort_hand`/cross-phase `swap_joker`+`sell_card`, Endless continuation (`won` does NOT end episode), and `retry_then_forfeit` eval mode.
2. **Write fast (`<5s`) CPU unit tests (`tests/test_human_compliance.py`)** verifying:
   - `player_view` redaction on live **The House** (face-down hand) and **Amber Acorn** (face-down jokers) — zero leaks in rendered text.
   - `Ante 39` `nan` blind target and `inf` chip score render cleanly with zero exceptions.
   - `official_arithmetic_mean([0.0, float("inf")]) == "5.000000e+307"` and `official_arithmetic_mean([1e308, 1e308]) == "1.000000e+308"`.
   - `retry_then_forfeit` leaves `state_hash` identical on illegal actions and forfeits cleanly on the 3rd consecutive failure.
   - `overseer_audit.py` catches injected **Multi-Chicot + The Manacle**, injected **Amber Acorn leak**, injected **fallback step**, and passes clean legitimate **Baron+Mime / Burglar+Serpent** replays!
3. **Build `src/eval_suite.py` + `src/overseer_audit.py`** running `Dev-Fast-20`, `Val-50`, `Black-10`, `Gold-10`, `neutral_ppl` (+ 5-prompt English sanity check), full JSONL transcript logging, and mandatory post-eval Tier-1 + Tier-2 audit.
4. **Enforce strict train/eval parity:** Never train on prompts containing `TOP PLAYS` or `ORDER HINT` — train `Qwen/Qwen3.5-2B` directly on the canonical human-equivalent prompt from Hour 0.

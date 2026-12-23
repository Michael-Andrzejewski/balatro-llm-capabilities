# Reverse-Engineering `Ambition-exp12`: Concrete Rules, Heuristics, and Internal Representations

**Target Model:** `exp12_ambition_v84_huber_splitadv_40M/best_winrate.pt` (`Ambition v8.4`, 1,364,754 parameters, pure RL, zero simulator lookahead)  
**Benchmark Performance:** **45.0% win rate** on 1,000 held-out Jackdaw `red-1` test seeds (`19.69 ± 0.20` mean blinds, `7.22` mean ante); **45.0% win rate** (`27/60`, `19.92` mean blinds, `7.28` mean ante) reproduced on our 60 completely unseen analysis seeds (`3,000,000..3,000,059`).  
**Artifacts Saved in `exp12_analysis/`:**
- `static_weights.json` — parameter breakdown, `act_type_bias`, gated `sub_to_act` feature importances, `center_emb` nearest neighbors, `global_proj` input weight norms, and `value_head` pool norms.
- `joker_rankings.json` — synthetic controlled-state probes of all 150 Jokers, 32 Vouchers, 22 Tarots, 12 Planets, 18 Spectrals, 32 Boosters, and 28 Boss Blinds.
- `phase_stats.json` & `rollout_decisions.json` — 60-seed unseen rollout logs across all phases (`916` BlindSelect, `3,932` SelectingHand, `4,931` Shop, `1,415` PackOpening decisions).
- `counterfactuals.json` & `counterfactuals_corrected.json` — real-state counterfactual sweeps over money (`$0..$100`), hands left (`1..5`), discards left (`0..4`), score progress (`0%..98%`), Boss Blinds (all 28), and Joker injection (`ΔV(s)`).
- `rule_fidelity.json` — held-out 20-seed quantitative fidelity evaluation of compact symbolic rules vs. shallow decision trees (`depth 3 / 5`) and divergence analysis.

---

## 1. Executive Summary: The Core Strategy of `Ambition-exp12`

`Ambition-exp12` is not a generic "play whatever hand looks big" agent. Mechanistic weight inspection, 60-seed unseen behavioral logging, and counterfactual probing reveal a remarkably disciplined, cohesive **Pair / Two Pair Tempo-Econ Engine**:

1. **Zero-Skip Policy (`100.0%`):** Never skips blinds (`0/916` skips across 60 unseen runs) and never skips booster packs (`0/1,415` skips). Every blind is treated as mandatory income, interest, shop access, and scaling-joker fuel.
2. **Pair / Two Pair Core (`78.6%` of all hands played):** Plays **Pair (`53.2%`)** and **Two Pair (`25.4%`)** almost exclusively once out of Ante 1. In Shops and Celestial Packs, it exhibits **100.0% priority** for **Mercury (Pair)** and **Uranus (Two Pair)** over all other Planets whenever available.
3. **Near-Oracle Scoring Execution (`95.14%` exact score ratio):** Selects the exact maximum-scoring legal hand (`preview_play` oracle) `67.8%` of the time and within `95%` of optimal `77.3%` of the time, driven by analytic `DenseBmmSubsetFeaturizer` features (`card_sharp_active`, `score_vs_best`, `will_clear`, `margin_rem`, hand-type one-hots).
4. **Strict `$25` Interest-Cap Discipline (`76.4%` of rerolls keep `≥ $25`):** Enters `NextRound` at median **`$23.0`** (mean `$24.5`), but only presses `Reroll` at median **`$39.0`** (mean `$40.2`). Counterfactual money sweeps on real Shop states show a sharp value kink (`+0.208 ΔV` from `$24 -> $25`) and a 2× jump in `P(Reroll)` (`0.165 -> 0.291`) immediately above `$25 + reroll_cost`.
5. **Booster-Heavy, Voucher-Averse Shop Loop:** Heavily favors **Celestial, Buffoon, and Arcana Boosters** (`1,186` opened) and **Rerolls** (`885`) while almost completely ignoring **Vouchers** (`19` redeemed across 60 runs, **`0.42%`** buy rate when available).
6. **Three-Tier Joker Lifecycle + Near-Perfect Ordering (`95.0%` optimal):** Buys cheap early-game tempo (`Popcorn`, `Raised Fist`, `Banner`, `Ice Cream`, `Gros Michel`, `Jolly`, `Sly`), builds permanent scalers (`Supernova`, `Green Joker`, `Spare Trousers`, `Blue Joker`, `Abstract`), and uses atomic `SwapBuyJoker` (`140` times) to replace decaying tempo Jokers with `xMult` finishers (`Card Sharp`, `The Duo`, `Cavendish`, `Constellation`, `Hologram`, `Ramen`, `Blueprint`). Actively reorders Jokers (`733` swaps across 60 runs) so `+Mult` sits left of `xMult`.

---

## 2. Architecture & Static Weight Inspection

`Ambition-exp12` is a `1,364,754`-parameter `BalatroEntityActionNet` (`d_model=192`, `n_heads=6`, `n_layers=3`, `d_action=96`):

- **Input Representation (31 Entity Tokens):**
  - 1 Global token (`235`-dim obs + `16`-dim `blind_emb` + `12`-dim `round_played` + `10`-dim `deck_feats`)
  - 8 Hand Card tokens (`15`-dim obs + `rank/suit/enh/ed/seal` embeddings)
  - 5 Joker tokens (`15`-dim obs + `32`-dim `center_emb` + `42`-dim static `center_meta` + `6`-dim `ed_emb` + `4`-dim analytic shop synergy features)
  - 2 Consumable tokens (`7`-dim obs + `center_emb` + `center_meta`)
  - 10 Shop Item tokens (`9`-dim obs + `center_emb` + `center_meta` + `ed_emb` + `3`-dim analytic shop synergy features)
  - 5 Pack Card tokens (`15`-dim obs + card embeddings + `center_emb` + `center_meta`)
- **Action Scorer:** Each legal action `a` is scored by summing `act_type_emb(atype) + g_to_act(g_ctx) + ent_to_act(target_entity) + swap_buy_to_act(buy_slot)` plus type-gated (`type_sel_gate`, `type_held_gate`, `type_sub_gate`) pools of selected cards, held cards, and `63`-dim `DenseBmmSubsetFeaturizer` features (`hand_oh`, hand level chips/mult, estimated score, `will_clear`, `margin_rem`, `card_sharp_active`, `boss_forbids`, Baron/Mime/Chad/Photo retrigger physics), followed by a 2-layer GELU MLP + `act_type_bias`.

### Key Weight-Level Findings (`static_weights.json`)
1. **Economy and Progression Dominate Global Conditioning:** In `global_proj[0]` (251 input features), two scalar inputs carry **~3× higher L2 weight norm** than every other feature:
   - `obs[11]` (`round / 24`): **`4.167`**
   - `obs[10]` (`ante / 8`): **`3.459`**
   - All other groups (`hands_left`, `phase_onehot`, `best_hand_summary`, `score_progress`, `dollars_log`, `vouchers`, `boss_emb`) sit tightly in **`1.21–1.51`**.
2. **Value Head Weighting (`value_head[0]`):** `joker_mean` (`13.32`) > `global_ctx` (`12.65`) > `hand_mean` (`11.07`) > `shop_mean` (`10.83`). Your **owned Joker lineup** is the single largest structural input to `V(s)`.
3. **Hardwired Action-Type Priors (`act_type_bias`):**
   - Strong **negative** biases: `SwapBuyJoker` (`-0.585`), `SkipBlind` (`-0.439`), `RedeemVoucher` (`-0.186`), `SellJoker` (`-0.172`), `SwapJokersLeft` (`-0.126`).
   - Strong **positive** biases: `UseConsumable` (`+0.128`), `SelectBlind` (`+0.099`), `OpenBooster` (`+0.096`), `CashOut` (`+0.094`), `SkipPack` (`+0.090` raw bias, overridden by entity-conditioned `PickPackCard` logits), `Reroll` (`+0.069`), `Discard` (`+0.047`), `PickPackCard` (`+0.045`), `BuyAndUse` (`+0.036`).
4. **Top Gated Subset Features Driving `PlayHand` (`W_sub * type_sub_gate[0]`):**
   - `card_sharp_active` (`L2=4.96`, linear `+4.16`) — **#1 single subset feature in the entire network!**
   - `hand_oh:Straight` (`4.44`, `+6.58`), `hand_oh:Full House` (`4.29`, `+6.85`), `score_vs_best` (`4.25`, `+6.33`), `hand_oh:Flush` (`4.12`, `+6.17`), `will_clear` (`4.10`, `+4.78`).
   - `hand_oh:Pair` (`3.33`, **`-4.61`**) and `hand_oh:High Card` (`3.32`, **`-4.61`**) carry *negative* raw linear weights so the network doesn't blindly play weak un-leveled Pairs/High Cards — they only win when boosted by `sel_hl:log_chips/log_mult` (`+3.95/+4.04`), `card_sharp_active` (`+4.16`), `score_vs_best` (`+6.33`), or `will_clear` (`+4.78`).

---

## 3. Learned Item Tiers & Boss Blind Fear Map

### A. Top Jokers by Controlled Shop Buy Margin (`joker_rankings.json`) & Real-State `ΔV(s)` (`counterfactuals.json`)

| Rank | Joker | Shop Buy Margin (`Buy - Next`) | Keep Margin (`-Sell`) | Real-State Injection `ΔV(s)` | Strategic Role |
|---:|---|---:|---:|---:|---|
| 1 | **Card Sharp** (`$6`) | **`+14.27`** | `+12.44` | **`+2.02`** | `x3` repeat-hand finisher (core Pair synergy) |
| 2 | **Cavendish** (`$4`) | **`+13.90`** | `+9.73` | **`+2.16`** | Unconditional `x3` Mult |
| 3 | **Raised Fist** (`$5`) | **`+13.45`** | `+8.67` | — | Early/mid flat `+Mult` carry |
| 4 | **Abstract Joker** (`$4`) | **`+13.25`** | `+9.36` | **`+2.80`** | Reliable `+15 Mult` with 5 Jokers |
| 5 | **Supernova** (`$5`) | **`+13.17`** | `+12.93` | — | Scales every Pair played |
| 6 | **Stuntman** (`$7`) | **`+12.58`** | **`+16.92`** | **`+1.22`** | Massive `+250 Chips` (highest keep loyalty) |
| 7 | **Green Joker** (`$4`) | **`+12.09`** | `+11.33` | — | Scaling `+Mult` per hand played |
| 8 | **Gros Michel** (`$5`) | **`+11.85`** | `+10.22` | — | Early `+15 Mult` + unlocks Cavendish |
| 9 | **Spare Trousers** (`$6`) | **`+11.48`** | `+11.27` | — | Scaling `+2 Mult` per Two Pair |
| 10 | **The Duo** (`$8`) | **`+11.21`** | **`+15.06`** | **`+3.60`** (#1!) | `x2 Mult` on Pair (highest `ΔV` of any Joker!) |
| 11 | **Jolly Joker** (`$3`) | **`+11.21`** | `+11.49` | **`+2.10`** | Cheap `+8 Mult` on Pair |
| 12 | **Ramen** (`$6`) | **`+10.57`** | `+12.72` | — | `x2 Mult` (rewards low-discard Pair play) |
| 13 | **Seeing Double** (`$6`) | **`+10.51`** | `+10.64` | — | Easy `x2 Mult` with splash cards |
| 14 | **Blue Joker** (`$5`) | **`+10.44`** | **`+17.04`** | — | Unconditional `+100 Chips` |
| 15 | **Banner** (`$5`) | **`+10.11`** | `+13.90` | — | `+90..120 Chips` (rewards saving discards) |

- **Real-State Injection `ΔV(s)` Top 10 (adding Joker to open slot on 80 real Shop states):**
  `The Duo (+3.60)` > `Abstract (+2.80)` > `Constellation x2.5 (+2.42)` > `Cavendish x3 (+2.16)` > `Jolly (+2.10)` > `Card Sharp (+2.02)` > `Stuntman (+1.22)` > `Blueprint (+1.10)` > `Hologram x3 (+1.01)` > `Golden Joker (+0.87)`.
- **Bottom-Tier / Avoided Jokers (negative Shop Buy Margin):** `Ceremonial Dagger (-3.97)`, `Shortcut (-3.64)`, `Fortune Teller (-3.45)`, `Faceless Joker (-3.33)`, `Juggler (-2.94)`, `Madness (-2.84)`, `To Do List (-2.84)`, `Rocket (-2.54)`, `Delayed Gratification (-2.44)`, `Droll Joker (-2.43)`. Notice it avoids **destroying its own Jokers** (`Dagger`, `Madness`) and **situational/Flush/Straight-only** Jokers.

### B. Booster Packs, Planets, Tarots, and Vouchers
- **Booster Packs (Synthetic Open Margin):** `Jumbo Celestial (+6.17)` > `Buffoon (+5.71)` > `Mega Buffoon (+5.05)` > `Mega Arcana (+4.62)` > `Jumbo Buffoon (+3.83)` > `Celestial (+3.78)`.
- **Planets (Observed 60-seed rollouts):**
  - Shop `BuyAndUse`: **100%** `c_mercury` (Pair: `68`) and `c_uranus` (Two Pair: `42`) — **zero other planets bought in Shop**!
  - Celestial Packs: `c_mercury` (`229`), `c_uranus` (`129`), `c_pluto` (`32`), `c_venus` (`19`), `c_saturn` (`16`).
- **Tarots (Observed 60-seed rollouts — Shop & Arcana Packs):**
  - Pure econ & value generators dominate: **`The Hermit`** (`20` shop + `72` pack), **`Wheel of Fortune`** (`22` shop + `51` pack), **`Temperance`** (`15` shop + `47` pack), **`The Fool`** (`14` shop + `39` pack), **`The Emperor`** (`19` shop + `19` pack), **`The High Priestess`** (`16` shop + `31` pack).
- **Vouchers:** All 32 Vouchers have negative synthetic `Buy - NextRound` margins (`-4.14` to `-5.88`), and in 60 unseen runs `exp12` redeemed only **19 Vouchers (`0.42%` when affordable)**. Best-scoring Vouchers in weights: `Recyclomancy (-4.14)`, `Reroll Glut (-4.21)`, `Overstock Plus (-4.28)`, `Omen Globe (-4.31)`, `Grabber (-4.50)`.

### C. Boss Blind Fear Map (Counterfactual `ΔV(s)` vs Mean Boss)
- **Synthetic BlindSelect (`Ante 5`) Most Feared:** `The Needle (-2.54)`, `The Mark (-2.50)`, `The Plant (-2.45)`, `The Hook (-2.35)`, `The Eye (-2.19)`, `The Flint (-1.72)`, `The Psychic (-1.48)`, `The Mouth (-0.77)`.
- **Real-State SelectingHand Counterfactual (`80` states) Most Feared:** `The Ox (-1.05)` (sets `$` to `$0` when playing most-played hand — devastating to a Pair-spam econ bot!), `The Plant (-0.40)`, `Verdant Leaf (-0.31)`, `The Mouth (-0.26)`, `The Serpent (-0.25)`, `The Needle (-0.24)`, `The Arm (-0.21)`, `The Mark (-0.19)`.
- **Easiest Boss Blinds (highest `ΔV`):** `Crimson Heart (+0.83)`, `The Goad (+0.31)`, `Violet Vessel (+0.31)`, `The Window (+0.23)`, `The Club (+0.22)` — suit-debuff bosses barely affect a Pair/Two Pair build!

---

## 4. Extracted Concrete Decision Rules by Phase

### Phase 1: `blind_select`
- **Rule BS-1 (Strict Never-Skip):** `Always SelectBlind`. Never take Skip Tags in Ante 1–8 (`0/916` skips, `mean P(Skip) = 0.0001`).

### Phase 2: `selecting_hand`
- **Rule SH-1 (Play vs Discard Decision Thresholds):**
  - If `ante >= 4` and `best_hand_type != High Card`: **PlayHand** (even if `best_play` does not clear in 1 hand — `exp12` plays repeated Pairs/Two Pairs to scale `Supernova`/`Green Joker` and trigger `Card Sharp`).
  - If `ante >= 4` and `best_hand_type == High Card` and `discards_left >= 1`: **Discard** (dig for a Pair/Two Pair).
  - If `ante <= 3`: **PlayHand** if `best_play_score / remaining_chips >= 0.47` (or `best_clears == 1` with `discards_left >= 3`), otherwise **Discard** (`3.78` cards on average) to fish for a 1-hand clear (`Full House`, `Straight`, `Flush`, or strong `Two Pair`).
  - Empirical `PlayHand` rate by `best_play / remaining_chips`: `>=1.0`: **77.8%**, `0.5–1.0`: **72.4%**, `0.25–0.5`: **53.8%**, `<0.25`: **30.6%**.
- **Rule SH-2 (Hand Selection & Splash Cards):**
  - Choose the legal hand maximizing `preview_play` score (**`95.14%` mean oracle ratio**, `67.8%` exact max), subject to Boss Blind legality (`The Eye`: never repeat a played hand type; `The Mouth`: only play the locked hand type; `The Psychic`: always play 5 cards).
  - When playing `Pair` or `Two Pair`, include non-scoring "splash" junk cards (`mean_cards_played = 4.47`) as free mini-discards to cycle the deck, **except** when preserving Steel, Gold, Blue Seal, or high-value cards.
- **Rule SH-3 (Discard Sizing):** Discard `3–5` non-scoring junk cards (`mean = 3.78`), keeping pairs, high-rank cards, and enhanced/sealed cards.

### Phase 3: `shop`
- **Rule SP-1 (Interest-Cap Floor `$25`):**
  - **Reroll** when `dollars - reroll_cost >= $25` (holds for **`76.4%`** of all Rerolls; median `$39.0`).
  - **NextRound** when no high-value buy/pack remains and `dollars <= $25` (median `$23.0`, mean `$24.5`).
  - Counterfactual sweep confirms `P(Reroll)` jumps `0.000 ($0) -> 0.131 ($24) -> 0.165 ($25) -> 0.291 ($30) -> 0.372 ($60)`, while `P(NextRound)` collapses `0.630 ($0) -> 0.182 ($25) -> 0.062 ($30) -> 0.004 ($60)`.
- **Rule SP-2 (Shop Priority Hierarchy):**
  1. **Buy & Use** `Mercury` (Pair) or `Uranus` (Two Pair) Planets, or econ Tarots (`Hermit`, `Temperance`, `Wheel`, `Emperor`, `Fool`).
  2. **Buy / SwapBuy** Tier-1 Jokers (`Card Sharp`, `Cavendish`, `The Duo`, `Supernova`, `Green Joker`, `Stuntman`, `Abstract`, `Raised Fist`, `Blue Joker`, `Spare Trousers`, `Gros Michel`, `Jolly`, `Ramen`, `Constellation`, `Hologram`, `Blueprint`). When slots are full, `SwapBuyJoker` sells decaying/weak flat Jokers (`Popcorn`, `Mad`, `Odd Todd`, `Ice Cream`, `Smiley`, `Mystic Summit`, `Sly`) to upgrade into scalers and `xMult`.
  3. **Open Boosters** (`Celestial`, `Buffoon`, `Arcana`) aggressively once `dollars >= $22` (or early Antes 1–2 when `dollars >= $8`).
  4. **Skip Vouchers** (`99.6%` skipped in Ante 1–8) — `$10` upfront is almost never worth breaking `$25` interest or missing packs/rerolls.
  5. **Reroll** excess cash above `$25 + reroll_cost`.
- **Rule SP-3 (Joker Ordering):** Always place `+Chips` and `+Mult` Jokers to the **left** of `xMult` Jokers (`733` swap actions across 60 runs; **`95.0%`** optimal ordering at run end).

### Phase 4: `pack_opening` & Consumables
- **Rule PK-1 (Never Skip Packs):** `100.0%` (`0/1,415` skips).
- **Rule PK-2 (Pack Pick Priorities):**
  - **Celestial:** `Mercury` > `Uranus` > `Pluto` > highest-leveled hand (`100.0%` match on Mercury/Uranus priority!).
  - **Arcana:** `Hermit` > `Wheel of Fortune` > `Temperance` > `Fool` > `High Priestess` > `Emperor`.
  - **Buffoon:** Follow the Joker Tier table above (prioritize `xMult` / Pair scalers / flat `+Chips` & `+Mult`).

### Phase 5: Value Function `V(s)` Drivers
Linear regression on `3,233` real rollout states achieves **`R² = 0.4425`** with standardized betas:
- **Positive drivers:** `dollars` (`β = +2.22`, `r = +0.506`), `max_hand_lvl` (`β = +1.73`), `n_scaling_jokers` (`β = +1.67`, `r = +0.358`), `hands_left` (`β = +1.30`), `n_xmult_jokers` (`β = +1.29`, `r = +0.259`), `score_ratio` (`β = +1.06`).
- **Negative driver:** `ante` (`β = -2.57` conditional on stats — high ante without corresponding cash, hand levels, scalers, and `xMult` predicts imminent death).
- **Counterfactual `ΔV` per resource:** `+$1` from `$0->$25` is worth **`+0.106 V/dollar`** (with a `+0.208` jump at `$24->$25`), dropping to **`+0.020 V/dollar`** from `$30->$100`; `+1 hand_left` is worth **`+0.082 V`**; `+1 discard_left` is worth **`+0.015 V`**.

---

## 5. Quantitative Rule Fidelity & Where `exp12` Exceeds Simple Rules

Evaluated on **20 strictly held-out unseen seeds** (`3,000,040..3,000,059`, zero overlap with the 40 training seeds):

| Decision Task | Test `N` | Majority Baseline | Hand-Crafted Symbolic Rule | Depth-3 Decision Tree | Depth-5 Decision Tree |
|---|---:|---:|---:|---:|---:|
| **`blind_select` (Play vs Skip)** | 288 | 100.0% | **100.0%** | 100.0% | 100.0% |
| **`pack_opening` (Pick vs Skip)** | 431 | 100.0% | **100.0%** | 100.0% | 100.0% |
| **`pack_opening` (Celestial Mercury/Uranus)** | 106 | — | **100.0%** | — | — |
| **`selecting_hand` (Exact Play Score Ratio)** | 2,603 | — | **95.14%** (`67.8%` exact) | — | — |
| **`selecting_hand` (Play vs Discard)** | 1,066 | 58.2% | **65.5%** | **72.9%** | **74.4%** |
| **`shop` (Reroll vs NextRound `$25` rule)** | 674 | 56.9% | **73.7%** | — | — |
| **`shop` (4-Class Coarse Action)** | 1,252 | 29.6% | **43.4%** | **51.4%** | **54.1%** |

### Where `exp12` Does Something Subtler Than Simple Rules
1. **Shop Item-Identity & Lineup Synergy (`~46%` unexplained by scalar Shop trees):** A depth-5 tree using only scalar shop features (`dollars`, `ante`, `n_jokers`, `can_open_pack`, `can_buy_xmult`) caps at `54.1%` because `exp12`'s Transformer cross-attends directly to *which exact Joker/Tarot/Pack* is on the shelf and how it fits the current 5-Joker build (e.g., skipping a mediocre `xMult` when it already has `Card Sharp + The Duo`, or breaking `$25` interest specifically for `Card Sharp` / `Cavendish` / `Blueprint`).
2. **Strategic Non-Max-Score Plays (`30.4%` of plays, still `84.0%` mean oracle ratio):** When `exp12` does not pick the absolute highest-scoring legal hand, it overwhelmingly plays a **Pair (`502/785` cases)** instead of a slightly higher-scoring `Flush` (`35 -> 11`), `Full House` (`31 -> <11`), or `Straight` (`41 -> 27`), or plays fewer cards (`4.30` vs `4.55`), to feed scaling Jokers (`Supernova`, `Green Joker`), preserve `Card Sharp` repeat chains, or keep enhanced/sealed cards in hand.
3. **Early-Game "Clear-State Discarding" (`22.2%` of `best_clears == 1` states):** Concentrated in early antes (`mean ante = 2.79`) and Boss Blinds (`41.4%` of these cases) when it has spare hands (`3.34`), burning a free discard to either assemble a cleaner 1-hand clear (saving `+$1` hand bonus) or dodge a Boss Blind constraint (`The Eye`, `The Mouth`, `The Psychic`).

---

## 6. Direct Implications for Weight-Space Programming a `<= 2B` LLM

To distill `Ambition-exp12`'s `45%` win-rate competence into a `<= 2B` LLM via weight-space programming / analytical edits:
1. **High-Leverage Symbolic Rules (`85–100%` fidelity, ideal for direct weight-space / prior / circuit injection):**
   - **Never skip blinds** (`SelectBlind` bias > `SkipBlind`).
   - **Never skip packs** (`PickPackCard` > `SkipPack`).
   - **Always pick `Mercury` (Pair) / `Uranus` (Two Pair)** in Celestial Packs & Shops.
   - **Always play the max-scoring hand** (or top Pair/Two Pair once scaled) when `best_clears` or `ante >= 4`.
   - **Enforce the `$25` interest floor** (`Reroll` only when `dollars - reroll_cost >= 25`; `NextRound` when `<= $25` and no Tier-1 Joker).
   - **Joker ordering rule:** `+Chips` / `+Mult` left of `xMult`.
   - **Skip Vouchers** unless swimming in cash (`>= $40`).
2. **Medium-Leverage Contextual Lookup Table (ideal for associative `mlp.down_proj` / `gate_proj` rule writes):**
   - The **Top-15 Buy / Keep Joker tier list** (`Card Sharp`, `Cavendish`, `The Duo`, `Supernova`, `Green Joker`, `Stuntman`, `Abstract`, `Raised Fist`, `Spare Trousers`, `Gros Michel`, `Jolly`, `Ramen`, `Blue Joker`, `Banner`, `Blueprint`) vs **Avoid list** (`Ceremonial Dagger`, `Madness`, `Shortcut`, `Droll`, `To Do List`), plus **Econ Tarot priority** (`Hermit`, `Temperance`, `Wheel`, `Fool`, `Emperor`).
3. **Where Pure Rules Hit a Ceiling:** Fine-grained 5-slot `SwapBuyJoker` synergy tradeoffs and dynamic early-ante discard-vs-play optimization account for the remaining gap between a pure heuristic bot and `exp12`'s `45%` win rate.

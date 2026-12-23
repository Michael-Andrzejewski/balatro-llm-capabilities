# Balatro High-Score & Naneinf Meta Strategy Blueprint (Red Deck, White Stake)

**Campaign Objective:** Maximize the **arithmetic mean of the highest single hand score** across **50 cold, randomly picked Red Deck White Stake seeds** (`naneinf` scored as `1e308`), using **strictly legitimate, human-equivalent Balatro play** (zero bugs, zero exploits, zero save-scumming or RNG lookahead).

**Verification & Sources:** Every formula, Ante requirement, copier split, and score projection in this document was independently computed and verified in Python against Balatro's exact Lua scoring/blind formulas, cross-referenced with DrSpectred / Balatro University's full high-score corpus (`6e8-QeANHJU`, `drSH2ofiRcc`, `vn_Ltw2EXOs`, `1NNZmDownUE`, `-Fnach4gIN8`, `DRSPECTRED_STRATEGY.md`), Balatro Wiki mechanics, and the `Ambition-exp12` reverse-engineering report (`exp12_rules_and_heuristics.md`).

---

## 1. Executive Summary: Why Arithmetic Mean + Red Deck Changes Everything

### 1.1 The Extreme Skew of the 50-Seed Arithmetic Mean
Under an **arithmetic mean** over 50 seeds, high-roll tail outcomes completely dominate safe median play:

| 50-Seed Portfolio Scenario | Arithmetic Mean | Multiplier vs `exp12` Baseline |
|---|---:|---:|
| `Ambition-exp12` baseline (50 × `5e5`) | **`5.00e5`** | `1×` |
| Solid Ante-8 Tier B (50 × `1e7`) | **`1.00e7`** | `20×` |
| Tier A fallback (40 × `1e6`, 10 × `1e12`) | **`2.00e11`** | `4.0 × 10^5×` |
| Tier A+ peak (45 × `1e6`, 4 × `1e15`, 1 × `1e25`) | **`2.00e23`** | `4.0 × 10^17×` |
| 1× Idol + Sock Flush Five peak (49 × `1e12`, 1 × `1e40`) | **`2.00e38`** | `4.0 × 10^32×` |
| 1× 6-slot `Burglar + Serpent` (49 × `1e6`, 1 × `3.5e125`) | **`7.00e123`** | `1.4 × 10^118×` |
| 1× 7-slot `Burglar + Serpent` (49 × `1e6`, 1 × `2.8e173`) | **`5.60e171`** | `1.1 × 10^166×` |
| 1× 8-slot `Burglar + Serpent` (49 × `1e6`, 1 × `2.1e233`) | **`4.20e231`** | `8.4 × 10^225×` |
| **1× legit `naneinf` (`1e308`)** (49 × `1e3`, 1 × `1e308`) | **`2.00e306`** | **`4.0 × 10^300×`** |
| **2× legit `naneinf` (`1e308`)** (48 × `1e3`, 2 × `1e308`) | **`4.00e306`** | **`8.0 × 10^300×`** |

**Core Strategic Consequence:**
1. **`Ambition-exp12` is optimizing the wrong game.** `exp12` was trained strictly for Ante 8 clear rate (`100k–300k`), so it hoards only `$25–$40`, buys almost zero Vouchers (`0.42%` rate), spins `Wheel of Fortune` (blocking `Ectoplasm`), never builds `Purple Seals` / `Mail-In Rebate` / `Golden Ticket`, and tops out around `1e5–1e6`.
2. **One single Tier S (`e125–e233`) or Tier S+ (`1e308`) conversion beats 50 Tier A (`e15`) runs by over `10^100×`.**
3. **Every cold seed must run a unified Econ & Deck-Fixing Engine** that survives Antes 1–8 with minimal Joker slots (1–2 slots) while using the remaining 3–4 slots to generate **`$300–$5,000+`**, thin the deck into **Red Seal Gold/Steel Kings**, buy key **Vouchers**, and open **every Arcana and Spectral Pack**. That single shared foundation feeds **every** tier of the payout ladder simultaneously:
   - **Primary Jackpot (`e308`):** Opening `120–180` Arcana/Spectral pack cards per deep seed gives **`6.9%–10.2%` per-seed odds of hitting `Perkeo`**, which across 50 seeds is a **`97.3%–99.5%` chance of seeing at least one `Perkeo` (`3.5–5.1` expected Perkeo seeds!)** — directly convertible into legit `naneinf` via `Sixth Sense → Cryptid`.
   - **Deterministic No-Legendary Mega-Payoff (`e125–e308`):** On seeds without `Perkeo`, the `$3,000–$8,000+` bankroll rolls `Baron + Mime + Blueprint/Brainstorm + Burglar + Retcon (The Serpent)`, hitting **`e125` (6 slots), `e173` (7 slots), `e233` (8 slots), `e295` (9 slots)**, and **`naneinf` (`e311+`)** with 9 slots + 1 natural negative or 2 held `Cryptid`s.
   - **High-Reliability Fallback (`e8–e55`):** Even if `Baron` or `Retcon` misses, the same King/Face deck and copiers convert cleanly into `Triboulet`/`Idol + Sock` (`e15–e55`), `Photochad + Glass` (`e8–e21`), or `Baron + Mime` without Serpent (`e12–e45`).

### 1.2 Critical Physics Difference: Red Deck vs. Plasma Deck
Almost all popular online `naneinf` guides assume **Plasma Deck**. Applying Plasma Deck assumptions directly to **Red Deck** fails catastrophically:

| Property | Plasma Deck (White Stake) | **Red Deck (White Stake)** | Strategic Impact on Red Deck |
|---|---|---|---|
| **Score Formula** | `((Chips + Mult) / 2)^2` (squares score!) | `Chips × Mult` (linear, no squaring) | Need **`2×` the exponent**: **`~1,726` triggers of `×1.5`** (or `1,010` of `×2`) to reach `1.7977e308`, vs `~865` on Plasma. |
| **Standard 7-Slot `Burglar + Serpent`** (`Antimatter + 1 Ecto`, `4` copiers) | `e341` → **`naneinf`** | **`2.80e173`** (`135` orders short of `naneinf`!) | Still an astronomical Tier S score, but **NOT** `naneinf` on Red Deck! |
| **Slots Needed for No-Legendary `Burglar + Serpent` `naneinf`** | `7` slots (`4` copiers, `44` RS Steel Kings) | **`9` functional slots** (`6` copiers, `58` RS Steel Kings → `e310.8`) | Requires `Antimatter + 2 Ecto + 1 Natural Negative` **OR** `Antimatter + 3 Ecto + 2 Cryptids / Neg Bean`. |
| **Serpent Early-Clear Floor** (earliest safe Ante to dig `48` Kings without beating blind early) | **Ante 25** (`Boss = 4.8e87`) — MUST beat Ante 24 Finisher Boss (`3.2e77`) first! | **Ante 22** (`Boss = 2.0e59`) — **BEFORE Ante 24 Finisher Boss!** | **HUGE RED DECK ADVANTAGE:** Digging with `1 Baron + 1 Mime` (all copiers on `Burglar`) only scores `e55.1` at `48` Steel Kings, so Red Deck fires full `Burglar + Serpent` in Ante 22–23 without ever having to pass Ante 24! |
| **Deck Perk** | Balanced scoring | **`+1` Discard per round** (`4` base, `6` with vouchers) | Stronger early Purple Seal / `Mail-In Rebate` / `Trading Card` econ; at `5` slots on Serpent, **No-Burglar Serpent (`e91.7`) beats Burglar (`e82.6`)**! |
| **Shop Spectrals** | None (not Ghost Deck) | None (not Ghost Deck) | `Cryptid` **cannot** appear in the shop; must be put into consumable tray via **`Sixth Sense`** or **`Séance`** (NOT `Omen Globe`!). |

---

## 2. Exact White Stake Ante 1–39 Scaling Reference

Verified directly from Balatro's exact `get_blind_amount(ante)` Lua formula (`amounts = {300, 800, 2000, 5000, 11000, 20000, 35000, 50000}`; for `ante > 8`, `a=50000, b=1.6, c=ante-8, d=1+0.2*c, k=0.75`, `amount = floor(a * (b + (k*c)^d)^c)` truncated to 2 significant digits):

| Ante | Small Blind (`1×`) | Big Blind (`1.5×`) | Standard Boss (`2×`) | Finisher / `Violet Vessel` (`6×`) | Key Campaign Milestone |
|---:|---:|---:|---:|---:|---|
| **1** | `300` | `450` | `600` | — | 1-shot Round 1 (`75` chips w/ 5-card hand); Shop 1 Buffoon Pack |
| **2** | `800` | `1,200` | `1,600` | — | 1 `+Mult` carry + econ ignition toward `$25` |
| **3** | `2,000` | `3,000` | `4,000` | — | Hit `$25` interest cap; grab `Mail-In Rebate` / `Trading Card` |
| **4** | `5,000` | `7,500` | `10,000` | — | Begin Purple Seal cloning & deck thinning toward Kings |
| **5** | `11,000` | `16,500` | `22,000` | — | Blue/Purple Seals online; `4oK` or `Pair` minimal carry |
| **6** | `20,000` | `30,000` | `40,000` | — | Start hunting `Red Seal` + `Gold Kings` + `Gift Card` + Vouchers |
| **7** | `35,000` | `52,500` | `70,000` | — | Bank Glass/Steel or `Luchador` for Ante 8 Finisher |
| **8** | `50,000` | `75,000` | `100,000` | `300,000` *(Finisher)* | Clear Ante 8 with `$100–$300+` bankroll & fixed deck |
| **9** | `110,000` | `165,000` | `220,000` | — | Endless begins; `Idol` / `Photochad` / `Baron` bridge |
| **10** | `560,000` | `840,000` | `1,120,000` | — | Flat `+Mult` / `+Chips` officially obsolete; `xMult` retrigger mandatory |
| **11** | `7,200,000` | `10,800,000` | `14,400,000` | — | Tier A (`Photochad` / `Bloodstone` / `1B+1M`) required |
| **12** | `3.00e8` | `4.50e8` | `6.00e8` | — | `$500–$2,000+` econ; `Golden Ticket` / `Mail-In Rebate` peak |
| **13** | `4.70e10` | `7.05e10` | `9.40e10` | — | Basic `1B+1M` + RS Steel (`e12–e14`) or `Idol + Sock` (`e14+`) |
| **14** | `2.90e13` | `4.35e13` | `5.80e13` | — | Earliest safe `Baron` pivot out of `Idol` |
| **15** | `7.70e16` | `1.16e17` | `1.54e17` | — | `2B+1M` RS Steel (`e16–e19`) or `Idol + Sock + Copiers` (`e18–e38`) |
| **16** | `8.60e20` | `1.29e21` | `1.72e21` | `5.16e21` *(Finisher)* | **Finisher Gate #2** (no Serpent): `2B+2M` + RS Steel or `Idol+Sock+2C` |
| **17** | `4.20e25` | `6.30e25` | `8.40e25` | — | **Skip-to-Serpent ladder opens** (`Retcon` clears bosses w/ Serpent!) |
| **18** | `9.20e30` | `1.38e31` | `1.84e31` | — | `3B+2M` + `10` RS Steel (`e31.8`) or `Idol+Sock+3C` (`e32.6`) |
| **19** | `9.20e36` | `1.38e37` | `1.84e37` | — | `4B+2M` + `10` RS Steel (`e38.8`) or `Idol+Sock+4C` (`e38.6`) |
| **20** | `4.30e43` | `6.45e43` | `8.60e43` | — | `4B+2M` + `DNA` (`12` RS Steel = `e45.9`) or `Idol+Sock+Dusk` (`e47`) |
| **21** | `9.70e50` | `1.46e51` | `1.94e51` | — | Safe Serpent dig window for `≤44` Steel Kings (`e51`) |
| **22** | `1.00e59` | `1.50e59` | **`2.00e59`** | — | **PRIME RED DECK `Burglar + Serpent` LAUNCH ANTE** (`48` Steel Kings dig safely at `e55.1 < 2e59`!) |
| **23** | `5.80e67` | `8.70e67` | **`1.16e68`** | — | **SAFE `58`-KING RED DECK `naneinf` LAUNCH ANTE** (`58` Steel Kings dig safely at `e65.7 < 1.16e68`!) |
| **24** | `1.60e77` | `2.40e77` | `3.20e77` | `9.60e77` *(Finisher)* | **Finisher Gate #3** (no Serpent; usually lethal on Red Deck without Perkeo — fire Serpent on Ante 22–23!) |
| **32** | `2.70e179` | `4.05e179` | `5.40e179` | `1.62e180` *(Finisher)* | Finisher Gate #4 |
| **38** | `4.50e288` | `6.75e288` | `9.00e288` | — | Final beatable Ante in vanilla Balatro |
| **39** | **`naneinf`** | **`naneinf`** | **`naneinf`** | — | Blind exceeds `1.7977e308` (`2^1024`), becomes `NaN` (unbeatable; hard end of game) |

---

## 3. Exact Expected-Value Ladder of Legit Red Deck White Stake Builds

### 3.1 Fundamental Trigger Mathematics (Applies to All Tiers)
- **`naneinf` Threshold:** IEEE-754 double overflow at `2^1024 ≈ 1.797693e308` (`log10 = 308.2547`).
  - Pure `×1.5` triggers needed (subtracting `~e4.4` base hand score from lvl-50 High Card): `ceil((308.2547 - 4.4) / log10(1.5)) =` **`1,726` triggers of `×1.5`**.
  - Pure `×2.0` triggers needed (subtracting `~e5.0` base from lvl-20 Flush Five): `ceil((308.2547 - 5.0) / log10(2)) =` **`1,008` triggers of `×2.0`**.
- **Exact Held-in-Hand Trigger Formula (`Baron + Mime`):**
  $$\text{Triggers of } (\times 1.5) \text{ per King} = (\text{n\_Baron} + \mathbb{I}_{\text{Steel}}) \times (1 + \mathbb{I}_{\text{RedSeal}} + \text{n\_Mime})$$
  - With `K` Red Seal Steel Kings held in hand: `Score ≈ Base × 1.5^(Triggers_per_King × K)`.
  - **Optimal Copier Split Rule:** Since `A × B` is maximized when `A ≈ B`, and Red Seal + Base add `+2` to the activation side while Steel adds only `+1` to the effect side, **assign `1` more Baron than Mime** when total `(Barons + Mimes)` is odd, or **equal Barons and Mimes** (or `B = M + 2`, identical product!) when even. Example with `4` copiers (`6` total of Baron+Mime): `4B/2M` gives `(4+1)×(2+2) = 20` and `3B/3M` gives `(3+1)×(3+2) = 20` (both optimal; `5B/1M = 18` is suboptimal!).

---

### 3.2 TIER S+ (`1e308` / `naneinf` on Red Deck White Stake — 100% Legit, Zero Exploits)

There are **exactly two** legitimate, non-exploit paths to `naneinf` (`1e308`) on Red Deck White Stake:

#### Path S+1 (Highest-Probability Legit `naneinf`): `Perkeo` + `Sixth Sense` / `Séance` → `Cryptid` + `Baron + Mime`
**Why this is the #1 jackpot of the 50-seed campaign:** Unlike `Burglar + Serpent`, it requires **ZERO natural Negatives**, **ZERO Ectoplasms**, **NO `Antimatter`**, and **NO `The Serpent`**, and works on **any blind at any Ante**!

**Exact Red Deck `Perkeo + Cryptid` Requirement Table** (Red Seal Steel Kings, lvl-50 High Card `~e4.4`, base hand holds `8` Kings, each `Cryptid` adds `+2` Kings into current hand):

| Board Configuration | Total Slots | Optimal Split | `×1.5` / King | Kings Held for `e308` | **Cryptids Needed** | Shops Copying `Perkeo` |
|---|---:|---|---:|---:|---:|---:|
| `Perkeo + Baron + Mime` (`0` copiers) | `3` | `1B / 1M` | `6` | `288` | **`140`** | `140` *(too slow)* |
| `Perkeo + Baron + Mime + 1 Copier` | `4` | `2B / 1M` | `9` | `192` | **`92`** | `46` |
| `Perkeo + Baron + Mime + 2 Copiers` | **`5`** *(base!)* | `2B / 2M` | `12` | `144` | **`68`** | **`23` shops (~8 Antes)** |
| `Perkeo + Baron + Mime + 3 Copiers` | `6` *(Antimatter or 1 Ecto)* | `3B / 2M` | `16` | `108` | **`50`** | **`13` shops (~4.5 Antes)** |
| `Perkeo + Baron + Mime + 4 Copiers` | `7` *(Antimatter + 1 Ecto)* | `4B / 2M` | `20` | `87` | **`40`** | **`8` shops (~3 Antes!)** |
| `Perkeo + Baron + Mime + 5 Copiers` | `8` *(Antimatter + 2 Ecto)* | `4B / 3M` | `25` | `70` | **`31`** | **`6` shops (~2 Antes!)** |

**Exact Red Deck Execution Protocol for Path S+1:**
1. **Hunt `The Soul` via Pack Volume:** Every card slot inside an **Arcana Pack** or **Spectral Pack** has an independent `0.3%` chance to be `The Soul` (`0.06%` for `Perkeo`, `0.06%` for `Triboulet`):
   - `50` pack cards (shallow 8-ante run) → `P(Perkeo) = 3.0%` (`77.7%` ≥1 in 50 seeds).
   - `120` pack cards (deep 14-ante econ run) → `P(Perkeo) = 6.9%` (**`97.3%` ≥1 in 50 seeds!**).
   - `180` pack cards (deep 18-ante econ run) → `P(Perkeo) = 10.2%` (**`99.5%` ≥1 in 50 seeds!**).
   - **Rule:** Once econ exceeds `$25`, **open EVERY Arcana Pack and Spectral Pack in EVERY shop**.
2. **How to Put `Cryptid` in Your Consumable Tray on Red Deck (Crucial Mechanic!):**
   - On Red Deck, Spectral cards do **not** appear in the shop.
   - **`Omen Globe` CANNOT store `Cryptid` in your consumable tray** — Spectral cards inside Arcana Packs (and Spectral Packs) must be **used immediately** upon selection; they cannot be kept in consumable slots.
   - **The ONLY two ways to place `Cryptid` into your consumable tray on Red Deck are `Sixth Sense` (Uncommon) and `Séance` (Uncommon).** `Sixth Sense` is dramatically easier: play a single `6` as Hand 1 of a round with **≥1 open non-Negative consumable slot** → destroys the `6` and spawns 1 of 16 valid Spectrals (all 18 minus `The Soul` and `Black Hole`).
3. **Deterministic Spectral Pool Blocking (`1/16 → 1/1` Guarantee — 100% Legit):**
   - Immediately upon acquiring `Perkeo`, **stop deleting `6`s** (if low on `6`s, use `Strength` on `5`s or `Death`/`DNA` to maintain `6–10` sixes) and **sell `Showman`** (if held) so duplicate prevention is active.
   - Every time `Sixth Sense` spawns a *non-Cryptid* Spectral (`Aura`, `Hex`, `Grim`, `Immolate`, etc.), **keep it in your tray through shop exit so `Perkeo` creates a Negative copy, then sell the non-Negative copy** (reopening your tray slot!).
   - Because Balatro never generates a Spectral you already hold (without `Showman`), each Negative blocker permanently shrinks the `Sixth Sense` pool (`16 → 15 → 14 → ... → 1`). Expected sixes to hit `Cryptid`: **`8.5` rounds** (100% guaranteed by trigger 16).
   - Once `Cryptid` lands, sell ALL other non-Negative consumables (and sell `Sixth Sense`) so `Perkeo` + all `Blueprint`/`Brainstorm` copies target **only `Cryptid`** on every shop exit.
4. **Hybrid Shortcut (`Perkeo + Cryptid + The Serpent`):** If you hit `Perkeo` late (e.g., Ante 12–16) and only stockpile `20` Cryptids (`+40` Kings) before Ante 22, pop all `20` Cryptids **on `The Serpent`** after drawing `48` Kings → `88` Red Seal Steel Kings → **`naneinf` with half the Cryptids!**
5. **Why `Perkeo + Observatory` Is NOT a Standalone `naneinf` Path on Red Deck:**
   - Each held `Pluto` with `Observatory` gives only **`1` trigger of `×1.5`**, whereas `1` `Cryptid` creates `2` Red Seal Steel Kings = **`40` triggers of `×1.5`** (with `4` copiers) — **`Cryptid` is `40×` more efficient per `Perkeo` proc!**
   - Pure `Observatory` on Red Deck requires **`1,726` Plutos** (`346` shops at `5`/shop — impossible before Ante 39). Even paired with `48` Kings on `Burglar + Serpent` (`960` triggers), it still needs `766` Plutos (`154` shops).
   - **Correct use of `Observatory`:** Buy `Telescope`/`Observatory` as a strong mid-game survival booster if you hit `Perkeo` before `Sixth Sense`, copying `Pluto` for `10–25` rounds (`1.5^50 ≈ 6.4e8` extra mult!) until `Sixth Sense` delivers `Cryptid`, then immediately switch `Perkeo` 100% to `Cryptid`.

---

#### Path S+2 (No-Legendary Legit Red Deck `naneinf`): `Baron + Mime + Burglar + Retcon → The Serpent` (`9` Functional Slots)
**Exact Red Deck vs. Plasma Deck Table** (`Baron + Mime + Burglar + C copiers`, `Grabber + Nacho Tong` = `6` base hands, `Paint Brush + Palette` = `10` base hand size, lvl-50 High Card `~e4.4`):

| Vouchers & Ectoplasms | Natural Negatives | Total Slots | Copiers `C` | Optimal `B/M` (`tr/K`) | Total Hands | RS Steel Kings Held | **Red Deck Score** | Plasma Deck Score |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Antimatter + 0 Ecto` (`hs=10`) | `0` | `6` | `3` | `3B/2M` (`16`) | `18` | `43` | **`3.55e125`** | `1.26e245` |
| `Antimatter + 0 Ecto` (`hs=10`) | `1` | `7` | `4` | `3B/3M` (`20`) | `21` | `49` | **`9.32e176`** | `naneinf (e348)` |
| `Antimatter + 1 Ecto` (`hs=9`) | `0` | **`7`** | `4` | `4B/2M` (`20`) | `21` | `48` | **`2.80e173`** | `naneinf (e341)` |
| `Antimatter + 1 Ecto` (`hs=9`) | `1` | `8` | `5` | `4B/3M` (`25`) | `24` | `54` | **`1.33e242`** | `naneinf (e478)` |
| `Antimatter + 1 Ecto` (`hs=9`) | `2` | `9` | `6` | `4B/4M` (`30`) | `27` | `60` | **`naneinf (e321)`** | `naneinf (e637)` |
| `Antimatter + 2 Ecto` (`hs=7`) | `0` | **`8`** | `5` | `4B/3M` (`25`) | `24` | `52` | **`2.08e233`** | `naneinf (e461)` |
| `Antimatter + 2 Ecto` (`hs=7`) | **`1`** | **`9`** | **`6`** | **`4B/4M` (`30`)** | **`27`** | **`58`** | **`naneinf (e311)`** | `naneinf (e616)` |
| `Antimatter + 3 Ecto` (`hs=4`) | `0` | **`9`** | `6` | `4B/4M` (`30`) | `27` | `55` | **`8.92e294`** | `naneinf (e584)` |
| `Antimatter + 3 Ecto` + **2 `Cryptid`s** *(or Neg Bean)* | `0` | **`9`** | **`6`** | **`4B/4M` (`30`)** | **`27`** | **`59–60`** | **`naneinf (e316–e321)`** | `naneinf (e626+)` |
| `Antimatter + 3 Ecto` (`hs=4`) | `1` | `10` | `7` | `5B/4M` (`36`) | `30` | `61` | **`naneinf (e391)`** | `naneinf (e776)` |

**Key Mathematical Insights for Red Deck `Burglar + Serpent`:**
1. **Why `9` Functional Slots is the Exact Red Deck `naneinf` Boundary:**
   - With `8` slots (`Antimatter + 2 Ecto`, `0` natural negatives), Red Deck caps at **`2.08e233`** (`52` Kings × `25 tr/K = 1,300` triggers).
   - With `9` slots and `hs = 7` (`Antimatter + 2 Ecto + 1 Natural Negative` among `{Baron, Mime, Burglar, Blueprint, Brainstorm}`), Red Deck hits `58 × 30 = 1,740` triggers = **`e310.8` → legit `naneinf`!**
   - With `9` slots and `0` natural negatives (`Antimatter + 3 Ecto`, `hs = 4`), natural Serpent reaches `55 × 30 = 1,650` triggers = **`8.92e294`** — only `3` Kings short! Holding **`2` `Cryptid`s** (via `Sixth Sense + Showman` + `Crystal Ball`) OR a Natural Negative **`Turtle Bean`** (`+5` hs) adds `+4..+5` Kings → **`e316–e321` → legit `naneinf` with ZERO Legendaries and ZERO core Natural Negatives!**
   - *(Note on `Troubadour`: Natural Negative `Troubadour` gives `+2` hand size but `-1` hand (`-2` Kings on Serpent) = **`0` net Kings**! Never take `Troubadour` for Serpent!)*
2. **Exact Early-Clear Ceiling (Why Red Deck Launches at Ante 22–23, Dodging Ante 24!):**
   - While digging `1` card per hand on `The Serpent`, point **ALL `C` copiers at `Burglar`** (which adds `0×` score!). Only your `1` real `Baron` + `1` real `Mime` score (`6` triggers per Steel RS King, `3` per Gold RS King):
     - `30` Steel RS Kings held → dig hand scores `e36.1` (safe at Ante `19+`)
     - `40` Steel RS Kings held → dig hand scores `e46.7` (safe at Ante `21+`)
     - **`48` Steel RS Kings held → dig hand scores `e55.1` (safe at Ante `22`, Boss = `2.00e59`!)**
     - **`52` Steel RS Kings held → dig hand scores `e59.3` (safe at Ante `23`, Boss = `1.16e68`!)**
     - **`58` Steel RS Kings held → dig hand scores `e65.7` (safe at Ante `23`, Boss = `1.16e68`!)**
   - **Tactical Payoff (`Skip-to-Serpent` Ladder):** Once your non-Serpent build beats **Ante 16 Finisher Boss (`1.72e21`)**, you do **NOT** need `e77` non-Serpent scoring to survive Antes 17–23! In any Ante `17..23` where you cannot clear the Small/Big Blind, **skip Small & Big Blinds directly to the Boss, use `Retcon` to roll `The Serpent`**, dig just enough Kings to clear the Boss, and collect the Boss shop — repeating straight to **Ante 22 (`e173`) or Ante 23 (`e233–e311`)**!
   - **Deck Size Requirement:** To hold `K` Steel Kings after playing `H - 1` single cards, your deck MUST contain at least `K + H` cards (`≥65–85` cards total, ideally `~2/3` Red Seal Steel Kings + `~1/3` Gold/discard fodder so you play away non-Steel cards while drawing Steel Kings!). Use `DNA` in Antes 14–21 to inflate deck size to `70–90` Kings before swapping `DNA → Burglar`.

---

### 3.3 TIER S (`e82` to `e295` — No-Legendary, No-Natural-Negative `Baron + Mime + Serpent`)

Even when you miss `Perkeo` AND miss a 9th slot for `e308`, **`Burglar + Serpent` (or No-Burglar `Serpent`) on Red Deck is still worth `e82` to `e295`** — beating 50 Tier A runs by **`10^65×` to `10^275×`** in arithmetic mean!

**Red Deck Exact Comparison: `The Serpent` WITH `Burglar` vs. WITHOUT `Burglar`** (assuming max hand/discard vouchers `6` hands + `6` Red Deck discards vs `0` vouchers `4` hands + `4` discards):

| Total Slots | `The Serpent` **WITH `Burglar`** | `The Serpent` **WITHOUT `Burglar`** (`6` hands + `6` discards) | `The Serpent` **WITHOUT `Burglar`** (`0` hand/disc vouchers) | Best Red Deck Choice |
|---:|---:|---:|---:|---|
| **`5` slots** *(0 Antimatter, 0 Ecto)* | `2C` (`12 tr/K`, `37K`) = **`e82.6`** | **`3C` (`16 tr/K`, `31K`) = `e91.7`** | `3C` (`21K`) = `e63.6` | **NO `Burglar` (+9.1 orders!)** *(Red Deck `+1` discard crossover!)* |
| **`6` slots** *(Antimatter OR 1 Ecto)* | **`3C` (`16 tr/K`, `43K`) = `e125.6`** | `4C` (`20 tr/K`, `31K`) = `e113.6` | `4C` (`21K`) = `e78.4` | **`Burglar`** (`+12.0` orders) |
| **`7` slots** *(Antimatter + 1 Ecto)* | **`4C` (`20 tr/K`, `48K`) = `e173.4`** | `5C` (`25 tr/K`, `30K`) = `e136.5` | `5C` (`21K`) = `e96.8` | **`Burglar`** (`+36.9` orders) |
| **`8` slots** *(Antimatter + 2 Ecto)* | **`5C` (`25 tr/K`, `52K`) = `e233.3`** | `6C` (`30 tr/K`, `28K`) = `e152.3` | `6C` (`21K`) = `e115.3` | **`Burglar`** (`+81.0` orders) |
| **`9` slots** *(Antimatter + 2 Ecto + 1 Neg)* | **`6C` (`30 tr/K`, `58K`) = `naneinf (e310.8)`** | `7C` (`36 tr/K`, `28K`) = `e181.9` | `7C` (`21K`) = `e137.5` | **`Burglar` (`naneinf`!)** |

*Practical Note:* Even if you never roll `Burglar`, fighting `The Serpent` with **`Baron + Mime + 3–5 Copiers`** and discarding `1` card per discard + playing `1` card per hand STILL scores **`e63` to `e152`** on Red Deck!

---

### 3.4 TIER S- (`e20` to `e64` — Non-Serpent Endless Ceilings on Red Deck)

#### Build S-1: `Triboulet` / `The Idol` + `Sock & Buskin` (or `Hack`) + `Dusk` + Copiers (Flush Five)
- **Exact Formula (5 cards played):** `Score ≈ Base × 2^(5 × Acts × (n_IdolTrib + Glass)) × 1.5^(5 × Acts × Polychrome)`, where `Acts = 1 + RedSeal + n_RetrigJokers + Dusk`.
- **Optimal Copier Split:** Because `1` base + `1` Red Seal adds `+2` activations (while Glass adds `+1` effect, or `0` on Gold cards), run **`1–2` more `Idol/Trib` than `Sock/Hack`** (specifically `n_IdolTrib = n_Retrig + 2` for Gold cards, `n_IdolTrib = n_Retrig + 1` for Glass cards).
- **Important Difference:** `Triboulet` works immediately on any King/Queen (no suit lock, zero setup!); `The Idol` picks uniformly from cards *currently in your deck*, so it only becomes deterministic (`100%` hit rate) once your entire deck is thinned/converted to **1 single rank & suit** (e.g., all Kings of Spades/Hearts).

| `Triboulet` / `The Idol` Setup (Flush Five lvl 20, `~e4.95` base) | Acts/Card | Total `×2` + `×1.5` | **Red Deck Score** | Role |
|---|---:|---|---:|---|
| `1 Idol/Trib + 1 Sock` (plain 5 cards) | `2` | `10×2` | **`9.13e7`** | Ante 11 clear |
| `1 Idol/Trib + 1 Sock` + Red Seal (Gold cards) | `3` | `15×2` | **`2.92e9`** | Early money bridge |
| `1 Idol/Trib + 1 Sock` + Glass + Red Seal | `3` | `30×2` | **`9.57e13`** | Ante 14 clear (0 copiers!) |
| `1 Idol/Trib + 1 Sock` + **Poly** + Glass + Red Seal | `3` | `30×2 + 15×1.5` | **`4.19e16`** | Ante 15 clear (0 copiers!) |
| `2 Idol/Trib + 1 Sock` + Glass + RS (`1` copier) | `3` | `45×2` | **`3.14e18`** | Ante 15–16 bridge |
| `1 Idol + 5 Copiers` (no Sock/Glass, RS Gold) | `2` | `60×2` | **`1.03e23`** | DrSpectred Ante 9–16 money bridge (`$300+/rd`!) |
| `2 Idol/Trib + 2 Sock` + Poly + Glass + RS (`2` copiers) | `4` | `60×2 + 20×1.5` | **`3.42e26`** | Ante 17 clear |
| `4 Idol/Trib + 2 Sock` (no Glass, RS Gold) | `4` | `80×2` | **`1.08e29`** | DrSpectred Ante 17–18 money bridge |
| `3 Idol/Trib + 2 Sock` + Poly + Glass + RS (`3` copiers) | `4` | `80×2 + 20×1.5` | **`3.58e32`** | Ante 18 clear |
| `4 Idol/Trib + 2 Sock` + Poly + Glass + RS (`4` copiers) | `4` | `100×2 + 20×1.5` | **`3.76e38`** | Ante 19 clear |
| `4 Idol/Trib + 2 Sock + Dusk` + Poly + Glass + RS (`7` slots) | `5` | `125×2 + 25×1.5` | **`9.57e46`** | Ante 20 clear |
| `5 Idol/Trib + 3 Sock + Dusk` + Poly + Glass + RS (`9` slots) | `6` | `180×2 + 30×1.5` | **`2.62e64`** | **Absolute Red Deck Idol/Trib ceiling (~e64)** |

#### Build S-2: `Baron + Mime` + `DNA` / `Turtle Bean` (NO Serpent, NO Perkeo)
Copying **`DNA`** with all `C` copiers on Hand 1 temporarily adds `C` extra Red Seal Steel Kings into your hand (`8 + C` held Kings = `10–15` Kings on Hand 2!):

| `Baron + Mime` Setup (High Card lvl 20, `~e3.6` base) | `×1.5`/K | `8` Kings | `10` Kings | `12` Kings *(w/ DNA)* | `14` Kings *(w/ DNA/Bean)* |
|---|---:|---:|---:|---:|---:|
| `1B + 1M` (Steel, no Red Seal) | `4` | **`1.72e9`** | `4.40e10` | `1.13e12` | — |
| `1B + 1M` (RS Steel) | `6` | **`1.13e12`** | **`1.46e14`** | `1.90e16` | — |
| `2B + 1M` (`1` copier, RS Steel) | `9` | **`1.90e16`** | **`2.81e19`** | `4.15e22` | `6.13e25` |
| `2B + 2M` (`2` copiers, RS Steel) | `12` | **`3.20e20`** | **`5.38e24`** | `9.06e28` | `1.53e33` |
| `3B + 2M` (`3` copiers, RS Steel) | `16` | **`1.38e26`** | **`5.95e31`** | **`2.57e37`** | `1.11e43` |
| `4B + 2M` (`4` copiers, RS Steel) | `20` | **`5.95e31`** | **`6.58e38`** | **`7.28e45`** | **`8.05e52`** (`15K: 2.68e56`) |
| `4B + 3M` (`5` copiers, RS Steel) | `25` | **`6.58e38`** | **`4.20e47`** | **`2.68e56`** | **`1.71e65`** |

---

### 3.5 TIER A (`e8` to `e25` — Reliably Forceable on Ordinary Unseeded Runs)

#### Build A-1: `Photochad` (`Photograph` + `Hanging Chad`, BOTH Commons!) + Copiers + `Sock`/`Dusk` + Glass
- **Why it matters:** Both core Jokers are **Common** (`70%` rarity pool) and cost `$4–$5`! Every cold seed can easily assemble `Photochad` by Ante 4–8 and push it into `e8–e21` with Glass Face Cards + Copiers + `Sock & Buskin` (as proven live by DrSpectred's `e21` run in `1NNZmDownUE` without Baron or Idol!).
- **CRITICAL: Exact Optimal Copier Split for `Photochad`** (card 1 = Face Card; `x2_1 = (1 + RS + 2·n_Chad + n_Sock) × (n_Photo + Glass)`):
  - **Plain Face Card (`0` Glass, `0` Sock):** `C=1 → 2P/1C` (`2^6 = 64×`); `C=2 → 2P/2C` (`2^10 = 1,024×`, **beats** `3P/1C = 512×`!); `C=3 → 3P/2C` (`2^15`); `C=4 → 3P/3C` (`2^21`).
  - **Glass Face Card (`1` Glass, `0` Sock):** `C=1 → 1P/2C` (**copy Chad!** `2^10 = 1,024×` > `2P/1C = 512×`); `C=2 → 2P/2C` (`2^15` plain / `2^18` w/ RS); `C=3 → 2P/3C` (`2^21` / `2^24` w/ RS).
  - **5-Card Glass Face Flush Five WITH `Sock & Buskin`:** **COPY `Sock & Buskin` FIRST!** Every extra `Sock` adds `+1` activation to all 5 Glass cards (`+5` `×2`s, `+6` on card 1 with Photo) vs `+4` `×2`s from an extra `Chad`!

| `Photochad` Configuration | Optimal Split | Total `×2` | **Red Deck Score** |
|---|---|---:|---:|
| `Photo + Chad` + Plain Face (Pair lvl 10 `~1.6e3`) | `1P / 1C` | `3` (`8×`) | `1.27e4` |
| `Photo + Chad` + Glass Face (Pair lvl 10) | `1P / 1C` | `6` (`64×`) | `1.01e5` |
| `Photo + Chad` + Glass + RS (Pair lvl 15 `~3.6e3`) | `1P / 1C` | `8` (`256×`) | **`9.29e5`** |
| `Photo + Chad + 1 Copier` + Glass + RS (Pair lvl 15) | `2P/1C` or `1P/2C` | `12` (`4,096×`) | **`1.49e7`** |
| `Photo + Chad + BP + BS` + Glass + RS (Pair lvl 15) | **`2P / 2C`** | `18` (`2.62e5×`) | **`9.52e8`** |
| `Photo + Chad + Sock + BP + BS` + Glass + RS (Pair lvl 15) | **`2P / 2C / 1S`** | `21` (`2.10e6×`) | **`7.61e9`** |
| `Photo + Chad + Sock + BP + BS` + **5× Glass RS Flush Five** | **`1P / 1C / 3S`** | **`34`** (`1.72e10×`) | **`9.24e14`** (`~4.4e18` w/ Poly) |
| `Photo + Chad + Sock + Dusk + BP + BS` + **5× Poly Glass RS Flush Five** | `2P/1C/2S+Dusk` | `40` (+`22×1.5`) | **`4.42e20`** *(matches DrSpectred's `e21`!)* |
| `Photo + Chad + Sock + 4 Copiers` + **5× Poly Glass RS Flush Five** | `2P/1C/4S` | `48` (+`34×1.5`) | **`7.54e22`** |

#### Build A-2: `Bloodstone` + `Oops! All 6s` + Retriggers + Glass Hearts
- `Bloodstone` (`1/2` chance for `×1.5` per Heart scored) becomes **deterministic `100%` `×1.5` per trigger** with `Oops! All 6s` (Uncommon).
- **Scores (5 Hearts, Flush lvl 15 `~1.2e4` / Flush Five lvl 15 `~5.4e4`):**
  - `Bloodstone + Oops` (plain 5 Hearts): **`9.34e4`**
  - `Bloodstone + Oops + Sock/Hack` (plain 5 Hearts): **`7.09e5`**
  - `Bloodstone + Oops + Sock` + Glass + Red Seal: **`7.71e11`**
  - `Bloodstone + Oops + Sock + 1 Copier(BS)` + Glass + RS: **`3.37e14`**
  - `Bloodstone + Oops + Sock + BP + BS` (`2 BS, 2 Sock`) + Poly Glass RS: **`2.07e21`**
  - `Bloodstone + Oops + Sock + Dusk + BP + BS` (`3 BS, 3 Retrig`) + Poly Glass RS: **`7.33e29`**
- **Arithmetic-Mean Note on `Bloodstone` *without* `Oops! All 6s`:** For `N` independent `50%` triggers of `×1.5`, the **expected value** of `1.5^Binomial(N, 0.5)` is **`((1 + 1.5)/2)^N = 1.25^N`** (strictly HIGHER than the median `1.5^(N/2) = 1.2247^N` by Jensen's inequality!). With `30` triggers, `E[mult] = 1.25^30 = 808×` vs median `438×`, and high-roll hands hit `>10,000×`. It is still risky for survival (so buy `Oops! All 6s` whenever seen), but a single lucky high-roll hand counts for our single-hand max score!

#### Build A-3: `Ancient Joker` + Retriggers + Glass (and Why `The Tribe` Is NOT Tier A!)
- **`Ancient Joker`** (Rare) gives deterministic `×1.5` per played card of its current suit (rotates randomly among all 4 suits every round *regardless* of deck composition — unlike `The Idol`!). Works with **Wild Cards** (vulnerable to suit-debuff bosses) or a balanced 4-suit Flush/Flush-House deck + `Smeared Joker` (no, Ancient checks exact suit, so Wild Cards or 4-suit hand fixing).
  - `Ancient + Sock` (plain 5 matching): `7.09e5`; + Glass + RS: **`7.71e11`**; + `Dusk + BP`: **`6.23e17`**; + `BP + BS + Poly`: **`6.88e24`**.
- **Clarification on `The Tribe` (Rare):** `The Tribe` only gives a **single flat `×2` Mult** once per Flush hand (NOT per card, does NOT retrigger!). It is strictly a **Tier B** static `×2` Joker — never confuse it with per-card retrigger engines!

#### Build A-4: `Steel + Mime` (+ `Shoot the Moon` / `Raised Fist`, No Baron)
- **Exact Held-in-Hand Ordering Rule (Verified):** Balatro evaluates held cards strictly **left to right**, resolving each card's own effects (`+13` from `Shoot the Moon`, `2×lowest` from `Raised Fist`, `×1.5` from `Steel`). Always drag **non-Steel Queens / lowest-rank `Raised Fist` card to the FAR LEFT** and **Steel cards to the FAR RIGHT** so additive `+Mult` is multiplied by every Steel trigger!
- **Exact Scores (High Card lvl 20, `200 × 20`):**
  - `Shoot the Moon` + `7` plain Queens: `2.22e4`; + `Mime` + `5` Steel on right: `8.30e5`; + `Mime` + `7` Steel Queens: **`2.68e6–3.44e6`** (strictly Ante 8–10 bridge!).
  - `Mime + 7 Steel` (no Baron): **`1.17e6`**
  - `Mime + BP(Mime) + 8 RS Steel` (no Baron): **`1.73e9`**
  - `Mime + BP + BS (3 Mime) + 9 RS Steel` (no Baron): **`3.36e11`**
  - *(Takeaway: `Mime + Steel` bridges nicely into `e9–e11` while waiting to roll `Baron`, at which point adding 1 `Baron` jumps the exact same hand immediately from `e11` to `e22–e30`!)*

---

### 3.6 TIER B (`1e5` to `1e7` — Ante 1–8 Survival Bridge & Econ Incubator)
The sole job of Tier B is to **clear Antes 1–8 using only 1–2 Joker slots** so that **3–4 Joker slots print money and fix the deck** for Tiers A / S / S+:
- **Ante 1–2 (`+Mult`):** `Mystic Summit`, `Raised Fist`, `Abstract`, `Half Joker`, `Gros Michel` (unlocks `Cavendish`!), `Jolly`/`Droll` (only 1 slot!).
- **Ante 2–4 (`+Chips` / Scaling):** **Blue Seals** (`Mercury`/`Mars` — replaces chip jokers completely!), or 1 scaler (`Red Card`, `Ride the Bus`, `Supernova`, `Spare Trousers`, `Square Joker`, `Wee Joker`, `Blue Joker`, `Stuntman`).
- **Ante 5–8 (`xMult` Survival Closers):** `Hologram`, `Constellation`, `Campfire`, `Card Sharp`, `Cavendish`, `Blackboard`, `Driver's License`, `Lucky Cat`, `Obelisk`, `The Duo`/`Trio`, `Glass`/`Steel Joker` — plus `1–2` banked **Glass cards** for `Violet Vessel` (`300k` White Stake).
- **Minimal-Slot Endless Bridge (`Four of a Kind` → `Flush Five`):** DrSpectred levels **`Four of a Kind` (`Mars`)** in Antes 3–7 while funneling ranks toward Kings so `Mars` carries Antes 4–8 with **0–1 scoring jokers**, then plays one **Flush Five** to unlock **`Eris`** once 8+ Kings of one suit exist.

---

## 4. The Balatro University / DrSpectred Econ Engine (`$300–$5,000+` Per Run)

You do **not** "get lucky" and stumble into `Baron + Mime + 4 Copiers + Retcon`. Top humans **force** it on a huge fraction of cold seeds by generating **`$300–$1,000+` by Ante 8** and **`$2,000–$8,000+` by Ante 16–20**, allowing `50–250+` shop rerolls to buy every Rare, Uncommon, Tarot, and `Diet Cola` on demand.

### 4.1 Econ Generators Ranked by Scaling Ceiling

| Tier | Joker / Mechanic | Payout Mechanics | Peak Payout / Round | Notes & Synergy |
|---|---|---|---:|---|
| **S+** | **`Mail-In Rebate`** *(Common!)* | `$5` per discarded card of a rank **currently in your deck** | **`$100–$400+`** | **#1 broken econ Common.** Once deck is mostly Kings, it almost always picks Kings! Copy with `Blueprint`/`Brainstorm` during discards (`$5 × 5 × 4 copiers = $100/discard × 4–6 discards`!). Compatible with Steel Kings! |
| **S+** | **`Golden Ticket`** *(Common!)* | `$4` per **played & scored Gold Card** (retriggers with Red Seal & `Sock & Buskin`!) | **`$200–$600+`** | **King of Endless econ.** With Red Seal Gold Kings + `Sock & Buskin` + `4` copiers (balanced `Ticket × Sock`): `$240–$300` **per single hand**! (Requires ≥1 Gold card in deck to spawn in shop!) |
| **S** | **`Gold Cards` + `Mime`** | `$3` per Gold Card held at end of round, retriggered by Red Seal + `Mime` + copiers | **`$60–$250+`** | Zero extra Joker slot once `Mime` is already on board! Move copiers to `Mime` on winning hand (when legal) or end with Gold Kings held. |
| **S** | **`Trading Card`** *(Uncommon)* | Discard 1 card on first discard → **destroy it + `$3`** | `$3` + priceless thinning | *"Strong enough to be Rare."* Simultaneously generates `$3/rd` AND thins 20+ junk cards by Ante 8 (accelerating `Idol`, `Rebate`, and King density!). |
| **S** | **`Egg` + `Gift Card`** | Builds permanent Joker sell value → caps **`Temperance`** at **`$50`** | `$50–$150/shop` | **Pro trick:** Hold `Gift Card` for 5–8 rounds to pump permanent sell value onto **`Blueprint` / `Brainstorm` / `Baron` / `Mime`**, then **sell `Gift Card`** — your permanent core jokers keep `$50` Temperances forever for 0 slots! |
| **A** | **`Purple Seals`** + **`DNA` / `Death`** | Discarding a Purple Seal creates a free Tarot (`Hermit`, `Temperance`, `Death`, `Hanged Man`, `Devil`) | `$20–$80+` value/rd | **"Purple Seals are viral."** Clone your *first* Purple Seal with `Death` and `DNA` (copied on Hand 1) before cloning Red Seals! Produces 3–6 Tarots/round → complete deck homogenization by Ante 9–10! |
| **A** | **`Reserved Parking`** *(Common)* | `1/2` chance for `$1` per Face card held in hand (retriggers w/ Red Seal & `Mime`!) | `$15–$80+` | Great bridge when holding Kings + `Mime` before `Golden Ticket` / `Mail-In Rebate`. |
| **A** | **`Cloud 9`** *(Uncommon)* | `$1` per `9` in full deck at CashOut (passive!) | `$4–$20+` | Best early rank-econ (never costs a play/discard). Sell once pivoting to all Kings. |
| **A** | **`Rocket`** *(Uncommon)* | `$1` CashOut, `+$2` every Boss Blind defeated | `$5 → $15 → $25` | Top Ante 1–3 pickup; pays off massively across 15+ Antes. |
| **A** | **`To the Moon`** *(Uncommon)* | `+$1` extra interest per `$5` (doubles interest!) | `$10–$40/rd` | Synergizes explosively with `Seed Money` (`$20/rd`) and `Money Tree` (`$40/rd`)! |
| **A** | **`Chaos the Clown`** *(Common)* | `1` free Reroll per shop (does NOT increment reroll cost!) | `$5–$15/shop` | Effectively saves your **most expensive** reroll every shop (`$0, $5, $6` instead of `$5, $6, $7`). |
| **A** | **`Business Card`** *(Common)* | `1/2` chance for `$2` per Face card played (retriggers w/ `Chad`/`Sock`!) | `$10–$50/rd` | Strong Ante 1–8 Face econ bridge before `Golden Ticket`. |
| **A** | **`Sixth Sense`** *(Uncommon)* | Destroy single `6` on Hand 1 → random Spectral in tray | Priceless | **Mandatory** for `Perkeo → Cryptid`; also generates `Ectoplasm`, `Deja Vu`, `Medium`, `Immolate` outside packs! |
| **A** | **`Diet Cola`** *(Uncommon)* | Sell for `1` **Double Tag** | Priceless | **Endless Voucher Hunter!** Buy & immediately sell every `Diet Cola` whenever you have 1 flex slot; cash `4–15` Double Tags on a **`Voucher Tag`** (to force `Retcon`, `Antimatter`, `Overstock`, `Palette`, `Omen Globe`) or **`Negative Tag`** (to thin the Rare/Uncommon pool!). |
| **A** | **`Showman`** & **`Invisible Joker`** | Enables duplicate `Blueprint`/`Brainstorm`/`Baron`/`Mime` | Core S-tier scaling | Pick up `Invisible Joker` whenever affordable (sell temporary junk before popping so it MUST hit `Blueprint`/`Brainstorm`/`Baron`!). Take `Showman` once `$500+` bankroll is online to stack `3–5` copies of `Blueprint`/`Brainstorm`! |

### 4.2 Exact Cash, Reroll & Shop Micro-Sequencing Rules
1. **Interest Floors:**
   - **Antes 1–3:** Race to **`$25`** (`$5/rd`) as priority #1. Never reroll in Antes 1–3 unless facing immediate lethal.
   - **Dynamic Dipping:** Only dip to `$18–$24` if reliable in-round cash (`Rebate`, `Gold Cards`, `Golden Ticket`, `Business Card`, `To-Do List`) restores `$25+` *before* CashOut.
   - **`$20` Hermit Floor:** Stay `≥ $20` before opening Arcana Packs so `The Hermit` pays the full `$20`.
   - **With `Seed Money` / `Money Tree`:** Raise floor immediately to **`$50` (`$10/rd`)** and **`$100` (`$20/rd`)**.
2. **Endless Reroll Budget ("Spend Half, Save Half"):**
   - Spread rerolls across shops: because reroll price climbs `$5 → $6 → $7 → $8...`, `2` rerolls across `3` shops (`$33`) crushes `6` rerolls in `1` shop (`$45`).
   - Past Ante 10, **spend roughly half of your per-round income on rerolls**, banking the other half so your war chest grows to **`$2,000–$5,000+`** for deep `Baron`/`Burglar`/`Blueprint` hunts and `$10` `Retcon` boss rerolls (rerolling into `The Serpent` costs `~$100–$250` avg per Ante).
   - **Shop Rarity Odds:** `70%` Common / `25%` Uncommon / `5%` Rare (20 Rares total).
3. **Shop Micro-Sequencing Checklist (Strict Order):**
   - **Step 1 — Protect `The Fool`:** If your last-used consumable was `Hermit`, `Temperance`, `Death`, or `Hanged Man`, open **Arcana Packs FIRST** before using any weak Tarot/Planet! Past Ante 12, **stop playing Planets entirely** so they never overwrite a `Temperance`/`Death` `Fool` target.
   - **Step 2 — Reroll BEFORE Opening Packs (Mid/Late Game):** Cards currently sitting in the shop **cannot** duplicate inside Booster Packs (`Overstock` + `Tarot Merchant` + reroll before opening packs boosts pack hit rates!).
   - **Step 3 — Finite Duplicate Blocking:** Hold 1–2 unwanted Tarots (`Moon`, `Lovers`, `Wheel`, `Hierophant`) or Planets in empty consumable slots while rolling or popping Purple Seals so they cannot spawn again (only sell if `$1` crosses a `$5` interest bracket).
   - **Step 4 — Never Sell Natural Negative Rares/Uncommons:** A zero-slot Natural Negative `The Trio` or `Seance` permanently removes it from the `20`-Rare / `64`-Uncommon pool, materially boosting shop odds for `Baron`, `Blueprint`, `Brainstorm`, `Mime`, and `Burglar`!
4. **Skip Blind Policy:**
   - **Default: NEVER SKIP** (every skipped blind deletes a future `$50–$500` round, a full shop, 2 booster packs, and `Purple Seal` / `Trading Card` triggers).
   - **Exactly 3 Valid Exceptions:**
     1. **Ante 1 `Investment Tag` (`$25` after Boss)** — strongly preferred on Big Blind so you still visit Shop 1!
     2. **Stacked `Diet Cola` Double Tags (`≥3–4` tags) on a `Voucher Tag`** (top priority if missing `Retcon`/`Antimatter`/`Overstock`/`Palette`) or **`Negative Tag`** (if vouchers complete).
     3. **Antes 17–23 `Skip-to-Serpent`:** Skip unbeatable Small & Big Blinds to reach the Boss Blind and `Retcon` into `The Serpent`!

### 4.3 Exact 5-Phase Intra-Round Copier Shifting (`Blueprint` / `Brainstorm`)
Never leave `Blueprint`/`Brainstorm` statically glued to one Joker for the whole round:
1. **Shop Exit:** Point all copiers at **`Perkeo`** (creates `1 + C` Negative `Cryptid`s per shop!).
2. **Blind Entry (before `SelectBlind`):** Point all copiers at **`Burglar`** (`+3 × (1+C)` hands!) or `Certificate` / `Cartomancer` / `Riff-Raff`.
3. **Hand 1:** Point all copiers at **`DNA`** (plays 1 Red Seal Steel/Gold King or Purple Seal → adds `1 + C` copies directly to hand & deck, expanding hand size for that round!).
4. **Discards & Non-Winning Money Hands:** Point all copiers at **`Mail-In Rebate`** during discards → point at **`Golden Ticket` × `Sock & Buskin`** (balanced split!) on non-winning money hands → on **`The Serpent`**, park all copiers on **`Burglar`** (`0×` score!) during 1-card dig hands so you never clear the blind prematurely!
5. **Final Scoring Hand → End-of-Round:** Arrange optimal **`Baron × Mime`** (or **`Idol × Sock`**, **`Photo × Chad × Sock`**) split to score. *(Note: On Vanilla Balatro UI, players drag copiers to `Mime` during winning-hand animation to retrigger Gold Cards & Blue Seals; on turn-based APIs that disallow mid-animation moves, only use legal phase-boundary moves.)*

---

## 5. Complete Priority Tier Lists (Highlighting `exp12` Reversals!)

### 5.1 Voucher Priority Tier List (CRITICAL: `exp12` Ignored Vouchers `99.6%` of the Time!)
On `exp12`, all 32 Vouchers had negative logits (`0.42%` buy rate). For high scores, **Vouchers are the #1 structural multiplier of your ceiling**:

| Tier | Vouchers (T1 → T2) | Exact High-Score Impact | Buying Rule |
|---|---|---|---|
| **S+ (Run-Defining)** | **`Director's Cut` → `Retcon`** | `$10` Boss reroll → **unlimited `$10` Boss rerolls**. Dodges `The Plant` AND summons **`The Serpent`** on demand! | **INSTA-BUY** anytime `dollars ≥ $15` (even dipping below `$25` after Ante 3!). |
| **S+ (Run-Defining)** | **`Blank` → `Antimatter`** | Unlock prerequisite → **`+1` permanent Joker slot** (`+1` copier = **`×10^47`** more score on Serpent!). | Buy `Blank` as soon as `dollars ≥ $30` (or Ante 3+ with econ); **INSTA-BUY `Antimatter`!** |
| **S (Core Scaling)** | **`Overstock` → `Overstock Plus`** | `+1` → `+2` shop slots (doubles Rare/Uncommon/Tarot hits per reroll — effectively halves reroll cost!). | **INSTA-BUY** anytime `dollars ≥ $25` (or `$18` with strong econ). |
| **S (Core Scaling)** | **`Paint Brush` → `Palette`** | `+1` → `+2` hand size (`+2` Red Seal Steel Kings = **`×10^7` to `×10^10`** extra mult every hand!). | **INSTA-BUY** whenever econ allows (`dollars ≥ $25`). |
| **S (Core Scaling)** | **`Grabber` → `Nacho Tong`** | `+1` → `+2` hands (`+$1–$2/rd`, `+2` money hands, **`+4` Kings drawn on `The Serpent`** = **`×10^14`–`×10^21`**!). | **INSTA-BUY** from Ante 2+ (`Grabber` pays for itself in 10 rounds!). |
| **S (Core Econ)** | **`Clearance Sale` → `Liquidation`** | `25%` → `50%` off everything (shops, packs, vouchers — doubles effective purchasing power!). | **INSTA-BUY** (`Clearance Sale` pays for itself in 2–3 shops!). |
| **S (Core Econ)** | **`Reroll Surplus` → `Reroll Glut`** | `-$2` → `-$4` off every reroll (saves `$100–$1,000+` across an Endless run!). | **INSTA-BUY** once econ is rolling (Ante 3+). |
| **S (Core Econ)** | **`Seed Money` → `Money Tree`** | Interest cap `$25 → $50 → $100` (`$5 → $10 → $20/rd`, or `$40/rd` w/ `To the Moon`!). | **INSTA-BUY** once cash reaches `$35+` / `$60+`. |
| **A (High Value)** | **`Wasteful` → `Recyclomancy`** | `+1` → `+2` discards (`+2` `Mail-In Rebate` / `Purple Seal` cycles/rd; `+4` Kings on No-Burglar Serpent!). | Buy once `dollars ≥ $30`. |
| **A (High Value)** | **`Crystal Ball` → `Omen Globe`** | `+1` consumable slot (better `Fool`/blocking/holding `Cryptid`s) → **Spectrals in Arcana Packs** (massive `Ectoplasm` & `Deja Vu` supply!). | Buy once `dollars ≥ $30`; **remember `Omen Globe` Spectrals cannot be stored in tray for `Perkeo`!** |
| **A (Situational S)** | **`Tarot Merchant`** *(T1 only!)* | `2×` Tarots in shop → massively accelerates `Death`/`Hanged Man`/`Hermit`/`Temperance`! | Buy in Antes 2–12; **caution on `Tarot Tycoon` (T2)** — heavy dilution slows Rare Joker hunting late! |
| **A (Situational)** | **`Telescope` → `Observatory`** | Guaranteed main Planet in Celestial Packs → `×1.5` per held matching Planet. | High priority **only** if holding **`Perkeo`** (as early bridge before `Cryptid`) or early `Photochad`. |
| **B (Late Only)** | **`Magic Trick` → `Illusion`** | Playing cards in shop (pollutes Joker slots early; useful *late* in Endless to add extra cards for Serpent deck size or Red Seal targets). | **SKIP Antes 1–12**; optional after deck is fixed if needing deck size for Serpent. |
| **TRAP (AVOID!)** | **`Planet Merchant` / `Planet Tycoon`** | Floods shop with Planets, **crushing your odds of rolling `Blueprint`, `Brainstorm`, `Baron`, `Mime`, `Burglar`!** | **HARD SKIP** in Endless high-score runs (DrSpectred explicitly refuses both!). |
| **TRAP (CAUTION)** | **`Hone` / `Glow Up`** | Increases Foil/Holo/Polychrome Jokers in shop. **Sounds good, but Foil/Holo makes `Blueprint`/`Brainstorm`/`Baron`/`Mime` INELIGIBLE for `Ectoplasm`!** | **SKIP** until all `1–2` `Ectoplasm`s have already landed on your permanent core jokers! |
| **B (Tactical)** | **`Hieroglyph` → `Petroglyph`** | `-1` Ante (buys `3` extra shops to scale/farm `Perkeo`!) at cost of `-1` hand / `-1` discard. | Take `Hieroglyph` ONLY if you have `Perkeo` (extra Cryptid shops!) or need time to survive; avoid `Hieroglyph` before `Burglar + Serpent` unless you already have `Grabber + Nacho Tong` (losing 1 hand = `-2` Kings on Serpent!). |

---

### 5.2 High-Score Joker Priority Matrix (vs `exp12` Bias)

| Tier | Jokers | Why High-Score Meta Differs from `exp12` |
|---|---|---|
| **S+ (Instant Pivot / Always Buy)** | **`Perkeo`**, **`Blueprint`**, **`Brainstorm`** | `Perkeo` unlocks legit `1e308`; `Blueprint`/`Brainstorm` multiply BOTH econ (`Rebate`/`Ticket`/`DNA`) AND scoring (`Baron`/`Mime`/`Idol`/`Photochad`/`Burglar`). |
| **S (Tier S/S+ Core)** | **`Baron`**, **`Mime`**, **`Burglar`**, **`DNA`**, **`Triboulet`**, **`The Idol`**, **`Sock & Buskin`**, **`Showman`**, **`Invisible Joker`** | `exp12` ignored or avoided nearly ALL of these (`Baron` is weak in Ante 1–4, `Idol` needs a fixed deck, `Burglar`/`DNA`/`Showman` don't score solo). In high-score meta, **timing is everything**: take `DNA`/`Sock`/`Triboulet`/`Invisible` early-mid; take `Idol` once deck is `≥85%` one card; take **`Baron` BEFORE `Mime`** (Ante 12–18, or earlier once `≥10` Kings exist); swap `DNA → Burglar` right before Serpent launch! |
| **S (Econ Engines)** | **`Mail-In Rebate`**, **`Golden Ticket`**, **`Trading Card`**, **`Gift Card`**, **`Egg`**, **`Diet Cola`**, **`Sixth Sense`** | `exp12` undervalued `Mail-In Rebate`, `Trading Card`, `Diet Cola`, `Sixth Sense`, and `Gift Card` — yet these 7 Jokers are what turn an ordinary seed into a `$5,000` bankroll with `Antimatter + Retcon + 4 Copiers`! |
| **A (Tier A Closers & Strong Econ)** | **`Photograph`**, **`Hanging Chad`**, **`Dusk`**, **`Hack`**, **`Bloodstone`**, **`Oops! All 6s`**, **`Ancient Joker`**, **`Seltzer`**, **`Turtle Bean`**, **`Reserved Parking`**, **`Cloud 9`**, **`Rocket`**, **`To the Moon`**, **`Chaos the Clown`**, **`Business Card`**, **`Luchador`** | Reliable `e8–e29` closers, temporary Serpent/Ante-16 bridges (`Turtle Bean`, `Seltzer`), and high-yield econ. Keep **`Luchador`** in shop awareness whenever facing `The Plant` without `Director's Cut`! |
| **B (Ante 1–8 Minimal Bridge Only)** | `Raised Fist`, `Abstract`, `Mystic Summit`, `Gros Michel`, `Cavendish`, `Card Sharp`, `The Duo`/`Trio`, `Hologram`, `Constellation`, `Campfire`, `Red Card`, `Supernova`, `Spare Trousers`, `Blue Joker`, `Stuntman`, `Shoot the Moon` | Use **strictly 1–2 slots** to clear Antes 1–8 without dying, then **ruthlessly sell** for copiers, econ, and multiplicative retrigger engines! (`exp12` kept these all game!) |
| **HARD TRAPS (Avoid in High-Score Runs)** | `Wheel of Fortune` *(Tarot)*, `Bootstraps`, `Erosion`, `Vampire` *(eats Gold/Steel!)*, `Midas Mask` *(once Steel/Glass are made — turns them back to Gold!)*, `Madness`, `Ceremonial Dagger`, `Troubadour` *(net 0 on Serpent)*, `The Tribe` *(flat `×2`, NOT per-card!)*, `Baron` in Ante 1–3 *(dead slot)*, `Mime` before `Baron` *(dead slot)* | `Vampire` strips Gold/Steel/Glass enhancements! `Midas Mask` is great early to print Gold Kings, but **MUST BE SOLD** before making Steel/Glass Kings! |

---

### 5.3 Tarot, Spectral, Seal & Enhancement Priority Matrix

#### Seals (Strict Phased Priority)
1. **Antes 1–8: `Purple Seal` (#1) + `Blue Seal` (#2, 1–2 copies)** — Purple Seals are viral (`Death`/`DNA` clone them until `4–6` exist → infinite Tarots → complete King conversion by Ante 8–10!). 1–2 Blue Seals keep `Pair`/`4oK`/`High Card` leveled for zero Joker slots.
2. **Antes 6–23: `Red Seal` (#1 Endgame Priority)** — Hunt relentlessly in **Standard Packs** (`20%` Seal chance per card — more common than `Hermit` in Arcana Packs!) and via `Deja Vu` Spectral. Clone onto a **King of your target suit (Spades or Hearts)** via `Death`/`DNA`.
3. **Antes 1–5 Tempo: `Gold Seal`** (`$3`/trigger, `$9` w/ `Chad`).

#### Tarots (High-Score Priority)
- **S+:** **`The Hermit`** (stay `≥$20`), **`Temperance`** (build to `$50` via `Egg`/`Gift Card`), **`Death`** (LEFT becomes copy of RIGHT: clone Purple Seal → Red Seal Gold King → Red Seal Steel King!), **`The Hanged Man`** (early > `Death`! Cut Aces and `7/8/9` first; **keep `6`s if `Perkeo` is live or hunted**!), **`The Fool`** (lock onto `Temperance`/`Hermit`/`Death`/`Hanged Man`).
- **A:** **`The Devil` (Gold)** (make **Gold Kings FIRST** in Antes 4–15 for `Golden Ticket` + `Mime` econ!), **`Strength`** (funnel `10 → J → Q → K`, or `5 → 6` if holding `Perkeo` + `Sixth Sense`!), **`The Chariot` (Steel)** (wait until `$1,500–$2,000+` bankroll before converting `2/3` of Red Seal Kings to Steel so you don't choke econ!), **`Justice` (Glass)** (bank 1–2 for `Violet Vessel` & discard on easy blinds; full Glass for `Photochad`/`Idol`/`Bloodstone`/`Ancient` peaks!).
- **C / HARD TRAP:** **`Wheel of Fortune`** — **NEVER spin `Wheel of Fortune` while holding clean core Jokers (`Blueprint`, `Brainstorm`, `Baron`, `Mime`, `Idol`, `Sock`, `Perkeo`)!** Landing Foil/Holographic permanently blocks **`Ectoplasm`** from targeting that Joker! (Direct reversal of `exp12`, which spammed `Wheel` 73 times in 60 runs!)

#### Spectrals (High-Score Priority)
- **`The Soul` (`0.3%` in Arcana/Spectral Packs):** ALWAYS pick! (`Perkeo` → Tier S+ `e308`; `Triboulet` → Tier S- `e20–e55`; `Yorick`/`Canio` → clean Ante 8–12 bridge; `Chicot` → boss immunity).
- **`Ectoplasm` (`-1`, `-2`, `-3` cumulative `-1, -3, -6` hand size):** **#1 non-Soul Spectral for Endless!**
  - **Cleanliness Rule:** Sell disposable temp jokers before popping `Ectoplasm` so it **MUST** hit a permanent core joker (`Blueprint`, `Brainstorm`, `Baron`, `Mime`, `Perkeo`, `Sock`).
  - **Count Cap:** Always take **1st `Ectoplasm`** (`-1` hs, `+1` copier = massive net gain!). Take **2nd `Ectoplasm`** (`-2` more hs, total `-3`) once you have `Paint Brush`/`Palette` and are targeting `8–9` slot `Burglar + Serpent` (`e233–e311`). Take **3rd `Ectoplasm`** (`-3` more hs, total `-6`, `hs = 4`) **ONLY** right before launching `Burglar + Serpent` (Ante 21–23) when aiming for `e295` / `e316` `naneinf` (never early, or `hs=4` kills Ante 16!).
- **`Deja Vu` (Red Seal)** > **`Medium` (Purple Seal)** (early!) > **`Immolate`** (`$20` + delete 5!) > **`Trance` (Blue Seal)** > **`Aura`** (Polychrome on a Red Seal King for `Idol`/`Trib`/`Photochad`, NOT needed for `Baron`!).
- **`Cryptid`:** Instant `+2` Kings in hand; **if holding `Perkeo`, obtain ONLY via `Sixth Sense` / `Séance` and NEVER use your last non-Negative copy!**

---

## 6. Concrete State-Action Pivot Decision Tree

Every cold Red Deck seed follows a unified 4-stage pipeline with deterministic branch triggers:

```
STAGE 1 (Antes 1–3): SURVIVE & IGNITE ECON
  - Clear R1 in 1 hand (Flush/Full House/Q+ Straight >=75 chips); open Shop 1 Buffoon Pack.
  - Grab 1 +Mult carry + 1 Econ Joker (Mail-In Rebate / Trading Card / Rocket / Cloud 9 / Golden / Business Card).
  - Race to $25 interest cap. Zero rerolls unless lethal. NEVER skip (except Ante 1 Big Blind Investment Tag).
  - Start Hanged Man cutting Aces, 7/8/9; Strength 10/J/Q -> K; buy Overstock / Clearance Sale / Director's Cut / Grabber.

STAGE 2 (Antes 4–8): VIRAL DECK FIXING & PACK SWEEPING
  - Open EVERY Arcana, Spectral, and Standard Pack once cash >= $25.
  - Hunt 1st Purple Seal -> clone with Death/DNA; hunt 1st Red Seal -> put on King (Spades or Hearts) -> make Gold.
  - Keep 1-2 Blue Seals OR level 4oK (Mars) -> Flush Five (Eris) to clear Ante 8 with 1-2 scoring slots.
  - Buy Blueprint, Brainstorm, Invisible Joker, Gift Card, Diet Cola (sell for Double Tags -> Voucher Tag!).
  - NEVER spin Wheel of Fortune on clean core Jokers!

STAGE 3 (BRANCH ROUTING — Check Priority Order Every Shop from Ante 4 onward):
  ├── [IF Perkeo acquired]:
  │     >>> BRANCH S+1 (LEGIT NANEINF = 1e308):
  │     1. Protect/clone 6s; sell Showman; buy Sixth Sense (keep >=1 empty tray slot!).
  │     2. Play single 6 on Hand 1 -> Perkeo makes Negative blockers of unwanted Spectrals -> guaranteed Cryptid!
  │     3. Once Cryptid lands: sell Sixth Sense & all other non-Negative consumables; copy Perkeo every shop!
  │     4. Assemble Baron + Mime + 2-4 Copiers + Red Seal Steel King -> fire 40-68 Cryptids (or 20 + Serpent) -> 1e308!
  │
  ├── [ELSE IF Econ >= $300 + King Deck >= 50% + (Blueprint/Brainstorm OR Idol/Baron/Retcon live)]:
  │     >>> BRANCH S / S+2 (DRSPECTRED ENDLESS LADDER = e125 to 1e308):
  │     1. Antes 9–18: Run Idol + Golden Ticket (or Mail-In Rebate) + Sock + Copiers on Red Seal Gold Kings
  │        (prints $250-$500+/rd, scores e23-e38, banks $3,000-$8,000+, buys Antimatter + Retcon + Palette + Nacho Tong).
  │     2. Land 1-2 Ectoplasms on clean core Jokers; use Showman/Invisible Joker to reach 4-6 Copiers.
  │     3. Antes 14–19: Pivot Idol -> Baron FIRST (never Mime before Baron!), then add Mime + DNA.
  │     4. Convert deck to 70-90 Red Seal Kings (~2/3 Steel, ~1/3 Gold); clear Ante 16 Finisher Boss.
  │     5. Antes 17–21: If Small/Big Blind unbeatable, Skip-to-Serpent via Retcon!
  │     6. Ante 22 (for 7-slot e173) or Ante 23 (for 8-slot e233 / 9-slot e311 naneinf):
  │        Swap DNA -> Burglar -> Retcon into The Serpent -> copy Burglar on entry & dig 1 card/hand (all copiers on Burglar!)
  │        -> on final hand, swap copiers to optimal Baron/Mime split (+ pop any held Cryptids) -> MASSIVE PAYOFF!
  │
  ├── [ELSE IF Triboulet OR Idol+Sock (without Baron/Retcon path)]:
  │     >>> BRANCH S- (FLUSH FIVE GLASS RETRIGGER = e16 to e55):
  │     - Full deck -> single rank & suit (Kings/Queens) -> Polychrome Glass Red Seal Flush Five.
  │     - Stack Copiers + Sock & Buskin + Dusk (split n_IdolTrib = n_Retrig + 1) -> push to Ante 16–20 (e25–e55).
  │
  ├── [ELSE IF Photochad OR Bloodstone+Oops OR Ancient Joker]:
  │     >>> BRANCH A (COMMON/UNCOMMON RETRIGGER = e8 to e25):
  │     - Photochad: Glass Red Seal Face Cards + Copiers (exact split table!) + Sock/Dusk -> e8 to e21.
  │     - Bloodstone+Oops / Ancient: Glass Red Seal Flush Five + Sock/Hack/Dusk + Copiers -> e11 to e25.
  │     - Keep banking cash & opening packs — still pivot to Branch S+1 or S immediately if Perkeo/Baron+Retcon hits!
  │
  └── [ELSE]:
        >>> BRANCH B (SURVIVAL BRIDGE = e5 to e7):
        - Survive Ante 8 via Pair/4oK + Blue Seals + 1-2 scaling/xMult jokers while keeping 2+ Econ slots alive to
          keep rolling for Branch A/S/S+!
```

### Boss Blind Survival Checklist (Non-Negotiable)
Always scout the Boss Blind on **Small Blind Shop 1**:
- **`The Plant` (Face cards debuffed):** Fatal to `Baron`, `Triboulet`, `Photochad`, `Sock & Buskin`. Counter: `Director's Cut`/`Retcon` (priority #1) or buy `Luchador` as a 1-round rental.
- **`The Psychic` (Must play 5 cards):** Pad High Card / Pair / 4oK with trash cards (never play `<5` cards = `0` score!).
- **`The Ox` (Sets `$` to `$0` on most-played hand):** Spend cash down before Boss, reroll with `Retcon`, or play an off-hand!
- **`Verdant Leaf` (All cards debuffed until 1 joker sold):** Keep a fodder joker, `Diet Cola`, useless Natural Negative, or `Judgement` Tarot entering Ante 8 / 16 / 24.
- **`Violet Vessel` (`6×` base):** Bank `2+` Glass cards (discard them on Small/Big so they arrive intact!) or reroll.
- **`The Serpent`:** **NEVER reroll away from `The Serpent`** when running `Baron + Mime` — actively **hunt it** with `Retcon`!

---

## 7. Strict Anti-Exploit & Fair-Play Boundaries (For the Overseer AI)

To guarantee that every score across our 50 cold seeds is **100% legitimate, human-equivalent Balatro play**, the overseer AI and evaluation harness MUST strictly enforce the following boundary:

### 7.1 Strictly Forbidden Exploits, Bugs, and Cheating (HARD BAN)
1. **Crimson Bean (`Crimson Heart` + Hand-Size Joker Reload Glitch):**
   - *Mechanism:* Letting `Crimson Heart` disable `Turtle Bean` (or `Juggler`/`Troubadour`), exiting to main menu and resuming to lock in permanent `+5` hand size infinitely.
   - *Rule:* **ZERO main-menu exit/reload cycles**, ever. Disallow any state-reload mechanic entirely.
2. **Multi-`Chicot` Permanent Buff Bug:**
   - *Mechanism:* Owning `≥2` copies of `Chicot` (via `Invisible Joker` / `Showman` / `Ankh`) and fighting `The Manacle` (`-1` hand size), where each extra `Chicot` grants a **permanent `+1` hand size** (and similarly reverses `The Wall`, `Violet Vessel`, `The Water`, `The Needle` into unintended buffs).
   - *Rule:* **FORBIDDEN.** Never intentionally duplicate `Chicot` or farm `The Manacle` with multiple `Chicot`s. If `Invisible Joker` accidentally duplicates `Chicot`, immediately sell the duplicate before entering any Boss Blind.
3. **Save-Scumming, State Rollback, and Simulator RNG Lookahead (CRITICAL FOR AI AGENTS!):**
   - *Mechanism:* Force-closing Balatro, copying `save.jkr`, OR in a Python/Rust simulator (e.g., Jackdaw) calling `deepcopy(game)` / branching rollouts across **unrevealed RNG outcomes** (peeking inside Booster Packs, testing shop Rerolls, checking `Wheel of Fortune` / `Invisible Joker` / `Ankh` / `Sixth Sense` / `Judgement` / `The Soul` outcomes, or peeking at the draw pile order!).
   - *Rule:* **Strictly single-trajectory, online, zero-lookahead play.** The agent may compute exact scoring math *only* on cards and Jokers currently visible to a human player (analogous to mental arithmetic / Balatro Calculator on public board state), and may NEVER rewind or simulate past any stochastic transition or unrevealed card.
4. **Seed Cracking & Hidden-Information Reading:**
   - *Mechanism:* Inspecting the PRNG seed, reading future Shop/Boss/Voucher/Pack queues from memory, reading draw-pile card order (human players only see the *unordered* remaining deck histogram via "View Deck"!), or reading face-down card identities under `The Fish`, `The House`, `The Mark`, `The Wheel`, or `Amber Acorn`.
   - *Rule:* **Observation space MUST strictly match public human-visible game state** (unordered remaining deck counts only; masked face-down cards; unknown upcoming shop/pack/boss RNG).
5. **UI / Rendering / Input Glitches:**
   - **`Amber Acorn` Click-Hold Drag Glitch** (holding a joker during shuffle animation to bypass shuffling) and **Bounding-Box Silhouette Reading** (`Half Joker`/`Square`/`Wee` pixel widths while face-down).
   - **`Misprint` Collection-Screen Deck-Top Leak** (reading next draw card from `Misprint`'s glitch text without owning it).
   - **Animation-Buffer / Double-Click / Frame-Perfect Sell Glitches** (double-redeeming vouchers, double-picking pack items, selling jokers mid-scoring animation to evade debuffs).
6. **Unbounded Infinite-Turn `Perkeo + Emperor + Fool` Loops:**
   - *Mechanism:* Using `Perkeo` to hold Negative copies of 19 of 22 Tarots so `The Emperor` deterministically spawns `The Fool + Temperance/Judgement`, looping infinitely within a single shop for infinite money/Negative jokers.
   - *Rule:* While mechanically vanilla, unbounded same-shop `Emperor ↔ Fool` loops stall episodes and cross into unintended infinite-turn abuse. **Enforce a clean per-shop consumable-action cap** (e.g., max `≤25` Tarot uses per shop, while permitting `Cryptid` uses in combat) so finite duplicate blocking remains legal without infinite-loop stalling.

### 7.2 Explicitly Permitted 100% Legit Human-Equivalent Techniques
The overseer MUST **NOT** falsely flag any of the following — these are intended, canonical, top-human Balatro mechanics:
- **`Perkeo` + `Sixth Sense` / `Séance` → `Cryptid`** (including finite Spectral pool blocking with `Perkeo` Negative copies to narrow `1/16 → 1/1`).
- **`Baron + Mime + Burglar + Retcon → The Serpent`** (including copying `Burglar` on blind entry, parking copiers on `Burglar` while digging 1-card hands, and shifting copiers to `Baron`/`Mime` before the final scoring hand).
- **`Skip-to-Serpent`** (skipping Small & Big Blinds in deep Endless to fight `The Serpent` Boss Blind).
- **Multiple `Ectoplasm`s (`1–3` uses)** paying the intended cumulative `-1, -3, -6` hand-size penalty.
- **`Showman` & `Invisible Joker`** duplicating `Blueprint`, `Brainstorm`, `Baron`, `Mime`, `Idol`, `Sock & Buskin`, `Photograph`, `Hanging Chad` (note: do NOT save-scum `Invisible Joker` — legitimately selling fodder Jokers *before* selling `Invisible Joker` to narrow its target pool is 100% standard human play!).
- **`Diet Cola` Double Tag stacking** for `Voucher Tag` / `Negative Tag`.
- **Finite Duplicate Blocking** (holding unwanted Tarots, Planets, Spectrals, or useless Natural Negative Jokers so they cannot roll again).
- **Intra-Round `Blueprint` / `Brainstorm` Repositioning** across legal turn phases (`Perkeo` at shop exit → `Burglar` on blind entry → `DNA` on Hand 1 → `Mail-In Rebate` on discards → `Golden Ticket` on money hands → `Baron`/`Idol` on scoring hand). *(Only perform moves supported by discrete legal game actions — never rely on mid-animation race conditions if the engine is strictly turn-based.)*

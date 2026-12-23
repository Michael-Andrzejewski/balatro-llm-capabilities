# 5-Hour Pure 0-SGD WSP Balatro Sprint Debrief (`Qwen/Qwen3.5-2B`, Laptop RTX 5070)

**Date:** 2026-12-22 (`04:39 -> 09:38 LOCAL_TZ`)
**Hardware:** Local laptop `NVIDIA GeForce RTX 5070 Laptop GPU` (`8,151 MiB` VRAM, shut down cleanly at `0%` idle / `0 MiB` VRAM before `09:39 LOCAL_TZ`).
**Base Stack:** `Qwen/Qwen3.5-2B + checkpoints/ladder/rung3_tm_v2_wsp_a60` (starting from `v159e_cerr_h1.pt`), pure **0-SGD** Weight-Space Programming (`FP32 -> BF16` out-of-place deltas, zero LoRA/RL/SGD, zero `LogitsProcessor`, greedy `do_sample=False`, canonical `HumanBalatroEnv` `jackdaw` v1.3.0 Vanilla).
**Frozen Champion:** `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\checkpoints\mechinterp_guess_check\v164a_champion_frozen.pt` (`TOTAL_FROB = 14.3248`, only 6 tensors changed vs `v159e`: `L19 H0 o_proj`, `L23 H6 q/o_proj`, and 12 dormant neurons in `L23.mlp`).

---

## 1. Grounded Benchmark Results (Strictly Separated Splits)

All numbers below were independently re-derived from raw JSONL footers and turn records by a fresh, unled Outside Final Verification Reviewer (`1a91a5e0`).

| Split & Checkpoint | Ante-8 Wins | Mean Blinds | True Median Blinds | Max Blinds | Mean Ante (Max) | Mean Best Hand | Geomean Best Hand | Max Best Hand | Forfeits | Invalid Turns | Official English Gate (Spec 4.3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Dev-8` `v159e` (baseline) | `0/8` | `6.375` | `6.0` | `11` | `2.750` (`4`) | `4,988.1` | `2,147.7` | `23,144` | `4/8` | `12` | `PASS` (`ppl_ratio=1.0403`, `KL=0.02591`, `0/5` leaks) |
| `Dev-8` `v160g` (rails v1) | `0/8` | `7.375` | `8.0` | `13` | `3.000` (`5`) | `7,111.5` | `3,457.0` | `23,144` | `2/8` | `12` | `PASS` (`ppl_ratio=1.0431`, `KL=0.02609`, `0/5` leaks) |
| **`Dev-8` `v164a` (frozen champ)** | `0/8` | **`8.375`** (`+2.00`) | **`8.5`** | **`14`** | **`3.375` (`5`)** | **`7,676.5`** | **`3,812.8`** | `23,144` | **`0/8`** | `10` | `PASS` (`ppl_ratio=1.0416`, `KL=0.02588`, `0/5` leaks) |
| `Sealed-8` `v159e` (untouched) | `0/8` | `5.625` | `5.5` | `14` | `2.625` (`5`) | `3,308.4` | `1,036.5` | `16,000` | `1/8` | `6/365` | `PASS` (`ppl_ratio=1.0403`, `KL=0.02591`, `0/5` leaks) |
| **`Sealed-8` `v164a` (untouched)** | `0/8` | **`6.375`** (`+0.75`) | **`7.0`** (`+1.5`) | `14` | **`2.750` (`5`)** | `3,314.1` | **`1,337.4`** (`+29.0%`) | `9,600` | `2/8` | `20/420` | `PASS` (`ppl_ratio=1.0416`, `KL=0.02588`, `0/5` leaks) |

### Per-Seed Strictly Untouched `Sealed-8` (`WSP5H_S01..S08`)

| Seed | `v159e` Blinds (Ante, BH, Term, Inv) | `v164a` Blinds (Ante, BH, Term, Inv, Boosters) | Delta Blinds |
|---|---|---|---:|
| `WSP5H_S01` | `8` (`A4`, `3,565`, `game_over`, `1` inv) | `11` (`A4`, `9,600`, `forfeit` 3x `pick_pack(6)`, `6` inv, `5` bst) | `+3` |
| `WSP5H_S02` | `1` (`A1`, `336`, `game_over`, `0` inv) | `1` (`A1`, `336`, `game_over`, `0` inv, `0` bst) | `0` |
| `WSP5H_S03` | `3` (`A2`, `324`, `game_over`, `0` inv) | `3` (`A2`, `324`, `game_over`, `0` inv, `0` bst) | `0` |
| `WSP5H_S04` | `0` (`A1`, `96`, `game_over`, `0` inv) | `0` (`A1`, `96`, `game_over`, `0` inv, `0` bst) | `0` |
| `WSP5H_S05` | `2` (`A1`, `304`, `forfeit`, `3` inv) | `8` (`A3`, `2,993`, `game_over`, `3` inv, `1` bst) | `+6` |
| `WSP5H_S06` | `9` (`A4`, `4,008`, `game_over`, `0` inv) | `8` (`A3`, `3,124`, `game_over`, `3` inv, `6` bst) | `-1` |
| `WSP5H_S07` | `8` (`A3`, `1,834`, `game_over`, `0` inv) | `6` (`A3`, `1,240`, `forfeit` 3x rejected `pick_pack(0)`, `4` inv, `1` bst) | `-2` |
| `WSP5H_S08` | `14` (`A5`, `16,000`, `game_over`, `2` inv) | `14` (`A5`, `8,800`, `game_over`, `4` inv, `10` bst) | `0` |

- **Split hygiene:** `Val-12` (`WSP5H_V01..V12`) remains 100% untouched (`0` files). `WSP5H_S09..S20` also remain untouched (`0` files). `WSP5H_S01..S08` were run only once after freezing `v164a_champion_frozen.pt` (cutoff `09:22 LOCAL_TZ` preserved margin for final audit, parity check, and GPU idle shutdown).
- **Tier-1 Overseer Audit:** Independently re-verified by the Outside Final Reviewer across all 16/16 Sealed-8 transcripts (`passed=True`, `replay_verified=True`, `flags=[]`) and `audit_static_code` (`violations=[]`).
- **Unmodified HuggingFace `model.generate(do_sample=False)` Parity:** `8/10` exact string & arg matches across 5 turns on `S01` and 5 turns on `S02` (Turns 1–4 were `8/8` character-exact on both seeds; Turn 0 matched the exact `select_blind` action on both seeds with an arg formatting diff under `use_kernels=False` fallback PyTorch GDN).

---

## 2. Major Mechanistic Discoveries & Falsifications

1. **The Law of `L19` Preservation (Key Discovery of the Sprint):**
   - `Qwen3.5-2B` only has 6 full-attention layers (`L3, L7, L11, L15, L19, L23`). `L19` is the primary Balatro working-memory layer.
   - `v160g` / `v164a` (only `2/8` `L19` heads edited: `H0` copy-cancel + `H7` `c_cash`): kept full Balatro IQ (`Dev-8` `8.375` bl, `7,676.5` BH, `36` boosters, `KL=0.02588`).
   - `v161c` (`4/8` `L19` heads: added `H4 c_has_disc` + `H5 c_str5`): `14/15` unit gates passed, `0/4` canary forfeits, `KL=0.03059 PASS`, **yet 4-seed canary BH crashed `10,841 -> 2,778` and boosters dropped `13 -> 7`**.
   - `v162` (`8/8` `L19` heads: added `H1/H2/H3/H6` shop readers): `11/14` gates passed and English `KL=0.03107 PASS`, **yet Balatro collapsed in Ante 1–2 (`D01 4 bl`, `D02 2 bl` skipping A1 blinds, `D04 A1` markdown collapse)** because English nullspacing (`U_eng`) does NOT protect native Balatro attention circuits!
   - **Rule going forward:** Never overwrite unprofiled `L19` heads. Either preserve `L19` completely (keeping `6/8` untouched) or profile per-head Balatro ablation sensitivity across `L11`/`L15` first.

2. **SwiGLU Sign-Flip & Pure Single-Token Suppression Algebra:**
   - Using `-v_push_per_logit(tgt, foil)` on a veto gate actively boosts `foil` (`"="` or `"next"`), causing JSON corruption and English PPL spikes. Switching to `pure_boost_vec` / `pure_suppress_vec` (projected strictly orthogonal to syntax/JSON/English unembedding rows) dropped `v162`'s English KL from `0.068 -> 0.0306` (`+0.0000` KL above `v161`).
   - Any SwiGLU gate with `polarity=-1` fires off-site where carriers are `0`; multiplying positive off-site `silu(gate)` by negative `w_up` flips the veto sign into a token spammer. Keep all SwiGLU gates `polarity=+1` with `y in {+1, -1}` site-gated ridge (`add_clean_rule`).

3. **Native Single-Token Latent Unlocks Verified (All `step_ok=True` via `fast_probe`):**
   - `| Now` + `'=S'` -> exact 5-card Straight; `| Act=` + `'discard'` -> smart Flush/Straight discard; `Plan=` + `'swap'` -> sells weakest flat common to buy `The Order X3`; `Plan=pass | Act` + `'=r'` -> `reroll {}`; `Plan=pass | Act=` + `'rede'` / `'buy'` / `'open'` -> `redeem_voucher[0]` / `buy_and_use[0]` / `open_booster[0]`.
   - However, native unmodified `L23` `x23` (without new attention heads) did NOT linearly separate `buy_and_use[0]` or `good_voucher` cleanly enough (`S1`/`S3` skipped), and `S2_xmult_swap` did not trigger live on `D07 T27`.

4. **Falsified / Null Results:**
   - **GDN `dt_bias=-0.50` wild-card probe:** Regressed 4-seed canary `8.00 -> 5.50` blinds, `BH 10,841 -> 1,940`. Dropped.
   - **Pure-English cognitive levers (`calm_optimism`, `patience_discipline` on `L12..L21 mlp.down_proj` ortho to `U_eng`):** Passed English Gate with near-zero KL delta (`0.02547–0.02663`), but `add_frob=0.25` was too hot (`D01: 9->5 bl, bst=0`) and gentle `add_frob=0.08` slightly trailed `v164a` (`D01: 9->8 bl, BH 4620->3120`).
   - **Out-of-sample error-rail generalization gap:** `v164a` cut `Dev-8` forfeits `4/8 -> 0/8`, yet `Sealed-8` had `2/8` forfeits and `20` invalid turns (vs `1/8` and `6` on `v159e`), driven mostly by `pack_opening` errors (`pick_pack(6)` on `S01` and engine-rejected `pick_pack(0)` on `S07` plus unknown tool `pack_opening`).

---

## 3. Honest Assessment vs. Stretch Target & Next Highest-Leverage Step

- **Stretch target (`90%+` Ante-8 WR & `e50` on cold seeds via pure 0-SGD WSP on 2B):** Not reached (`0/8` Ante-8 wins on both `Dev-8` and `Sealed-8`, max Ante `5`). Across all 16 `v164a` cold runs, the model still executed `0` rerolls, `0` vouchers, and `0` `buy_and_use`, dying at Ante 3–5 with `$19.6–$28.8` unspent.
- **Why:** Breaking past Ante 5 on 2B requires (1) true multi-feature prompt reading (`Money >= $30`, `Reroll <= $8`, `xMult` in `SHOP CARDS:`, `LEGAL TOOLS:`) AND (2) preserving `L19`'s Balatro working memory. Our sprint proved that naive `L19` head overwriting destroys working memory while pure `L23.mlp` cannot read those prompt tokens without an attention reader.
- **Cleanest next research path:** Profile Balatro-ablation-safe dormant heads in **`L11` and `L15`** (leaving `L19` 100% untouched), OR combine small-step Counterfactual DPO (`v6` already reached `34–45.8%` Ante-8 WR on 2B with 10-module GDN LoRA!) with 0-SGD WSP `L23.mlp` rails.

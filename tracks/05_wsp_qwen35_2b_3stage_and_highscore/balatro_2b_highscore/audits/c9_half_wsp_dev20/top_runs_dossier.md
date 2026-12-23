# Overseer-AI Compliance & High-Score Dossier: `c9_half_wsp_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.802000e+2` (log10: `2.681`)
- **Geometric Mean Best Hand:** `1.775492e+2` (mean log10: `2.249`)
- **Max Best Hand:** `3680` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.30` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70012` | 1 | 3 | No | `3,680` | No | **PASS** | `6a56fa9dcf50` |
| 2 | `BHS70001` | 1 | 4 | No | `3,150` | Yes | **PASS** | `92f65321d89a` |
| 3 | `BHS70017` | 1 | 2 | No | `520` | Yes | **PASS** | `31689d509611` |
| 4 | `BHS70013` | 1 | 1 | No | `316` | Yes | **PASS** | `287842b4a362` |
| 5 | `BHS70010` | 1 | 1 | No | `264` | Yes | **PASS** | `c3906ee23d80` |

## 3.1 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3680` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `6a56fa9dcf50c21a0a23287d36d09a8d0f4570d78350292486604cb0b9ee6a7c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | The Arm | - | - | `2,400` |
| 3 | - | - | - | `3,680` |

### Peak-Hand Turn Snapshot (Turn `45`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `115.0 x 32.0 = 3680`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/3,000 | BestHand: 2,400
ACTIVE BLIND: Big Blind (3,000)
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] AH | [1] KH(Gold) | [2] QH(Glass) | [3] QD | [4] 10D | [5] 8S | [6] 6C | [7] 4D
DECK (42/50 left): S:11 H:10 C:10 D:11 | Ranks: A:2 K:3 Q:2 J:4 10:3 9:4 8:3 7:4 6:2 5:4 4:3 3:4 2:4
DECK MODS: Enh:Glass:1,Steel:1 | Special:[Glass Q:1,Steel K:1]
HAND LEVELS: Pair Lv2(25x3,p:8), High Card Lv2(15x2,p:2), Two Pair Lv2(40x3,p:0), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (103 x 11 = 1,133)
HUD: selecting_hand | A3 | $4 | H:4 D:4 | 0/3,000 | Boss:The Fish | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3150` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `92f65321d89a89342839099eb260aad9cc6c850d5088df28d4191492aeb21d02`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `880` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `936` |
| 3 | The Hook | Egg | - | `3,150` |
| 4 | - | - | - | `2,996` |

### Peak-Hand Turn Snapshot (Turn `52`, Ante `3`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Pair` -> `150.0 x 21.0 = 3150`
- **Jokers:** `Jolly Joker, Space Joker, Mail-In Rebate, Supernova, Egg`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $6 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/4,000 | BestHand: 1,560
ACTIVE BLIND: The Hook (4,000): Discards 2 random cards per hand played
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Space Joker - 1 in 4 chance to upgrade level of played poker hand [sell:$2]
  [2] Mail-In Rebate (target:9) - Earn $5 for each discarded card of active rank [sell:$2]
  [3] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Egg - Gains $3 of sell value at end of round [sell:$8]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] JD(Bonus) | [1] JD(Bonus) | [2] 10D | [3] 9S | [4] 9D | [5] 5C | [6] 2H | [7] 2D
DECK (44/52 left): S:11 H:12 C:12 D:9 | Ranks: A:4 K:4 Q:4 J:2 10:3 9:2 8:4 7:4 6:4 5:3 4:4 3:4 2:2
DECK MODS: Enh:Mult:2,Bonus:1 | Special:[Bonus 10:1,Mult A:1,Mult J:1]
HAND LEVELS: Pair Lv5(70x6,p:6), Four of a Kind Lv2(90x10,p:0), Two Pair Lv1(20x2,p:5), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (78 x 20 = 1,560)
HUD: selecting_hand | A3 | $6 | H:4 D:4 | 0/4,000 | Boss:The Hook | Jokers:Jolly Joker,Space Joker,Mail-In Rebate,Supernova,Egg
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `520` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `31689d509611f1f7aef02753127f1d50a66e500a0cb1393d176b6ba6535b5090`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Supernova | - | `315` |
| 2 | - | Hanging Chad | - | `520` |

### Peak-Hand Turn Snapshot (Turn `25`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `65.0 x 8.0 = 520`
- **Jokers:** `Supernova, Hanging Chad`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 360/800 | BestHand: 315
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] QH | [1] QD | [2] JS | [3] 8S | [4] 7S | [5] 6D | [6] 4H | [7] 3H
DECK (35/52 left): S:6 H:10 C:11 D:8 | Ranks: A:5 K:2 Q:3 J:2 10:3 9:4 8:3 7:2 6:2 5:1 4:3 3:3 2:2
HAND LEVELS: Pair Lv2(25x3,p:4), High Card Lv1(5x1,p:3), Three of a Kind Lv1(30x3,p:3), Two Pair Lv1(20x2,p:3) | MostPlayed:Pair
LAST PLAY: Two Pair (44 x 5 = 220)
HUD: selecting_hand | A2 | $1 | H:2 D:4 | 360/800 | Boss:The Psychic | Jokers:Supernova,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `316` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `287842b4a362a98d68fca1616dfd8d863c1f2b45030184646f56c2bb02688b43`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Splash, Swashbuckler | - | `316` |

### Peak-Hand Turn Snapshot (Turn `1`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `79.0 x 4.0 = 316`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] 10D | [2] 9S | [3] 9H | [4] 9D | [5] 6S | [6] 6H | [7] 3C
DECK (44/52 left): S:10 H:11 C:12 D:11 | Ranks: A:3 K:4 Q:4 J:4 10:3 9:1 8:4 7:4 6:2 5:4 4:4 3:3 2:4
HUD: selecting_hand | A1 | $4 | H:4 D:4 | 0/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70010` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `264` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `c3906ee23d80f9984adf2e20ea5c059c891340653742a66338c56e14e0f5778c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Red Card | - | `264` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `66.0 x 4.0 = 264`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 118/300 | BestHand: 88
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] QC | [1] QD | [2] 5D | [3] 4H | [4] 2S | [5] 2H | [6] 2C | [7] 2D
DECK (30/52 left): S:9 H:8 C:8 D:5 | Ranks: A:4 K:3 Q:1 J:2 10:3 9:3 8:3 7:1 6:3 5:1 4:3 3:3
HAND LEVELS: High Card Lv1(5x1,p:2), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A1 | $4 | H:1 D:4 | 118/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,6]}}
</tool_call>
```


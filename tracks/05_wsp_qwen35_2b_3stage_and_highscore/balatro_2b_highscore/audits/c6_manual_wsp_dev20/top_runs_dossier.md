# Overseer-AI Compliance & High-Score Dossier: `c6_manual_wsp_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.035500e+2` (log10: `2.702`)
- **Geometric Mean Best Hand:** `1.632453e+2` (mean log10: `2.213`)
- **Max Best Hand:** `4816` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.30` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70001` | 1 | 4 | No | `4,816` | Yes | **PASS** | `6d784b26b884` |
| 2 | `BHS70012` | 1 | 3 | No | `2,370` | No | **PASS** | `5f2435e47cc4` |
| 3 | `BHS70014` | 1 | 2 | No | `780` | Yes | **PASS** | `b0639be4b3a3` |
| 4 | `BHS70013` | 1 | 1 | No | `284` | Yes | **PASS** | `7f09269717f4` |
| 5 | `BHS70007` | 1 | 1 | No | `264` | Yes | **PASS** | `002a9b9ba51b` |

## 3.1 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `4816` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `6d784b26b884ad5b2467e2e593547047c8e8bc2bf0b93e66172c10fb9582e7e8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `880` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, To Do List, Supernova | - | `900` |
| 3 | The Hook | Diet Cola | - | `3,002` |
| 4 | The Wheel | Mail-In Rebate | Reroll Surplus | `4,816` |

### Peak-Hand Turn Snapshot (Turn `75`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `172.0 x 28.0 = 4816`
- **Jokers:** `Jolly Joker, Space Joker, To Do List, Supernova, Mail-In Rebate`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/7,500 | BestHand: 3,002
ACTIVE BLIND: Big Blind (7,500)
TAGS: Double Tag (Gives a copy of the next selected Tag (excluding Double Tag))
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Space Joker - 1 in 4 chance to upgrade level of played poker hand [sell:$2]
  [2] To Do List (hand:Two Pair) - Earn $4 if played hand matches active poker hand [sell:$2]
  [3] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Mail-In Rebate (target:3) - Earn $5 for each discarded card of active rank [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AS | [1] AD | [2] QD | [3] JC(Mult) | [4] JD(Bonus) | [5] 10H | [6] 5C | [7] 3S
DECK (45/53 left): S:10 H:12 C:12 D:11 | Ranks: A:2 K:4 Q:3 J:3 10:3 9:4 8:4 7:4 6:4 5:3 4:4 3:3 2:4
DECK MODS: Enh:Mult:2,Bonus:2,Glass:1 | Seals:GoldSeal:1 | Special:[Glass K:1,Mult A:1,GoldSeal Mult J:1,Bonus J:1]
HAND LEVELS: Two Pair Lv5(100x6,p:9), Pair Lv3(40x4,p:6), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:3), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (62 x 22 = 1,364)
HUD: selecting_hand | A4 | $3 | H:4 D:4 | 0/7,500 | Boss:The Wheel | Jokers:Jolly Joker,Space Joker,To Do List,Supernova,Mail-In Rebate
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2370` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `5f2435e47cc434a52780f8f804d5719e43b83899fd837944d8f931006d936cbc`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | The Arm | - | - | `2,370` |
| 3 | - | - | - | `1,610` |

### Peak-Hand Turn Snapshot (Turn `32`, Ante `2`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Full House` -> `158.0 x 15.0 = 2370`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,600 | BestHand: 1,000
ACTIVE BLIND: The Arm (1,600): Decreases level of played poker hand
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card (now:+3M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AD | [1] KS | [2] KC | [3] KD | [4] QD | [5] 9H | [6] 9C | [7] 6D
DECK (42/50 left): S:11 H:12 C:10 D:9 | Ranks: A:2 K:1 Q:3 J:4 10:4 9:2 8:4 7:4 6:2 5:4 4:4 3:4 2:4
DECK MODS: Enh:Glass:1 | Special:[Glass J:1]
HAND LEVELS: Straight Lv2(60x7,p:0), Pair Lv1(10x2,p:7), High Card Lv1(5x1,p:2), Two Pair Lv1(20x2,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (96 x 10 = 960)
HUD: selecting_hand | A2 | $4 | H:4 D:4 | 0/1,600 | Boss:The Arm | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `780` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `b0639be4b3a3f1584ce7af9bca8d5fbc1138c9b9c444fe5118102b65fc2c76b5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Lusty Joker | - | `780` |
| 2 | - | - | - | `110` |

### Peak-Hand Turn Snapshot (Turn `17`, Ante `1`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Two Pair` -> `52.0 x 15.0 = 780`
- **Jokers:** `Smiley Face, Lusty Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 490/600 | BestHand: 360
ACTIVE BLIND: The Hook (600): Discards 2 random cards per hand played
JOKERS (2/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [1] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] QC | [1] JS | [2] JD | [3] 7H | [4] 6S | [5] 6H | [6] 4D | [7] 2H
DECK (23/52 left): S:8 H:7 C:5 D:3 | Ranks: A:2 K:2 Q:3 J:1 10:1 9:1 8:2 7:2 6:1 5:2 4:2 3:3 2:1
HAND LEVELS: Pair Lv1(10x2,p:5), Two Pair Lv1(20x2,p:3), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Pair (20 x 2 = 40)
HUD: selecting_hand | A1 | $3 | H:1 D:4 | 490/600 | Boss:The Hook | Jokers:Smiley Face,Lusty Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `284` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `7f09269717f4eddc94d1d16aab535e7d312708ef1967451a8a69c306d68040ef`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Splash, Swashbuckler | - | `284` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `71.0 x 4.0 = 284`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 231/300 | BestHand: 171
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] JD | [1] 8S | [2] 8D | [3] 5S | [4] 5H | [5] 5C | [6] 3H | [7] 3C
DECK (29/52 left): S:6 H:8 C:8 D:7 | Ranks: A:2 K:2 Q:2 J:3 10:2 9:1 8:1 7:4 6:1 5:1 4:4 3:2 2:4
HAND LEVELS: High Card Lv1(5x1,p:1), Pair Lv1(10x2,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Pair (22 x 2 = 44)
HUD: selecting_hand | A1 | $4 | H:1 D:4 | 231/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `264` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `002a9b9ba51b03febdf7fbcdd4bed98beb681a82eb056f1e8d48844be5cdb04c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Hanging Chad | - | `264` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `66.0 x 4.0 = 264`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 71/300 | BestHand: 40
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] 10S | [1] 10C | [2] 8D | [3] 7C | [4] 3C | [5] 2S | [6] 2H | [7] 2D
DECK (29/52 left): S:6 H:9 C:7 D:7 | Ranks: A:3 K:3 Q:2 J:3 9:2 8:1 7:3 6:4 5:2 4:2 3:3 2:1
HAND LEVELS: High Card Lv1(5x1,p:2), Pair Lv1(10x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (16 x 1 = 16)
HUD: selecting_hand | A1 | $4 | H:1 D:4 | 71/300 | Boss:The Club | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,6,7]}}
</tool_call>
```


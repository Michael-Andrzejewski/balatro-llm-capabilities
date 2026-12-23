# Overseer-AI Compliance & High-Score Dossier: `c8_zeroearly_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.017500e+2` (log10: `2.604`)
- **Geometric Mean Best Hand:** `1.589084e+2` (mean log10: `2.201`)
- **Max Best Hand:** `2844` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.25` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70012` | 1 | 3 | No | `2,844` | No | **PASS** | `598dc5768a5f` |
| 2 | `BHS70001` | 1 | 4 | No | `2,714` | Yes | **PASS** | `7f02e7d2e402` |
| 3 | `BHS70007` | 1 | 1 | No | `324` | Yes | **PASS** | `60e0b76ec8ad` |
| 4 | `BHS70013` | 1 | 1 | No | `316` | Yes | **PASS** | `984d14091773` |
| 5 | `BHS70010` | 1 | 1 | No | `264` | Yes | **PASS** | `7584221f2335` |

## 3.1 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2844` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `598dc5768a5fc1a4cc895cbff7dc7b46d0b6a9c288a683c3ed33e86ee2db2aa7`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | The Arm | - | - | `2,844` |
| 3 | - | - | - | `2,300` |

### Peak-Hand Turn Snapshot (Turn `33`, Ante `2`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Full House` -> `158.0 x 18.0 = 2844`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,600 | BestHand: 1,300
ACTIVE BLIND: The Arm (1,600): Decreases level of played poker hand
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card (now:+6M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AD | [1] KS | [2] KC | [3] KD | [4] QD | [5] 9H | [6] 9C | [7] 6D
DECK (42/50 left): S:11 H:12 C:10 D:9 | Ranks: A:2 K:1 Q:3 J:4 10:4 9:2 8:4 7:4 6:2 5:4 4:4 3:4 2:4
DECK MODS: Enh:Glass:1 | Special:[Glass J:1]
HAND LEVELS: Pair Lv1(10x2,p:5), High Card Lv1(5x1,p:3), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (100 x 13 = 1,300)
HUD: selecting_hand | A2 | $3 | H:4 D:4 | 0/1,600 | Boss:The Arm | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2714` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `7f02e7d2e40241b3eca0ee840fac2aabaa704bc37e9beb26d898884b42a60ce3`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `858` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, To Do List, Supernova | - | `880` |
| 3 | The Hook | - | - | `1,748` |
| 4 | The Wheel | - | - | `2,714` |

### Peak-Hand Turn Snapshot (Turn `68`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `118.0 x 23.0 = 2714`
- **Jokers:** `Jolly Joker, Space Joker, Mail-In Rebate, To Do List, Supernova`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 1,530/5,000 | BestHand: 1,748
ACTIVE BLIND: Small Blind (5,000)
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Space Joker - 1 in 4 chance to upgrade level of played poker hand [sell:$2]
  [2] Mail-In Rebate (target:4) - Earn $5 for each discarded card of active rank [sell:$2]
  [3] To Do List (hand:Straight Flush) - Earn $4 if played hand matches active poker hand [sell:$2]
  [4] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AS | [1] AC(Mult) | [2] KD | [3] 9H | [4] 8S | [5] 8D | [6] 6C | [7] 4C(Glass)
DECK (42/54 left): S:10 H:11 C:9 D:12 | Ranks: A:1 K:5 Q:3 J:4 10:4 9:3 8:2 7:4 6:3 5:2 4:3 3:4 2:4
DECK MODS: Enh:Steel:1,Mult:1,Bonus:1 | Special:[Steel J:1,Mult J:1,Bonus K:1]
HAND LEVELS: Pair Lv5(70x6,p:9), Two Pair Lv3(60x4,p:5), Flush Lv2(50x6,p:2), Four of a Kind Lv2(90x10,p:0), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Pair
LAST PLAY: Two Pair (90 x 17 = 1,530)
HUD: selecting_hand | A4 | $10 | H:3 D:4 | 1,530/5,000 | Boss:The Wheel | Jokers:Jolly Joker,Space Joker,Mail-In Rebate,To Do List,Supernova
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `324` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `60e0b76ec8ad70a4043732a12ce5614490ccf15d077bd463238b7c74045e2d55`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Hanging Chad, Castle | - | `324` |

### Peak-Hand Turn Snapshot (Turn `3`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `81.0 x 4.0 = 324`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 83/300 | BestHand: 68
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] KS | [2] QC | [3] JD | [4] 10D | [5] 9S | [6] 4C | [7] 3C
DECK (35/52 left): S:8 H:10 C:9 D:8 | Ranks: A:3 K:3 Q:2 J:3 10:2 9:2 8:3 7:4 6:4 5:2 4:2 3:3 2:2
HAND LEVELS: High Card Lv1(5x1,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (34 x 2 = 68)
HUD: selecting_hand | A1 | $4 | H:2 D:4 | 83/300 | Boss:The Club | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `316` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `984d1409177317c6149ea2c0bdaa0593ae89f777074f8a52c5a92048f74678b3`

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
- **Final State Hash:** `7584221f23352c82607254ad242fa6e296aebd083a8090a84aa5b86199c4b437`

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


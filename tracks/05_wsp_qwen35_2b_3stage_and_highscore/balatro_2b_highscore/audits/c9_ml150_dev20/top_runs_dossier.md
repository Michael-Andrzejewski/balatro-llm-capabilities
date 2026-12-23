# Overseer-AI Compliance & High-Score Dossier: `c9_ml150_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.328500e+2` (log10: `2.522`)
- **Geometric Mean Best Hand:** `1.798517e+2` (mean log10: `2.255`)
- **Max Best Hand:** `2400` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.15` | **Max Ante:** `2`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70012` | 1 | 2 | No | `2,400` | No | **PASS** | `7277590aa290` |
| 2 | `BHS70001` | 1 | 2 | No | `880` | Yes | **PASS** | `0c844589d0b2` |
| 3 | `BHS70018` | 1 | 1 | No | `730` | Yes | **PASS** | `1680b6ef8de0` |
| 4 | `BHS70017` | 1 | 2 | No | `385` | Yes | **PASS** | `91fd16d6b94b` |
| 5 | `BHS70013` | 1 | 1 | No | `316` | Yes | **PASS** | `777dc800961f` |

## 3.1 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2400` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `7277590aa290a586daba37742320147a74b6dea91622aaee90cca2ed3267fe25`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | - | - | - | `2,400` |

### Peak-Hand Turn Snapshot (Turn `23`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `100.0 x 24.0 = 2400`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $9 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,200 | BestHand: 1,000
ACTIVE BLIND: Big Blind (1,200)
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] AS | [1] KD | [2] QH(Glass) | [3] QC | [4] JC | [5] 7H | [6] 5C | [7] 4C
DECK (42/50 left): S:11 H:11 C:8 D:12 | Ranks: A:2 K:3 Q:2 J:3 10:4 9:4 8:4 7:3 6:3 5:3 4:3 3:4 2:4
HAND LEVELS: Pair Lv1(10x2,p:5), High Card Lv1(5x1,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (100 x 10 = 1,000)
HUD: selecting_hand | A2 | $9 | H:4 D:4 | 0/1,200 | Boss:The Arm | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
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
- **Replayed Best Hand:** `880` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `0c844589d0b2cc46663cb483ce82eae0203b8e9c4b0af6d7f88fc4010d50faf2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `880` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `876` |

### Peak-Hand Turn Snapshot (Turn `8`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `88.0 x 10.0 = 880`
- **Jokers:** `Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/450 | BestHand: 300
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: The Hierophant: none
HAND (8): [0] JD(Bonus) | [1] 10S(Bonus) | [2] 10D | [3] 9H | [4] 9C | [5] 8C | [6] 5D | [7] 4D
DECK (44/52 left): S:12 H:12 C:11 D:9 | Ranks: A:4 K:4 Q:4 J:3 10:2 9:2 8:3 7:4 6:4 5:3 4:3 3:4 2:4
HAND LEVELS: Flush Lv1(35x4,p:1) | MostPlayed:High Card
LAST PLAY: Flush (75 x 4 = 300)
HUD: selecting_hand | A1 | $3 | H:4 D:4 | 0/450 | Boss:The Club | Jokers:Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `730` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `1680b6ef8de0ca589cef3fe9e1bc614c7ede770bd58d26438d142e4eaf07b396`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Lusty Joker, Golden Joker | - | `730` |

### Peak-Hand Turn Snapshot (Turn `11`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `73.0 x 10.0 = 730`
- **Jokers:** `Lusty Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 390/450 | BestHand: 220
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] KC | [2] 7S | [3] 7H | [4] 7C | [5] 6H | [6] 6C | [7] 4H
DECK (36/52 left): S:11 H:8 C:8 D:9 | Ranks: A:3 K:3 Q:4 J:4 10:4 9:2 8:4 7:1 6:2 5:2 4:3 3:2 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:4), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (44 x 5 = 220)
HUD: selecting_hand | A1 | $2 | H:2 D:4 | 390/450 | Boss:The Goad | Jokers:Lusty Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `385` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `91fd16d6b94b5ab0f33af75347449d9569f6c2d19077fa9994da6a221c36236c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Supernova | - | `315` |
| 2 | - | Hanging Chad | - | `385` |

### Peak-Hand Turn Snapshot (Turn `25`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `55.0 x 7.0 = 385`
- **Jokers:** `Supernova, Hanging Chad`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 564/800 | BestHand: 315
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] KD | [1] QH | [2] JS | [3] 10S | [4] 5S | [5] 5C | [6] 5D | [7] 4H
DECK (38/52 left): S:7 H:11 C:11 D:9 | Ranks: A:5 K:2 Q:4 J:2 10:3 9:4 8:4 7:2 6:2 5:1 4:3 3:4 2:2
HAND LEVELS: Pair Lv2(25x3,p:5), Three of a Kind Lv1(30x3,p:3), Two Pair Lv1(20x2,p:3), High Card Lv1(5x1,p:2) | MostPlayed:Pair
LAST PLAY: Two Pair (60 x 5 = 300)
HUD: selecting_hand | A2 | $1 | H:2 D:4 | 564/800 | Boss:The Psychic | Jokers:Supernova,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `316` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `777dc800961f41f5047bb1218e3002876d849824d2c924d0568f5eda91cb1107`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Splash, Shoot the Moon | - | `316` |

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


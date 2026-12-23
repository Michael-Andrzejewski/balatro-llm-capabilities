# Overseer-AI Compliance & High-Score Dossier: `c7_manual_wsp_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.160000e+2` (log10: `2.500`)
- **Geometric Mean Best Hand:** `1.502818e+2` (mean log10: `2.177`)
- **Max Best Hand:** `2856` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.25` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70012` | 1 | 4 | No | `2,856` | Yes | **PASS** | `39fc95f59b44` |
| 2 | `BHS70001` | 1 | 2 | No | `900` | Yes | **PASS** | `18bc81efa05f` |
| 3 | `BHS70014` | 1 | 2 | No | `360` | Yes | **PASS** | `73b6a8eaf199` |
| 4 | `BHS70013` | 1 | 1 | No | `284` | Yes | **PASS** | `7619982902f8` |
| 5 | `BHS70007` | 1 | 1 | No | `264` | Yes | **PASS** | `002a9b9ba51b` |

## 3.1 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2856` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `39fc95f59b44c55569d8f485ff6c8e17401bcbc1099411fb29174aabe1eb2f7c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | The Arm | - | - | `2,844` |
| 3 | The Fish | - | - | `2,687` |
| 4 | - | - | - | `2,856` |

### Peak-Hand Turn Snapshot (Turn `63`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `136.0 x 21.0 = 2856`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 1,485/5,000 | BestHand: 2,844
ACTIVE BLIND: Small Blind (5,000)
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card (now:+9M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: The Chariot:
  [0] The Wheel of Fortune - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker (targets:0) [sell:$1]
HAND (8): [0] JC(Glass) | [1] 10H | [2] 10D | [3] 9H | [4] 3S | [5] 2S | [6] 2C | [7] 2D
DECK (27/50 left): S:8 H:8 C:4 D:7 | Ranks: A:3 K:2 Q:2 J:3 10:2 9:1 8:3 7:3 6:1 5:1 4:4 3:1 2:1
DECK MODS: Enh:Steel:1 | Seals:PurpleSeal:1 | Special:[Steel K:1,PurpleSeal Q:1]
HAND LEVELS: Pair Lv2(25x3,p:9), High Card Lv2(15x2,p:6), Full House Lv1(40x4,p:3), Two Pair Lv1(20x2,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (45 x 11 = 495)
HUD: selecting_hand | A4 | $5 | H:1 D:4 | 1,485/5,000 | Boss:The House | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `900` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `18bc81efa05f968d6d62fa55001354b99601dbf5ba5d6d0701127475b3d5461d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `880` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, To Do List, Supernova | - | `900` |

### Peak-Hand Turn Snapshot (Turn `21`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `90.0 x 10.0 = 900`
- **Jokers:** `Jolly Joker, Space Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/800 | BestHand: 880
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Space Joker - 1 in 4 chance to upgrade level of played poker hand [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Empress: none
HAND (8): [0] QH | [1] QC | [2] JC(Mult) | [3] 10C | [4] 10D(Bonus) | [5] 6H | [6] 5C | [7] 2S
DECK (44/52 left): S:12 H:11 C:9 D:12 | Ranks: A:4 K:4 Q:2 J:3 10:2 9:4 8:4 7:4 6:3 5:3 4:4 3:4 2:3
DECK MODS: Enh:Mult:1,Bonus:1 | Special:[Mult A:1,Bonus J:1]
HAND LEVELS: Pair Lv2(25x3,p:1), Flush Lv1(35x4,p:3), Two Pair Lv1(20x2,p:1) | MostPlayed:Flush
LAST PLAY: Pair (45 x 11 = 495)
HUD: selecting_hand | A2 | $2 | H:4 D:4 | 0/800 | Boss:The Pillar | Jokers:Jolly Joker,Space Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `360` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `73b6a8eaf19998a4fda5cd15ccd87a10b15fa8485dc2eb38cb5ce1b01960aee7`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Lusty Joker | - | `360` |
| 2 | - | - | - | `110` |

### Peak-Hand Turn Snapshot (Turn `8`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `30.0 x 12.0 = 360`
- **Jokers:** `Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/450 | BestHand: 124
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] KD | [1] QC | [2] JS | [3] JH | [4] 7S | [5] 6C | [6] 4C | [7] 3C
DECK (44/52 left): S:11 H:12 C:9 D:12 | Ranks: A:4 K:3 Q:3 J:2 10:4 9:4 8:4 7:3 6:3 5:4 4:3 3:3 2:4
HAND LEVELS: Two Pair Lv1(20x2,p:2), Pair Lv1(10x2,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (58 x 2 = 116)
HUD: selecting_hand | A1 | $3 | H:4 D:4 | 0/450 | Boss:The Hook | Jokers:Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `284` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `7619982902f823c997c38753a675788c8475b6f2efca4da3996f3e1ac595fab0`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Splash | - | `284` |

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


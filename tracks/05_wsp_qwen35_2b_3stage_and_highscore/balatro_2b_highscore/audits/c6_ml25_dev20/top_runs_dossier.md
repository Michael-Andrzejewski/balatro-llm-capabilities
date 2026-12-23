# Overseer-AI Compliance & High-Score Dossier: `c6_ml25_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.980000e+2` (log10: `2.474`)
- **Geometric Mean Best Hand:** `1.463703e+2` (mean log10: `2.165`)
- **Max Best Hand:** `2000` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.20` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70017` | 1 | 3 | No | `2,000` | Yes | **PASS** | `e5590c8c8022` |
| 2 | `BHS70012` | 1 | 2 | No | `1,000` | Yes | **PASS** | `d98aa1e6b4db` |
| 3 | `BHS70001` | 1 | 2 | No | `936` | Yes | **PASS** | `4367b643d597` |
| 4 | `BHS70007` | 1 | 1 | No | `324` | Yes | **PASS** | `226bbeb5f79a` |
| 5 | `BHS70008` | 1 | 1 | No | `256` | Yes | **PASS** | `9663c68338be` |

## 3.1 Run Detail: Seed `BHS70017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2000` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `e5590c8c802235494e9a024060743016a2da74b54610578c12abbd4b0d940a03`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Supernova | - | `248` |
| 2 | The Psychic | Hanging Chad, Spare Trousers | - | `1,200` |
| 3 | - | Gluttonous Joker, Mystic Summit | - | `2,000` |

### Peak-Hand Turn Snapshot (Turn `42`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `80.0 x 25.0 = 2000`
- **Jokers:** `Supernova, Hanging Chad, Spare Trousers, Gluttonous Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/2,000 | BestHand: 1,200
ACTIVE BLIND: Small Blind (2,000)
JOKERS (4/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Spare Trousers - Gains +2 Mult if played hand contains a Two Pair [sell:$3]
  [3] Gluttonous Joker - Played Clubs give +3 Mult when scored [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Mercury:
  [0] The Star - Converts 1-3 selected cards to Diamonds (targets:1-3) [sell:$1]
HAND (8): [0] QC | [1] QD | [2] 10C | [3] 9S | [4] 7S | [5] 5C | [6] 3S | [7] 2C
DECK (44/52 left): S:10 H:13 C:9 D:12 | Ranks: A:4 K:4 Q:2 J:4 10:3 9:3 8:4 7:3 6:4 5:3 4:4 3:3 2:3
HAND LEVELS: Pair Lv3(40x4,p:11), High Card Lv1(5x1,p:5), Two Pair Lv1(20x2,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (80 x 15 = 1,200)
HUD: selecting_hand | A3 | $2 | H:4 D:4 | 0/2,000 | Boss:The Head | Jokers:Supernova,Hanging Chad,Spare Trousers,Gluttonous Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1000` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `d98aa1e6b4dba14b41a5ddb300f85d6574f8febc55a85b767161bca788da93dc`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | The Arm | Reserved Parking, Seeing Double | Magic Trick | `1,000` |

### Peak-Hand Turn Snapshot (Turn `14`, Ante `1`)
- **Blind:** `The Goad` (`bl_goad`) | **Score Breakdown:** `Pair` -> `100.0 x 10.0 = 1000`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/600 | BestHand: 336
ACTIVE BLIND: The Goad (600): All Spade cards are debuffed
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] QH | [2] QC | [3] 9S(DEBUFF) | [4] 8H | [5] 6S(DEBUFF) | [6] 5D | [7] 3D
DECK (44/52 left): S:11 H:11 C:11 D:11 | Ranks: A:3 K:4 Q:2 J:4 10:4 9:3 8:3 7:4 6:3 5:3 4:4 3:3 2:4
HAND LEVELS: Pair Lv1(10x2,p:3), Two Pair Lv1(20x2,p:2), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: Pair (100 x 2 = 200)
HUD: selecting_hand | A1 | $1 | H:4 D:4 | 0/600 | Boss:The Goad | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `936` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `4367b643d5972fd2a32b2cce233ec5dcfc28881100be9bf8bd8ddc0749a75d15`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `880` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `936` |

### Peak-Hand Turn Snapshot (Turn `28`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `78.0 x 12.0 = 936`
- **Jokers:** `Jolly Joker, Space Joker, Mail-In Rebate`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 561/1,200 | BestHand: 880
ACTIVE BLIND: Big Blind (1,200)
JOKERS (3/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Space Joker - 1 in 4 chance to upgrade level of played poker hand [sell:$2]
  [2] Mail-In Rebate (target:6) - Earn $5 for each discarded card of active rank [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Jupiter:
  [0] The Star - Converts 1-3 selected cards to Diamonds (targets:1-3) [sell:$1]
HAND (8): [0] KH | [1] 10H | [2] 10C | [3] 6S | [4] 6C | [5] 6D | [6] 4H | [7] 3D
DECK (41/52 left): S:11 H:9 C:11 D:10 | Ranks: A:4 K:3 Q:4 J:4 10:2 9:4 8:4 7:1 6:1 5:4 4:3 3:3 2:4
DECK MODS: Enh:Bonus:2,Mult:2 | Special:[Bonus 10:1,Mult A:1,Mult J:1,Bonus J:1]
HAND LEVELS: Flush Lv2(50x6,p:3), Pair Lv1(10x2,p:2), Two Pair Lv1(20x2,p:2), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Flush
LAST PLAY: Three of a Kind (51 x 11 = 561)
HUD: selecting_hand | A2 | $2 | H:3 D:4 | 561/1,200 | Boss:The Pillar | Jokers:Jolly Joker,Space Joker,Mail-In Rebate
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `324` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `226bbeb5f79a8a6e968dab83e69aec718e52b5061b9865dea13cdc0064b9710f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Hanging Chad | - | `324` |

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

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `256` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `9663c68338be2511334979c28b6cdba717c3de43d76be2e5fa2216303a8b55a2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Chaos the Clown, Mail-In Rebate, Splash | - | `256` |

### Peak-Hand Turn Snapshot (Turn `9`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `64.0 x 4.0 = 256`
- **Jokers:** `Chaos the Clown`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 60/450 | BestHand: 220
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Chaos the Clown - 1 free Reroll per shop [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] QD | [1] 6C | [2] 6D | [3] 5S | [4] 5H | [5] 4S | [6] 4H | [7] 4C
DECK (39/52 left): S:7 H:11 C:11 D:10 | Ranks: A:4 K:2 Q:3 J:4 10:3 9:3 8:4 7:3 6:2 5:2 4:1 3:4 2:4
HAND LEVELS: Pair Lv1(10x2,p:2), High Card Lv1(5x1,p:1), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Pair (30 x 2 = 60)
HUD: selecting_hand | A1 | $3 | H:3 D:4 | 60/450 | Boss:The Hook | Jokers:Chaos the Clown
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6,7]}}
</tool_call>
```


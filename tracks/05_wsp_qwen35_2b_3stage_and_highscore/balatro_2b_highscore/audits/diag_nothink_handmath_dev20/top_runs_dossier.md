# Overseer-AI Compliance & High-Score Dossier: `diag_nothink_handmath_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.950000e+2` (log10: `2.470`)
- **Geometric Mean Best Hand:** `1.869861e+2` (mean log10: `2.272`)
- **Max Best Hand:** `1444` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.25` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70002` | 1 | 2 | No | `1,444` | Yes | **PASS** | `73c6c0e4c1a6` |
| 2 | `BHS70012` | 1 | 3 | No | `752` | Yes | **PASS** | `ed66506841ff` |
| 3 | `BHS70003` | 1 | 1 | No | `700` | Yes | **PASS** | `e3a97b6cfe64` |
| 4 | `BHS70018` | 1 | 2 | No | `611` | Yes | **PASS** | `25a7403f96a7` |
| 5 | `BHS70014` | 1 | 2 | No | `380` | Yes | **PASS** | `f998c79f3c68` |

## 3.1 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1444` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `73c6c0e4c1a6057a200a439bbf1be840653ffa3c34276b819d6531017e8ce050`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Even Steven | - | `715` |
| 2 | - | Sixth Sense | - | `1,444` |

### Peak-Hand Turn Snapshot (Turn `29`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `76.0 x 19.0 = 1444`
- **Jokers:** `Even Steven, Sixth Sense`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 2 Discards: 1 HandSize: 8 | Score: 372/800 | BestHand: 715
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [1] Sixth Sense - If first hand of round is a single 6, destroy it and create a Spectral [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Venus: none
HAND (8): [0] JC | [1] 10H | [2] 5H | [3] 5C | [4] 3D | [5] 2S | [6] 2C | [7] 2D
DECK (26/52 left): S:8 H:7 C:5 D:6 | Ranks: A:4 K:2 Q:2 J:2 10:2 9:2 8:3 7:2 6:2 5:1 4:2 3:1 2:1
HAND LEVELS: Three of a Kind Lv3(70x7,p:0), Two Pair Lv2(40x3,p:6), Full House Lv2(65x6,p:1), High Card Lv2(15x2,p:1), Five of a Kind Lv2(155x15,p:0), Flush Lv2(50x6,p:0), Flush Five Lv2(210x19,p:0), Flush House Lv2(180x18,p:0) | MostPlayed:Two Pair
LAST PLAY: High Card (25 x 6 = 150)
HUD: selecting_hand | A2 | $2 | H:2 D:1 | 372/800 | Boss:The Manacle | Jokers:Even Steven,Sixth Sense
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `752` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `ed66506841ff366e3b19d613e5f4d91d6a3529d188cdcb33af3922c8c2be6491`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Ice Cream, Sly Joker | - | `555` |
| 2 | The Arm | - | - | `752` |
| 3 | - | - | - | `214` |

### Peak-Hand Turn Snapshot (Turn `39`, Ante `2`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Full House` -> `188.0 x 4.0 = 752`
- **Jokers:** `Ice Cream, Sly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,600 | BestHand: 555
ACTIVE BLIND: The Arm (1,600): Decreases level of played poker hand
JOKERS (2/5):
  [0] Ice Cream (now:+50C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AD | [1] KS | [2] KC | [3] KD | [4] QD | [5] 9H | [6] 9C | [7] 6D
DECK (42/50 left): S:11 H:12 C:9 D:10 | Ranks: A:2 K:1 Q:3 J:3 10:4 9:2 8:4 7:5 6:2 5:4 4:4 3:4 2:4
DECK MODS: Enh:Glass:2 | Special:[Glass Q:2]
HAND LEVELS: Pair Lv2(25x3,p:8), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1) | MostPlayed:Pair
LAST PLAY: Pair (138 x 3 = 414)
HUD: selecting_hand | A2 | $1 | H:4 D:4 | 0/1,600 | Boss:The Arm | Jokers:Ice Cream,Sly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `700` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `e3a97b6cfe64dbfd15206b3611c7157b319967bfc8064b8fbffad62deb2ab293`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Faceless Joker, Greedy Joker | - | `700` |

### Peak-Hand Turn Snapshot (Turn `18`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Four of a Kind` -> `100.0 x 7.0 = 700`
- **Jokers:** `Faceless Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 248
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Faceless Joker - Earn $5 if 3+ face cards are discarded at once [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] AH | [1] KS | [2] QS | [3] QH | [4] QC | [5] QD | [6] JC | [7] 5H
DECK (26/52 left): S:4 H:6 C:9 D:7 | Ranks: A:1 K:3 J:2 10:3 9:3 8:2 7:2 6:2 5:2 4:1 3:2 2:3
HAND LEVELS: Full House Lv1(40x4,p:2), Pair Lv1(10x2,p:1) | MostPlayed:High Card
LAST PLAY: Full House (62 x 4 = 248)
HUD: selecting_hand | A1 | $1 | H:4 D:0 | 0/450 | Boss:The Psychic | Jokers:Faceless Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `611` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `25a7403f96a70285c207fafdbc8c193874781c7b85181798998e175dd3714cff`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Ride the Bus | - | `306` |
| 2 | - | Luchador, Golden Joker | - | `611` |

### Peak-Hand Turn Snapshot (Turn `31`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `47.0 x 13.0 = 611`
- **Jokers:** `Ride the Bus, Luchador, Golden Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,200 | BestHand: 564
ACTIVE BLIND: Big Blind (1,200)
JOKERS (3/5):
  [0] Ride the Bus (now:+9M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [1] Luchador - Sell this card to disable current Boss Blind [sell:$2]
  [2] Golden Joker - Earn $4 at end of round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Star: none
HAND (8): [0] AC | [1] AD | [2] QS | [3] QD | [4] 9D | [5] 8C | [6] 5S | [7] 2C
DECK (44/52 left): S:10 H:12 C:9 D:13 | Ranks: A:2 K:4 Q:2 J:4 10:4 9:3 8:3 7:4 6:4 5:3 4:4 3:4 2:3
HAND LEVELS: Pair Lv2(25x3,p:5), Two Pair Lv1(20x2,p:4), Three of a Kind Lv1(30x3,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (47 x 12 = 564)
HUD: selecting_hand | A2 | $0 | H:4 D:4 | 0/1,200 | Boss:The Mouth | Jokers:Ride the Bus,Luchador,Golden Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `380` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `f998c79f3c683225b3422cd4c4ef8534c49cadfef880c4da334c7d4b1ff1eeef`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Castle, Smiley Face | - | `380` |
| 2 | - | - | - | `196` |

### Peak-Hand Turn Snapshot (Turn `19`, Ante `1`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Full House` -> `95.0 x 4.0 = 380`
- **Jokers:** `Castle, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 171/600 | BestHand: 360
ACTIVE BLIND: The Hook (600): Discards 2 random cards per hand played
JOKERS (2/5):
  [0] Castle (target:Hearts) - Gains +3 Chips per discarded card of active suit [sell:$3]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AH | [1] AC | [2] KH | [3] 10S | [4] 10C | [5] 10D | [6] 7S | [7] 5S
DECK (39/52 left): S:10 H:10 C:10 D:9 | Ranks: A:2 K:3 Q:4 J:4 10:1 9:1 8:4 7:3 6:3 5:3 4:4 3:3 2:4
HAND LEVELS: High Card Lv2(15x2,p:1), Pair Lv1(10x2,p:4), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Three of a Kind (57 x 3 = 171)
HUD: selecting_hand | A1 | $1 | H:3 D:4 | 171/600 | Boss:The Hook | Jokers:Castle,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```


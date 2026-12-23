# Overseer-AI Compliance & High-Score Dossier: `c7_ml25_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.862000e+2` (log10: `2.270`)
- **Geometric Mean Best Hand:** `1.264193e+2` (mean log10: `2.102`)
- **Max Best Hand:** `792` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.00` | **Max Ante:** `1`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70004` | 1 | 1 | No | `792` | Yes | **PASS** | `a9e25d62924c` |
| 2 | `BHS70013` | 1 | 1 | No | `328` | Yes | **PASS** | `d8a3fdf75bcf` |
| 3 | `BHS70014` | 1 | 1 | No | `324` | Yes | **PASS** | `b920073ad87d` |
| 4 | `BHS70011` | 1 | 1 | No | `320` | Yes | **PASS** | `a255d8358013` |
| 5 | `BHS70002` | 1 | 1 | No | `280` | Yes | **PASS** | `914f1f76aa00` |

## 3.1 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `792` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `a9e25d62924c31ed2395f3d9faa0be7b06400451a26adf16f6d9bd6f1097d73f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar, Shoot the Moon | - | `792` |

### Peak-Hand Turn Snapshot (Turn `16`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `99.0 x 8.0 = 792`
- **Jokers:** `Scholar`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 260
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] JH | [2] 10H | [3] 8H | [4] 5H | [5] 4H | [6] 3H | [7] 2D
DECK (27/52 left): S:8 H:4 C:6 D:9 | Ranks: A:2 K:1 Q:2 J:3 10:2 9:3 8:2 7:3 6:3 5:1 4:1 3:2 2:2
HAND LEVELS: Pair Lv1(10x2,p:2), Flush Lv1(35x4,p:1), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: Flush (65 x 4 = 260)
HUD: selecting_hand | A1 | $3 | H:4 D:0 | 0/450 | Boss:The Window | Jokers:Scholar
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `328` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `d8a3fdf75bcf11a4ba81de6ae02391c6eee9727c4d5a69bd4844583a918e0a7d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Splash, Business Card | - | `328` |

### Peak-Hand Turn Snapshot (Turn `14`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `82.0 x 4.0 = 328`
- **Jokers:** `Splash`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $6 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 280
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Splash - Every played card counts in scoring [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] KH | [1] QH | [2] QC | [3] 10H | [4] 9H | [5] 8H | [6] 5H | [7] 2H
DECK (30/52 left): S:9 H:5 C:8 D:8 | Ranks: A:3 K:2 Q:2 J:3 10:3 9:1 8:1 7:3 6:2 5:2 4:2 3:3 2:3
HAND LEVELS: Pair Lv1(10x2,p:1), Straight Lv1(30x4,p:1) | MostPlayed:High Card
LAST PLAY: Pair (32 x 2 = 64)
HUD: selecting_hand | A1 | $6 | H:4 D:0 | 0/450 | Boss:The Pillar | Jokers:Splash
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `324` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `b920073ad87d1fc8d153f9ba04c70c842d6d8a12ad5cc1f1bd12ac87b7561a65`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `324` |

### Peak-Hand Turn Snapshot (Turn `9`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Flush` -> `81.0 x 4.0 = 324`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 2 Discards: 0 HandSize: 11 | Score: 96/600 | BestHand: 52
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (11): [0] AD | [1] QD | [2] JS | [3] 10D | [4] 8D | [5] 7D | [6] 6H | [7] 5H | [8] 5C | [9] 4D | [10] 2C
DECK (14/52 left): S:3 H:4 C:3 D:4 | Ranks: K:1 Q:2 J:1 10:1 9:1 8:1 7:2 6:1 5:1 4:1 3:2
HAND LEVELS: Pair Lv1(10x2,p:2) | MostPlayed:High Card
LAST PLAY: Pair (22 x 2 = 44)
HUD: selecting_hand | A1 | $4 | H:2 D:0 | 96/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..10), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70011` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `320` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `a255d83580137648d495edd61a61821daba2617ef3e89bafdd19f946c6cee5ce`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | - | - | `320` |

### Peak-Hand Turn Snapshot (Turn `10`, Ante `1`)
- **Blind:** `The Window` (`bl_window`) | **Score Breakdown:** `Flush` -> `80.0 x 4.0 = 320`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 100/600 | BestHand: 48
ACTIVE BLIND: The Window (600): All Diamond cards are debuffed
TAGS: Holographic Tag (Next base edition shop Joker is free and becomes Holographic (+10 Mult))
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] KS | [2] JS | [3] 10S | [4] 8C | [5] 6C | [6] 4S | [7] 3S
DECK (11/52 left): S:3 H:3 C:2 D:3 | Ranks: A:1 Q:2 10:1 7:2 6:1 5:2 2:2
HAND LEVELS: Pair Lv1(10x2,p:2), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: Pair (18 x 2 = 36)
HUD: selecting_hand | A1 | $8 | H:1 D:0 | 100/600 | Boss:The Window | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `280` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `914f1f76aa00892216ce2d6843c4511981329ded17999a62c8f40ebf8bf797f6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `280` |

### Peak-Hand Turn Snapshot (Turn `7`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `70.0 x 4.0 = 280`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 123/300 | BestHand: 108
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] 9C | [2] 8S | [3] 6C | [4] 5C | [5] 4C | [6] 4D | [7] 2C
DECK (15/52 left): S:4 H:5 C:1 D:5 | Ranks: A:1 Q:1 J:2 10:3 9:1 8:2 6:1 5:1 4:1 3:1 2:1
HAND LEVELS: High Card Lv1(5x1,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A1 | $4 | H:2 D:0 | 123/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```


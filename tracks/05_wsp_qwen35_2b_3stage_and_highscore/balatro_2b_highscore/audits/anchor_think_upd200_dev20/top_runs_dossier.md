# Overseer-AI Compliance & High-Score Dossier: `anchor_think_upd200_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.390000e+1` (log10: `1.378`)
- **Geometric Mean Best Hand:** `3.662026e+0` (mean log10: `0.564`)
- **Max Best Hand:** `126` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.00` | **Max Ante:** `1`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70015` | 1 | 1 | No | `126` | No | **PASS** | `40fd1b949a16` |
| 2 | `BHS70008` | 1 | 1 | No | `108` | Yes | **PASS** | `9a68d0ebce07` |
| 3 | `BHS70014` | 1 | 1 | No | `64` | No | **PASS** | `5b3c2d76c3e1` |
| 4 | `BHS70007` | 1 | 1 | No | `60` | Yes | **PASS** | `213b5514e135` |
| 5 | `BHS70010` | 1 | 1 | No | `60` | No | **PASS** | `069d7e99486e` |

## 3.1 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `126` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `40fd1b949a16c4d569cfb91afe7db953c679e6157c77ed7f8e6c5f39adc38a4b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `126` |

### Peak-Hand Turn Snapshot (Turn `11`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Three of a Kind` -> `42.0 x 3.0 = 126`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 123/600 | BestHand: 64
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
TAGS: Investment Tag (After defeating the Boss Blind, gain $25)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] KC | [1] QH | [2] 7C | [3] 5C | [4] 4S | [5] 4H | [6] 4C | [7] 2C
DECK (21/52 left): S:7 H:5 C:4 D:5 | Ranks: K:2 Q:2 J:2 9:2 8:3 7:2 6:1 5:2 3:2 2:3
HAND LEVELS: Pair Lv1(10x2,p:2), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: Pair (22 x 2 = 44)
HUD: selecting_hand | A1 | $8 | H:1 D:0 | 123/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
Need 477 H:1 D:0. Pair 4s -> play_hand [4,5,6,7]
</think>

<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `108` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `9a68d0ebce072afb77f928273b8ed62d19d5af5ac83eba020a5ea3a1867c0a42`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | - | - | `108` |

### Peak-Hand Turn Snapshot (Turn `6`, Ante `1`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Three of a Kind` -> `36.0 x 3.0 = 108`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 48/600 | BestHand: 48
ACTIVE BLIND: The Hook (600): Discards 2 random cards per hand played
TAGS: Investment Tag (After defeating the Boss Blind, gain $25)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] 9S | [1] 8C | [2] 6S | [3] 5S | [4] 5H | [5] 2S | [6] 2H | [7] 2C
DECK (31/52 left): S:5 H:7 C:9 D:10 | Ranks: A:3 K:3 Q:3 J:4 10:3 9:1 8:3 7:2 6:3 5:1 4:2 3:2 2:1
HAND LEVELS: Pair Lv1(10x2,p:1) | MostPlayed:High Card
LAST PLAY: Pair (24 x 2 = 48)
HUD: selecting_hand | A1 | $8 | H:3 D:2 | 48/600 | Boss:The Hook | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
Need 552 H:3 D:2. Pair 2s -> play_hand [5,6,7]
</think>

<tool_call>
{"name":"play_hand","arguments":{"cards":[5,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `64` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `5b3c2d76c3e103e154e5649ea6ffced62380dc422af6ce9048cff7377cec60c8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `64` |

### Peak-Hand Turn Snapshot (Turn `12`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Pair` -> `32.0 x 2.0 = 64`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 0 HandSize: 11 | Score: 119/600 | BestHand: 60
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (11): [0] AS | [1] AD | [2] QD | [3] 9S | [4] 8H | [5] 5S | [6] 5H | [7] 4S | [8] 4D | [9] 3H | [10] 2D
DECK (15/52 left): S:3 H:4 C:3 D:5 | Ranks: K:1 Q:2 J:1 10:1 9:1 8:2 7:2 6:1 5:1 4:1 3:2
HAND LEVELS: Pair Lv1(10x2,p:2), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A1 | $4 | H:1 D:0 | 119/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..10), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
Need 481 H:1 D:0. Pair As (AS,AD) -> play_hand [0,1]
</think>

<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `60` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `213b5514e13503b00b93759d60d24789677b9a34651a64132d488b9e89c30f45`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | - | - | `60` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `The Manacle` (`bl_manacle`) | **Score Breakdown:** `Pair` -> `30.0 x 2.0 = 60`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 3 HandSize: 7 | Score: 0/600 | BestHand: 0
ACTIVE BLIND: The Manacle (600): -1 Hand Size
TAGS: Investment Tag (After defeating the Boss Blind, gain $25)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (7): [0] QC | [1] QD | [2] 8S | [3] 4S | [4] 4C | [5] 3C | [6] 2D
DECK (42/52 left): S:11 H:11 C:10 D:10 | Ranks: A:4 K:4 Q:2 J:4 10:3 9:3 8:3 7:4 6:4 5:4 4:2 3:3 2:2
HUD: selecting_hand | A1 | $4 | H:4 D:3 | 0/600 | Boss:The Manacle | Jokers:none
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
Need 600 H:4 D:3. Pair Qs -> play_hand [0,1]
</think>

<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70010` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `60` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `069d7e99486e342c227a4400aa956f55f65425064884587f16343429bd2dc18a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `60` |

### Peak-Hand Turn Snapshot (Turn `11`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Pair` -> `30.0 x 2.0 = 60`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 107/600 | BestHand: 48
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
TAGS: D6 Tag (Rerolls in next shop start at $0), D6 Tag (Rerolls in next shop start at $0)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] KH | [2] KC | [3] KD | [4] QC | [5] 3S | [6] 3H | [7] 3C
DECK (19/52 left): S:4 H:7 C:5 D:3 | Ranks: A:3 K:1 Q:1 J:2 10:2 9:3 8:3 6:1 4:3
HAND LEVELS: Pair Lv1(10x2,p:2), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: Pair (22 x 2 = 44)
HUD: selecting_hand | A1 | $4 | H:1 D:0 | 107/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
Need 493 H:1 D:0. Pair Ks -> play_hand [1,2]
</think>

<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `champion_final_black10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.127000e+2` (log10: `2.328`)
- **Geometric Mean Best Hand:** `1.814363e+2` (mean log10: `2.259`)
- **Max Best Hand:** `476` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `1.10` | **Max Ante:** `2`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS85008` | 4 | 2 | No | `476` | Yes | **PASS** | `0f767dd191c0` |
| 2 | `BHS85003` | 4 | 1 | No | `304` | Yes | **PASS** | `85fb105bc095` |
| 3 | `BHS85002` | 4 | 1 | No | `276` | Yes | **PASS** | `d0729770e5a6` |
| 4 | `BHS85006` | 4 | 1 | No | `276` | Yes | **PASS** | `b28f3884b7af` |
| 5 | `BHS85007` | 4 | 1 | No | `256` | Yes | **PASS** | `3a821a10b2e0` |

## 3.1 Run Detail: Seed `BHS85008` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `476` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `0f767dd191c0ee1723600b42190116f3d72d8fa7ccff0e6a1286b8d8a2234409`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Rough Gem | - | `476` |
| 2 | - | Wrathful Joker | - | `270` |

### Peak-Hand Turn Snapshot (Turn `5`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Four of a Kind` -> `68.0 x 7.0 = 476`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] 9S | [2] 8D | [3] 3D | [4] 2S | [5] 2H | [6] 2C | [7] 2D
DECK (26/52 left): S:8 H:5 C:6 D:7 | Ranks: A:2 K:4 Q:3 J:1 10:2 9:2 8:3 7:2 6:1 5:2 4:2 3:2
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS85003` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `304` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `85fb105bc095aa024b493eb12edba63820acbc90914169c323765027b873fcc6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Oops! All 6s | - | `304` |

### Peak-Hand Turn Snapshot (Turn `5`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `76.0 x 4.0 = 304`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AD | [1] JD | [2] 9D | [3] 8D | [4] 6C | [5] 4H | [6] 3C | [7] 3D
DECK (25/52 left): S:8 H:4 C:6 D:7 | Ranks: A:2 K:2 Q:2 J:1 10:3 9:2 8:3 6:2 5:4 4:1 3:1 2:2
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS85002` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `276` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `d0729770e5a600f0c213b2c18725a4ab8ec7ea26164acfadc305396c7b7cde81`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `276` |

### Peak-Hand Turn Snapshot (Turn `5`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `69.0 x 4.0 = 276`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] QC | [1] QD | [2] 7S | [3] 3H | [4] 3C | [5] 3D | [6] 2C | [7] 2D
DECK (27/52 left): S:6 H:8 C:8 D:5 | Ranks: A:4 K:3 Q:2 J:2 10:3 9:2 8:2 7:2 5:4 4:1 2:2
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Hook | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS85006` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `276` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `b28f3884b7afee757008e2cabbf09c9d7cdf7748a5d400bd354d81a0ace06bad`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Marble Joker | - | `276` |

### Peak-Hand Turn Snapshot (Turn `6`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `69.0 x 4.0 = 276`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 96/300 | BestHand: 96
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] JH | [2] 10H | [3] 9H | [4] 7C | [5] 3H | [6] 2S | [7] 2H
DECK (31/52 left): S:8 H:5 C:9 D:9 | Ranks: K:4 Q:2 J:1 10:3 9:1 8:4 7:3 6:3 5:2 4:4 3:2 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (48 x 2 = 96)
HUD: selecting_hand | A1 | $4 | H:3 D:0 | 96/300 | Boss:The Manacle | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS85007` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `256` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `3a821a10b2e09417c62d48781ccb89d5b63c710800388fc803378eb0e3d58949`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `256` |

### Peak-Hand Turn Snapshot (Turn `6`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `64.0 x 4.0 = 256`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 220/300 | BestHand: 220
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] JC | [1] 9S | [2] 9H | [3] 8S | [4] 8H | [5] 2S | [6] 2H | [7] 2C
DECK (21/52 left): S:5 H:5 C:3 D:8 | Ranks: A:3 K:1 Q:3 J:2 10:1 9:1 8:1 7:1 6:1 5:3 4:1 3:2 2:1
HAND LEVELS: Straight Lv1(30x4,p:1) | MostPlayed:High Card
LAST PLAY: Straight (55 x 4 = 220)
HUD: selecting_hand | A1 | $4 | H:3 D:0 | 220/300 | Boss:The Club | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6,7]}}
</tool_call>
```


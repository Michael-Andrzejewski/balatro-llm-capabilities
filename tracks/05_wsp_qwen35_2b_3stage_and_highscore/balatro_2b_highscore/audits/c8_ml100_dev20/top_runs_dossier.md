# Overseer-AI Compliance & High-Score Dossier: `c8_ml100_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.764000e+2` (log10: `2.246`)
- **Geometric Mean Best Hand:** `1.485975e+2` (mean log10: `2.172`)
- **Max Best Hand:** `368` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.10` | **Max Ante:** `2`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70015` | 1 | 2 | No | `368` | Yes | **PASS** | `1085ef9ab8e6` |
| 2 | `BHS70005` | 1 | 1 | No | `328` | Yes | **PASS** | `1dc6145deceb` |
| 3 | `BHS70002` | 1 | 1 | No | `324` | Yes | **PASS** | `03b0b82825cb` |
| 4 | `BHS70008` | 1 | 2 | No | `324` | Yes | **PASS** | `831d7c6a115a` |
| 5 | `BHS70013` | 1 | 1 | No | `284` | Yes | **PASS** | `e819cd489989` |

## 3.1 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `368` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `1085ef9ab8e6af9279dd5045fd326f71655bce0a197d0ff27a10233f125877f6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `368` |
| 2 | - | Hologram, Hack | - | `124` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Full House` -> `92.0 x 4.0 = 368`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/600 | BestHand: 0
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
TAGS: Investment Tag (After defeating the Boss Blind, gain $25)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] AD | [2] 10S | [3] 10H | [4] 10C | [5] 4D | [6] 3H | [7] 3D
DECK (39/52 left): S:10 H:8 C:12 D:9 | Ranks: A:2 K:3 Q:4 J:4 10:1 9:2 8:4 7:3 6:3 5:4 4:3 3:2 2:4
HUD: selecting_hand | A1 | $8 | H:4 D:3 | 0/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70005` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `328` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `1dc6145decebea7e4452d840f5254b33b8b60ffd96fcf2ec14bb1e0bcc65ecf6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | - | - | `328` |

### Peak-Hand Turn Snapshot (Turn `9`, Ante `1`)
- **Blind:** `The Head` (`bl_head`) | **Score Breakdown:** `Full House` -> `82.0 x 4.0 = 328`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $9 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 126/600 | BestHand: 86
ACTIVE BLIND: The Head (600): All Heart cards are debuffed
TAGS: Foil Tag (Next base edition shop Joker is free and becomes Foil (+50 Chips))
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] AD | [2] JH(DEBUFF) | [3] JC | [4] JD | [5] 10C | [6] 9C | [7] 6H(DEBUFF)
DECK (18/52 left): S:5 H:4 C:5 D:4 | Ranks: Q:2 J:1 10:1 9:1 8:1 7:2 6:1 5:4 4:2 3:2 2:1
HAND LEVELS: Pair Lv1(10x2,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (43 x 2 = 86)
HUD: selecting_hand | A1 | $9 | H:2 D:0 | 126/600 | Boss:The Head | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `324` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `03b0b82825cb014b36e6781e931384161bdb5657a506f481bb6a09826c98583e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `324` |

### Peak-Hand Turn Snapshot (Turn `7`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Full House` -> `81.0 x 4.0 = 324`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/600 | BestHand: 0
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
TAGS: Rare Tag (Shop has a free Rare Joker), D6 Tag (Rerolls in next shop start at $0)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] KS | [1] KH | [2] QS | [3] 7S | [4] 7H | [5] 7C | [6] 7D | [7] 6H
DECK (26/52 left): S:6 H:6 C:6 D:8 | Ranks: A:2 Q:2 J:2 10:3 9:3 8:3 6:2 5:1 4:3 3:2 2:3
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `324` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `831d7c6a115ac5b6995d7241ed53668f3f734c66f1ba74563a0dd9a78b79d397`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | - | - | `324` |
| 2 | - | Chaos the Clown | - | `92` |

### Peak-Hand Turn Snapshot (Turn `9`, Ante `1`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Straight` -> `81.0 x 4.0 = 324`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 235/600 | BestHand: 220
ACTIVE BLIND: The Hook (600): Discards 2 random cards per hand played
TAGS: Investment Tag (After defeating the Boss Blind, gain $25)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] KD | [2] QC | [3] JH | [4] 10D | [5] 9C | [6] 7D | [7] 4C
DECK (13/52 left): S:2 H:2 C:5 D:4 | Ranks: A:1 K:2 Q:1 J:2 10:1 8:2 6:1 5:1 3:1 2:1
HAND LEVELS: High Card Lv1(5x1,p:1), Straight Lv1(30x4,p:1) | MostPlayed:High Card
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A1 | $8 | H:2 D:0 | 235/600 | Boss:The Hook | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `284` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `e819cd4899898d5eb133f4b2eff8948fb23e914d1ec9786b8009fc341d6b3fd4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `284` |

### Peak-Hand Turn Snapshot (Turn `11`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Full House` -> `71.0 x 4.0 = 284`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 67/600 | BestHand: 52
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
TAGS: Holographic Tag (Next base edition shop Joker is free and becomes Holographic (+10 Mult))
JOKERS (0/5): none
CONSUMABLES (0/2) | LastTarot/Planet: The Magician: none
HAND (8): [0] AH | [1] AD | [2] 5C | [3] 4H | [4] 3S | [5] 3C | [6] 3D | [7] 2S
DECK (19/52 left): S:4 H:5 C:5 D:5 | Ranks: K:2 Q:2 J:3 10:1 8:1 7:3 5:1 4:3 2:3
DECK MODS: Enh:Lucky:1,Glass:1 | Special:[Lucky 10:1,Glass K:1]
HAND LEVELS: High Card Lv1(5x1,p:1), Pair Lv1(10x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A1 | $4 | H:2 D:0 | 67/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,6]}}
</tool_call>
```


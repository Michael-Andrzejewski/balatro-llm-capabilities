# Overseer-AI Compliance & High-Score Dossier: `c12_cfdpo_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.511500e+2` (log10: `2.400`)
- **Geometric Mean Best Hand:** `1.575913e+2` (mean log10: `2.198`)
- **Max Best Hand:** `1750` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.20` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70012` | 1 | 3 | No | `1,750` | No | **PASS** | `e8c3c39450a1` |
| 2 | `BHS70014` | 1 | 2 | No | `570` | Yes | **PASS** | `5f8a834f8e6c` |
| 3 | `BHS70019` | 1 | 1 | No | `415` | Yes | **PASS** | `775252962a00` |
| 4 | `BHS70013` | 1 | 1 | No | `316` | Yes | **PASS** | `266c72404a62` |
| 5 | `BHS70017` | 1 | 2 | No | `315` | Yes | **PASS** | `5c9dfb32b404` |

## 3.1 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1750` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `e8c3c39450a1d026e3492072b956b62163fa4a0b559f2f857635c47b72a969f1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | The Arm | Ice Cream, Reserved Parking | - | `1,672` |
| 3 | - | Half Joker | - | `1,750` |

### Peak-Hand Turn Snapshot (Turn `54`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `125.0 x 14.0 = 1750`
- **Jokers:** `Jolly Joker, Ice Cream, Reserved Parking`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/3,000 | BestHand: 1,694
ACTIVE BLIND: Big Blind (3,000)
JOKERS (3/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Ice Cream (now:+80C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [2] Reserved Parking - Each face card held in hand has 1 in 2 chance to give $1 [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] KS | [1] QH(Glass) | [2] QD | [3] JH | [4] 10H | [5] 9S | [6] 6C | [7] 3D
DECK (43/51 left): S:10 H:10 C:11 D:12 | Ranks: A:3 K:3 Q:2 J:5 10:3 9:3 8:4 7:3 6:3 5:4 4:3 3:3 2:4
DECK MODS: Enh:Bonus:1,Steel:1 | Special:[Bonus J:1,Steel K:1]
HAND LEVELS: Pair Lv2(25x3,p:9), Two Pair Lv2(40x3,p:2), High Card Lv2(15x2,p:0), Straight Lv2(60x7,p:0), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (118 x 11 = 1,298)
HUD: selecting_hand | A3 | $3 | H:4 D:4 | 0/3,000 | Boss:The Fish | Jokers:Jolly Joker,Ice Cream,Reserved Parking
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `570` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `5f8a834f8e6c527d70cf1c97ef06cd8c18fb9067494da993ffc511ce91a3ced2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Lusty Joker | - | `570` |
| 2 | - | - | - | `198` |

### Peak-Hand Turn Snapshot (Turn `14`, Ante `1`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Three of a Kind` -> `57.0 x 10.0 = 570`
- **Jokers:** `Smiley Face, Swashbuckler, Lusty Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/600 | BestHand: 420
ACTIVE BLIND: The Hook (600): Discards 2 random cards per hand played
JOKERS (3/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [1] Swashbuckler (now:+4M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [2] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] KH | [1] 10C | [2] 9H | [3] 9C | [4] 9D | [5] 6D | [6] 5S | [7] 3D
DECK (44/52 left): S:12 H:11 C:11 D:10 | Ranks: A:4 K:3 Q:4 J:4 10:3 9:1 8:4 7:4 6:3 5:3 4:4 3:3 2:4
HAND LEVELS: Two Pair Lv1(20x2,p:2), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1), Pair Lv1(10x2,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (40 x 4 = 160)
HUD: selecting_hand | A1 | $1 | H:4 D:4 | 0/600 | Boss:The Hook | Jokers:Smiley Face,Swashbuckler,Lusty Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `415` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `775252962a00dce9c9e5055e3eb7cbbcaf98567c7100df79dd63485b1f77db1d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Reserved Parking | - | `415` |

### Peak-Hand Turn Snapshot (Turn `11`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `83.0 x 5.0 = 415`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 120/450 | BestHand: 104
ACTIVE BLIND: Big Blind (450)
JOKERS (0/5): none
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AH | [1] AC | [2] AD | [3] QH | [4] JS | [5] JD | [6] 10S | [7] 3D
DECK (34/52 left): S:8 H:8 C:10 D:8 | Ranks: A:1 K:2 Q:1 J:2 10:2 9:4 8:3 7:4 6:3 5:3 4:3 3:2 2:4
HAND LEVELS: Two Pair Lv2(40x3,p:2), Three of a Kind Lv2(50x5,p:0), Pair Lv1(10x2,p:4) | MostPlayed:High Card
LAST PLAY: Pair (30 x 2 = 60)
HUD: selecting_hand | A1 | $1 | H:2 D:4 | 120/450 | Boss:The Psychic | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `316` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `266c72404a6295d23333e40dd7dd9fef65b61a25864f20c50d2f2233b80fd149`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Splash, Shoot the Moon, Business Card | - | `316` |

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

## 3.5 Run Detail: Seed `BHS70017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `315` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `5c9dfb32b404010a582439e5879cd185a150c7bc65da04ee394a6c39561f5203`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Supernova | - | `315` |
| 2 | - | Hanging Chad | - | `195` |

### Peak-Hand Turn Snapshot (Turn `20`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Pair` -> `45.0 x 7.0 = 315`
- **Jokers:** `Supernova`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 522/600 | BestHand: 252
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
JOKERS (1/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Star: none
HAND (8): [0] AH | [1] KS(DEBUFF) | [2] KH(DEBUFF) | [3] QH | [4] QC | [5] 8S(DEBUFF) | [6] 7C | [7] 6D
DECK (32/52 left): S:9 H:5 C:9 D:9 | Ranks: A:1 K:2 Q:2 J:3 10:2 9:4 8:3 7:2 6:2 5:1 4:3 3:3 2:4
HAND LEVELS: Pair Lv2(25x3,p:3), Two Pair Lv1(20x2,p:4), High Card Lv1(5x1,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:High Card
LAST PLAY: Two Pair (42 x 6 = 252)
HUD: selecting_hand | A1 | $0 | H:1 D:4 | 522/600 | Boss:The Pillar | Jokers:Supernova
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,6,7]}}
</tool_call>
```


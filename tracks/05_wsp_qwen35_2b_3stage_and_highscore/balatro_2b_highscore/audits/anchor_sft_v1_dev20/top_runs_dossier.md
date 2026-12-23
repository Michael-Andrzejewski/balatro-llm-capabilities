# Overseer-AI Compliance & High-Score Dossier: `anchor_sft_v1_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.410500e+2` (log10: `2.382`)
- **Geometric Mean Best Hand:** `1.474583e+2` (mean log10: `2.169`)
- **Max Best Hand:** `1624` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.20` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70001` | 1 | 3 | No | `1,624` | Yes | **PASS** | `32946ed32549` |
| 2 | `BHS70012` | 1 | 2 | No | `555` | Yes | **PASS** | `a05627bdb0a1` |
| 3 | `BHS70007` | 1 | 2 | No | `460` | Yes | **PASS** | `9328fab6d70d` |
| 4 | `BHS70015` | 1 | 1 | No | `368` | Yes | **PASS** | `64c55c607c30` |
| 5 | `BHS70003` | 1 | 1 | No | `232` | Yes | **PASS** | `83ecae4594b5` |

## 3.1 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1624` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `32946ed32549cec72c59dae5a9436784d3fa371ecc41a5a588e1019fd91a3406`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `720` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,080` |
| 3 | - | Bootstraps, Egg | - | `1,624` |

### Peak-Hand Turn Snapshot (Turn `45`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `58.0 x 28.0 = 1624`
- **Jokers:** `Jolly Joker, Mail-In Rebate, Supernova, Bootstraps, Egg`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 1,380/2,000 | BestHand: 1,380
ACTIVE BLIND: Small Blind (2,000)
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Mail-In Rebate (target:3) - Earn $5 for each discarded card of active rank [sell:$2]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [4] Egg - Gains $3 of sell value at end of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (8): [0] AS | [1] 9H | [2] 9C(GoldSeal) | [3] 8S | [4] 7D | [5] 5D | [6] 2H | [7] 2H
DECK (36/53 left): S:7 H:8 C:12 D:9 | Ranks: A:3 K:3 Q:3 J:2 10:4 9:3 8:3 7:2 6:4 5:3 4:3 2:3
HAND LEVELS: Pair Lv3(40x4,p:7), Three of a Kind Lv2(50x5,p:1), Four of a Kind Lv2(90x10,p:0), Flush Lv1(35x4,p:3), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: Pair (60 x 23 = 1,380)
HUD: selecting_hand | A3 | $20 | H:3 D:2 | 1,380/2,000 | Boss:The Hook | Jokers:Jolly Joker,Mail-In Rebate,Supernova,Bootstraps,Egg
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `555` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `a05627bdb0a1a77946afcc85ee571d5783a6e2b114944a79452ba46c5555a880`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Ice Cream, Sly Joker | - | `555` |
| 2 | The Arm | - | - | `510` |

### Peak-Hand Turn Snapshot (Turn `16`, Ante `1`)
- **Blind:** `The Goad` (`bl_goad`) | **Score Breakdown:** `Pair` -> `185.0 x 3.0 = 555`
- **Jokers:** `Ice Cream, Sly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/600 | BestHand: 420
ACTIVE BLIND: The Goad (600): All Spade cards are debuffed
JOKERS (2/5):
  [0] Ice Cream (now:+90C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AC | [1] QH | [2] QC | [3] 9S(DEBUFF) | [4] 8H | [5] 6S(DEBUFF) | [6] 5D | [7] 3D
DECK (44/52 left): S:11 H:11 C:11 D:11 | Ranks: A:3 K:4 Q:2 J:4 10:4 9:3 8:3 7:4 6:3 5:3 4:4 3:3 2:4
HAND LEVELS: Pair Lv2(25x3,p:2), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Pair (140 x 3 = 420)
HUD: selecting_hand | A1 | $2 | H:4 D:4 | 0/600 | Boss:The Goad | Jokers:Ice Cream,Sly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `460` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `9328fab6d70da8e6458875c2327b594b0cdfd8bfd20867992b3a086758558ffd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Popcorn | - | `432` |
| 2 | - | - | - | `460` |

### Peak-Hand Turn Snapshot (Turn `30`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `46.0 x 10.0 = 460`
- **Jokers:** `Popcorn`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,200 | BestHand: 432
ACTIVE BLIND: Big Blind (1,200)
JOKERS (1/5):
  [0] Popcorn (now:+8M) - +20 Mult, -4 Mult per round played [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: The Fool:
  [0] Earth - Level up Full House (+25 Chips, +2 Mult) (targets:0) [sell:$1]
HAND (8): [0] AC | [1] QH | [2] QC | [3] JC | [4] 8C | [5] 7H | [6] 3H | [7] 3D
DECK (44/52 left): S:13 H:10 C:9 D:12 | Ranks: A:3 K:4 Q:2 J:3 10:4 9:4 8:3 7:3 6:4 5:4 4:4 3:2 2:4
DECK MODS: Enh:Gold:1 | Special:[Gold K:1]
HAND LEVELS: Full House Lv2(65x6,p:1), High Card Lv1(5x1,p:6), Pair Lv1(10x2,p:5) | MostPlayed:High Card
LAST PLAY: Pair (22 x 14 = 308)
HUD: selecting_hand | A2 | $2 | H:4 D:4 | 0/1,200 | Boss:The Mark | Jokers:Popcorn
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `368` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `64c55c607c302ceb1bc795570d2709b3bff9345f028adb72d30f505f51cac463`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Dusk | - | `368` |

### Peak-Hand Turn Snapshot (Turn `2`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `92.0 x 4.0 = 368`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 56/300 | BestHand: 56
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] AD | [2] 10S | [3] 10H | [4] 10C | [5] 4D | [6] 3H | [7] 3D
DECK (39/52 left): S:10 H:8 C:12 D:9 | Ranks: A:2 K:3 Q:4 J:4 10:1 9:2 8:4 7:3 6:3 5:4 4:3 3:2 2:4
HAND LEVELS: Pair Lv1(10x2,p:1) | MostPlayed:High Card
LAST PLAY: Pair (28 x 2 = 56)
HUD: selecting_hand | A1 | $4 | H:3 D:4 | 56/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `232` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `83ecae4594b56e6e9cd5c5b25472e9dc2501bfa11e4c3be160c38ceef0d7384b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | To the Moon | - | `232` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `58.0 x 4.0 = 232`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 139/300 | BestHand: 64
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] 7C | [1] 6C | [2] 4S | [3] 4H | [4] 4C | [5] 3S | [6] 3H | [7] 2D
DECK (30/52 left): S:9 H:7 C:8 D:6 | Ranks: A:2 K:2 Q:2 J:3 10:2 9:3 8:4 7:1 6:2 5:3 4:1 3:2 2:3
HAND LEVELS: Pair Lv1(10x2,p:2), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: Pair (30 x 2 = 60)
HUD: selecting_hand | A1 | $4 | H:1 D:4 | 139/300 | Boss:The Psychic | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```


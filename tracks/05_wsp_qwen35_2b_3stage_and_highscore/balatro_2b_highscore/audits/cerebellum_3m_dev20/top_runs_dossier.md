# Overseer-AI Compliance & High-Score Dossier: `cerebellum_3m_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `9.122750e+3` (log10: `3.960`)
- **Geometric Mean Best Hand:** `3.051094e+3` (mean log10: `3.484`)
- **Max Best Hand:** `53666` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `10.0%` (2/20) | **Mean Ante:** `3.50` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70004` | 1 | 8 | Yes | `53,666` | Yes | **PASS** | `bbcd95ce0661` |
| 2 | `BHS70018` | 1 | 8 | Yes | `46,687` | Yes | **PASS** | `ce890321f8b6` |
| 3 | `BHS70012` | 1 | 5 | No | `22,310` | Yes | **PASS** | `02131cd6f327` |
| 4 | `BHS70008` | 1 | 5 | No | `12,702` | Yes | **PASS** | `bde0773e1599` |
| 5 | `BHS70001` | 1 | 6 | No | `11,625` | Yes | **PASS** | `9c25f832e520` |

## 3.1 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `53666` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `bbcd95ce06610edd48555fe6ee5a66d8e4f86a1f4567c26f4a498d308e7130c3`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Ramen, Abstract Joker | - | `1,092` |
| 2 | The Goad | Reserved Parking, Scary Face | - | `4,050` |
| 3 | The Psychic | Business Card | - | `5,225` |
| 4 | The Club | Blackboard | - | `13,880` |
| 5 | The Wall | - | - | `31,291` |
| 6 | The Ox | Photograph, Four Fingers | - | `53,666` |
| 7 | The Mark | Crazy Joker | - | `49,541` |
| 8 | Cerulean Bell | - | - | `45,090` |

### Peak-Hand Turn Snapshot (Turn `138`, Ante `6`)
- **Blind:** `The Ox` (`bl_ox`) | **Score Breakdown:** `Flush` -> `174.0 x 308.42999999999995 = 53666`
- **Jokers:** `Abstract Joker, Ramen, Scary Face, Blackboard, Photograph, Four Fingers`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 4 Discards: 3 HandSize: 7 | Score: 0/40,000 | BestHand: 50,882
ACTIVE BLIND: The Ox (40,000): Playing most-played hand sets money to $0
JOKERS (6/6):
  [0] Abstract Joker [Neg] - +3 Mult for each Joker card [sell:$4]
  [1] Ramen (now:x1.49M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [2] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [5] Four Fingers - Flushes and Straights can be made with 4 cards [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (7): [0] AC | [1] QS | [2] JS | [3] JC | [4] 8C | [5] 5C | [6] 3C
DECK (41/51 left): S:11 H:10 C:8 D:12 | Ranks: A:3 K:3 Q:3 J:1 10:4 9:4 8:3 7:3 6:3 5:3 4:4 3:3 2:4
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal K:1]
HAND LEVELS: Flush Lv6(110x14,p:9), Pair Lv4(55x5,p:12), High Card Lv2(15x2,p:2), Three of a Kind Lv2(50x5,p:2), Two Pair Lv1(20x2,p:3), Straight Lv1(30x4,p:2) | MostPlayed:Pair
LAST PLAY: Flush (173 x 294.1 = 50,882)
HUD: selecting_hand | A6 | $17 | H:4 D:3 | 0/40,000 | Boss:The Ox | Jokers:Abstract Joker,Ramen,Scary Face,Blackboard,Photograph,Four Fingers
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,3,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `46687` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `ce890321f8b667459272891c239a2e62660fd4b9bf269069253b4558df7b7edf`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Ride the Bus, Hanging Chad | - | `511` |
| 2 | The Mouth | Green Joker, Golden Joker | - | `1,190` |
| 3 | The Fish | Gros Michel | - | `3,500` |
| 4 | The Needle | Half Joker, Blue Joker | Seed Money | `7,511` |
| 5 | The Psychic | Mystic Summit | - | `7,192` |
| 6 | The Arm | The Duo | - | `19,722` |
| 7 | The Water | - | Clearance Sale | `29,792` |
| 8 | Verdant Leaf | Ancient Joker, Acrobat | - | `46,687` |

### Peak-Hand Turn Snapshot (Turn `222`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `125.0 x 373.5 = 46687`
- **Jokers:** `Hanging Chad, Green Joker, The Duo, Ancient Joker, Acrobat`
- **Vouchers:** `Clearance Sale, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $38 (cap:$50) | Hands: 1 Discards: 0 HandSize: 8 | Score: 56,664/75,000 | BestHand: 40,530
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Green Joker (now:+41M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [2] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$3]
  [3] Ancient Joker (target:Spades) - Each played card of active suit gives X1.5 Mult when scored [sell:$3]
  [4] Acrobat - X3 Mult on final hand of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS(Gold,BlueSeal) | [1] AC(RedSeal) | [2] QD | [3] JD | [4] 10D | [5] 7C | [6] 5D | [7] 3S
DECK (13/52 left): S:3 H:2 C:3 D:5 | Ranks: K:2 9:1 8:2 7:1 6:1 4:4 3:1 2:1
HAND LEVELS: Two Pair Lv8(160x9,p:17), Flush Lv6(110x14,p:3), Pair Lv5(70x6,p:29), High Card Lv4(35x4,p:6), Straight Lv3(90x10,p:4), Straight Flush Lv3(180x16,p:0), Four of a Kind Lv2(90x10,p:1), Full House Lv2(65x6,p:1) | MostPlayed:Pair
LAST PLAY: Pair (110 x 122.5 = 13,475)
HUD: selecting_hand | A8 | $38 | H:1 D:0 | 56,664/75,000 | Boss:Verdant Leaf | Jokers:Hanging Chad,Green Joker,The Duo,Ancient Joker,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `22310` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `02131cd6f327ce631fe4b19f27b0673c9422ed20aee3f86e51f198fed8e1865a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Ice Cream, Sly Joker, Hanging Chad, Jolly Joker | - | `1,770` |
| 2 | The Arm | Smiley Face, Mystic Summit | - | `3,840` |
| 3 | The Fish | Half Joker | - | `4,650` |
| 4 | The House | Seltzer, Scary Face | - | `9,805` |
| 5 | The Wall | Gros Michel | - | `22,310` |

### Peak-Hand Turn Snapshot (Turn `100`, Ante `5`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `230.0 x 97.0 = 22310`
- **Jokers:** `Hanging Chad, Smiley Face, Half Joker, Scary Face, Gros Michel`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $21 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/11,000 | BestHand: 9,805
ACTIVE BLIND: Small Blind (11,000)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [3] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
  [4] Gros Michel [Holo] - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] QH(Gold) | [1] QC | [2] QD(Steel) | [3] JS(Steel) | [4] 7S | [5] 7D | [6] 4S | [7] 3D
DECK (43/51 left): S:10 H:12 C:11 D:10 | Ranks: A:3 K:4 Q:1 J:3 10:4 9:4 8:4 7:2 6:4 5:4 4:3 3:3 2:4
DECK MODS: Enh:Glass:1,Steel:1,Gold:1 | Seals:PurpleSeal:1 | Special:[Glass K:1,PurpleSeal Steel A:1,Gold A:1]
HAND LEVELS: High Card Lv4(35x4,p:7), Pair Lv2(25x3,p:9), Two Pair Lv2(40x3,p:3), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: High Card (135 x 47 = 6,345)
HUD: selecting_hand | A5 | $21 | H:4 D:4 | 0/11,000 | Boss:The Wall | Jokers:Hanging Chad,Smiley Face,Half Joker,Scary Face,Gros Michel
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `12702` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `bde0773e1599aeb7d311f4cac3cac2f047ba7311608f5a08615b1264efe90370`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd | - | `532` |
| 2 | The House | Fibonacci, Zany Joker, Smiley Face | - | `12,702` |
| 3 | The Tooth | Mystic Summit | Clearance Sale | `8,820` |
| 4 | The Water | Gros Michel, Scary Face | - | `12,546` |
| 5 | The Pillar | - | - | `7,544` |

### Peak-Hand Turn Snapshot (Turn `34`, Ante `2`)
- **Blind:** `The House` (`bl_house`) | **Score Breakdown:** `Flush` -> `174.0 x 73.0 = 12702`
- **Jokers:** `Odd Todd, Fibonacci, Zany Joker, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/1,600 | BestHand: 4,256
ACTIVE BLIND: The House (1,600): First hand is drawn face down
JOKERS (4/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [2] Zany Joker [Holo] - +12 Mult if played hand contains a Three of a Kind [sell:$3]
  [3] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Magician: none
HAND (8): [0] AD | [1] KD(Lucky) | [2] JC | [3] 5H | [4] 5D | [5] 4C | [6] 3D | [7] 2D
DECK (44/52 left): S:13 H:12 C:11 D:8 | Ranks: A:3 K:3 Q:4 J:3 10:4 9:4 8:4 7:4 6:4 5:2 4:3 3:3 2:3
DECK MODS: Enh:Glass:1 | Special:[Glass 6:1]
HAND LEVELS: Flush Lv2(50x6,p:2), Two Pair Lv2(40x3,p:2), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Four of a Kind
LAST PLAY: Two Pair (112 x 38 = 4,256)
HUD: selecting_hand | A2 | $20 | H:4 D:2 | 0/1,600 | Boss:The House | Jokers:Odd Todd,Fibonacci,Zany Joker,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `11625` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `9c25f832e520e7bbac674dbbcdef197defb59a2d7382cf6af8438abde55caa23`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,932` |
| 3 | The Hook | Bootstraps, Odd Todd, Diet Cola | - | `4,266` |
| 4 | The Wheel | Green Joker, Smiley Face, Arrowhead | - | `8,092` |
| 5 | The Arm | Card Sharp | - | `11,625` |
| 6 | - | - | - | `7,600` |

### Peak-Hand Turn Snapshot (Turn `129`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `125.0 x 93.0 = 11625`
- **Jokers:** `Spare Trousers, Bootstraps, Smiley Face, Arrowhead, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 11,515/16,500 | BestHand: 8,835
ACTIVE BLIND: Big Blind (16,500)
TAGS: Double Tag (Gives a copy of the next selected Tag (excluding Double Tag))
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+14M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [3] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AC(Mult) | [1] JD(Bonus) | [2] 10D | [3] 7S | [4] 5S | [5] 4S | [6] 3D | [7] 2H
DECK (39/53 left): S:5 H:13 C:11 D:10 | Ranks: A:2 K:5 Q:3 J:3 10:2 9:3 8:3 7:2 6:4 5:3 4:3 3:3 2:3
DECK MODS: Enh:Glass:1 | Ed:Holo:1 | Special:[Glass K:1,Holo 6:1]
HAND LEVELS: Flush Lv5(95x12,p:4), High Card Lv4(35x4,p:6), Two Pair Lv2(40x3,p:4), Pair Lv2(25x3,p:3), Full House Lv1(40x4,p:3), Straight Lv1(30x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: High Card (145 x 31 = 4,495)
HUD: selecting_hand | A5 | $20 | H:2 D:4 | 11,515/16,500 | Boss:The Arm | Jokers:Spare Trousers,Bootstraps,Smiley Face,Arrowhead,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```


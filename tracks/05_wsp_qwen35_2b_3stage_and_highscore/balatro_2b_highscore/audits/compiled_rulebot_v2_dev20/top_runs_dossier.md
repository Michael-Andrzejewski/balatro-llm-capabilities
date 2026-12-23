# Overseer-AI Compliance & High-Score Dossier: `compiled_rulebot_v2_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.683830e+4` (log10: `4.671`)
- **Geometric Mean Best Hand:** `8.569074e+3` (mean log10: `3.933`)
- **Max Best Hand:** `450846` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `15.0%` (3/20) | **Mean Ante:** `5.00` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 10 | Yes | `450,846` | Yes | **PASS** | `0c70defe943a` |
| 2 | `BHS70008` | 1 | 10 | Yes | `174,775` | Yes | **PASS** | `99ac15d79d4c` |
| 3 | `BHS70019` | 1 | 8 | Yes | `102,492` | Yes | **PASS** | `158f8ae72610` |
| 4 | `BHS70001` | 1 | 7 | No | `82,620` | Yes | **PASS** | `f1528b4e9b10` |
| 5 | `BHS70014` | 1 | 7 | No | `33,813` | Yes | **PASS** | `e17f901b6293` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `450846` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `0c70defe943ab3ccbd1a4c1e44d6688914212a39aec4f672aa39986c83dba9f7`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | - | `4,620` |
| 3 | The Hook | Brainstorm | - | `7,424` |
| 4 | The Goad | Cloud 9, Photograph | - | `7,980` |
| 5 | The Eye | Baseball Card | - | `9,438` |
| 6 | The Window | Blackboard, Card Sharp | - | `43,312` |
| 7 | The Ox | - | - | `82,080` |
| 8 | Amber Acorn | Faceless Joker, Blackboard, Photograph, Faceless Joker, Brainstorm, Card Sharp, Constellation | - | `193,536` |
| 9 | The Club | - | Director's Cut | `205,821` |
| 10 | The Manacle | - | - | `450,846` |

### Peak-Hand Turn Snapshot (Turn `276`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `115.0 x 3920.4000000000046 = 450846`
- **Jokers:** `Constellation, Photograph, Blackboard, Card Sharp, Brainstorm`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 44,431/840,000 | BestHand: 205,821
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (5/5):
  [0] Constellation (now:x3.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (8): [0] QC(RedSeal) | [1] KS | [2] KC | [3] JS | [4] 7H | [5] 6S | [6] 6H | [7] 2C
DECK (28/51 left): S:8 H:6 C:8 D:6 | Ranks: A:1 K:1 Q:2 J:3 10:3 9:4 8:3 7:1 5:2 4:3 3:3 2:2
DECK MODS: Enh:Glass:1 | Seals:RedSeal:1 | Special:[RedSeal K:1,Glass A:1]
HAND LEVELS: High Card Lv10(95x10,p:29), Flush Lv7(125x16,p:7), Two Pair Lv5(100x6,p:8), Four of a Kind Lv5(180x19,p:0), Full House Lv4(115x10,p:1), Three of a Kind Lv3(70x7,p:2), Straight Flush Lv3(180x16,p:0), Pair Lv2(25x3,p:2) | MostPlayed:High Card
LAST PLAY: High Card (136 x 326.7 = 44,431)
HUD: selecting_hand | A10 | $3 | H:3 D:0 | 44,431/840,000 | Boss:The Manacle | Jokers:Constellation,Photograph,Blackboard,Card Sharp,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,4,6]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `174775` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `99ac15d79d4c94e01b85c7d9ef1a06282722b0eb0cd53d9df53e327493200dd9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Fibonacci, Smiley Face, Hologram | - | `10,092` |
| 3 | The Tooth | - | Clearance Sale | `16,830` |
| 4 | The Water | - | - | `9,360` |
| 5 | The Pillar | - | - | `21,840` |
| 6 | The Fish | Sock and Buskin, Blueprint | Liquidation | `66,628` |
| 7 | The Serpent | Ancient Joker, Mail-In Rebate, The Idol, Popcorn | Grabber | `134,418` |
| 8 | Cerulean Bell | Mime | - | `174,775` |
| 9 | The Mouth | Lusty Joker | - | `154,880` |
| 10 | - | - | Crystal Ball | `136,552` |

### Peak-Hand Turn Snapshot (Turn `202`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `268.0 x 652.1484375 = 174775`
- **Jokers:** `Popcorn, Sock and Buskin, Ancient Joker, Blueprint, Hologram`
- **Vouchers:** `Clearance Sale, Grabber, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R21 | PHASE: selecting_hand
Money: $13 (cap:$25) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/50,000 | BestHand: 134,418
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Liquidation (All cards and packs in shop are 50% off)
JOKERS (5/5):
  [0] Popcorn [Foil] (now:+16M) - +20 Mult, -4 Mult per round played [sell:$1]
  [1] Sock and Buskin - Retrigger all played face cards [sell:$1]
  [2] Ancient Joker (target:Diamonds) - Each played card of active suit gives X1.5 Mult when scored [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$2]
  [4] Hologram (now:x3.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$1]
CONSUMABLES (2/2) | LastTarot/Planet: Uranus:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] JC | [1] JD | [2] 9C | [3] 9D | [4] 8C | [5] 7D | [6] 6C | [7] 6D
DECK (54/62 left): S:17 H:12 C:12 D:13 | Ranks: A:7 K:6 Q:4 J:2 10:5 9:3 8:4 7:3 6:3 5:4 4:4 3:4 2:5
DECK MODS: Enh:Lucky:2,Glass:2,Bonus:2,Mult:1,Steel:1 | Ed:Foil:1 | Special:[Lucky A:1,Mult A:1,Glass Q:1,Bonus 4:1]
HAND LEVELS: Two Pair Lv8(160x9,p:15), Pair Lv6(85x7,p:7), High Card Lv5(45x5,p:2), Full House Lv3(90x8,p:2), Three of a Kind Lv3(70x7,p:0), Straight Flush Lv2(140x12,p:2), Flush Lv2(50x6,p:1), Straight Lv1(30x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (216 x 295.8 = 63,882)
HUD: selecting_hand | A8 | $13 | H:5 D:4 | 0/50,000 | Boss:Cerulean Bell | Jokers:Popcorn,Sock and Buskin,Ancient Joker,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `102492` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `158f8ae7261014845eace1f8b5ccd733096639b685e43e573bd85264350e2920`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `256` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `1,584` |
| 3 | The Water | - | - | `4,624` |
| 4 | The Mouth | Sock and Buskin, Baron | - | `13,515` |
| 5 | The Wall | - | Paint Brush | `102,492` |
| 6 | The Head | - | - | `80,240` |
| 7 | The Club | Mime | - | `77,046` |
| 8 | Verdant Leaf | Photograph | - | `50,321` |

### Peak-Hand Turn Snapshot (Turn `121`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `219.0 x 468.0 = 102492`
- **Jokers:** `Burnt Joker, Hanging Chad, Sock and Buskin, Baron, Card Sharp`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 13,526/16,500 | BestHand: 29,376
ACTIVE BLIND: Big Blind (16,500)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [3] Baron - Each King held in hand gives X1.5 Mult [sell:$4]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (9): [0] AH(Glass) | [1] AD | [2] KD | [3] 8D | [4] 5S | [5] 5C | [6] 4S | [7] 3D | [8] 2C
DECK (12/45 left): S:3 H:3 C:3 D:3 | Ranks: K:3 Q:1 J:1 9:1 7:2 6:1 4:1 3:1 2:1
HAND LEVELS: Pair Lv12(175x13,p:20), High Card Lv3(25x3,p:2), Two Pair Lv2(40x3,p:4), Flush Lv2(50x6,p:0), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (187 x 58.5 = 10,939)
HUD: selecting_hand | A5 | $25 | H:2 D:0 | 13,526/16,500 | Boss:The Wall | Jokers:Burnt Joker,Hanging Chad,Sock and Buskin,Baron,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `82620` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `f1528b4e9b102156e72bcaa0d8c93cd39edcdd2bd6e8616032ccc8d104e9827d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | Hiker | Reroll Surplus | `6,552` |
| 5 | The Arm | Card Sharp, Blueprint, Trading Card, Mail-In Rebate | - | `64,584` |
| 6 | The House | Mime | - | `82,620` |
| 7 | The Psychic | Hanging Chad | - | `51,408` |

### Peak-Hand Turn Snapshot (Turn `144`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `204.0 x 405.0 = 82620`
- **Jokers:** `Trading Card, Mail-In Rebate, Spare Trousers, Blueprint, Card Sharp`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 7,722/20,000 | BestHand: 64,584
ACTIVE BLIND: Small Blind (20,000)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
  [1] Mail-In Rebate (target:7) - Earn $5 for each discarded card of active rank [sell:$2]
  [2] Spare Trousers [Foil] (now:+32M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS(Mult) | [1] AC(Steel) | [2] QD(+5c) | [3] 10C(+5c) | [4] 6H | [5] 6C | [6] 5C | [7] 3D
DECK (39/52 left): S:10 H:10 C:8 D:11 | Ranks: K:4 Q:3 J:3 10:3 9:4 8:4 7:4 6:2 5:3 4:4 3:1 2:4
DECK MODS: Enh:Bonus:2 | Special:[Bonus J:2]
HAND LEVELS: Two Pair Lv6(120x7,p:13), Flush Lv5(95x12,p:5), Pair Lv3(40x4,p:0), Straight Lv2(60x7,p:2), Four of a Kind Lv2(90x10,p:0), High Card Lv2(15x2,p:0), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (198 x 39 = 7,722)
HUD: selecting_hand | A6 | $18 | H:3 D:4 | 7,722/20,000 | Boss:The House | Jokers:Trading Card,Mail-In Rebate,Spare Trousers,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `33813` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `e17f901b6293093dc3a056465efb2a4f0e4245e43401446d7a26278a92835d4a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Business Card | - | `420` |
| 2 | The Needle | - | - | `1,817` |
| 3 | The Window | Odd Todd, Bull | Seed Money | `3,565` |
| 4 | The Goad | Arrowhead | - | `7,600` |
| 5 | The Pillar | Card Sharp, Constellation | - | `14,840` |
| 6 | The Head | The Duo, Acrobat | - | `33,813` |
| 7 | - | - | Paint Brush | `19,008` |

### Peak-Hand Turn Snapshot (Turn `196`, Ante `6`)
- **Blind:** `The Head` (`bl_head`) | **Score Breakdown:** `Two Pair` -> `85.0 x 397.80000000000007 = 33813`
- **Jokers:** `Swashbuckler, The Duo, Card Sharp, Acrobat, Constellation`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $53 (cap:$50) | Hands: 1 Discards: 0 HandSize: 8 | Score: 24,574/40,000 | BestHand: 26,438
ACTIVE BLIND: The Head (40,000): All Heart cards are debuffed
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Swashbuckler (now:+13M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] Constellation (now:x1.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Venus: none
HAND (8): [0] KS | [1] KC | [2] 10D | [3] 6C | [4] 5S | [5] 5H(DEBUFF) | [6] 3H(DEBUFF) | [7] 2D
DECK (14/46 left): S:4 H:4 C:3 D:3 | Ranks: A:1 K:1 Q:1 J:2 10:2 9:2 5:1 4:2 3:1 2:1
DECK MODS: Enh:Steel:1,Gold:1,Glass:1,Bonus:1 | Special:[Steel J:1,Gold A:1,Glass K:1,Bonus Q:1]
HAND LEVELS: High Card Lv4(35x4,p:2), Two Pair Lv3(60x4,p:17), Full House Lv3(90x8,p:9), Straight Lv3(90x10,p:6), Pair Lv2(25x3,p:2), Three of a Kind Lv2(50x5,p:2), Four of a Kind Lv2(90x10,p:1), Flush Lv1(35x4,p:8) | MostPlayed:Two Pair
LAST PLAY: Two Pair (84 x 132.6 = 11,138)
HUD: selecting_hand | A6 | $53 | H:1 D:0 | 24,574/40,000 | Boss:The Head | Jokers:Swashbuckler,The Duo,Card Sharp,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5]}}
</tool_call>
```


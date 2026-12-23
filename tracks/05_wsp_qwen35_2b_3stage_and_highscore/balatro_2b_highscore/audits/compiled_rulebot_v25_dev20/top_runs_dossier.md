# Overseer-AI Compliance & High-Score Dossier: `compiled_rulebot_v25_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.118395e+4` (log10: `4.709`)
- **Geometric Mean Best Hand:** `1.247783e+4` (mean log10: `4.096`)
- **Max Best Hand:** `465696` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `20.0%` (4/20) | **Mean Ante:** `5.45` | **Max Ante:** `11`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 11 | Yes | `465,696` | Yes | **PASS** | `a59e461162f4` |
| 2 | `BHS70014` | 1 | 9 | Yes | `271,857` | Yes | **PASS** | `bedad17f8032` |
| 3 | `BHS70001` | 1 | 7 | No | `76,032` | Yes | **PASS** | `b250072c35f9` |
| 4 | `BHS70016` | 1 | 8 | Yes | `50,083` | Yes | **PASS** | `d502950e6a70` |
| 5 | `BHS70008` | 1 | 9 | Yes | `39,424` | Yes | **PASS** | `68b7f734e569` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `465696` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `a59e461162f4bbc94d7fe88f1430e27efb657eaace5aeafce31a8532e0010141`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | Grabber | `4,620` |
| 3 | The Hook | Brainstorm, Photograph | - | `7,620` |
| 4 | The Goad | - | - | `8,400` |
| 5 | The Eye | Hanging Chad, Hologram | - | `55,440` |
| 6 | The Window | Blackboard | Blank | `93,161` |
| 7 | The Ox | - | - | `45,158` |
| 8 | Amber Acorn | Hanging Chad, Blackboard, Brainstorm, Hologram, Constellation | - | `90,093` |
| 9 | The Club | Photograph | Director's Cut | `246,960` |
| 10 | The Manacle | - | - | `465,696` |
| 11 | - | - | - | `456,960` |

### Peak-Hand Turn Snapshot (Turn `305`, Ante `10`)
- **Blind:** `The Manacle` (`bl_manacle`) | **Score Breakdown:** `High Card` -> `105.0 x 4435.200000000003 = 465696`
- **Jokers:** `Hologram, Photograph, Constellation, Blackboard, Brainstorm`
- **Vouchers:** `Blank, Director's Cut, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 3 Discards: 0 HandSize: 7 | Score: 581,116/1,120,000 | BestHand: 441,408
ACTIVE BLIND: The Manacle (1,120,000): -1 Hand Size
VOUCHERS (3): Blank (Does nothing?), Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Hologram (now:x4M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Constellation (now:x3.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: The Hanged Man:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (7): [0] QS(Mult) | [1] JH | [2] 10S | [3] 7S | [4] 7C | [5] 5S | [6] 4S
DECK (36/63 left): S:7 H:12 C:7 D:9 Stone:1 | Ranks: A:1 K:3 Q:3 10:5 9:3 8:3 7:1 6:6 5:3 4:1 3:2 2:4
DECK MODS: Enh:Steel:2,Mult:1,Bonus:1,Stone:1,Gold:1,Lucky:1,Glass:1 | Seals:RedSeal:1,BlueSeal:1 | Special:[Mult Q:1,Bonus 10:1,RedSeal Stone Stone:1,Gold 10:1]
HAND LEVELS: High Card Lv10(95x10,p:36), Flush Lv6(110x14,p:5), Two Pair Lv5(100x6,p:9), Four of a Kind Lv5(180x19,p:1), Full House Lv4(115x10,p:1), Pair Lv3(40x4,p:0), Straight Flush Lv3(180x16,p:0), Three of a Kind Lv3(70x7,p:0) | MostPlayed:High Card
LAST PLAY: Two Pair (147 x 950.4 = 139,708)
HUD: selecting_hand | A10 | $0 | H:3 D:0 | 581,116/1,120,000 | Boss:The Manacle | Jokers:Hologram,Photograph,Constellation,Blackboard,Brainstorm
LEGAL TOOLS: play_hand(cards 0..6), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `271857` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `bedad17f8032cc5654a6e93ce79d932cb30d25b08f56dfa1e51a721a9f492afd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Business Card | - | `420` |
| 2 | The Needle | - | - | `1,817` |
| 3 | The Window | Odd Todd, Bull | Seed Money | `4,025` |
| 4 | The Goad | Arrowhead | - | `6,144` |
| 5 | The Pillar | Card Sharp, Constellation | - | `9,048` |
| 6 | The Head | The Duo, Acrobat | - | `50,544` |
| 7 | The Arm | Erosion | Paint Brush | `87,120` |
| 8 | Amber Acorn | Hanging Chad, Hanging Chad, Card Sharp, Erosion, Acrobat, Constellation, The Duo | - | `118,272` |
| 9 | The Flint | - | - | `271,857` |

### Peak-Hand Turn Snapshot (Turn `301`, Ante `9`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `168.0 x 1618.200000000001 = 271857`
- **Jokers:** `Erosion, Hanging Chad, Card Sharp, Acrobat, The Duo, Constellation`
- **Vouchers:** `Paint Brush, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R24 | PHASE: selecting_hand
Money: $10 (cap:$50) | Hands: 1 Discards: 0 HandSize: 9 | Score: 59,814/110,000 | BestHand: 118,272
ACTIVE BLIND: Small Blind (110,000)
VOUCHERS (2): Paint Brush (+1 hand size), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (6/6):
  [0] Erosion [Neg] - +4 Mult for each card below starting deck size [sell:$5]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [5] Constellation (now:x2.9M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Pluto:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (9): [0] AC | [1] KS | [2] KD | [3] 5C | [4] 4S | [5] 4C | [6] 4D | [7] 3H | [8] 2C
DECK (13/46 left): S:4 H:2 C:2 D:5 | Ranks: K:2 Q:1 J:3 10:1 9:1 8:1 6:1 5:1 3:1 2:1
DECK MODS: Enh:Glass:1,Steel:1,Bonus:1 | Special:[Glass K:1,Steel J:1,Bonus K:1]
HAND LEVELS: Two Pair Lv6(120x7,p:24), Straight Lv6(180x19,p:6), High Card Lv5(45x5,p:3), Full House Lv3(90x8,p:10), Pair Lv3(40x4,p:7), Flush Lv3(65x8,p:6), Three of a Kind Lv3(70x7,p:4), Four of a Kind Lv3(120x13,p:0) | MostPlayed:Two Pair
LAST PLAY: Straight (233 x 124.7 = 29,055)
HUD: selecting_hand | A9 | $10 | H:1 D:0 | 59,814/110,000 | Boss:The Flint | Jokers:Erosion,Hanging Chad,Card Sharp,Acrobat,The Duo,Constellation
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `76032` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `b250072c35f9626e34d0f031b1bba133add6c97d4bff8fad001a960ab579a89e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | - | - | `6,552` |
| 5 | The Arm | Card Sharp, Blueprint, Trading Card, Mail-In Rebate | - | `76,032` |
| 6 | The House | Mime, Bloodstone | - | `40,106` |
| 7 | - | Hanging Chad | Seed Money | `14,215` |

### Peak-Hand Turn Snapshot (Turn `116`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `176.0 x 432.0 = 76032`
- **Jokers:** `Trading Card, Spare Trousers, Supernova, Blueprint, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 14,904/16,500 | BestHand: 7,728
ACTIVE BLIND: Big Blind (16,500)
JOKERS (5/5):
  [0] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
  [1] Spare Trousers [Foil] (now:+26M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AS | [1] AC(Steel) | [2] AD | [3] 8C | [4] 7H | [5] 5C | [6] 2H | [7] 2D
DECK (34/52 left): S:4 H:10 C:9 D:11 | Ranks: A:1 K:3 Q:2 J:4 10:4 9:4 8:2 7:1 6:3 5:2 4:3 3:3 2:2
DECK MODS: Enh:Bonus:2 | Special:[Bonus J:2]
HAND LEVELS: Two Pair Lv5(100x6,p:10), Flush Lv4(80x10,p:5), High Card Lv3(25x3,p:0), Straight Lv2(60x7,p:2), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Flush (156 x 46 = 7,176)
HUD: selecting_hand | A5 | $25 | H:2 D:4 | 14,904/16,500 | Boss:The Arm | Jokers:Trading Card,Spare Trousers,Supernova,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `50083` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `d502950e6a700fcc83fb0cafbd405d5bfa96bd750357347a3dc259cb47663f0e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Constellation | - | `1,128` |
| 2 | The Mouth | Sly Joker | - | `616` |
| 3 | The Mark | - | - | `2,400` |
| 4 | The Goad | Raised Fist, Golden Joker, Delayed Gratification | - | `5,740` |
| 5 | The Hook | Even Steven, Ancient Joker, Blueprint, Photograph | - | `17,424` |
| 6 | The Arm | Reserved Parking, Acrobat | - | `26,046` |
| 7 | The Wheel | - | Reroll Surplus | `50,083` |
| 8 | Amber Acorn | - | - | `39,947` |

### Peak-Hand Turn Snapshot (Turn `185`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `235.0 x 213.1200000000002 = 50083`
- **Jokers:** `Sly Joker, Photograph, Ancient Joker, Acrobat, Blueprint, Constellation`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 7 | Score: 0/35,000 | BestHand: 26,046
ACTIVE BLIND: Small Blind (35,000)
JOKERS (6/6):
  [0] Sly Joker [Neg] - +50 Chips if played hand contains a Pair [sell:$4]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Ancient Joker [Foil] (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [3] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
  [4] Blueprint - Copies ability of Joker to the right [sell:$5]
  [5] Constellation (now:x2.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (7): [0] QH | [1] QC | [2] QD | [3] 10C | [4] 5C | [5] 4D | [6] 3C
DECK (44/51 left): S:13 H:11 C:9 D:11 | Ranks: A:4 K:3 Q:1 J:4 10:3 9:4 8:4 7:4 6:4 5:3 4:3 3:3 2:4
DECK MODS: Enh:Glass:1,Gold:1 | Seals:RedSeal:1 | Special:[RedSeal A:1,Glass A:1,Gold K:1]
HAND LEVELS: Pair Lv8(115x9,p:35), Four of a Kind Lv3(120x13,p:2), Two Pair Lv2(40x3,p:4), Straight Lv2(60x7,p:3), High Card Lv2(15x2,p:1), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (208 x 95.2 = 19,805)
HUD: selecting_hand | A7 | $4 | H:4 D:4 | 0/35,000 | Boss:The Wheel | Jokers:Sly Joker,Photograph,Ancient Joker,Acrobat,Blueprint,Constellation
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `39424` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `68b7f734e5692de5b266d9c971ef380bc194cceefa1ea09c776ed6f6190e1b32`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,828` |
| 3 | The Tooth | Mystic Summit, Troubadour | Clearance Sale | `7,854` |
| 4 | The Water | - | - | `9,900` |
| 5 | The Pillar | - | - | `15,050` |
| 6 | The Fish | Half Joker | - | `19,760` |
| 7 | The Serpent | - | Grabber | `27,527` |
| 8 | Cerulean Bell | - | - | `39,424` |
| 9 | - | - | - | `34,428` |

### Peak-Hand Turn Snapshot (Turn `203`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `224.0 x 176.0 = 39424`
- **Jokers:** `Odd Todd, Abstract Joker, Mystic Summit, Half Joker, Hologram`
- **Vouchers:** `Clearance Sale, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 22,344/75,000 | BestHand: 27,527
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$1]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$1]
  [2] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [3] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [4] Hologram (now:x4M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Justice:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
HAND (8): [0] AS(Lucky) | [1] AC | [2] KS(Glass) | [3] KC | [4] 9C | [5] 9C | [6] 6C | [7] 2S
DECK (37/62 left): S:8 H:11 C:8 D:10 | Ranks: A:4 K:2 Q:2 J:4 10:5 9:2 8:4 7:2 6:3 5:2 4:2 3:2 2:3
DECK MODS: Enh:Mult:1,Lucky:1,Bonus:1,Glass:1 | Ed:Foil:1 | Special:[Mult A:1,Lucky K:1,Bonus A:1,Glass A:1]
HAND LEVELS: Two Pair Lv6(120x7,p:12), Pair Lv5(70x6,p:19), Full House Lv4(115x10,p:3), High Card Lv3(25x3,p:4), Flush Lv3(65x8,p:3), Three of a Kind Lv3(70x7,p:3), Four of a Kind Lv2(90x10,p:0), Five of a Kind Lv1(120x12,p:1) | MostPlayed:Pair
LAST PLAY: Flush (147 x 152 = 22,344)
HUD: selecting_hand | A8 | $1 | H:4 D:0 | 22,344/75,000 | Boss:Cerulean Bell | Jokers:Odd Todd,Abstract Joker,Mystic Summit,Half Joker,Hologram
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```


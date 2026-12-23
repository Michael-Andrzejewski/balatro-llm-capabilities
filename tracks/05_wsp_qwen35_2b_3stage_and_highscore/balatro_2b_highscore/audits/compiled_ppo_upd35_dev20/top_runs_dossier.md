# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd35_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.052735e+4` (log10: `4.485`)
- **Geometric Mean Best Hand:** `1.108550e+4` (mean log10: `4.045`)
- **Max Best Hand:** `184110` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `10.0%` (2/20) | **Mean Ante:** `5.10` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70019` | 1 | 7 | No | `184,110` | Yes | **PASS** | `ec642a7f0410` |
| 2 | `BHS70006` | 1 | 8 | Yes | `135,626` | Yes | **PASS** | `35e38f4de5fa` |
| 3 | `BHS70001` | 1 | 9 | Yes | `116,352` | Yes | **PASS** | `92bd4a8b903e` |
| 4 | `BHS70014` | 1 | 7 | No | `40,219` | Yes | **PASS** | `044fcf6b633d` |
| 5 | `BHS70008` | 1 | 7 | No | `23,942` | Yes | **PASS** | `2f444adc18bf` |

## 3.1 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184110` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `ec642a7f04109b25c1c537ae02c8581a0dff0e8b65e8aee0362512eac8fdd24d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `308` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `4,332` |
| 3 | The Water | - | - | `8,640` |
| 4 | The Mouth | Sock and Buskin | Grabber | `13,110` |
| 5 | The Wall | - | Paint Brush | `184,110` |
| 6 | The Head | - | - | `58,900` |
| 7 | The Club | Mime | - | `53,568` |

### Peak-Hand Turn Snapshot (Turn `139`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `190.0 x 969.0 = 184110`
- **Jokers:** `Burnt Joker, Shoot the Moon, Hanging Chad, Sock and Buskin, Card Sharp`
- **Vouchers:** `Grabber, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 43,848/44,000 | BestHand: 58,900
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
VOUCHERS (2): Grabber (Permanently gain +1 hand per round), Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Mars:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (9): [0] QH(Glass,Holo) | [1] QD | [2] QD | [3] 9D | [4] 7D | [5] 5S | [6] 5C | [7] 4S | [8] 3D
DECK (4/45 left): S:0 H:1 C:1 D:2 | Ranks: A:1 K:1 9:1 7:1
HAND LEVELS: Pair Lv9(130x10,p:21), High Card Lv7(65x7,p:5), Two Pair Lv3(60x4,p:4), Flush Lv3(65x8,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (170 x 108 = 18,360)
HUD: selecting_hand | A5 | $1 | H:2 D:0 | 43,848/44,000 | Boss:The Wall | Jokers:Burnt Joker,Shoot the Moon,Hanging Chad,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `135626` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `35e38f4de5fa17914d58633e4d04f69dd765b3e99d2b34750c035a50dda76ab4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | Grabber | `4,620` |
| 3 | The Hook | Brainstorm, Photograph, Acrobat | - | `7,620` |
| 4 | The Goad | - | - | `7,843` |
| 5 | The Eye | - | - | `19,785` |
| 6 | The Window | Blackboard | Blank | `135,626` |
| 7 | The Ox | - | - | `60,047` |
| 8 | Amber Acorn | Faceless Joker | - | `116,424` |

### Peak-Hand Turn Snapshot (Turn `161`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `156.0 x 869.4000000000003 = 135626`
- **Jokers:** `Blackboard, Photograph, Acrobat, Constellation, Brainstorm`
- **Vouchers:** `Blank, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 5 Discards: 3 HandSize: 8 | Score: 0/30,000 | BestHand: 19,785
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (2): Blank (Does nothing?), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Acrobat - X3 Mult on final hand of round [sell:$3]
  [3] Constellation (now:x2.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AH | [1] KS(Steel) | [2] KH | [3] KC | [4] 10H | [5] 10C | [6] 9H | [7] 6H
DECK (41/51 left): S:11 H:8 C:11 D:11 | Ranks: A:2 K:1 Q:4 J:3 10:2 9:3 8:4 7:4 6:3 5:4 4:4 3:3 2:4
DECK MODS: Enh:Mult:1 | Special:[Mult Q:1]
HAND LEVELS: Flush Lv6(110x14,p:4), High Card Lv5(45x5,p:29), Four of a Kind Lv4(150x16,p:0), Straight Lv4(120x13,p:0), Two Pair Lv3(60x4,p:3), Straight Flush Lv3(180x16,p:0), Full House Lv2(65x6,p:1), Five of a Kind Lv2(155x15,p:0) | MostPlayed:High Card
LAST PLAY: High Card (55 x 98.9 = 5,439)
HUD: selecting_hand | A6 | $4 | H:5 D:3 | 0/30,000 | Boss:The Window | Jokers:Blackboard,Photograph,Acrobat,Constellation,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `116352` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `92bd4a8b903e3160721e5c12197cc06e6f14f08782188390b034e05aec1acf0a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `3,588` |
| 4 | The Wheel | Green Joker | - | `5,475` |
| 5 | The Arm | Card Sharp, Blueprint | - | `46,305` |
| 6 | The House | Mime | - | `115,668` |
| 7 | The Psychic | Hanging Chad | Seed Money | `116,352` |
| 8 | Crimson Heart | - | Grabber | `99,360` |
| 9 | The Eye | - | - | `63,360` |

### Peak-Hand Turn Snapshot (Turn `150`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `202.0 x 576.0 = 116352`
- **Jokers:** `Spare Trousers, Green Joker, Mime, Blueprint, Card Sharp`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $21 (cap:$50) | Hands: 3 Discards: 4 HandSize: 8 | Score: 13,420/35,000 | BestHand: 115,668
ACTIVE BLIND: Small Blind (35,000)
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+30M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Green Joker (now:+23M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Mime - Retrigger all card held in hand abilities [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: The Magician:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (8): [0] JD | [1] 8D | [2] 7D | [3] 5S | [4] 4H | [5] 4D | [6] 2S | [7] 2D
DECK (38/51 left): S:8 H:10 C:11 D:9 | Ranks: A:2 K:2 Q:4 J:3 10:4 9:4 8:3 7:3 6:4 5:1 4:2 3:4 2:2
DECK MODS: Enh:Glass:1,Steel:1 | Special:[Glass Q:1,Steel A:1]
HAND LEVELS: Two Pair Lv7(140x8,p:12), Pair Lv4(55x5,p:7), Flush Lv4(80x10,p:5), High Card Lv3(25x3,p:2), Three of a Kind Lv2(50x5,p:2), Four of a Kind Lv2(90x10,p:0), Straight Lv1(30x4,p:5), Full House Lv1(40x4,p:3) | MostPlayed:Two Pair
LAST PLAY: Two Pair (220 x 61 = 13,420) +$20
HUD: selecting_hand | A7 | $21 | H:3 D:4 | 13,420/35,000 | Boss:The Psychic | Jokers:Spare Trousers,Green Joker,Mime,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,4,5,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `40219` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `044fcf6b633dac61b73e65d7ee20853a086c6cab07f2467f259420e53304eafb`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Business Card | - | `420` |
| 2 | The Needle | - | - | `1,817` |
| 3 | The Window | Odd Todd, Bull | Seed Money | `3,914` |
| 4 | The Goad | Arrowhead | - | `4,199` |
| 5 | The Pillar | Card Sharp, Constellation | - | `14,840` |
| 6 | The Head | The Duo, Acrobat | - | `40,219` |
| 7 | - | - | Paint Brush | `21,384` |

### Peak-Hand Turn Snapshot (Turn `185`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `84.0 x 478.8000000000001 = 40219`
- **Jokers:** `Swashbuckler, The Duo, Acrobat, Card Sharp, Constellation`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $53 (cap:$50) | Hands: 1 Discards: 0 HandSize: 8 | Score: 19,202/30,000 | BestHand: 18,698
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Swashbuckler (now:+13M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [2] Acrobat - X3 Mult on final hand of round [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Constellation (now:x1.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] KH(Steel) | [1] 10D | [2] 8H | [3] 8C | [4] 6S | [5] 4H | [6] 4D | [7] 3C
DECK (10/46 left): S:4 H:1 C:3 D:2 | Ranks: A:1 J:1 10:1 9:3 8:1 6:1 5:1 4:1
HAND LEVELS: Two Pair Lv3(60x4,p:18), Flush Lv3(65x8,p:7), Full House Lv3(90x8,p:5), High Card Lv3(25x3,p:5), Straight Lv3(90x10,p:5), Pair Lv2(25x3,p:3), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Two Pair
LAST PLAY: Two Pair (84 x 159.6 = 13,406)
HUD: selecting_hand | A6 | $53 | H:1 D:0 | 19,202/30,000 | Boss:The Head | Jokers:Swashbuckler,The Duo,Acrobat,Card Sharp,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `23942` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `2f444adc18bf47db2a37d7baa7e24b2af97756d9e9151c6d0ff9adedd57e1f64`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,828` |
| 3 | The Tooth | Half Joker | - | `9,240` |
| 4 | The Water | Onyx Agate, Reserved Parking | - | `9,187` |
| 5 | The Pillar | - | - | `11,582` |
| 6 | The Fish | - | - | `16,302` |
| 7 | The Serpent | - | Grabber | `23,942` |

### Peak-Hand Turn Snapshot (Turn `163`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `139.0 x 172.25 = 23942`
- **Jokers:** `Odd Todd, Reserved Parking, Abstract Joker, Half Joker, Hologram`
- **Vouchers:** `Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/52,500 | BestHand: 17,342
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Reserved Parking - Each face card held in hand has 1 in 2 chance to give $1 [sell:$3]
  [2] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [3] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [4] Hologram (now:x3.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Earth:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] AS(Mult) | [1] AD(Glass) | [2] KC | [3] KD | [4] 10S | [5] 10C | [6] 7H | [7] 4C
DECK (53/61 left): S:14 H:12 C:12 D:15 | Ranks: A:3 K:4 Q:4 J:4 10:3 9:5 8:5 7:3 6:5 5:4 4:4 3:4 2:5
DECK MODS: Enh:Bonus:1,Lucky:1 | Ed:Foil:1 | Special:[Bonus 4:1,Lucky K:1,Foil 8:1]
HAND LEVELS: High Card Lv6(55x6,p:16), Pair Lv4(55x5,p:8), Two Pair Lv4(80x5,p:4), Flush Lv4(80x10,p:2), Full House Lv2(65x6,p:1), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:3), Straight Flush Lv1(100x8,p:2) | MostPlayed:High Card
LAST PLAY: Pair (123 x 130 = 15,990) +$2
HUD: selecting_hand | A7 | $5 | H:5 D:4 | 0/52,500 | Boss:The Serpent | Jokers:Odd Todd,Reserved Parking,Abstract Joker,Half Joker,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```


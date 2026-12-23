# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd02_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.587315e+4` (log10: `4.413`)
- **Geometric Mean Best Hand:** `1.195487e+4` (mean log10: `4.078`)
- **Max Best Hand:** `76032` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `10.0%` (2/20) | **Mean Ante:** `5.20` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70001` | 1 | 7 | No | `76,032` | Yes | **PASS** | `b250072c35f9` |
| 2 | `BHS70018` | 1 | 8 | No | `73,800` | Yes | **PASS** | `6141439dc4fd` |
| 3 | `BHS70006` | 1 | 8 | Yes | `70,530` | Yes | **PASS** | `184796179b1b` |
| 4 | `BHS70014` | 1 | 7 | No | `61,833` | Yes | **PASS** | `298743d121a8` |
| 5 | `BHS70008` | 1 | 9 | Yes | `54,400` | Yes | **PASS** | `0ea130552b97` |

## 3.1 Run Detail: Seed `BHS70001` (Stake 1)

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

## 3.2 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `73800` | **Final Ante:** `8` | **Won Ante 8:** `False`
- **Final State Hash:** `6141439dc4fd547edd658af8474ab1c49d58fbc63d05e9c4a379b68bc67965e0`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Lusty Joker, Scary Face, Golden Joker | - | `432` |
| 2 | The Mouth | Green Joker, To the Moon | - | `2,568` |
| 3 | The Fish | Hologram, Blueprint | - | `1,920` |
| 4 | The Needle | - | Seed Money | `6,525` |
| 5 | The Psychic | - | - | `18,144` |
| 6 | The Arm | The Duo | - | `26,145` |
| 7 | The Water | Blue Joker | - | `73,800` |
| 8 | - | Ancient Joker, Acrobat | - | `54,825` |

### Peak-Hand Turn Snapshot (Turn `187`, Ante `7`)
- **Blind:** `The Water` (`bl_water`) | **Score Breakdown:** `Two Pair` -> `180.0 x 410.0 = 73800`
- **Jokers:** `Scary Face, Blue Joker, Green Joker, Hologram, Blueprint, The Duo`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $0 (cap:$50) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/70,000 | BestHand: 66,300
ACTIVE BLIND: The Water (70,000): Start with 0 discards
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (6/6):
  [0] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [1] Blue Joker [Neg] - +2 Chips for each remaining card in deck [sell:$5]
  [2] Green Joker (now:+36M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Hologram (now:x2.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Blueprint - Copies ability of Joker to the right [sell:$5]
  [5] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
CONSUMABLES (1/2) | LastTarot/Planet: Saturn:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (8): [0] KD | [1] JS | [2] 10S | [3] 10C | [4] 5S | [5] 5H | [6] 4S | [7] 3S
DECK (45/53 left): S:9 H:12 C:9 D:14 Wild:1 Stone:1 | Ranks: A:4 K:3 Q:4 J:1 10:3 9:5 8:4 7:3 6:4 5:3 4:3 3:2 2:5
DECK MODS: Enh:Stone:1,Wild:1 | Seals:BlueSeal:1,RedSeal:1,GoldSeal:1 | Special:[BlueSeal 9:1,Stone Stone:1,RedSeal K:1,GoldSeal Wild K:1]
HAND LEVELS: Flush Lv4(80x10,p:5), Two Pair Lv3(60x4,p:11), Straight Lv3(90x10,p:0), Pair Lv2(25x3,p:18), High Card Lv2(15x2,p:10), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Two Pair (170 x 390 = 66,300)
HUD: selecting_hand | A7 | $0 | H:4 D:0 | 0/70,000 | Boss:The Water | Jokers:Scary Face,Blue Joker,Green Joker,Hologram,Blueprint,The Duo
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `70530` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `184796179b1b0433d1b14d518e38b4ce58b1bdef6b138468472caa38b49bd1ae`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | Grabber | `4,620` |
| 3 | The Hook | Brainstorm, Photograph | - | `7,620` |
| 4 | The Goad | - | - | `8,400` |
| 5 | The Eye | Hanging Chad, Hologram | - | `55,440` |
| 6 | The Window | Blackboard | Blank | `57,960` |
| 7 | The Ox | - | - | `45,158` |
| 8 | Amber Acorn | - | Antimatter | `70,530` |

### Peak-Hand Turn Snapshot (Turn `202`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `129.0 x 546.7500000000006 = 70530`
- **Jokers:** `Constellation, Hanging Chad, Blackboard, Hologram, Brainstorm`
- **Vouchers:** `Blank, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R21 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/50,000 | BestHand: 57,960
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (2): Blank (Does nothing?), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Constellation (now:x3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [3] Hologram (now:x2.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Pluto:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (8): [0] AD(RedSeal) | [1] AC(Gold) | [2] JD | [3] 10D | [4] 9C | [5] 7H | [6] 3S | [7] 3H
DECK (49/57 left): S:13 H:11 C:11 D:14 | Ranks: A:3 K:4 Q:4 J:4 10:4 9:3 8:6 7:3 6:4 5:4 4:4 3:2 2:4
DECK MODS: Enh:Mult:1 | Ed:Holo:1 | Seals:GoldSeal:1 | Special:[Mult Q:1,Holo 8:1,GoldSeal 8:1]
HAND LEVELS: High Card Lv9(85x9,p:20), Flush Lv6(110x14,p:1), Two Pair Lv5(100x6,p:8), Full House Lv4(115x10,p:1), Four of a Kind Lv3(120x13,p:0), Pair Lv3(40x4,p:0), Straight Flush Lv3(180x16,p:0), Three of a Kind Lv3(70x7,p:0) | MostPlayed:High Card
LAST PLAY: High Card (105 x 403.7 = 42,386)
HUD: selecting_hand | A8 | $0 | H:5 D:4 | 0/50,000 | Boss:Amber Acorn | Jokers:Constellation,Hanging Chad,Blackboard,Hologram,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,5,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `61833` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `298743d121a8144b2a6f3de3e2377896eaf2cfb057543ccbb79706a60a53f4e8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Business Card | - | `420` |
| 2 | The Needle | - | - | `1,817` |
| 3 | The Window | Odd Todd, Bull | Seed Money | `4,025` |
| 4 | The Goad | Arrowhead | - | `6,144` |
| 5 | The Pillar | Card Sharp, Constellation | - | `9,048` |
| 6 | The Head | The Duo, Acrobat | - | `61,833` |
| 7 | - | - | Paint Brush | `29,640` |

### Peak-Hand Turn Snapshot (Turn `202`, Ante `6`)
- **Blind:** `The Head` (`bl_head`) | **Score Breakdown:** `Two Pair` -> `113.0 x 547.2000000000002 = 61833`
- **Jokers:** `Swashbuckler, The Duo, Card Sharp, Acrobat, Constellation`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $50 (cap:$50) | Hands: 1 Discards: 0 HandSize: 8 | Score: 38,664/40,000 | BestHand: 50,544
ACTIVE BLIND: The Head (40,000): All Heart cards are debuffed
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Swashbuckler (now:+13M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] Constellation (now:x1.6M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Justice:
  [0] Venus - Level up Three of a Kind (+20 Chips, +2 Mult) (targets:0) [sell:$1]
HAND (8): [0] AH(Gold,DEBUFF) | [1] 9D | [2] 8H(DEBUFF) | [3] 8D | [4] 6C | [5] 5H(DEBUFF) | [6] 5D | [7] 3H(DEBUFF)
DECK (11/46 left): S:4 H:3 C:3 D:1 | Ranks: K:1 Q:1 J:2 10:2 9:1 4:2 3:1 2:1
DECK MODS: Enh:Steel:1,Bonus:1 | Special:[Steel J:1,Bonus K:1]
HAND LEVELS: Two Pair Lv5(100x6,p:16), Full House Lv4(115x10,p:6), Flush Lv3(65x8,p:6), Straight Lv3(90x10,p:4), High Card Lv3(25x3,p:2), Pair Lv2(25x3,p:7), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Two Pair
LAST PLAY: Two Pair (130 x 182.4 = 23,712)
HUD: selecting_hand | A6 | $50 | H:1 D:0 | 38,664/40,000 | Boss:The Head | Jokers:Swashbuckler,The Duo,Card Sharp,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `54400` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `0ea130552b97df671b6456b938e9b29e08c3e154435c2fc6474c42a237f87355`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,828` |
| 3 | The Tooth | Mystic Summit, Troubadour | Clearance Sale | `11,346` |
| 4 | The Water | - | - | `12,600` |
| 5 | The Pillar | - | - | `16,390` |
| 6 | The Fish | - | Liquidation | `19,448` |
| 7 | The Serpent | Chaos the Clown | Grabber | `28,158` |
| 8 | Cerulean Bell | - | - | `43,520` |
| 9 | - | - | - | `54,400` |

### Peak-Hand Turn Snapshot (Turn `238`, Ante `9`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `272.0 x 200.0 = 54400`
- **Jokers:** `Odd Todd, Chaos the Clown, Abstract Joker, Mystic Summit, Hologram`
- **Vouchers:** `Clearance Sale, Grabber, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R24 | PHASE: selecting_hand
Money: $6 (cap:$25) | Hands: 5 Discards: 0 HandSize: 8 | Score: 0/165,000 | BestHand: 43,520
ACTIVE BLIND: Big Blind (165,000)
TAGS: Negative Tag (Next base edition shop Joker is free and becomes Negative (+1 Joker slot))
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Liquidation (All cards and packs in shop are 50% off)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$1]
  [1] Chaos the Clown - 1 free Reroll per shop [sell:$1]
  [2] Abstract Joker - +3 Mult for each Joker card [sell:$1]
  [3] Mystic Summit - +15 Mult when 0 discards remaining [sell:$1]
  [4] Hologram (now:x4M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: Venus:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
HAND (8): [0] JH | [1] 8S | [2] 8H | [3] 8H(Holo) | [4] 8D | [5] 7S | [6] 7C | [7] 7D
DECK (42/62 left): S:8 H:11 C:12 D:10 Stone:1 | Ranks: A:4 K:4 Q:3 J:4 10:4 9:3 8:1 7:2 6:3 5:3 4:3 3:4 2:3
DECK MODS: Enh:Lucky:3,Bonus:2,Steel:1,Stone:1 | Special:[Lucky A:1,Steel K:1,Lucky K:1,Bonus 3:1]
HAND LEVELS: Two Pair Lv9(180x10,p:28), Pair Lv5(70x6,p:7), Full House Lv4(115x10,p:2), Three of a Kind Lv4(90x9,p:1), Flush Lv3(65x8,p:7), High Card Lv3(25x3,p:4), Four of a Kind Lv2(90x10,p:2), Straight Flush Lv2(140x12,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (272 x 160 = 43,520)
HUD: selecting_hand | A9 | $6 | H:5 D:0 | 0/165,000 | Boss:The Mouth | Jokers:Odd Todd,Chaos the Clown,Abstract Joker,Mystic Summit,Hologram
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,5,6]}}
</tool_call>
```


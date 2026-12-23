# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v2_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.650845e+4` (log10: `4.423`)
- **Geometric Mean Best Hand:** `7.463654e+3` (mean log10: `3.873`)
- **Max Best Hand:** `238464` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `15.0%` (3/20) | **Mean Ante:** `4.75` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 9 | Yes | `238,464` | Yes | **PASS** | `368afef7d9a3` |
| 2 | `BHS70001` | 1 | 9 | Yes | `86,433` | Yes | **PASS** | `4603a5ab2701` |
| 3 | `BHS70008` | 1 | 7 | No | `54,720` | Yes | **PASS** | `b9f3635277cd` |
| 4 | `BHS70003` | 1 | 8 | Yes | `30,750` | Yes | **PASS** | `1ab7cb2afac9` |
| 5 | `BHS70007` | 1 | 5 | No | `20,280` | Yes | **PASS** | `04bf81854a60` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `238464` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `368afef7d9a32bfb876740af4d731ae6f1cbb08777bbc926df660dde0a8838fc`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie | - | `640` |
| 2 | The Head | Wrathful Joker, Seeing Double, Sock and Buskin | - | `2,392` |
| 3 | The Hook | Lusty Joker, Brainstorm, Acrobat, Photograph | - | `3,124` |
| 4 | The Goad | Hallucination | - | `12,558` |
| 5 | The Eye | - | - | `54,144` |
| 6 | The Window | Blackboard, Card Sharp | - | `81,792` |
| 7 | The Ox | - | - | `190,512` |
| 8 | Amber Acorn | Photograph, Card Sharp, Brainstorm, Blackboard, Sock and Buskin | - | `99,360` |
| 9 | The Club | - | Director's Cut | `238,464` |

### Peak-Hand Turn Snapshot (Turn `311`, Ante `9`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `138.0 x 1728.0 = 238464`
- **Jokers:** `Blackboard, Sock and Buskin, Photograph, Card Sharp, Brainstorm`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R25 | PHASE: selecting_hand
Money: $23 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/165,000 | BestHand: 190,512
ACTIVE BLIND: Big Blind (165,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (5/5):
  [0] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [1] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] QS(Glass) | [1] 10S | [2] 8C | [3] 7C | [4] 6S | [5] 6C | [6] 5S | [7] 2S
DECK (38/50 left): S:7 H:11 C:10 D:10 | Ranks: A:2 K:4 Q:3 J:4 10:3 9:3 8:3 7:3 6:1 5:2 4:4 3:3 2:3
DECK MODS: Enh:Steel:2,Glass:2,Gold:1 | Seals:RedSeal:2 | Special:[Steel K:1,RedSeal K:1,Steel Q:1,Glass A:1]
HAND LEVELS: High Card Lv7(65x7,p:17), Flush Lv5(95x12,p:11), Two Pair Lv4(80x5,p:8), Pair Lv4(55x5,p:4), Straight Lv3(90x10,p:4), Straight Flush Lv3(180x16,p:1), Four of a Kind Lv3(120x13,p:0), Full House Lv2(65x6,p:2) | MostPlayed:High Card
LAST PLAY: Pair (125 x 960 = 120,000)
HUD: selecting_hand | A9 | $23 | H:4 D:3 | 0/165,000 | Boss:The Club | Jokers:Blackboard,Sock and Buskin,Photograph,Card Sharp,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `86433` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `4603a5ab2701798ce14d80627f2cc443f3afed6cea1909f37fbab4763efe7058`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Bootstraps, Egg, Castle | - | `5,796` |
| 4 | The Wheel | Smiley Face, Arrowhead | Reroll Surplus | `7,020` |
| 5 | The Arm | Card Sharp, Blueprint | - | `23,660` |
| 6 | The House | Ramen | - | `79,902` |
| 7 | The Psychic | - | - | `86,433` |
| 8 | Crimson Heart | - | Grabber | `61,977` |
| 9 | The Eye | - | Overstock | `60,480` |

### Peak-Hand Turn Snapshot (Turn `267`, Ante `7`)
- **Blind:** `The Psychic` (`bl_psychic`) | **Score Breakdown:** `Two Pair` -> `232.0 x 372.5567999999999 = 86433`
- **Jokers:** `Spare Trousers, Bootstraps, Card Sharp, Blueprint, Ramen`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $24 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 42,388/70,000 | BestHand: 79,902
ACTIVE BLIND: The Psychic (70,000): Must play 5 cards
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+20M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Ramen (now:x1.68M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] AS(Lucky) | [1] AS(Foil) | [2] AD | [3] KS(Gold) | [4] 10C | [5] 5H | [6] 5D | [7] 4D
DECK (10/52 left): S:2 H:4 C:1 D:3 | Ranks: A:1 K:1 Q:1 10:1 8:1 4:1 3:1 2:3
DECK MODS: Enh:Mult:1 | Special:[Mult A:1]
HAND LEVELS: Pair Lv6(85x7,p:10), High Card Lv6(55x6,p:5), Two Pair Lv5(100x6,p:8), Flush Lv4(80x10,p:5), Three of a Kind Lv2(50x5,p:4), Full House Lv2(65x6,p:2), Straight Lv1(30x4,p:4) | MostPlayed:Two Pair
LAST PLAY: Pair (147 x 98.8 = 14,521)
HUD: selecting_hand | A7 | $24 | H:1 D:0 | 42,388/70,000 | Boss:The Psychic | Jokers:Spare Trousers,Bootstraps,Card Sharp,Blueprint,Ramen
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `54720` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `b9f3635277cddb78d987c61bab9e112c5a16400860bc8af567d21a10b7a22fa4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd | - | `548` |
| 2 | The House | Fibonacci, Zany Joker, Smiley Face | - | `12,702` |
| 3 | The Tooth | Mystic Summit | Clearance Sale | `8,820` |
| 4 | The Water | Gros Michel, Scary Face | - | `10,800` |
| 5 | The Pillar | - | - | `9,600` |
| 6 | The Fish | Cavendish, Sock and Buskin, Blueprint | Liquidation | `31,680` |
| 7 | The Serpent | - | - | `54,720` |

### Peak-Hand Turn Snapshot (Turn `188`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `190.0 x 288.0 = 54720`
- **Jokers:** `Fibonacci, Smiley Face, Sock and Buskin, Cavendish, Blueprint`
- **Vouchers:** `Clearance Sale, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $21 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 46,656/52,500 | BestHand: 31,680
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Liquidation (All cards and packs in shop are 50% off)
JOKERS (5/5):
  [0] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$1]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$1]
  [4] Blueprint - Copies ability of Joker to the right [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] AH(Steel) | [1] KH | [2] KD(Lucky) | [3] QH | [4] 9C | [5] 7H | [6] 5C | [7] 5D
DECK (13/51 left): S:3 H:2 C:4 D:4 | Ranks: A:2 K:1 Q:2 J:2 9:1 8:1 7:1 6:2 5:1
HAND LEVELS: Two Pair Lv7(140x8,p:22), Pair Lv7(100x8,p:9), Flush Lv4(80x10,p:6), High Card Lv3(25x3,p:3), Four of a Kind Lv2(90x10,p:0), Straight Lv1(30x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (162 x 108 = 17,496)
HUD: selecting_hand | A7 | $21 | H:1 D:0 | 46,656/52,500 | Boss:The Serpent | Jokers:Fibonacci,Smiley Face,Sock and Buskin,Cavendish,Blueprint
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `30750` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `1ab7cb2afac9376c25ce02f27d69c279ceb4e461e83e8b8e017875bafb5277b5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Castle | - | `344` |
| 2 | The House | Mystic Summit, Golden Joker, Mad Joker | - | `1,760` |
| 3 | The Needle | Green Joker, Hologram, Card Sharp | Tarot Merchant | `2,436` |
| 4 | The Pillar | - | - | `12,576` |
| 5 | The Wheel | - | - | `26,880` |
| 6 | The Goad | Burnt Joker | - | `29,388` |
| 7 | The Window | - | - | `27,144` |
| 8 | Violet Vessel | - | - | `30,750` |

### Peak-Hand Turn Snapshot (Turn `237`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `125.0 x 246.0 = 30750`
- **Jokers:** `Mystic Summit, Green Joker, Hologram, Card Sharp, Burnt Joker`
- **Vouchers:** `Tarot Merchant`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 68,522/75,000 | BestHand: 30,240
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (1): Tarot Merchant (Tarot cards appear 2x more frequently in shop)
JOKERS (5/5):
  [0] Mystic Summit [Holo] - +15 Mult when 0 discards remaining [sell:$4]
  [1] Green Joker (now:+3M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Hologram (now:x2M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] QH | [1] QC | [2] QD | [3] 9H | [4] 6H | [5] 6D | [6] 5H | [7] 3H
DECK (23/55 left): S:7 H:3 C:7 D:6 Wild:1 | Ranks: K:4 Q:1 J:1 10:3 9:2 8:2 7:1 6:1 5:3 4:3 2:2
DECK MODS: Enh:Wild:1 | Special:[Wild 4:1]
HAND LEVELS: High Card Lv12(115x12,p:20), Pair Lv5(70x6,p:20), Two Pair Lv5(100x6,p:6), Flush Lv3(65x8,p:8), Three of a Kind Lv2(50x5,p:2), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: High Card (126 x 240 = 30,240)
HUD: selecting_hand | A8 | $7 | H:1 D:0 | 68,522/75,000 | Boss:Violet Vessel | Jokers:Mystic Summit,Green Joker,Hologram,Card Sharp,Burnt Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `20280` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `04bf81854a6096286bf201365d75b8eb330310ee8c181f9d1ebd8305ba828e83`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Hanging Chad, Ice Cream | - | `435` |
| 2 | The Mark | Ride the Bus, Scholar | - | `3,382` |
| 3 | The Arm | Mystic Summit, Smiley Face | Reroll Surplus | `6,290` |
| 4 | The Manacle | Gros Michel, Acrobat, Constellation | - | `5,535` |
| 5 | The Tooth | - | - | `20,280` |

### Peak-Hand Turn Snapshot (Turn `131`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `130.0 x 156.00000000000003 = 20280`
- **Jokers:** `Hanging Chad, Mystic Summit, Smiley Face, Acrobat, Constellation`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 13,074/16,500 | BestHand: 6,290
ACTIVE BLIND: Big Blind (16,500)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] Constellation (now:x1.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] KS | [1] KH | [2] QC | [3] JC | [4] 9H | [5] 8C | [6] 5C | [7] 5D
DECK (14/54 left): S:4 H:5 C:3 D:2 | Ranks: A:1 K:2 J:2 10:1 9:1 8:2 6:2 5:2 3:1
HAND LEVELS: Two Pair Lv4(80x5,p:2), Flush Lv3(65x8,p:5), Full House Lv3(90x8,p:3), Straight Flush Lv3(180x16,p:0), High Card Lv2(15x2,p:8), Pair Lv2(25x3,p:5), Three of a Kind Lv2(50x5,p:1), Four of a Kind Lv1(60x7,p:2) | MostPlayed:High Card
LAST PLAY: Full House (133 x 29.9 = 3,976)
HUD: selecting_hand | A5 | $16 | H:1 D:0 | 13,074/16,500 | Boss:The Tooth | Jokers:Hanging Chad,Mystic Summit,Smiley Face,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,6,7]}}
</tool_call>
```


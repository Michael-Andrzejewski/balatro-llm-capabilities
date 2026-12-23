# Overseer-AI Compliance & High-Score Dossier: `frankenstein_2b_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.217785e+4` (log10: `4.086`)
- **Geometric Mean Best Hand:** `4.764128e+3` (mean log10: `3.678`)
- **Max Best Hand:** `75903` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `4.05` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70001` | 1 | 8 | Yes | `75,903` | Yes | **PASS** | `5f641a0d1653` |
| 2 | `BHS70008` | 1 | 6 | No | `27,972` | No | **PASS** | `7ad46e1df35e` |
| 3 | `BHS70007` | 1 | 6 | No | `19,656` | Yes | **PASS** | `4714ee36bd0e` |
| 4 | `BHS70012` | 1 | 5 | No | `17,640` | Yes | **PASS** | `b5475355bae4` |
| 5 | `BHS70004` | 1 | 5 | No | `16,364` | Yes | **PASS** | `99f3e30a97ba` |

## 3.1 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `75903` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `5f641a0d16536a16636ca2c0a0bfdac123125e8b6bc784b86647a95d5260da64`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `790` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Bootstraps, Egg, Castle | - | `5,635` |
| 4 | The Wheel | Smiley Face, Arrowhead | Reroll Surplus | `7,770` |
| 5 | The Arm | Card Sharp, Blueprint | - | `23,660` |
| 6 | The House | Ramen | - | `62,208` |
| 7 | The Psychic | - | Seed Money | `75,903` |
| 8 | Crimson Heart | Photograph | Grabber | `65,116` |

### Peak-Hand Turn Snapshot (Turn `253`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `125.0 x 607.2299999999999 = 75903`
- **Jokers:** `Spare Trousers, Bootstraps, Blueprint, Card Sharp, Ramen`
- **Vouchers:** `Reroll Surplus, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $36 (cap:$50) | Hands: 3 Discards: 3 HandSize: 8 | Score: 16,137/52,500 | BestHand: 62,208
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (2): Reroll Surplus (Rerolls cost $2 less), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+18M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [2] Blueprint - Copies ability of Joker to the right [sell:$5]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Ramen (now:x1.73M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] QC | [1] QD(Glass) | [2] JC | [3] 10H | [4] 9D | [5] 8S | [6] 8H | [7] 6C
DECK (39/53 left): S:9 H:11 C:7 D:12 | Ranks: A:4 K:3 Q:1 J:3 10:2 9:2 8:2 7:5 6:3 5:3 4:4 3:4 2:3
DECK MODS: Enh:Lucky:1,Gold:1,Mult:1,Bonus:1 | Seals:RedSeal:1 | Special:[Lucky A:1,Gold K:1,RedSeal A:1,Mult A:1]
HAND LEVELS: High Card Lv7(65x7,p:7), Pair Lv5(70x6,p:8), Two Pair Lv4(80x5,p:5), Flush Lv4(80x10,p:4), Full House Lv2(65x6,p:4), Three of a Kind Lv2(50x5,p:4), Straight Lv1(30x4,p:3) | MostPlayed:High Card
LAST PLAY: High Card (176 x 91.7 = 16,137) +$20
HUD: selecting_hand | A7 | $36 | H:3 D:3 | 16,137/52,500 | Boss:The Psychic | Jokers:Spare Trousers,Bootstraps,Blueprint,Card Sharp,Ramen
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `27972` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `7ad46e1df35ed5e0180d137cc08d18de26cee671248001aa5cd7d346ad1e08d1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd | - | `548` |
| 2 | The House | Fibonacci, Zany Joker, Smiley Face | - | `12,702` |
| 3 | The Tooth | Mystic Summit | Clearance Sale | `8,820` |
| 4 | The Water | Gros Michel, Scary Face | - | `10,800` |
| 5 | The Pillar | - | - | `8,556` |
| 6 | The Fish | Cavendish, Sock and Buskin, Blueprint | Liquidation | `27,972` |

### Peak-Hand Turn Snapshot (Turn `164`, Ante `6`)
- **Blind:** `The Fish` (`bl_fish`) | **Score Breakdown:** `Straight` -> `111.0 x 252.0 = 27972`
- **Jokers:** `Fibonacci, Smiley Face, Sock and Buskin, Cavendish, Blueprint`
- **Vouchers:** `Clearance Sale, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/40,000 | BestHand: 17,712
ACTIVE BLIND: The Fish (40,000): Cards drawn face down after each hand played
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Liquidation (All cards and packs in shop are 50% off)
JOKERS (5/5):
  [0] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$1]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$1]
  [4] Blueprint - Copies ability of Joker to the right [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] AH(Steel) | [1] KS | [2] QC | [3] JD | [4] 10D(Glass) | [5] 8C | [6] 2S | [7] 2S
DECK (40/52 left): S:8 H:12 C:10 D:10 | Ranks: A:3 K:2 Q:3 J:3 10:3 9:4 8:2 7:4 6:4 5:4 4:3 3:3 2:2
DECK MODS: Enh:Lucky:1 | Special:[Lucky K:1]
HAND LEVELS: Two Pair Lv7(140x8,p:13), Pair Lv7(100x8,p:8), Flush Lv3(65x8,p:7), High Card Lv3(25x3,p:3), Four of a Kind Lv2(90x10,p:0), Straight Lv1(30x4,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (65 x 36 = 2,340)
HUD: selecting_hand | A6 | $12 | H:4 D:3 | 0/40,000 | Boss:The Fish | Jokers:Fibonacci,Smiley Face,Sock and Buskin,Cavendish,Blueprint
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `19656` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `4714ee36bd0e70ef27c9f5c1755b61fc31dbce25cb88022bd6e824d1e51935f0`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Hanging Chad, Ice Cream | - | `435` |
| 2 | The Mark | Ride the Bus, Scholar | - | `3,382` |
| 3 | The Arm | Mystic Summit, Smiley Face | Reroll Surplus | `6,290` |
| 4 | The Manacle | Gros Michel, Acrobat, Constellation | - | `5,535` |
| 5 | The Tooth | - | - | `19,656` |
| 6 | - | - | - | `13,104` |

### Peak-Hand Turn Snapshot (Turn `130`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `140.0 x 140.40000000000003 = 19656`
- **Jokers:** `Hanging Chad, Mystic Summit, Smiley Face, Acrobat, Constellation`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 10,554/16,500 | BestHand: 6,534
ACTIVE BLIND: Big Blind (16,500)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] Constellation (now:x1.2M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] KS | [1] KH(Bonus) | [2] QC(Mult) | [3] JC | [4] 9H | [5] 8C | [6] 5C | [7] 5D
DECK (14/54 left): S:4 H:5 C:3 D:2 | Ranks: A:1 K:2 J:2 10:1 9:1 8:2 6:2 5:2 3:1
HAND LEVELS: High Card Lv3(25x3,p:10), Full House Lv3(90x8,p:3), Two Pair Lv3(60x4,p:1), Straight Flush Lv3(180x16,p:0), Flush Lv2(50x6,p:6), Pair Lv2(25x3,p:5), Three of a Kind Lv2(50x5,p:1), Four of a Kind Lv1(60x7,p:2) | MostPlayed:High Card
LAST PLAY: Full House (133 x 27.6 = 3,670)
HUD: selecting_hand | A5 | $12 | H:1 D:0 | 10,554/16,500 | Boss:The Tooth | Jokers:Hanging Chad,Mystic Summit,Smiley Face,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `17640` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `b5475355bae4c421de611521bd5d401ff79ea476e0ec61b44bf9482e3a8377ca`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Jolly Joker, Sly Joker, Hanging Chad, Red Card | - | `1,000` |
| 2 | The Arm | Mystic Summit | - | `1,896` |
| 3 | The Fish | Gluttonous Joker | - | `1,932` |
| 4 | The House | Scary Face | - | `17,640` |
| 5 | The Wall | Gros Michel | - | `14,338` |

### Peak-Hand Turn Snapshot (Turn `77`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `280.0 x 63.0 = 17640`
- **Jokers:** `Jolly Joker, Hanging Chad, Mystic Summit, Gluttonous Joker, Scary Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/7,500 | BestHand: 3,404
ACTIVE BLIND: Big Blind (7,500)
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [3] Gluttonous Joker - Played Clubs give +3 Mult when scored [sell:$2]
  [4] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Jupiter:
  [0] The Wheel of Fortune - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker (targets:0) [sell:$1]
HAND (8): [0] AH(Steel) | [1] KH(Glass) | [2] KC | [3] QC | [4] QD | [5] JH | [6] 4S | [7] 2H
DECK (37/50 left): S:9 H:8 C:10 D:10 | Ranks: A:2 K:2 Q:1 J:2 10:3 9:4 8:4 7:4 6:3 5:3 4:3 3:4 2:2
DECK MODS: Enh:Gold:1 | Special:[Gold 10:1]
HAND LEVELS: Pair Lv2(25x3,p:10), Two Pair Lv2(40x3,p:3), High Card Lv2(15x2,p:1), Flush Lv2(50x6,p:0), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Three of a Kind (105 x 14 = 1,470)
HUD: selecting_hand | A4 | $12 | H:4 D:3 | 0/7,500 | Boss:The House | Jokers:Jolly Joker,Hanging Chad,Mystic Summit,Gluttonous Joker,Scary Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `16364` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `99f3e30a97baa3881f3e26d42d1b01f598bc4284933afea6e886bf97b83e3034`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Ramen | - | `624` |
| 2 | The Goad | Even Steven, Scary Face | - | `3,175` |
| 3 | The Psychic | Zany Joker, Wily Joker | - | `6,138` |
| 4 | The Club | Blackboard | - | `6,570` |
| 5 | The Wall | Ride the Bus | - | `16,364` |

### Peak-Hand Turn Snapshot (Turn `119`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Flush` -> `209.0 x 78.29999999999998 = 16364`
- **Jokers:** `Even Steven, Ramen, Ride the Bus, Scary Face, Blackboard`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/44,000 | BestHand: 14,205
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [1] Ramen (now:x1.45M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [2] Ride the Bus - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [3] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] KS(RedSeal) | [1] QS | [2] 10C | [3] 9S | [4] 8S | [5] 8C | [6] 7S | [7] 2C
DECK (35/50 left): S:8 H:9 C:9 D:9 | Ranks: A:3 K:2 Q:3 J:4 10:1 9:2 8:1 7:2 6:4 5:3 4:4 3:3 2:3
HAND LEVELS: High Card Lv4(35x4,p:4), Pair Lv4(55x5,p:3), Flush Lv3(65x8,p:9), Two Pair Lv3(60x4,p:4), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:1) | MostPlayed:Flush
LAST PLAY: Two Pair (78 x 82.1 = 6,402)
HUD: selecting_hand | A5 | $20 | H:4 D:1 | 0/44,000 | Boss:The Wall | Jokers:Even Steven,Ramen,Ride the Bus,Scary Face,Blackboard
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,6]}}
</tool_call>
```


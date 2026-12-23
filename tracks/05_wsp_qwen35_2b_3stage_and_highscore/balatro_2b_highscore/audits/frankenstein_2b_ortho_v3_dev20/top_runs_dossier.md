# Overseer-AI Compliance & High-Score Dossier: `frankenstein_2b_ortho_v3_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.300815e+4` (log10: `4.114`)
- **Geometric Mean Best Hand:** `7.675883e+3` (mean log10: `3.885`)
- **Max Best Hand:** `37469` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `4.70` | **Max Ante:** `7`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70001` | 1 | 7 | No | `37,469` | Yes | **PASS** | `c51dbe0c1a4e` |
| 2 | `BHS70018` | 1 | 7 | No | `25,900` | Yes | **PASS** | `814b1ce1f40a` |
| 3 | `BHS70014` | 1 | 7 | No | `25,008` | Yes | **PASS** | `048b830b3ebe` |
| 4 | `BHS70004` | 1 | 6 | No | `24,709` | Yes | **PASS** | `b63b22eb7fe5` |
| 5 | `BHS70016` | 1 | 6 | No | `23,310` | Yes | **PASS** | `cc17e37ca414` |

## 3.1 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `37469` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `c51dbe0c1a4eece3e6338f801cca0c6204a22f8b1026317b19c9f29cc691999f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Bootstraps, Odd Todd | - | `6,160` |
| 4 | The Wheel | Smiley Face, Arrowhead | Reroll Surplus | `7,134` |
| 5 | The Arm | Card Sharp | - | `18,270` |
| 6 | The House | Ramen | - | `37,469` |
| 7 | The Psychic | Hanging Chad | - | `24,796` |

### Peak-Hand Turn Snapshot (Turn `182`, Ante `6`)
- **Blind:** `The House` (`bl_house`) | **Score Breakdown:** `Pair` -> `175.0 x 214.10999999999999 = 37469`
- **Jokers:** `Spare Trousers, Smiley Face, Arrowhead, Card Sharp, Ramen`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 12,654/40,000 | BestHand: 18,270
ACTIVE BLIND: The House (40,000): First hand is drawn face down
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+20M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Ramen (now:x1.83M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] KD | [1] QH | [2] QD(Gold) | [3] JS(Mult) | [4] JH | [5] 8H | [6] 7H | [7] 7D
DECK (24/51 left): S:9 H:4 C:5 D:6 | Ranks: A:1 K:3 Q:2 10:3 9:2 8:2 7:1 6:2 5:1 4:2 3:3 2:2
DECK MODS: Enh:Glass:1,Bonus:1 | Special:[Glass A:1,Bonus 10:1]
HAND LEVELS: Flush Lv6(110x14,p:8), Pair Lv4(55x5,p:5), Two Pair Lv3(60x4,p:6), High Card Lv3(25x3,p:4), Full House Lv2(65x6,p:4), Three of a Kind Lv2(50x5,p:2), Straight Lv1(30x4,p:3) | MostPlayed:Flush
LAST PLAY: Pair (123 x 45.7 = 5,627)
HUD: selecting_hand | A6 | $15 | H:2 D:0 | 12,654/40,000 | Boss:The House | Jokers:Spare Trousers,Smiley Face,Arrowhead,Card Sharp,Ramen
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `25900` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `814b1ce1f40ace45a8be2d600af9bf871a4c6685fdae6fbb37ffc4193c447839`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Lusty Joker, Hanging Chad | - | `730` |
| 2 | The Mouth | Green Joker, Golden Joker | - | `2,576` |
| 3 | The Fish | Gros Michel, Hologram | - | `3,250` |
| 4 | The Needle | Blue Joker | Seed Money | `6,450` |
| 5 | The Psychic | Lusty Joker | - | `9,625` |
| 6 | The Arm | The Duo | - | `20,520` |
| 7 | The Water | Acrobat | Clearance Sale | `25,900` |

### Peak-Hand Turn Snapshot (Turn `185`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `370.0 x 70.0 = 25900`
- **Jokers:** `Scary Face, Hanging Chad, Green Joker, Blue Joker, The Duo`
- **Vouchers:** `Clearance Sale, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $33 (cap:$50) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/52,500 | BestHand: 20,520
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Scary Face - Played face cards give +30 Chips when scored [sell:$1]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [2] Green Joker (now:+28M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [3] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [4] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KH | [1] QH | [2] QC | [3] JC | [4] 10S | [5] 10H | [6] 9D | [7] 7S
DECK (45/53 left): S:11 H:11 C:10 D:13 | Ranks: A:4 K:3 Q:4 J:3 10:2 9:3 8:3 7:3 6:4 5:4 4:4 3:4 2:4
DECK MODS: Enh:Gold:1,Steel:1 | Seals:RedSeal:1 | Special:[Gold A:1,RedSeal A:1,Steel 4:1]
HAND LEVELS: Flush Lv6(110x14,p:3), Two Pair Lv5(100x6,p:12), High Card Lv4(35x4,p:15), Pair Lv4(55x5,p:9), Straight Lv3(90x10,p:4), Full House Lv2(65x6,p:1), Three of a Kind Lv2(50x5,p:1), Five of a Kind Lv2(155x15,p:0) | MostPlayed:High Card
LAST PLAY: Pair (157 x 71 = 11,147)
HUD: selecting_hand | A7 | $33 | H:4 D:4 | 0/52,500 | Boss:The Water | Jokers:Scary Face,Hanging Chad,Green Joker,Blue Joker,The Duo
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `25008` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `048b830b3ebe996f6f19b9664a84aadca28bdf9a8abe1ceb1c97bac79989db1d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Lusty Joker | - | `644` |
| 2 | The Needle | Riff-raff, Wrathful Joker, Zany Joker | - | `2,156` |
| 3 | The Window | Hanging Chad | - | `3,150` |
| 4 | The Goad | Hologram, Bloodstone | - | `11,018` |
| 5 | The Pillar | Card Sharp | - | `15,067` |
| 6 | The Head | Acrobat | - | `25,008` |
| 7 | - | - | - | `19,878` |

### Peak-Hand Turn Snapshot (Turn `182`, Ante `6`)
- **Blind:** `The Head` (`bl_head`) | **Score Breakdown:** `High Card` -> `65.0 x 384.75 = 25008`
- **Jokers:** `Smiley Face, Hanging Chad, Hologram, Card Sharp, Acrobat`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $24 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 16,457/40,000 | BestHand: 22,230
ACTIVE BLIND: The Head (40,000): All Heart cards are debuffed
JOKERS (5/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Hologram (now:x2.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Acrobat - X3 Mult on final hand of round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AS(Glass) | [1] AC(Glass) | [2] QD | [3] 10D | [4] 9D | [5] 5S | [6] 4C | [7] 2H(DEBUFF)
DECK (12/52 left): S:2 H:3 C:4 D:3 | Ranks: A:1 K:1 Q:1 J:1 7:1 6:3 4:1 3:2 2:1
DECK MODS: Enh:Bonus:2 | Special:[Bonus Q:1,Bonus K:1]
HAND LEVELS: High Card Lv4(35x4,p:19), Pair Lv4(55x5,p:6), Full House Lv1(40x4,p:6), Two Pair Lv1(20x2,p:6), Flush Lv1(35x4,p:4), Straight Lv1(30x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:High Card
LAST PLAY: High Card (65 x 128.2 = 8,336)
HUD: selecting_hand | A6 | $24 | H:1 D:0 | 16,457/40,000 | Boss:The Head | Jokers:Smiley Face,Hanging Chad,Hologram,Card Sharp,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `24709` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `b63b22eb7fe56e3e5d2e81b2fa926f5004dbc05ce00835ded001f8577ad2d122`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Ramen, Scholar | - | `440` |
| 2 | The Goad | Even Steven, Scary Face | - | `5,580` |
| 3 | The Psychic | Business Card, Green Joker | - | `4,833` |
| 4 | The Club | Blackboard | - | `12,824` |
| 5 | The Wall | - | - | `24,709` |
| 6 | The Ox | Photograph, Gros Michel | - | `18,603` |

### Peak-Hand Turn Snapshot (Turn `114`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Flush` -> `189.0 x 130.73999999999995 = 24709`
- **Jokers:** `Even Steven, Ramen, Scary Face, Green Joker, Blackboard`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 19,207/44,000 | BestHand: 19,207
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [1] Ramen (now:x1.54M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [2] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
  [3] Green Joker (now:+1M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AC | [1] KC | [2] QC | [3] 10S | [4] 10C | [5] 8C | [6] 7C | [7] 2C
DECK (24/48 left): S:4 H:8 C:6 D:6 | Ranks: A:1 Q:2 J:2 10:1 9:2 8:2 7:2 6:4 5:2 4:3 3:2 2:1
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal A:1]
HAND LEVELS: Flush Lv4(80x10,p:6), High Card Lv3(25x3,p:5), Two Pair Lv3(60x4,p:5), Pair Lv3(40x4,p:1), Straight Lv1(30x4,p:5), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Flush (178 x 107.9 = 19,207)
HUD: selecting_hand | A5 | $12 | H:3 D:0 | 19,207/44,000 | Boss:The Wall | Jokers:Even Steven,Ramen,Scary Face,Green Joker,Blackboard
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `23310` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `cc17e37ca414b36e4daf41b887c2eefcaec346af8ab12181e2e3ceffc5b457e4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate, Abstract Joker | - | `710` |
| 2 | The Mouth | Sly Joker | - | `1,742` |
| 3 | The Mark | Clever Joker, Hallucination, Erosion | - | `4,160` |
| 4 | The Goad | Half Joker | - | `7,384` |
| 5 | The Hook | Ancient Joker | - | `12,760` |
| 6 | The Arm | Acrobat | - | `23,310` |

### Peak-Hand Turn Snapshot (Turn `126`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `185.0 x 126.0 = 23310`
- **Jokers:** `Mail-In Rebate, Abstract Joker, Erosion, Ancient Joker, Acrobat`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 1 Discards: 0 HandSize: 7 | Score: 20,104/30,000 | BestHand: 12,760
ACTIVE BLIND: Big Blind (30,000)
JOKERS (5/5):
  [0] Mail-In Rebate (target:9) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Erosion - +4 Mult for each card below starting deck size [sell:$3]
  [3] Ancient Joker [Foil] (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [4] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (7): [0] AD | [1] 10S | [2] 10D | [3] 6D | [4] 5S | [5] 5D | [6] 2D
DECK (27/50 left): S:6 H:7 C:9 D:5 | Ranks: A:2 K:1 Q:3 J:3 9:4 8:2 7:1 6:2 5:2 4:2 3:3 2:2
HAND LEVELS: Pair Lv8(115x9,p:25), Two Pair Lv2(40x3,p:3), High Card Lv2(15x2,p:2), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (173 x 46.5 = 8,044)
HUD: selecting_hand | A6 | $18 | H:1 D:0 | 20,104/30,000 | Boss:The Arm | Jokers:Mail-In Rebate,Abstract Joker,Erosion,Ancient Joker,Acrobat
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```


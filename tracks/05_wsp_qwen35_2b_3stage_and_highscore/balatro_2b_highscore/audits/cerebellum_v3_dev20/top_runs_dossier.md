# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v3_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.059675e+4` (log10: `4.314`)
- **Geometric Mean Best Hand:** `8.577075e+3` (mean log10: `3.933`)
- **Max Best Hand:** `148751` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `4.75` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70004` | 1 | 8 | No | `148,751` | Yes | **PASS** | `91f6710a95d9` |
| 2 | `BHS70014` | 1 | 6 | No | `54,258` | Yes | **PASS** | `74bcd113a52c` |
| 3 | `BHS70001` | 1 | 8 | Yes | `41,433` | Yes | **PASS** | `f8b542398c35` |
| 4 | `BHS70018` | 1 | 7 | No | `25,900` | Yes | **PASS** | `814b1ce1f40a` |
| 5 | `BHS70016` | 1 | 6 | No | `21,547` | Yes | **PASS** | `f86ea1b5b59b` |

## 3.1 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `148751` | **Final Ante:** `8` | **Won Ante 8:** `False`
- **Final State Hash:** `91f6710a95d9db1ee4aa50c2a1389b5d10db036e39352fd05973bcd98fbf946c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Ramen, Scholar | - | `440` |
| 2 | The Goad | Even Steven, Scary Face | - | `5,580` |
| 3 | The Psychic | Business Card | - | `4,675` |
| 4 | The Club | Blackboard, Hanging Chad | - | `16,852` |
| 5 | The Wall | Photograph | - | `49,960` |
| 6 | The Ox | Gros Michel | - | `148,751` |
| 7 | The Mark | - | - | `48,383` |
| 8 | - | - | - | `26,621` |

### Peak-Hand Turn Snapshot (Turn `131`, Ante `6`)
- **Blind:** `The Ox` (`bl_ox`) | **Score Breakdown:** `Flush` -> `240.0 x 619.7999999999997 = 148751`
- **Jokers:** `Ramen, Scary Face, Blackboard, Hanging Chad, Photograph, Gros Michel`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $31 (cap:$25) | Hands: 3 Discards: 4 HandSize: 7 | Score: 24,098/40,000 | BestHand: 49,960
ACTIVE BLIND: The Ox (40,000): Playing most-played hand sets money to $0
JOKERS (6/6):
  [0] Ramen (now:x1.4M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [1] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
  [2] Blackboard [Neg] - X3 Mult if all cards held in hand are Spades or Clubs [sell:$5]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [5] Gros Michel - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (7): [0] AC | [1] JC | [2] 9S | [3] 9C | [4] 8C | [5] 5C | [6] 3C
DECK (40/50 left): S:10 H:11 C:7 D:12 | Ranks: A:2 K:2 Q:3 J:3 10:4 9:2 8:3 7:3 6:3 5:3 4:4 3:3 2:5
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal 2:1]
HAND LEVELS: Flush Lv5(95x12,p:7), High Card Lv3(25x3,p:6), Two Pair Lv2(40x3,p:5), Pair Lv2(25x3,p:1), Three of a Kind Lv2(50x5,p:0), Straight Lv1(30x4,p:4), Full House Lv1(40x4,p:2) | MostPlayed:Flush
LAST PLAY: High Card (145 x 166.2 = 24,098)
HUD: selecting_hand | A6 | $31 | H:3 D:4 | 24,098/40,000 | Boss:The Ox | Jokers:Ramen,Scary Face,Blackboard,Hanging Chad,Photograph,Gros Michel
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,3,4,5,6]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `54258` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `74bcd113a52c60afb725021991df998256e5144b6f41f9394824be188c047bcf`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Lusty Joker | - | `644` |
| 2 | The Needle | Riff-raff, Wrathful Joker, Zany Joker | - | `1,273` |
| 3 | The Window | Hanging Chad | - | `3,150` |
| 4 | The Goad | Hologram, Bloodstone | - | `11,300` |
| 5 | The Pillar | Card Sharp | - | `54,258` |
| 6 | - | - | - | `17,670` |

### Peak-Hand Turn Snapshot (Turn `112`, Ante `5`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `212.0 x 255.9375 = 54258`
- **Jokers:** `Smiley Face, Lusty Joker, Hanging Chad, Hologram, Bloodstone`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 3 Discards: 1 HandSize: 8 | Score: 7,229/11,000 | BestHand: 11,300
ACTIVE BLIND: Small Blind (11,000)
JOKERS (5/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [1] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Hologram (now:x1.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Bloodstone - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] AC | [1] QH(Bonus) | [2] 9H | [3] 8H(Bonus) | [4] 8D | [5] 7H | [6] 6C | [7] 3H
DECK (29/55 left): S:7 H:7 C:7 D:8 Wild:1 | Ranks: A:3 K:5 Q:2 J:1 10:4 9:1 8:2 7:1 6:3 5:2 4:2 3:2 2:1
DECK MODS: Enh:Gold:1,Wild:1,Bonus:1,Mult:1 | Ed:Foil:1 | Special:[Gold A:1,Foil Wild K:1,Bonus K:1,Mult 6:1]
HAND LEVELS: Pair Lv2(25x3,p:3), Flush Lv1(35x4,p:6), High Card Lv1(5x1,p:5), Two Pair Lv1(20x2,p:5), Full House Lv1(40x4,p:4), Straight Lv1(30x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Flush
LAST PLAY: Two Pair (68 x 106.3 = 7,229)
HUD: selecting_hand | A5 | $16 | H:3 D:1 | 7,229/11,000 | Boss:The Pillar | Jokers:Smiley Face,Lusty Joker,Hanging Chad,Hologram,Bloodstone
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `41433` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `f8b542398c35e6ce769b3dfa73eba516c4e39e8c97f23a86a57f88636c5fc07c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,380` |
| 3 | The Hook | Bootstraps, Odd Todd | - | `6,160` |
| 4 | The Wheel | Smiley Face, Arrowhead | Reroll Surplus | `5,394` |
| 5 | The Arm | Card Sharp | - | `16,391` |
| 6 | The House | Ramen | - | `39,217` |
| 7 | The Psychic | Hanging Chad | - | `41,433` |
| 8 | Crimson Heart | - | - | `33,744` |

### Peak-Hand Turn Snapshot (Turn `214`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `160.0 x 258.96 = 41433`
- **Jokers:** `Spare Trousers, Smiley Face, Card Sharp, Ramen, Hanging Chad`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 39,457/52,500 | BestHand: 39,217
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+26M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Ramen (now:x1.66M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KD | [1] KD | [2] 8S | [3] 8C | [4] 8D | [5] 6H | [6] 6D | [7] 2C
DECK (36/51 left): S:7 H:11 C:8 D:10 | Ranks: A:3 Q:4 J:3 10:3 9:4 8:1 7:4 5:4 4:3 3:4 2:3
DECK MODS: Enh:Glass:1,Gold:1,Bonus:1 | Special:[Glass A:1,Gold Q:1,Bonus J:1]
HAND LEVELS: Flush Lv6(110x14,p:10), Pair Lv5(70x6,p:6), High Card Lv5(45x5,p:5), Two Pair Lv2(40x3,p:9), Full House Lv2(65x6,p:4), Three of a Kind Lv2(50x5,p:2), Straight Lv1(30x4,p:3) | MostPlayed:Two Pair
LAST PLAY: Pair (170 x 94.6 = 16,085)
HUD: selecting_hand | A7 | $15 | H:2 D:4 | 39,457/52,500 | Boss:The Psychic | Jokers:Spare Trousers,Smiley Face,Card Sharp,Ramen,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70018` (Stake 1)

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

## 3.5 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `21547` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `f86ea1b5b59b34d805950261443d19ae6f36288be7713b09b04bf51a9c3b559f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate, Abstract Joker | - | `710` |
| 2 | The Mouth | Sly Joker | - | `1,742` |
| 3 | The Mark | Clever Joker, Hallucination, Erosion | - | `3,920` |
| 4 | The Goad | Half Joker | - | `6,720` |
| 5 | The Hook | Ancient Joker | - | `13,042` |
| 6 | The Arm | Acrobat | - | `21,547` |

### Peak-Hand Turn Snapshot (Turn `141`, Ante `6`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Pair` -> `169.0 x 127.5 = 21547`
- **Jokers:** `Mail-In Rebate, Abstract Joker, Erosion, Ancient Joker, Acrobat`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 1 Discards: 0 HandSize: 7 | Score: 13,374/40,000 | BestHand: 14,136
ACTIVE BLIND: The Arm (40,000): Decreases level of played poker hand
JOKERS (5/5):
  [0] Mail-In Rebate (target:J) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Erosion - +4 Mult for each card below starting deck size [sell:$3]
  [3] Ancient Joker [Foil] (target:Diamonds) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [4] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (7): [0] KC | [1] KD(Glass) | [2] 10H | [3] 10C | [4] 7C | [5] 2S | [6] 2D
DECK (25/51 left): S:3 H:5 C:7 D:10 | Ranks: A:3 K:2 Q:2 J:3 10:1 9:2 8:1 7:1 6:2 5:2 4:2 3:2 2:2
DECK MODS: Seals:BlueSeal:1 | Special:[BlueSeal Q:1]
HAND LEVELS: Pair Lv9(130x10,p:24), Two Pair Lv2(40x3,p:5), High Card Lv1(5x1,p:3), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Flush (124 x 33 = 4,092)
HUD: selecting_hand | A6 | $22 | H:1 D:0 | 13,374/40,000 | Boss:The Arm | Jokers:Mail-In Rebate,Abstract Joker,Erosion,Ancient Joker,Acrobat
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[5,6]}}
</tool_call>
```


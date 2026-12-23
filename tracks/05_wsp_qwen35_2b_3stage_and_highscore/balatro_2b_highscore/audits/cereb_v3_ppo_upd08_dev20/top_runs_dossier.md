# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd08_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `7.866407e+7` (log10: `7.896`)
- **Geometric Mean Best Hand:** `2.081796e+4` (mean log10: `4.318`)
- **Max Best Hand:** `1572864000` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `15.0%` (3/20) | **Mean Ante:** `5.70` | **Max Ante:** `12`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 12 | Yes | `1.573e9` | Yes | **PASS** | `e9bf31beae3e` |
| 2 | `BHS70004` | 1 | 8 | Yes | `104,695` | Yes | **PASS** | `af2489acc2e1` |
| 3 | `BHS70018` | 1 | 9 | Yes | `71,236` | Yes | **PASS** | `68f7e895cb3d` |
| 4 | `BHS70019` | 1 | 7 | No | `53,889` | Yes | **PASS** | `0f54575fb81d` |
| 5 | `BHS70007` | 1 | 6 | No | `34,020` | Yes | **PASS** | `3dd503b35964` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1572864000` | **Final Ante:** `12` | **Won Ante 8:** `True`
- **Final State Hash:** `e9bf31beae3ee25de47441b5413bc5ec87c45c05229a572a3b44df31f6cb2d46`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie | - | `640` |
| 2 | The Head | Wrathful Joker, Seeing Double, Sock and Buskin, Mail-In Rebate | - | `2,210` |
| 3 | The Hook | Brainstorm, Acrobat, Photograph | - | `3,360` |
| 4 | The Goad | - | - | `13,952` |
| 5 | The Eye | Hanging Chad | - | `145,920` |
| 6 | The Window | Invisible Joker | Grabber | `1,155,072` |
| 7 | The Ox | Brainstorm | Blank | `3.277e7` |
| 8 | Amber Acorn | Photograph, Brainstorm, Brainstorm, Hanging Chad, Sock and Buskin | Antimatter | `3,768,320` |
| 9 | The Club | - | Director's Cut | `8.126e7` |
| 10 | The Manacle | - | Wasteful | `5,652,480` |
| 11 | The Wheel | Dusk | - | `6.842e7` |
| 12 | - | - | - | `1.573e9` |

### Peak-Hand Turn Snapshot (Turn `398`, Ante `12`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `125.0 x 12582912.0 = 1572864000`
- **Jokers:** `Photograph, Hanging Chad, Brainstorm, Sock and Buskin, Brainstorm, Dusk`
- **Vouchers:** `Antimatter, Blank, Director's Cut, Grabber, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 12 R33 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 1.906e8/3.000e8 | BestHand: 1.730e8
ACTIVE BLIND: Small Blind (3.000e8)
VOUCHERS (5): Antimatter (+1 Joker slot), Blank (Does nothing?), Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round), Wasteful (Permanently gain +1 discard each round)
JOKERS (6/6):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Brainstorm - Copies ability of leftmost Joker [sell:$5]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
  [5] Dusk - Retrigger all played cards in final hand of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Temperance: none
HAND (8): [0] AC(Glass) | [1] QS(Glass) | [2] 10H(Steel) | [3] 9S | [4] 9H | [5] 7S | [6] 6C | [7] 2S
DECK (0/50 left): S:0 H:0 C:0 D:0 | Ranks: 
HAND LEVELS: High Card Lv8(75x8,p:31), Two Pair Lv5(100x6,p:5), Flush Lv4(80x10,p:7), Pair Lv4(55x5,p:4), Four of a Kind Lv4(150x16,p:0), Full House Lv3(90x8,p:2), Straight Flush Lv3(180x16,p:0), Straight Lv2(60x7,p:5) | MostPlayed:High Card
LAST PLAY: High Card (115 x 49,152 = 5,652,480)
HUD: selecting_hand | A12 | $3 | H:1 D:0 | 1.906e8/3.000e8 | Boss:The Mouth | Jokers:Photograph,Hanging Chad,Brainstorm,Sock and Buskin,Brainstorm,Dusk
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `104695` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `af2489acc2e160cc0d4fc248ec97fb858b23c22f538acc3251d1a79d4df58f51`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Ramen, Scholar, Shoot the Moon | - | `440` |
| 2 | The Goad | Scary Face | - | `3,720` |
| 3 | The Psychic | Business Card | - | `7,305` |
| 4 | The Club | Blackboard, Hanging Chad | - | `13,859` |
| 5 | The Wall | - | - | `31,984` |
| 6 | The Ox | Photograph, Reserved Parking | - | `72,035` |
| 7 | The Mark | Crazy Joker | - | `104,695` |
| 8 | Cerulean Bell | - | - | `76,111` |

### Peak-Hand Turn Snapshot (Turn `159`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `222.0 x 471.5999999999998 = 104695`
- **Jokers:** `Ramen, Scary Face, Blackboard, Hanging Chad, Photograph, Reserved Parking`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 4 Discards: 1 HandSize: 7 | Score: 0/52,500 | BestHand: 83,348
ACTIVE BLIND: Big Blind (52,500)
JOKERS (6/6):
  [0] Ramen (now:x1.31M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [1] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
  [2] Blackboard [Neg] - X3 Mult if all cards held in hand are Spades or Clubs [sell:$5]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [5] Reserved Parking - Each face card held in hand has 1 in 2 chance to give $1 [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Saturn: none
HAND (7): [0] QS | [1] 9S | [2] 8S | [3] 8C | [4] 7C | [5] 3S | [6] 2S
DECK (40/51 left): S:8 H:10 C:11 D:11 | Ranks: A:4 K:2 Q:3 J:4 10:4 9:2 8:1 7:3 6:4 5:4 4:4 3:2 2:3
DECK MODS: Enh:Mult:1 | Seals:RedSeal:1 | Special:[RedSeal K:1,Mult J:1]
HAND LEVELS: Pair Lv6(85x7,p:6), High Card Lv4(35x4,p:14), Flush Lv4(80x10,p:7), Straight Lv2(60x7,p:3), Two Pair Lv2(40x3,p:1), Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: Pair (245 x 340.2 = 83,348)
HUD: selecting_hand | A7 | $19 | H:4 D:1 | 0/52,500 | Boss:The Mark | Jokers:Ramen,Scary Face,Blackboard,Hanging Chad,Photograph,Reserved Parking
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `71236` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `68f7e895cb3d73f7a6fb22a57608f6b9a932b8b310bc34c42e497cf1e3725411`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Lusty Joker, Hanging Chad | - | `730` |
| 2 | The Mouth | Green Joker, Golden Joker | - | `2,576` |
| 3 | The Fish | Gros Michel, Hologram | - | `3,250` |
| 4 | The Needle | Blue Joker | Seed Money | `5,950` |
| 5 | The Psychic | - | - | `15,975` |
| 6 | The Arm | The Duo | - | `37,440` |
| 7 | The Water | - | Clearance Sale | `56,430` |
| 8 | Verdant Leaf | Ancient Joker | - | `71,236` |
| 9 | - | - | Tarot Merchant | `63,756` |

### Peak-Hand Turn Snapshot (Turn `209`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `174.0 x 409.40625 = 71236`
- **Jokers:** `Hanging Chad, Green Joker, The Duo, Hologram, Ancient Joker`
- **Vouchers:** `Clearance Sale, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $34 (cap:$50) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/75,000 | BestHand: 56,430
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Green Joker (now:+38M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [2] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$3]
  [3] Hologram (now:x2.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
  [4] Ancient Joker (target:Spades) - Each played card of active suit gives X1.5 Mult when scored [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KS | [1] KH | [2] QS | [3] 9C | [4] 7S | [5] 7H | [6] 6S | [7] 3D
DECK (51/59 left): S:8 H:12 C:15 D:15 Wild:1 Stone:1 | Ranks: A:3 K:5 Q:4 J:4 10:4 9:3 8:5 7:2 6:3 5:4 4:5 3:4 2:4
DECK MODS: Enh:Steel:2,Stone:1,Mult:1,Bonus:1,Wild:1 | Seals:BlueSeal:1,RedSeal:1,GoldSeal:1 | Special:[Steel 4:2,Stone Stone:1,BlueSeal K:1,RedSeal A:1]
HAND LEVELS: Two Pair Lv6(120x7,p:11), Flush Lv6(110x14,p:2), Pair Lv5(70x6,p:13), High Card Lv3(25x3,p:18), Full House Lv3(90x8,p:1), Straight Lv2(60x7,p:3), Three of a Kind Lv2(50x5,p:1), Five of a Kind Lv2(155x15,p:0) | MostPlayed:High Card
LAST PLAY: Pair (95 x 348.2 = 33,080) +$3
HUD: selecting_hand | A8 | $34 | H:4 D:4 | 0/75,000 | Boss:Verdant Leaf | Jokers:Hanging Chad,Green Joker,The Duo,Hologram,Ancient Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `53889` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `0f54575fb81d15b1ad7e7aa5eacb889aedd6a948ae8d4abf79f0e3b6b8b30d04`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Hallucination | - | `332` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Ride the Bus | - | `2,397` |
| 3 | The Water | - | - | `4,884` |
| 4 | The Mouth | - | - | `9,717` |
| 5 | The Wall | - | - | `24,428` |
| 6 | The Head | - | - | `22,815` |
| 7 | The Club | Mime, Four Fingers | - | `53,889` |

### Peak-Hand Turn Snapshot (Turn `208`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `253.0 x 213.0 = 53889`
- **Jokers:** `Burnt Joker, Shoot the Moon, Ride the Bus, Card Sharp, Mime, Four Fingers`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $9 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 11,850/52,500 | BestHand: 29,436
ACTIVE BLIND: Big Blind (52,500)
JOKERS (6/6):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [2] Ride the Bus (now:+1M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Mime - Retrigger all card held in hand abilities [sell:$2]
  [5] Four Fingers [Neg] - Flushes and Straights can be made with 4 cards [sell:$6]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] QC | [1] QD | [2] 10H | [3] 9H | [4] 9D | [5] 6D | [6] 4H | [7] 4D
DECK (17/50 left): S:4 H:4 C:5 D:4 | Ranks: A:1 Q:2 J:2 9:1 8:3 7:1 6:1 5:1 4:1 3:3 2:1
DECK MODS: Enh:Glass:1,Steel:1,Mult:1 | Ed:Holo:1 | Special:[Glass Q:1,Holo Steel Q:1,Mult A:1]
HAND LEVELS: Pair Lv16(235x17,p:39), High Card Lv7(65x7,p:2), Two Pair Lv4(80x5,p:4), Flush Lv4(80x10,p:2), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (245 x 44 = 10,780)
HUD: selecting_hand | A7 | $9 | H:2 D:0 | 11,850/52,500 | Boss:The Club | Jokers:Burnt Joker,Shoot the Moon,Ride the Bus,Card Sharp,Mime,Four Fingers
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `34020` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `3dd503b35964d6b54647936d66ecc23f9a7872024038439e180f44f7d1da77b2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Hanging Chad, Ice Cream | - | `435` |
| 2 | The Mark | Ride the Bus, Scholar | - | `3,460` |
| 3 | The Arm | Mystic Summit, Smiley Face | Reroll Surplus | `4,440` |
| 4 | The Manacle | Acrobat, Gros Michel, Constellation | - | `4,173` |
| 5 | The Tooth | - | - | `34,020` |
| 6 | - | - | - | `14,040` |

### Peak-Hand Turn Snapshot (Turn `147`, Ante `5`)
- **Blind:** `The Tooth` (`bl_tooth`) | **Score Breakdown:** `Two Pair` -> `140.0 x 243.00000000000009 = 34020`
- **Jokers:** `Hanging Chad, Smiley Face, Gros Michel, Acrobat, Constellation`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $-4 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 16,914/22,000 | BestHand: 8,190
ACTIVE BLIND: The Tooth (22,000): Lose $1 per card played
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Gros Michel - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$2]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] Constellation (now:x1.5M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KC | [1] KD | [2] QH(Mult) | [3] QC | [4] JS | [5] 7D | [6] 5D | [7] 3S
DECK (14/54 left): S:3 H:3 C:3 D:5 | Ranks: A:2 Q:2 10:3 9:1 7:1 5:2 3:1 2:2
DECK MODS: Enh:Lucky:1 | Special:[Lucky A:1]
HAND LEVELS: High Card Lv4(35x4,p:9), Flush Lv4(80x10,p:5), Two Pair Lv4(80x5,p:2), Pair Lv3(40x4,p:7), Straight Lv3(90x10,p:4), Full House Lv2(65x6,p:1), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (144 x 45.0 = 6,480)
HUD: selecting_hand | A5 | $-4 | H:1 D:0 | 16,914/22,000 | Boss:The Tooth | Jokers:Hanging Chad,Smiley Face,Gros Michel,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```


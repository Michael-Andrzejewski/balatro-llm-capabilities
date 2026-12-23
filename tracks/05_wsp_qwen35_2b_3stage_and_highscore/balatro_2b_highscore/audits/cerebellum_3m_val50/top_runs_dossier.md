# Overseer-AI Compliance & High-Score Dossier: `cerebellum_3m_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.255372e+5` (log10: `5.099`)
- **Geometric Mean Best Hand:** `5.735783e+3` (mean log10: `3.759`)
- **Max Best Hand:** `2280960` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `8.0%` (4/50) | **Mean Ante:** `4.40` | **Max Ante:** `11`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80040` | 1 | 11 | Yes | `2,280,960` | Yes | **PASS** | `6183e600c4ac` |
| 2 | `BHS80025` | 1 | 10 | Yes | `2,123,520` | Yes | **PASS** | `94c83861eb2f` |
| 3 | `BHS80023` | 1 | 10 | Yes | `1,315,800` | Yes | **PASS** | `c8635fd34023` |
| 4 | `BHS80049` | 1 | 8 | No | `103,530` | Yes | **PASS** | `1e734e458ca3` |
| 5 | `BHS80012` | 1 | 9 | Yes | `76,717` | Yes | **PASS** | `366d35fd4425` |

## 3.1 Run Detail: Seed `BHS80040` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2280960` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `6183e600c4ac931c0d76cd9f92d94981265aba68269e29add88544c5e0964957`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Blue Joker, Supernova | - | `720` |
| 2 | The Flint | Shoot the Moon, Odd Todd | - | `3,200` |
| 3 | The Club | Gros Michel | - | `6,970` |
| 4 | The Plant | Acrobat, Green Joker, Photograph | - | `4,655` |
| 5 | The Water | Cavendish | - | `11,424` |
| 6 | The Window | Hanging Chad | - | `30,240` |
| 7 | The Psychic | Card Sharp | - | `82,620` |
| 8 | Crimson Heart | Blueprint | Grabber | `196,560` |
| 9 | The Arm | - | Seed Money | `1,916,730` |
| 10 | The Tooth | - | Overstock | `2,280,960` |
| 11 | - | Mail-In Rebate | - | `875,520` |

### Peak-Hand Turn Snapshot (Turn `257`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `165.0 x 13824.0 = 2280960`
- **Jokers:** `Hanging Chad, Blueprint, Photograph, Cavendish`
- **Vouchers:** `Grabber, Overstock, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $15 (cap:$50) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/840,000 | BestHand: 1,916,730
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (3): Grabber (Permanently gain +1 hand per round), Overstock (+1 card slot available in shop), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (4/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Blueprint - Copies ability of Joker to the right [sell:$5]
  [2] Photograph [Foil] - First played face card gives X2 Mult when scored [sell:$3]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] QH(Glass) | [1] JH | [2] JC | [3] 5S | [4] 4S | [5] 3C | [6] 3D | [7] 2H
DECK (37/45 left): S:11 H:10 C:8 D:8 | Ranks: A:3 K:3 Q:3 J:2 10:3 9:3 8:4 7:4 6:3 5:2 4:3 3:2 2:2
DECK MODS: Enh:Steel:1,Glass:1 | Seals:BlueSeal:1 | Special:[Steel J:1,Glass A:1,BlueSeal K:1]
HAND LEVELS: High Card Lv9(85x9,p:13), Pair Lv7(100x8,p:28), Two Pair Lv4(80x5,p:5), Flush Lv3(65x8,p:5), Straight Lv1(30x4,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (190 x 1,536 = 291,840)
HUD: selecting_hand | A10 | $15 | H:5 D:4 | 0/840,000 | Boss:The Tooth | Jokers:Hanging Chad,Blueprint,Photograph,Cavendish
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80025` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2123520` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `94c83861eb2ff385aa39cdbf2846ad639404dc452b791bd29dcc59c50c449baa`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Ice Cream, Square Joker | - | `280` |
| 2 | The Mark | Wrathful Joker, Cloud 9, Photograph | - | `1,127` |
| 3 | The Hook | Smiley Face | - | `2,816` |
| 4 | The Water | Hanging Chad | - | `5,538` |
| 5 | The Head | The Duo | - | `62,560` |
| 6 | The Wheel | Sock and Buskin | Director's Cut | `50,880` |
| 7 | The Wall | Card Sharp | Retcon | `215,040` |
| 8 | Crimson Heart | - | Grabber | `620,032` |
| 9 | The Ox | - | - | `2,123,520` |
| 10 | - | - | - | `80,192` |

### Peak-Hand Turn Snapshot (Turn `249`, Ante `9`)
- **Blind:** `The Ox` (`bl_ox`) | **Score Breakdown:** `Two Pair` -> `120.0 x 17696.0 = 2123520`
- **Jokers:** `Photograph, Hanging Chad, The Duo, Sock and Buskin, Card Sharp`
- **Vouchers:** `Director's Cut, Grabber, Retcon`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R27 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 5 Discards: 0 HandSize: 8 | Score: 0/220,000 | BestHand: 620,032
ACTIVE BLIND: The Ox (220,000): Playing most-played hand sets money to $0
VOUCHERS (3): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round), Retcon (Reroll Boss Blind unlimited times ($10 per roll))
JOKERS (5/5):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] AC(Gold) | [1] KS(Glass,Holo) | [2] KH | [3] QC(Glass) | [4] QD | [5] JD | [6] 10H(Glass) | [7] 7H
DECK (23/50 left): S:8 H:3 C:6 D:6 | Ranks: A:1 K:3 Q:1 J:2 10:2 9:1 8:2 7:1 6:4 5:2 4:2 3:1 2:1
DECK MODS: Enh:Gold:1 | Seals:PurpleSeal:1 | Special:[PurpleSeal Q:1,Gold K:1]
HAND LEVELS: Flush Lv6(110x14,p:8), Pair Lv5(70x6,p:15), Four of a Kind Lv3(120x13,p:2), Full House Lv2(65x6,p:4), Three of a Kind Lv2(50x5,p:1), Straight Flush Lv2(140x12,p:0), Two Pair Lv1(20x2,p:10), High Card Lv1(5x1,p:8) | MostPlayed:Pair
LAST PLAY: Pair (130 x 4,608 = 599,040)
HUD: selecting_hand | A9 | $16 | H:5 D:0 | 0/220,000 | Boss:The Ox | Jokers:Photograph,Hanging Chad,The Duo,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80023` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1315800` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `c8635fd340230ca37cb3724eb05ad053969a716b2d7bc813fac187ebdc2a850e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Rocket, Joker | - | `568` |
| 2 | The Hook | Ride the Bus, Even Steven, Abstract Joker | - | `2,722` |
| 3 | The Goad | Hologram | - | `3,480` |
| 4 | The Wheel | Mail-In Rebate, Photograph | - | `6,835` |
| 5 | The Tooth | Hanging Chad | - | `37,327` |
| 6 | The Ox | Smiley Face | - | `130,050` |
| 7 | The Mark | - | - | `1,315,800` |
| 8 | Verdant Leaf | - | - | `148,185` |
| 9 | The Water | Dusk, Steel Joker | Grabber | `143,100` |
| 10 | - | - | Clearance Sale | `926,015` |

### Peak-Hand Turn Snapshot (Turn `195`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `170.0 x 7740.0 = 1315800`
- **Jokers:** `Abstract Joker, Hanging Chad, Smiley Face, Photograph, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/35,000 | BestHand: 130,050
ACTIVE BLIND: Small Blind (35,000)
JOKERS (5/5):
  [0] Abstract Joker [Poly] - +3 Mult for each Joker card [sell:$4]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Hologram (now:x3M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KD(Glass) | [1] KD(Glass) | [2] QD | [3] JH | [4] 9H | [5] 8C | [6] 5C | [7] 3H
DECK (48/56 left): S:11 H:10 C:13 D:13 Stone:1 | Ranks: A:2 K:4 Q:4 J:4 10:3 9:3 8:3 7:4 6:4 5:3 4:4 3:5 2:4
DECK MODS: Enh:Lucky:2,Stone:1,Gold:1,Steel:1,Glass:1 | Seals:BlueSeal:2 | Special:[Stone Stone:1,BlueSeal A:1,Gold K:1,Lucky K:1]
HAND LEVELS: Pair Lv9(130x10,p:15), Flush Lv5(95x12,p:3), Two Pair Lv3(60x4,p:6), Straight Lv1(30x4,p:5), Full House Lv1(40x4,p:3), High Card Lv1(5x1,p:3) | MostPlayed:Pair
LAST PLAY: Pair (170 x 765 = 130,050)
HUD: selecting_hand | A7 | $5 | H:4 D:4 | 0/35,000 | Boss:The Mark | Jokers:Abstract Joker,Hanging Chad,Smiley Face,Photograph,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80049` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `103530` | **Final Ante:** `8` | **Won Ante 8:** `False`
- **Final State Hash:** `1e734e458ca3440c0e9c8fbc5c5a589d0cce694f3f170b0a88cb2b76d2bc7985`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Odd Todd | - | `792` |
| 2 | The Wheel | Superposition, Abstract Joker, Photograph | - | `2,296` |
| 3 | The Water | Walkie Talkie | - | `5,130` |
| 4 | The Manacle | Hanging Chad | Blank | `27,885` |
| 5 | The Fish | Onyx Agate | - | `65,325` |
| 6 | The Flint | Smiley Face | - | `25,080` |
| 7 | The Tooth | - | - | `54,425` |
| 8 | - | Trading Card, Acrobat | Antimatter | `103,530` |

### Peak-Hand Turn Snapshot (Turn `184`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `145.0 x 714.0 = 103530`
- **Jokers:** `Abstract Joker, Hanging Chad, Onyx Agate, Smiley Face, Photograph, Trading Card`
- **Vouchers:** `Antimatter, Blank`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $21 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/50,000 | BestHand: 65,325
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (2): Antimatter (+1 Joker slot), Blank (Does nothing?)
JOKERS (6/6):
  [0] Abstract Joker [Foil] - +3 Mult for each Joker card [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Onyx Agate - Played Clubs give +7 Mult when scored [sell:$3]
  [3] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [5] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] AC(Steel) | [1] QC(Lucky) | [2] 8C | [3] 7D | [4] 5S | [5] 4S | [6] 4H | [7] 3C
DECK (43/51 left): S:11 H:10 C:10 D:12 | Ranks: A:2 K:5 Q:2 J:4 10:4 9:4 8:3 7:3 6:4 5:3 4:2 3:3 2:4
DECK MODS: Enh:Mult:2,Glass:1 | Seals:PurpleSeal:1,BlueSeal:1 | Special:[Mult K:2,PurpleSeal J:1,BlueSeal A:1,Glass Q:1]
HAND LEVELS: High Card Lv7(65x7,p:20), Pair Lv6(85x7,p:7), Flush Lv5(95x12,p:3), Two Pair Lv3(60x4,p:4), Full House Lv2(65x6,p:1), Straight Lv1(30x4,p:2) | MostPlayed:High Card
LAST PLAY: High Card (145 x 141 = 20,445)
HUD: selecting_hand | A8 | $21 | H:4 D:4 | 0/50,000 | Boss:Cerulean Bell | Jokers:Abstract Joker,Hanging Chad,Onyx Agate,Smiley Face,Photograph,Trading Card
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `76717` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `366d35fd4425fe5f34df29279f273ea57d9972840e33f4bb0cb249f12e9c10a5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Square Joker, The Tribe | - | `296` |
| 2 | The Mouth | Half Joker, Joker Stencil, Stuntman | Clearance Sale | `5,670` |
| 3 | The Needle | - | Paint Brush | `6,248` |
| 4 | The Wall | Blackboard | - | `22,752` |
| 5 | The Arm | Smiley Face | - | `41,292` |
| 6 | The Fish | Mail-In Rebate, Hologram | - | `34,338` |
| 7 | The Psychic | - | Grabber | `62,706` |
| 8 | Cerulean Bell | DNA | - | `76,717` |
| 9 | The Eye | - | Overstock | `67,599` |

### Peak-Hand Turn Snapshot (Turn `240`, Ante `8`)
- **Blind:** `Cerulean Bell` (`bl_final_bell`) | **Score Breakdown:** `High Card` -> `424.0 x 180.9375 = 76717`
- **Jokers:** `Stuntman, Smiley Face, Blackboard, Hologram, DNA`
- **Vouchers:** `Clearance Sale, Grabber, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $31 (cap:$25) | Hands: 4 Discards: 4 HandSize: 7 | Score: 34,472/100,000 | BestHand: 71,760
ACTIVE BLIND: Cerulean Bell (100,000): Forces 1 card to always be selected
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$2]
  [1] Smiley Face [Holo] - Played face cards give +5 Mult when scored [sell:$2]
  [2] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$2]
  [3] Hologram (now:x1.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
  [4] DNA - If first hand of round is 1 card, add permanent copy to deck and draw it [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Pluto:
  [0] Strength - Increases rank of 1-2 selected cards by 1 (targets:1-2) [sell:$1]
HAND (7): [0] KS(Steel) | [1] KC(Steel) | [2] 9H | [3] 7H | [4] 5S(Foil,BlueSeal) | [5] 3H(FORCED) | [6] 3C
DECK (43/54 left): S:13 H:8 C:10 D:12 Wild:1 | Ranks: A:2 K:2 Q:4 J:4 10:3 9:3 8:4 7:3 6:3 5:4 4:4 3:2 2:5
DECK MODS: Enh:Gold:2,Wild:1 | Seals:GoldSeal:1 | Special:[GoldSeal Q:1,Wild 2:1,Gold K:1,Gold Q:1]
HAND LEVELS: High Card Lv17(165x17,p:13), Two Pair Lv7(140x8,p:2), Pair Lv6(85x7,p:12), Flush Lv6(110x14,p:2), Straight Lv2(60x7,p:2), Three of a Kind Lv2(50x5,p:2), Full House Lv2(65x6,p:1), Five of a Kind Lv2(155x15,p:0) | MostPlayed:Pair
LAST PLAY: Pair (357 x 96.6 = 34,472)
HUD: selecting_hand | A8 | $31 | H:4 D:4 | 34,472/100,000 | Boss:Cerulean Bell | Jokers:Stuntman,Smiley Face,Blackboard,Hologram,DNA
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,5]}}
</tool_call>
```


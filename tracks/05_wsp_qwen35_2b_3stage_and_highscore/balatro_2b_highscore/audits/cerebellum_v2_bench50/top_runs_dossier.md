# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v2_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.773896e+4` (log10: `4.249`)
- **Geometric Mean Best Hand:** `7.414414e+3` (mean log10: `3.870`)
- **Max Best Hand:** `115711` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `12.0%` (6/50) | **Mean Ante:** `4.70` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH10` | 1 | 8 | Yes | `115,711` | Yes | **PASS** | `31e46edb322d` |
| 2 | `BENCH32` | 1 | 9 | Yes | `98,064` | Yes | **PASS** | `9d54f6035042` |
| 3 | `BENCH42` | 1 | 8 | Yes | `93,000` | Yes | **PASS** | `76f3d48b3a2f` |
| 4 | `BENCH15` | 1 | 8 | Yes | `67,975` | Yes | **PASS** | `14edb07ef393` |
| 5 | `BENCH16` | 1 | 8 | Yes | `53,865` | Yes | **PASS** | `bafd9c1cf020` |

## 3.1 Run Detail: Seed `BENCH10` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `115711` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `31e46edb322d0487fff724742f1daaed856ff2f3fc02c8cf45be316f74dad4f1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Square Joker, Riff-raff, Abstract Joker, Sly Joker | - | `1,232` |
| 2 | The Mouth | Droll Joker | - | `2,108` |
| 3 | The Goad | Constellation, Blue Joker | Clearance Sale | `4,903` |
| 4 | The Psychic | Stuntman | - | `14,018` |
| 5 | The Window | - | Liquidation | `14,979` |
| 6 | The Water | Photograph, Hanging Chad | Crystal Ball | `18,900` |
| 7 | The Ox | - | Seed Money | `114,760` |
| 8 | Crimson Heart | - | - | `115,711` |

### Peak-Hand Turn Snapshot (Turn `178`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `487.0 x 237.60000000000014 = 115711`
- **Jokers:** `Square Joker, Constellation, Stuntman, Photograph, Hanging Chad`
- **Vouchers:** `Clearance Sale, Crystal Ball, Liquidation, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $16 (cap:$50) | Hands: 3 Discards: 3 HandSize: 6 | Score: 14,990/75,000 | BestHand: 114,760
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (4): Clearance Sale (All cards and packs in shop are 25% off), Crystal Ball (+1 consumable slot), Liquidation (All cards and packs in shop are 50% off), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Square Joker (now:+52C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$1]
  [1] Constellation (now:x2.7M) - Gains X0.1 Mult every time a Planet card is used [sell:$1]
  [2] Stuntman - +250 Chips, -2 hand size [sell:$1]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$1]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
CONSUMABLES (0/3) | LastTarot/Planet: Venus: none
HAND (6): [0] AS(Gold) | [1] JS | [2] JH | [3] 8C | [4] 7H | [5] 5H
DECK (38/52 left): S:10 H:8 C:9 D:11 | Ranks: A:1 K:4 Q:3 J:1 10:3 9:3 8:3 7:2 6:3 5:3 4:3 3:4 2:5
DECK MODS: Enh:Gold:2,Bonus:1 | Seals:GoldSeal:1 | Special:[Bonus K:1,GoldSeal Q:1,Gold K:1,Gold J:1]
HAND LEVELS: Pair Lv10(145x11,p:18), Two Pair Lv3(60x4,p:6), Full House Lv3(90x8,p:1), High Card Lv2(15x2,p:10), Straight Lv2(60x7,p:3), Three of a Kind Lv2(50x5,p:1), Flush Lv2(50x6,p:0) | MostPlayed:Pair
LAST PLAY: High Card (347 x 43.2 = 14,990)
HUD: selecting_hand | A8 | $16 | H:3 D:3 | 14,990/75,000 | Boss:Crimson Heart | Jokers:Square Joker,Constellation,Stuntman,Photograph,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH32` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `98064` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `9d54f6035042acd71a8e59b5479a48df649111dfab234a03b9286806065e1f92`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Even Steven, Mystic Summit | - | `912` |
| 2 | The Goad | Blue Joker, Onyx Agate, Egg | - | `4,368` |
| 3 | The Eye | - | - | `4,272` |
| 4 | The Pillar | Arrowhead, Blackboard | Grabber | `10,848` |
| 5 | The House | - | Blank | `32,088` |
| 6 | The Club | Blueprint | - | `33,768` |
| 7 | The Psychic | Card Sharp | - | `98,064` |
| 8 | Verdant Leaf | Sock and Buskin | Clearance Sale | `94,608` |
| 9 | The Hook | Reserved Parking | Paint Brush | `82,417` |

### Peak-Hand Turn Snapshot (Turn `220`, Ante `7`)
- **Blind:** `The Psychic` (`bl_psychic`) | **Score Breakdown:** `Pair` -> `227.0 x 432.0 = 98064`
- **Jokers:** `Onyx Agate, Arrowhead, Blueprint, Blackboard, Card Sharp`
- **Vouchers:** `Blank, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 33,840/70,000 | BestHand: 57,105
ACTIVE BLIND: The Psychic (70,000): Must play 5 cards
VOUCHERS (2): Blank (Does nothing?), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Onyx Agate [Foil] - Played Clubs give +7 Mult when scored [sell:$4]
  [1] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [2] Blueprint - Copies ability of Joker to the right [sell:$5]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] JH | [1] 8C | [2] 7S | [3] 6S | [4] 6C | [5] 4H | [6] 3C | [7] 2C
DECK (26/50 left): S:7 H:4 C:7 D:8 | Ranks: A:1 K:2 Q:2 J:1 10:3 9:4 7:1 5:3 4:3 3:2 2:4
DECK MODS: Enh:Gold:1 | Special:[Gold A:1]
HAND LEVELS: Pair Lv8(115x9,p:10), High Card Lv6(55x6,p:4), Three of a Kind Lv3(70x7,p:1), Two Pair Lv2(40x3,p:11), Flush Lv2(50x6,p:6), Straight Lv1(30x4,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (235 x 144 = 33,840)
HUD: selecting_hand | A7 | $26 | H:4 D:0 | 33,840/70,000 | Boss:The Psychic | Jokers:Onyx Agate,Arrowhead,Blueprint,Blackboard,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH42` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `93000` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `76f3d48b3a2f41b7245f98ff0b28b464d347978f5244f59fd0ae219d2be1a862`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Odd Todd, Green Joker, Hologram | - | `432` |
| 2 | The Psychic | Ramen | - | `3,264` |
| 3 | The Wheel | Reserved Parking, Card Sharp | - | `3,096` |
| 4 | The Arm | Blue Joker | - | `19,845` |
| 5 | The Pillar | - | Overstock | `43,848` |
| 6 | The Mark | - | - | `93,000` |
| 7 | The Head | Photograph | - | `65,257` |
| 8 | Verdant Leaf | - | Clearance Sale | `91,476` |

### Peak-Hand Turn Snapshot (Turn `113`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `250.0 x 372.0 = 93000`
- **Jokers:** `Green Joker, Hologram, Ramen, Card Sharp, Blue Joker`
- **Vouchers:** `Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $35 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 18,960/20,000 | BestHand: 43,848
ACTIVE BLIND: Small Blind (20,000)
VOUCHERS (1): Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Green Joker (now:+26M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Hologram (now:x2M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [2] Ramen (now:x2M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] 9S | [1] 9C | [2] 8H | [3] 4C | [4] 3S(Mult) | [5] 3D | [6] 2D | [7] Stone(Foil)
DECK (46/56 left): S:13 H:11 C:10 D:12 | Ranks: A:3 K:5 Q:4 J:4 10:4 9:2 8:3 7:4 6:4 5:4 4:3 3:3 2:3
DECK MODS: Enh:Steel:2,Glass:1 | Ed:Holo:1 | Special:[Steel K:1,Holo Glass Q:1,Steel A:1]
HAND LEVELS: Pair Lv3(40x4,p:17), Flush Lv2(50x6,p:0), Four of a Kind Lv2(90x10,p:0), Two Pair Lv2(40x3,p:0), High Card Lv1(5x1,p:9), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (158 x 120 = 18,960)
HUD: selecting_hand | A6 | $35 | H:3 D:4 | 18,960/20,000 | Boss:The Mark | Jokers:Green Joker,Hologram,Ramen,Card Sharp,Blue Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH15` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `67975` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `14edb07ef393e52a611fac3bb8b89be52494121be071c2523c72df583aac5777`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Fortune Teller, Ice Cream | - | `848` |
| 2 | The Goad | Green Joker | - | `1,820` |
| 3 | The Pillar | Supernova | - | `2,925` |
| 4 | The Club | Riff-raff, Photograph | - | `3,230` |
| 5 | The Window | Bull, Scary Face, Ramen | - | `7,964` |
| 6 | The Manacle | Hanging Chad | Clearance Sale | `22,623` |
| 7 | The Ox | Supernova | - | `67,975` |
| 8 | Cerulean Bell | - | - | `41,183` |

### Peak-Hand Turn Snapshot (Turn `162`, Ante `7`)
- **Blind:** `The Ox` (`bl_ox`) | **Score Breakdown:** `Pair` -> `270.0 x 251.75999999999996 = 67975`
- **Jokers:** `Green Joker, Photograph, Scary Face, Ramen, Hanging Chad, Supernova`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $13 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 17,484/70,000 | BestHand: 27,206
ACTIVE BLIND: The Ox (70,000): Playing most-played hand sets money to $0
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (6/6):
  [0] Green Joker (now:+39M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Scary Face - Played face cards give +30 Chips when scored [sell:$1]
  [3] Ramen (now:x1.66M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$2]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [5] Supernova [Neg] - Adds times poker hand was played this run to Mult [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] QD | [1] JC(RedSeal) | [2] JD | [3] 9S | [4] 8S | [5] 8C | [6] 4H | [7] 2H
DECK (43/52 left): S:11 H:11 C:10 D:11 | Ranks: A:4 K:3 Q:4 J:2 10:3 9:3 8:2 7:4 6:4 5:4 4:3 3:4 2:3
HAND LEVELS: Pair Lv5(70x6,p:25), High Card Lv3(25x3,p:16), Two Pair Lv2(40x3,p:7), Flush Lv1(35x4,p:5), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (145 x 120.6 = 17,484)
HUD: selecting_hand | A7 | $13 | H:3 D:4 | 17,484/70,000 | Boss:The Ox | Jokers:Green Joker,Photograph,Scary Face,Ramen,Hanging Chad,Supernova
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH16` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `53865` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `bafd9c1cf020a81b4dd4347cc912737fdd6cbcf30fe2fa12707e0cfbeb0991fd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Smiley Face, Gros Michel | - | `360` |
| 2 | The Water | Abstract Joker, Cavendish, Ride the Bus, Hologram | - | `2,808` |
| 3 | The Mouth | Blueprint | - | `10,901` |
| 4 | The Flint | Hanging Chad | - | `11,245` |
| 5 | The Plant | - | - | `23,625` |
| 6 | The Hook | - | - | `45,076` |
| 7 | The House | - | Director's Cut | `51,975` |
| 8 | Amber Acorn | Mail-In Rebate | - | `53,865` |

### Peak-Hand Turn Snapshot (Turn `150`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `114.0 x 472.5 = 53865`
- **Jokers:** `Abstract Joker, Blueprint, Cavendish, Hologram, Hanging Chad`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 36,855/50,000 | BestHand: 51,975
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (5/5):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [1] Blueprint - Copies ability of Joker to the right [sell:$5]
  [2] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [3] Hologram (now:x2.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AS | [1] AH | [2] 10C | [3] 9D | [4] 8H | [5] 7D | [6] 5C | [7] 4D
DECK (47/57 left): S:11 H:12 C:12 D:12 | Ranks: A:2 K:5 Q:5 J:4 10:3 9:4 8:3 7:3 6:4 5:4 4:3 3:4 2:3
DECK MODS: Enh:Bonus:2,Steel:1 | Seals:PurpleSeal:2,GoldSeal:1,RedSeal:1 | Special:[PurpleSeal K:1,GoldSeal 5:1,PurpleSeal Bonus A:1,Steel K:1]
HAND LEVELS: Pair Lv5(70x6,p:17), High Card Lv4(35x4,p:6), Flush Lv4(80x10,p:2), Two Pair Lv3(60x4,p:6), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (78 x 472.5 = 36,855)
HUD: selecting_hand | A8 | $20 | H:3 D:4 | 36,855/50,000 | Boss:Amber Acorn | Jokers:Abstract Joker,Blueprint,Cavendish,Hologram,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


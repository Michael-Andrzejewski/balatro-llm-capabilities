# Overseer-AI Compliance & High-Score Dossier: `ambition_exp20_pv_v2_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `7.209270e+4` (log10: `4.858`)
- **Geometric Mean Best Hand:** `2.776896e+4` (mean log10: `4.444`)
- **Max Best Hand:** `359775` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `45.0%` (9/20) | **Mean Ante:** `7.25` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70019` | 1 | 10 | Yes | `359,775` | Yes | **PASS** | `7a45e4498a9f` |
| 2 | `BHS70012` | 1 | 10 | Yes | `341,171` | Yes | **PASS** | `e3580cf0f2b4` |
| 3 | `BHS70001` | 1 | 9 | Yes | `137,782` | Yes | **PASS** | `f4e172c12ee4` |
| 4 | `BHS70003` | 1 | 9 | Yes | `96,786` | Yes | **PASS** | `796a37e61319` |
| 5 | `BHS70008` | 1 | 10 | Yes | `81,900` | Yes | **PASS** | `cf4fbce63740` |

## 3.1 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `359775` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `7a45e4498a9f4408bd2049c195fc7ddee941b63c03774243eb5861b21de9a749`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Ice Cream, Bootstraps | - | `760` |
| 2 | The Arm | Card Sharp, Flash Card | - | `1,980` |
| 3 | The Water | Green Joker | - | `4,644` |
| 4 | The Mouth | - | Grabber | `8,253` |
| 5 | The Wall | Ice Cream, Spare Trousers, Vampire | - | `17,415` |
| 6 | The Head | Scary Face | - | `18,135` |
| 7 | The Club | Mime, Abstract Joker, Ice Cream | - | `44,826` |
| 8 | Verdant Leaf | Campfire | Clearance Sale | `50,700` |
| 9 | The Serpent | Supernova | - | `115,320` |
| 10 | - | Acrobat | Wasteful | `359,775` |

### Peak-Hand Turn Snapshot (Turn `310`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `325.0 x 1107.0 = 359775`
- **Jokers:** `Green Joker, Bootstraps, Supernova, Card Sharp, Acrobat`
- **Vouchers:** `Clearance Sale, Grabber, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 1 Discards: 4 HandSize: 7 | Score: 410,919/840,000 | BestHand: 326,430
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Green Joker [Foil] (now:+49M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Bootstraps [Foil] - +2 Mult for every $5 you have [sell:$3]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [4] Acrobat - X3 Mult on final hand of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (7): [0] JC | [1] 10H | [2] 10D(Steel) | [3] 9C | [4] 8H(Gold) | [5] 5S | [6] 4C
DECK (36/56 left): S:9 H:9 C:8 D:10 | Ranks: A:3 K:3 Q:2 J:6 10:2 8:2 7:2 6:4 5:3 4:2 3:4 2:3
DECK MODS: Enh:Bonus:1,Gold:1 | Seals:GoldSeal:3,BlueSeal:1 | Special:[GoldSeal 2:1,GoldSeal K:1,Bonus 5:1,GoldSeal Gold A:1]
HAND LEVELS: Pair Lv14(205x15,p:57), Two Pair Lv5(100x6,p:6), Straight Lv2(60x7,p:7), Three of a Kind Lv2(50x5,p:2), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Pair
LAST PLAY: Pair (327 x 385.5 = 126,058)
HUD: selecting_hand | A10 | $2 | H:1 D:4 | 410,919/840,000 | Boss:The Manacle | Jokers:Green Joker,Bootstraps,Supernova,Card Sharp,Acrobat
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `341171` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `e3580cf0f2b4de0c1d084300eaab4a9d98babd561258a772266207c9877d0d4f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Ice Cream, Sly Joker, Hanging Chad, Jolly Joker, Jolly Joker, Abstract Joker | - | `5,070` |
| 2 | The Arm, The Fish | Photograph, Walkie Talkie, Supernova, Sly Joker, Ancient Joker, Sly Joker, To Do List, Gros Michel | - | `4,833` |
| 3 | The House | Popcorn, Mail-In Rebate, Golden Joker, Ramen, Walkie Talkie, Popcorn, Gros Michel, Blue Joker, Photograph, Constellation, Ice Cream | Hieroglyph | `11,630` |
| 4 | The Wall | Cavendish | Wasteful | `39,756` |
| 5 | The Hook | Banner | - | `38,761` |
| 6 | The Serpent | - | - | `59,609` |
| 7 | The Tooth, Crimson Heart | - | Overstock | `128,074` |
| 8 | Verdant Leaf | - | Petroglyph, Grabber | `89,667` |
| 9 | The Psychic | Card Sharp | Seed Money | `329,653` |
| 10 | The Manacle | - | Blank | `341,171` |

### Peak-Hand Turn Snapshot (Turn `342`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `301.0 x 1133.46 = 341171`
- **Jokers:** `Supernova, Ramen, Banner, Cavendish, Card Sharp`
- **Vouchers:** `Blank, Grabber, Hieroglyph, Overstock, Petroglyph, Seed Money, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R35 | PHASE: selecting_hand
Money: $35 (cap:$50) | Hands: 1 Discards: 4 HandSize: 8 | Score: 659,981/840,000 | BestHand: 329,653
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (7): Blank (Does nothing?), Grabber (Permanently gain +1 hand per round), Hieroglyph (-1 Ante, -1 hand each round), Overstock (+1 card slot available in shop), Petroglyph (-1 Ante, -1 discard each round), Seed Money (Raise interest cap in each round to $10 ($50 bank)), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Ramen (now:x1.87M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [2] Banner [Holo] - +30 Chips for each remaining discard [sell:$4]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Temperance:
  [0] Pluto - Level up High Card (+10 Chips, +1 Mult) (targets:0) [sell:$1]
HAND (8): [0] QD(Bonus) | [1] 10H(Bonus) | [2] 10C | [3] 3H(Glass) | [4] 3D | [5] 2S | [6] 2C | [7] Stone
DECK (38/55 left): S:10 H:11 C:8 D:8 Stone:1 | Ranks: A:3 K:5 Q:5 J:2 10:2 9:4 8:3 7:2 6:4 5:2 4:2 3:1 2:2
DECK MODS: Enh:Glass:4,Gold:3,Steel:2,Stone:1 | Ed:Foil:2 | Seals:BlueSeal:4,PurpleSeal:1 | Special:[BlueSeal 10:1,Gold 8:1,BlueSeal 6:1,Gold 6:1]
HAND LEVELS: Pair Lv12(175x13,p:35), Straight Lv6(180x19,p:5), Two Pair Lv6(120x7,p:0), Three of a Kind Lv3(70x7,p:3), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (315 x 965.2 = 304,025)
HUD: selecting_hand | A10 | $35 | H:1 D:4 | 659,981/840,000 | Boss:The Manacle | Jokers:Supernova,Ramen,Banner,Cavendish,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `137782` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `f4e172c12ee453f6c0c25f0c84f13cc313e91424a85cdc901a43ad27bf8ca323`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `1,088` |
| 2 | The Pillar | Space Joker, Supernova | - | `2,380` |
| 3 | The Hook | Superposition | Hone | `3,960` |
| 4 | The Wheel | Green Joker, Faceless Joker, Mail-In Rebate | Reroll Surplus | `8,188` |
| 5 | The Arm | Card Sharp, Burglar, Constellation | Overstock | `44,460` |
| 6 | The House | Ramen | - | `67,056` |
| 7 | The Psychic | - | Seed Money | `137,782` |
| 8 | Crimson Heart | - | Grabber | `67,320` |
| 9 | The Eye | - | Glow Up | `123,076` |

### Peak-Hand Turn Snapshot (Turn `201`, Ante `7`)
- **Blind:** `The Psychic` (`bl_psychic`) | **Score Breakdown:** `Two Pair` -> `260.0 x 529.932 = 137782`
- **Jokers:** `Spare Trousers, Supernova, Card Sharp, Constellation, Ramen`
- **Vouchers:** `Hone, Overstock, Reroll Surplus, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $52 (cap:$50) | Hands: 3 Discards: 3 HandSize: 7 | Score: 47,242/70,000 | BestHand: 88,082
ACTIVE BLIND: The Psychic (70,000): Must play 5 cards
VOUCHERS (4): Hone (Foil, Holographic, and Polychrome cards appear 2x more often), Overstock (+1 card slot available in shop), Reroll Surplus (Rerolls cost $2 less), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+48M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Constellation [Foil] (now:x1.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$4]
  [4] Ramen (now:x1.72M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (7): [0] KC | [1] 8S | [2] 8S | [3] 5C | [4] 2S | [5] 2H | [6] 2C
DECK (40/57 left): S:9 H:11 C:7 D:13 | Ranks: A:2 K:3 Q:2 J:3 10:4 9:3 8:8 7:5 6:2 5:1 4:6 2:1
DECK MODS: Enh:Steel:3,Glass:2 | Seals:RedSeal:1 | Special:[RedSeal 8:1,Steel K:1,Glass 4:1,Steel 4:1]
HAND LEVELS: Two Pair Lv7(140x8,p:20), Pair Lv7(100x8,p:4), Three of a Kind Lv2(50x5,p:2), Straight Lv2(60x7,p:0), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (278 x 169.9 = 47,242)
HUD: selecting_hand | A7 | $52 | H:3 D:3 | 47,242/70,000 | Boss:The Psychic | Jokers:Spare Trousers,Supernova,Card Sharp,Constellation,Ramen
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `96786` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `796a37e61319baa8a3dacf7ec854427ddeaef68dc1458e263b9f2206bf7e1080`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | To the Moon, Greedy Joker | - | `910` |
| 2 | The House | Mystic Summit, Sly Joker, Runner | - | `4,740` |
| 3 | The Needle | Green Joker, Hanging Chad, Wrathful Joker, Card Sharp | - | `5,640` |
| 4 | The Pillar | - | - | `8,100` |
| 5 | The Wheel | Supernova | - | `15,960` |
| 6 | The Goad | Blue Joker | - | `31,950` |
| 7 | The Window | Burglar | Telescope | `38,010` |
| 8 | Violet Vessel | - | - | `68,328` |
| 9 | The Serpent | - | - | `96,786` |

### Peak-Hand Turn Snapshot (Turn `253`, Ante `9`)
- **Blind:** `The Serpent` (`bl_serpent`) | **Score Breakdown:** `Pair` -> `283.0 x 342.0 = 96786`
- **Jokers:** `Supernova, Green Joker, Blue Joker, Burglar, Card Sharp`
- **Vouchers:** `Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R27 | PHASE: selecting_hand
Money: $13 (cap:$25) | Hands: 6 Discards: 0 HandSize: 8 | Score: 32,368/220,000 | BestHand: 76,638
ACTIVE BLIND: The Serpent (220,000): After Play or Discard, always draw 3 cards
VOUCHERS (1): Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Green Joker (now:+50M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [3] Burglar - When Blind selected, gain +3 Hands and lose all discards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (6): [0] AS | [1] JC | [2] JD | [3] 10H(Wild) | [4] 5D | [5] 4C(BlueSeal)
DECK (44/55 left): S:11 H:13 C:10 D:10 | Ranks: A:3 K:4 Q:2 J:2 10:4 9:3 8:4 7:3 6:4 5:3 4:4 3:4 2:4
DECK MODS: Enh:Glass:1 | Special:[Glass K:1]
HAND LEVELS: Pair Lv12(175x13,p:49), Straight Lv6(180x19,p:3), Two Pair Lv3(60x4,p:5), Straight Flush Lv3(180x16,p:0), Three of a Kind Lv2(50x5,p:0), Full House Lv1(40x4,p:3), Four of a Kind Lv1(60x7,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Pair
LAST PLAY: Pair (289 x 112 = 32,368)
HUD: selecting_hand | A9 | $13 | H:6 D:0 | 32,368/220,000 | Boss:The Serpent | Jokers:Supernova,Green Joker,Blue Joker,Burglar,Card Sharp
LEGAL TOOLS: play_hand(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `81900` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `cf4fbce63740b09e3bb3cd53f3c833c9ff4e3c2ef4870b98f3ce829ea4117eb4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Abstract Joker, Odd Todd | - | `1,240` |
| 2 | The House | Zany Joker, Hologram | - | `4,134` |
| 3 | The Tooth | - | - | `4,224` |
| 4 | The Water | Gros Michel, Raised Fist | - | `4,704` |
| 5 | The Pillar | Blue Joker, Bull, Photograph | Wasteful | `10,422` |
| 6 | The Fish | Odd Todd, Misprint, Cavendish | - | `26,316` |
| 7 | The Serpent | - | Grabber | `45,024` |
| 8 | Cerulean Bell | Green Joker | - | `38,592` |
| 9 | The Mouth | Banner | - | `81,900` |
| 10 | - | - | - | `63,954` |

### Peak-Hand Turn Snapshot (Turn `241`, Ante `9`)
- **Blind:** `The Mouth` (`bl_mouth`) | **Score Breakdown:** `Pair` -> `420.0 x 195.0 = 81900`
- **Jokers:** `Abstract Joker, Green Joker, Blue Joker, Cavendish, Banner`
- **Vouchers:** `Grabber, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R27 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 3 Discards: 5 HandSize: 8 | Score: 115,620/220,000 | BestHand: 58,344
ACTIVE BLIND: The Mouth (220,000): Play only 1 hand type this round | Mouth locked:Pair
VOUCHERS (2): Grabber (Permanently gain +1 hand per round), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [1] Green Joker (now:+15M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [4] Banner - +30 Chips for each remaining discard [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Mercury:
  [0] Jupiter - Level up Flush (+15 Chips, +2 Mult) (targets:0) [sell:$1]
HAND (8): [0] AD | [1] KC | [2] JS | [3] JC | [4] 3H(Lucky) | [5] 3D | [6] 2S | [7] 2D
DECK (37/52 left): S:8 H:12 C:9 D:8 | Ranks: A:3 K:3 Q:4 J:2 10:2 9:3 8:2 7:3 6:4 5:4 4:3 3:2 2:2
DECK MODS: Enh:Lucky:1 | Special:[Lucky 3:1]
HAND LEVELS: Pair Lv13(190x14,p:39), Two Pair Lv8(160x9,p:13), Full House Lv2(65x6,p:2), Straight Lv2(60x7,p:2), Flush Lv1(35x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (442 x 132 = 58,344)
HUD: selecting_hand | A9 | $7 | H:3 D:5 | 115,620/220,000 | Boss:The Mouth | Jokers:Abstract Joker,Green Joker,Blue Joker,Cavendish,Banner
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,5]}}
</tool_call>
```


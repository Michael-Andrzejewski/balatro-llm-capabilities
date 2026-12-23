# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v3_holdout50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `6.710670e+4` (log10: `4.827`)
- **Geometric Mean Best Hand:** `5.833713e+3` (mean log10: `3.766`)
- **Max Best Hand:** `1285020` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `8.0%` (4/50) | **Mean Ante:** `4.32` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS90031` | 1 | 9 | Yes | `1,285,020` | Yes | **PASS** | `0b62e9d9ad8a` |
| 2 | `BHS90006` | 1 | 10 | Yes | `861,900` | Yes | **PASS** | `2640954f977e` |
| 3 | `BHS90026` | 1 | 10 | Yes | `757,152` | Yes | **PASS** | `ae7024e95d38` |
| 4 | `BHS90008` | 1 | 7 | No | `49,800` | Yes | **PASS** | `8e942dc1925e` |
| 5 | `BHS90021` | 1 | 5 | No | `45,360` | Yes | **PASS** | `00563e25b52d` |

## 3.1 Run Detail: Seed `BHS90031` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1285020` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `0b62e9d9ad8a2fa48df1100c54a642aa4f898d11c2ddd1e745d9c3829511caf9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Popcorn, Green Joker, Hanging Chad | - | `1,292` |
| 2 | The Needle | Misprint, Burnt Joker | - | `2,080` |
| 3 | The Tooth | Raised Fist, Photograph | - | `8,140` |
| 4 | The Head | Card Sharp | - | `7,625` |
| 5 | The Goad | - | - | `645,960` |
| 6 | The Wheel | - | Clearance Sale | `33,540` |
| 7 | The Mouth | - | Telescope | `1,285,020` |
| 8 | Verdant Leaf | - | Director's Cut | `350,865` |
| 9 | The Plant | Mail-In Rebate, Dusk | - | `380,160` |

### Peak-Hand Turn Snapshot (Turn `173`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `295.0 x 4356.0 = 1285020`
- **Jokers:** `Green Joker, Hanging Chad, Burnt Joker, Photograph, Card Sharp`
- **Vouchers:** `Clearance Sale, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $32 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/52,500 | BestHand: 645,960
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Green Joker (now:+3M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [2] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$3]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] KS(Glass,RedSeal) | [1] KS(RedSeal) | [2] 9S | [3] 9D | [4] 8H | [5] 6S | [6] 2S | [7] 2C
DECK (42/50 left): S:7 H:12 C:11 D:12 | Ranks: A:2 K:2 Q:3 J:4 10:4 9:2 8:3 7:4 6:3 5:4 4:4 3:4 2:3
DECK MODS: Enh:Gold:1 | Seals:RedSeal:1 | Special:[RedSeal Q:1,Gold K:1]
HAND LEVELS: Pair Lv16(235x17,p:15), High Card Lv6(55x6,p:9), Two Pair Lv3(60x4,p:3), Flush Lv3(65x8,p:0), Straight Lv2(60x7,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:5) | MostPlayed:Pair
LAST PLAY: Pair (255 x 60 = 15,300)
HUD: selecting_hand | A7 | $32 | H:4 D:4 | 0/52,500 | Boss:The Mouth | Jokers:Green Joker,Hanging Chad,Burnt Joker,Photograph,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS90006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `861900` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `2640954f977e2ef2e8613c16b5fd137e870fa92c3439053c45a9ed6a06ad82c8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Photograph | - | `544` |
| 2 | The Needle | Sock and Buskin, Sly Joker, Walkie Talkie, Wily Joker | - | `1,312` |
| 3 | The Psychic | Abstract Joker, Blue Joker | - | `6,942` |
| 4 | The Manacle | Scary Face, Gros Michel | - | `12,128` |
| 5 | The Club | Smiley Face | - | `15,568` |
| 6 | The Window | Arrowhead | Clearance Sale | `42,140` |
| 7 | The Fish | Hanging Chad | Telescope | `83,700` |
| 8 | Crimson Heart | - | - | `87,048` |
| 9 | The House | - | Grabber | `95,418` |
| 10 | The Wheel | - | Liquidation | `861,900` |

### Peak-Hand Turn Snapshot (Turn `247`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `325.0 x 2652.0 = 861900`
- **Jokers:** `Sock and Buskin, Scary Face, Smiley Face, Photograph, Hanging Chad`
- **Vouchers:** `Clearance Sale, Grabber, Liquidation, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/560,000 | BestHand: 95,418
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (4): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Liquidation (All cards and packs in shop are 50% off), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Sock and Buskin - Retrigger all played face cards [sell:$1]
  [1] Scary Face - Played face cards give +30 Chips when scored [sell:$1]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$1]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: Pluto:
  [0] Death - Select 2 cards: converts the left card into the right card (targets:2) [sell:$1]
HAND (8): [0] QC | [1] QD(Glass) | [2] QD | [3] JH | [4] 10H | [5] 10C | [6] 8D | [7] 3C
DECK (43/51 left): S:12 H:11 C:9 D:11 | Ranks: A:1 K:6 Q:2 J:3 10:1 9:4 8:3 7:4 6:4 5:4 4:4 3:3 2:4
DECK MODS: Enh:Mult:1,Lucky:1 | Seals:GoldSeal:1,BlueSeal:1 | Special:[Mult A:1,GoldSeal K:1,Lucky K:1,BlueSeal K:1]
HAND LEVELS: High Card Lv9(85x9,p:17), Pair Lv6(85x7,p:10), Flush Lv5(95x12,p:11), Two Pair Lv3(60x4,p:3), Straight Lv1(30x4,p:4), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:High Card
LAST PLAY: High Card (245 x 294 = 72,030)
HUD: selecting_hand | A10 | $18 | H:5 D:4 | 0/560,000 | Boss:The Wheel | Jokers:Sock and Buskin,Scary Face,Smiley Face,Photograph,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS90026` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `757152` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `ae7024e95d388ade51131059735051e4e1c8402999b0b1e4a24ab2f5787e70ab`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Stuntman | - | `604` |
| 2 | The Goad | The Duo, Arrowhead | - | `1,128` |
| 3 | The House | Faceless Joker, Reserved Parking, Hallucination, Blue Joker | - | `2,880` |
| 4 | The Mark | Hologram, Baseball Card | - | `5,953` |
| 5 | The Water | Card Sharp, Trading Card | Telescope | `19,434` |
| 6 | The Psychic | Mail-In Rebate | Director's Cut | `28,562` |
| 7 | The Manacle | Blueprint | - | `47,376` |
| 8 | Crimson Heart | Hanging Chad | - | `312,480` |
| 9 | The Flint | - | Clearance Sale | `391,680` |
| 10 | The Mouth | - | - | `757,152` |

### Peak-Hand Turn Snapshot (Turn `305`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `239.0 x 3168.0 = 757152`
- **Jokers:** `Hanging Chad, Baseball Card, Card Sharp, Blueprint, Hologram`
- **Vouchers:** `Clearance Sale, Director's Cut, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/840,000 | BestHand: 391,680
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Hanging Chad [Foil] - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Baseball Card - Uncommon Jokers each give X1.5 Mult [sell:$3]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$3]
  [4] Hologram (now:x4M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS(Glass) | [1] AS | [2] KS | [3] QS(BlueSeal) | [4] JC | [5] 9D | [6] 7D | [7] 6C
DECK (56/64 left): S:14 H:14 C:14 D:13 Wild:3 Stone:1 | Ranks: A:3 K:2 Q:2 J:5 10:4 9:6 8:6 7:3 6:5 5:4 4:5 3:4 2:6
DECK MODS: Enh:Wild:3,Glass:1,Steel:1,Stone:1 | Ed:Holo:1,Poly:1 | Seals:BlueSeal:2 | Special:[Wild 9:2,Glass J:1,BlueSeal Holo 2:1,BlueSeal 8:1]
HAND LEVELS: Pair Lv10(145x11,p:44), Flush Lv2(50x6,p:3), Full House Lv2(65x6,p:3), Two Pair Lv2(40x3,p:3), Straight Lv2(60x7,p:2), High Card Lv1(5x1,p:6), Flush House Lv1(140x14,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (196 x 1,620 = 317,520)
HUD: selecting_hand | A10 | $8 | H:4 D:4 | 0/840,000 | Boss:The Mouth | Jokers:Hanging Chad,Baseball Card,Card Sharp,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS90008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `49800` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `8e942dc1925ebea7e5d14ac79e1ba83bdc16038e860322f0f76c030c82a686fd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Square Joker, Brainstorm, Hanging Chad | - | `364` |
| 2 | The Manacle | Burnt Joker, Popcorn | - | `1,848` |
| 3 | The Water | Gros Michel | - | `3,300` |
| 4 | The Head | Sly Joker, Raised Fist, Sock and Buskin, Hologram | - | `8,800` |
| 5 | The Pillar | - | Clearance Sale | `9,603` |
| 6 | The Serpent | Dusk | - | `29,040` |
| 7 | The Ox | - | - | `49,800` |

### Peak-Hand Turn Snapshot (Turn `431`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `150.0 x 332.0 = 49800`
- **Jokers:** `Hanging Chad, Burnt Joker, Sly Joker, Raised Fist, Dusk, Brainstorm`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/52,500 | BestHand: 29,040
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (6/6):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$3]
  [2] Sly Joker [Neg] - +50 Chips if played hand contains a Pair [sell:$3]
  [3] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [4] Dusk - Retrigger all played cards in final hand of round [sell:$2]
  [5] Brainstorm - Copies ability of leftmost Joker [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AS(Glass) | [1] KC | [2] JH | [3] 10H | [4] 10C | [5] 8D | [6] 7S | [7] 6H
DECK (37/50 left): S:9 H:10 C:8 D:10 | Ranks: A:2 K:3 Q:4 J:2 10:2 9:4 8:3 7:3 6:1 5:3 4:3 3:4 2:3
HAND LEVELS: Pair Lv18(265x19,p:32), High Card Lv10(95x10,p:7), Two Pair Lv4(80x5,p:0), Flush Lv1(35x4,p:4), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1), Straight Flush Lv1(100x8,p:1) | MostPlayed:Pair
LAST PLAY: Pair (365 x 25 = 9,125)
HUD: selecting_hand | A7 | $19 | H:4 D:1 | 0/52,500 | Boss:The Ox | Jokers:Hanging Chad,Burnt Joker,Sly Joker,Raised Fist,Dusk,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS90021` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `45360` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `00563e25b52d2ad2e5e066f94b1e28b598d8f057fc835209fd4386c6ce60a06d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Golden Joker, Half Joker | - | `616` |
| 2 | The Club | Mail-In Rebate, Scholar, Odd Todd | - | `1,675` |
| 3 | The Mark | Photograph, Bloodstone | - | `4,480` |
| 4 | The Goad | Hanging Chad | Telescope | `9,360` |
| 5 | The Flint | - | Director's Cut | `45,360` |

### Peak-Hand Turn Snapshot (Turn `113`, Ante `5`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `180.0 x 252.0 = 45360`
- **Jokers:** `Half Joker, Mail-In Rebate, Photograph, Bloodstone, Hanging Chad`
- **Vouchers:** `Director's Cut, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/11,000 | BestHand: 9,360
ACTIVE BLIND: Small Blind (11,000)
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [1] Mail-In Rebate (target:7) - Earn $5 for each discarded card of active rank [sell:$2]
  [2] Photograph [Foil] - First played face card gives X2 Mult when scored [sell:$3]
  [3] Bloodstone [Foil] - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$4]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Empress: none
HAND (8): [0] AS(Mult) | [1] KS(Lucky) | [2] KC | [3] KD | [4] JS | [5] 7S | [6] 4D | [7] 3D
DECK (43/51 left): S:9 H:12 C:12 D:10 | Ranks: A:3 K:1 Q:3 J:3 10:4 9:4 8:4 7:3 6:4 5:4 4:3 3:3 2:4
DECK MODS: Enh:Glass:1 | Seals:PurpleSeal:1,GoldSeal:1 | Special:[PurpleSeal A:1,Glass Q:1,GoldSeal A:1]
HAND LEVELS: Pair Lv3(40x4,p:9), Flush Lv2(50x6,p:0), Two Pair Lv2(40x3,p:0), High Card Lv1(5x1,p:9), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Pair (152 x 24 = 3,648)
HUD: selecting_hand | A5 | $8 | H:4 D:4 | 0/11,000 | Boss:The Flint | Jokers:Half Joker,Mail-In Rebate,Photograph,Bloodstone,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_best_holdout50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.256582e+4` (log10: `4.629`)
- **Geometric Mean Best Hand:** `7.334356e+3` (mean log10: `3.865`)
- **Max Best Hand:** `1285020` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `12.0%` (6/50) | **Mean Ante:** `4.66` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS90031` | 1 | 9 | Yes | `1,285,020` | Yes | **PASS** | `20acf718ad26` |
| 2 | `BHS90026` | 1 | 8 | Yes | `185,538` | Yes | **PASS** | `02a60279a37b` |
| 3 | `BHS90007` | 1 | 8 | Yes | `89,715` | Yes | **PASS** | `0d806f73e035` |
| 4 | `BHS90006` | 1 | 8 | Yes | `68,250` | Yes | **PASS** | `563411abd263` |
| 5 | `BHS90040` | 1 | 8 | Yes | `50,624` | Yes | **PASS** | `075d3598d956` |

## 3.1 Run Detail: Seed `BHS90031` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1285020` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `20acf718ad266b8bf6be4b5580902fa56f6d56d7886891227773f9c2a417d835`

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
| 8 | Verdant Leaf | - | Director's Cut | `416,250` |
| 9 | The Plant | Mail-In Rebate, Dusk | - | `151,320` |

### Peak-Hand Turn Snapshot (Turn `177`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `295.0 x 4356.0 = 1285020`
- **Jokers:** `Green Joker, Hanging Chad, Burnt Joker, Photograph, Card Sharp`
- **Vouchers:** `Clearance Sale, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/52,500 | BestHand: 645,960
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
HAND LEVELS: Pair Lv16(235x17,p:15), High Card Lv6(55x6,p:9), Two Pair Lv4(80x5,p:3), Flush Lv3(65x8,p:0), Straight Lv2(60x7,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:5) | MostPlayed:Pair
LAST PLAY: Pair (243 x 60 = 14,580)
HUD: selecting_hand | A7 | $19 | H:4 D:4 | 0/52,500 | Boss:The Mouth | Jokers:Green Joker,Hanging Chad,Burnt Joker,Photograph,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS90026` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `185538` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `02a60279a37ba026c6b42e509441a98d82164bc2bd8c90be106247bcf241404f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Stuntman, Sly Joker | - | `3,840` |
| 2 | The Goad | Arrowhead | - | `3,960` |
| 3 | The House | Faceless Joker, Hallucination, Reserved Parking, Blue Joker | - | `6,253` |
| 4 | The Mark | Hologram, Baseball Card | - | `8,181` |
| 5 | The Water | Card Sharp, Trading Card, Fibonacci | Telescope | `16,830` |
| 6 | The Psychic | - | Director's Cut | `86,580` |
| 7 | The Manacle | Blueprint | - | `142,560` |
| 8 | Crimson Heart | Hanging Chad | - | `185,538` |

### Peak-Hand Turn Snapshot (Turn `193`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `321.0 x 578.0 = 185538`
- **Jokers:** `Stuntman, Hanging Chad, Card Sharp, Blueprint, Hologram`
- **Vouchers:** `Director's Cut, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $21 (cap:$25) | Hands: 4 Discards: 0 HandSize: 6 | Score: 0/50,000 | BestHand: 142,560
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Hanging Chad [Foil] - Retrigger first played scoring card 2 additional times [sell:$3]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Hologram (now:x4.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (6): [0] AD | [1] JS | [2] JH | [3] JC | [4] 4H | [5] 2S(Holo,BlueSeal)
DECK (39/63 left): S:10 H:9 C:10 D:10 Wild:1 | Ranks: A:2 K:3 Q:4 J:1 10:3 9:4 8:5 7:4 6:4 5:2 4:1 3:2 2:4
DECK MODS: Enh:Glass:1,Steel:1,Wild:1 | Seals:BlueSeal:2,RedSeal:1 | Special:[RedSeal Glass 5:1,BlueSeal 8:1,Steel 6:1,BlueSeal K:1]
HAND LEVELS: Pair Lv6(85x7,p:19), Flush Lv3(65x8,p:2), High Card Lv2(15x2,p:12), Straight Lv2(60x7,p:0), Full House Lv1(40x4,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: Pair (335 x 204 = 68,340)
HUD: selecting_hand | A8 | $21 | H:4 D:0 | 0/50,000 | Boss:Crimson Heart | Jokers:Stuntman,Hanging Chad,Card Sharp,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS90007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `89715` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `0d806f73e035122900d0c391f454bcc1a888f24f01053d3b8f741bc5c938e493`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Brainstorm, Mystic Summit | - | `1,482` |
| 2 | The Club | Mad Joker, Burnt Joker, Jolly Joker | - | `2,144` |
| 3 | The Flint | Constellation | - | `2,173` |
| 4 | The Eye | Smiley Face | - | `7,128` |
| 5 | The Head | - | Clearance Sale | `14,760` |
| 6 | The Hook | - | - | `24,633` |
| 7 | The Water | - | - | `29,647` |
| 8 | Violet Vessel | - | - | `89,715` |

### Peak-Hand Turn Snapshot (Turn `387`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `Pair` -> `405.0 x 221.52000000000024 = 89715`
- **Jokers:** `Constellation, Burnt Joker, Mystic Summit, Smiley Face, Brainstorm`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $24 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 27,001/300,000 | BestHand: 48,024
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Constellation (now:x2.6M) - Gains X0.1 Mult every time a Planet card is used [sell:$2]
  [1] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$3]
  [2] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [3] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Saturn: none
HAND (8): [0] KD | [1] 10S | [2] 10H | [3] 7S | [4] 6D | [5] 5C | [6] 5D | [7] 4D
DECK (25/54 left): S:7 H:5 C:6 D:7 | Ranks: A:4 Q:2 J:3 10:1 9:2 8:4 7:2 6:2 5:2 4:1 3:1 2:1
DECK MODS: Enh:Gold:1 | Special:[Gold J:1]
HAND LEVELS: Pair Lv26(385x27,p:35), High Card Lv15(145x15,p:4), Two Pair Lv4(80x5,p:6), Flush Lv4(80x10,p:3), Full House Lv2(65x6,p:2), Straight Lv2(60x7,p:2), Four of a Kind Lv2(90x10,p:1), Three of a Kind Lv2(50x5,p:1) | MostPlayed:Pair
LAST PLAY: High Card (155 x 174.2 = 27,001)
HUD: selecting_hand | A8 | $24 | H:3 D:0 | 27,001/300,000 | Boss:Violet Vessel | Jokers:Constellation,Burnt Joker,Mystic Summit,Smiley Face,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS90006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `68250` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `563411abd26368623d0883e7f2aa5df74719ddd81ebdfdd071157144bd41c2e6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Photograph | - | `608` |
| 2 | The Needle | Sock and Buskin, Sly Joker, Walkie Talkie, Wily Joker | - | `1,980` |
| 3 | The Psychic | Abstract Joker, Blue Joker | - | `8,084` |
| 4 | The Manacle | Scary Face | - | `11,749` |
| 5 | The Club | Smiley Face | - | `16,200` |
| 6 | The Window | Arrowhead | Clearance Sale | `18,620` |
| 7 | The Fish | Hanging Chad | - | `61,232` |
| 8 | Crimson Heart | - | - | `68,250` |

### Peak-Hand Turn Snapshot (Turn `185`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `525.0 x 130.0 = 68250`
- **Jokers:** `Sock and Buskin, Abstract Joker, Scary Face, Photograph, Arrowhead, Hanging Chad`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 3 Discards: 4 HandSize: 7 | Score: 34,310/50,000 | BestHand: 61,232
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (6/6):
  [0] Sock and Buskin - Retrigger all played face cards [sell:$2]
  [1] Abstract Joker [Neg] - +3 Mult for each Joker card [sell:$3]
  [2] Scary Face - Played face cards give +30 Chips when scored [sell:$1]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Arrowhead - Played Spades give +50 Chips when scored [sell:$2]
  [5] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (7): [0] JS | [1] JD | [2] 9H | [3] 8S | [4] 7D | [5] 6C | [6] 4H
DECK (44/52 left): S:10 H:11 C:11 D:12 | Ranks: A:1 K:6 Q:4 J:2 10:4 9:3 8:3 7:3 6:3 5:4 4:3 3:4 2:4
DECK MODS: Enh:Mult:2,Lucky:1 | Seals:GoldSeal:2 | Special:[GoldSeal K:1,GoldSeal Lucky K:1,Mult Q:1,Mult K:1]
HAND LEVELS: High Card Lv8(75x8,p:15), Pair Lv6(85x7,p:8), Flush Lv5(95x12,p:7), Full House Lv2(65x6,p:2), Straight Lv1(30x4,p:3), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (235 x 146 = 34,310)
HUD: selecting_hand | A8 | $26 | H:3 D:4 | 34,310/50,000 | Boss:Crimson Heart | Jokers:Sock and Buskin,Abstract Joker,Scary Face,Photograph,Arrowhead,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS90040` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `50624` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `075d3598d9561409d44671b3ecc00d0aa9b57f3124131ebc306b2c3dc1cd9704`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Popcorn, Ride the Bus | - | `1,659` |
| 2 | The Water | Crafty Joker, Scary Face, Wily Joker | - | `1,848` |
| 3 | The Fish | Zany Joker, Bull | - | `5,549` |
| 4 | The Flint | Ancient Joker | - | `4,745` |
| 5 | The Club | Brainstorm | - | `10,454` |
| 6 | The House | Blackboard | - | `20,662` |
| 7 | The Pillar | Blue Joker | - | `41,998` |
| 8 | Violet Vessel | - | - | `50,624` |

### Peak-Hand Turn Snapshot (Turn `197`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `256.0 x 197.75 = 50624`
- **Jokers:** `Ride the Bus, Bull, Ancient Joker, Blackboard, Brainstorm, Blue Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 21,844/75,000 | BestHand: 44,196
ACTIVE BLIND: Big Blind (75,000)
JOKERS (6/6):
  [0] Ride the Bus (now:+40M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [1] Bull - +2 Chips for each $1 you have [sell:$3]
  [2] Ancient Joker [Foil] (target:Spades) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
  [5] Blue Joker [Neg] - +2 Chips for each remaining card in deck [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS | [1] KS | [2] QC | [3] JS | [4] 5S | [5] 5D | [6] 4S | [7] 4C
DECK (35/52 left): S:8 H:8 C:11 D:8 | Ranks: A:3 K:3 Q:2 J:3 10:3 9:3 8:4 7:3 6:3 5:2 3:3 2:3
DECK MODS: Enh:Mult:1,Glass:1 | Seals:RedSeal:1 | Special:[Mult A:1,RedSeal A:1,Glass K:1]
HAND LEVELS: Pair Lv5(70x6,p:27), Two Pair Lv4(80x5,p:4), High Card Lv2(15x2,p:10), Flush Lv2(50x6,p:2), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (254 x 86 = 21,844)
HUD: selecting_hand | A8 | $19 | H:3 D:2 | 21,844/75,000 | Boss:Violet Vessel | Jokers:Ride the Bus,Bull,Ancient Joker,Blackboard,Brainstorm,Blue Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6,7]}}
</tool_call>
```


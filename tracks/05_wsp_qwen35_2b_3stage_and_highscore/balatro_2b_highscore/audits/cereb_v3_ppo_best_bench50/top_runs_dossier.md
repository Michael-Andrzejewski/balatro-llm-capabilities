# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_best_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.385024e+4` (log10: `4.642`)
- **Geometric Mean Best Hand:** `1.211477e+4` (mean log10: `4.083`)
- **Max Best Hand:** `540540` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `22.0%` (11/50) | **Mean Ante:** `5.44` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH11` | 1 | 9 | Yes | `540,540` | Yes | **PASS** | `9a7f1fc3ea3e` |
| 2 | `BENCH09` | 1 | 10 | Yes | `532,800` | Yes | **PASS** | `03d3938df5d2` |
| 3 | `BENCH10` | 1 | 10 | Yes | `184,748` | Yes | **PASS** | `9a6b382512cd` |
| 4 | `BENCH34` | 1 | 9 | Yes | `115,968` | Yes | **PASS** | `4ca025d446f1` |
| 5 | `BENCH43` | 1 | 7 | No | `87,696` | Yes | **PASS** | `510d8cb766db` |

## 3.1 Run Detail: Seed `BENCH11` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `540540` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `9a7f1fc3ea3ef0f406f947bdef5b358ca51287b73e1387a7e909d4390f9d38d4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Gros Michel, Onyx Agate | - | `720` |
| 2 | The Needle | Cavendish | - | `8,775` |
| 3 | The Flint | Sock and Buskin, Four Fingers | Director's Cut | `7,560` |
| 4 | The Psychic | Gluttonous Joker, Hologram | - | `15,198` |
| 5 | The Mark | - | - | `7,920` |
| 6 | The Manacle | Brainstorm | - | `64,759` |
| 7 | The Eye | Hanging Chad, Photograph | Telescope | `98,010` |
| 8 | Verdant Leaf | - | Overstock | `540,540` |
| 9 | The Serpent | - | Seed Money | `100,035` |

### Peak-Hand Turn Snapshot (Turn `197`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `105.0 x 5148.0 = 540540`
- **Jokers:** `Photograph, Hanging Chad, Cavendish, Hologram, Brainstorm`
- **Vouchers:** `Director's Cut, Overstock, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $34 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/75,000 | BestHand: 98,010
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (3): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Overstock (+1 card slot available in shop), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [3] Hologram (now:x3.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] QC(Mult) | [1] 7S | [2] 5C(Wild,Poly) | [3] 4S | [4] 3C | [5] 3D | [6] 2H | [7] Stone
DECK (44/61 left): S:10 H:9 C:11 D:14 | Ranks: A:1 K:5 Q:5 J:4 10:3 9:3 8:2 7:4 6:6 5:3 4:2 3:2 2:4
DECK MODS: Enh:Mult:2,Steel:2,Bonus:2,Lucky:1,Glass:1 | Seals:PurpleSeal:2 | Special:[Bonus Q:2,PurpleSeal Mult K:1,Steel J:1,Lucky Q:1]
HAND LEVELS: Pair Lv5(70x6,p:7), Flush Lv4(80x10,p:11), High Card Lv3(25x3,p:10), Full House Lv1(40x4,p:6), Two Pair Lv1(20x2,p:5), Straight Lv1(30x4,p:4), Straight Flush Lv1(100x8,p:2) | MostPlayed:Flush
LAST PLAY: High Card (55 x 1,053 = 57,915)
HUD: selecting_hand | A8 | $34 | H:4 D:2 | 0/75,000 | Boss:Violet Vessel | Jokers:Photograph,Hanging Chad,Cavendish,Hologram,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH09` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `532800` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `03d3938df5d2e1116806b6229e753b00c91d06024432da9e3c4d2d05687ebb40`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Arrowhead | - | `560` |
| 2 | The Goad | Photograph, Green Joker, Business Card, Half Joker | - | `2,576` |
| 3 | The Arm | Abstract Joker | - | `4,212` |
| 4 | The Hook | - | - | `6,860` |
| 5 | The Manacle | Hanging Chad | - | `8,619` |
| 6 | The Wall | Baron | - | `46,505` |
| 7 | The Wheel | Brainstorm | - | `49,140` |
| 8 | Amber Acorn | Photograph, Brainstorm, Hanging Chad, Baron, Arrowhead | - | `203,040` |
| 9 | The Fish | DNA, Pareidolia | Clearance Sale | `532,800` |
| 10 | - | - | Telescope | `29,580` |

### Peak-Hand Turn Snapshot (Turn `218`, Ante `9`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `370.0 x 1440.0 = 532800`
- **Jokers:** `Photograph, Brainstorm, Hanging Chad, Baron, Arrowhead`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R25 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/110,000 | BestHand: 203,040
ACTIVE BLIND: Small Blind (110,000)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] Brainstorm - Copies ability of leftmost Joker [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [3] Baron - Each King held in hand gives X1.5 Mult [sell:$3]
  [4] Arrowhead - Played Spades give +50 Chips when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KS(Gold) | [1] KS(Gold) | [2] KH | [3] KC | [4] QH(BlueSeal) | [5] JC(BlueSeal) | [6] 10C | [7] 5D
DECK (23/51 left): S:8 H:3 C:5 D:7 | Ranks: A:2 K:2 J:3 10:1 9:4 8:2 6:1 4:3 3:2 2:3
DECK MODS: Enh:Steel:2 | Seals:BlueSeal:1 | Special:[Steel K:1,BlueSeal J:1,Steel A:1]
HAND LEVELS: Pair Lv9(130x10,p:25), High Card Lv6(55x6,p:6), Flush Lv4(80x10,p:3), Two Pair Lv3(60x4,p:9), Straight Lv2(60x7,p:4), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (170 x 960 = 163,200)
HUD: selecting_hand | A9 | $16 | H:4 D:0 | 0/110,000 | Boss:The Fish | Jokers:Photograph,Brainstorm,Hanging Chad,Baron,Arrowhead
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH10` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184748` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `9a6b382512cd81ba576af14f61fd7a34b1587af2903ccb2127ded396a4c7c742`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Square Joker, Riff-raff, Abstract Joker, Sly Joker | - | `1,176` |
| 2 | The Mouth | Droll Joker | - | `2,040` |
| 3 | The Goad | Green Joker, Constellation, Blue Joker, Acrobat | Clearance Sale | `3,218` |
| 4 | The Psychic | - | - | `6,216` |
| 5 | The Window | - | Liquidation | `10,608` |
| 6 | The Water | - | - | `21,610` |
| 7 | The Ox | - | - | `48,778` |
| 8 | Crimson Heart | - | - | `62,465` |
| 9 | The Pillar | Mail-In Rebate | Crystal Ball | `77,670` |
| 10 | - | - | - | `184,748` |

### Peak-Hand Turn Snapshot (Turn `231`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `292.0 x 632.7000000000005 = 184748`
- **Jokers:** `Green Joker, Constellation, Blue Joker, Acrobat`
- **Vouchers:** `Clearance Sale, Crystal Ball, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $13 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 128,533/560,000 | BestHand: 77,670
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Crystal Ball (+1 consumable slot), Liquidation (All cards and packs in shop are 50% off)
JOKERS (4/5):
  [0] Green Joker (now:+40M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Constellation (now:x3.7M) - Gains X0.1 Mult every time a Planet card is used [sell:$1]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$1]
  [3] Acrobat - X3 Mult on final hand of round [sell:$1]
CONSUMABLES (1/3) | LastTarot/Planet: Pluto:
  [0] The Wheel of Fortune - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker (targets:0) [sell:$1]
HAND (8): [0] KH(Bonus) | [1] KC | [2] JH | [3] 10D | [4] 8H | [5] 5H | [6] 3H | [7] 3D
DECK (11/51 left): S:5 H:2 C:2 D:2 | Ranks: K:1 Q:1 10:1 9:1 8:2 7:1 6:1 4:1 3:1 2:1
DECK MODS: Enh:Steel:1 | Special:[Steel K:1]
HAND LEVELS: Pair Lv15(220x16,p:37), High Card Lv4(35x4,p:4), Full House Lv4(115x10,p:2), Four of a Kind Lv4(150x16,p:0), Two Pair Lv3(60x4,p:3), Flush Lv2(50x6,p:4), Three of a Kind Lv2(50x5,p:1), Straight Flush Lv2(140x12,p:0) | MostPlayed:Pair
LAST PLAY: Pair (272 x 207.2 = 56,358)
HUD: selecting_hand | A10 | $13 | H:1 D:0 | 128,533/560,000 | Boss:The Flint | Jokers:Green Joker,Constellation,Blue Joker,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH34` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `115968` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `4ca025d446f149e9176e8009c36b5adf9cc603c49ee2442d010964e78ea8f73d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Blue Joker | - | `604` |
| 2 | The Club | Supernova | - | `1,078` |
| 3 | The Mouth | Hallucination, Misprint, Gros Michel, Half Joker | - | `5,452` |
| 4 | The Wall | Cavendish | - | `13,716` |
| 5 | The Window | Hanging Chad, The Duo | Overstock | `20,916` |
| 6 | The Arm | - | - | `50,796` |
| 7 | The Pillar | Photograph | Grabber | `115,968` |
| 8 | Crimson Heart | Mail-In Rebate | Crystal Ball | `110,592` |
| 9 | - | - | - | `84,168` |

### Peak-Hand Turn Snapshot (Turn `132`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `151.0 x 768.0 = 115968`
- **Jokers:** `Blue Joker, Cavendish, Hanging Chad, The Duo, Photograph`
- **Vouchers:** `Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $24 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/35,000 | BestHand: 50,796
ACTIVE BLIND: Small Blind (35,000)
VOUCHERS (1): Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [1] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AH | [1] KH(Glass) | [2] QD | [3] 6S | [4] 4C | [5] 3S | [6] 3C | [7] 2H
DECK (43/51 left): S:11 H:10 C:11 D:11 | Ranks: A:2 K:4 Q:2 J:4 10:4 9:4 8:4 7:4 6:3 5:4 4:3 3:2 2:3
DECK MODS: Enh:Steel:1,Mult:1,Glass:1 | Special:[Steel A:1,Mult Q:1,Glass J:1]
HAND LEVELS: Flush Lv6(110x14,p:3), High Card Lv4(35x4,p:2), Two Pair Lv2(40x3,p:1), Straight Flush Lv2(140x12,p:0), Pair Lv1(10x2,p:22), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (116 x 144 = 16,704)
HUD: selecting_hand | A7 | $24 | H:4 D:4 | 0/35,000 | Boss:The Pillar | Jokers:Blue Joker,Cavendish,Hanging Chad,The Duo,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH43` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `87696` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `510d8cb766db2e4df1990b75ff591fc500ab5d8eec8aae728a3427a787e20935`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Constellation, Odd Todd | - | `280` |
| 2 | The Goad | Ice Cream, Wrathful Joker, Abstract Joker | - | `5,938` |
| 3 | The Tooth | - | - | `8,496` |
| 4 | The Wall | Stuntman, Hanging Chad | - | `12,508` |
| 5 | The Flint | Smiley Face | - | `27,903` |
| 6 | The Eye | - | - | `31,407` |
| 7 | The Needle | Mail-In Rebate, Brainstorm | - | `87,696` |

### Peak-Hand Turn Snapshot (Turn `163`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `580.0 x 151.20000000000007 = 87696`
- **Jokers:** `Stuntman, Hanging Chad, Smiley Face, Constellation, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 4 Discards: 2 HandSize: 6 | Score: 0/52,500 | BestHand: 31,407
ACTIVE BLIND: Big Blind (52,500)
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [3] Constellation (now:x2.1M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (6): [0] AH | [1] QS(Glass) | [2] QH | [3] JH | [4] 5H | [5] 2H
DECK (34/47 left): S:9 H:7 C:8 D:10 | Ranks: A:2 K:3 Q:1 J:2 10:3 9:4 8:2 7:4 6:2 5:1 4:4 3:3 2:3
DECK MODS: Enh:Mult:1 | Special:[Mult A:1]
HAND LEVELS: Two Pair Lv4(80x5,p:7), Pair Lv3(40x4,p:10), Straight Lv3(90x10,p:2), Flush Lv2(50x6,p:4), Four of a Kind Lv2(90x10,p:0), Full House Lv2(65x6,p:0), Three of a Kind Lv2(50x5,p:0), High Card Lv1(5x1,p:10) | MostPlayed:High Card
LAST PLAY: High Card (535 x 32.0 = 17,120)
HUD: selecting_hand | A7 | $15 | H:4 D:2 | 0/52,500 | Boss:The Needle | Jokers:Stuntman,Hanging Chad,Smiley Face,Constellation,Brainstorm
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```


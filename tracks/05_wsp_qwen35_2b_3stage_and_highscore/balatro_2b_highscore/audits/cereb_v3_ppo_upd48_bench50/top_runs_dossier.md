# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd48_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.531534e+4` (log10: `4.403`)
- **Geometric Mean Best Hand:** `1.287886e+4` (mean log10: `4.110`)
- **Max Best Hand:** `220948` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `12.0%` (6/50) | **Mean Ante:** `5.36` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH08` | 1 | 10 | Yes | `220,948` | Yes | **PASS** | `6687cd8b8a93` |
| 2 | `BENCH09` | 1 | 8 | Yes | `152,950` | Yes | **PASS** | `0a5420a8c22b` |
| 3 | `BENCH10` | 1 | 9 | Yes | `117,028` | Yes | **PASS** | `48c4bea047e7` |
| 4 | `BENCH23` | 1 | 10 | Yes | `65,630` | Yes | **PASS** | `a1f269313968` |
| 5 | `BENCH06` | 1 | 8 | Yes | `62,730` | Yes | **PASS** | `f85820d1dc69` |

## 3.1 Run Detail: Seed `BENCH08` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `220948` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `6687cd8b8a93906243035c364d7dc697de3fe82b005c342deb72ab47a4765492`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Green Joker | - | `365` |
| 2 | The Goad | Hologram, Odd Todd, Mystic Summit, Scary Face | - | `5,346` |
| 3 | The Tooth | Bull | - | `4,182` |
| 4 | The Needle | - | - | `12,061` |
| 5 | The Window | Ramen | - | `15,552` |
| 6 | The House | - | - | `51,906` |
| 7 | The Ox | - | - | `73,487` |
| 8 | Verdant Leaf | Mime | - | `55,970` |
| 9 | The Arm | - | - | `138,873` |
| 10 | - | - | - | `220,948` |

### Peak-Hand Turn Snapshot (Turn `227`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `211.0 x 1047.1499999999999 = 220948`
- **Jokers:** `Green Joker, Hologram, Bull, Ramen, Mime`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R27 | PHASE: selecting_hand
Money: $11 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/560,000 | BestHand: 138,873
ACTIVE BLIND: Small Blind (560,000)
JOKERS (5/5):
  [0] Green Joker (now:+39M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Hologram (now:x4.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [2] Bull - +2 Chips for each $1 you have [sell:$3]
  [3] Ramen (now:x1.79M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Mime [Foil] - Retrigger all card held in hand abilities [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] KC | [1] QC(Steel) | [2] JD(Holo) | [3] QD(Gold) | [4] JD | [5] 10C(Glass) | [6] 9D | [7] 8D
DECK (44/64 left): S:12 H:12 C:10 D:10 Wild:1 | Ranks: A:3 K:4 Q:4 J:3 10:4 9:3 8:4 7:3 6:5 5:3 4:3 3:3 2:2
DECK MODS: Enh:Gold:2,Mult:2,Bonus:2,Steel:1,Glass:1,Wild:1 | Ed:Holo:2 | Seals:BlueSeal:2,GoldSeal:1 | Special:[Gold A:1,Steel K:1,Glass Q:1,Gold Q:1]
HAND LEVELS: High Card Lv5(45x5,p:8), Flush Lv5(95x12,p:2), Pair Lv4(55x5,p:24), Straight Lv3(90x10,p:2), Two Pair Lv2(40x3,p:7), Full House Lv2(65x6,p:5), Three of a Kind Lv2(50x5,p:1), Five of a Kind Lv2(155x15,p:0) | MostPlayed:Pair
LAST PLAY: High Card (137 x 1,013.7 = 138,873)
HUD: selecting_hand | A10 | $11 | H:4 D:1 | 0/560,000 | Boss:The Psychic | Jokers:Green Joker,Hologram,Bull,Ramen,Mime
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,5,6]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH09` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `152950` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `0a5420a8c22bc143b11ce0e472d6f19ba31a17decf8baaf8edf7fc3063244874`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Arrowhead | - | `560` |
| 2 | The Goad | Photograph, Green Joker, Half Joker, Gift Card | - | `2,576` |
| 3 | The Arm | - | - | `2,480` |
| 4 | The Hook | Mail-In Rebate | - | `3,531` |
| 5 | The Manacle | Hanging Chad, Smiley Face, Bull | - | `31,098` |
| 6 | The Wall | - | - | `42,028` |
| 7 | The Wheel | Brainstorm | - | `130,435` |
| 8 | Amber Acorn | - | - | `152,950` |

### Peak-Hand Turn Snapshot (Turn `193`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `175.0 x 874.0 = 152950`
- **Jokers:** `Hanging Chad, Smiley Face, Green Joker, Photograph, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/75,000 | BestHand: 130,435
ACTIVE BLIND: Big Blind (75,000)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Smiley Face [Foil] - Played face cards give +5 Mult when scored [sell:$3]
  [2] Green Joker (now:+24M) - +1 Mult per hand played, -1 Mult per discard [sell:$6]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$6]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KS | [1] KC(Steel) | [2] QH | [3] 8D | [4] 7D | [5] 6H | [6] 2H | [7] 2D
DECK (43/51 left): S:12 H:10 C:12 D:9 | Ranks: A:2 K:3 Q:2 J:5 10:4 9:4 8:3 7:3 6:3 5:4 4:4 3:4 2:2
DECK MODS: Enh:Steel:1 | Seals:BlueSeal:2,RedSeal:1 | Special:[BlueSeal J:2,RedSeal 8:1,Steel A:1]
HAND LEVELS: Pair Lv8(115x9,p:20), High Card Lv8(75x8,p:13), Flush Lv4(80x10,p:4), Two Pair Lv3(60x4,p:2), Straight Lv2(60x7,p:3), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (210 x 595 = 124,950)
HUD: selecting_hand | A8 | $18 | H:4 D:4 | 0/75,000 | Boss:Amber Acorn | Jokers:Hanging Chad,Smiley Face,Green Joker,Photograph,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH10` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `117028` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `48c4bea047e751bd42a15064714fc02284de3c76f2b2a306e283b418c8b4f5db`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Square Joker, Riff-raff, Abstract Joker, Sly Joker | - | `1,288` |
| 2 | The Mouth | Droll Joker | - | `2,176` |
| 3 | The Goad | Green Joker, Constellation, Blue Joker | Clearance Sale | `3,927` |
| 4 | The Psychic | - | - | `7,484` |
| 5 | The Window | - | Liquidation | `10,976` |
| 6 | The Water | Photograph, Hanging Chad | Crystal Ball | `19,760` |
| 7 | The Ox | - | - | `86,630` |
| 8 | Crimson Heart | - | - | `117,028` |
| 9 | - | Mail-In Rebate | Omen Globe | `105,128` |

### Peak-Hand Turn Snapshot (Turn `161`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `378.0 x 309.60000000000014 = 117028`
- **Jokers:** `Green Joker, Constellation, Blue Joker, Photograph, Hanging Chad`
- **Vouchers:** `Clearance Sale, Crystal Ball, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $9 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/50,000 | BestHand: 86,630
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Crystal Ball (+1 consumable slot), Liquidation (All cards and packs in shop are 50% off)
JOKERS (5/5):
  [0] Green Joker (now:+32M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Constellation (now:x2.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$1]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$1]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$1]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
CONSUMABLES (0/3) | LastTarot/Planet: Mars: none
HAND (8): [0] KH(Bonus) | [1] KC | [2] 7S | [3] 7C | [4] 6H | [5] 5C | [6] 3S | [7] 3D
DECK (44/52 left): S:11 H:11 C:10 D:12 | Ranks: A:3 K:2 Q:4 J:4 10:4 9:4 8:4 7:2 6:3 5:3 4:4 3:2 2:5
DECK MODS: Enh:Gold:2 | Seals:GoldSeal:1 | Special:[Gold K:2,GoldSeal Q:1]
HAND LEVELS: Pair Lv11(160x12,p:25), High Card Lv3(25x3,p:3), Two Pair Lv2(40x3,p:5), Flush Lv2(50x6,p:2), Four of a Kind Lv2(90x10,p:0), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (282 x 307.2 = 86,630) +$3
HUD: selecting_hand | A8 | $9 | H:4 D:4 | 0/50,000 | Boss:Crimson Heart | Jokers:Green Joker,Constellation,Blue Joker,Photograph,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH23` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `65630` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `a1f26931396841cbe784230fb9a92a99e45732773cb8ee0e2fa741e78740e0ca`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Wee Joker, Jolly Joker, Green Joker | - | `468` |
| 2 | The Psychic | Arrowhead, Ramen | - | `2,688` |
| 3 | The Flint | Scary Face | - | `7,372` |
| 4 | The Tooth | - | - | `7,151` |
| 5 | The Eye | - | - | `9,118` |
| 6 | The Water | Hologram | - | `22,429` |
| 7 | The Wheel | - | - | `47,084` |
| 8 | Cerulean Bell | - | - | `53,974` |
| 9 | The Pillar | - | - | `65,630` |
| 10 | - | Brainstorm | Overstock | `57,591` |

### Peak-Hand Turn Snapshot (Turn `207`, Ante `9`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Two Pair` -> `262.0 x 250.49999999999997 = 65630`
- **Jokers:** `Wee Joker, Green Joker, Scary Face, Ramen, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R27 | PHASE: selecting_hand
Money: $21 (cap:$25) | Hands: 1 Discards: 3 HandSize: 8 | Score: 154,662/220,000 | BestHand: 57,406
ACTIVE BLIND: The Pillar (220,000): Cards played previously this Ante are debuffed
JOKERS (5/5):
  [0] Wee Joker (now:+80C) - Gains +8 Chips per scored 2 [sell:$4]
  [1] Green Joker (now:+52M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [3] Ramen (now:x1.67M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Hologram (now:x2.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AH | [1] AD(Bonus) | [2] JC | [3] 10H | [4] 10C(DEBUFF) | [5] 9H | [6] 7D | [7] 3H
DECK (31/56 left): S:5 H:8 C:7 D:10 Stone:1 | Ranks: A:1 K:4 Q:4 J:4 10:1 9:1 8:3 7:1 6:2 5:2 4:2 3:2 2:3
DECK MODS: Enh:Bonus:1,Stone:1,Steel:1 | Seals:RedSeal:1,PurpleSeal:1 | Special:[Bonus Q:1,Stone Stone:1,RedSeal K:1,PurpleSeal Steel J:1]
HAND LEVELS: Pair Lv6(85x7,p:31), Two Pair Lv6(120x7,p:9), High Card Lv4(35x4,p:8), Flush Lv4(80x10,p:4), Straight Lv2(60x7,p:5), Full House Lv2(65x6,p:2), Three of a Kind Lv1(30x3,p:4) | MostPlayed:Pair
LAST PLAY: Two Pair (220 x 260.9 = 57,406)
HUD: selecting_hand | A9 | $21 | H:1 D:3 | 154,662/220,000 | Boss:The Pillar | Jokers:Wee Joker,Green Joker,Scary Face,Ramen,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH06` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `62730` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `f85820d1dc6922ca026acf781c03575acebf201a9587e5ce827bcf0a83579401`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Zany Joker, Square Joker | - | `1,280` |
| 2 | The Mouth | Photograph, Onyx Agate | - | `2,448` |
| 3 | The Pillar | Arrowhead, Gros Michel | - | `3,483` |
| 4 | The Psychic | Hallucination | - | `6,110` |
| 5 | The Eye | Abstract Joker, 8 Ball, Hanging Chad | - | `10,750` |
| 6 | The Fish | Cavendish | - | `21,012` |
| 7 | The Hook | Blackboard | - | `62,730` |
| 8 | Crimson Heart | - | - | `34,128` |

### Peak-Hand Turn Snapshot (Turn `153`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `205.0 x 306.0 = 62730`
- **Jokers:** `Square Joker, Abstract Joker, 8 Ball, Hanging Chad, Cavendish, Blackboard`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/35,000 | BestHand: 21,012
ACTIVE BLIND: Small Blind (35,000)
JOKERS (6/6):
  [0] Square Joker (now:+24C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] 8 Ball [Neg] - 1 in 4 chance per scored 8 to create a Tarot card [sell:$5]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [5] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS(Mult) | [1] JC | [2] 10C | [3] 9S | [4] 9C | [5] 5S | [6] 5C | [7] 2C
DECK (35/52 left): S:10 H:9 C:8 D:8 | Ranks: A:2 K:4 Q:2 J:3 10:2 9:1 8:3 7:4 6:3 5:1 4:3 3:4 2:3
DECK MODS: Enh:Lucky:1 | Special:[Lucky K:1]
HAND LEVELS: Flush Lv7(125x16,p:5), High Card Lv5(45x5,p:5), Pair Lv4(55x5,p:3), Straight Lv1(30x4,p:8), Two Pair Lv1(20x2,p:7), Full House Lv1(40x4,p:4), Three of a Kind Lv1(30x3,p:3), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Straight
LAST PLAY: Flush (206 x 102 = 21,012)
HUD: selecting_hand | A7 | $19 | H:4 D:0 | 0/35,000 | Boss:The Hook | Jokers:Square Joker,Abstract Joker,8 Ball,Hanging Chad,Cavendish,Blackboard
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,6,7]}}
</tool_call>
```


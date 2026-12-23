# Overseer-AI Compliance & High-Score Dossier: `compiled_rulebot_v3_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.488965e+4` (log10: `4.396`)
- **Geometric Mean Best Hand:** `6.863518e+3` (mean log10: `3.837`)
- **Max Best Hand:** `172972` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `10.0%` (2/20) | **Mean Ante:** `4.55` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 8 | Yes | `172,972` | Yes | **PASS** | `530252a92337` |
| 2 | `BHS70019` | 1 | 6 | No | `75,600` | Yes | **PASS** | `d33ac9226790` |
| 3 | `BHS70001` | 1 | 7 | No | `61,776` | Yes | **PASS** | `2e2d3e2dda73` |
| 4 | `BHS70008` | 1 | 9 | Yes | `41,600` | Yes | **PASS** | `52990e7a311c` |
| 5 | `BHS70016` | 1 | 7 | No | `37,050` | Yes | **PASS** | `ac8c7b392fc4` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `172972` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `530252a923377c0b0257fb299682c7eb2ca1496ac4d815aa9ef49bc000a775c8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | - | `4,620` |
| 3 | The Hook | Brainstorm, Photograph | - | `7,424` |
| 4 | The Goad | Sock and Buskin | - | `12,350` |
| 5 | The Eye | Lusty Joker, Baseball Card | - | `172,972` |
| 6 | The Window | Erosion, Blackboard, Card Sharp | - | `109,200` |
| 7 | The Ox | Green Joker | - | `79,380` |
| 8 | Amber Acorn | - | - | `124,175` |

### Peak-Hand Turn Snapshot (Turn `131`, Ante `5`)
- **Blind:** `The Eye` (`bl_eye`) | **Score Breakdown:** `Flush` -> `156.0 x 1108.8000000000006 = 172972`
- **Jokers:** `Photograph, Sock and Buskin, Constellation, Baseball Card, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $28 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/22,000 | BestHand: 24,570
ACTIVE BLIND: The Eye (22,000): No repeat hand types this round
JOKERS (5/5):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [2] Constellation (now:x2.2M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [3] Baseball Card - Uncommon Jokers each give X1.5 Mult [sell:$4]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] QC | [1] QD | [2] 9D | [3] 8D | [4] 5D | [5] 4D | [6] 3D | [7] 2C
DECK (40/52 left): S:11 H:11 C:11 D:7 | Ranks: A:4 K:4 Q:2 J:4 10:4 9:2 8:2 7:4 6:4 5:2 4:3 3:2 2:3
DECK MODS: Enh:Steel:1 | Special:[Steel A:1]
HAND LEVELS: High Card Lv6(55x6,p:11), Flush Lv6(110x14,p:1), Two Pair Lv3(60x4,p:3), Four of a Kind Lv3(120x13,p:0), Straight Lv3(90x10,p:0), Straight Flush Lv3(180x16,p:0), Full House Lv2(65x6,p:1), Pair Lv2(25x3,p:1) | MostPlayed:High Card
LAST PLAY: High Card (65 x 378.0 = 24,570)
HUD: selecting_hand | A5 | $28 | H:4 D:3 | 0/22,000 | Boss:The Eye | Jokers:Photograph,Sock and Buskin,Constellation,Baseball Card,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `75600` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `d33ac9226790b0d142e9638e8d3b9938c2cbc258ba68d395ada43a23cff5d7be`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `260` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `4,332` |
| 3 | The Water | - | - | `8,820` |
| 4 | The Mouth | Sock and Buskin, Baron, The Idol | - | `75,600` |
| 5 | The Wall | Bloodstone | - | `23,920` |
| 6 | The Head | - | - | `15,946` |

### Peak-Hand Turn Snapshot (Turn `77`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `175.0 x 432.0 = 75600`
- **Jokers:** `Burnt Joker, Shoot the Moon, Hanging Chad, Sock and Buskin, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 3 Discards: 3 HandSize: 8 | Score: 3,058/7,500 | BestHand: 8,820
ACTIVE BLIND: Big Blind (7,500)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] QH(Glass) | [1] KS | [2] KC | [3] KD | [4] QD | [5] 9H | [6] 4C | [7] 3S
DECK (36/52 left): S:8 H:10 C:9 D:9 | Ranks: A:4 K:1 Q:2 J:3 10:4 9:3 8:4 7:3 6:2 5:4 4:2 3:2 2:2
HAND LEVELS: Pair Lv8(115x9,p:16), Two Pair Lv2(40x3,p:4), Flush Lv2(50x6,p:1), High Card Lv2(15x2,p:0), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (139 x 22 = 3,058)
HUD: selecting_hand | A4 | $26 | H:3 D:3 | 3,058/7,500 | Boss:The Mouth | Jokers:Burnt Joker,Shoot the Moon,Hanging Chad,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `61776` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `2e2d3e2dda736af74aa123432df1dbe4ee696b5bae2a0855b4982483d7ae15ce`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `3,476` |
| 4 | The Wheel | - | - | `6,156` |
| 5 | The Arm | Card Sharp, Blueprint, Trading Card, Mail-In Rebate | - | `61,776` |
| 6 | The House | Mime, Bloodstone | - | `36,288` |
| 7 | - | Hanging Chad | - | `4,320` |

### Peak-Hand Turn Snapshot (Turn `108`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `156.0 x 396.0 = 61776`
- **Jokers:** `Trading Card, Spare Trousers, Supernova, Blueprint, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 14,077/16,500 | BestHand: 57,456
ACTIVE BLIND: Big Blind (16,500)
JOKERS (5/5):
  [0] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
  [1] Spare Trousers [Foil] (now:+26M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AS | [1] AC | [2] AD | [3] 8C | [4] 7H | [5] 5C | [6] 2H | [7] 2D
DECK (34/52 left): S:5 H:10 C:9 D:10 | Ranks: A:1 K:3 Q:2 J:4 10:4 9:4 8:2 7:1 6:3 5:2 4:3 3:3 2:2
DECK MODS: Enh:Bonus:1 | Special:[Bonus J:1]
HAND LEVELS: Flush Lv5(95x12,p:5), Two Pair Lv4(80x5,p:10), High Card Lv3(25x3,p:0), Straight Lv2(60x7,p:2), Three of a Kind Lv2(50x5,p:2), Full House Lv1(40x4,p:3) | MostPlayed:Two Pair
LAST PLAY: Flush (171 x 43 = 7,353)
HUD: selecting_hand | A5 | $25 | H:2 D:4 | 14,077/16,500 | Boss:The Arm | Jokers:Trading Card,Spare Trousers,Supernova,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `41600` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `52990e7a311cfede62fdc57eeb7a022df1fa9f185a8f0f75dd837a4856b83515`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,828` |
| 3 | The Tooth | Half Joker | - | `9,240` |
| 4 | The Water | Onyx Agate, Reserved Parking | - | `9,187` |
| 5 | The Pillar | - | - | `9,067` |
| 6 | The Fish | Sock and Buskin, Blueprint | - | `26,089` |
| 7 | The Serpent | - | - | `29,638` |
| 8 | Cerulean Bell | Mail-In Rebate, Mime | - | `41,600` |
| 9 | - | - | - | `41,200` |

### Peak-Hand Turn Snapshot (Turn `176`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `65.0 x 640.0 = 41600`
- **Jokers:** `Abstract Joker, Half Joker, Sock and Buskin, Blueprint, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/75,000 | BestHand: 36,562
ACTIVE BLIND: Big Blind (75,000)
JOKERS (5/5):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Hologram (now:x4M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Jupiter:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] AS | [1] QD | [2] 10S | [3] 8H | [4] 6S | [5] 6D | [6] 4D | [7] 2D
DECK (55/63 left): S:15 H:11 C:16 D:13 | Ranks: A:6 K:6 Q:3 J:4 10:4 9:5 8:5 7:4 6:3 5:4 4:3 3:4 2:4
DECK MODS: Enh:Bonus:3,Lucky:2,Glass:1 | Ed:Foil:1 | Special:[Lucky A:1,Bonus 8:1,Bonus 4:1,Lucky K:1]
HAND LEVELS: High Card Lv5(45x5,p:25), Two Pair Lv3(60x4,p:7), Flush Lv3(65x8,p:2), Pair Lv2(25x3,p:6), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:2), Full House Lv1(40x4,p:1), Straight Flush Lv1(100x8,p:1) | MostPlayed:High Card
LAST PLAY: High Card (65 x 562.5 = 36,562)
HUD: selecting_hand | A8 | $8 | H:4 D:4 | 0/75,000 | Boss:Cerulean Bell | Jokers:Abstract Joker,Half Joker,Sock and Buskin,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `37050` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `ac8c7b392fc4b5f5617888836c9d53abf9fb186e0e1aef1bc9bbde6e03667915`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Constellation | - | `1,128` |
| 2 | The Mouth | - | - | `927` |
| 3 | The Mark | - | - | `1,870` |
| 4 | The Goad | Raised Fist, Golden Joker, Abstract Joker | - | `6,593` |
| 5 | The Hook | Photograph | - | `12,240` |
| 6 | The Arm | Reserved Parking, Acrobat, Hack, Seltzer | - | `37,050` |
| 7 | - | Dusk | - | `18,954` |

### Peak-Hand Turn Snapshot (Turn `174`, Ante `6`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Pair` -> `125.0 x 296.40000000000015 = 37050`
- **Jokers:** `Hack, Seltzer, Photograph, Acrobat, Constellation`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 20,173/40,000 | BestHand: 18,194
ACTIVE BLIND: The Arm (40,000): Decreases level of played poker hand
JOKERS (5/5):
  [0] Hack - Retrigger each played 2, 3, 4, or 5 [sell:$3]
  [1] Seltzer (now:3 hands left) - Retrigger all played cards for the next 10 hands [sell:$3]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
  [4] Constellation (now:x2.6M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] KH | [1] KC | [2] JC | [3] 5S | [4] 4C | [5] 4D | [6] 3C | [7] 2S
DECK (14/52 left): S:2 H:3 C:3 D:6 | Ranks: A:1 K:2 J:1 10:1 8:1 7:1 6:4 5:1 3:1 2:1
HAND LEVELS: Pair Lv7(100x8,p:35), Straight Lv3(90x10,p:4), Four of a Kind Lv3(120x13,p:2), High Card Lv3(25x3,p:1), Full House Lv2(65x6,p:6), Two Pair Lv2(40x3,p:4), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (140 x 46.8 = 6,552)
HUD: selecting_hand | A6 | $8 | H:1 D:0 | 20,173/40,000 | Boss:The Arm | Jokers:Hack,Seltzer,Photograph,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


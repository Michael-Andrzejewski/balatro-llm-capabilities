# Overseer-AI Compliance & High-Score Dossier: `compiled_rulebot_v1_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.878240e+4` (log10: `4.274`)
- **Geometric Mean Best Hand:** `7.447738e+3` (mean log10: `3.872`)
- **Max Best Hand:** `93378` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `4.50` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 8 | Yes | `93,378` | Yes | **PASS** | `c35d321cd238` |
| 2 | `BHS70001` | 1 | 6 | No | `84,456` | Yes | **PASS** | `15f6f549a59d` |
| 3 | `BHS70004` | 1 | 7 | No | `60,682` | Yes | **PASS** | `ac4d7c8f5a16` |
| 4 | `BHS70019` | 1 | 5 | No | `28,080` | Yes | **PASS** | `43c715b063c3` |
| 5 | `BHS70011` | 1 | 4 | No | `24,320` | Yes | **PASS** | `9f7800b81458` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `93378` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `c35d321cd2381599c1d7544eecb3870d6601543de4ae8fd91a95f46ea022b164`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | - | `4,620` |
| 3 | The Hook | Brainstorm | - | `5,733` |
| 4 | The Goad | Cloud 9, Photograph | - | `7,780` |
| 5 | The Eye | Baseball Card | - | `14,784` |
| 6 | The Window | Blackboard, Card Sharp | - | `45,738` |
| 7 | The Ox | Green Joker | - | `85,698` |
| 8 | Amber Acorn | Faceless Joker | - | `93,378` |

### Peak-Hand Turn Snapshot (Turn `224`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `95.0 x 982.9350000000011 = 93378`
- **Jokers:** `Constellation, Faceless Joker, Green Joker, Blackboard, Card Sharp, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 64,358/75,000 | BestHand: 85,698
ACTIVE BLIND: Big Blind (75,000)
JOKERS (6/6):
  [0] Constellation (now:x2.7M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [1] Faceless Joker [Neg] - Earn $5 if 3+ face cards are discarded at once [sell:$4]
  [2] Green Joker (now:+3M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [5] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KS | [1] KC | [2] JS(Steel) | [3] 9C | [4] 7S | [5] 5S | [6] 4S | [7] 4C
DECK (18/52 left): S:3 H:5 C:7 D:3 | Ranks: A:3 J:1 10:2 9:1 8:3 6:2 5:1 4:1 3:3 2:1
DECK MODS: Enh:Bonus:1 | Special:[Bonus A:1]
HAND LEVELS: High Card Lv9(85x9,p:24), Flush Lv7(125x16,p:5), Full House Lv4(115x10,p:4), Two Pair Lv3(60x4,p:5), Three of a Kind Lv3(70x7,p:1), Four of a Kind Lv3(120x13,p:0), Pair Lv2(25x3,p:2), Five of a Kind Lv2(155x15,p:0) | MostPlayed:High Card
LAST PLAY: High Card (96 x 418.0 = 40,124)
HUD: selecting_hand | A8 | $26 | H:1 D:0 | 64,358/75,000 | Boss:Amber Acorn | Jokers:Constellation,Faceless Joker,Green Joker,Blackboard,Card Sharp,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `84456` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `15f6f549a59d74ec47a4107233911790764c0ff7db871465254b486700c765e1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | Hiker | Reroll Surplus | `6,552` |
| 5 | The Arm | Card Sharp, Blueprint | - | `84,456` |
| 6 | The House | Mime, Ramen, Steel Joker, Bloodstone | - | `36,120` |

### Peak-Hand Turn Snapshot (Turn `126`, Ante `5`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Two Pair` -> `184.0 x 459.0 = 84456`
- **Jokers:** `Mail-In Rebate, Spare Trousers, Supernova, Blueprint, Card Sharp`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $28 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 9,108/22,000 | BestHand: 10,736
ACTIVE BLIND: The Arm (22,000): Decreases level of played poker hand
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Mail-In Rebate (target:5) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Spare Trousers [Foil] (now:+28M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AC(Steel) | [1] AD | [2] 7S(+5c) | [3] 7C(+5c) | [4] 6S | [5] 5S | [6] 5D | [7] 3H
DECK (32/52 left): S:5 H:11 C:8 D:8 | Ranks: A:2 K:4 Q:2 J:2 10:3 9:3 8:3 7:2 6:3 5:2 4:2 3:1 2:3
DECK MODS: Enh:Bonus:1 | Special:[Bonus J:1]
HAND LEVELS: Two Pair Lv6(120x7,p:11), Flush Lv4(80x10,p:5), High Card Lv3(25x3,p:0), Full House Lv2(65x6,p:3), Straight Lv2(60x7,p:2), Four of a Kind Lv2(90x10,p:0), Pair Lv2(25x3,p:0), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (184 x 49.5 = 9,108)
HUD: selecting_hand | A5 | $28 | H:3 D:2 | 9,108/22,000 | Boss:The Arm | Jokers:Mail-In Rebate,Spare Trousers,Supernova,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `60682` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `ac4d7c8f5a16fcb591e5c90704685a8cc67b250633264e294347b4d439639a47`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar, Shoot the Moon | - | `240` |
| 2 | The Goad | Reserved Parking, Scary Face | - | `3,611` |
| 3 | The Psychic | Business Card | - | `7,830` |
| 4 | The Club | Campfire, Blackboard, Hanging Chad | - | `13,158` |
| 5 | The Wall | - | Reroll Surplus | `20,196` |
| 6 | The Ox | Photograph | - | `60,682` |
| 7 | The Mark | - | - | `51,277` |

### Peak-Hand Turn Snapshot (Turn `145`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `145.0 x 418.5 = 60682`
- **Jokers:** `Scary Face, Shoot the Moon, Hanging Chad, Photograph, Blackboard`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 24,142/30,000 | BestHand: 24,142
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Venus: none
HAND (8): [0] AC | [1] QS | [2] JH(Mult) | [3] 9S | [4] 8C | [5] 7C | [6] 5S | [7] 3H
DECK (42/54 left): S:10 H:9 C:10 D:13 | Ranks: A:2 K:4 Q:4 J:4 10:3 9:3 8:2 7:3 6:3 5:3 4:3 3:3 2:5
DECK MODS: Enh:Bonus:1,Steel:1 | Seals:RedSeal:1 | Special:[RedSeal K:1,Bonus K:1,Steel Q:1]
HAND LEVELS: High Card Lv3(25x3,p:20), Two Pair Lv3(60x4,p:10), Pair Lv3(40x4,p:3), Flush Lv3(65x8,p:1), Full House Lv2(65x6,p:3), Three of a Kind Lv2(50x5,p:2), Straight Lv1(30x4,p:2) | MostPlayed:High Card
LAST PLAY: High Card (145 x 166.5 = 24,142)
HUD: selecting_hand | A6 | $2 | H:3 D:4 | 24,142/30,000 | Boss:The Ox | Jokers:Scary Face,Shoot the Moon,Hanging Chad,Photograph,Blackboard
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `28080` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `43c715b063c31a948726edadc000ae7b6822a61bb9105b1c271fe28ecd4d3e62`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `360` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Ride the Bus, Hanging Chad | - | `2,430` |
| 3 | The Water | - | - | `7,998` |
| 4 | The Mouth | Sock and Buskin | Grabber | `20,480` |
| 5 | The Wall | - | Paint Brush | `28,080` |

### Peak-Hand Turn Snapshot (Turn `121`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `144.0 x 195.0 = 28080`
- **Jokers:** `Burnt Joker, Ride the Bus, Hanging Chad, Sock and Buskin, Card Sharp`
- **Vouchers:** `Grabber, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 4 Discards: 0 HandSize: 9 | Score: 1,280/16,500 | BestHand: 20,480
ACTIVE BLIND: Big Blind (16,500)
VOUCHERS (2): Grabber (Permanently gain +1 hand per round), Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Ride the Bus - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (9): [0] AH(Glass) | [1] AD | [2] 8D | [3] 5S | [4] 4S | [5] 3H | [6] 3C | [7] 3D | [8] 2C
DECK (12/45 left): S:3 H:3 C:3 D:3 | Ranks: K:1 Q:1 J:3 9:1 7:2 6:1 4:1 3:1 2:1
DECK MODS: Enh:Bonus:1 | Special:[Bonus J:1]
HAND LEVELS: Pair Lv7(100x8,p:10), High Card Lv4(35x4,p:5), Flush Lv4(80x10,p:1), Two Pair Lv3(60x4,p:6), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (160 x 8 = 1,280)
HUD: selecting_hand | A5 | $26 | H:4 D:0 | 1,280/16,500 | Boss:The Wall | Jokers:Burnt Joker,Ride the Bus,Hanging Chad,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70011` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `24320` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `9f7800b8145806e4d0cb0a11545f1c22eb45acfc8ec40cffa61c899e7a81a6a3`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Drunkard | - | `480` |
| 2 | The Head | Droll Joker, Gift Card | Overstock | `1,488` |
| 3 | The Wheel | Photograph, Splash, Bootstraps, Sock and Buskin, Mime | - | `24,320` |
| 4 | - | Hack | Reroll Surplus | `4,972` |

### Peak-Hand Turn Snapshot (Turn `108`, Ante `3`)
- **Blind:** `The Wheel` (`bl_wheel`) | **Score Breakdown:** `Full House` -> `190.0 x 128.0 = 24320`
- **Jokers:** `Droll Joker, Bootstraps, Sock and Buskin, Mime, Photograph`
- **Vouchers:** `Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/4,000 | BestHand: 1,936
ACTIVE BLIND: The Wheel (4,000): 1 in 7 cards get drawn face down
VOUCHERS (1): Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Droll Joker - +10 Mult if played hand contains a Flush [sell:$6]
  [1] Bootstraps - +2 Mult for every $5 you have [sell:$4]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [3] Mime - Retrigger all card held in hand abilities [sell:$2]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$4]
CONSUMABLES (1/2) | LastTarot/Planet: Earth:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$5]
HAND (8): [0] KH(Glass) | [1] KC | [2] QH | [3] QC | [4] QD | [5] JH | [6] ?? | [7] 4S
DECK (42/52 left): S:11 H:10 C:11 D:10 | Ranks: A:4 K:2 Q:1 J:2 10:3 9:4 8:4 7:3 6:4 5:4 4:3 3:4 2:4
DECK MODS: Enh:Gold:1 | Special:[Gold A:1]
HAND LEVELS: Full House Lv3(90x8,p:5), Flush Lv2(50x6,p:9), High Card Lv2(15x2,p:2), Two Pair Lv1(20x2,p:4), Pair Lv1(10x2,p:2) | MostPlayed:Flush
LAST PLAY: Full House (107 x 8 = 856)
HUD: selecting_hand | A3 | $3 | H:4 D:3 | 0/4,000 | Boss:The Wheel | Jokers:Droll Joker,Bootstraps,Sock and Buskin,Mime,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```


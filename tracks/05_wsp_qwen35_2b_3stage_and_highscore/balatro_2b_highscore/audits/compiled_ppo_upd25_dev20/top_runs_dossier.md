# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd25_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.214637e+5` (log10: `5.084`)
- **Geometric Mean Best Hand:** `1.106923e+4` (mean log10: `4.044`)
- **Max Best Hand:** `2000930` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `4.95` | **Max Ante:** `11`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 11 | Yes | `2,000,930` | Yes | **PASS** | `bf570fa3e5fc` |
| 2 | `BHS70019` | 1 | 7 | No | `184,110` | Yes | **PASS** | `60ece1f2700c` |
| 3 | `BHS70017` | 1 | 6 | No | `52,920` | Yes | **PASS** | `cbde1cd829a7` |
| 4 | `BHS70016` | 1 | 7 | No | `40,749` | Yes | **PASS** | `f4d84ce63c1a` |
| 5 | `BHS70014` | 1 | 7 | No | `40,219` | Yes | **PASS** | `772e5a3c10b1` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2000930` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `bf570fa3e5fc29dd8f5992d2b0e883c3a802902f9054a7d6ccc437cc0f63dc96`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | Grabber | `4,620` |
| 3 | The Hook | Brainstorm | - | `7,737` |
| 4 | The Goad | Cloud 9, Droll Joker | - | `6,360` |
| 5 | The Eye | Hanging Chad | - | `14,092` |
| 6 | The Window | Blackboard, Card Sharp | - | `36,855` |
| 7 | The Ox | Green Joker, Photograph | - | `181,440` |
| 8 | Amber Acorn | Faceless Joker, Card Sharp, Hanging Chad, Faceless Joker, Brainstorm, Photograph, Constellation | - | `221,184` |
| 9 | The Club | - | Director's Cut | `871,200` |
| 10 | The Manacle | - | - | `924,800` |
| 11 | - | - | - | `2,000,930` |

### Peak-Hand Turn Snapshot (Turn `317`, Ante `11`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `145.0 x 13799.520000000017 = 2000930`
- **Jokers:** `Constellation, Hanging Chad, Photograph, Card Sharp, Brainstorm`
- **Vouchers:** `Director's Cut, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 11 R30 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 3,239,600/7,200,000 | BestHand: 1,524,518
ACTIVE BLIND: Small Blind (7,200,000)
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Constellation (now:x3.7M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Mars:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (8): [0] AC(Gold) | [1] QD(Lucky) | [2] 9C | [3] 7S | [4] 4H | [5] 3C | [6] 2C | [7] 2D
DECK (10/52 left): S:3 H:3 C:1 D:3 | Ranks: A:1 K:1 Q:1 J:1 10:1 9:2 8:1 3:2
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal K:1]
HAND LEVELS: High Card Lv12(115x12,p:39), Flush Lv6(110x14,p:4), Four of a Kind Lv6(210x22,p:0), Two Pair Lv5(100x6,p:8), Full House Lv5(140x12,p:3), Three of a Kind Lv3(70x7,p:2), Pair Lv3(40x4,p:1), Straight Flush Lv3(180x16,p:0) | MostPlayed:High Card
LAST PLAY: High Card (145 x 3,942.7 = 571,694)
HUD: selecting_hand | A11 | $10 | H:1 D:0 | 3,239,600/7,200,000 | Boss:The Wheel | Jokers:Constellation,Hanging Chad,Photograph,Card Sharp,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184110` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `60ece1f2700cd3581fd553d3a32341b9cc2e16931a9c269c6de5d0616a2447e6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `260` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `4,332` |
| 3 | The Water | - | - | `8,640` |
| 4 | The Mouth | Sock and Buskin | Grabber | `13,110` |
| 5 | The Wall | - | Paint Brush | `184,110` |
| 6 | The Head | - | - | `58,900` |
| 7 | The Club | Mime | - | `53,568` |

### Peak-Hand Turn Snapshot (Turn `139`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `190.0 x 969.0 = 184110`
- **Jokers:** `Burnt Joker, Shoot the Moon, Hanging Chad, Sock and Buskin, Card Sharp`
- **Vouchers:** `Grabber, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 43,848/44,000 | BestHand: 58,900
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
VOUCHERS (2): Grabber (Permanently gain +1 hand per round), Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Mars:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (9): [0] QH(Glass,Holo) | [1] QD | [2] QD | [3] 9D | [4] 7D | [5] 5S | [6] 5C | [7] 4S | [8] 3D
DECK (4/45 left): S:0 H:1 C:1 D:2 | Ranks: A:1 K:1 9:1 7:1
HAND LEVELS: Pair Lv9(130x10,p:21), High Card Lv7(65x7,p:5), Two Pair Lv3(60x4,p:4), Flush Lv3(65x8,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (170 x 108 = 18,360)
HUD: selecting_hand | A5 | $3 | H:2 D:0 | 43,848/44,000 | Boss:The Wall | Jokers:Burnt Joker,Shoot the Moon,Hanging Chad,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `52920` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `cbde1cd829a7e4481709246281d69a13ce2fb027882036f29d8b83ede2594810`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | The Tribe, Supernova | - | `630` |
| 2 | The Psychic | Hanging Chad, Spare Trousers | - | `950` |
| 3 | The Head | Mystic Summit | - | `1,615` |
| 4 | The Window | - | - | `10,736` |
| 5 | The Arm | Brainstorm, Lucky Cat | - | `31,605` |
| 6 | The Mark | Blackboard | - | `52,920` |

### Peak-Hand Turn Snapshot (Turn `172`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `140.0 x 378.0 = 52920`
- **Jokers:** `Blackboard, Spare Trousers, Hanging Chad, Lucky Cat, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $13 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 12,600/30,000 | BestHand: 31,605
ACTIVE BLIND: Big Blind (30,000)
JOKERS (5/5):
  [0] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [1] Spare Trousers - Gains +2 Mult if played hand contains a Two Pair [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Lucky Cat (now:x1.25M) - Gains X0.25 Mult each time a Lucky card triggers [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: The Hermit:
  [0] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] KH(Lucky) | [1] KC | [2] 8S | [3] 8H | [4] 8C | [5] 7C | [6] 4S | [7] 4C
DECK (38/51 left): S:10 H:11 C:9 D:8 | Ranks: A:3 K:1 Q:4 J:4 10:3 9:4 7:3 6:4 5:3 4:1 3:4 2:4
DECK MODS: Seals:PurpleSeal:1 | Special:[PurpleSeal A:1]
HAND LEVELS: Pair Lv7(100x8,p:30), Flush Lv3(65x8,p:4), High Card Lv3(25x3,p:1), Four of a Kind Lv2(90x10,p:0), Two Pair Lv2(40x3,p:0), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (140 x 90 = 12,600)
HUD: selecting_hand | A6 | $13 | H:3 D:4 | 12,600/30,000 | Boss:The Mark | Jokers:Blackboard,Spare Trousers,Hanging Chad,Lucky Cat,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `40749` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `f4d84ce63c1aa11f26c9b30a2aa3de09b955eff2f8be005cf2091f44dac9ae41`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Constellation | - | `307` |
| 2 | The Mouth | Sly Joker | - | `616` |
| 3 | The Mark | - | - | `2,400` |
| 4 | The Goad | Raised Fist, Golden Joker, Delayed Gratification | - | `5,740` |
| 5 | The Hook | Even Steven, Ancient Joker, Blueprint, Photograph | - | `17,424` |
| 6 | The Arm | Acrobat | Paint Brush | `32,944` |
| 7 | The Wheel | Dusk | - | `40,749` |

### Peak-Hand Turn Snapshot (Turn `172`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `119.0 x 342.4300000000003 = 40749`
- **Jokers:** `Sly Joker, Photograph, Ancient Joker, Acrobat, Blueprint, Constellation`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/35,000 | BestHand: 32,944
ACTIVE BLIND: Small Blind (35,000)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (6/6):
  [0] Sly Joker [Neg] - +50 Chips if played hand contains a Pair [sell:$4]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Ancient Joker [Foil] (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [3] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
  [4] Blueprint - Copies ability of Joker to the right [sell:$5]
  [5] Constellation (now:x2.2M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] QH(Glass) | [1] QC | [2] QD | [3] 10C | [4] 6C | [5] 5C | [6] 4D | [7] 3C
DECK (43/51 left): S:13 H:11 C:8 D:11 | Ranks: A:4 K:3 Q:1 J:4 10:3 9:4 8:4 7:4 6:3 5:3 4:3 3:3 2:4
DECK MODS: Enh:Glass:1,Gold:1 | Seals:RedSeal:1 | Special:[RedSeal A:1,Glass A:1,Gold K:1]
HAND LEVELS: Pair Lv5(70x6,p:37), Four of a Kind Lv3(120x13,p:1), Two Pair Lv2(40x3,p:4), Straight Lv2(60x7,p:3), High Card Lv2(15x2,p:0), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (180 x 77.4 = 13,939)
HUD: selecting_hand | A7 | $0 | H:4 D:4 | 0/35,000 | Boss:The Wheel | Jokers:Sly Joker,Photograph,Ancient Joker,Acrobat,Blueprint,Constellation
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,3,4,5,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `40219` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `772e5a3c10b1eac753476354c31c41c2c07b4d79e3dbb33760a645b5b05b200f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Business Card | - | `420` |
| 2 | The Needle | - | - | `1,817` |
| 3 | The Window | Odd Todd, Bull | Seed Money | `3,914` |
| 4 | The Goad | Arrowhead | - | `4,237` |
| 5 | The Pillar | Card Sharp, Constellation | - | `14,910` |
| 6 | The Head | The Duo, Acrobat | - | `40,219` |
| 7 | - | - | Paint Brush | `21,384` |

### Peak-Hand Turn Snapshot (Turn `185`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `84.0 x 478.8000000000001 = 40219`
- **Jokers:** `Swashbuckler, The Duo, Acrobat, Card Sharp, Constellation`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $54 (cap:$50) | Hands: 1 Discards: 0 HandSize: 8 | Score: 19,202/30,000 | BestHand: 18,698
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Swashbuckler (now:+13M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [2] Acrobat - X3 Mult on final hand of round [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Constellation (now:x1.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] KH(Steel) | [1] 10D | [2] 8H | [3] 8C | [4] 6S | [5] 4H | [6] 4D | [7] 3C
DECK (10/46 left): S:4 H:1 C:3 D:2 | Ranks: A:1 J:1 10:1 9:3 8:1 6:1 5:1 4:1
HAND LEVELS: Two Pair Lv3(60x4,p:18), Flush Lv3(65x8,p:7), Full House Lv3(90x8,p:5), Straight Lv3(90x10,p:5), High Card Lv3(25x3,p:4), Pair Lv2(25x3,p:3), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Two Pair
LAST PLAY: Two Pair (84 x 159.6 = 13,406)
HUD: selecting_hand | A6 | $54 | H:1 D:0 | 19,202/30,000 | Boss:The Head | Jokers:Swashbuckler,The Duo,Acrobat,Card Sharp,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```


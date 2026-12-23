# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd20_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.417375e+4` (log10: `4.534`)
- **Geometric Mean Best Hand:** `9.940700e+3` (mean log10: `3.997`)
- **Max Best Hand:** `218484` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `15.0%` (3/20) | **Mean Ante:** `4.90` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 8 | Yes | `218,484` | Yes | **PASS** | `c2df4c237efa` |
| 2 | `BHS70019` | 1 | 7 | No | `184,110` | Yes | **PASS** | `4f3368b15c77` |
| 3 | `BHS70001` | 1 | 8 | Yes | `99,072` | Yes | **PASS** | `3ec1585ba78e` |
| 4 | `BHS70016` | 1 | 8 | Yes | `62,346` | Yes | **PASS** | `0815a82cdb85` |
| 5 | `BHS70008` | 1 | 7 | No | `23,942` | Yes | **PASS** | `4185d97a9cea` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `218484` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `c2df4c237efac56e94ed8e4d40b721fef0aeb7867dd5d82657c63b0d76e74fee`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | - | `4,620` |
| 3 | The Hook | Brainstorm, Photograph, Acrobat | - | `7,424` |
| 4 | The Goad | - | - | `11,172` |
| 5 | The Eye | - | - | `45,999` |
| 6 | The Window | Blackboard, Card Sharp | - | `50,544` |
| 7 | The Ox | Green Joker, Photograph | - | `154,828` |
| 8 | Amber Acorn | Faceless Joker | - | `218,484` |

### Peak-Hand Turn Snapshot (Turn `229`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `105.0 x 2080.8000000000025 = 218484`
- **Jokers:** `Constellation, Faceless Joker, Photograph, Blackboard, Card Sharp, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $27 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 24,276/75,000 | BestHand: 154,828
ACTIVE BLIND: Big Blind (75,000)
JOKERS (6/6):
  [0] Constellation (now:x3.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [1] Faceless Joker [Neg] - Earn $5 if 3+ face cards are discarded at once [sell:$4]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [5] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Pluto:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (8): [0] KH | [1] QS | [2] QD(Steel) | [3] 9C | [4] 7C | [5] 7D | [6] 4D | [7] 2H
DECK (29/52 left): S:7 H:7 C:11 D:4 | Ranks: A:4 K:2 Q:2 J:2 10:2 9:1 8:4 7:1 6:2 5:2 4:3 3:3 2:1
DECK MODS: Enh:Gold:1 | Special:[Gold A:1]
HAND LEVELS: High Card Lv10(95x10,p:28), Flush Lv6(110x14,p:5), Two Pair Lv5(100x6,p:10), Full House Lv5(140x12,p:3), Straight Lv4(120x13,p:1), Three of a Kind Lv4(90x9,p:1), Pair Lv3(40x4,p:2), Four of a Kind Lv3(120x13,p:0) | MostPlayed:High Card
LAST PLAY: High Card (105 x 231.2 = 24,276)
HUD: selecting_hand | A8 | $27 | H:3 D:0 | 24,276/75,000 | Boss:Amber Acorn | Jokers:Constellation,Faceless Joker,Photograph,Blackboard,Card Sharp,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184110` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `4f3368b15c7760852238a01dbfd6733ca19a4efed7212d0cfc875d25f7bf2d4c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `260` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `4,332` |
| 3 | The Water | - | - | `3,993` |
| 4 | The Mouth | Sock and Buskin | Grabber | `13,110` |
| 5 | The Wall | - | Paint Brush | `184,110` |
| 6 | The Head | - | - | `58,900` |
| 7 | The Club | Mime | - | `53,568` |

### Peak-Hand Turn Snapshot (Turn `140`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `190.0 x 969.0 = 184110`
- **Jokers:** `Burnt Joker, Shoot the Moon, Hanging Chad, Sock and Buskin, Card Sharp`
- **Vouchers:** `Grabber, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 43,848/44,000 | BestHand: 58,900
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
HUD: selecting_hand | A5 | $1 | H:2 D:0 | 43,848/44,000 | Boss:The Wall | Jokers:Burnt Joker,Shoot the Moon,Hanging Chad,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `99072` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `3ec1585ba78e26c3de565b8023d5c330a231f535e414ae66b5a3968c62e1c22b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | Hit the Road | - | `5,082` |
| 5 | The Arm | Card Sharp, Blueprint | - | `57,600` |
| 6 | The House | Mime | - | `99,072` |
| 7 | The Psychic | Hanging Chad | - | `66,240` |
| 8 | Crimson Heart | - | - | `64,584` |

### Peak-Hand Turn Snapshot (Turn `135`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `172.0 x 576.0 = 99072`
- **Jokers:** `Spare Trousers, Supernova, Mime, Blueprint, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 3 Discards: 1 HandSize: 8 | Score: 12,060/30,000 | BestHand: 82,080
ACTIVE BLIND: Big Blind (30,000)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+38M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Mime - Retrigger all card held in hand abilities [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] JC | [1] 8H | [2] 8C | [3] 7C | [4] 5S | [5] 3H | [6] 3C | [7] 3D
DECK (28/51 left): S:8 H:6 C:6 D:8 | Ranks: A:1 K:4 Q:3 J:3 10:2 9:3 8:1 7:1 6:3 5:2 4:1 3:1 2:3
DECK MODS: Enh:Bonus:2 | Special:[Bonus J:2]
HAND LEVELS: Two Pair Lv5(100x6,p:17), Flush Lv4(80x10,p:3), Pair Lv4(55x5,p:2), Four of a Kind Lv3(120x13,p:0), Straight Lv2(60x7,p:2), High Card Lv2(15x2,p:0), Three of a Kind Lv1(30x3,p:3), Full House Lv1(40x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (180 x 67 = 12,060)
HUD: selecting_hand | A6 | $25 | H:3 D:1 | 12,060/30,000 | Boss:The House | Jokers:Spare Trousers,Supernova,Mime,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `62346` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `0815a82cdb85e2e2b1d52b0c2a24958ef3391296c692f39754c29cb92e4759a7`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Constellation | - | `307` |
| 2 | The Mouth | Sly Joker | - | `616` |
| 3 | The Mark | - | - | `2,400` |
| 4 | The Goad | Raised Fist, Golden Joker, Delayed Gratification | - | `5,740` |
| 5 | The Hook | Even Steven, Ancient Joker, Blueprint, Photograph | - | `17,424` |
| 6 | The Arm | Reserved Parking, Acrobat | - | `29,017` |
| 7 | The Wheel | - | - | `42,362` |
| 8 | Amber Acorn | - | - | `62,346` |

### Peak-Hand Turn Snapshot (Turn `215`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `164.0 x 380.1600000000004 = 62346`
- **Jokers:** `Photograph, Ancient Joker, Acrobat, Blueprint, Constellation`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 1 Discards: 3 HandSize: 7 | Score: 43,081/50,000 | BestHand: 42,362
ACTIVE BLIND: Small Blind (50,000)
JOKERS (5/5):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] Ancient Joker [Foil] (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [2] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Constellation (now:x2.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (7): [0] AD | [1] QH(Steel) | [2] 9C | [3] 7S | [4] 7H | [5] 5C | [6] 3H
DECK (24/51 left): S:8 H:3 C:6 D:7 | Ranks: A:1 K:3 Q:2 J:2 10:1 9:2 8:2 7:1 6:2 5:2 4:1 3:2 2:3
DECK MODS: Enh:Gold:1,Glass:1 | Seals:RedSeal:1 | Special:[RedSeal A:1,Gold K:1,Glass J:1]
HAND LEVELS: Pair Lv7(100x8,p:45), Four of a Kind Lv3(120x13,p:1), Straight Lv2(60x7,p:5), Two Pair Lv2(40x3,p:3), High Card Lv2(15x2,p:1), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: High Card (75 x 83.5 = 6,264)
HUD: selecting_hand | A8 | $8 | H:1 D:3 | 43,081/50,000 | Boss:Amber Acorn | Jokers:Photograph,Ancient Joker,Acrobat,Blueprint,Constellation
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `23942` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `4185d97a9cea0880907710bf09eabea4347758dcfe30c2205856b642449c55de`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,828` |
| 3 | The Tooth | Half Joker | - | `9,240` |
| 4 | The Water | Onyx Agate, Reserved Parking | - | `9,187` |
| 5 | The Pillar | - | - | `11,700` |
| 6 | The Fish | - | - | `16,302` |
| 7 | The Serpent | Mail-In Rebate, Ancient Joker | - | `23,942` |

### Peak-Hand Turn Snapshot (Turn `163`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `139.0 x 172.25 = 23942`
- **Jokers:** `Odd Todd, Reserved Parking, Abstract Joker, Half Joker, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/52,500 | BestHand: 17,342
ACTIVE BLIND: Big Blind (52,500)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Reserved Parking - Each face card held in hand has 1 in 2 chance to give $1 [sell:$3]
  [2] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [3] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [4] Hologram (now:x3.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Earth:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] AS(Mult) | [1] AD(Glass) | [2] KC | [3] KD | [4] 10S | [5] 10C | [6] 7H | [7] 4C
DECK (53/61 left): S:14 H:13 C:12 D:14 | Ranks: A:3 K:4 Q:4 J:4 10:3 9:5 8:5 7:4 6:4 5:4 4:3 3:4 2:6
DECK MODS: Enh:Lucky:1 | Ed:Foil:1 | Special:[Lucky K:1,Foil 8:1]
HAND LEVELS: High Card Lv6(55x6,p:15), Pair Lv4(55x5,p:9), Two Pair Lv4(80x5,p:4), Flush Lv4(80x10,p:2), Full House Lv2(65x6,p:1), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:3), Straight Flush Lv1(100x8,p:2) | MostPlayed:High Card
LAST PLAY: Pair (123 x 130 = 15,990) +$2
HUD: selecting_hand | A7 | $8 | H:4 D:4 | 0/52,500 | Boss:The Serpent | Jokers:Odd Todd,Reserved Parking,Abstract Joker,Half Joker,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```


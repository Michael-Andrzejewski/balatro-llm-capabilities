# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd30_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.333395e+4` (log10: `4.368`)
- **Geometric Mean Best Hand:** `7.835875e+3` (mean log10: `3.894`)
- **Max Best Hand:** `184110` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `4.60` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70019` | 1 | 7 | No | `184,110` | Yes | **PASS** | `ba93f514fbc9` |
| 2 | `BHS70006` | 1 | 8 | Yes | `135,626` | Yes | **PASS** | `18d4a3b17d6b` |
| 3 | `BHS70001` | 1 | 7 | No | `30,975` | Yes | **PASS** | `96056592529d` |
| 4 | `BHS70004` | 1 | 5 | No | `19,686` | Yes | **PASS** | `e76c62fd49ff` |
| 5 | `BHS70008` | 1 | 6 | No | `13,230` | Yes | **PASS** | `8cc1d2b341ec` |

## 3.1 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184110` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `ba93f514fbc9988bd718d2bcf5c81a2e15865ec92d72f9006eab7ffa8b845ca5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `308` |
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
HAND LEVELS: Pair Lv9(130x10,p:21), High Card Lv7(65x7,p:5), Two Pair Lv3(60x4,p:4), Flush Lv3(65x8,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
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

## 3.2 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `135626` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `18d4a3b17d6b67243b24aa5acf5174ef404ea4dc16c1cc8aca1ac6c171150f39`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | Grabber | `4,620` |
| 3 | The Hook | Brainstorm, Photograph, Acrobat | - | `7,620` |
| 4 | The Goad | - | - | `7,843` |
| 5 | The Eye | - | - | `19,785` |
| 6 | The Window | Blackboard | Blank | `135,626` |
| 7 | The Ox | - | - | `60,047` |
| 8 | Amber Acorn | Faceless Joker | - | `116,424` |

### Peak-Hand Turn Snapshot (Turn `161`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `156.0 x 869.4000000000003 = 135626`
- **Jokers:** `Blackboard, Photograph, Acrobat, Constellation, Brainstorm`
- **Vouchers:** `Blank, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 5 Discards: 3 HandSize: 8 | Score: 0/30,000 | BestHand: 19,785
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (2): Blank (Does nothing?), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Acrobat - X3 Mult on final hand of round [sell:$3]
  [3] Constellation (now:x2.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AH | [1] KS(Steel) | [2] KH | [3] KC | [4] 10H | [5] 10C | [6] 9H | [7] 6H
DECK (41/51 left): S:11 H:8 C:11 D:11 | Ranks: A:2 K:1 Q:4 J:3 10:2 9:3 8:4 7:4 6:3 5:4 4:4 3:3 2:4
DECK MODS: Enh:Mult:1 | Special:[Mult Q:1]
HAND LEVELS: Flush Lv6(110x14,p:4), High Card Lv5(45x5,p:29), Four of a Kind Lv4(150x16,p:0), Straight Lv4(120x13,p:0), Two Pair Lv3(60x4,p:3), Straight Flush Lv3(180x16,p:0), Full House Lv2(65x6,p:1), Five of a Kind Lv2(155x15,p:0) | MostPlayed:High Card
LAST PLAY: High Card (55 x 98.9 = 5,439)
HUD: selecting_hand | A6 | $4 | H:5 D:3 | 0/30,000 | Boss:The Window | Jokers:Blackboard,Photograph,Acrobat,Constellation,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `30975` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `96056592529d06b1bbec82bcdba23f6671475daf80eb3746789f74d95695fc2c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | Certificate | - | `5,016` |
| 5 | The Arm | Glass Joker, Blueprint, Trading Card | - | `14,628` |
| 6 | The House | Mime | - | `21,939` |
| 7 | The Psychic | Hanging Chad | - | `30,975` |

### Peak-Hand Turn Snapshot (Turn `178`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `210.0 x 147.5 = 30975`
- **Jokers:** `Supernova, Mime, Glass Joker, Blueprint, Spare Trousers`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 25,900/52,500 | BestHand: 25,900
ACTIVE BLIND: Big Blind (52,500)
JOKERS (5/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Mime - Retrigger all card held in hand abilities [sell:$2]
  [2] Glass Joker (now:x1.75M) - Gains X0.75 Mult for every Glass Card destroyed [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Spare Trousers [Foil] (now:+42M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
CONSUMABLES (1/2) | LastTarot/Planet: Justice:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (8): [0] AD | [1] KC | [2] KC(Glass) | [3] 10S | [4] 10D | [5] 8H | [6] 2S | [7] 2C
DECK (41/54 left): S:8 H:13 C:8 D:12 | Ranks: A:2 K:3 Q:3 J:4 10:2 9:2 8:3 7:4 6:3 5:4 4:4 3:5 2:2
DECK MODS: Enh:Bonus:2,Glass:1 | Seals:RedSeal:1,BlueSeal:1 | Special:[Bonus J:2,Glass Q:1,RedSeal J:1,BlueSeal 3:1]
HAND LEVELS: Two Pair Lv6(120x7,p:19), Flush Lv5(95x12,p:4), Pair Lv4(55x5,p:4), Straight Lv2(60x7,p:4), Four of a Kind Lv2(90x10,p:0), High Card Lv1(5x1,p:4), Three of a Kind Lv1(30x3,p:3), Full House Lv1(40x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (200 x 129.5 = 25,900) +$3
HUD: selecting_hand | A7 | $5 | H:3 D:4 | 25,900/52,500 | Boss:The Psychic | Jokers:Supernova,Mime,Glass Joker,Blueprint,Spare Trousers
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `19686` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `e76c62fd49ff56577d5cc850d75b15fe34f062bcc8d4adeb9202dbeaf419f255`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar, Abstract Joker, Shoot the Moon | - | `550` |
| 2 | The Goad | Reserved Parking | - | `1,885` |
| 3 | The Psychic | Business Card | - | `3,510` |
| 4 | The Club | Campfire, Blackboard, Hanging Chad | - | `13,328` |
| 5 | The Wall | - | - | `19,686` |

### Peak-Hand Turn Snapshot (Turn `96`, Ante `5`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `193.0 x 102.0 = 19686`
- **Jokers:** `Scholar, Abstract Joker, Shoot the Moon, Hanging Chad, Blackboard`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 6,230/11,000 | BestHand: 13,328
ACTIVE BLIND: Small Blind (11,000)
JOKERS (5/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Neptune: none
HAND (8): [0] AC(Gold) | [1] KS | [2] KH | [3] QH | [4] JH | [5] 10S | [6] 7S | [7] 2S
DECK (41/54 left): S:8 H:8 C:12 D:13 | Ranks: A:2 K:3 Q:4 J:4 10:1 9:2 8:4 7:3 6:4 5:4 4:3 3:4 2:3
DECK MODS: Enh:Mult:1,Bonus:1,Steel:1 | Seals:RedSeal:1 | Special:[Mult J:1,RedSeal K:1,Bonus K:1,Steel Q:1]
HAND LEVELS: Two Pair Lv6(120x7,p:9), High Card Lv3(25x3,p:5), Straight Lv2(60x7,p:3), Straight Flush Lv2(140x12,p:0), Three of a Kind Lv1(30x3,p:4), Flush Lv1(35x4,p:1), Pair Lv1(10x2,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (178 x 35 = 6,230)
HUD: selecting_hand | A5 | $4 | H:3 D:4 | 6,230/11,000 | Boss:The Wall | Jokers:Scholar,Abstract Joker,Shoot the Moon,Hanging Chad,Blackboard
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `13230` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `8cc1d2b341ec22b0deff0b2a722784d9182db2fc855f3ebc9aa3c3324853b564`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,828` |
| 3 | The Tooth | Half Joker | - | `9,240` |
| 4 | The Water | Raised Fist | - | `11,812` |
| 5 | The Pillar | Golden Ticket | - | `13,230` |
| 6 | The Fish | Sock and Buskin | - | `11,704` |

### Peak-Hand Turn Snapshot (Turn `105`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `108.0 x 122.5 = 13230`
- **Jokers:** `Golden Ticket, Abstract Joker, Half Joker, Raised Fist, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 5,390/16,500 | BestHand: 11,812
ACTIVE BLIND: Big Blind (16,500)
JOKERS (5/5):
  [0] Golden Ticket - Played Gold cards earn $4 when scored [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [3] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [4] Hologram (now:x2.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Pluto:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] AD | [1] KC | [2] QC | [3] 9C | [4] 9D | [5] 7S | [6] 5C | [7] Stone
DECK (47/58 left): S:12 H:13 C:11 D:11 | Ranks: A:3 K:3 Q:3 J:5 10:4 9:2 8:4 7:3 6:5 5:4 4:5 3:3 2:3
DECK MODS: Enh:Lucky:1,Glass:1,Gold:1 | Seals:BlueSeal:1 | Special:[Lucky K:1,BlueSeal Glass J:1,Gold 4:1]
HAND LEVELS: High Card Lv4(35x4,p:4), Two Pair Lv3(60x4,p:6), Pair Lv3(40x4,p:5), Flush Lv2(50x6,p:1), Four of a Kind Lv2(90x10,p:0), Straight Lv2(60x7,p:0), Full House Lv1(40x4,p:1), Straight Flush Lv1(100x8,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (44 x 122.5 = 5,390)
HUD: selecting_hand | A5 | $5 | H:3 D:4 | 5,390/16,500 | Boss:The Pillar | Jokers:Golden Ticket,Abstract Joker,Half Joker,Raised Fist,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,7]}}
</tool_call>
```


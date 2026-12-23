# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd10_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.599135e+4` (log10: `4.556`)
- **Geometric Mean Best Hand:** `9.488154e+3` (mean log10: `3.977`)
- **Max Best Hand:** `318780` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `15.0%` (3/20) | **Mean Ante:** `4.85` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 8 | Yes | `318,780` | Yes | **PASS** | `d212adf53349` |
| 2 | `BHS70019` | 1 | 7 | No | `184,110` | Yes | **PASS** | `ec642a7f0410` |
| 3 | `BHS70008` | 1 | 9 | Yes | `56,320` | Yes | **PASS** | `0f48432fa98e` |
| 4 | `BHS70016` | 1 | 8 | Yes | `42,362` | Yes | **PASS** | `a8ef0b17cbc5` |
| 5 | `BHS70004` | 1 | 5 | No | `19,686` | Yes | **PASS** | `e76c62fd49ff` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `318780` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `d212adf53349324f332bf068e05459cfc496fdb5c4dc0496df705e0077c349e1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | Grabber | `4,620` |
| 3 | The Hook | Brainstorm, Photograph | - | `7,620` |
| 4 | The Goad | - | - | `8,400` |
| 5 | The Eye | Hanging Chad | - | `48,972` |
| 6 | The Window | Blackboard, Card Sharp | - | `318,780` |
| 7 | The Ox | Green Joker, Photograph | - | `76,608` |
| 8 | Amber Acorn | - | - | `64,512` |

### Peak-Hand Turn Snapshot (Turn `140`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `105.0 x 3036.0000000000014 = 318780`
- **Jokers:** `Hanging Chad, Photograph, Constellation, Blackboard, Brainstorm`
- **Vouchers:** `Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R15 | PHASE: selecting_hand
Money: $27 (cap:$25) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/20,000 | BestHand: 48,972
ACTIVE BLIND: Small Blind (20,000)
VOUCHERS (1): Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Constellation (now:x2.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Uranus:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (8): [0] QS(Mult) | [1] JH | [2] 10D | [3] 7S | [4] 7D | [5] 5S | [6] 5C | [7] 4C
DECK (44/52 left): S:9 H:12 C:11 D:12 | Ranks: A:4 K:4 Q:3 J:3 10:3 9:4 8:4 7:2 6:4 5:2 4:3 3:4 2:4
DECK MODS: Enh:Gold:1 | Special:[Gold A:1]
HAND LEVELS: High Card Lv6(55x6,p:14), Flush Lv6(110x14,p:1), Two Pair Lv4(80x5,p:3), Full House Lv3(90x8,p:1), Four of a Kind Lv3(120x13,p:0), Straight Flush Lv3(180x16,p:0), Five of a Kind Lv2(155x15,p:0), Flush Five Lv2(210x19,p:0) | MostPlayed:High Card
LAST PLAY: High Card (105 x 466.4 = 48,972)
HUD: selecting_hand | A6 | $27 | H:5 D:4 | 0/20,000 | Boss:The Window | Jokers:Hanging Chad,Photograph,Constellation,Blackboard,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184110` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `ec642a7f04109b25c1c537ae02c8581a0dff0e8b65e8aee0362512eac8fdd24d`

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

## 3.3 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `56320` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `0f48432fa98ec40b2d9b945935acc7ad833118fff0d99be8e08672cafbd43015`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,136` |
| 3 | The Tooth | Half Joker | - | `9,240` |
| 4 | The Water | Onyx Agate | - | `9,187` |
| 5 | The Pillar | - | - | `11,812` |
| 6 | The Fish | Sock and Buskin, Blueprint | - | `32,955` |
| 7 | The Serpent | - | - | `45,313` |
| 8 | Cerulean Bell | Mail-In Rebate | - | `50,456` |
| 9 | - | - | - | `56,320` |

### Peak-Hand Turn Snapshot (Turn `206`, Ante `9`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `80.0 x 704.0 = 56320`
- **Jokers:** `Mail-In Rebate, Half Joker, Sock and Buskin, Blueprint, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R24 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 21,120/165,000 | BestHand: 50,456
ACTIVE BLIND: Big Blind (165,000)
TAGS: Negative Tag (Next base edition shop Joker is free and becomes Negative (+1 Joker slot))
JOKERS (5/5):
  [0] Mail-In Rebate (target:Q) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Hologram (now:x4M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Uranus:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] KH(Lucky) | [1] KD | [2] 7H | [3] 7C | [4] 7D | [5] 6D | [6] 5S | [7] 5S
DECK (42/63 left): S:10 H:11 C:11 D:9 Stone:1 | Ranks: A:4 K:2 Q:4 J:4 10:3 9:4 8:3 7:1 6:2 5:4 4:3 3:4 2:3
DECK MODS: Enh:Lucky:2,Steel:1,Bonus:1,Stone:1 | Ed:Holo:1 | Special:[Lucky A:1,Steel A:1,Holo 8:1,Bonus 3:1]
HAND LEVELS: Two Pair Lv5(100x6,p:6), High Card Lv4(35x4,p:18), Pair Lv3(40x4,p:17), Flush Lv3(65x8,p:2), Straight Flush Lv2(140x12,p:2), Full House Lv2(65x6,p:1), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: High Card (55 x 384 = 21,120)
HUD: selecting_hand | A9 | $0 | H:3 D:0 | 21,120/165,000 | Boss:The Mouth | Jokers:Mail-In Rebate,Half Joker,Sock and Buskin,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `42362` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `a8ef0b17cbc55653b74ceaa38fd560a14e92be2f906451cd79217d550c40d6b8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Constellation | - | `1,128` |
| 2 | The Mouth | Sly Joker | - | `616` |
| 3 | The Mark | - | - | `2,400` |
| 4 | The Goad | Raised Fist, Golden Joker, Delayed Gratification | - | `5,740` |
| 5 | The Hook | Even Steven, Ancient Joker, Blueprint, Photograph | - | `17,424` |
| 6 | The Arm | Reserved Parking, Acrobat | - | `29,017` |
| 7 | The Wheel | - | - | `42,362` |
| 8 | Amber Acorn | - | - | `23,653` |

### Peak-Hand Turn Snapshot (Turn `202`, Ante `7`)
- **Blind:** `The Wheel` (`bl_wheel`) | **Score Breakdown:** `Straight` -> `154.0 x 275.08000000000027 = 42362`
- **Jokers:** `Photograph, Ancient Joker, Acrobat, Blueprint, Constellation`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 4 Discards: 2 HandSize: 7 | Score: 0/70,000 | BestHand: 34,025
ACTIVE BLIND: The Wheel (70,000): 1 in 7 cards get drawn face down
JOKERS (5/5):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] Ancient Joker [Foil] (target:Spades) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [2] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Constellation (now:x2.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Star: none
HAND (7): [0] JD(Glass) | [1] QH(Steel) | [2] 10D | [3] 9D | [4] 8D | [5] 7H | [6] 3S
DECK (39/51 left): S:10 H:9 C:11 D:9 | Ranks: A:4 K:3 Q:3 J:3 10:3 9:3 8:1 7:3 6:4 5:4 4:3 3:2 2:3
DECK MODS: Enh:Glass:1,Gold:1 | Seals:RedSeal:1 | Special:[RedSeal A:1,Glass A:1,Gold K:1]
HAND LEVELS: Pair Lv6(85x7,p:41), Four of a Kind Lv3(120x13,p:2), Straight Lv2(60x7,p:4), Two Pair Lv2(40x3,p:4), High Card Lv2(15x2,p:0), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Straight (135 x 164.0 = 22,138)
HUD: selecting_hand | A7 | $7 | H:4 D:2 | 0/70,000 | Boss:The Wheel | Jokers:Photograph,Ancient Joker,Acrobat,Blueprint,Constellation
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70004` (Stake 1)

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


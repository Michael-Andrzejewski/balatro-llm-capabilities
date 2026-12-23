# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd05_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.807990e+4` (log10: `4.764`)
- **Geometric Mean Best Hand:** `1.482520e+4` (mean log10: `4.171`)
- **Max Best Hand:** `244944` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `20.0%` (4/20) | **Mean Ante:** `5.35` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 10 | Yes | `244,944` | Yes | **PASS** | `3eb147a88bf2` |
| 2 | `BHS70016` | 1 | 8 | Yes | `243,200` | Yes | **PASS** | `83ed4eb5d4f3` |
| 3 | `BHS70018` | 1 | 9 | Yes | `192,253` | Yes | **PASS** | `10ba8aa37f69` |
| 4 | `BHS70019` | 1 | 7 | No | `184,110` | Yes | **PASS** | `4f3368b15c77` |
| 5 | `BHS70001` | 1 | 7 | No | `96,300` | Yes | **PASS** | `f7dc85f87a1f` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `244944` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `3eb147a88bf29ba66715fdfcc3609285096b5ed6bc1eacc7b0e3629cb0ec229d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | Grabber | `4,620` |
| 3 | The Hook | Brainstorm, Photograph | - | `8,064` |
| 4 | The Goad | Cloud 9, Chaos the Clown, Wee Joker | - | `9,724` |
| 5 | The Eye | - | - | `22,958` |
| 6 | The Window | Blackboard, Card Sharp | - | `77,875` |
| 7 | The Ox | Green Joker, Photograph | - | `221,921` |
| 8 | Amber Acorn | Faceless Joker, Card Sharp, Blackboard, Faceless Joker, Brainstorm, Photograph, Constellation | - | `218,484` |
| 9 | The Club | - | Director's Cut | `231,525` |
| 10 | - | - | - | `244,944` |

### Peak-Hand Turn Snapshot (Turn `292`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `105.0 x 2332.800000000003 = 244944`
- **Jokers:** `Constellation, Photograph, Card Sharp, Blackboard, Brainstorm`
- **Vouchers:** `Director's Cut, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 315,705/840,000 | BestHand: 234,057
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Constellation (now:x3.6M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Earth: none
HAND (8): [0] AC | [1] JC | [2] 8H | [3] 8C | [4] 6H | [5] 6C | [6] 4C | [7] 2C
DECK (20/53 left): S:8 H:4 C:5 D:3 | Ranks: K:2 Q:2 J:1 10:3 9:1 8:1 6:1 5:4 4:1 3:2 2:2
DECK MODS: Enh:Lucky:1,Glass:1 | Special:[Lucky Q:1,Glass K:1]
HAND LEVELS: High Card Lv10(95x10,p:39), Flush Lv6(110x14,p:6), Full House Lv6(165x14,p:2), Four of a Kind Lv6(210x22,p:0), Two Pair Lv5(100x6,p:9), Three of a Kind Lv3(70x7,p:2), Straight Lv3(90x10,p:0), Straight Flush Lv3(180x16,p:0) | MostPlayed:High Card
LAST PLAY: High Card (105 x 777.6 = 81,648)
HUD: selecting_hand | A10 | $2 | H:3 D:0 | 315,705/840,000 | Boss:The Manacle | Jokers:Constellation,Photograph,Card Sharp,Blackboard,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `243200` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `83ed4eb5d4f3a4b3c7fbf3e91567784490efa9ce0afcd2056261b3ac8b5fd055`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Constellation | - | `307` |
| 2 | The Mouth | Sly Joker | - | `616` |
| 3 | The Mark | - | - | `2,400` |
| 4 | The Goad | Raised Fist, Golden Joker, Delayed Gratification | - | `5,740` |
| 5 | The Hook | Even Steven, Ancient Joker, Blueprint, Photograph | - | `17,424` |
| 6 | The Arm | Reserved Parking, Acrobat | - | `29,264` |
| 7 | The Wheel | Dusk | - | `34,025` |
| 8 | Amber Acorn | - | - | `243,200` |

### Peak-Hand Turn Snapshot (Turn `245`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `190.0 x 1280.0000000000007 = 243200`
- **Jokers:** `Dusk, Ancient Joker, Constellation, Blueprint, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 1 Discards: 0 HandSize: 7 | Score: 13,272/75,000 | BestHand: 58,368
ACTIVE BLIND: Big Blind (75,000)
JOKERS (5/5):
  [0] Dusk - Retrigger all played cards in final hand of round [sell:$2]
  [1] Ancient Joker [Foil] (target:Spades) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [2] Constellation (now:x2.5M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (7): [0] JD(Glass) | [1] AD | [2] QD | [3] JC | [4] 7S | [5] 5D | [6] 3D
DECK (15/51 left): S:3 H:4 C:5 D:3 | Ranks: A:1 K:1 Q:2 J:1 10:3 8:1 7:1 6:1 4:2 3:1 2:1
DECK MODS: Enh:Steel:1 | Special:[Steel Q:1]
HAND LEVELS: Pair Lv7(100x8,p:48), Two Pair Lv3(60x4,p:3), Four of a Kind Lv3(120x13,p:1), Straight Lv2(60x7,p:6), High Card Lv2(15x2,p:1), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (154 x 20.0 = 3,080)
HUD: selecting_hand | A8 | $3 | H:1 D:0 | 13,272/75,000 | Boss:Amber Acorn | Jokers:Dusk,Ancient Joker,Constellation,Blueprint,Photograph
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `192253` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `10ba8aa37f69d8c40538d6b119b777f66293f71b6095edf71841c7c9033e5494`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Lusty Joker, Scary Face, Golden Joker | - | `432` |
| 2 | The Mouth | Green Joker, To the Moon | - | `2,568` |
| 3 | The Fish | Hologram, Blueprint | - | `1,920` |
| 4 | The Needle | - | Seed Money | `6,525` |
| 5 | The Psychic | - | - | `18,144` |
| 6 | The Arm | The Duo | - | `26,145` |
| 7 | The Water | Blue Joker | - | `56,550` |
| 8 | Verdant Leaf | Ancient Joker | - | `77,280` |
| 9 | The Flint | Hack | - | `192,253` |

### Peak-Hand Turn Snapshot (Turn `246`, Ante `9`)
- **Blind:** `The Flint` (`bl_flint`) | **Score Breakdown:** `Flush` -> `134.0 x 1434.7265625 = 192253`
- **Jokers:** `Blue Joker, Hack, Ancient Joker, Hologram, Blueprint, The Duo`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R26 | PHASE: selecting_hand
Money: $2 (cap:$50) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/220,000 | BestHand: 120,054
ACTIVE BLIND: The Flint (220,000): Base Chips and Mult are halved
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (6/6):
  [0] Blue Joker [Neg] - +2 Chips for each remaining card in deck [sell:$5]
  [1] Hack - Retrigger each played 2, 3, 4, or 5 [sell:$3]
  [2] Ancient Joker (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$4]
  [3] Hologram (now:x2.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Blueprint - Copies ability of Joker to the right [sell:$5]
  [5] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
CONSUMABLES (1/2) | LastTarot/Planet: Uranus:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (8): [0] AC | [1] AC | [2] 10S | [3] 10C | [4] 7C | [5] 3S | [6] 3C | [7] 2C(Lucky)
DECK (26/49 left): S:6 H:7 C:6 D:7 | Ranks: A:1 K:1 Q:3 10:4 9:3 8:4 6:3 5:1 4:2 2:4
DECK MODS: Enh:Bonus:1,Glass:1 | Seals:RedSeal:1 | Special:[Bonus 9:1,RedSeal Glass K:1]
HAND LEVELS: Two Pair Lv4(80x5,p:13), Flush Lv4(80x10,p:5), Pair Lv3(40x4,p:26), High Card Lv3(25x3,p:9), Straight Lv3(90x10,p:0), Three of a Kind Lv2(50x5,p:1), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Two Pair (204 x 588.5 = 120,054)
HUD: selecting_hand | A9 | $2 | H:4 D:0 | 0/220,000 | Boss:The Flint | Jokers:Blue Joker,Hack,Ancient Joker,Hologram,Blueprint,The Duo
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70019` (Stake 1)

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

## 3.5 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `96300` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `f7dc85f87a1f1013dfb5c19542b8dbb2713e94b06bc80be27b37d5afde60d982`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | Certificate | - | `4,680` |
| 5 | The Arm | Card Sharp, Blueprint | - | `21,888` |
| 6 | The House | Mime, Bloodstone | - | `79,002` |
| 7 | - | Hanging Chad | - | `96,300` |

### Peak-Hand Turn Snapshot (Turn `165`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `214.0 x 450.0 = 96300`
- **Jokers:** `Spare Trousers, Mime, Bloodstone, Blueprint, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $28 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 9,328/35,000 | BestHand: 79,002
ACTIVE BLIND: Small Blind (35,000)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+32M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Mime - Retrigger all card held in hand abilities [sell:$2]
  [2] Bloodstone - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] KC(Glass) | [1] KD | [2] 9C | [3] 4H | [4] 3H | [5] 2S | [6] 2C | [7] 2D
DECK (32/55 left): S:10 H:8 C:8 D:6 | Ranks: A:3 K:2 Q:2 J:3 10:4 9:2 8:2 7:3 6:2 5:3 4:2 3:3 2:1
DECK MODS: Enh:Steel:1,Bonus:1 | Seals:RedSeal:1,GoldSeal:1 | Special:[RedSeal A:1,GoldSeal 6:1,Steel A:1,Bonus J:1]
HAND LEVELS: Two Pair Lv7(140x8,p:14), Flush Lv4(80x10,p:5), Four of a Kind Lv3(120x13,p:1), Pair Lv3(40x4,p:0), High Card Lv2(15x2,p:9), Straight Lv2(60x7,p:4), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (212 x 44 = 9,328)
HUD: selecting_hand | A7 | $28 | H:3 D:2 | 9,328/35,000 | Boss:The Psychic | Jokers:Spare Trousers,Mime,Bloodstone,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,5,6]}}
</tool_call>
```


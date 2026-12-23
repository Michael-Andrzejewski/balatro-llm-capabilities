# Overseer-AI Compliance & High-Score Dossier: `compiled_rulebot_v25_holdout50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.893972e+4` (log10: `4.277`)
- **Geometric Mean Best Hand:** `6.929161e+3` (mean log10: `3.841`)
- **Max Best Hand:** `232560` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `2.0%` (1/50) | **Mean Ante:** `4.42` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS90026` | 1 | 10 | Yes | `232,560` | Yes | **PASS** | `138b0806ed76` |
| 2 | `BHS90021` | 1 | 5 | No | `159,500` | Yes | **PASS** | `b1fe433bdc63` |
| 3 | `BHS90013` | 1 | 7 | No | `108,900` | Yes | **PASS** | `81fb17b74f77` |
| 4 | `BHS90025` | 1 | 6 | No | `33,440` | Yes | **PASS** | `69b9aa659792` |
| 5 | `BHS90031` | 1 | 7 | No | `33,210` | Yes | **PASS** | `f23f7b8a7c3a` |

## 3.1 Run Detail: Seed `BHS90026` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `232560` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `138b0806ed76de9058123799dc32ac2c808e3ad90e49be15f22122b9f9f63bd6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Green Joker, Faceless Joker, Ice Cream | - | `1,470` |
| 2 | The Goad | The Duo, Mad Joker | - | `6,324` |
| 3 | The House | Reserved Parking | - | `7,700` |
| 4 | The Mark | Walkie Talkie, Hologram | - | `14,040` |
| 5 | The Water | Card Sharp | - | `26,100` |
| 6 | The Psychic | Mail-In Rebate | - | `42,966` |
| 7 | The Manacle | - | Blank | `78,540` |
| 8 | Crimson Heart | Hanging Chad | - | `122,094` |
| 9 | The Flint | - | - | `86,496` |
| 10 | - | - | - | `232,560` |

### Peak-Hand Turn Snapshot (Turn `228`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `285.0 x 816.0 = 232560`
- **Jokers:** `Green Joker, Hanging Chad, The Duo, Hologram, Card Sharp`
- **Vouchers:** `Blank`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 60,243/840,000 | BestHand: 195,585
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (1): Blank (Does nothing?)
JOKERS (5/5):
  [0] Green Joker (now:+57M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Hanging Chad [Foil] - Retrigger first played scoring card 2 additional times [sell:$3]
  [2] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [3] Hologram (now:x4.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Pluto:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (8): [0] JS | [1] JD(Foil) | [2] 8C | [3] 8D | [4] 6C | [5] 5S | [6] 4S | [7] 4H
DECK (53/66 left): S:12 H:15 C:12 D:14 | Ranks: A:6 K:4 Q:2 J:3 10:5 9:5 8:4 7:4 6:5 5:4 4:2 3:4 2:5
DECK MODS: Enh:Glass:1,Steel:1,Bonus:1,Gold:1 | Seals:RedSeal:1,BlueSeal:1 | Special:[Glass K:1,Steel K:1,Bonus 10:1,RedSeal 9:1]
HAND LEVELS: High Card Lv6(55x6,p:16), Two Pair Lv4(80x5,p:12), Pair Lv3(40x4,p:27), Straight Lv2(60x7,p:4), Flush Lv2(50x6,p:2), Four of a Kind Lv2(90x10,p:0) | MostPlayed:Pair
LAST PLAY: High Card (135 x 446.2 = 60,243)
HUD: selecting_hand | A10 | $1 | H:3 D:4 | 60,243/840,000 | Boss:The Mouth | Jokers:Green Joker,Hanging Chad,The Duo,Hologram,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5,6]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS90021` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `159500` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `b1fe433bdc6327e0ff0169cf6c81d7871c7fb097928f43cf1930c9497878b2a2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Half Joker, Golden Joker, Rough Gem | - | `728` |
| 2 | The Club | Mail-In Rebate, Scholar, Odd Todd | - | `1,804` |
| 3 | The Mark | Bloodstone | - | `2,925` |
| 4 | The Goad | Hanging Chad, Photograph, Mime | - | `5,808` |
| 5 | The Flint | - | Director's Cut | `159,500` |

### Peak-Hand Turn Snapshot (Turn `125`, Ante `5`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `145.0 x 1100.0 = 159500`
- **Jokers:** `Half Joker, Hanging Chad, Mime, Bloodstone, Photograph`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/11,000 | BestHand: 5,808
ACTIVE BLIND: Small Blind (11,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (5/5):
  [0] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Mime - Retrigger all card held in hand abilities [sell:$2]
  [3] Bloodstone [Foil] - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$4]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: The Hermit:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
HAND (8): [0] QH(Glass) | [1] KS | [2] KC | [3] QD | [4] 9S | [5] 8S | [6] 4D | [7] 3D
DECK (39/47 left): S:10 H:9 C:12 D:8 | Ranks: A:2 K:2 Q:2 J:4 10:4 9:3 8:2 7:4 6:3 5:3 4:3 3:3 2:4
DECK MODS: Enh:Mult:1 | Seals:GoldSeal:1 | Special:[Mult Q:1,GoldSeal A:1]
HAND LEVELS: Pair Lv4(55x5,p:12), Straight Lv2(60x7,p:1), Flush Lv2(50x6,p:0), Two Pair Lv2(40x3,p:0), High Card Lv1(5x1,p:11), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Pair
LAST PLAY: High Card (85 x 28 = 2,380)
HUD: selecting_hand | A5 | $26 | H:4 D:4 | 0/11,000 | Boss:The Plant | Jokers:Half Joker,Hanging Chad,Mime,Bloodstone,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS90013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `108900` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `81fb17b74f774cfa55268438659a160fdc81fb25a12788eb8cb001a90d6d2814`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Half Joker | - | `1,036` |
| 2 | The Manacle | Supernova | - | `2,220` |
| 3 | The Head | Walkie Talkie, Wily Joker, Scary Face | Paint Brush | `3,230` |
| 4 | The Plant | - | - | `7,140` |
| 5 | The Fish | Gift Card | - | `8,288` |
| 6 | The House | Swashbuckler, The Trio, Card Sharp | - | `108,900` |
| 7 | - | Hanging Chad | - | `16,065` |

### Peak-Hand Turn Snapshot (Turn `144`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `220.0 x 495.0 = 108900`
- **Jokers:** `Scary Face, Half Joker, Swashbuckler, The Trio, Card Sharp`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $24 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 29,247/30,000 | BestHand: 19,965
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Scary Face [Foil] - Played face cards give +30 Chips when scored [sell:$6]
  [1] Half Joker [Holo] - +20 Mult if played hand has 3 or fewer cards [sell:$7]
  [2] Swashbuckler (now:+20M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [3] The Trio (now:x3M) - X3 Mult if played hand contains a Three of a Kind [sell:$4]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: The Hermit:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$2]
HAND (9): [0] QS | [1] QC | [2] QD | [3] 9C | [4] 5H | [5] 5C | [6] 4H | [7] 3D | [8] 2H
DECK (18/53 left): S:5 H:4 C:6 D:3 | Ranks: A:2 K:2 J:2 10:2 9:1 8:2 5:1 4:1 3:3 2:2
HAND LEVELS: Flush Lv5(95x12,p:2), Pair Lv3(40x4,p:20), High Card Lv2(15x2,p:7), Three of a Kind Lv2(50x5,p:3), Straight Lv2(60x7,p:2), Full House Lv2(65x6,p:0) | MostPlayed:Pair
LAST PLAY: Flush (221 x 42 = 9,282)
HUD: selecting_hand | A6 | $24 | H:2 D:0 | 29,247/30,000 | Boss:The House | Jokers:Scary Face,Half Joker,Swashbuckler,The Trio,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS90025` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `33440` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `69b9aa6597927bcac1d97eb34687feaaea8861cf50b75fb5258a35df54e8b485`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Swashbuckler, Clever Joker, Even Steven | - | `2,144` |
| 2 | The Hook | Golden Ticket | - | `4,316` |
| 3 | The Fish | Fibonacci | - | `5,040` |
| 4 | The House | Business Card | Paint Brush | `6,864` |
| 5 | The Tooth | Blueprint | - | `11,628` |
| 6 | The Plant | Hanging Chad, Golden Ticket | - | `33,440` |

### Peak-Hand Turn Snapshot (Turn `133`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `110.0 x 304.0 = 33440`
- **Jokers:** `Business Card, Fibonacci, Swashbuckler, Blueprint, Hanging Chad`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 2 Discards: 4 HandSize: 9 | Score: 21,071/30,000 | BestHand: 18,816
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Business Card [Foil] - Played face cards have 1 in 2 chance to give $2 when scored [sell:$3]
  [1] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [2] Swashbuckler [Holo] (now:+14M) - Adds sell value of all other owned Jokers to Mult [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Justice:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (9): [0] AS(Glass,BlueSeal) | [1] JD | [2] 9H | [3] 9D | [4] 8H | [5] 7D | [6] 4D | [7] 3D | [8] 2D
DECK (33/52 left): S:8 H:8 C:11 D:6 | Ranks: A:1 K:3 Q:2 J:3 10:4 9:2 8:2 7:2 6:4 5:3 4:2 3:2 2:3
DECK MODS: Enh:Gold:1 | Special:[Gold A:1]
HAND LEVELS: Pair Lv4(55x5,p:5), Two Pair Lv3(60x4,p:9), Flush Lv3(65x8,p:4), Straight Lv2(60x7,p:4), Three of a Kind Lv2(50x5,p:3), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:5), High Card Lv1(5x1,p:2) | MostPlayed:Two Pair
LAST PLAY: High Card (95 x 65 = 6,175)
HUD: selecting_hand | A6 | $8 | H:2 D:4 | 21,071/30,000 | Boss:The Plant | Jokers:Business Card,Fibonacci,Swashbuckler,Blueprint,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..8), discard(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS90031` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `33210` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `f23f7b8a7c3a5a2300bef22b6c0fea870f788bb0d0fc0282232fd1355932190a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Popcorn, Square Joker, Green Joker, Hanging Chad | - | `1,444` |
| 2 | The Needle | Walkie Talkie, Burnt Joker | - | `4,752` |
| 3 | The Tooth | Runner | - | `1,770` |
| 4 | The Head | - | - | `3,400` |
| 5 | The Goad | Photograph | - | `12,464` |
| 6 | The Wheel | - | - | `33,210` |
| 7 | - | - | - | `13,208` |

### Peak-Hand Turn Snapshot (Turn `120`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `135.0 x 246.0 = 33210`
- **Jokers:** `Square Joker, Burnt Joker, Green Joker, Hanging Chad, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/20,000 | BestHand: 12,464
ACTIVE BLIND: Small Blind (20,000)
JOKERS (5/5):
  [0] Square Joker (now:+12C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$2]
  [1] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [2] Green Joker (now:+21M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Jupiter:
  [0] Judgement - Creates a random Joker card (targets:0) [sell:$1]
HAND (8): [0] KD(Lucky) | [1] 10S | [2] 10D | [3] 7D | [4] 6D | [5] 5H | [6] 5D | [7] 3D
DECK (42/54 left): S:11 H:10 C:13 D:8 | Ranks: A:4 K:4 Q:4 J:4 10:2 9:4 8:3 7:2 6:3 5:2 4:4 3:2 2:4
DECK MODS: Enh:Lucky:1 | Special:[Lucky A:1]
HAND LEVELS: Pair Lv8(115x9,p:26), High Card Lv6(55x6,p:2), Flush Lv3(65x8,p:1), Three of a Kind Lv2(50x5,p:1), Four of a Kind Lv2(90x10,p:0), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (129 x 31 = 3,999)
HUD: selecting_hand | A6 | $4 | H:4 D:3 | 0/20,000 | Boss:The Wheel | Jokers:Square Joker,Burnt Joker,Green Joker,Hanging Chad,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,6]}}
</tool_call>
```


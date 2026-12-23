# Overseer-AI Compliance & High-Score Dossier: `c13_sweetspot_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.130950e+3` (log10: `3.053`)
- **Geometric Mean Best Hand:** `2.837892e+2` (mean log10: `2.453`)
- **Max Best Hand:** `10000` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.40` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70007` | 1 | 4 | No | `10,000` | Yes | **PASS** | `5c86f6f3459d` |
| 2 | `BHS70000` | 1 | 3 | No | `6,528` | Yes | **PASS** | `ae21d7a848c8` |
| 3 | `BHS70002` | 1 | 1 | No | `1,564` | Yes | **PASS** | `c12a9ee86145` |
| 4 | `BHS70004` | 1 | 3 | No | `1,260` | Yes | **PASS** | `82cff7e54336` |
| 5 | `BHS70013` | 1 | 2 | No | `795` | Yes | **PASS** | `27b112b69a49` |

## 3.1 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `10000` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `5c86f6f3459d39221afb5b853b82345c496fbdb499246f124cbafe07eda8da88`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Hanging Chad, Ice Cream, Misprint | - | `2,250` |
| 2 | The Mark | Ride the Bus, Scholar | - | `3,358` |
| 3 | The Arm | - | Reroll Surplus | `10,000` |
| 4 | The Manacle | - | Paint Brush | `6,396` |

### Peak-Hand Turn Snapshot (Turn `62`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `250.0 x 40.0 = 10000`
- **Jokers:** `Hanging Chad, Ice Cream, Misprint, Ride the Bus, Scholar`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/2,000 | BestHand: 3,358
ACTIVE BLIND: Small Blind (2,000)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Ice Cream (now:+65C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [2] Misprint - +0 to +23 Mult [sell:$2]
  [3] Ride the Bus (now:+3M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [4] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AS | [1] AH | [2] AD | [3] QH | [4] JD | [5] 7S | [6] 3S | [7] 3C
DECK (24/52 left): S:5 H:5 C:9 D:5 | Ranks: A:1 K:2 Q:2 10:2 9:2 8:1 7:1 6:2 5:4 4:2 3:2 2:3
HAND LEVELS: High Card Lv4(35x4,p:3), Pair Lv1(10x2,p:3), Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Pair (104 x 18 = 1,872)
HUD: selecting_hand | A3 | $0 | H:4 D:0 | 0/2,000 | Boss:The Arm | Jokers:Hanging Chad,Ice Cream,Misprint,Ride the Bus,Scholar
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70000` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6528` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `ae21d7a848c86350a833ab56910c0687633ac6f9425714ebc553868be2059406`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Blue Joker, Swashbuckler | - | `672` |
| 2 | The Hook | Shoot the Moon, Wrathful Joker, To Do List | - | `3,192` |
| 3 | The Mouth | Bloodstone | - | `6,528` |

### Peak-Hand Turn Snapshot (Turn `62`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Four of a Kind` -> `204.0 x 32.0 = 6528`
- **Jokers:** `Blue Joker, Swashbuckler, Shoot the Moon, Wrathful Joker, To Do List`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/2,000 | BestHand: 3,192
ACTIVE BLIND: Small Blind (2,000)
JOKERS (5/5):
  [0] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [1] Swashbuckler (now:+9M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
  [4] To Do List [Foil] (hand:Four of a Kind) - Earn $4 if played hand matches active poker hand [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Earth: none
HAND (8): [0] KS | [1] KH | [2] KC | [3] KC | [4] QS | [5] 7C | [6] 6H | [7] 2D
DECK (27/54 left): S:5 H:5 C:10 D:7 | Ranks: A:2 K:2 Q:2 J:4 10:2 9:3 8:3 7:2 6:1 5:1 4:1 3:3 2:1
HAND LEVELS: Pair Lv2(25x3,p:3), Full House Lv2(65x6,p:2), Two Pair Lv2(40x3,p:1), High Card Lv1(5x1,p:2), Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Full House (168 x 19 = 3,192) +$4
HUD: selecting_hand | A3 | $5 | H:4 D:0 | 0/2,000 | Boss:The Mouth | Jokers:Blue Joker,Swashbuckler,Shoot the Moon,Wrathful Joker,To Do List
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1564` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `c12a9ee8614566ae1e15d364d37dff99da8d16a406b73b53e27a595c2bd251c9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Even Steven, Merry Andy | - | `1,564` |

### Peak-Hand Turn Snapshot (Turn `19`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Four of a Kind` -> `68.0 x 23.0 = 1564`
- **Jokers:** `Even Steven`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 268
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] QS | [1] 9S | [2] 8C | [3] 6D | [4] 2S | [5] 2H | [6] 2C | [7] 2D
DECK (28/52 left): S:3 H:9 C:7 D:9 | Ranks: A:1 K:4 Q:1 J:3 10:3 9:2 8:2 7:3 6:3 5:2 4:1 3:3
HAND LEVELS: Flush Lv1(35x4,p:1), Pair Lv1(10x2,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Flush (67 x 4 = 268)
HUD: selecting_hand | A1 | $1 | H:4 D:0 | 0/450 | Boss:The Pillar | Jokers:Even Steven
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1260` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `82cff7e54336a5eb0437848745afe5791c36efaf952d52f287c288d6a865ac59`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar, Abstract Joker, Shoot the Moon | - | `923` |
| 2 | The Goad | Even Steven, Credit Card | - | `1,260` |
| 3 | - | - | - | `950` |

### Peak-Hand Turn Snapshot (Turn `65`, Ante `2`)
- **Blind:** `The Goad` (`bl_goad`) | **Score Breakdown:** `Three of a Kind` -> `42.0 x 30.0 = 1260`
- **Jokers:** `Scholar, Abstract Joker, Shoot the Moon, Even Steven, Credit Card`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $-20 (cap:$25, debt:-$20) | Hands: 1 Discards: 0 HandSize: 7 | Score: 620/1,600 | BestHand: 923
ACTIVE BLIND: The Goad (1,600): All Spade cards are debuffed
JOKERS (5/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [4] Credit Card - Go up to -$20 in debt [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: The Empress:
  [0] The World - Converts 1-3 selected cards to Spades (targets:1-3) [sell:$1]
HAND (7): [0] QS(DEBUFF) | [1] 9H | [2] 8D | [3] 4C | [4] 4C | [5] 4D | [6] 2C
DECK (10/52 left): S:3 H:2 C:2 D:3 | Ranks: A:1 K:1 10:1 8:1 7:1 5:1 4:2 3:1 2:1
DECK MODS: Enh:Gold:1 | Special:[Gold 10:1]
HAND LEVELS: Straight Lv2(60x7,p:0), Pair Lv1(10x2,p:7), High Card Lv1(5x1,p:4), Flush Lv1(35x4,p:2) | MostPlayed:Pair
LAST PLAY: High Card (5 x 16 = 80)
HUD: selecting_hand | A2 | $-20 | H:1 D:0 | 620/1,600 | Boss:The Goad | Jokers:Scholar,Abstract Joker,Shoot the Moon,Even Steven,Credit Card
LEGAL TOOLS: play_hand(cards 0..6), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `795` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `27b112b69a4979c76c7d1029c5d70c261a826efa98cfd23a4b26d5f223e2a5cd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Splash, Shoot the Moon, Business Card | - | `795` |
| 2 | - | Scholar | - | `204` |

### Peak-Hand Turn Snapshot (Turn `15`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `53.0 x 15.0 = 795`
- **Jokers:** `Splash, Shoot the Moon`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 292
ACTIVE BLIND: Big Blind (450)
JOKERS (2/5):
  [0] Splash - Every played card counts in scoring [sell:$1]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] KH | [2] QS | [3] 10H | [4] 10D | [5] 5S | [6] 5H | [7] 2H
DECK (26/52 left): S:7 H:4 C:8 D:7 | Ranks: A:2 K:2 Q:1 J:3 10:2 9:1 8:1 7:3 6:2 5:1 4:2 3:3 2:3
HAND LEVELS: Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Three of a Kind (39 x 3 = 117)
HUD: selecting_hand | A1 | $1 | H:4 D:0 | 0/450 | Boss:The Pillar | Jokers:Splash,Shoot the Moon
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,7]}}
</tool_call>
```


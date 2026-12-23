# Overseer-AI Compliance & High-Score Dossier: `c13_sweetspot_v2_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.891000e+2` (log10: `2.590`)
- **Geometric Mean Best Hand:** `1.605904e+2` (mean log10: `2.206`)
- **Max Best Hand:** `6252` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/50) | **Mean Ante:** `1.22` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80017` | 1 | 4 | No | `6,252` | Yes | **PASS** | `388c0a63dbd4` |
| 2 | `BHS80042` | 1 | 4 | No | `2,172` | Yes | **PASS** | `1a4a0b5bde1e` |
| 3 | `BHS80046` | 1 | 2 | No | `2,133` | Yes | **PASS** | `da5041de0f2e` |
| 4 | `BHS80000` | 1 | 2 | No | `768` | Yes | **PASS** | `28b8aae3c3d8` |
| 5 | `BHS80006` | 1 | 1 | No | `700` | Yes | **PASS** | `f4ea671d5b83` |

## 3.1 Run Detail: Seed `BHS80017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6252` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `388c0a63dbd4c716aa8bd8c7240219db5ae9180c1abd085e95a409e44ab6a80b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Mail-In Rebate, Fortune Teller, Hack, Shoot the Moon | - | `396` |
| 2 | The Fish | Odd Todd | Wasteful | `4,550` |
| 3 | The Manacle | Abstract Joker, Half Joker, Blue Joker, Shoot the Moon | Director's Cut | `5,785` |
| 4 | The Wall | Smeared Joker | - | `6,252` |

### Peak-Hand Turn Snapshot (Turn `118`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `89.0 x 70.25 = 6252`
- **Jokers:** `Fortune Teller, Abstract Joker, Half Joker, Blue Joker, Shoot the Moon`
- **Vouchers:** `Director's Cut, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/5,000 | BestHand: 5,785
ACTIVE BLIND: Small Blind (5,000)
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Fortune Teller [Poly] - +1 Mult per Tarot card used this run [sell:$5]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [3] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [4] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] KH | [1] KD | [2] QS(Steel) | [3] JC(Mult) | [4] 10C | [5] 9S | [6] 3S | [7] 2H
DECK (22/51 left): S:4 H:2 C:6 D:10 | Ranks: A:3 K:1 Q:1 J:2 10:2 9:2 8:2 7:3 6:1 5:1 4:1 3:1 2:2
HAND LEVELS: Pair Lv2(25x3,p:6), Three of a Kind Lv2(50x5,p:1), Straight Flush Lv2(140x12,p:0), High Card Lv1(5x1,p:5), Full House Lv1(40x4,p:4), Two Pair Lv1(20x2,p:3) | MostPlayed:Pair
LAST PLAY: Pair (87 x 66.5 = 5,785)
HUD: selecting_hand | A4 | $5 | H:4 D:0 | 0/5,000 | Boss:The Wall | Jokers:Fortune Teller,Abstract Joker,Half Joker,Blue Joker,Shoot the Moon
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80042` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2172` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `1a4a0b5bde1e3e256836f6def660ef215f11f09748543b4f628c08be802964a2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Jolly Joker, Golden Joker, Ice Cream | - | `1,440` |
| 2 | The Goad | Hanging Chad, Oops! All 6s | Seed Money | `1,573` |
| 3 | The Head | - | - | `1,980` |
| 4 | - | - | Tarot Merchant | `2,172` |

### Peak-Hand Turn Snapshot (Turn `105`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `181.0 x 12.0 = 2172`
- **Jokers:** `Jolly Joker, Golden Joker, Ice Cream, Hanging Chad, Oops! All 6s`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $53 (cap:$50) | Hands: 1 Discards: 0 HandSize: 8 | Score: 3,285/5,000 | BestHand: 1,980 | Odds: 2x
ACTIVE BLIND: Small Blind (5,000)
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Golden Joker - Earn $4 at end of round [sell:$3]
  [2] Ice Cream (now:+15C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Oops! All 6s - Doubles all listed probabilities [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] AD | [1] KS | [2] JD | [3] 9H(Bonus) | [4] 9C | [5] 6C | [6] 5D | [7] 2C
DECK (15/48 left): S:3 H:4 C:3 D:5 | Ranks: A:1 K:2 10:1 8:1 7:3 5:1 4:3 3:1 2:2
HAND LEVELS: Pair Lv3(40x4,p:13), High Card Lv3(25x3,p:2), Two Pair Lv1(20x2,p:4), Three of a Kind Lv1(30x3,p:2), Four of a Kind Lv1(60x7,p:1), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (100 x 12 = 1,200)
HUD: selecting_hand | A4 | $53 | H:1 D:0 | 3,285/5,000 | Boss:The Mark | Jokers:Jolly Joker,Golden Joker,Ice Cream,Hanging Chad,Oops! All 6s
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80046` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2133` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `da5041de0f2eff72923728a8c5eab7284e4dafa62220d23eab5e2f526ae89e25`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Riff-raff, Walkie Talkie, Even Steven, To Do List, Gluttonous Joker | - | `1,188` |
| 2 | - | - | - | `2,133` |

### Peak-Hand Turn Snapshot (Turn `35`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `79.0 x 27.0 = 2133`
- **Jokers:** `Riff-raff, Walkie Talkie, Even Steven, To Do List, Gluttonous Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/800 | BestHand: 1,188
ACTIVE BLIND: Small Blind (800)
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Walkie Talkie - Played 10 or 4 gives +10 Chips and +4 Mult when scored [sell:$2]
  [2] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [3] To Do List (hand:Pair) - Earn $4 if played hand matches active poker hand [sell:$2]
  [4] Gluttonous Joker - Played Clubs give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Temperance: none
HAND (8): [0] KC | [1] QC | [2] JC | [3] 10S | [4] 8C | [5] 6C | [6] 5C | [7] 2H
DECK (32/52 left): S:10 H:9 C:7 D:6 | Ranks: A:2 K:3 Q:2 J:3 10:2 9:3 8:2 7:2 6:3 5:2 4:3 3:3 2:2
HAND LEVELS: High Card Lv2(15x2,p:0), Two Pair Lv1(20x2,p:2), Flush Lv1(35x4,p:1), Four of a Kind Lv1(60x7,p:1), Pair Lv1(10x2,p:1) | MostPlayed:Two Pair
LAST PLAY: Flush (70 x 16 = 1,120)
HUD: selecting_hand | A2 | $12 | H:4 D:0 | 0/800 | Boss:The Goad | Jokers:Riff-raff,Walkie Talkie,Even Steven,To Do List,Gluttonous Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80000` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `768` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `28b8aae3c3d8e123840285fa38a6f57398b06ec4095bfae20d047f6c59226360`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Blackboard | - | `720` |
| 2 | - | Business Card, Golden Joker | - | `768` |

### Peak-Hand Turn Snapshot (Turn `40`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `64.0 x 12.0 = 768`
- **Jokers:** `Blackboard, Business Card`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $6 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 138/800 | BestHand: 720
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [1] Business Card - Played face cards have 1 in 2 chance to give $2 when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AC | [1] QS | [2] 9C | [3] 7S | [4] 4S | [5] 4C | [6] 3C | [7] 2C
DECK (23/52 left): S:6 H:7 C:5 D:5 | Ranks: A:1 K:2 Q:1 J:1 10:1 9:3 8:2 7:1 6:4 5:3 4:1 3:2 2:1
HAND LEVELS: Pair Lv3(40x4,p:3), High Card Lv1(5x1,p:4), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: High Card (15 x 3 = 45) +$2
HUD: selecting_hand | A2 | $6 | H:1 D:0 | 138/800 | Boss:The Head | Jokers:Blackboard,Business Card
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,5,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `700` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `f4ea671d5b83993120480a9f242860263f21c1ef8de325fc7d720c15d120e28d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Chaos the Clown, Hiker | - | `700` |

### Peak-Hand Turn Snapshot (Turn `19`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Four of a Kind` -> `100.0 x 7.0 = 700`
- **Jokers:** `Chaos the Clown`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 304
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Chaos the Clown - 1 free Reroll per shop [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] AH | [1] KS | [2] KH | [3] KH | [4] KD | [5] QC | [6] 10H | [7] 4C
DECK (25/52 left): S:5 H:5 C:7 D:8 | Ranks: A:2 K:1 Q:3 J:1 10:1 9:2 8:2 7:2 6:2 5:2 4:3 3:2 2:2
HAND LEVELS: Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1), Pair Lv1(10x2,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Full House (76 x 4 = 304)
HUD: selecting_hand | A1 | $0 | H:4 D:0 | 0/450 | Boss:The Manacle | Jokers:Chaos the Clown
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `c13_sweetspot_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.845000e+2` (log10: `2.685`)
- **Geometric Mean Best Hand:** `2.164594e+2` (mean log10: `2.335`)
- **Max Best Hand:** `6600` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/50) | **Mean Ante:** `1.26` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80038` | 1 | 4 | No | `6,600` | Yes | **PASS** | `f2f1006fb7e2` |
| 2 | `BHS80046` | 1 | 3 | No | `2,457` | Yes | **PASS** | `82160c7a7952` |
| 3 | `BHS80042` | 1 | 3 | No | `1,980` | Yes | **PASS** | `5f39b9ac5c44` |
| 4 | `BHS80030` | 1 | 2 | No | `1,760` | Yes | **PASS** | `875f89e37f2b` |
| 5 | `BHS80028` | 1 | 3 | No | `1,512` | Yes | **PASS** | `0b1488fe0672` |

## 3.1 Run Detail: Seed `BHS80038` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6600` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `f2f1006fb7e291f39f646a51e20d12b0d75b0520a5fc19895e485e54627938cd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Fibonacci | - | `2,840` |
| 2 | The Mark | Bull, Fortune Teller, To the Moon | - | `5,472` |
| 3 | The Psychic | Juggler, Jolly Joker, Mystic Summit | Tarot Merchant | `3,900` |
| 4 | The Goad | Splash, Blue Joker, Swashbuckler | - | `6,600` |

### Peak-Hand Turn Snapshot (Turn `107`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `132.0 x 50.0 = 6600`
- **Jokers:** `Odd Todd, Fibonacci, Jolly Joker, Mystic Summit, Splash`
- **Vouchers:** `Tarot Merchant`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 3,384/7,500 | BestHand: 5,904
ACTIVE BLIND: Big Blind (7,500)
VOUCHERS (1): Tarot Merchant (Tarot cards appear 2x more frequently in shop)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [2] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [3] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [4] Splash - Every played card counts in scoring [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: The Chariot:
  [0] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] KH | [1] QC | [2] 10H | [3] 8D | [4] 5D | [5] 3H | [6] 3C | [7] 3D
DECK (20/52 left): S:7 H:5 C:5 D:3 | Ranks: A:1 K:1 Q:1 J:2 10:2 9:1 8:1 7:2 6:2 4:2 3:1 2:4
DECK MODS: Enh:Gold:1 | Special:[Gold Q:1]
HAND LEVELS: Pair Lv2(25x3,p:6), Straight Lv2(60x7,p:1), High Card Lv1(5x1,p:5), Flush Lv1(35x4,p:1), Four of a Kind Lv1(60x7,p:1), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: High Card (141 x 24 = 3,384)
HUD: selecting_hand | A4 | $8 | H:3 D:0 | 3,384/7,500 | Boss:The Goad | Jokers:Odd Todd,Fibonacci,Jolly Joker,Mystic Summit,Splash
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80046` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2457` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `82160c7a7952d5ba4f130ab2d60e15710b652ba05cedd17094c6c2a52ccb60e1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Riff-raff, Jolly Joker, Even Steven, To Do List, Walkie Talkie | - | `936` |
| 2 | The Goad | Half Joker, Smiley Face | Planet Merchant | `2,016` |
| 3 | - | - | - | `2,457` |

### Peak-Hand Turn Snapshot (Turn `73`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `91.0 x 27.0 = 2457`
- **Jokers:** `Even Steven, To Do List, Walkie Talkie, Half Joker, Smiley Face`
- **Vouchers:** `Planet Merchant`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 315/2,000 | BestHand: 2,016
ACTIVE BLIND: Small Blind (2,000)
VOUCHERS (1): Planet Merchant (Planet cards appear 2x more frequently in shop)
JOKERS (5/5):
  [0] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [1] To Do List (hand:Straight Flush) - Earn $4 if played hand matches active poker hand [sell:$2]
  [2] Walkie Talkie - Played 10 or 4 gives +10 Chips and +4 Mult when scored [sell:$2]
  [3] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [4] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (2/2) | LastTarot/Planet: Mars:
  [0] Uranus - Level up Two Pair (+20 Chips, +1 Mult) (targets:0) [sell:$1]
  [1] The World - Converts 1-3 selected cards to Spades (targets:1-3) [sell:$1]
HAND (8): [0] AC | [1] KH | [2] QH | [3] JD | [4] 10C | [5] 9H | [6] 2H | [7] 2C
DECK (19/55 left): S:4 H:4 C:5 D:6 | Ranks: A:1 K:2 Q:1 J:2 9:1 8:1 7:2 6:3 5:1 4:2 3:3
DECK MODS: Enh:Glass:1 | Seals:BlueSeal:1 | Special:[BlueSeal Glass 6:1]
HAND LEVELS: High Card Lv2(15x2,p:2), Four of a Kind Lv2(90x10,p:1), Three of a Kind Lv2(50x5,p:0), Two Pair Lv1(20x2,p:4), Pair Lv1(10x2,p:3), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (14 x 10 = 140)
HUD: selecting_hand | A3 | $4 | H:2 D:0 | 315/2,000 | Boss:The Wheel | Jokers:Even Steven,To Do List,Walkie Talkie,Half Joker,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80042` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1980` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `5f39b9ac5c4459d5fba015f6457983a64c7d7d5d0d31643667a5b8288b10efe9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Jolly Joker, Golden Joker, Ice Cream | - | `1,250` |
| 2 | The Goad | Hanging Chad, Oops! All 6s | Seed Money | `1,518` |
| 3 | The Head | Mad Joker | Planet Merchant | `1,980` |

### Peak-Hand Turn Snapshot (Turn `82`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `90.0 x 22.0 = 1980`
- **Jokers:** `Jolly Joker, Golden Joker, Hanging Chad, Oops! All 6s, Mad Joker`
- **Vouchers:** `Planet Merchant, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $7 (cap:$50) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/3,000 | BestHand: 1,518 | Odds: 2x
ACTIVE BLIND: Big Blind (3,000)
VOUCHERS (2): Planet Merchant (Planet cards appear 2x more frequently in shop), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Golden Joker - Earn $4 at end of round [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Oops! All 6s - Doubles all listed probabilities [sell:$2]
  [4] Mad Joker - +10 Mult if played hand contains a Two Pair [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KS | [1] 8C | [2] 8D | [3] 6H | [4] 6C | [5] 6D | [6] 2C | [7] 2D
DECK (22/50 left): S:4 H:7 C:4 D:7 | Ranks: A:4 K:3 J:1 10:2 9:1 7:4 5:2 4:2 3:2 2:1
DECK MODS: Enh:Bonus:1 | Special:[Bonus A:1]
HAND LEVELS: High Card Lv3(25x3,p:5), Pair Lv3(40x4,p:3), Two Pair Lv1(20x2,p:4), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:High Card
LAST PLAY: Two Pair (52 x 20 = 1,040)
HUD: selecting_hand | A3 | $7 | H:4 D:0 | 0/3,000 | Boss:The Head | Jokers:Jolly Joker,Golden Joker,Hanging Chad,Oops! All 6s,Mad Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80030` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1760` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `875f89e37f2b1bcb62ddddbbbf7b5d83a1687ce9956c85faecde1086b5f9e083`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Ride the Bus, Popcorn | - | `650` |
| 2 | The Goad | Golden Joker, Bloodstone, Hack | - | `1,760` |

### Peak-Hand Turn Snapshot (Turn `33`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `88.0 x 20.0 = 1760`
- **Jokers:** `Ride the Bus, Popcorn, Golden Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/800 | BestHand: 650
ACTIVE BLIND: Small Blind (800)
JOKERS (3/5):
  [0] Ride the Bus (now:+3M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [1] Popcorn (now:+16M) - +20 Mult, -4 Mult per round played [sell:$2]
  [2] Golden Joker - Earn $4 at end of round [sell:$3]
CONSUMABLES (0/2): none
HAND (8): [0] KS | [1] KH | [2] KC | [3] QD | [4] 9C | [5] 9D | [6] 8H | [7] 4H
DECK (26/52 left): S:8 H:6 C:5 D:7 | Ranks: A:4 K:1 Q:2 J:2 10:2 9:1 8:1 7:2 6:3 5:2 3:3 2:3
HAND LEVELS: Two Pair Lv1(20x2,p:3), Pair Lv1(10x2,p:2), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (26 x 25 = 650)
HUD: selecting_hand | A2 | $4 | H:4 D:0 | 0/800 | Boss:The Goad | Jokers:Ride the Bus,Popcorn,Golden Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80028` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1512` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `0b1488fe06727be2cc18175bdfb8c12d15eb3cb00a1cb2f6fa39c11658e5c864`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Odd Todd, Green Joker, Joker | - | `756` |
| 2 | The Manacle | Egg, Hack | - | `1,512` |
| 3 | - | - | - | `1,460` |

### Peak-Hand Turn Snapshot (Turn `38`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `168.0 x 9.0 = 1512`
- **Jokers:** `Odd Todd, Green Joker, Joker, Egg`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 375/800 | BestHand: 756
ACTIVE BLIND: Small Blind (800)
JOKERS (4/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Green Joker (now:+2M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Joker - +4 Mult [sell:$1]
  [3] Egg - Gains $3 of sell value at end of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] KS | [1] JD | [2] 9H | [3] 9C | [4] 3H | [5] 3C | [6] 2S | [7] 2D
DECK (16/52 left): S:2 H:3 C:5 D:6 | Ranks: A:2 Q:3 J:1 10:1 8:1 6:2 5:1 4:3 3:1 2:1
DECK MODS: Enh:Glass:1 | Special:[Glass Q:1]
HAND LEVELS: Straight Lv2(60x7,p:0), High Card Lv1(5x1,p:3), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:1), Pair Lv1(10x2,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (15 x 7 = 105)
HUD: selecting_hand | A2 | $1 | H:2 D:0 | 375/800 | Boss:The Manacle | Jokers:Odd Todd,Green Joker,Joker,Egg
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5]}}
</tool_call>
```


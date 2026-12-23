# Overseer-AI Compliance & High-Score Dossier: `cerebellum_3m_black10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.209000e+3` (log10: `3.717`)
- **Geometric Mean Best Hand:** `2.903591e+3` (mean log10: `3.463`)
- **Max Best Hand:** `14880` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `3.20` | **Max Ante:** `6`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS85009` | 4 | 6 | No | `14,880` | Yes | **PASS** | `f3c72bfdf571` |
| 2 | `BHS85002` | 4 | 5 | No | `10,560` | Yes | **PASS** | `003837fe7cab` |
| 3 | `BHS85008` | 4 | 2 | No | `6,175` | Yes | **PASS** | `00aef77642f2` |
| 4 | `BHS85000` | 4 | 4 | No | `6,093` | Yes | **PASS** | `e60976609a4f` |
| 5 | `BHS85006` | 4 | 3 | No | `6,006` | Yes | **PASS** | `ab0f705ec8b6` |

## 3.1 Run Detail: Seed `BHS85009` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `14880` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `f3c72bfdf571b7e4c00e9ae08434df4700ef1f6f453d54f8d99c4783340a959f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | DNA | - | `480` |
| 2 | The Wheel | Green Joker, Shoot the Moon, Business Card | - | `1,430` |
| 3 | The House | Riff-raff, Lusty Joker | - | `2,376` |
| 4 | The Mark | Abstract Joker, Golden Joker | - | `7,139` |
| 5 | The Psychic | Photograph | - | `14,182` |
| 6 | - | - | - | `14,880` |

### Peak-Hand Turn Snapshot (Turn `124`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `155.0 x 96.0 = 14880`
- **Jokers:** `DNA, Green Joker, Shoot the Moon, Business Card, Abstract Joker, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 21,282/36,000 | BestHand: 14,182
ACTIVE BLIND: Small Blind (36,000)
JOKERS (6/6):
  [0] DNA [Foil Eternal] - If first hand of round is 1 card, add permanent copy to deck and draw it [sell:$5]
  [1] Green Joker (now:+35M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Shoot the Moon [Eternal] - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Business Card [Neg] - Played face cards have 1 in 2 chance to give $2 when scored [sell:$4]
  [4] Abstract Joker [Eternal] - +3 Mult for each Joker card [sell:$2]
  [5] Photograph [Poly] - First played face card gives X2 Mult when scored [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] AS | [1] JS | [2] JC(Bonus) | [3] 7D | [4] 6D | [5] 5C | [6] 4C | [7] 2D
DECK (42/54 left): S:11 H:11 C:11 D:9 | Ranks: A:4 K:2 Q:4 J:3 10:3 9:4 8:5 7:3 6:3 5:3 4:3 3:2 2:3
DECK MODS: Enh:Glass:1,Bonus:1 | Seals:BlueSeal:1 | Special:[Glass A:1,BlueSeal A:1,Bonus J:1]
HAND LEVELS: Pair Lv4(55x5,p:16), Four of a Kind Lv3(120x13,p:0), High Card Lv2(15x2,p:6), Two Pair Lv1(20x2,p:11), Straight Lv1(30x4,p:4), Flush Lv1(35x4,p:3), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (111 x 87 = 9,657)
HUD: selecting_hand | A6 | $22 | H:2 D:4 | 21,282/36,000 | Boss:The Hook | Jokers:DNA,Green Joker,Shoot the Moon,Business Card,Abstract Joker,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 3, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS85002` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `10560` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `003837fe7cabf642765b06fb5074c2b3913d6b9882baee4ac1546fb68fa586e0`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Abstract Joker | - | `497` |
| 2 | The Needle | Hanging Chad, Walkie Talkie | - | `3,078` |
| 3 | The Head | Supernova, Banner | - | `4,785` |
| 4 | The House | Square Joker, Blue Joker | - | `10,560` |
| 5 | - | Brainstorm, Hologram | - | `9,792` |

### Peak-Hand Turn Snapshot (Turn `66`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `240.0 x 44.0 = 10560`
- **Jokers:** `Abstract Joker, Hanging Chad, Walkie Talkie, Supernova, Banner`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 5,400/8,000 | BestHand: 5,400
ACTIVE BLIND: Small Blind (8,000)
JOKERS (5/5):
  [0] Abstract Joker [Eternal] - +3 Mult for each Joker card [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Walkie Talkie - Played 10 or 4 gives +10 Chips and +4 Mult when scored [sell:$2]
  [3] Supernova [Eternal] - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Banner [Eternal] - +30 Chips for each remaining discard [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KH | [1] QD | [2] 10S | [3] 10C | [4] 7C | [5] 5C | [6] 4H | [7] 3D
DECK (42/52 left): S:12 H:11 C:9 D:10 | Ranks: A:4 K:3 Q:3 J:2 10:2 9:4 8:4 7:3 6:4 5:3 4:3 3:3 2:4
HAND LEVELS: Pair Lv3(40x4,p:8), High Card Lv2(15x2,p:3), Flush Lv1(35x4,p:7), Straight Lv1(30x4,p:2), Two Pair Lv1(20x2,p:2), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (200 x 27 = 5,400)
HUD: selecting_hand | A4 | $18 | H:3 D:4 | 5,400/8,000 | Boss:The House | Jokers:Abstract Joker,Hanging Chad,Walkie Talkie,Supernova,Banner
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS85008` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6175` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `00aef77642f24732edef631e03fe124b72f330e042df036b878a79e089694432`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Arrowhead | - | `508` |
| 2 | The Fish | Wrathful Joker, Square Joker, Lusty Joker | - | `6,175` |

### Peak-Hand Turn Snapshot (Turn `23`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `325.0 x 19.0 = 6175`
- **Jokers:** `Arrowhead, Wrathful Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/900 | BestHand: 508
ACTIVE BLIND: Small Blind (900)
JOKERS (2/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] KS | [1] JC | [2] 10S | [3] 9S | [4] 8C | [5] 6S | [6] 5S | [7] 2H
DECK (43/51 left): S:8 H:11 C:11 D:13 | Ranks: A:4 K:3 Q:4 J:3 10:3 9:2 8:3 7:4 6:3 5:3 4:4 3:4 2:3
HAND LEVELS: Full House Lv1(40x4,p:3), Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Full House
LAST PLAY: Three of a Kind (94 x 3 = 282)
HUD: selecting_hand | A2 | $8 | H:4 D:4 | 0/900 | Boss:The Fish | Jokers:Arrowhead,Wrathful Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS85000` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6093` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `e60976609a4fb2af1968c03269646b823fb8a3208ed929a73b613c6b33f70444`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Showman | - | `770` |
| 2 | The Head | Square Joker | - | `1,520` |
| 3 | The Club | Trading Card, Green Joker | - | `1,650` |
| 4 | The Wall | Ramen | - | `6,093` |

### Peak-Hand Turn Snapshot (Turn `80`, Ante `4`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Full House` -> `125.0 x 48.75 = 6093`
- **Jokers:** `Showman, Square Joker, Trading Card, Green Joker, Ramen`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $23 (cap:$25) | Hands: 1 Discards: 3 HandSize: 8 | Score: 16,395/32,000 | BestHand: 5,691
ACTIVE BLIND: The Wall (32,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Showman [Holo Eternal] - Joker, Tarot, Planet, and Spectral cards may appear multiple times [sell:$4]
  [1] Square Joker [Eternal] (now:+56C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$2]
  [2] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
  [3] Green Joker [Eternal] (now:+10M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [4] Ramen (now:x1.95M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] QS | [1] QD | [2] 8D | [3] 5C | [4] 4H | [5] 3S | [6] 3C | [7] 3D
DECK (26/50 left): S:6 H:7 C:6 D:7 | Ranks: A:2 K:2 Q:2 J:2 10:3 9:2 8:3 7:1 6:1 5:1 4:2 3:1 2:4
HAND LEVELS: Flush Lv3(65x8,p:1), Two Pair Lv2(40x3,p:16), High Card Lv2(15x2,p:2), Full House Lv1(40x4,p:4), Pair Lv1(10x2,p:4), Three of a Kind Lv1(30x3,p:3), Straight Lv1(30x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (122 x 44.9 = 5,471)
HUD: selecting_hand | A4 | $23 | H:1 D:3 | 16,395/32,000 | Boss:The Wall | Jokers:Showman,Square Joker,Trading Card,Green Joker,Ramen
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[2, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS85006` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6006` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `ab0f705ec8b6cf944771f4cb83aa2f2fcab0ddd8d5c883ba12c50f199892d978`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Shoot the Moon | - | `728` |
| 2 | The House | Popcorn, Business Card, Card Sharp | - | `3,520` |
| 3 | The Eye | Ice Cream, Supernova | - | `6,006` |

### Peak-Hand Turn Snapshot (Turn `33`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `182.0 x 33.0 = 6006`
- **Jokers:** `Shoot the Moon, Popcorn, Business Card, Card Sharp, Ice Cream`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/2,600 | BestHand: 3,520
ACTIVE BLIND: Small Blind (2,600)
JOKERS (5/5):
  [0] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [1] Popcorn [Foil] (now:+8M) - +20 Mult, -4 Mult per round played [sell:$3]
  [2] Business Card - Played face cards have 1 in 2 chance to give $2 when scored [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Ice Cream [Holo] (now:+100C) - +100 Chips, -5 Chips per hand played [sell:$4]
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] AC | [2] QH | [3] 10C | [4] 7C | [5] 4H | [6] 3H | [7] 3D
DECK (46/54 left): S:12 H:12 C:10 D:12 | Ranks: A:2 K:4 Q:5 J:4 10:3 9:4 8:4 7:3 6:4 5:4 4:3 3:2 2:4
HAND LEVELS: High Card Lv1(5x1,p:3), Pair Lv1(10x2,p:3), Straight Lv1(30x4,p:2), Four of a Kind Lv1(60x7,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (61 x 39 = 2,379)
HUD: selecting_hand | A3 | $7 | H:4 D:4 | 0/2,600 | Boss:The Eye | Jokers:Shoot the Moon,Popcorn,Business Card,Card Sharp,Ice Cream
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


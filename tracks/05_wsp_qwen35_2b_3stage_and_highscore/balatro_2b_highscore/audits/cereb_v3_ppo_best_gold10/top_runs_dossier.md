# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_best_gold10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.646100e+3` (log10: `3.423`)
- **Geometric Mean Best Hand:** `1.259945e+3` (mean log10: `3.100`)
- **Max Best Hand:** `10692` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `2.60` | **Max Ante:** `5`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS86008` | 8 | 4 | No | `10,692` | Yes | **PASS** | `149502c87f94` |
| 2 | `BHS86000` | 8 | 5 | No | `5,890` | Yes | **PASS** | `db1757c720ac` |
| 3 | `BHS86009` | 8 | 3 | No | `2,976` | Yes | **PASS** | `dd7e676671d3` |
| 4 | `BHS86006` | 8 | 3 | No | `2,584` | Yes | **PASS** | `010d757cfba9` |
| 5 | `BHS86005` | 8 | 2 | No | `1,740` | Yes | **PASS** | `e66afae8aead` |

## 3.1 Run Detail: Seed `BHS86008` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `10692` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `149502c87f94e9346e9dd285e577a605e33e45a117bf2ff1a684ec703cc37620`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Arrowhead | - | `1,312` |
| 2 | The Wheel | Banner, Misprint | - | `4,056` |
| 3 | The Needle | Fortune Teller, Abstract Joker | - | `9,184` |
| 4 | The Flint | Scholar | - | `10,692` |

### Peak-Hand Turn Snapshot (Turn `57`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Straight` -> `396.0 x 27.0 = 10692`
- **Jokers:** `Arrowhead, Banner, Fortune Teller, Abstract Joker, Scholar`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/13,500 | BestHand: 9,184
ACTIVE BLIND: Big Blind (13,500)
JOKERS (5/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Banner - +30 Chips for each remaining discard [sell:$2]
  [2] Fortune Teller - +1 Mult per Tarot card used this run [sell:$3]
  [3] Abstract Joker [Rental] - +3 Mult for each Joker card [sell:$1]
  [4] Scholar [Foil Rental] - Played Aces give +20 Chips and +4 Mult when scored [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS(RedSeal) | [1] KH | [2] 9H | [3] 5S | [4] 4C | [5] 3H | [6] 3D | [7] 2D
DECK (44/52 left): S:11 H:10 C:12 D:11 | Ranks: A:3 K:3 Q:4 J:4 10:4 9:3 8:4 7:4 6:4 5:3 4:3 3:2 2:3
HAND LEVELS: Two Pair Lv2(40x3,p:4), Pair Lv2(25x3,p:1), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:2), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Straight (260 x 19 = 4,940)
HUD: selecting_hand | A4 | $10 | H:4 D:3 | 0/13,500 | Boss:The Flint | Jokers:Arrowhead,Banner,Fortune Teller,Abstract Joker,Scholar
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,3,4,5,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS86000` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5890` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `db1757c720aced222c0f297aed5c3b4d1086bae556f237c8ecc39bfd9321bd4e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Brainstorm, Droll Joker | - | `1,008` |
| 2 | The Fish | Shoot the Moon, Even Steven | - | `1,914` |
| 3 | The Club | Photograph, Blue Joker | - | `2,880` |
| 4 | The Water | Gros Michel | Clearance Sale | `5,890` |
| 5 | - | - | - | `5,472` |

### Peak-Hand Turn Snapshot (Turn `89`, Ante `4`)
- **Blind:** `The Water` (`bl_water`) | **Score Breakdown:** `Straight` -> `155.0 x 38.0 = 5890`
- **Jokers:** `Gros Michel, Blue Joker, Droll Joker, Photograph, Brainstorm`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 4 R12 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 9,756/18,000 | BestHand: 5,334
ACTIVE BLIND: The Water (18,000): Start with 0 discards
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Gros Michel [Rental] - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$1]
  [1] Blue Joker [Rental] - +2 Chips for each remaining card in deck [sell:$1]
  [2] Droll Joker [Eternal] - +10 Mult if played hand contains a Flush [sell:$1]
  [3] Photograph [Rental] - First played face card gives X2 Mult when scored [sell:$1]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AH | [1] KS | [2] QH | [3] JH | [4] 10C | [5] 5S | [6] 4H | [7] 3S
DECK (37/52 left): S:9 H:8 C:9 D:11 | Ranks: A:3 K:3 Q:1 J:3 10:3 9:2 8:1 7:4 6:4 5:3 4:3 3:3 2:4
HAND LEVELS: Two Pair Lv2(40x3,p:14), High Card Lv2(15x2,p:1), Flush Lv1(35x4,p:4), Three of a Kind Lv1(30x3,p:3), Full House Lv1(40x4,p:2), Pair Lv1(10x2,p:2), Straight Lv1(30x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Three of a Kind (134 x 33 = 4,422)
HUD: selecting_hand | A4 | $0 | H:2 D:0 | 9,756/18,000 | Boss:The Water | Jokers:Gros Michel,Blue Joker,Droll Joker,Photograph,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS86009` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2976` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `dd7e676671d395aafda1d0fedf51a200403aad8b0d068510e8e25a30914dad25`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Supernova, Arrowhead | - | `474` |
| 2 | The Needle | Shoot the Moon, Smiley Face | - | `2,337` |
| 3 | - | - | - | `2,976` |

### Peak-Hand Turn Snapshot (Turn `31`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `124.0 x 24.0 = 2976`
- **Jokers:** `Supernova, Arrowhead, Shoot the Moon, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 3 HandSize: 8 | Score: 2,736/3,200 | BestHand: 2,736
ACTIVE BLIND: Small Blind (3,200)
JOKERS (4/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Arrowhead [Perish:1 Rental] - Played Spades give +50 Chips when scored [sell:$1]
  [2] Shoot the Moon [Eternal Rental] - Each Queen held in hand gives +13 Mult [sell:$1]
  [3] Smiley Face [Perish:4 Rental] - Played face cards give +5 Mult when scored [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] QH | [1] JD | [2] 10C | [3] 9C | [4] 8S | [5] 7C | [6] 6D | [7] 4C
DECK (40/52 left): S:10 H:11 C:9 D:10 | Ranks: A:4 K:4 Q:3 J:3 10:1 9:3 8:3 7:3 6:3 5:4 4:3 3:4 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:4), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:2), Straight Lv1(30x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (144 x 19 = 2,736)
HUD: selecting_hand | A3 | $3 | H:3 D:3 | 2,736/3,200 | Boss:The Pillar | Jokers:Supernova,Arrowhead,Shoot the Moon,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS86006` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2584` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `010d757cfba93e46f8ec87c8d682621ba2ea5bad412b0bb6beff075ddbe15675`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Scary Face, Wrathful Joker | - | `535` |
| 2 | The Wheel | Square Joker, Greedy Joker, Ice Cream | - | `2,584` |
| 3 | The House | - | - | `2,058` |

### Peak-Hand Turn Snapshot (Turn `24`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `136.0 x 19.0 = 2584`
- **Jokers:** `Scary Face, Wrathful Joker, Square Joker, Greedy Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/1,500 | BestHand: 900
ACTIVE BLIND: Big Blind (1,500)
JOKERS (4/5):
  [0] Scary Face [Perish:2] - Played face cards give +30 Chips when scored [sell:$2]
  [1] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
  [2] Square Joker [Rental] - Gains +4 Chips if played hand has exactly 4 cards [sell:$1]
  [3] Greedy Joker - Played Diamonds give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] KD | [1] QD | [2] 10S | [3] 10H | [4] 10D | [5] 6H | [6] 6D | [7] 5D
DECK (40/52 left): S:11 H:11 C:11 D:7 | Ranks: A:4 K:2 Q:2 J:4 10:1 9:4 8:4 7:4 6:2 5:3 4:2 3:4 2:4
HAND LEVELS: Two Pair Lv1(20x2,p:4), Three of a Kind Lv1(30x3,p:2), Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1) | MostPlayed:Two Pair
LAST PLAY: Flush (99 x 4 = 396)
HUD: selecting_hand | A2 | $3 | H:4 D:2 | 0/1,500 | Boss:The Wheel | Jokers:Scary Face,Wrathful Joker,Square Joker,Greedy Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS86005` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1740` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `e66afae8aead981e003665285fcfed1bf517ce3133dbe2df759d9e4e0fd2af94`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Droll Joker, Green Joker | - | `924` |
| 2 | The Wall | Bloodstone, Clever Joker | - | `1,740` |

### Peak-Hand Turn Snapshot (Turn `28`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `87.0 x 20.0 = 1740`
- **Jokers:** `Droll Joker, Green Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/1,500 | BestHand: 924
ACTIVE BLIND: Big Blind (1,500)
JOKERS (2/5):
  [0] Droll Joker [Perish:2] - +10 Mult if played hand contains a Flush [sell:$2]
  [1] Green Joker (now:+3M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AC | [1] QS | [2] JD | [3] 10D | [4] 8D | [5] 6D | [6] 3D | [7] 2D
DECK (40/52 left): S:11 H:12 C:10 D:7 | Ranks: A:3 K:3 Q:3 J:2 10:2 9:3 8:3 7:4 6:3 5:4 4:4 3:3 2:3
HAND LEVELS: Flush Lv2(50x6,p:1), Two Pair Lv2(40x3,p:0), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2), Straight Lv1(30x4,p:1) | MostPlayed:Full House
LAST PLAY: Three of a Kind (48 x 7 = 336)
HUD: selecting_hand | A2 | $15 | H:4 D:2 | 0/1,500 | Boss:The Wall | Jokers:Droll Joker,Green Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```


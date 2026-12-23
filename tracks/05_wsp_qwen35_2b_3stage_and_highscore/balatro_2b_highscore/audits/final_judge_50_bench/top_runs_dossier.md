# Overseer-AI Compliance & High-Score Dossier: `final_judge_50_bench`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.465200e+2` (log10: `2.540`)
- **Geometric Mean Best Hand:** `1.681290e+2` (mean log10: `2.226`)
- **Max Best Hand:** `3120` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/50) | **Mean Ante:** `1.20` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH15` | 1 | 3 | No | `3,120` | No | **PASS** | `106f9bb76237` |
| 2 | `BENCH22` | 1 | 2 | No | `1,980` | Yes | **PASS** | `d5544ccbb029` |
| 3 | `BENCH29` | 1 | 2 | No | `1,050` | Yes | **PASS** | `f27cb01e5737` |
| 4 | `BENCH44` | 1 | 2 | No | `1,044` | Yes | **PASS** | `61fb373597db` |
| 5 | `BENCH27` | 1 | 2 | No | `759` | Yes | **PASS** | `55556fea58a4` |

## 3.1 Run Detail: Seed `BENCH15` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3120` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `106f9bb76237d6f503deeb6117f53e208758e62beea244d5ca2e06f04736258c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Fortune Teller, Ice Cream | - | `464` |
| 2 | The Goad | Green Joker, Half Joker, Four Fingers | - | `3,120` |
| 3 | The Pillar | - | - | `2,604` |

### Peak-Hand Turn Snapshot (Turn `100`, Ante `2`)
- **Blind:** `The Goad` (`bl_goad`) | **Score Breakdown:** `Pair` -> `120.0 x 26.0 = 3120`
- **Jokers:** `Fortune Teller, Ice Cream, Green Joker, Half Joker, Four Fingers`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 859/1,600 | BestHand: 1,330
ACTIVE BLIND: The Goad (1,600): All Spade cards are debuffed
JOKERS (5/5):
  [0] Fortune Teller [Foil] - +1 Mult per Tarot card used this run [sell:$4]
  [1] Ice Cream (now:+50C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [2] Green Joker (now:+2M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [4] Four Fingers - Flushes and Straights can be made with 4 cards [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Temperance:
  [0] Death - Select 2 cards: converts the left card into the right card (targets:2) [sell:$1]
HAND (8): [0] KS(DEBUFF) | [1] KC | [2] QH | [3] 8H | [4] 6S(DEBUFF) | [5] 3D | [6] 2S(DEBUFF) | [7] 2C
DECK (17/52 left): S:6 H:3 C:2 D:6 | Ranks: A:1 10:2 9:2 8:1 7:4 6:2 5:2 3:1 2:2
HAND LEVELS: High Card Lv1(5x1,p:5), Pair Lv1(10x2,p:4), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: High Card (121 x 4 = 484)
HUD: selecting_hand | A2 | $0 | H:2 D:0 | 859/1,600 | Boss:The Goad | Jokers:Fortune Teller,Ice Cream,Green Joker,Half Joker,Four Fingers
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH22` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1980` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `d5544ccbb029f0eeba7b340f910b5ef40f824e8d245fc94c5feda32c6f762cb8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Mystic Summit, Faceless Joker | - | `1,980` |
| 2 | The Psychic | Scholar, Business Card, Half Joker, Baron | Magic Trick | `1,800` |

### Peak-Hand Turn Snapshot (Turn `15`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `60.0 x 33.0 = 1980`
- **Jokers:** `Smiley Face, Mystic Summit`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 300
ACTIVE BLIND: Big Blind (450)
JOKERS (2/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [1] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] KS | [1] KH | [2] KD | [3] JD | [4] 8H | [5] 6C | [6] 5C | [7] 5D
DECK (26/52 left): S:7 H:7 C:5 D:7 | Ranks: A:2 Q:2 J:1 10:3 9:2 8:3 7:2 6:3 4:4 3:2 2:2
HAND LEVELS: Flush Lv1(35x4,p:1) | MostPlayed:High Card
LAST PLAY: Flush (75 x 4 = 300)
HUD: selecting_hand | A1 | $2 | H:4 D:0 | 0/450 | Boss:The Hook | Jokers:Smiley Face,Mystic Summit
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH29` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1050` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `f27cb01e5737930130c2fb3d6ba47f87440e666d04e4261e5bb72088dbc336f4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Sly Joker, Droll Joker, Ride the Bus | - | `1,050` |
| 2 | - | Square Joker, Clever Joker | - | `576` |

### Peak-Hand Turn Snapshot (Turn `17`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `75.0 x 14.0 = 1050`
- **Jokers:** `Sly Joker, Droll Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 420/450 | BestHand: 248
ACTIVE BLIND: Big Blind (450)
JOKERS (2/5):
  [0] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [1] Droll Joker - +10 Mult if played hand contains a Flush [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] KH | [2] QC | [3] 8H | [4] 7H | [5] 6D | [6] 4H | [7] 2D
DECK (17/52 left): S:7 H:2 C:4 D:4 | Ranks: K:1 Q:2 J:1 9:2 8:1 7:2 6:1 5:2 4:2 3:1 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:3), Flush Lv1(35x4,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (102 x 2 = 204)
HUD: selecting_hand | A1 | $2 | H:2 D:0 | 420/450 | Boss:The Window | Jokers:Sly Joker,Droll Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH44` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1044` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `61fb373597dbb22e0d481322abc9cdafda1daeca311dbd664ffd5d37758500ab`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Supernova, Greedy Joker, Wrathful Joker | - | `726` |
| 2 | - | Delayed Gratification, Golden Joker | - | `1,044` |

### Peak-Hand Turn Snapshot (Turn `33`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `58.0 x 18.0 = 1044`
- **Jokers:** `Supernova, Greedy Joker, Wrathful Joker, Delayed Gratification`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 64/800 | BestHand: 726
ACTIVE BLIND: Small Blind (800)
JOKERS (4/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Greedy Joker - Played Diamonds give +3 Mult when scored [sell:$2]
  [2] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
  [3] Delayed Gratification - Earn $2 per discard if no discards used by end of round [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] JD | [1] 9C | [2] 6S | [3] 6D | [4] 5C | [5] 2S | [6] 2H | [7] 2D
DECK (22/52 left): S:8 H:4 C:3 D:7 | Ranks: A:3 K:1 J:1 10:3 9:3 8:2 7:3 5:1 4:2 3:2 2:1
HAND LEVELS: Pair Lv1(10x2,p:2), Four of a Kind Lv1(60x7,p:1), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Four of a Kind
LAST PLAY: Pair (16 x 4 = 64)
HUD: selecting_hand | A2 | $4 | H:3 D:0 | 64/800 | Boss:The Manacle | Jokers:Supernova,Greedy Joker,Wrathful Joker,Delayed Gratification
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,5,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH27` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `759` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `55556fea58a48b8e508ab3d2e88f26bbe2066a12936d6e04294bcc32fb9d0ff6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Raised Fist | - | `759` |
| 2 | - | Mail-In Rebate | - | `312` |

### Peak-Hand Turn Snapshot (Turn `26`, Ante `1`)
- **Blind:** `The Club` (`bl_club`) | **Score Breakdown:** `Four of a Kind` -> `69.0 x 11.0 = 759`
- **Jokers:** `Raised Fist`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/600 | BestHand: 441
ACTIVE BLIND: The Club (600): All Club cards are debuffed
JOKERS (1/5):
  [0] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Saturn: none
HAND (8): [0] 5D | [1] 4H | [2] 3S | [3] 3H | [4] 3C(DEBUFF) | [5] 3D | [6] 2S | [7] 2D
DECK (26/52 left): S:3 H:5 C:10 D:8 | Ranks: A:3 K:3 Q:1 J:3 10:3 9:3 8:2 7:2 6:3 4:1 2:2
HAND LEVELS: Straight Lv2(60x7,p:0), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:2), Pair Lv1(10x2,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Three of a Kind (63 x 7 = 441)
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/600 | Boss:The Club | Jokers:Raised Fist
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```


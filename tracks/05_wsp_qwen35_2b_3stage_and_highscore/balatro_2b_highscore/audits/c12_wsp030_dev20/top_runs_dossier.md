# Overseer-AI Compliance & High-Score Dossier: `c12_wsp030_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.124500e+2` (log10: `2.495`)
- **Geometric Mean Best Hand:** `1.887361e+2` (mean log10: `2.276`)
- **Max Best Hand:** `1736` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.15` | **Max Ante:** `2`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70013` | 1 | 2 | No | `1,736` | Yes | **PASS** | `078187b73742` |
| 2 | `BHS70004` | 1 | 2 | No | `780` | Yes | **PASS** | `6f1f8a7dc71f` |
| 3 | `BHS70015` | 1 | 1 | No | `728` | Yes | **PASS** | `49ab311b4375` |
| 4 | `BHS70002` | 1 | 2 | No | `720` | Yes | **PASS** | `11edca8e9f82` |
| 5 | `BHS70008` | 1 | 1 | No | `324` | Yes | **PASS** | `0f487240e7f1` |

## 3.1 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1736` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `078187b737422da3284571fa74dd5f24245f9360d916af9cb35608dc8514ba04`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Splash, Shoot the Moon | - | `624` |
| 2 | The Window | Scholar, Faceless Joker, Zany Joker | - | `1,736` |

### Peak-Hand Turn Snapshot (Turn `36`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `62.0 x 28.0 = 1736`
- **Jokers:** `Splash, Shoot the Moon, Scholar`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/800 | BestHand: 624
ACTIVE BLIND: Small Blind (800)
JOKERS (3/5):
  [0] Splash - Every played card counts in scoring [sell:$1]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [2] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KS | [1] KH | [2] QS | [3] QD | [4] 10C | [5] 8S | [6] 7S | [7] 7H
DECK (25/52 left): S:8 H:6 C:6 D:5 | Ranks: A:2 K:2 J:2 10:1 9:2 7:2 6:4 5:2 4:1 3:3 2:4
HAND LEVELS: Pair Lv2(25x3,p:1), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:2), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Three of a Kind (39 x 16 = 624)
HUD: selecting_hand | A2 | $4 | H:4 D:0 | 0/800 | Boss:The Window | Jokers:Splash,Shoot the Moon,Scholar
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `780` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `6f1f8a7dc71f63de03a837d7aba54263b49d6aa15298630d519b1e7505b3fc56`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar, Abstract Joker, Shoot the Moon | - | `780` |
| 2 | The Goad | Even Steven, Credit Card | - | `660` |

### Peak-Hand Turn Snapshot (Turn `17`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `78.0 x 10.0 = 780`
- **Jokers:** `Scholar, Abstract Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 292
ACTIVE BLIND: Big Blind (450)
JOKERS (2/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] KS | [1] KH | [2] KC | [3] JC | [4] 9D | [5] 4S | [6] 4H | [7] 2D
DECK (25/52 left): S:8 H:4 C:5 D:8 | Ranks: A:2 K:1 Q:2 J:2 10:2 9:2 8:2 7:3 6:3 5:1 4:1 3:2 2:2
HAND LEVELS: Pair Lv1(10x2,p:2), Flush Lv1(35x4,p:1) | MostPlayed:High Card
LAST PLAY: Flush (73 x 4 = 292)
HUD: selecting_hand | A1 | $0 | H:4 D:0 | 0/450 | Boss:The Window | Jokers:Scholar,Abstract Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `728` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `49ab311b4375409ac6b9367e1911ba3629796aeffe2d6d2a19daa493494a9ec9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Dusk | - | `728` |

### Peak-Hand Turn Snapshot (Turn `5`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Four of a Kind` -> `104.0 x 7.0 = 728`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] AH | [2] AC | [3] AD | [4] JD | [5] 10D | [6] 6C | [7] 2C
DECK (27/52 left): S:8 H:7 C:7 D:5 | Ranks: K:3 Q:3 J:2 9:2 8:3 7:3 6:2 5:2 4:2 3:2 2:3
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `720` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `11edca8e9f82f9c08088e08654dda89294d5ab4f43213811971c31cfb2ec258e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Even Steven, Merry Andy | - | `700` |
| 2 | - | Sixth Sense | - | `720` |

### Peak-Hand Turn Snapshot (Turn `43`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `40.0 x 18.0 = 720`
- **Jokers:** `Even Steven, Merry Andy, Sixth Sense`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 3 Discards: 0 HandSize: 7 | Score: 15/800 | BestHand: 700
ACTIVE BLIND: Small Blind (800)
JOKERS (3/5):
  [0] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [1] Merry Andy - +3 discards each round, -1 hand size [sell:$3]
  [2] Sixth Sense - If first hand of round is a single 6, destroy it and create a Spectral [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (7): [0] AC | [1] KH | [2] 8S | [3] 8H | [4] 4H | [5] 2S | [6] 2C
DECK (8/52 left): S:2 H:3 C:2 D:1 | Ranks: J:2 10:1 9:2 6:1 5:1 2:1
HAND LEVELS: Flush Lv1(35x4,p:1), Four of a Kind Lv1(60x7,p:1), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Four of a Kind
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A2 | $0 | H:3 D:0 | 15/800 | Boss:The Manacle | Jokers:Even Steven,Merry Andy,Sixth Sense
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `324` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `0f487240e7f17de289bf9ef50b3aa5f7dea3ac903aade99b2696e57371dd089a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Chaos the Clown | - | `324` |

### Peak-Hand Turn Snapshot (Turn `8`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `81.0 x 4.0 = 324`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 148/300 | BestHand: 52
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] KD | [2] QH | [3] JS | [4] 10H | [5] 6D | [6] 4C | [7] 2C
DECK (17/52 left): S:2 H:3 C:7 D:5 | Ranks: A:1 K:2 Q:2 J:3 10:2 9:1 8:2 6:1 5:1 3:1 2:1
HAND LEVELS: Pair Lv1(10x2,p:3) | MostPlayed:High Card
LAST PLAY: Pair (24 x 2 = 48)
HUD: selecting_hand | A1 | $4 | H:1 D:0 | 148/300 | Boss:The Hook | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```


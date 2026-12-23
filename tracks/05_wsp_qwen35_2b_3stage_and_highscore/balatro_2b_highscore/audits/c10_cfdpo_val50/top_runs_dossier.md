# Overseer-AI Compliance & High-Score Dossier: `c10_cfdpo_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.195600e+2` (log10: `2.623`)
- **Geometric Mean Best Hand:** `1.591117e+2` (mean log10: `2.202`)
- **Max Best Hand:** `6720` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/50) | **Mean Ante:** `1.08` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80019` | 1 | 3 | No | `6,720` | Yes | **PASS** | `09794cee7c00` |
| 2 | `BHS80044` | 1 | 2 | No | `5,550` | Yes | **PASS** | `8b26ba18d89e` |
| 3 | `BHS80030` | 1 | 2 | No | `960` | Yes | **PASS** | `2daf4f2724b6` |
| 4 | `BHS80022` | 1 | 1 | No | `564` | Yes | **PASS** | `d5c35bc37629` |
| 5 | `BHS80017` | 1 | 1 | No | `396` | Yes | **PASS** | `2f1bbb940444` |

## 3.1 Run Detail: Seed `BHS80019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6720` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `09794cee7c00f050ce71782a5aa829d706664c55a0909fb83294e064a3d1c1d1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Gros Michel, Joker Stencil | - | `1,800` |
| 2 | The Fish | Smiley Face, Hiker, Wrathful Joker | - | `6,720` |
| 3 | The Head | Shoot the Moon | - | `1,860` |

### Peak-Hand Turn Snapshot (Turn `32`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `60.0 x 112.0 = 6720`
- **Jokers:** `Joker Stencil, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/800 | BestHand: 1,800
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Joker Stencil [Holo] (now:x4M) - X1 Mult for each empty Joker slot (Joker Stencil included) [sell:$5]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Judgement: none
HAND (8): [0] AD | [1] KS | [2] KH | [3] KC | [4] 10D | [5] 9S | [6] 6H | [7] 4H
DECK (26/52 left): S:5 H:8 C:9 D:4 | Ranks: A:3 K:1 Q:4 J:2 10:2 9:1 8:2 7:2 5:2 4:1 3:4 2:2
HAND LEVELS: Pair Lv1(10x2,p:3), Two Pair Lv1(20x2,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (30 x 60 = 1,800)
HUD: selecting_hand | A2 | $4 | H:4 D:0 | 0/800 | Boss:The Fish | Jokers:Joker Stencil,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80044` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5550` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `8b26ba18d89ef26a246f9f239d218c0cb31e94ef32ac179add13501eff89db14`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Arrowhead, Chaos the Clown | - | `1,300` |
| 2 | The Needle | Green Joker, Misprint, Midas Mask | - | `5,550` |

### Peak-Hand Turn Snapshot (Turn `44`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Four of a Kind` -> `150.0 x 37.0 = 5550`
- **Jokers:** `Arrowhead, Chaos the Clown, Green Joker, Misprint, Midas Mask`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/1,200 | BestHand: 3,196
ACTIVE BLIND: Big Blind (1,200)
JOKERS (5/5):
  [0] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [1] Chaos the Clown - 1 free Reroll per shop [sell:$2]
  [2] Green Joker - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Misprint [Holo] - +0 to +23 Mult [sell:$3]
  [4] Midas Mask - All played face cards become Gold cards when scored [sell:$3]
CONSUMABLES (0/2): none
HAND (8): [0] KS | [1] KH | [2] KC | [3] KD | [4] JC | [5] 8S | [6] 5S | [7] 5H
DECK (26/52 left): S:5 H:8 C:6 D:7 | Ranks: A:4 Q:3 J:2 10:1 9:2 8:2 7:2 6:1 5:2 4:2 3:3 2:2
HAND LEVELS: Flush Lv1(35x4,p:3), High Card Lv1(5x1,p:2), Full House Lv1(40x4,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Flush
LAST PLAY: Two Pair (94 x 34 = 3,196)
HUD: selecting_hand | A2 | $2 | H:4 D:0 | 0/1,200 | Boss:The Needle | Jokers:Arrowhead,Chaos the Clown,Green Joker,Misprint,Midas Mask
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80030` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `960` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `2daf4f2724b6a86763d5bf6165143b8b0053b786ffb858778a9181234a315f91`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Sly Joker, Luchador, Wily Joker | - | `576` |
| 2 | - | Golden Joker, Bloodstone | - | `960` |

### Peak-Hand Turn Snapshot (Turn `38`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `240.0 x 4.0 = 960`
- **Jokers:** `Sly Joker, Luchador, Wily Joker, Golden Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 216/800 | BestHand: 576
ACTIVE BLIND: Small Blind (800)
JOKERS (4/5):
  [0] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [1] Luchador - Sell this card to disable current Boss Blind [sell:$2]
  [2] Wily Joker - +100 Chips if played hand contains a Three of a Kind [sell:$2]
  [3] Golden Joker - Earn $4 at end of round [sell:$3]
CONSUMABLES (0/2): none
HAND (8): [0] KS | [1] KD | [2] QS | [3] QH | [4] QD | [5] 8H | [6] 4H | [7] 2H
DECK (23/52 left): S:7 H:5 C:5 D:6 | Ranks: A:4 Q:1 J:2 10:2 9:1 8:1 7:2 6:3 5:2 3:3 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:4), Pair Lv1(10x2,p:3), Flush Lv1(35x4,p:1), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (108 x 2 = 216)
HUD: selecting_hand | A2 | $2 | H:3 D:0 | 216/800 | Boss:The Goad | Jokers:Sly Joker,Luchador,Wily Joker,Golden Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80022` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `564` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `d5c35bc376297a20df72e31e0aca04936bd16685e4bcdf1d9bc8b6f5bb0c291a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Droll Joker, Scary Face | - | `564` |

### Peak-Hand Turn Snapshot (Turn `16`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `94.0 x 6.0 = 564`
- **Jokers:** `Droll Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 296
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Droll Joker - +10 Mult if played hand contains a Flush [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Earth: none
HAND (8): [0] QD | [1] JH | [2] JD | [3] 7D | [4] 6S | [5] 3H | [6] 3C | [7] 3D
DECK (26/52 left): S:4 H:8 C:7 D:7 | Ranks: A:2 K:4 10:3 9:2 8:3 7:3 6:2 5:2 4:1 2:4
HAND LEVELS: Full House Lv2(65x6,p:0), Pair Lv1(10x2,p:1), Straight Lv1(30x4,p:1) | MostPlayed:High Card
LAST PLAY: Straight (74 x 4 = 296)
HUD: selecting_hand | A1 | $2 | H:4 D:0 | 0/450 | Boss:The Club | Jokers:Droll Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `396` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `2f1bbb94044412b5b79ba664abe8aadb9d700917ffeb2bfaa8989c6e12a68e97`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Mail-In Rebate, Fortune Teller, Hack, Shoot the Moon | - | `396` |

### Peak-Hand Turn Snapshot (Turn `15`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `66.0 x 6.0 = 396`
- **Jokers:** `Mail-In Rebate, Fortune Teller`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 304
ACTIVE BLIND: Big Blind (450)
JOKERS (2/5):
  [0] Mail-In Rebate (target:5) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Fortune Teller [Poly] - +1 Mult per Tarot card used this run [sell:$5]
CONSUMABLES (0/2): none
HAND (8): [0] QH | [1] QD | [2] JC | [3] 10S | [4] 3D | [5] 2S | [6] 2C | [7] 2D
DECK (27/52 left): S:7 H:9 C:5 D:6 | Ranks: A:4 K:1 J:1 10:1 9:2 8:3 7:4 6:3 5:2 4:4 3:1 2:1
HAND LEVELS: Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: Full House (76 x 4 = 304)
HUD: selecting_hand | A1 | $12 | H:4 D:0 | 0/450 | Boss:The Head | Jokers:Mail-In Rebate,Fortune Teller
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,6,7]}}
</tool_call>
```


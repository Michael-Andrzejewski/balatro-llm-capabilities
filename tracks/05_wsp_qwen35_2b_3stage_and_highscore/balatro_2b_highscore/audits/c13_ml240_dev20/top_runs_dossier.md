# Overseer-AI Compliance & High-Score Dossier: `c13_ml240_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.406500e+2` (log10: `2.532`)
- **Geometric Mean Best Hand:** `1.674134e+2` (mean log10: `2.224`)
- **Max Best Hand:** `2137` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.15` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70004` | 1 | 3 | No | `2,137` | Yes | **PASS** | `5515890de21e` |
| 2 | `BHS70001` | 1 | 2 | No | `1,200` | Yes | **PASS** | `8b50171526ad` |
| 3 | `BHS70013` | 1 | 1 | No | `1,080` | Yes | **PASS** | `0a39e0148810` |
| 4 | `BHS70012` | 1 | 1 | No | `328` | Yes | **PASS** | `8f62f168b193` |
| 5 | `BHS70018` | 1 | 1 | No | `288` | Yes | **PASS** | `c0dfbc0e258d` |

## 3.1 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2137` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `5515890de21e38b42077b4655f309b16328e10c4f9efdfc386ca880927593c58`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar, Abstract Joker, Shoot the Moon | - | `504` |
| 2 | The Goad | Even Steven, Scary Face | - | `2,137` |
| 3 | - | - | - | `1,080` |

### Peak-Hand Turn Snapshot (Turn `31`, Ante `2`)
- **Blind:** `The Goad` (`bl_goad`) | **Score Breakdown:** `Two Pair` -> `57.0 x 37.5 = 2137`
- **Jokers:** `Scholar, Abstract Joker, Shoot the Moon, Even Steven, Scary Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 4 HandSize: 7 | Score: 1,080/1,600 | BestHand: 1,728
ACTIVE BLIND: The Goad (1,600): All Spade cards are debuffed
JOKERS (5/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [4] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
CONSUMABLES (0/2): none
HAND (7): [0] AS(DEBUFF) | [1] AD | [2] KS(DEBUFF) | [3] 6S(DEBUFF) | [4] 6D | [5] 4H | [6] 3D
DECK (40/52 left): S:10 H:8 C:12 D:10 | Ranks: A:1 K:3 Q:2 J:2 10:3 9:3 8:4 7:4 6:1 5:2 4:9 3:2 2:4
HAND LEVELS: High Card Lv1(5x1,p:7), Pair Lv1(10x2,p:3), Flush Lv1(35x4,p:2) | MostPlayed:High Card
LAST PLAY: High Card (36 x 30 = 1,080)
HUD: selecting_hand | A2 | $2 | H:3 D:4 | 1,080/1,600 | Boss:The Goad | Jokers:Scholar,Abstract Joker,Shoot the Moon,Even Steven,Scary Face
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1200` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `8b50171526ad70b39c093cc0893d1b84a45efe3115ed3d3b1a3964c6a7b9bbe1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `864` |
| 2 | - | Space Joker, Mail-In Rebate, To Do List | - | `1,200` |

### Peak-Hand Turn Snapshot (Turn `20`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `80.0 x 15.0 = 1200`
- **Jokers:** `Jolly Joker, Space Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/800 | BestHand: 864
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Space Joker - 1 in 4 chance to upgrade level of played poker hand [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] QH(Mult) | [1] QC | [2] JC(Bonus) | [3] 10C | [4] 10D | [5] 6H | [6] 5C | [7] 2S
DECK (44/52 left): S:12 H:11 C:9 D:12 | Ranks: A:4 K:4 Q:2 J:3 10:2 9:4 8:4 7:4 6:3 5:3 4:4 3:4 2:3
DECK MODS: Enh:Mult:1,Bonus:1 | Special:[Mult J:1,Bonus A:1]
HAND LEVELS: Flush Lv2(50x6,p:3), Two Pair Lv2(40x3,p:1) | MostPlayed:Flush
LAST PLAY: Flush (72 x 12 = 864)
HUD: selecting_hand | A2 | $3 | H:4 D:4 | 0/800 | Boss:The Pillar | Jokers:Jolly Joker,Space Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1080` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `0a39e014881021ef160a6d7ad0c46e6ab2ffc3eac1cb67e702687d3772a1d7f5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Splash, Shoot the Moon, Business Card | - | `1,080` |

### Peak-Hand Turn Snapshot (Turn `9`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `40.0 x 27.0 = 1080`
- **Jokers:** `Splash, Shoot the Moon`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 199/450 | BestHand: 316
ACTIVE BLIND: Big Blind (450)
JOKERS (2/5):
  [0] Splash - Every played card counts in scoring [sell:$1]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] QH | [1] QC | [2] 10D | [3] 9D | [4] 8D | [5] 5D | [6] 3S | [7] 2H
DECK (29/52 left): S:9 H:5 C:8 D:7 | Ranks: A:3 K:2 Q:2 J:3 10:2 9:1 8:1 7:3 6:2 5:2 4:2 3:3 2:3
HAND LEVELS: High Card Lv1(5x1,p:2), Full House Lv1(40x4,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (44 x 1 = 44)
HUD: selecting_hand | A1 | $2 | H:1 D:4 | 199/450 | Boss:The Pillar | Jokers:Splash,Shoot the Moon
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `328` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `8f62f168b193df771bdc589f677b8c714a03e3f6d9271cccc1f4e874b14d366e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Riff-raff, Sly Joker, Hanging Chad | - | `328` |

### Peak-Hand Turn Snapshot (Turn `2`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `82.0 x 4.0 = 328`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 15/300 | BestHand: 15
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] KC | [1] 10S | [2] 10H | [3] 10C | [4] 6S | [5] 6C | [6] 3H | [7] 2C
DECK (39/52 left): S:9 H:11 C:9 D:10 | Ranks: A:4 K:2 Q:3 J:4 10:1 9:4 8:3 7:3 6:2 5:4 4:4 3:2 2:3
HAND LEVELS: High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A1 | $4 | H:3 D:4 | 15/300 | Boss:The Goad | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `288` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `c0dfbc0e258d76de6aeb2c400c3db6e7df78454646c2cce0be4f15811d997b87`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Lusty Joker | - | `288` |

### Peak-Hand Turn Snapshot (Turn `10`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `72.0 x 4.0 = 288`
- **Jokers:** `Lusty Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 83/450 | BestHand: 200
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] KS | [2] 10C | [3] 9S | [4] 7C | [5] 6C | [6] 5S | [7] 3C
DECK (29/52 left): S:8 H:7 C:5 D:9 | Ranks: A:2 K:2 Q:4 J:4 10:3 9:1 8:3 7:1 6:2 5:1 4:3 3:1 2:2
HAND LEVELS: High Card Lv1(5x1,p:4), Straight Lv1(30x4,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (13 x 4 = 52)
HUD: selecting_hand | A1 | $3 | H:1 D:4 | 83/450 | Boss:The Goad | Jokers:Lusty Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,5,7]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_best_black10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.680800e+3` (log10: `3.670`)
- **Geometric Mean Best Hand:** `2.719159e+3` (mean log10: `3.434`)
- **Max Best Hand:** `14632` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `3.10` | **Max Ante:** `5`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS85007` | 4 | 5 | No | `14,632` | Yes | **PASS** | `bb49bc500a2d` |
| 2 | `BHS85006` | 4 | 5 | No | `11,088` | Yes | **PASS** | `3d0b42bd0158` |
| 3 | `BHS85008` | 4 | 2 | No | `6,175` | Yes | **PASS** | `010b034f2a9b` |
| 4 | `BHS85001` | 4 | 3 | No | `4,144` | Yes | **PASS** | `0fb5a856f722` |
| 5 | `BHS85004` | 4 | 4 | No | `3,348` | Yes | **PASS** | `7f184b0f62b8` |

## 3.1 Run Detail: Seed `BHS85007` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `14632` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `bb49bc500a2db75a5007698ef193e8e4f8f5bf52c9ae2e436cb24d82adb10841`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Shoot the Moon | - | `660` |
| 2 | The Pillar | Green Joker, Sly Joker, Raised Fist, Gros Michel | - | `3,700` |
| 3 | The Manacle | Scary Face | - | `7,080` |
| 4 | The Window | Sly Joker, Blue Joker | - | `12,985` |
| 5 | The Arm | - | - | `14,632` |

### Peak-Hand Turn Snapshot (Turn `97`, Ante `5`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Pair` -> `248.0 x 59.0 = 14632`
- **Jokers:** `Shoot the Moon, Green Joker, Raised Fist, Scary Face, Blue Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 9,760/40,000 | BestHand: 12,985
ACTIVE BLIND: The Arm (40,000): Decreases level of played poker hand
JOKERS (5/5):
  [0] Shoot the Moon [Eternal] - Each Queen held in hand gives +13 Mult [sell:$2]
  [1] Green Joker (now:+19M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Raised Fist [Eternal] - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [3] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [4] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KS(RedSeal) | [1] KC | [2] KD | [3] QD | [4] JS | [5] 10H | [6] 8D | [7] 5C
DECK (29/52 left): S:8 H:9 C:7 D:5 | Ranks: A:3 K:2 Q:3 10:1 9:2 8:2 7:4 6:2 5:2 4:3 3:2 2:3
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal K:1]
HAND LEVELS: Pair Lv6(85x7,p:14), High Card Lv3(25x3,p:1), Two Pair Lv2(40x3,p:8), Full House Lv1(40x4,p:4), Straight Lv1(30x4,p:3) | MostPlayed:Pair
LAST PLAY: Full House (244 x 40 = 9,760)
HUD: selecting_hand | A5 | $22 | H:3 D:2 | 9,760/40,000 | Boss:The Arm | Jokers:Shoot the Moon,Green Joker,Raised Fist,Scary Face,Blue Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS85006` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `11088` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `3d0b42bd015890af9112472fbc8245de656bc2d8403e41253666e978772358e6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Shoot the Moon | - | `728` |
| 2 | The House | Popcorn, Business Card, Card Sharp | - | `4,576` |
| 3 | The Eye | Ice Cream, Supernova | - | `6,006` |
| 4 | The Wheel | - | - | `9,405` |
| 5 | - | Constellation | - | `11,088` |

### Peak-Hand Turn Snapshot (Turn `102`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `70.0 x 158.40000000000003 = 11088`
- **Jokers:** `Shoot the Moon, Ice Cream, Supernova, Card Sharp, Constellation`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 3,870/30,000 | BestHand: 9,405
ACTIVE BLIND: Big Blind (30,000)
JOKERS (5/5):
  [0] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [1] Ice Cream [Holo] (now:+10C) - +100 Chips, -5 Chips per hand played [sell:$4]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Constellation (now:x1.2M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KC | [1] KD | [2] QC | [3] JH | [4] 9C | [5] 9D | [6] 7D | [7] 6D
DECK (24/53 left): S:8 H:8 C:3 D:5 | Ranks: A:2 K:1 Q:3 J:1 10:1 9:2 8:2 7:1 6:2 5:1 4:3 3:2 2:3
HAND LEVELS: Pair Lv3(40x4,p:16), High Card Lv3(25x3,p:3), Two Pair Lv2(40x3,p:2), Straight Lv1(30x4,p:3), Flush Lv1(35x4,p:1), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (75 x 51.6 = 3,870)
HUD: selecting_hand | A5 | $8 | H:3 D:0 | 3,870/30,000 | Boss:The Mouth | Jokers:Shoot the Moon,Ice Cream,Supernova,Card Sharp,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS85008` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6175` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `010b034f2a9b05b56f54877e5e3c47ac3f71a34c610095520dc7c7fd3ba6ee31`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Arrowhead | - | `452` |
| 2 | The Fish | Wrathful Joker, Square Joker | - | `6,175` |

### Peak-Hand Turn Snapshot (Turn `22`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `325.0 x 19.0 = 6175`
- **Jokers:** `Arrowhead, Wrathful Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/900 | BestHand: 452
ACTIVE BLIND: Small Blind (900)
JOKERS (2/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] KS | [1] JC | [2] 10S | [3] 9S | [4] 8C | [5] 6S | [6] 5S | [7] 2H
DECK (43/51 left): S:8 H:11 C:11 D:13 | Ranks: A:3 K:3 Q:4 J:3 10:3 9:3 8:3 7:4 6:3 5:3 4:4 3:4 2:3
HAND LEVELS: Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:2), Two Pair Lv1(20x2,p:2) | MostPlayed:Two Pair
LAST PLAY: Full House (113 x 4 = 452)
HUD: selecting_hand | A2 | $8 | H:4 D:4 | 0/900 | Boss:The Fish | Jokers:Arrowhead,Wrathful Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS85001` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `4144` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `0fb5a856f7226963c2b0a706cecc7c99b700ac0a90aebf5f5a9ea892211e5e66`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Sly Joker, Jolly Joker | - | `900` |
| 2 | The Manacle | - | - | `1,540` |
| 3 | The Water | Mail-In Rebate, Even Steven, Lusty Joker | - | `4,144` |

### Peak-Hand Turn Snapshot (Turn `56`, Ante `3`)
- **Blind:** `The Water` (`bl_water`) | **Score Breakdown:** `Full House` -> `112.0 x 37.0 = 4144`
- **Jokers:** `Sly Joker, Jolly Joker, Mail-In Rebate, Even Steven, Lusty Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $6 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/5,200 | BestHand: 2,856
ACTIVE BLIND: The Water (5,200): Start with 0 discards
JOKERS (5/5):
  [0] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [1] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [2] Mail-In Rebate (target:6) - Earn $5 for each discarded card of active rank [sell:$2]
  [3] Even Steven [Holo] - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$3]
  [4] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] QC | [1] JH | [2] 5S | [3] 5D | [4] 4S | [5] 4H | [6] 4C | [7] 2S
DECK (43/51 left): S:9 H:10 C:12 D:12 | Ranks: A:3 K:4 Q:3 J:3 10:4 9:4 8:4 7:4 6:4 5:2 4:1 3:4 2:3
DECK MODS: Enh:Mult:1 | Special:[Mult 10:1]
HAND LEVELS: Pair Lv2(25x3,p:9), Flush Lv2(50x6,p:0), Two Pair Lv1(20x2,p:4), Straight Lv1(30x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (89 x 21 = 1,869)
HUD: selecting_hand | A3 | $6 | H:4 D:0 | 0/5,200 | Boss:The Water | Jokers:Sly Joker,Jolly Joker,Mail-In Rebate,Even Steven,Lusty Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS85004` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3348` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `7f184b0f62b817b26f9339a2ab4be0c641eaa22a467578b0461136b5e83cb255`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Sly Joker | - | `320` |
| 2 | The Window | Ice Cream, Droll Joker | - | `678` |
| 3 | The Eye | Blue Joker, Joker | - | `3,348` |
| 4 | - | - | - | `1,863` |

### Peak-Hand Turn Snapshot (Turn `52`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `186.0 x 18.0 = 3348`
- **Jokers:** `Sly Joker, Ice Cream, Droll Joker, Blue Joker, Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $14 (cap:$25) | Hands: 2 Discards: 3 HandSize: 8 | Score: 3,206/3,900 | BestHand: 1,841
ACTIVE BLIND: Big Blind (3,900)
JOKERS (5/5):
  [0] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [1] Ice Cream (now:+45C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [2] Droll Joker - +10 Mult if played hand contains a Flush [sell:$2]
  [3] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [4] Joker - +4 Mult [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] AC | [1] QC | [2] JH | [3] 10D | [4] 9C | [5] 8C | [6] 4C | [7] 4D
DECK (32/51 left): S:9 H:10 C:4 D:9 | Ranks: A:3 K:4 Q:3 J:1 10:2 9:2 8:2 7:2 6:4 5:3 4:2 3:1 2:3
HAND LEVELS: Two Pair Lv2(40x3,p:10), Pair Lv2(25x3,p:4), Flush Lv1(35x4,p:3), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (232 x 7 = 1,624)
HUD: selecting_hand | A3 | $14 | H:2 D:3 | 3,206/3,900 | Boss:The Eye | Jokers:Sly Joker,Ice Cream,Droll Joker,Blue Joker,Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,6]}}
</tool_call>
```


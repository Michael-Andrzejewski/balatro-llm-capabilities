# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v3_black10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.820500e+3` (log10: `3.683`)
- **Geometric Mean Best Hand:** `3.009488e+3` (mean log10: `3.478`)
- **Max Best Hand:** `14112` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `3.10` | **Max Ante:** `5`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS85007` | 4 | 5 | No | `14,112` | Yes | **PASS** | `896f38d7090d` |
| 2 | `BHS85002` | 4 | 4 | No | `7,425` | Yes | **PASS** | `93ea53ca284d` |
| 3 | `BHS85008` | 4 | 2 | No | `6,175` | Yes | **PASS** | `8fa442529590` |
| 4 | `BHS85003` | 4 | 4 | No | `5,733` | Yes | **PASS** | `b2c3cb49e2e4` |
| 5 | `BHS85006` | 4 | 4 | No | `4,864` | Yes | **PASS** | `d22bd1b99761` |

## 3.1 Run Detail: Seed `BHS85007` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `14112` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `896f38d7090d6ddc71ac88afd2d1c31d5c7f9d87f0f273a59ae6169c25ca8b6e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Shoot the Moon | - | `1,292` |
| 2 | The Pillar | Green Joker, Sly Joker, Raised Fist, Gros Michel | - | `3,700` |
| 3 | The Manacle | Scary Face | - | `5,301` |
| 4 | The Window | Sly Joker, Blue Joker | - | `12,720` |
| 5 | The Arm | - | - | `14,112` |

### Peak-Hand Turn Snapshot (Turn `97`, Ante `5`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Pair` -> `252.0 x 56.0 = 14112`
- **Jokers:** `Shoot the Moon, Green Joker, Raised Fist, Scary Face, Blue Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/40,000 | BestHand: 12,792
ACTIVE BLIND: The Arm (40,000): Decreases level of played poker hand
JOKERS (5/5):
  [0] Shoot the Moon [Eternal] - Each Queen held in hand gives +13 Mult [sell:$2]
  [1] Green Joker (now:+16M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Raised Fist [Eternal] - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [3] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [4] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KS(RedSeal) | [1] KD | [2] QD | [3] JD | [4] 10D | [5] 8D | [6] 5C | [7] 2D
DECK (31/52 left): S:9 H:10 C:7 D:5 | Ranks: A:3 K:2 Q:3 J:1 10:2 9:2 8:2 7:4 6:2 5:2 4:3 3:2 2:3
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal K:1]
HAND LEVELS: Pair Lv6(85x7,p:12), Two Pair Lv3(60x4,p:8), High Card Lv3(25x3,p:2), Full House Lv1(40x4,p:3), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (147 x 59 = 8,673)
HUD: selecting_hand | A5 | $15 | H:4 D:1 | 0/40,000 | Boss:The Arm | Jokers:Shoot the Moon,Green Joker,Raised Fist,Scary Face,Blue Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS85002` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `7425` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `93ea53ca284dcfb84be628667d8e087be217798dc2e8a601c45b499f72064d7c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Gros Michel | - | `1,349` |
| 2 | The Needle | Banner, Misprint | - | `2,610` |
| 3 | The Head | Wily Joker, Supernova, Abstract Joker | - | `4,150` |
| 4 | The House | Blue Joker, Hanging Chad | - | `7,425` |

### Peak-Hand Turn Snapshot (Turn `57`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `165.0 x 45.0 = 7425`
- **Jokers:** `Banner, Misprint, Wily Joker, Supernova, Abstract Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 4,950/8,000 | BestHand: 4,950
ACTIVE BLIND: Small Blind (8,000)
JOKERS (5/5):
  [0] Banner - +30 Chips for each remaining discard [sell:$2]
  [1] Misprint - +0 to +23 Mult [sell:$2]
  [2] Wily Joker [Eternal] - +100 Chips if played hand contains a Three of a Kind [sell:$2]
  [3] Supernova [Eternal] - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Abstract Joker [Eternal] - +3 Mult for each Joker card [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hierophant: none
HAND (8): [0] KH | [1] QD | [2] 10S | [3] 10C | [4] 7C | [5] 5C | [6] 4H | [7] 3D
DECK (42/52 left): S:12 H:11 C:9 D:10 | Ranks: A:4 K:3 Q:3 J:2 10:2 9:4 8:4 7:3 6:4 5:3 4:3 3:3 2:4
DECK MODS: Enh:Bonus:1 | Special:[Bonus A:1]
HAND LEVELS: Pair Lv2(25x3,p:7), Flush Lv1(35x4,p:6), Two Pair Lv1(20x2,p:3), High Card Lv1(5x1,p:2), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (165 x 30 = 4,950)
HUD: selecting_hand | A4 | $16 | H:3 D:4 | 4,950/8,000 | Boss:The House | Jokers:Banner,Misprint,Wily Joker,Supernova,Abstract Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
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
- **Final State Hash:** `8fa442529590aa22a542ae43fc8eefa3664bf1991c9a52c6370815b432d44f06`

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

## 3.4 Run Detail: Seed `BHS85003` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5733` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `b2c3cb49e2e4787921c3e993262ff78a81ece53b9b2504870cb91d7c003d186e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate | - | `352` |
| 2 | The Manacle | Popcorn, Mad Joker | - | `3,200` |
| 3 | The Mark | Superposition, Onyx Agate, Droll Joker | - | `3,294` |
| 4 | - | - | - | `5,733` |

### Peak-Hand Turn Snapshot (Turn `83`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `117.0 x 49.0 = 5733`
- **Jokers:** `Mail-In Rebate, Mad Joker, Superposition, Onyx Agate, Droll Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $21 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 1,612/12,000 | BestHand: 3,402
ACTIVE BLIND: Big Blind (12,000)
JOKERS (5/5):
  [0] Mail-In Rebate (target:2) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Mad Joker [Foil] - +10 Mult if played hand contains a Two Pair [sell:$3]
  [2] Superposition - Create a Tarot if poker hand contains an Ace and a Straight [sell:$2]
  [3] Onyx Agate [Eternal] - Played Clubs give +7 Mult when scored [sell:$3]
  [4] Droll Joker [Eternal] - +10 Mult if played hand contains a Flush [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] QC | [1] 10S | [2] 10C | [3] 8D | [4] 6C | [5] 4H | [6] 4C | [7] 2C
DECK (23/52 left): S:5 H:6 C:5 D:7 | Ranks: K:2 Q:3 J:1 9:4 8:2 7:2 5:3 4:1 3:3 2:2
HAND LEVELS: Two Pair Lv2(40x3,p:12), High Card Lv2(15x2,p:3), Pair Lv2(25x3,p:1), Straight Lv2(60x7,p:0), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (124 x 13 = 1,612)
HUD: selecting_hand | A4 | $21 | H:3 D:0 | 1,612/12,000 | Boss:The Psychic | Jokers:Mail-In Rebate,Mad Joker,Superposition,Onyx Agate,Droll Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS85006` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `4864` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `d22bd1b997610b527c1eba3b7d9a5cd5f8ba0c92dce6df5b2ea8b740b0595350`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Shoot the Moon | - | `728` |
| 2 | The House | Popcorn, Card Sharp | - | `4,576` |
| 3 | The Eye | Castle, Business Card, Supernova | - | `4,864` |
| 4 | - | - | - | `3,060` |

### Peak-Hand Turn Snapshot (Turn `47`, Ante `3`)
- **Blind:** `The Eye` (`bl_eye`) | **Score Breakdown:** `Straight Flush` -> `152.0 x 32.0 = 4864`
- **Jokers:** `Shoot the Moon, Castle, Card Sharp, Business Card, Supernova`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/5,200 | BestHand: 4,576
ACTIVE BLIND: The Eye (5,200): No repeat hand types this round
JOKERS (5/5):
  [0] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [1] Castle [Eternal] (now:+12C, target:Clubs) - Gains +3 Chips per discarded card of active suit [sell:$3]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Business Card [Holo] - Played face cards have 1 in 2 chance to give $2 when scored [sell:$3]
  [4] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] QS | [1] 10D | [2] 9D | [3] 8H | [4] 8D | [5] 7D | [6] 6D | [7] 3S
DECK (30/54 left): S:7 H:8 C:9 D:6 | Ranks: A:3 K:1 Q:4 J:3 10:2 9:3 8:1 7:2 6:1 5:3 4:3 3:1 2:3
HAND LEVELS: Pair Lv1(10x2,p:5), Two Pair Lv1(20x2,p:3), Straight Lv1(30x4,p:2), Four of a Kind Lv1(60x7,p:1), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (80 x 28 = 2,240)
HUD: selecting_hand | A3 | $12 | H:4 D:0 | 0/5,200 | Boss:The Eye | Jokers:Shoot the Moon,Castle,Card Sharp,Business Card,Supernova
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5,6]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_best_black10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.272720e+4` (log10: `4.105`)
- **Geometric Mean Best Hand:** `5.539841e+3` (mean log10: `3.743`)
- **Max Best Hand:** `81984` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `10.0%` (1/10) | **Mean Ante:** `4.00` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS85009` | 4 | 8 | Yes | `81,984` | Yes | **PASS** | `4ec9eebe255c` |
| 2 | `BHS85007` | 4 | 5 | No | `9,120` | Yes | **PASS** | `c8660e92b752` |
| 3 | `BHS85006` | 4 | 4 | No | `8,211` | Yes | **PASS** | `0e61cc86c8dc` |
| 4 | `BHS85008` | 4 | 4 | No | `7,695` | Yes | **PASS** | `55bb9ff6073b` |
| 5 | `BHS85001` | 4 | 4 | No | `5,976` | Yes | **PASS** | `b5c46a38fdc1` |

## 3.1 Run Detail: Seed `BHS85009` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `81984` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `4ec9eebe255cfdffc70ac2993838f8179ffc83988c002f4c86e9b688a3cc19f6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | DNA | - | `480` |
| 2 | The Wheel | Green Joker, Scary Face | - | `1,752` |
| 3 | The House | Oops! All 6s, Rocket | Grabber | `2,850` |
| 4 | The Mark | - | - | `4,840` |
| 5 | The Psychic | Photograph | Blank | `21,840` |
| 6 | The Hook | The Duo | - | `20,250` |
| 7 | The Plant | - | - | `45,360` |
| 8 | Amber Acorn | Baseball Card, Bloodstone | Antimatter | `81,984` |

### Peak-Hand Turn Snapshot (Turn `226`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `224.0 x 366.0 = 81984`
- **Jokers:** `DNA, Oops! All 6s, Green Joker, Photograph, Bloodstone, The Duo`
- **Vouchers:** `Antimatter, Blank, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 118,158/150,000 | BestHand: 45,360 | Odds: 2x
ACTIVE BLIND: Big Blind (150,000)
VOUCHERS (3): Antimatter (+1 Joker slot), Blank (Does nothing?), Grabber (Permanently gain +1 hand per round)
JOKERS (6/6):
  [0] DNA [Foil Eternal] - If first hand of round is 1 card, add permanent copy to deck and draw it [sell:$5]
  [1] Oops! All 6s [Eternal] - Doubles all listed probabilities [sell:$2]
  [2] Green Joker (now:+67M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Photograph [Poly] - First played face card gives X2 Mult when scored [sell:$5]
  [4] Bloodstone - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
  [5] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] QS | [1] QS | [2] QH | [3] 7S | [4] 5D | [5] 4S | [6] 2S | [7] 2H
DECK (25/53 left): S:6 H:7 C:6 D:6 | Ranks: A:2 K:4 J:1 10:4 9:2 8:1 7:2 6:2 5:1 4:2 3:2 2:2
DECK MODS: Enh:Lucky:1,Steel:1 | Seals:BlueSeal:1 | Special:[Lucky K:1,BlueSeal A:1,Steel K:1]
HAND LEVELS: Pair Lv5(70x6,p:36), Full House Lv5(140x12,p:7), High Card Lv4(35x4,p:21), Four of a Kind Lv3(120x13,p:0), Flush Lv2(50x6,p:4), Two Pair Lv1(20x2,p:6), Straight Lv1(30x4,p:4) | MostPlayed:Pair
LAST PLAY: Pair (126 x 228 = 28,728)
HUD: selecting_hand | A8 | $1 | H:1 D:4 | 118,158/150,000 | Boss:Amber Acorn | Jokers:DNA,Oops! All 6s,Green Joker,Photograph,Bloodstone,The Duo
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS85007` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `9120` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `c8660e92b752eec5b27ce402a8410e597ecfa8c9c1beea9fcf3991b2f6987330`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Shoot the Moon | - | `1,292` |
| 2 | The Pillar | Sly Joker, Green Joker, Hallucination | - | `2,616` |
| 3 | The Manacle | Gift Card | - | `3,025` |
| 4 | The Window | Scary Face, Mail-In Rebate | - | `9,120` |
| 5 | - | - | - | `7,920` |

### Peak-Hand Turn Snapshot (Turn `78`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `240.0 x 38.0 = 9120`
- **Jokers:** `Sly Joker, Scary Face, Mail-In Rebate, Shoot the Moon, Green Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/12,000 | BestHand: 5,103
ACTIVE BLIND: Big Blind (12,000)
JOKERS (5/5):
  [0] Sly Joker - +50 Chips if played hand contains a Pair [sell:$4]
  [1] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [2] Mail-In Rebate (target:Q) - Earn $5 for each discarded card of active rank [sell:$2]
  [3] Shoot the Moon [Eternal] - Each Queen held in hand gives +13 Mult [sell:$5]
  [4] Green Joker (now:+17M) - +1 Mult per hand played, -1 Mult per discard [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KS | [1] KS | [2] KC | [3] QS | [4] JS | [5] 10H | [6] 4C | [7] 2H
DECK (43/51 left): S:10 H:11 C:10 D:12 | Ranks: A:2 K:2 Q:3 J:3 10:3 9:4 8:4 7:4 6:4 5:4 4:3 3:4 2:3
HAND LEVELS: Three of a Kind Lv3(70x7,p:4), Pair Lv2(25x3,p:9), Four of a Kind Lv2(90x10,p:0), High Card Lv1(5x1,p:3), Full House Lv1(40x4,p:2), Two Pair Lv1(20x2,p:2), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Three of a Kind (126 x 40.5 = 5,103)
HUD: selecting_hand | A4 | $5 | H:4 D:4 | 0/12,000 | Boss:The Window | Jokers:Sly Joker,Scary Face,Mail-In Rebate,Shoot the Moon,Green Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS85006` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `8211` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `0e61cc86c8dcf8f354b67976018561362596d7b94e944a9c790c6871c3a94d9a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Shoot the Moon, Crafty Joker | - | `450` |
| 2 | The House | Business Card, Card Sharp, Raised Fist | - | `3,129` |
| 3 | The Eye | Hiker | - | `8,184` |
| 4 | The Wheel | - | Paint Brush | `8,211` |

### Peak-Hand Turn Snapshot (Turn `82`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `119.0 x 69.0 = 8211`
- **Jokers:** `Crafty Joker, Hiker, Shoot the Moon, Raised Fist, Card Sharp`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 1 Discards: 0 HandSize: 9 | Score: 5,600/12,000 | BestHand: 8,184
ACTIVE BLIND: Big Blind (12,000)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Crafty Joker [Eternal] - +80 Chips if played hand contains a Flush [sell:$2]
  [1] Hiker - Every played card permanently gains +5 Chips when scored [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Raised Fist [Eternal] - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: The Fool:
  [0] Judgement - Creates a random Joker card (targets:0) [sell:$1]
HAND (9): [0] QH(+5c) | [1] 10S(+10c) | [2] 10D(+5c) | [3] 9C | [4] 7S(+5c) | [5] 7H(+5c) | [6] 5S(+5c) | [7] 3D | [8] 2D
DECK (19/54 left): S:3 H:5 C:7 D:4 | Ranks: A:2 K:1 Q:2 J:3 10:1 9:2 8:1 6:4 5:1 2:2
DECK MODS: Enh:Bonus:1 | Special:[Bonus Q:1]
HAND LEVELS: Two Pair Lv3(60x4,p:12), Flush Lv1(35x4,p:4), Pair Lv1(10x2,p:4), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (99 x 30 = 2,970)
HUD: selecting_hand | A4 | $3 | H:1 D:0 | 5,600/12,000 | Boss:The Wheel | Jokers:Crafty Joker,Hiker,Shoot the Moon,Raised Fist,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), sell_card(jokers:[1, 2, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5,8]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS85008` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `7695` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `55bb9ff6073b3adb0cf5d3eaeac7f62ebd1caff49877a06dd72ec1f09ada0495`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Arrowhead, Crafty Joker | - | `600` |
| 2 | The Fish | Wrathful Joker, Erosion, Half Joker | - | `7,695` |
| 3 | The Club | Spare Trousers | Reroll Surplus | `1,716` |
| 4 | - | - | - | `1,386` |

### Peak-Hand Turn Snapshot (Turn `22`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `405.0 x 19.0 = 7695`
- **Jokers:** `Arrowhead, Crafty Joker, Wrathful Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/900 | BestHand: 600
ACTIVE BLIND: Small Blind (900)
JOKERS (3/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Crafty Joker - +80 Chips if played hand contains a Flush [sell:$2]
  [2] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] KS | [1] JC | [2] 10S | [3] 9S | [4] 8C | [5] 6S | [6] 5S | [7] 3H
DECK (44/52 left): S:8 H:12 C:11 D:13 | Ranks: A:4 K:3 Q:4 J:3 10:3 9:3 8:3 7:4 6:3 5:3 4:4 3:3 2:4
HAND LEVELS: Two Pair Lv2(40x3,p:3), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Three of a Kind (88 x 3 = 264)
HUD: selecting_hand | A2 | $2 | H:4 D:4 | 0/900 | Boss:The Fish | Jokers:Arrowhead,Crafty Joker,Wrathful Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS85001` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5976` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `b5c46a38fdc1983c4df2221bab8069217391fe2e8e17e7e67c659fce6fad31a7`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Rocket, Swashbuckler, Jolly Joker | - | `1,300` |
| 2 | The Manacle | - | - | `1,980` |
| 3 | The Water | Mail-In Rebate, Even Steven | - | `2,945` |
| 4 | The Goad | Gros Michel, Photograph, Hanging Chad | - | `5,976` |

### Peak-Hand Turn Snapshot (Turn `82`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `83.0 x 72.0 = 5976`
- **Jokers:** `Rocket, Mail-In Rebate, Swashbuckler, Even Steven, Gros Michel, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 4 Discards: 3 HandSize: 7 | Score: 0/12,000 | BestHand: 3,245
ACTIVE BLIND: Big Blind (12,000)
JOKERS (6/6):
  [0] Rocket [Holo] (now:$7/rd) - Earn $1 at end of round (+$2 payout per Boss Blind defeated) [sell:$4]
  [1] Mail-In Rebate (target:10) - Earn $5 for each discarded card of active rank [sell:$2]
  [2] Swashbuckler [Neg] (now:+13M) - Adds sell value of all other owned Jokers to Mult [sell:$4]
  [3] Even Steven [Holo] - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$3]
  [4] Gros Michel - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$2]
  [5] Photograph [Eternal] - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (7): [0] QS | [1] 10S | [2] 10D | [3] 7S | [4] 5S | [5] 4S | [6] 2S
DECK (42/52 left): S:8 H:11 C:12 D:11 | Ranks: A:4 K:3 Q:3 J:5 10:2 9:3 8:4 7:2 6:3 5:3 4:3 3:4 2:3
DECK MODS: Enh:Mult:2,Glass:1,Gold:1 | Special:[Glass A:1,Gold K:1,Mult 9:1,Mult A:1]
HAND LEVELS: Pair Lv3(40x4,p:4), Four of a Kind Lv3(120x13,p:0), Flush Lv2(50x6,p:1), Full House Lv2(65x6,p:1), Two Pair Lv1(20x2,p:7), Straight Lv1(30x4,p:3), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (41 x 66 = 2,706)
HUD: selecting_hand | A4 | $26 | H:4 D:3 | 0/12,000 | Boss:The Goad | Jokers:Rocket,Mail-In Rebate,Swashbuckler,Even Steven,Gros Michel,Photograph
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,5,6]}}
</tool_call>
```


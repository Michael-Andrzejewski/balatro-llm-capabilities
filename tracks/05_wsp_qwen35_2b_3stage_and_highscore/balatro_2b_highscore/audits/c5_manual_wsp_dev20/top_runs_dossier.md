# Overseer-AI Compliance & High-Score Dossier: `c5_manual_wsp_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.612000e+2` (log10: `2.558`)
- **Geometric Mean Best Hand:** `1.501878e+2` (mean log10: `2.177`)
- **Max Best Hand:** `2844` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.25` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70012` | 1 | 4 | No | `2,844` | Yes | **PASS** | `2c1006f7d5f3` |
| 2 | `BHS70001` | 1 | 3 | No | `1,890` | Yes | **PASS** | `8e84b01e084b` |
| 3 | `BHS70015` | 1 | 1 | No | `368` | Yes | **PASS** | `27e48454b314` |
| 4 | `BHS70014` | 1 | 1 | No | `310` | Yes | **PASS** | `aa3fd60b1d34` |
| 5 | `BHS70013` | 1 | 1 | No | `284` | Yes | **PASS** | `266e525f3df9` |

## 3.1 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2844` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `2c1006f7d5f3aa82ec8898cd37e708ceff0e0a3370ca672c0f8151a706a57dcd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `1,000` |
| 2 | The Arm | - | - | `2,844` |
| 3 | The Fish | - | - | `2,386` |
| 4 | - | - | - | `2,127` |

### Peak-Hand Turn Snapshot (Turn `32`, Ante `2`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Full House` -> `158.0 x 18.0 = 2844`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,600 | BestHand: 1,300
ACTIVE BLIND: The Arm (1,600): Decreases level of played poker hand
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card (now:+6M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AD | [1] KS | [2] KC | [3] KD | [4] QD | [5] 9H | [6] 9C | [7] 6D
DECK (42/50 left): S:11 H:12 C:10 D:9 | Ranks: A:2 K:1 Q:3 J:4 10:4 9:2 8:4 7:4 6:2 5:4 4:4 3:4 2:4
DECK MODS: Enh:Glass:1 | Special:[Glass J:1]
HAND LEVELS: Pair Lv1(10x2,p:6), High Card Lv1(5x1,p:2), Two Pair Lv1(20x2,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (100 x 13 = 1,300)
HUD: selecting_hand | A2 | $4 | H:4 D:4 | 0/1,600 | Boss:The Arm | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1890` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `8e84b01e084be0821f12ba521229d03aee50eb1547f71d289ee60d5cd4da2372`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Jolly Joker | - | `1,188` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,050` |
| 3 | The Hook | Egg | - | `1,890` |

### Peak-Hand Turn Snapshot (Turn `58`, Ante `3`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Pair` -> `90.0 x 21.0 = 1890`
- **Jokers:** `Jolly Joker, Space Joker, Mail-In Rebate, Supernova, Egg`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 1,973/4,000 | BestHand: 1,800
ACTIVE BLIND: The Hook (4,000): Discards 2 random cards per hand played
JOKERS (5/5):
  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
  [1] Space Joker - 1 in 4 chance to upgrade level of played poker hand [sell:$2]
  [2] Mail-In Rebate (target:A) - Earn $5 for each discarded card of active rank [sell:$2]
  [3] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Egg - Gains $3 of sell value at end of round [sell:$8]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] AC(Mult) | [1] JC(Mult) | [2] 10S | [3] 10D(Bonus) | [4] 9C | [5] 9D | [6] 6D | [7] 3C
DECK (26/53 left): S:6 H:10 C:6 D:4 | Ranks: A:1 K:2 Q:4 J:3 8:4 7:2 6:2 5:2 4:2 3:1 2:3
DECK MODS: Enh:Bonus:1 | Special:[Bonus J:1]
HAND LEVELS: Pair Lv3(40x4,p:8), Three of a Kind Lv3(70x7,p:3), Two Pair Lv2(40x3,p:5), High Card Lv2(15x2,p:3), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (25 x 5 = 125)
HUD: selecting_hand | A3 | $1 | H:1 D:4 | 1,973/4,000 | Boss:The Hook | Jokers:Jolly Joker,Space Joker,Mail-In Rebate,Supernova,Egg
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `368` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `27e48454b314b74fa793fbd328c0415fb2fd557346d9b548dcac70ada7a920ad`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Dusk | - | `368` |

### Peak-Hand Turn Snapshot (Turn `2`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `92.0 x 4.0 = 368`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 56/300 | BestHand: 56
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] AD | [2] 10S | [3] 10H | [4] 10C | [5] 4D | [6] 3H | [7] 3D
DECK (39/52 left): S:10 H:8 C:12 D:9 | Ranks: A:2 K:3 Q:4 J:4 10:1 9:2 8:4 7:3 6:3 5:4 4:3 3:2 2:4
HAND LEVELS: Pair Lv1(10x2,p:1) | MostPlayed:High Card
LAST PLAY: Pair (28 x 2 = 56)
HUD: selecting_hand | A1 | $4 | H:3 D:4 | 56/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `310` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `aa3fd60b1d341393254384bdf2899c74af2f251804674c9b8679419fffc869c2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Castle, Lusty Joker | - | `310` |

### Peak-Hand Turn Snapshot (Turn `17`, Ante `1`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Two Pair` -> `62.0 x 5.0 = 310`
- **Jokers:** `Castle, Lusty Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 140/600 | BestHand: 268
ACTIVE BLIND: The Hook (600): Discards 2 random cards per hand played
JOKERS (2/5):
  [0] Castle (target:Hearts) - Gains +3 Chips per discarded card of active suit [sell:$3]
  [1] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] AC | [2] 10S | [3] 10D | [4] 8C | [5] 7S | [6] 5S | [7] 2D
DECK (37/52 left): S:10 H:10 C:9 D:8 | Ranks: A:2 K:3 Q:4 J:4 10:1 9:1 8:3 7:3 6:3 5:3 4:4 3:3 2:3
HAND LEVELS: Pair Lv1(10x2,p:4), Full House Lv1(40x4,p:2), Two Pair Lv1(20x2,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Pair (28 x 5 = 140)
HUD: selecting_hand | A1 | $2 | H:3 D:4 | 140/600 | Boss:The Hook | Jokers:Castle,Lusty Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `284` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `266e525f3df912a5d91902830921e9fec2a51ceb55d166594597ce27caf549e0`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Splash, Swashbuckler | - | `284` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `71.0 x 4.0 = 284`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 231/300 | BestHand: 171
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] JD | [1] 8S | [2] 8D | [3] 5S | [4] 5H | [5] 5C | [6] 3H | [7] 3C
DECK (29/52 left): S:6 H:8 C:8 D:7 | Ranks: A:2 K:2 Q:2 J:3 10:2 9:1 8:1 7:4 6:1 5:1 4:4 3:2 2:4
HAND LEVELS: High Card Lv1(5x1,p:1), Pair Lv1(10x2,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Pair (22 x 2 = 44)
HUD: selecting_hand | A1 | $4 | H:1 D:4 | 231/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```


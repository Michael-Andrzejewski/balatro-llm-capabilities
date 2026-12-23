# Overseer-AI Compliance & High-Score Dossier: `champion_final_gold10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.584000e+2` (log10: `2.200`)
- **Geometric Mean Best Hand:** `1.270955e+2` (mean log10: `2.104`)
- **Max Best Hand:** `320` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `1.00` | **Max Ante:** `1`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS86008` | 8 | 1 | No | `320` | Yes | **PASS** | `9c77e7c3771e` |
| 2 | `BHS86000` | 8 | 1 | No | `276` | Yes | **PASS** | `6781bf00608f` |
| 3 | `BHS86006` | 8 | 1 | No | `272` | Yes | **PASS** | `1067437a3af8` |
| 4 | `BHS86001` | 8 | 1 | No | `252` | Yes | **PASS** | `dc4373084074` |
| 5 | `BHS86004` | 8 | 1 | No | `112` | Yes | **PASS** | `3a1c446b5a74` |

## 3.1 Run Detail: Seed `BHS86008` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `320` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `9c77e7c3771e6c64767f380fb31b6a62322c53061d0ef1e799ccb31985b68beb`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | To Do List | - | `320` |

### Peak-Hand Turn Snapshot (Turn `22`, Ante `1`)
- **Blind:** `The Club` (`bl_club`) | **Score Breakdown:** `Flush` -> `80.0 x 4.0 = 320`
- **Jokers:** `To Do List`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/600 | BestHand: 296
ACTIVE BLIND: The Club (600): All Club cards are debuffed
JOKERS (1/5):
  [0] To Do List [Eternal] (hand:High Card) - Earn $4 if played hand matches active poker hand [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Magician: none
HAND (8): [0] KH | [1] QH | [2] JH | [3] 10H | [4] 5H | [5] 5C(DEBUFF) | [6] 3H | [7] 2H
DECK (32/52 left): S:11 H:5 C:8 D:8 | Ranks: A:2 K:3 Q:3 J:2 10:2 9:4 8:2 7:3 6:4 5:1 4:4 3:1 2:1
DECK MODS: Enh:Lucky:1 | Special:[Lucky 10:1]
HAND LEVELS: Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:1), Pair Lv1(10x2,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Pair (30 x 2 = 60)
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/600 | Boss:The Club | Jokers:To Do List
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS86000` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `276` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `6781bf00608fd953c20cdb41dba5c7ede02266f898bbe6c55a6d68f9cb018908`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Mr. Bones | - | `276` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `69.0 x 4.0 = 276`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] JS | [2] JD | [3] 6S | [4] 3S | [5] 3H | [6] 3C | [7] 3D
DECK (30/52 left): S:8 H:9 C:8 D:5 | Ranks: K:2 Q:3 J:1 10:3 9:3 8:4 7:3 6:2 5:3 4:3 2:3
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Manacle | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS86006` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `272` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `1067437a3af8a77ffee0676cc170a6a589d2d34d4a31e28e57360eb56c02094e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Hallucination | - | `272` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `68.0 x 4.0 = 272`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] KC | [1] 10C | [2] 7C | [3] 6S | [4] 5D | [5] 4C | [6] 3S | [7] 2C
DECK (33/52 left): S:8 H:9 C:7 D:9 | Ranks: A:4 K:2 Q:1 J:2 10:2 9:4 8:4 7:2 6:1 5:3 4:2 3:3 2:3
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Head | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,5,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS86001` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `252` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `dc437308407457d312e81e85b133f6cd826385a150e0d54fd422474516a97c98`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Flash Card | - | `252` |

### Peak-Hand Turn Snapshot (Turn `5`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `63.0 x 4.0 = 252`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 15/300 | BestHand: 15
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] 9C | [1] 5S | [2] 5H | [3] 5D | [4] 4H | [5] 4D | [6] 3C | [7] 2C
DECK (26/52 left): S:11 H:7 C:3 D:5 | Ranks: A:1 K:3 Q:1 J:2 10:2 9:3 8:1 7:3 6:3 4:2 3:2 2:3
HAND LEVELS: High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A1 | $4 | H:3 D:0 | 15/300 | Boss:The Head | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS86004` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `112` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `3a1c446b5a744c89290e07e650c9088f8affad23f9bed5c403509b4c8b226c1a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `112` |

### Peak-Hand Turn Snapshot (Turn `4`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `56.0 x 2.0 = 112`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] JS | [1] JH | [2] 8S | [3] 8H | [4] 6S | [5] 4H | [6] 3S | [7] 2S
DECK (31/52 left): S:7 H:7 C:10 D:7 | Ranks: A:3 K:2 Q:1 J:2 10:3 9:2 8:2 7:2 6:2 5:4 4:3 3:3 2:2
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Psychic | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `c13_manual_wsp_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.990000e+2` (log10: `2.299`)
- **Geometric Mean Best Hand:** `1.127208e+2` (mean log10: `2.052`)
- **Max Best Hand:** `1000` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.05` | **Max Ante:** `2`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70004` | 1 | 1 | No | `1,000` | Yes | **PASS** | `91aa41bf9286` |
| 2 | `BHS70015` | 1 | 1 | No | `728` | Yes | **PASS** | `b1cd4a3d9142` |
| 3 | `BHS70018` | 1 | 2 | No | `352` | Yes | **PASS** | `2e3150bfe495` |
| 4 | `BHS70003` | 1 | 1 | No | `320` | Yes | **PASS** | `20f28d54d8f0` |
| 5 | `BHS70002` | 1 | 1 | No | `264` | Yes | **PASS** | `b28bbf9ce2e6` |

## 3.1 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1000` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `91aa41bf92868b957b7b7f4f2ee55e9f803babdda48dd702b2a78cd739542c34`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar | - | `1,000` |

### Peak-Hand Turn Snapshot (Turn `17`, Ante `1`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `100.0 x 10.0 = 1000`
- **Jokers:** `Scholar`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 224/450 | BestHand: 292
ACTIVE BLIND: Big Blind (450)
JOKERS (1/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] AD | [2] JC | [3] JD | [4] 9S | [5] 9D | [6] 5D | [7] 3C
DECK (22/52 left): S:7 H:4 C:5 D:6 | Ranks: A:1 K:1 Q:2 J:1 10:2 9:1 8:2 7:3 6:3 5:1 4:1 3:2 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:2), Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1) | MostPlayed:High Card
LAST PLAY: Full House (56 x 4 = 224)
HUD: selecting_hand | A1 | $3 | H:3 D:0 | 224/450 | Boss:The Window | Jokers:Scholar
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0]), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `728` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `b1cd4a3d91420ed76b85b03a952471f44e6c5ec921f74f5f334fb263030c1104`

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
HAND (8): [0] AS | [1] AH | [2] AC | [3] AD | [4] KC | [5] QH | [6] 10D | [7] 2C
DECK (25/52 left): S:8 H:6 C:6 D:5 | Ranks: K:2 Q:2 J:2 9:2 8:3 7:3 6:2 5:2 4:2 3:2 2:3
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `352` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `2e3150bfe495e124c46af3774b98b6d5713a5c6d97d114525cb209ea0c8128cf`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Lusty Joker, Golden Joker | - | `352` |
| 2 | - | Luchador | - | `190` |

### Peak-Hand Turn Snapshot (Turn `26`, Ante `1`)
- **Blind:** `The Goad` (`bl_goad`) | **Score Breakdown:** `Two Pair` -> `44.0 x 8.0 = 352`
- **Jokers:** `Lusty Joker, Golden Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R3 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 200/600 | BestHand: 304
ACTIVE BLIND: The Goad (600): All Spade cards are debuffed
JOKERS (2/5):
  [0] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
  [1] Golden Joker - Earn $4 at end of round [sell:$3]
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] KD | [2] 10D | [3] 9H | [4] 9C | [5] 8C | [6] 3H | [7] 3C
DECK (22/52 left): S:6 H:7 C:6 D:3 | Ranks: A:1 K:1 Q:4 J:4 10:2 8:1 7:4 6:1 5:1 4:1 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:4), Flush Lv1(35x4,p:1), Pair Lv1(10x2,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (40 x 5 = 200)
HUD: selecting_hand | A1 | $2 | H:3 D:0 | 200/600 | Boss:The Goad | Jokers:Lusty Joker,Golden Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `320` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `20f28d54d8f0890632db1d4fe39d49cb3cf099ebaee678af433fba19d7ef47fc`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Faceless Joker | - | `320` |

### Peak-Hand Turn Snapshot (Turn `7`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `80.0 x 4.0 = 320`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 123/300 | BestHand: 108
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] QC | [1] JS | [2] JC | [3] JD | [4] 8C | [5] 5H | [6] 5D | [7] 3H
DECK (15/52 left): S:3 H:4 C:4 D:4 | Ranks: A:1 K:2 Q:1 10:1 9:3 8:1 7:1 6:1 4:1 3:2 2:1
HAND LEVELS: High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Three of a Kind (36 x 3 = 108)
HUD: selecting_hand | A1 | $4 | H:2 D:0 | 123/300 | Boss:The Psychic | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `264` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `b28bbf9ce2e6a45abaf79938adad126dc9416587aef3a8eb84d65ceaddf662b8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `264` |

### Peak-Hand Turn Snapshot (Turn `6`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `66.0 x 4.0 = 264`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 92/300 | BestHand: 92
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] QS | [1] QD | [2] 9H | [3] 7S | [4] 3D | [5] 2S | [6] 2C | [7] 2D
DECK (21/52 left): S:5 H:5 C:5 D:6 | Ranks: A:2 Q:1 J:2 10:3 9:2 8:3 6:2 5:1 4:3 3:1 2:1
HAND LEVELS: Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (46 x 2 = 92)
HUD: selecting_hand | A1 | $4 | H:3 D:0 | 92/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,6,7]}}
</tool_call>
```


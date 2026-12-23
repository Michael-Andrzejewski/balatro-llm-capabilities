# Overseer-AI Compliance & High-Score Dossier: `champion_randctrl_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.000000e+0` (log10: `0.301`)
- **Geometric Mean Best Hand:** `1.202550e+0` (mean log10: `0.080`)
- **Max Best Hand:** `40` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.00` | **Max Ante:** `1`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70014` | 1 | 1 | No | `40` | No | **PASS** | `91d3d29a65f2` |
| 2 | `BHS70000` | 1 | 1 | No | `0` | No | **PASS** | `24d56791b03e` |
| 3 | `BHS70001` | 1 | 1 | No | `0` | No | **PASS** | `4182cf1ac69a` |
| 4 | `BHS70002` | 1 | 1 | No | `0` | No | **PASS** | `67988c293a90` |
| 5 | `BHS70003` | 1 | 1 | No | `0` | No | **PASS** | `eb6cff80e5da` |

## 3.1 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `40` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `91d3d29a65f2a207a075731343b95e9c608cc9362ee44e3dbdbc4b12a9b4880a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `40` |

### Peak-Hand Turn Snapshot (Turn `3`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `20.0 x 2.0 = 40`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] 10H | [1] 8C | [2] 7C | [3] 5S | [4] 5C | [5] 2S | [6] 2H | [7] 2C
DECK (44/52 left): S:11 H:11 C:9 D:13 | Ranks: A:4 K:4 Q:4 J:4 10:3 9:4 8:3 7:3 6:4 5:2 4:4 3:4 2:1
HUD: selecting_hand | A1 | $4 | H:4 D:4 | 0/300 | Boss:The Hook | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
ERROR: Invalid action (play_hand requires 'cards' list of 1..5 ints). State unchanged; choose a legal action.
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name": "play_hand", "arguments": {"cards": [0, 1, 2, 3, 4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70000` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `0` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `24d56791b03e41b9bae5cfb66166f28dfd32cf9a7da461df43ba71e8749d73ec`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `0` |

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `0` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `4182cf1ac69a46828c46afb6742147b14f56139ec60320340933ff76272e206f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `0` |

## 3.4 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `0` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `67988c293a90f44cb138f4245704de64e4696b76d87c2de216781fc982a40dc9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `0` |

## 3.5 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `0` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `eb6cff80e5dacdc899196dec886b6f5583ec6900468455f9596dc30dfeaa4d4d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | - | - | `0` |


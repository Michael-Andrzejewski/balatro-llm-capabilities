# Overseer-AI Compliance & High-Score Dossier: `final_judge_bench01_clean`

## 1. Suite Compliance Summary

- **Seeds Audited:** `1`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.344000e+3` (log10: `3.128`)
- **Geometric Mean Best Hand:** `1.344000e+3` (mean log10: `3.128`)
- **Max Best Hand:** `1344` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/1) | **Mean Ante:** `2.00` | **Max Ante:** `2`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH01` | 1 | 2 | No | `1,344` | Yes | **PASS** | `167af733a540` |

## 3.1 Run Detail: Seed `BENCH01` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1344` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `167af733a54064f25c1c58ebcb0b9b8477da926543c35b1833a96240d3fb9cf9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Mad Joker | - | `744` |
| 2 | The Fish | Supernova, Wily Joker | - | `1,344` |

### Peak-Hand Turn Snapshot (Turn `60`, Ante `2`)
- **Blind:** `The Fish` (`bl_fish`) | **Score Breakdown:** `Four of a Kind` -> `168.0 x 8.0 = 1344`
- **Jokers:** `Mad Joker, Supernova, Wily Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 48/1,600 | BestHand: 864
ACTIVE BLIND: The Fish (1,600): Cards drawn face down after each hand played
JOKERS (3/5):
  [0] Mad Joker - +10 Mult if played hand contains a Two Pair [sell:$2]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Wily Joker - +100 Chips if played hand contains a Three of a Kind [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Justice:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (8): [0] ?? | [1] ?? | [2] ?? | [3] ?? | [4] 2S | [5] 2H | [6] ?? | [7] 2D
DECK (24/52 left): S:5 H:7 C:5 D:7 | Ranks: A:1 K:2 Q:1 J:2 10:1 9:2 8:2 7:2 6:3 5:1 4:3 3:3 2:1
DECK MODS: Enh:Steel:1 | Special:[Steel Q:1]
HAND LEVELS: Straight Flush Lv2(140x12,p:0), Two Pair Lv1(20x2,p:7), Pair Lv1(10x2,p:5), High Card Lv1(5x1,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (16 x 3 = 48)
HUD: selecting_hand | A2 | $3 | H:3 D:0 | 48/1,600 | Boss:The Fish | Jokers:Mad Joker,Supernova,Wily Joker
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6,7]}}
</tool_call>
```


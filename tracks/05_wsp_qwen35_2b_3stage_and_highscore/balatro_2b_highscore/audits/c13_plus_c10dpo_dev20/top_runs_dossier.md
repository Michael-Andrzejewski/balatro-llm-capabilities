# Overseer-AI Compliance & High-Score Dossier: `c13_plus_c10dpo_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `6.364500e+2` (log10: `2.804`)
- **Geometric Mean Best Hand:** `2.145570e+2` (mean log10: `2.332`)
- **Max Best Hand:** `4521` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.30` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70007` | 1 | 4 | No | `4,521` | Yes | **PASS** | `4be92bf6fdc0` |
| 2 | `BHS70000` | 1 | 3 | No | `3,078` | Yes | **PASS** | `26fbeeb6cc0f` |
| 3 | `BHS70006` | 1 | 2 | No | `1,584` | Yes | **PASS** | `b353ba936c09` |
| 4 | `BHS70002` | 1 | 1 | No | `616` | Yes | **PASS** | `777c1d1a6bf6` |
| 5 | `BHS70010` | 1 | 1 | No | `616` | Yes | **PASS** | `3bbcc3b5b9f3` |

## 3.1 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `4521` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `4be92bf6fdc0574bb2f5d5c18425e2404926bba84c5cfbbd1d735f596ce41432`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Hanging Chad, Misprint | - | `760` |
| 2 | The Mark | Ride the Bus, Scholar | - | `2,484` |
| 3 | The Arm | Red Card | Reroll Surplus | `4,521` |
| 4 | - | - | Paint Brush | `2,450` |

### Peak-Hand Turn Snapshot (Turn `67`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `137.0 x 33.0 = 4521`
- **Jokers:** `Hanging Chad, Misprint, Ride the Bus, Scholar, Red Card`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 855/2,000 | BestHand: 2,484
ACTIVE BLIND: Small Blind (2,000)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Misprint - +0 to +23 Mult [sell:$2]
  [2] Ride the Bus - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [3] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [4] Red Card - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] AD | [1] 5C | [2] 5D | [3] 4C | [4] 3S | [5] 3H | [6] 3C | [7] 2D
DECK (21/52 left): S:5 H:4 C:8 D:4 | Ranks: A:1 K:2 Q:2 10:2 9:2 8:1 7:1 6:2 5:2 4:2 3:1 2:3
DECK MODS: Enh:Gold:1 | Special:[Gold K:1]
HAND LEVELS: High Card Lv2(15x2,p:10), Pair Lv1(10x2,p:3), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: High Card (45 x 19 = 855)
HUD: selecting_hand | A3 | $4 | H:3 D:0 | 855/2,000 | Boss:The Arm | Jokers:Hanging Chad,Misprint,Ride the Bus,Scholar,Red Card
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70000` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3078` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `26fbeeb6cc0fdd5f63f1a77115e1f41680d1a06936574b3b004a2c506afc0cec`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | To the Moon, Blue Joker, Swashbuckler | - | `1,000` |
| 2 | The Hook | Shoot the Moon, Wrathful Joker | - | `1,548` |
| 3 | - | - | - | `3,078` |

### Peak-Hand Turn Snapshot (Turn `61`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `114.0 x 27.0 = 3078`
- **Jokers:** `To the Moon, Blue Joker, Swashbuckler, Shoot the Moon, Wrathful Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/2,000 | BestHand: 1,548
ACTIVE BLIND: Small Blind (2,000)
JOKERS (5/5):
  [0] To the Moon - Extra $1 interest per $5 at end of round [sell:$2]
  [1] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [2] Swashbuckler (now:+8M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [3] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [4] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] AH | [1] 8S | [2] 7H | [3] 7C | [4] 6S | [5] 4S | [6] 3S | [7] 2S
DECK (28/52 left): S:6 H:5 C:10 D:7 | Ranks: A:2 K:2 Q:1 J:4 10:3 9:2 8:2 7:2 6:3 5:1 4:1 3:2 2:3
HAND LEVELS: Pair Lv2(25x3,p:0), Three of a Kind Lv2(50x5,p:0), Two Pair Lv2(40x3,p:0), High Card Lv1(5x1,p:5), Flush Lv1(35x4,p:4), Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: High Card (21 x 9 = 189)
HUD: selecting_hand | A3 | $2 | H:4 D:0 | 0/2,000 | Boss:The Mouth | Jokers:To the Moon,Blue Joker,Swashbuckler,Shoot the Moon,Wrathful Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,4,5,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1584` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `b353ba936c0921faf2ef29f3da139f41baded943c31aabcbde8f7451b4a4f7e2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Chaos the Clown, Walkie Talkie, Juggler | - | `1,350` |
| 2 | - | Wrathful Joker | - | `1,584` |

### Peak-Hand Turn Snapshot (Turn `40`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `88.0 x 18.0 = 1584`
- **Jokers:** `Chaos the Clown, Walkie Talkie, Juggler, Wrathful Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 125/800 | BestHand: 1,350
ACTIVE BLIND: Small Blind (800)
JOKERS (4/5):
  [0] Chaos the Clown - 1 free Reroll per shop [sell:$2]
  [1] Walkie Talkie - Played 10 or 4 gives +10 Chips and +4 Mult when scored [sell:$2]
  [2] Juggler - +1 hand size [sell:$2]
  [3] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (9): [0] QC | [1] 10H | [2] 10D | [3] 8S | [4] 4C | [5] 4D | [6] 3H | [7] 3C | [8] 2H
DECK (15/50 left): S:5 H:3 C:4 D:3 | Ranks: A:3 Q:1 9:1 7:1 6:1 5:2 4:1 3:2 2:3
HAND LEVELS: Pair Lv1(10x2,p:3), Flush Lv1(35x4,p:1), High Card Lv1(5x1,p:1), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: High Card (15 x 1 = 15)
HUD: selecting_hand | A2 | $1 | H:2 D:0 | 125/800 | Boss:The Head | Jokers:Chaos the Clown,Walkie Talkie,Juggler,Wrathful Joker
LEGAL TOOLS: play_hand(cards 0..8), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `616` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `777c1d1a6bf691abf2371837c406644eab3c441fa38293d96fffccd49aefa991`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Throwback | - | `616` |

### Peak-Hand Turn Snapshot (Turn `5`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Four of a Kind` -> `88.0 x 7.0 = 616`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] QS | [1] 7S | [2] 7H | [3] 7C | [4] 7D | [5] 6H | [6] 5C | [7] 2D
DECK (28/52 left): S:7 H:7 C:6 D:8 | Ranks: A:2 K:2 Q:2 J:2 10:3 9:3 8:3 6:2 5:1 4:3 3:2 2:3
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70010` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `616` | **Final Ante:** `1` | **Won Ante 8:** `False`
- **Final State Hash:** `3bbcc3b5b9f3825b26468de6dd5054b4f22e751c327a774c33d96e444f75fb25`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | - | Red Card, Burglar | - | `616` |

### Peak-Hand Turn Snapshot (Turn `5`, Ante `1`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Four of a Kind` -> `88.0 x 7.0 = 616`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/300 | BestHand: 0
ACTIVE BLIND: Small Blind (300)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] 10S | [1] 7S | [2] 7H | [3] 7C | [4] 7D | [5] 5S | [6] 3S | [7] 3C
DECK (25/52 left): S:6 H:8 C:6 D:5 | Ranks: A:4 K:3 Q:1 J:2 10:2 9:3 8:3 6:3 4:3 3:1
HUD: selecting_hand | A1 | $4 | H:4 D:0 | 0/300 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```


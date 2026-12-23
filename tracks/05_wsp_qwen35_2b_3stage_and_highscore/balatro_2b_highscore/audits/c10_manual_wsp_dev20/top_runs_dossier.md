# Overseer-AI Compliance & High-Score Dossier: `c10_manual_wsp_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.237350e+3` (log10: `3.092`)
- **Geometric Mean Best Hand:** `2.619079e+2` (mean log10: `2.418`)
- **Max Best Hand:** `11115` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.70` | **Max Ante:** `5`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70016` | 1 | 5 | No | `11,115` | Yes | **PASS** | `1dfae5964459` |
| 2 | `BHS70012` | 1 | 4 | No | `7,176` | Yes | **PASS** | `d3952aee43eb` |
| 3 | `BHS70000` | 1 | 4 | No | `2,640` | Yes | **PASS** | `ead2df6695c8` |
| 4 | `BHS70015` | 1 | 2 | No | `728` | Yes | **PASS** | `bb6e29809b71` |
| 5 | `BHS70002` | 1 | 2 | No | `720` | Yes | **PASS** | `21dcef3a4bb5` |

## 3.1 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `11115` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `1dfae596445934451a6c3f3bdb0a849f6330213ddebe6c9a7da83018dc6b9c9d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate, Faceless Joker, Abstract Joker | - | `408` |
| 2 | The Mouth | Red Card, Splash | - | `1,638` |
| 3 | The Mark | Sly Joker | - | `3,625` |
| 4 | The Goad | - | - | `4,620` |
| 5 | The Hook | - | - | `11,115` |

### Peak-Hand Turn Snapshot (Turn `155`, Ante `5`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `195.0 x 57.0 = 11115`
- **Jokers:** `Mail-In Rebate, Faceless Joker, Abstract Joker, Red Card, Splash, Sly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R12 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 0 HandSize: 7 | Score: 0/11,000 | BestHand: 4,620
ACTIVE BLIND: Small Blind (11,000)
JOKERS (6/6):
  [0] Mail-In Rebate (target:Q) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Faceless Joker - Earn $5 if 3+ face cards are discarded at once [sell:$2]
  [2] Abstract Joker [Neg] - +3 Mult for each Joker card [sell:$4]
  [3] Red Card (now:+3M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Splash - Every played card counts in scoring [sell:$1]
  [5] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: Mercury:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (7): [0] KS(PurpleSeal) | [1] KD(Glass,RedSeal) | [2] QH | [3] 8C | [4] 7H | [5] 6S | [6] 2S
DECK (22/49 left): S:4 H:6 C:5 D:7 | Ranks: A:3 K:2 Q:3 J:3 10:1 8:1 7:2 6:1 5:3 4:2 3:1
DECK MODS: Enh:Gold:1 | Special:[Gold K:1]
HAND LEVELS: Pair Lv8(115x9,p:13), High Card Lv4(35x4,p:3), Straight Lv2(60x7,p:1), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2), Two Pair Lv1(20x2,p:2) | MostPlayed:Pair
LAST PLAY: Pair (145 x 28 = 4,060)
HUD: selecting_hand | A5 | $1 | H:4 D:0 | 0/11,000 | Boss:The Hook | Jokers:Mail-In Rebate,Faceless Joker,Abstract Joker,Red Card,Splash,Sly Joker
LEGAL TOOLS: play_hand(cards 0..6), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `7176` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `d3952aee43ebb49390bc28eadc060ad464f6d4ba178ac96b056bf299eaffe365`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `880` |
| 2 | The Arm | - | - | `3,570` |
| 3 | The Fish | - | - | `1,955` |
| 4 | The House | - | - | `7,176` |

### Peak-Hand Turn Snapshot (Turn `110`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `156.0 x 46.0 = 7176`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/7,500 | BestHand: 3,570
ACTIVE BLIND: Big Blind (7,500)
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card (now:+6M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AS | [1] QH(Glass,PurpleSeal) | [2] QC | [3] QD | [4] 9H | [5] 8S | [6] 8H | [7] 3S
DECK (22/50 left): S:5 H:4 C:6 D:7 | Ranks: A:1 K:2 Q:1 J:2 10:2 9:2 7:2 6:2 5:2 4:3 3:1 2:2
HAND LEVELS: Pair Lv2(25x3,p:6), High Card Lv2(15x2,p:5), Two Pair Lv1(20x2,p:7), Flush Lv1(35x4,p:1), Four of a Kind Lv1(60x7,p:1), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (119 x 17 = 2,023)
HUD: selecting_hand | A4 | $1 | H:4 D:0 | 0/7,500 | Boss:The House | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70000` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2640` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `ead2df6695c859d1f4f45ef0836d0edc771f1c17eaa6243ce1a42fab8f32c542`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | To the Moon | - | `316` |
| 2 | The Hook | Blue Joker, Wrathful Joker | - | `1,180` |
| 3 | The Mouth | Popcorn | - | `2,640` |
| 4 | - | Scholar | - | `2,244` |

### Peak-Hand Turn Snapshot (Turn `90`, Ante `3`)
- **Blind:** `The Mouth` (`bl_mouth`) | **Score Breakdown:** `Three of a Kind` -> `110.0 x 24.0 = 2640`
- **Jokers:** `To the Moon, Blue Joker, Wrathful Joker, Popcorn`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/4,000 | BestHand: 2,350
ACTIVE BLIND: The Mouth (4,000): Play only 1 hand type this round
JOKERS (4/5):
  [0] To the Moon - Extra $1 interest per $5 at end of round [sell:$2]
  [1] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [2] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
  [3] Popcorn (now:+16M) - +20 Mult, -4 Mult per round played [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KC | [1] JD | [2] 5S | [3] 3S | [4] 3D | [5] 2S | [6] 2H | [7] 2C
DECK (27/54 left): S:8 H:6 C:7 D:6 | Ranks: A:1 K:1 Q:1 J:2 10:4 9:2 8:3 7:3 6:4 5:2 4:1 3:1 2:2
HAND LEVELS: Two Pair Lv2(40x3,p:5), Full House Lv2(65x6,p:4), Three of a Kind Lv2(50x5,p:2), Pair Lv1(10x2,p:8), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:2), Four of a Kind Lv1(60x7,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (78 x 21 = 1,638)
HUD: selecting_hand | A3 | $2 | H:4 D:0 | 0/4,000 | Boss:The Mouth | Jokers:To the Moon,Blue Joker,Wrathful Joker,Popcorn
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,5,6,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `728` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `bb6e29809b7191c9815ff08d8d4e4cdbe83a9da2aabf82aa2d888f294d78d5e9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `728` |
| 2 | - | Drunkard, Hologram, Hack, Red Card | - | `120` |

### Peak-Hand Turn Snapshot (Turn `7`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Four of a Kind` -> `104.0 x 7.0 = 728`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/600 | BestHand: 0
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
TAGS: Investment Tag (After defeating the Boss Blind, gain $25)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] AH | [2] AC | [3] AD | [4] KC | [5] QH | [6] 10D | [7] 2C
DECK (25/52 left): S:8 H:6 C:6 D:5 | Ranks: K:2 Q:2 J:2 9:2 8:3 7:3 6:2 5:2 4:2 3:2 2:3
HUD: selecting_hand | A1 | $8 | H:4 D:0 | 0/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `720` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `21dcef3a4bb5be584582e31c0f138f2c6edbd2bf0582824e0771610dac66bfb8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Even Steven, Merry Andy | - | `700` |
| 2 | - | Sixth Sense, Hallucination | - | `720` |

### Peak-Hand Turn Snapshot (Turn `41`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `40.0 x 18.0 = 720`
- **Jokers:** `Even Steven, Merry Andy, Sixth Sense`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 0 HandSize: 7 | Score: 0/800 | BestHand: 700
ACTIVE BLIND: Small Blind (800)
JOKERS (3/5):
  [0] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [1] Merry Andy - +3 discards each round, -1 hand size [sell:$3]
  [2] Sixth Sense - If first hand of round is a single 6, destroy it and create a Spectral [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (7): [0] KS | [1] QC | [2] 8S | [3] 8D | [4] 7S | [5] 2C | [6] 2D
DECK (12/52 left): S:2 H:6 C:3 D:1 | Ranks: A:1 K:1 J:2 10:1 9:2 8:1 6:1 5:1 4:1 2:1
HAND LEVELS: Two Pair Lv1(20x2,p:3), Four of a Kind Lv1(60x7,p:1), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Four of a Kind (100 x 7 = 700)
HUD: selecting_hand | A2 | $3 | H:4 D:0 | 0/800 | Boss:The Manacle | Jokers:Even Steven,Merry Andy,Sixth Sense
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```


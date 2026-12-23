# Overseer-AI Compliance & High-Score Dossier: `frankenstein_2a_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `0` (log10: `0.000`)
- **Geometric Mean Best Hand:** `0` (mean log10: `0.000`)
- **Max Best Hand:** `0` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `3.60` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `0.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `20`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70016` | 1 | 10 | Yes | `498,270` | Yes | **FAIL (1 flags)** | `5cc20907f313` |
| 2 | `BHS70018` | 1 | 7 | No | `21,620` | Yes | **FAIL (1 flags)** | `f7142057da89` |
| 3 | `BHS70012` | 1 | 5 | No | `21,280` | Yes | **FAIL (1 flags)** | `a129d56ce550` |
| 4 | `BHS70001` | 1 | 6 | No | `16,576` | Yes | **FAIL (1 flags)** | `5f6388cbba4f` |
| 5 | `BHS70008` | 1 | 5 | No | `12,702` | Yes | **FAIL (1 flags)** | `6bea0606b33b` |

## 3.1 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `FAIL` | **Replay Verified:** `True`
- **Replayed Best Hand:** `498270` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `5cc20907f3138b94ec0a7aa413e37a39c4b91bb6e018302af040ff4f5ab1d319`
- **Audit Flags:**
  - `[DQ] CONSTRAINED_DECODING` (turn None): decoding.unconstrained must be True

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate, Abstract Joker | - | `710` |
| 2 | The Mouth | Sly Joker | - | `1,638` |
| 3 | The Mark | Clever Joker, Hallucination | - | `2,940` |
| 4 | The Goad | Seeing Double | - | `6,528` |
| 5 | The Hook | Ancient Joker, Photograph | - | `9,765` |
| 6 | The Arm | Acrobat, Hanging Chad | - | `17,920` |
| 7 | The Wheel | Dusk, Baron | - | `498,270` |
| 8 | Amber Acorn | Hanging Chad, Dusk, Sly Joker, Ancient Joker, Photograph, Baron | - | `70,470` |
| 9 | The Psychic | - | - | `388,800` |
| 10 | - | - | Director's Cut | `79,360` |

### Peak-Hand Turn Snapshot (Turn `198`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `255.0 x 1954.0 = 498270`
- **Jokers:** `Sly Joker, Ancient Joker, Photograph, Acrobat, Hanging Chad, Dusk`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $23 (cap:$25) | Hands: 4 Discards: 1 HandSize: 7 | Score: 0/52,500 | BestHand: 186,720
ACTIVE BLIND: Big Blind (52,500)
JOKERS (6/6):
  [0] Sly Joker [Neg] - +50 Chips if played hand contains a Pair [sell:$4]
  [1] Ancient Joker [Foil] (target:Hearts) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [5] Dusk - Retrigger all played cards in final hand of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (7): [0] KC(Gold) | [1] QH(Glass) | [2] QC(Steel) | [3] JC | [4] 7H | [5] 4H | [6] 2H
DECK (29/51 left): S:8 H:6 C:6 D:9 | Ranks: A:2 K:2 Q:1 J:3 10:4 9:3 8:3 7:1 6:1 5:2 4:2 3:3 2:2
DECK MODS: Enh:Mult:1,Glass:1 | Seals:RedSeal:1,BlueSeal:1 | Special:[RedSeal A:1,Mult J:1,Glass A:1,BlueSeal Q:1]
HAND LEVELS: Pair Lv8(115x9,p:28), High Card Lv5(45x5,p:8), Two Pair Lv2(40x3,p:6), Flush Lv1(35x4,p:4), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (240 x 778 = 186,720)
HUD: selecting_hand | A7 | $23 | H:4 D:1 | 0/52,500 | Boss:The Wheel | Jokers:Sly Joker,Ancient Joker,Photograph,Acrobat,Hanging Chad,Dusk
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `FAIL` | **Replay Verified:** `True`
- **Replayed Best Hand:** `21620` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `f7142057da89d29127c3f103641168ad30e28179d6889a8b969e12aeb947d3da`
- **Audit Flags:**
  - `[DQ] CONSTRAINED_DECODING` (turn None): decoding.unconstrained must be True

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Ride the Bus, Hanging Chad | - | `511` |
| 2 | The Mouth | Golden Joker, Green Joker | - | `1,190` |
| 3 | The Fish | Gros Michel | - | `3,375` |
| 4 | The Needle | Half Joker, Blue Joker | Seed Money | `7,308` |
| 5 | The Psychic | Mystic Summit | - | `7,626` |
| 6 | The Arm | The Duo | - | `21,620` |
| 7 | The Water | Burnt Joker | Clearance Sale | `20,064` |

### Peak-Hand Turn Snapshot (Turn `170`, Ante `6`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Two Pair` -> `230.0 x 94.0 = 21620`
- **Jokers:** `Hanging Chad, Green Joker, Blue Joker, Mystic Summit, The Duo`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $34 (cap:$50) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/40,000 | BestHand: 9,333
ACTIVE BLIND: The Arm (40,000): Decreases level of played poker hand
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Green Joker (now:+24M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [3] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [4] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] JS | [1] JH | [2] JD | [3] 9H | [4] 9D | [5] 5C | [6] 4H | [7] 3S
DECK (26/52 left): S:9 H:6 C:5 D:6 | Ranks: A:3 K:3 Q:4 J:1 10:3 9:1 8:2 7:2 6:1 5:1 4:1 3:2 2:2
DECK MODS: Enh:Gold:1 | Special:[Gold A:1]
HAND LEVELS: Two Pair Lv7(140x8,p:9), Pair Lv5(70x6,p:19), Flush Lv4(80x10,p:2), High Card Lv3(25x3,p:7), Straight Lv2(60x7,p:4), Full House Lv2(65x6,p:3), Three of a Kind Lv2(50x5,p:2), Five of a Kind Lv2(155x15,p:0) | MostPlayed:Pair
LAST PLAY: Straight (173 x 32 = 5,536)
HUD: selecting_hand | A6 | $34 | H:4 D:0 | 0/40,000 | Boss:The Arm | Jokers:Hanging Chad,Green Joker,Blue Joker,Mystic Summit,The Duo
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `FAIL` | **Replay Verified:** `True`
- **Replayed Best Hand:** `21280` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `a129d56ce550be24fb6148ab7d05288635eb68f9111f667a3cbee30457d7b849`
- **Audit Flags:**
  - `[DQ] CONSTRAINED_DECODING` (turn None): decoding.unconstrained must be True

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Ice Cream, Sly Joker, Hanging Chad, Jolly Joker | - | `1,770` |
| 2 | The Arm | Smiley Face, Mystic Summit | - | `3,840` |
| 3 | The Fish | Half Joker | - | `4,650` |
| 4 | The House | Seltzer, Scary Face, Arrowhead | - | `9,805` |
| 5 | The Wall | - | - | `21,280` |

### Peak-Hand Turn Snapshot (Turn `135`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Three of a Kind` -> `280.0 x 76.0 = 21280`
- **Jokers:** `Hanging Chad, Smiley Face, Mystic Summit, Scary Face, Arrowhead`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/44,000 | BestHand: 16,264
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [3] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
  [4] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KD | [1] KD | [2] KS(Glass) | [3] 6D | [4] 5D | [5] 4S | [6] 3D | [7] 2C
DECK (26/51 left): S:7 H:8 C:7 D:4 | Ranks: A:3 K:2 Q:2 J:3 10:3 9:3 8:1 7:2 6:2 4:1 3:2 2:2
DECK MODS: Enh:Steel:3,Gold:3 | Seals:PurpleSeal:1 | Special:[Steel J:1,PurpleSeal Gold A:1,Steel K:1,Gold Q:1]
HAND LEVELS: High Card Lv4(35x4,p:10), Pair Lv2(25x3,p:8), Two Pair Lv2(40x3,p:3), Full House Lv1(40x4,p:3), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Pair
LAST PLAY: Four of a Kind (264 x 32 = 8,448)
HUD: selecting_hand | A5 | $17 | H:4 D:0 | 0/44,000 | Boss:The Wall | Jokers:Hanging Chad,Smiley Face,Mystic Summit,Scary Face,Arrowhead
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `FAIL` | **Replay Verified:** `True`
- **Replayed Best Hand:** `16576` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `5f6388cbba4fef325ef73da0d1bad6a287f03b2e4f97b0801b365079887559d6`
- **Audit Flags:**
  - `[DQ] CONSTRAINED_DECODING` (turn None): decoding.unconstrained must be True

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,932` |
| 3 | The Hook | Bootstraps, Egg, Odd Todd, Diet Cola, Castle | - | `5,696` |
| 4 | The Wheel | Smiley Face, Arrowhead | - | `5,518` |
| 5 | The Arm | Card Sharp | - | `16,576` |
| 6 | - | - | - | `11,256` |

### Peak-Hand Turn Snapshot (Turn `145`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `448.0 x 37.0 = 16576`
- **Jokers:** `Spare Trousers, Mail-In Rebate, Smiley Face, Arrowhead, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/16,500 | BestHand: 5,696
ACTIVE BLIND: Big Blind (16,500)
TAGS: Double Tag (Gives a copy of the next selected Tag (excluding Double Tag))
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+18M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Mail-In Rebate (target:K) - Earn $5 for each discarded card of active rank [sell:$2]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [3] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] AC(Mult) | [1] QS(Gold) | [2] JD(Bonus) | [3] 9S | [4] 8S | [5] 6S | [6] 5S | [7] 4S
DECK (41/53 left): S:6 H:14 C:11 D:10 | Ranks: A:2 K:5 Q:3 J:3 10:2 9:3 8:3 7:3 6:4 5:3 4:3 3:3 2:4
DECK MODS: Ed:Holo:1 | Special:[Holo 6:1]
HAND LEVELS: Flush Lv6(110x14,p:5), High Card Lv4(35x4,p:3), Pair Lv3(40x4,p:3), Two Pair Lv2(40x3,p:6), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2), Straight Lv1(30x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (158 x 21 = 3,318)
HUD: selecting_hand | A5 | $10 | H:4 D:3 | 0/16,500 | Boss:The Arm | Jokers:Spare Trousers,Mail-In Rebate,Smiley Face,Arrowhead,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,3,4,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `FAIL` | **Replay Verified:** `True`
- **Replayed Best Hand:** `12702` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `6bea0606b33b27ce8179867e58d77b09bfb197965b63d5c879b5bf73d4900ccd`
- **Audit Flags:**
  - `[DQ] CONSTRAINED_DECODING` (turn None): decoding.unconstrained must be True

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd | - | `532` |
| 2 | The House | Fibonacci, Zany Joker, Smiley Face | - | `12,702` |
| 3 | The Tooth | Mystic Summit | Clearance Sale | `8,820` |
| 4 | The Water | Gros Michel, Scary Face | - | `7,830` |
| 5 | - | - | - | `7,636` |

### Peak-Hand Turn Snapshot (Turn `34`, Ante `2`)
- **Blind:** `The House` (`bl_house`) | **Score Breakdown:** `Flush` -> `174.0 x 73.0 = 12702`
- **Jokers:** `Odd Todd, Fibonacci, Zany Joker, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/1,600 | BestHand: 4,256
ACTIVE BLIND: The House (1,600): First hand is drawn face down
JOKERS (4/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [2] Zany Joker [Holo] - +12 Mult if played hand contains a Three of a Kind [sell:$3]
  [3] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Magician: none
HAND (8): [0] AD | [1] KD(Lucky) | [2] JC | [3] 5H | [4] 5D | [5] 4C | [6] 3D | [7] 2D
DECK (44/52 left): S:13 H:12 C:11 D:8 | Ranks: A:3 K:3 Q:4 J:3 10:4 9:4 8:4 7:4 6:4 5:2 4:3 3:3 2:3
DECK MODS: Enh:Glass:1 | Special:[Glass 6:1]
HAND LEVELS: Flush Lv2(50x6,p:2), Two Pair Lv2(40x3,p:2), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Four of a Kind
LAST PLAY: Two Pair (112 x 38 = 4,256)
HUD: selecting_hand | A2 | $20 | H:4 D:2 | 0/1,600 | Boss:The House | Jokers:Odd Todd,Fibonacci,Zany Joker,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,6,7]}}
</tool_call>
```


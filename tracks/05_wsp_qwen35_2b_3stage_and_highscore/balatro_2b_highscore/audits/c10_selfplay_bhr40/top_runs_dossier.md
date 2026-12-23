# Overseer-AI Compliance & High-Score Dossier: `c10_selfplay_bhr40`

## 1. Suite Compliance Summary

- **Seeds Audited:** `40`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.326500e+2` (log10: `2.726`)
- **Geometric Mean Best Hand:** `1.878840e+2` (mean log10: `2.274`)
- **Max Best Hand:** `4984` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/40) | **Mean Ante:** `1.38` | **Max Ante:** `5`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHR10015` | 1 | 5 | No | `4,984` | Yes | **PASS** | `87824111bef4` |
| 2 | `BHR10009` | 1 | 5 | No | `4,472` | Yes | **PASS** | `036ac5a5f5f9` |
| 3 | `BHR10032` | 1 | 4 | No | `3,910` | Yes | **PASS** | `0fca83656d31` |
| 4 | `BHR10017` | 1 | 2 | No | `1,495` | Yes | **PASS** | `ea1295f396c2` |
| 5 | `BHR10038` | 1 | 3 | No | `1,056` | Yes | **PASS** | `8567df2cd4ce` |

## 3.1 Run Detail: Seed `BHR10015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `4984` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `87824111bef46f7218ed3cefb073eda789f9423b129a1570c099ff63c4740238`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Green Joker, Egg | - | `406` |
| 2 | The Mouth | Popcorn | - | `2,030` |
| 3 | The Eye | Supernova, Chaos the Clown | - | `3,471` |
| 4 | The Wheel | Photograph | - | `3,977` |
| 5 | The Pillar | - | - | `4,984` |

### Peak-Hand Turn Snapshot (Turn `96`, Ante `5`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Pair` -> `89.0 x 56.0 = 4984`
- **Jokers:** `Green Joker, Egg, Supernova, Chaos the Clown, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/22,000 | BestHand: 4,743
ACTIVE BLIND: The Pillar (22,000): Cards played previously this Ante are debuffed
JOKERS (5/5):
  [0] Green Joker (now:+29M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Egg - Gains $3 of sell value at end of round [sell:$38]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Chaos the Clown [Foil] - 1 free Reroll per shop [sell:$3]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KC(DEBUFF) | [1] QH(DEBUFF) | [2] 10C | [3] 8D(Gold,DEBUFF) | [4] 7H | [5] 7C | [6] 6S(DEBUFF) | [7] 6D
DECK (43/51 left): S:10 H:11 C:9 D:13 | Ranks: A:3 K:4 Q:5 J:2 10:3 9:3 8:3 7:2 6:2 5:4 4:4 3:4 2:4
DECK MODS: Enh:Glass:1 | Seals:RedSeal:1 | Special:[RedSeal Glass 7:1]
HAND LEVELS: High Card Lv4(35x4,p:5), Pair Lv2(25x3,p:22), Two Pair Lv2(40x3,p:6), Three of a Kind Lv1(30x3,p:4) | MostPlayed:Pair
LAST PLAY: Three of a Kind (113 x 36 = 4,068)
HUD: selecting_hand | A5 | $1 | H:4 D:4 | 0/22,000 | Boss:The Pillar | Jokers:Green Joker,Egg,Supernova,Chaos the Clown,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHR10009` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `4472` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `036ac5a5f5f9f1cd4ce49bbb75371b8f08ea3b2440f9423c3cc7fe677c9ef963`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Gluttonous Joker, Joker | - | `720` |
| 2 | The Mark | Sly Joker, Abstract Joker, Chaos the Clown | - | `4,212` |
| 3 | The Mouth | - | - | `3,525` |
| 4 | The Wheel | - | - | `4,472` |
| 5 | - | - | - | `4,056` |

### Peak-Hand Turn Snapshot (Turn `69`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `172.0 x 26.0 = 4472`
- **Jokers:** `Gluttonous Joker, Joker, Sly Joker, Abstract Joker, Chaos the Clown`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/7,500 | BestHand: 4,212
ACTIVE BLIND: Big Blind (7,500)
JOKERS (5/5):
  [0] Gluttonous Joker - Played Clubs give +3 Mult when scored [sell:$2]
  [1] Joker - +4 Mult [sell:$1]
  [2] Sly Joker [Foil] - +50 Chips if played hand contains a Pair [sell:$2]
  [3] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [4] Chaos the Clown - 1 free Reroll per shop [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: The Devil:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (8): [0] KH | [1] KD(Gold) | [2] JD | [3] 10H(GoldSeal) | [4] 4S | [5] 4H | [6] 4C | [7] 3C
DECK (45/53 left): S:13 H:9 C:12 D:11 | Ranks: A:4 K:2 Q:3 J:4 10:3 9:4 8:4 7:4 6:4 5:4 4:1 3:4 2:4
DECK MODS: Enh:Gold:1,Mult:1 | Seals:BlueSeal:1 | Special:[Gold K:1,BlueSeal Mult 3:1]
HAND LEVELS: Pair Lv2(25x3,p:9), High Card Lv2(15x2,p:4), Two Pair Lv1(20x2,p:2), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (145 x 22 = 3,190)
HUD: selecting_hand | A4 | $2 | H:4 D:4 | 0/7,500 | Boss:The Wheel | Jokers:Gluttonous Joker,Joker,Sly Joker,Abstract Joker,Chaos the Clown
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHR10032` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3910` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `0fca83656d3106654a3780bf5d486b68a87320a09529e703d6c71a0fefc21964`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Banner, Red Card | - | `776` |
| 2 | The Wheel | Green Joker, Golden Joker, Mail-In Rebate | - | `1,552` |
| 3 | The Tooth | - | - | `3,910` |
| 4 | - | - | - | `3,738` |

### Peak-Hand Turn Snapshot (Turn `54`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `230.0 x 17.0 = 3910`
- **Jokers:** `Banner, Red Card, Green Joker, Golden Joker, Mail-In Rebate`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/3,000 | BestHand: 2,600
ACTIVE BLIND: Big Blind (3,000)
JOKERS (5/5):
  [0] Banner - +30 Chips for each remaining discard [sell:$2]
  [1] Red Card (now:+6M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [2] Green Joker (now:+5M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Golden Joker - Earn $4 at end of round [sell:$3]
  [4] Mail-In Rebate (target:A) - Earn $5 for each discarded card of active rank [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] AD | [1] KD | [2] JS | [3] JH | [4] JD(Bonus) | [5] 10D | [6] 5C | [7] 3C
DECK (44/52 left): S:12 H:12 C:11 D:9 | Ranks: A:3 K:3 Q:4 J:1 10:3 9:4 8:4 7:4 6:4 5:3 4:4 3:3 2:4
DECK MODS: Enh:Bonus:1,Gold:1 | Special:[Bonus A:1,Gold J:1]
HAND LEVELS: High Card Lv2(15x2,p:5), Three of a Kind Lv2(50x5,p:2), Two Pair Lv1(20x2,p:3), Pair Lv1(10x2,p:2), Straight Lv1(30x4,p:2) | MostPlayed:High Card
LAST PLAY: Three of a Kind (200 x 13 = 2,600)
HUD: selecting_hand | A3 | $0 | H:4 D:4 | 0/3,000 | Boss:The Tooth | Jokers:Banner,Red Card,Green Joker,Golden Joker,Mail-In Rebate
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHR10017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1495` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `ea1295f396c2eeba69b62fa5aff35185241e590c11f51f8ce289ebb23cb5d2fd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Hanging Chad, Smiley Face, Riff-raff, Runner, Droll Joker | - | `1,100` |
| 2 | The Wheel | - | - | `1,495` |

### Peak-Hand Turn Snapshot (Turn `24`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `65.0 x 23.0 = 1495`
- **Jokers:** `Hanging Chad, Smiley Face, Riff-raff, Runner, Droll Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 183/1,200 | BestHand: 1,100
ACTIVE BLIND: Big Blind (1,200)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [3] Runner - Gains +15 Chips if played hand contains a Straight [sell:$2]
  [4] Droll Joker - +10 Mult if played hand contains a Flush [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KH | [1] JS | [2] JC | [3] 10D | [4] 8S | [5] 8D | [6] 7C | [7] 6D
DECK (42/52 left): S:10 H:12 C:11 D:9 | Ranks: A:4 K:3 Q:4 J:2 10:3 9:2 8:2 7:3 6:3 5:4 4:4 3:4 2:4
DECK MODS: Enh:Steel:1 | Special:[Steel A:1]
HAND LEVELS: Pair Lv2(25x3,p:3), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Three of a Kind
LAST PLAY: Pair (61 x 3 = 183)
HUD: selecting_hand | A2 | $3 | H:3 D:4 | 183/1,200 | Boss:The Wheel | Jokers:Hanging Chad,Smiley Face,Riff-raff,Runner,Droll Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHR10038` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1056` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `8567df2cd4ce3a36cd5024ddf22d1a8e1b36acc49a6534860d575ff180965b88`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Riff-raff, Chaos the Clown, Ice Cream, Joker, Mystic Summit | - | `912` |
| 2 | The Wheel | - | - | `1,056` |
| 3 | - | - | - | `760` |

### Peak-Hand Turn Snapshot (Turn `34`, Ante `2`)
- **Blind:** `The Wheel` (`bl_wheel`) | **Score Breakdown:** `Pair` -> `132.0 x 8.0 = 1056`
- **Jokers:** `Riff-raff, Chaos the Clown, Ice Cream, Joker, Mystic Summit`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/1,600 | BestHand: 994
ACTIVE BLIND: The Wheel (1,600): 1 in 7 cards get drawn face down
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Chaos the Clown - 1 free Reroll per shop [sell:$2]
  [2] Ice Cream (now:+70C) - +100 Chips, -5 Chips per hand played [sell:$2]
  [3] Joker - +4 Mult [sell:$1]
  [4] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] AS | [1] AD | [2] QD | [3] JS | [4] 10H | [5] 7S | [6] 3S | [7] 2D
DECK (45/53 left): S:9 H:13 C:13 D:10 | Ranks: A:1 K:3 Q:3 J:4 10:3 9:5 8:4 7:3 6:4 5:4 4:4 3:4 2:3
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal 3:1]
HAND LEVELS: Pair Lv3(40x4,p:3), Two Pair Lv1(20x2,p:5), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Pair (123 x 8 = 984)
HUD: selecting_hand | A2 | $0 | H:4 D:4 | 0/1,600 | Boss:The Wheel | Jokers:Riff-raff,Chaos the Clown,Ice Cream,Joker,Mystic Summit
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


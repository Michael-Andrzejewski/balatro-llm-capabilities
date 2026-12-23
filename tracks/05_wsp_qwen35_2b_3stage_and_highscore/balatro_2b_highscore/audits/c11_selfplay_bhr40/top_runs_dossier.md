# Overseer-AI Compliance & High-Score Dossier: `c11_selfplay_bhr40`

## 1. Suite Compliance Summary

- **Seeds Audited:** `40`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.740750e+2` (log10: `2.759`)
- **Geometric Mean Best Hand:** `1.984875e+2` (mean log10: `2.298`)
- **Max Best Hand:** `5957` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/40) | **Mean Ante:** `1.27` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHR20001` | 1 | 4 | No | `5,957` | Yes | **PASS** | `3937b1de4a9e` |
| 2 | `BHR20003` | 1 | 3 | No | `4,050` | Yes | **PASS** | `6955a5ec5780` |
| 3 | `BHR20006` | 1 | 4 | No | `3,400` | Yes | **PASS** | `d10022286c46` |
| 4 | `BHR20016` | 1 | 2 | No | `2,368` | Yes | **PASS** | `77c71bc0e958` |
| 5 | `BHR20032` | 1 | 2 | No | `1,200` | Yes | **PASS** | `09f02c99a905` |

## 3.1 Run Detail: Seed `BHR20001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5957` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `3937b1de4a9ef03edf73103b38535ee8ad66dd41159cf028b04ae0e1fe6ef068`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Bloodstone, Popcorn | - | `1,890` |
| 2 | The Needle | Hanging Chad, Castle | - | `1,615` |
| 3 | The Psychic | Supernova, Jolly Joker | - | `2,240` |
| 4 | The Mouth | - | - | `5,957` |

### Peak-Hand Turn Snapshot (Turn `112`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `161.0 x 37.0 = 5957`
- **Jokers:** `Bloodstone, Hanging Chad, Castle, Supernova, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 3,654/7,500 | BestHand: 3,936
ACTIVE BLIND: Big Blind (7,500)
JOKERS (5/5):
  [0] Bloodstone - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Castle (now:+102C, target:Hearts) - Gains +3 Chips per discarded card of active suit [sell:$3]
  [3] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AC(Glass,RedSeal) | [1] KD | [2] QS(GoldSeal) | [3] 10S | [4] 9C | [5] 5H | [6] 4H | [7] 2C
DECK (25/54 left): S:6 H:4 C:7 D:8 | Ranks: A:2 K:2 Q:2 J:2 10:2 9:1 8:2 7:3 6:1 5:2 4:2 3:2 2:2
DECK MODS: Enh:Gold:1 | Special:[Gold K:1]
HAND LEVELS: Pair Lv3(40x4,p:9), Two Pair Lv3(60x4,p:2), High Card Lv2(15x2,p:4), Four of a Kind Lv2(90x10,p:1), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (174 x 21 = 3,654)
HUD: selecting_hand | A4 | $2 | H:3 D:0 | 3,654/7,500 | Boss:The Mouth | Jokers:Bloodstone,Hanging Chad,Castle,Supernova,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHR20003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `4050` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `6955a5ec578057eca678add3ee176979f59256d9277d91dc2f961ee10454afe1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Photograph, Lusty Joker | - | `2,988` |
| 2 | The House | DNA, Sly Joker | - | `2,090` |
| 3 | The Eye | Drunkard | - | `4,050` |

### Peak-Hand Turn Snapshot (Turn `60`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Four of a Kind` -> `150.0 x 27.0 = 4050`
- **Jokers:** `Photograph, Lusty Joker, DNA, Sly Joker, Drunkard`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R6 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/2,000 | BestHand: 2,988
ACTIVE BLIND: Small Blind (2,000)
JOKERS (5/5):
  [0] Photograph [Holo] - First played face card gives X2 Mult when scored [sell:$4]
  [1] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
  [2] DNA - If first hand of round is 1 card, add permanent copy to deck and draw it [sell:$4]
  [3] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [4] Drunkard - +1 discard each round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] KS | [1] KH | [2] KC | [3] KD | [4] 8D | [5] 4S | [6] 4C | [7] 4D
DECK (20/49 left): S:6 H:3 C:5 D:6 | Ranks: K:1 J:2 10:2 9:2 8:2 7:1 6:3 5:2 3:3 2:2
HAND LEVELS: High Card Lv1(5x1,p:5), Flush Lv1(35x4,p:2), Pair Lv1(10x2,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:High Card
LAST PLAY: Three of a Kind (110 x 19 = 2,090)
HUD: selecting_hand | A3 | $4 | H:4 D:0 | 0/2,000 | Boss:The Eye | Jokers:Photograph,Lusty Joker,DNA,Sly Joker,Drunkard
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHR20006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3400` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `d10022286c4685c6dd4708228fd4d2bdd35f90e5bdc4a6042a8a207a6fb805fb`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Swashbuckler, Misprint, Crazy Joker | - | `938` |
| 2 | The Goad | Half Joker, Joker | - | `1,680` |
| 3 | The Club | - | - | `3,400` |
| 4 | The Window | - | - | `3,192` |

### Peak-Hand Turn Snapshot (Turn `69`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Four of a Kind` -> `100.0 x 34.0 = 3400`
- **Jokers:** `Swashbuckler, Misprint, Crazy Joker, Half Joker, Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/2,000 | BestHand: 1,680
ACTIVE BLIND: Small Blind (2,000)
JOKERS (5/5):
  [0] Swashbuckler (now:+7M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] Misprint - +0 to +23 Mult [sell:$2]
  [2] Crazy Joker - +12 Mult if played hand contains a Straight [sell:$2]
  [3] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [4] Joker - +4 Mult [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AD | [1] KS | [2] KH | [3] KC | [4] KD | [5] 9S | [6] 8C | [7] 6S
DECK (26/52 left): S:6 H:8 C:4 D:8 | Ranks: Q:2 J:3 10:2 9:3 8:2 7:2 6:2 5:2 4:2 3:2 2:4
HAND LEVELS: Pair Lv3(40x4,p:4), High Card Lv2(15x2,p:3), Two Pair Lv2(40x3,p:1), Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (33 x 44 = 1,452)
HUD: selecting_hand | A3 | $1 | H:4 D:0 | 0/2,000 | Boss:The Club | Jokers:Swashbuckler,Misprint,Crazy Joker,Half Joker,Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHR20016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2368` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `77c71bc0e9583c7748d96eea221301ab859abca8af76e89341cd3d0ac36aa81f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Mail-In Rebate, Flash Card | - | `624` |
| 2 | The Needle | Raised Fist, Burnt Joker | - | `2,368` |

### Peak-Hand Turn Snapshot (Turn `41`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `74.0 x 32.0 = 2368`
- **Jokers:** `Mail-In Rebate, Flash Card`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/800 | BestHand: 624
ACTIVE BLIND: Small Blind (800)
JOKERS (2/5):
  [0] Mail-In Rebate (target:6) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Flash Card [Holo] - Gains +2 Mult per reroll in shop [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: The Magician: none
HAND (8): [0] JS(Bonus) | [1] JD(Lucky) | [2] 10S | [3] 8D | [4] 6H | [5] 4C | [6] 2H | [7] 2D
DECK (26/52 left): S:7 H:3 C:9 D:7 | Ranks: A:2 K:2 Q:3 J:2 10:2 9:2 8:2 7:2 6:3 5:2 4:1 3:2 2:1
HAND LEVELS: High Card Lv2(15x2,p:0), Two Pair Lv1(20x2,p:5), Pair Lv1(10x2,p:3), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (52 x 12 = 624)
HUD: selecting_hand | A2 | $0 | H:4 D:0 | 0/800 | Boss:The Needle | Jokers:Mail-In Rebate,Flash Card
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHR20032` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1200` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `09f02c99a905d2ce1904b09dbaca721075a5a447ec0b3ac728b70f2d346b0f70`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Green Joker, Smiley Face, Raised Fist | - | `676` |
| 2 | - | Swashbuckler, Banner | - | `1,200` |

### Peak-Hand Turn Snapshot (Turn `38`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `48.0 x 25.0 = 1200`
- **Jokers:** `Green Joker, Smiley Face, Raised Fist, Swashbuckler`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 764/800 | BestHand: 676
ACTIVE BLIND: Small Blind (800)
JOKERS (4/5):
  [0] Green Joker (now:+2M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [3] Swashbuckler (now:+6M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] KC | [1] QS | [2] QH | [3] 9H | [4] 4H | [5] 4C | [6] 2S | [7] 2D
DECK (15/52 left): S:2 H:4 C:3 D:6 | Ranks: K:2 Q:1 J:1 10:2 9:1 8:1 7:1 6:1 5:2 4:1 3:1 2:1
HAND LEVELS: Pair Lv1(10x2,p:4), Two Pair Lv1(20x2,p:3), High Card Lv1(5x1,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (15 x 18 = 270)
HUD: selecting_hand | A2 | $3 | H:2 D:0 | 764/800 | Boss:The Water | Jokers:Green Joker,Smiley Face,Raised Fist,Swashbuckler
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5]}}
</tool_call>
```


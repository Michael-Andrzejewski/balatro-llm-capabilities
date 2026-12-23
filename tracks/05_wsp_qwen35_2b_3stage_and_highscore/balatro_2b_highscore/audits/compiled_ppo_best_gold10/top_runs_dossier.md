# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_best_gold10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.303500e+3` (log10: `3.362`)
- **Geometric Mean Best Hand:** `1.298954e+3` (mean log10: `3.114`)
- **Max Best Hand:** `6003` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `2.50` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS86008` | 8 | 3 | No | `6,003` | Yes | **PASS** | `c26826840371` |
| 2 | `BHS86007` | 8 | 3 | No | `5,290` | Yes | **PASS** | `514456596fee` |
| 3 | `BHS86004` | 8 | 4 | No | `3,660` | Yes | **PASS** | `49e2b9e8e772` |
| 4 | `BHS86005` | 8 | 4 | No | `2,992` | Yes | **PASS** | `3116591027d6` |
| 5 | `BHS86006` | 8 | 3 | No | `2,366` | Yes | **PASS** | `0f4fff0c5b2d` |

## 3.1 Run Detail: Seed `BHS86008` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6003` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `c26826840371c05c2c67ad7da94e1c6a67966d8cc50411d5dc17a96caa7baf3e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Arrowhead | - | `1,312` |
| 2 | The Wheel | Misprint, Card Sharp, Mail-In Rebate | - | `1,767` |
| 3 | The Needle | Fortune Teller | - | `6,003` |

### Peak-Hand Turn Snapshot (Turn `61`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `87.0 x 69.0 = 6003`
- **Jokers:** `Arrowhead, Mail-In Rebate, Misprint, Fortune Teller, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $32 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 4,203/4,800 | BestHand: 3,556
ACTIVE BLIND: Big Blind (4,800)
JOKERS (5/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Mail-In Rebate (target:2) - Earn $5 for each discarded card of active rank [sell:$2]
  [2] Misprint [Perish:2] - +0 to +23 Mult [sell:$2]
  [3] Fortune Teller - +1 Mult per Tarot card used this run [sell:$3]
  [4] Card Sharp [Eternal Rental] - X3 Mult if played poker hand was already played this round [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Temperance: none
HAND (8): [0] AS(RedSeal) | [1] 10C | [2] 7C | [3] 7D | [4] 6S | [5] 6D | [6] 4D | [7] 2D
DECK (20/52 left): S:6 H:6 C:4 D:4 | Ranks: K:3 Q:2 J:1 10:2 9:2 7:2 6:1 5:2 4:1 3:2 2:2
DECK MODS: Enh:Lucky:1 | Special:[Lucky 10:1]
HAND LEVELS: Full House Lv2(65x6,p:4), Pair Lv2(25x3,p:4), Straight Lv2(60x7,p:1), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:2), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: Pair (85 x 27 = 2,295)
HUD: selecting_hand | A3 | $32 | H:2 D:0 | 4,203/4,800 | Boss:The Needle | Jokers:Arrowhead,Mail-In Rebate,Misprint,Fortune Teller,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS86007` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5290` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `514456596fee60767882d2a52b241f4e0bed7e6113998597621ef765b5fb1482`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Gluttonous Joker, Greedy Joker | - | `1,311` |
| 2 | The Mark | Delayed Gratification, Cartomancer | - | `1,216` |
| 3 | The Manacle | Devious Joker | - | `5,290` |

### Peak-Hand Turn Snapshot (Turn `67`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Straight Flush` -> `230.0 x 23.0 = 5290`
- **Jokers:** `Devious Joker, Delayed Gratification, Cartomancer, Gluttonous Joker, Greedy Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/4,800 | BestHand: 2,400
ACTIVE BLIND: Big Blind (4,800)
JOKERS (5/5):
  [0] Devious Joker - +100 Chips if played hand contains a Straight [sell:$2]
  [1] Delayed Gratification - Earn $2 per discard if no discards used by end of round [sell:$2]
  [2] Cartomancer [Rental] - Create a Tarot card when Blind is selected [sell:$1]
  [3] Gluttonous Joker [Eternal Rental] - Played Clubs give +3 Mult when scored [sell:$1]
  [4] Greedy Joker - Played Diamonds give +3 Mult when scored [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Temperance:
  [0] The Star - Converts 1-3 selected cards to Diamonds (targets:1-3) [sell:$1]
HAND (8): [0] KC | [1] 10C | [2] 8C | [3] 7C | [4] 6C | [5] 5C | [6] 4C | [7] 3C
DECK (33/52 left): S:9 H:12 C:2 D:10 | Ranks: A:3 K:2 Q:3 J:3 10:1 9:2 8:2 7:2 6:3 5:2 4:3 3:3 2:4
DECK MODS: Enh:Lucky:1 | Special:[Lucky A:1]
HAND LEVELS: Full House Lv2(65x6,p:3), Two Pair Lv1(20x2,p:6), Flush Lv1(35x4,p:4), High Card Lv1(5x1,p:2), Pair Lv1(10x2,p:2), Straight Lv1(30x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Full House (86 x 9 = 774)
HUD: selecting_hand | A3 | $3 | H:4 D:0 | 0/4,800 | Boss:The Manacle | Jokers:Devious Joker,Delayed Gratification,Cartomancer,Gluttonous Joker,Greedy Joker
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS86004` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3660` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `49e2b9e8e772542b887fb70b99917a33742ffeb5d75fa40fa2a7e543685127f9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Driver's License, Supernova | - | `576` |
| 2 | The Hook | Splash, Runner, Banner | - | `2,416` |
| 3 | The Pillar | - | - | `2,856` |
| 4 | - | - | - | `3,660` |

### Peak-Hand Turn Snapshot (Turn `63`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `183.0 x 20.0 = 3660`
- **Jokers:** `Runner, Banner, Splash, Supernova, Driver's License`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $-4 (cap:$25) | Hands: 2 Discards: 3 HandSize: 8 | Score: 6,712/9,000 | BestHand: 3,382
ACTIVE BLIND: Small Blind (9,000)
JOKERS (5/5):
  [0] Runner [Eternal Rental] (now:+15C) - Gains +15 Chips if played hand contains a Straight [sell:$1]
  [1] Banner [Eternal Rental] - +30 Chips for each remaining discard [sell:$1]
  [2] Splash - Every played card counts in scoring [sell:$1]
  [3] Supernova [Eternal] - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Driver's License [Poly Perish:0 DEBUFF] - X3 Mult if at least 16 Enhanced cards in full deck [sell:$6]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] QS | [1] 8S | [2] 8C | [3] 8D | [4] 7C | [5] 5D | [6] 4D | [7] 2C
DECK (34/52 left): S:9 H:11 C:7 D:7 | Ranks: A:4 K:4 Q:2 J:3 10:3 9:4 7:1 6:2 5:2 4:2 3:4 2:3
HAND LEVELS: Pair Lv3(40x4,p:15), Full House Lv1(40x4,p:3), Straight Lv1(30x4,p:2), Flush Lv1(35x4,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: Pair (178 x 19 = 3,382)
HUD: selecting_hand | A4 | $-4 | H:2 D:3 | 6,712/9,000 | Boss:The Mark | Jokers:Runner,Banner,Splash,Supernova,Driver's License
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[2, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS86005` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2992` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `3116591027d6332e11a61515186755dfcd98b15f7ce5185dd6e10c182eb7a5b2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Red Card, Green Joker | - | `360` |
| 2 | The Wall | Clever Joker | - | `1,960` |
| 3 | The Hook | Chaos the Clown, Sock and Buskin | - | `2,992` |
| 4 | - | - | - | `2,398` |

### Peak-Hand Turn Snapshot (Turn `61`, Ante `3`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Full House` -> `136.0 x 22.0 = 2992`
- **Jokers:** `Clever Joker, Chaos the Clown, Red Card, Green Joker, Sock and Buskin`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 3 HandSize: 8 | Score: 1,210/6,400 | BestHand: 2,940
ACTIVE BLIND: The Hook (6,400): Discards 2 random cards per hand played
JOKERS (5/5):
  [0] Clever Joker - +80 Chips if played hand contains a Two Pair [sell:$2]
  [1] Chaos the Clown [Eternal] - 1 free Reroll per shop [sell:$2]
  [2] Red Card - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [3] Green Joker (now:+18M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [4] Sock and Buskin - Retrigger all played face cards [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] KD | [1] QH | [2] JS | [3] 5S | [4] 5D | [5] 2S | [6] 2H | [7] 2C
DECK (36/51 left): S:6 H:10 C:10 D:10 | Ranks: A:2 K:2 Q:3 J:3 10:4 9:4 8:4 7:3 6:3 5:1 4:3 3:3 2:1
HAND LEVELS: Pair Lv2(25x3,p:9), Two Pair Lv2(40x3,p:3), Straight Lv1(30x4,p:4), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:2), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Straight (55 x 22 = 1,210)
HUD: selecting_hand | A3 | $2 | H:3 D:3 | 1,210/6,400 | Boss:The Hook | Jokers:Clever Joker,Chaos the Clown,Red Card,Green Joker,Sock and Buskin
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,5,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS86006` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2366` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `0f4fff0c5b2de23f385263a4a4e4e062a18deb17775d88a32c75e3e9d7ba441b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Even Steven | - | `500` |
| 2 | The Wheel | Square Joker | - | `2,366` |
| 3 | - | Diet Cola, Swashbuckler | - | `2,328` |

### Peak-Hand Turn Snapshot (Turn `40`, Ante `2`)
- **Blind:** `The Wheel` (`bl_wheel`) | **Score Breakdown:** `Full House` -> `91.0 x 26.0 = 2366`
- **Jokers:** `Square Joker, Even Steven`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/2,000 | BestHand: 1,610
ACTIVE BLIND: The Wheel (2,000): 1 in 7 cards get drawn face down
JOKERS (2/5):
  [0] Square Joker [Rental] - Gains +4 Chips if played hand has exactly 4 cards [sell:$1]
  [1] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Neptune: none
HAND (8): [0] QD | [1] JS | [2] 6S | [3] 6C | [4] 6D | [5] 4S | [6] 4H | [7] 4C
DECK (35/52 left): S:9 H:11 C:8 D:7 | Ranks: A:3 K:4 Q:3 J:2 10:2 9:3 8:3 7:4 6:1 5:3 4:1 3:3 2:3
HAND LEVELS: Full House Lv2(65x6,p:3), Straight Flush Lv2(140x12,p:0), Two Pair Lv1(20x2,p:7), High Card Lv1(5x1,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (46 x 10 = 460)
HUD: selecting_hand | A2 | $4 | H:4 D:1 | 0/2,000 | Boss:The Wheel | Jokers:Square Joker,Even Steven
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```


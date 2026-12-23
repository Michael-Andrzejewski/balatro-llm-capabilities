# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v3_gold10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.617100e+3` (log10: `3.418`)
- **Geometric Mean Best Hand:** `1.746451e+3` (mean log10: `3.242`)
- **Max Best Hand:** `10692` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `2.70` | **Max Ante:** `4`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS86008` | 8 | 4 | No | `10,692` | Yes | **PASS** | `149502c87f94` |
| 2 | `BHS86000` | 8 | 4 | No | `3,480` | Yes | **PASS** | `b1bdfa04db04` |
| 3 | `BHS86009` | 8 | 3 | No | `2,976` | Yes | **PASS** | `e8920317f3db` |
| 4 | `BHS86006` | 8 | 3 | No | `2,546` | Yes | **PASS** | `7a9ce48bd83e` |
| 5 | `BHS86003` | 8 | 3 | No | `1,944` | Yes | **PASS** | `5fd52fca876b` |

## 3.1 Run Detail: Seed `BHS86008` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `10692` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `149502c87f94e9346e9dd285e577a605e33e45a117bf2ff1a684ec703cc37620`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Arrowhead | - | `1,312` |
| 2 | The Wheel | Banner, Misprint | - | `4,056` |
| 3 | The Needle | Fortune Teller, Abstract Joker | - | `9,184` |
| 4 | The Flint | Scholar | - | `10,692` |

### Peak-Hand Turn Snapshot (Turn `57`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Straight` -> `396.0 x 27.0 = 10692`
- **Jokers:** `Arrowhead, Banner, Fortune Teller, Abstract Joker, Scholar`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/13,500 | BestHand: 9,184
ACTIVE BLIND: Big Blind (13,500)
JOKERS (5/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Banner - +30 Chips for each remaining discard [sell:$2]
  [2] Fortune Teller - +1 Mult per Tarot card used this run [sell:$3]
  [3] Abstract Joker [Rental] - +3 Mult for each Joker card [sell:$1]
  [4] Scholar [Foil Rental] - Played Aces give +20 Chips and +4 Mult when scored [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS(RedSeal) | [1] KH | [2] 9H | [3] 5S | [4] 4C | [5] 3H | [6] 3D | [7] 2D
DECK (44/52 left): S:11 H:10 C:12 D:11 | Ranks: A:3 K:3 Q:4 J:4 10:4 9:3 8:4 7:4 6:4 5:3 4:3 3:2 2:3
HAND LEVELS: Two Pair Lv2(40x3,p:4), Pair Lv2(25x3,p:1), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:2), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Straight (260 x 19 = 4,940)
HUD: selecting_hand | A4 | $10 | H:4 D:3 | 0/13,500 | Boss:The Flint | Jokers:Arrowhead,Banner,Fortune Teller,Abstract Joker,Scholar
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,3,4,5,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS86000` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3480` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `b1bdfa04db043e07e89d742d0a50cf62db7c2893658f0a94e54fb8404cff9c88`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Brainstorm, Droll Joker | - | `316` |
| 2 | The Fish | Shoot the Moon, Even Steven | - | `1,914` |
| 3 | The Club | Photograph, Blue Joker | - | `3,016` |
| 4 | - | Gros Michel | Clearance Sale | `3,480` |

### Peak-Hand Turn Snapshot (Turn `70`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `120.0 x 29.0 = 3480`
- **Jokers:** `Brainstorm, Droll Joker, Blue Joker, Gros Michel, Photograph`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/9,000 | BestHand: 3,016
ACTIVE BLIND: Small Blind (9,000)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Brainstorm - Copies ability of leftmost Joker [sell:$3]
  [1] Droll Joker [Eternal] - +10 Mult if played hand contains a Flush [sell:$1]
  [2] Blue Joker [Rental] - +2 Chips for each remaining card in deck [sell:$1]
  [3] Gros Michel [Rental] - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$1]
  [4] Photograph [Rental] - First played face card gives X2 Mult when scored [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AD | [1] JC | [2] JD | [3] 7S | [4] 6S | [5] 5S | [6] 3S | [7] 2S
DECK (31/52 left): S:6 H:11 C:8 D:6 | Ranks: A:1 K:3 Q:4 J:2 10:3 9:4 8:2 7:3 6:2 5:2 4:1 3:1 2:3
HAND LEVELS: Two Pair Lv2(40x3,p:10), Flush Lv1(35x4,p:3), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:2), Pair Lv1(10x2,p:1) | MostPlayed:Two Pair
LAST PLAY: Flush (116 x 26 = 3,016)
HUD: selecting_hand | A4 | $15 | H:4 D:0 | 0/9,000 | Boss:The Water | Jokers:Brainstorm,Droll Joker,Blue Joker,Gros Michel,Photograph
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,5,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS86009` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2976` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `e8920317f3db562745dfc200a94e955ce1d3f17214b0bafa6663e407eaa08db1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Supernova, Arrowhead | - | `474` |
| 2 | The Needle | Shoot the Moon, Smiley Face | - | `2,337` |
| 3 | - | - | - | `2,976` |

### Peak-Hand Turn Snapshot (Turn `31`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `124.0 x 24.0 = 2976`
- **Jokers:** `Supernova, Arrowhead, Shoot the Moon, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 3 HandSize: 8 | Score: 2,736/3,200 | BestHand: 2,736
ACTIVE BLIND: Small Blind (3,200)
JOKERS (4/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Arrowhead [Perish:1 Rental] - Played Spades give +50 Chips when scored [sell:$1]
  [2] Shoot the Moon [Eternal Rental] - Each Queen held in hand gives +13 Mult [sell:$1]
  [3] Smiley Face [Perish:4 Rental] - Played face cards give +5 Mult when scored [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] QH | [1] JD | [2] 10C | [3] 9C | [4] 8S | [5] 7C | [6] 6D | [7] 4C
DECK (40/52 left): S:10 H:11 C:9 D:10 | Ranks: A:4 K:4 Q:3 J:3 10:1 9:3 8:3 7:3 6:3 5:4 4:3 3:4 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:4), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:2), Straight Lv1(30x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (144 x 19 = 2,736)
HUD: selecting_hand | A3 | $3 | H:3 D:3 | 2,736/3,200 | Boss:The Pillar | Jokers:Supernova,Arrowhead,Shoot the Moon,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS86006` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2546` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `7a9ce48bd83e6d6b9ecd898fad388ef3b18eab5e163fb6f2759f07eb7421791d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Scary Face, Wrathful Joker | - | `535` |
| 2 | The Wheel | Square Joker, Greedy Joker | - | `2,546` |
| 3 | - | Diet Cola | - | `594` |

### Peak-Hand Turn Snapshot (Turn `24`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `134.0 x 19.0 = 2546`
- **Jokers:** `Scary Face, Wrathful Joker, Square Joker, Greedy Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/1,500 | BestHand: 900
ACTIVE BLIND: Big Blind (1,500)
JOKERS (4/5):
  [0] Scary Face [Perish:2] - Played face cards give +30 Chips when scored [sell:$2]
  [1] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
  [2] Square Joker [Rental] - Gains +4 Chips if played hand has exactly 4 cards [sell:$1]
  [3] Greedy Joker - Played Diamonds give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] KD | [1] QD | [2] 10S | [3] 10H | [4] 10D | [5] 5D | [6] 4S | [7] 4D
DECK (40/52 left): S:11 H:11 C:11 D:7 | Ranks: A:4 K:2 Q:2 J:4 10:1 9:4 8:4 7:4 6:2 5:3 4:2 3:4 2:4
HAND LEVELS: Two Pair Lv1(20x2,p:4), Three of a Kind Lv1(30x3,p:2), Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1) | MostPlayed:Two Pair
LAST PLAY: Flush (99 x 4 = 396)
HUD: selecting_hand | A2 | $3 | H:4 D:2 | 0/1,500 | Boss:The Wheel | Jokers:Scary Face,Wrathful Joker,Square Joker,Greedy Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS86003` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1944` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `5fd52fca876b9ec1a33caa00fdb4f36fdeb8c4dd28f982a9d39accc29b314093`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Mail-In Rebate | - | `368` |
| 2 | The Window | Photograph, Square Joker, Raised Fist, Gros Michel | - | `1,944` |
| 3 | - | - | - | `1,716` |

### Peak-Hand Turn Snapshot (Turn `40`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Straight` -> `81.0 x 24.0 = 1944`
- **Jokers:** `Mail-In Rebate, Photograph, Square Joker, Raised Fist`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/1,500 | BestHand: 648
ACTIVE BLIND: Big Blind (1,500)
JOKERS (4/5):
  [0] Mail-In Rebate [Eternal] (target:2) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Photograph [Eternal] - First played face card gives X2 Mult when scored [sell:$2]
  [2] Square Joker [Eternal] - Gains +4 Chips if played hand has exactly 4 cards [sell:$2]
  [3] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] AD | [1] KC | [2] KD | [3] QS | [4] QC | [5] JC | [6] 10H | [7] 8D
DECK (43/52 left): S:12 H:12 C:9 D:10 | Ranks: A:3 K:2 Q:2 J:3 10:3 9:4 8:3 7:4 6:4 5:4 4:4 3:3 2:4
HAND LEVELS: Full House Lv1(40x4,p:3), Flush Lv1(35x4,p:2), Straight Lv1(30x4,p:2), High Card Lv1(5x1,p:1), Pair Lv1(10x2,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Full House
LAST PLAY: Flush (72 x 8 = 576)
HUD: selecting_hand | A2 | $7 | H:4 D:2 | 0/1,500 | Boss:The Window | Jokers:Mail-In Rebate,Photograph,Square Joker,Raised Fist
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,5,6]}}
</tool_call>
```


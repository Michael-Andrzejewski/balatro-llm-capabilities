# Overseer-AI Compliance & High-Score Dossier: `champion_final_holdout50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.562880e+3` (log10: `3.194`)
- **Geometric Mean Best Hand:** `3.503501e+2` (mean log10: `2.545`)
- **Max Best Hand:** `13020` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/50) | **Mean Ante:** `1.64` | **Max Ante:** `6`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS90048` | 1 | 3 | No | `13,020` | Yes | **PASS** | `f111590dc218` |
| 2 | `BHS90016` | 1 | 6 | No | `8,775` | Yes | **PASS** | `676125938e07` |
| 3 | `BHS90026` | 1 | 4 | No | `7,672` | Yes | **PASS** | `0102743f65f7` |
| 4 | `BHS90041` | 1 | 4 | No | `6,740` | Yes | **PASS** | `c50dcfebca85` |
| 5 | `BHS90040` | 1 | 3 | No | `6,408` | Yes | **PASS** | `94a98c4da78c` |

## 3.1 Run Detail: Seed `BHS90048` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `13020` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `f111590dc218c0e9faadfe81ce21f89f8ce9e06c3c91d23f63a0a5a549520b9e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Riff-raff, Photograph, Raised Fist, Scary Face, Sly Joker | - | `1,180` |
| 2 | The Arm | - | Telescope | `6,600` |
| 3 | The Window | - | - | `13,020` |

### Peak-Hand Turn Snapshot (Turn `78`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Four of a Kind` -> `310.0 x 42.0 = 13020`
- **Jokers:** `Riff-raff, Photograph, Raised Fist, Scary Face, Sly Joker`
- **Vouchers:** `Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/3,000 | BestHand: 6,600
ACTIVE BLIND: Big Blind (3,000)
VOUCHERS (1): Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [3] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [4] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] KS(RedSeal) | [1] KH | [2] KC | [3] KD | [4] QS | [5] QH(Glass) | [6] QC | [7] 7C
DECK (24/52 left): S:6 H:8 C:3 D:7 | Ranks: A:2 Q:1 J:4 10:2 9:2 8:2 7:1 6:2 5:2 4:3 3:3
HAND LEVELS: Two Pair Lv2(40x3,p:1), Straight Flush Lv2(140x12,p:0), High Card Lv1(5x1,p:9), Pair Lv1(10x2,p:3), Three of a Kind Lv1(30x3,p:2), Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: Three of a Kind (89 x 11 = 979)
HUD: selecting_hand | A3 | $4 | H:4 D:0 | 0/3,000 | Boss:The Window | Jokers:Riff-raff,Photograph,Raised Fist,Scary Face,Sly Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS90016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `8775` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `676125938e07617e970564c9c09918f795b70c267e2d7ffc9158b02e0ad1f23e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Popcorn, Egg | - | `880` |
| 2 | The Head | Swashbuckler | - | `2,875` |
| 3 | The Flint | Fibonacci, Scary Face, Credit Card | Paint Brush | `3,604` |
| 4 | The Tooth | - | Seed Money | `5,400` |
| 5 | The Psychic | - | Overstock | `8,775` |
| 6 | - | - | Planet Merchant | `8,120` |

### Peak-Hand Turn Snapshot (Turn `166`, Ante `5`)
- **Blind:** `The Psychic` (`bl_psychic`) | **Score Breakdown:** `Flush` -> `135.0 x 65.0 = 8775`
- **Jokers:** `Egg, Swashbuckler, Fibonacci, Scary Face, Credit Card`
- **Vouchers:** `Overstock, Paint Brush, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $12 (cap:$50, debt:-$20) | Hands: 4 Discards: 0 HandSize: 9 | Score: 0/22,000 | BestHand: 6,750
ACTIVE BLIND: The Psychic (22,000): Must play 5 cards
VOUCHERS (3): Overstock (+1 card slot available in shop), Paint Brush (+1 hand size), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Egg - Gains $3 of sell value at end of round [sell:$38]
  [1] Swashbuckler (now:+45M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [2] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [3] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [4] Credit Card - Go up to -$20 in debt [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: The Empress: none
HAND (9): [0] AC | [1] KC(Bonus) | [2] 10C | [3] 5C | [4] 4C | [5] 3S | [6] 2S | [7] 2H | [8] 2C
DECK (21/50 left): S:5 H:4 C:4 D:8 | Ranks: A:2 K:2 Q:4 J:2 10:1 9:1 7:1 6:2 5:3 4:1 3:2
DECK MODS: Enh:Gold:1,Bonus:1 | Special:[Gold Q:1,Bonus A:1]
HAND LEVELS: High Card Lv5(45x5,p:11), Pair Lv3(40x4,p:6), Full House Lv2(65x6,p:2), Straight Lv2(60x7,p:0), Straight Flush Lv2(140x12,p:0), Two Pair Lv1(20x2,p:7), Four of a Kind Lv1(60x7,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:High Card
LAST PLAY: Pair (54 x 46 = 2,484)
HUD: selecting_hand | A5 | $12 | H:4 D:0 | 0/22,000 | Boss:The Psychic | Jokers:Egg,Swashbuckler,Fibonacci,Scary Face,Credit Card
LEGAL TOOLS: play_hand(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS90026` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `7672` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `0102743f65f74515ded38b4983bdbd28157805b06dae91ab32216ef437ff00cb`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Stuntman, Sly Joker | - | `6,630` |
| 2 | The Goad | Red Card, Four Fingers, Arrowhead | - | `4,680` |
| 3 | The House | Faceless Joker | - | `7,098` |
| 4 | The Mark | Hologram, Scholar, Wily Joker | Magic Trick | `7,672` |

### Peak-Hand Turn Snapshot (Turn `94`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `548.0 x 14.0 = 7672`
- **Jokers:** `Stuntman, Sly Joker, Four Fingers, Arrowhead, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 6 | Score: 0/5,000 | BestHand: 7,098
ACTIVE BLIND: Small Blind (5,000)
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Sly Joker [Holo] - +50 Chips if played hand contains a Pair [sell:$3]
  [2] Four Fingers - Flushes and Straights can be made with 4 cards [sell:$3]
  [3] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [4] Hologram - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hierophant: none
HAND (6): [0] AS | [1] JS(Bonus) | [2] 8S | [3] 6D | [4] 4S | [5] 2D
DECK (32/55 left): S:8 H:8 C:9 D:7 | Ranks: A:1 K:4 Q:2 J:2 10:2 9:4 8:2 7:2 6:2 5:3 4:1 3:4 2:3
HAND LEVELS: Pair Lv2(25x3,p:2), Two Pair Lv1(20x2,p:4), High Card Lv1(5x1,p:3), Three of a Kind Lv1(30x3,p:2), Flush Lv1(35x4,p:1), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (316 x 11 = 3,476)
HUD: selecting_hand | A4 | $4 | H:4 D:0 | 0/5,000 | Boss:The Mark | Jokers:Stuntman,Sly Joker,Four Fingers,Arrowhead,Hologram
LEGAL TOOLS: play_hand(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS90041` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6740` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `c50dcfebca85a3b628c6a8a901d95afc3d674dc6df80b8d83b6b445d3332fcc2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Clever Joker | - | `1,716` |
| 2 | The Head | Business Card, Arrowhead | - | `6,408` |
| 3 | The Window | Blue Joker, Wrathful Joker | - | `6,740` |
| 4 | - | Business Card | Telescope | `2,610` |

### Peak-Hand Turn Snapshot (Turn `67`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `337.0 x 20.0 = 6740`
- **Jokers:** `Scary Face, Clever Joker, Arrowhead, Blue Joker, Wrathful Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 1,647/2,000 | BestHand: 6,408
ACTIVE BLIND: Small Blind (2,000)
JOKERS (5/5):
  [0] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
  [1] Clever Joker - +80 Chips if played hand contains a Two Pair [sell:$2]
  [2] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [3] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [4] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Empress: none
HAND (8): [0] QC | [1] JS | [2] JH | [3] 10H | [4] 6S | [5] 3S | [6] 3H | [7] 3C
DECK (14/52 left): S:3 H:6 C:0 D:5 | Ranks: A:1 K:1 Q:1 9:2 8:2 7:1 6:2 4:1 3:1 2:2
DECK MODS: Enh:Mult:1 | Seals:GoldSeal:1 | Special:[Mult K:1,GoldSeal Q:1]
HAND LEVELS: Flush Lv2(50x6,p:0), Three of a Kind Lv2(50x5,p:0), Pair Lv1(10x2,p:5), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:2), High Card Lv1(5x1,p:2) | MostPlayed:Pair
LAST PLAY: Pair (52 x 12 = 624)
HUD: selecting_hand | A3 | $3 | H:2 D:0 | 1,647/2,000 | Boss:The Window | Jokers:Scary Face,Clever Joker,Arrowhead,Blue Joker,Wrathful Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS90040` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6408` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `94a98c4da78cb44ccb13b6df14478d87209908e4e30ad6fd8df83d2f3d3fb1da`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Popcorn, Invisible Joker | - | `1,364` |
| 2 | The Water | Gluttonous Joker, Even Steven, Wily Joker | - | `6,408` |
| 3 | - | Zany Joker | - | `864` |

### Peak-Hand Turn Snapshot (Turn `50`, Ante `2`)
- **Blind:** `The Water` (`bl_water`) | **Score Breakdown:** `Full House` -> `178.0 x 36.0 = 6408`
- **Jokers:** `Popcorn, Invisible Joker, Gluttonous Joker, Even Steven, Wily Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 525/1,600 | BestHand: 2,200
ACTIVE BLIND: The Water (1,600): Start with 0 discards
JOKERS (5/5):
  [0] Popcorn (now:+4M) - +20 Mult, -4 Mult per round played [sell:$2]
  [1] Invisible Joker (now:3/2 rds) - After 2 rounds, sell to duplicate a random Joker [sell:$4]
  [2] Gluttonous Joker - Played Clubs give +3 Mult when scored [sell:$2]
  [3] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [4] Wily Joker [Holo] - +100 Chips if played hand contains a Three of a Kind [sell:$3]
CONSUMABLES (0/2): none
HAND (8): [0] QS | [1] QC | [2] 9S | [3] 6H | [4] 6C | [5] 6D | [6] 5D | [7] 4D
DECK (34/52 left): S:9 H:10 C:7 D:8 | Ranks: A:3 K:3 Q:2 J:4 10:3 9:2 8:3 7:2 6:1 5:2 4:2 3:4 2:3
HAND LEVELS: High Card Lv1(5x1,p:4), Pair Lv1(10x2,p:4), Two Pair Lv1(20x2,p:4), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (15 x 19 = 285)
HUD: selecting_hand | A2 | $2 | H:2 D:0 | 525/1,600 | Boss:The Water | Jokers:Popcorn,Invisible Joker,Gluttonous Joker,Even Steven,Wily Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```


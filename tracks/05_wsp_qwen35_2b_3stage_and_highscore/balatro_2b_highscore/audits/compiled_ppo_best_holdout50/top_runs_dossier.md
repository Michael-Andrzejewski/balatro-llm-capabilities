# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_best_holdout50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.634452e+4` (log10: `4.421`)
- **Geometric Mean Best Hand:** `6.571213e+3` (mean log10: `3.818`)
- **Max Best Hand:** `641918` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `4.0%` (2/50) | **Mean Ante:** `4.52` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS90038` | 1 | 10 | Yes | `641,918` | Yes | **PASS** | `19826474f0ae` |
| 2 | `BHS90026` | 1 | 10 | Yes | `250,560` | Yes | **PASS** | `6406d189cdf9` |
| 3 | `BHS90016` | 1 | 7 | No | `26,812` | Yes | **PASS** | `1c162a4eea20` |
| 4 | `BHS90018` | 1 | 6 | No | `26,400` | Yes | **PASS** | `17aceb87eed6` |
| 5 | `BHS90019` | 1 | 7 | No | `21,657` | Yes | **PASS** | `e26274007a1e` |

## 3.1 Run Detail: Seed `BHS90038` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `641918` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `19826474f0ae6e0c546a3c8b537bc5e060c2e6d0358ad8804232074bd1b561d1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Ride the Bus | - | `284` |
| 2 | The Hook | Brainstorm, Mystic Summit, Green Joker, Spare Trousers | - | `1,450` |
| 3 | The Water | Banner, Hanging Chad, Photograph | - | `4,896` |
| 4 | The Wheel | Hologram | - | `7,175` |
| 5 | The Window | - | - | `14,952` |
| 6 | The Tooth | - | - | `16,250` |
| 7 | The Flint | Ancient Joker | - | `96,228` |
| 8 | Cerulean Bell | - | - | `115,762` |
| 9 | The Psychic | - | - | `641,918` |
| 10 | - | - | - | `277,020` |

### Peak-Hand Turn Snapshot (Turn `257`, Ante `9`)
- **Blind:** `The Psychic` (`bl_psychic`) | **Score Breakdown:** `Flush` -> `130.0 x 4937.8359375 = 641918`
- **Jokers:** `Hologram, Hanging Chad, Photograph, Ancient Joker, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R26 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 2 Discards: 2 HandSize: 8 | Score: 148,798/220,000 | BestHand: 151,200
ACTIVE BLIND: The Psychic (220,000): Must play 5 cards
JOKERS (5/5):
  [0] Hologram (now:x4.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Ancient Joker (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$4]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Mars:
  [0] Judgement - Creates a random Joker card (targets:0) [sell:$1]
HAND (8): [0] AC | [1] KC | [2] QC | [3] 10C | [4] 7H | [5] 5H | [6] 5D | [7] 2C
DECK (39/65 left): S:10 H:8 C:11 D:10 | Ranks: A:3 K:3 Q:2 J:4 10:2 9:4 8:2 7:5 6:5 5:2 4:2 3:2 2:3
DECK MODS: Enh:Mult:4,Lucky:1 | Seals:BlueSeal:1 | Special:[Mult K:2,Lucky 6:1,Mult 10:1,Mult 9:1]
HAND LEVELS: Four of a Kind Lv4(150x16,p:2), Flush Lv3(65x8,p:1), Straight Flush Lv3(180x16,p:0), High Card Lv2(15x2,p:37), Pair Lv2(25x3,p:11), Two Pair Lv1(20x2,p:18), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:High Card
LAST PLAY: Four of a Kind (213 x 289 = 61,557)
HUD: selecting_hand | A9 | $2 | H:2 D:2 | 148,798/220,000 | Boss:The Psychic | Jokers:Hologram,Hanging Chad,Photograph,Ancient Joker,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS90026` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `250560` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `6406d189cdf94c8ba86cfb4bef450be7f5c87b7d716a963f365b07218b6e1ebd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Green Joker, Faceless Joker, Ice Cream | - | `1,470` |
| 2 | The Goad | The Duo, Mad Joker | - | `6,324` |
| 3 | The House | Reserved Parking | - | `7,700` |
| 4 | The Mark | Walkie Talkie, Hologram | - | `11,880` |
| 5 | The Water | Card Sharp, Trading Card | - | `16,929` |
| 6 | The Psychic | - | - | `37,128` |
| 7 | The Manacle | - | Blank | `58,050` |
| 8 | Crimson Heart | Hanging Chad | - | `127,710` |
| 9 | The Flint | - | - | `187,200` |
| 10 | - | - | - | `250,560` |

### Peak-Hand Turn Snapshot (Turn `211`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `128.0 x 1957.5 = 250560`
- **Jokers:** `Green Joker, Hanging Chad, The Duo, Hologram, Card Sharp`
- **Vouchers:** `Blank`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 285,630/560,000 | BestHand: 187,200
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (1): Blank (Does nothing?)
JOKERS (5/5):
  [0] Green Joker (now:+50M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Hanging Chad [Foil] - Retrigger first played scoring card 2 additional times [sell:$3]
  [2] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [3] Hologram (now:x3.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] QH | [1] QD | [2] 6S | [3] 6C | [4] 5C | [5] 3C | [6] 2S(Holo,BlueSeal) | [7] 2D
DECK (46/64 left): S:11 H:13 C:8 D:14 Wild:1 | Ranks: A:4 K:4 Q:1 J:4 10:4 9:3 8:5 7:3 6:4 5:4 4:4 3:3 2:3
DECK MODS: Enh:Steel:2,Glass:1,Wild:1 | Special:[Steel J:1,Steel 6:1,Glass K:1,Wild 9:1]
HAND LEVELS: Pair Lv5(70x6,p:38), Two Pair Lv3(60x4,p:10), High Card Lv3(25x3,p:3), Flush Lv3(65x8,p:1), Straight Flush Lv2(140x12,p:0), Straight Lv1(30x4,p:2), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (132 x 1,260 = 166,320)
HUD: selecting_hand | A10 | $0 | H:2 D:4 | 285,630/560,000 | Boss:The Mouth | Jokers:Green Joker,Hanging Chad,The Duo,Hologram,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS90016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `26812` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `1c162a4eea204abf6acc1558792c7ea454cff343e8956228965431f351e5be4c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Popcorn, Egg | - | `1,100` |
| 2 | The Head | Business Card | - | `1,805` |
| 3 | The Flint | Fibonacci, Splash, Scary Face, Raised Fist | Paint Brush | `5,928` |
| 4 | The Tooth | Blue Joker, Constellation | Seed Money | `10,564` |
| 5 | The Psychic | - | Overstock | `20,266` |
| 6 | The Plant | - | - | `20,544` |
| 7 | The Mark | - | - | `26,812` |

### Peak-Hand Turn Snapshot (Turn `146`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `266.0 x 100.80000000000004 = 26812`
- **Jokers:** `Scary Face, Blue Joker, Fibonacci, Raised Fist, Constellation`
- **Vouchers:** `Overstock, Paint Brush, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $2 (cap:$50) | Hands: 4 Discards: 4 HandSize: 9 | Score: 0/35,000 | BestHand: 20,544
ACTIVE BLIND: Small Blind (35,000)
VOUCHERS (3): Overstock (+1 card slot available in shop), Paint Brush (+1 hand size), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [1] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [2] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [3] Raised Fist [Holo] - Adds 2x rank of lowest card held in hand to Mult [sell:$4]
  [4] Constellation (now:x2.1M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (9): [0] AC(Bonus) | [1] QH | [2] JC | [3] 10D | [4] 9S | [5] 9C | [6] 6H | [7] 6C | [8] 2C
DECK (44/53 left): S:13 H:12 C:8 D:11 | Ranks: A:2 K:6 Q:3 J:3 10:3 9:2 8:4 7:4 6:2 5:4 4:4 3:4 2:3
HAND LEVELS: Two Pair Lv6(120x7,p:10), High Card Lv6(55x6,p:9), Full House Lv4(115x10,p:4), Flush Lv4(80x10,p:2), Pair Lv3(40x4,p:5), Four of a Kind Lv3(120x13,p:0), Straight Lv2(60x7,p:4), Five of a Kind Lv2(155x15,p:0) | MostPlayed:Two Pair
LAST PLAY: High Card (124 x 76.0 = 9,424)
HUD: selecting_hand | A7 | $2 | H:4 D:4 | 0/35,000 | Boss:The Mark | Jokers:Scary Face,Blue Joker,Fibonacci,Raised Fist,Constellation
LEGAL TOOLS: play_hand(cards 0..8), discard(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,5,7,8]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS90018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `26400` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `17aceb87eed6b36a1b93d3cdf0d1623629d5a8d61bc8bf03fa01125a4e7f301a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Zany Joker, Abstract Joker, Sly Joker | - | `770` |
| 2 | The Pillar | Certificate, Square Joker, Cartomancer | - | `2,040` |
| 3 | The Psychic | The Family | - | `4,928` |
| 4 | The Needle | - | Grabber | `5,828` |
| 5 | The Manacle | - | Director's Cut | `26,400` |
| 6 | - | - | - | `5,984` |

### Peak-Hand Turn Snapshot (Turn `108`, Ante `5`)
- **Blind:** `The Manacle` (`bl_manacle`) | **Score Breakdown:** `Four of a Kind` -> `150.0 x 176.0 = 26400`
- **Jokers:** `Square Joker, Cartomancer, Zany Joker, Abstract Joker, The Family`
- **Vouchers:** `Director's Cut, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 5 Discards: 2 HandSize: 7 | Score: 0/22,000 | BestHand: 5,890
ACTIVE BLIND: The Manacle (22,000): -1 Hand Size
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Square Joker - Gains +4 Chips if played hand has exactly 4 cards [sell:$2]
  [1] Cartomancer [Foil] - Create a Tarot card when Blind is selected [sell:$4]
  [2] Zany Joker - +12 Mult if played hand contains a Three of a Kind [sell:$2]
  [3] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [4] The Family [Holo] (now:x4M) - X4 Mult if played hand contains a Four of a Kind [sell:$5]
CONSUMABLES (2/2) | LastTarot/Planet: The Hermit:
  [0] Judgement - Creates a random Joker card (targets:0) [sell:$1]
  [1] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (7): [0] KD | [1] QS | [2] QH | [3] QC | [4] QD | [5] 8S | [6] 8D
DECK (43/53 left): S:10 H:12 C:12 D:9 | Ranks: A:2 K:3 Q:1 J:4 10:3 9:4 8:2 7:4 6:4 5:4 4:4 3:4 2:4
DECK MODS: Enh:Lucky:1,Steel:1 | Seals:GoldSeal:1 | Special:[Lucky A:1,GoldSeal Q:1,Steel 10:1]
HAND LEVELS: Two Pair Lv5(100x6,p:6), High Card Lv4(35x4,p:0), Pair Lv3(40x4,p:10), Straight Lv2(60x7,p:4), Flush Lv1(35x4,p:3), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Pair
LAST PLAY: Three of a Kind (107 x 41.5 = 4,440)
HUD: selecting_hand | A5 | $2 | H:5 D:2 | 0/22,000 | Boss:The Manacle | Jokers:Square Joker,Cartomancer,Zany Joker,Abstract Joker,The Family
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), use_consumable[1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS90019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `21657` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `e26274007a1ef5fa4f1129c354834d737087a207ca451daf61f1be184d96e86b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Zany Joker, To the Moon | - | `570` |
| 2 | The House | Half Joker, Sly Joker, Even Steven | - | `3,660` |
| 3 | The Wheel | Ramen | - | `5,720` |
| 4 | The Manacle | - | - | `11,200` |
| 5 | The Fish | Card Sharp, Reserved Parking | - | `21,657` |
| 6 | The Tooth | - | - | `17,555` |
| 7 | - | - | - | `15,357` |

### Peak-Hand Turn Snapshot (Turn `108`, Ante `5`)
- **Blind:** `The Fish` (`bl_fish`) | **Score Breakdown:** `Pair` -> `160.0 x 135.35999999999999 = 21657`
- **Jokers:** `Sly Joker, Reserved Parking, Half Joker, Ramen, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 9,884/22,000 | BestHand: 17,802
ACTIVE BLIND: The Fish (22,000): Cards drawn face down after each hand played
JOKERS (5/5):
  [0] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [1] Reserved Parking - Each face card held in hand has 1 in 2 chance to give $1 [sell:$3]
  [2] Half Joker [Foil] - +20 Mult if played hand has 3 or fewer cards [sell:$3]
  [3] Ramen (now:x1.88M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] ?? | [1] ?? | [2] ?? | [3] ?? | [4] ?? | [5] ?? | [6] ?? | [7] ??
DECK (29/49 left): S:4 H:8 C:8 D:9 | Ranks: A:1 K:3 Q:1 J:3 10:3 9:2 8:2 7:2 6:1 5:3 4:2 3:3 2:3
DECK MODS: Enh:Gold:1,Mult:1 | Seals:GoldSeal:1 | Special:[GoldSeal Gold A:1,Mult 10:1]
HAND LEVELS: Flush Lv4(80x10,p:3), Pair Lv3(40x4,p:12), Full House Lv3(90x8,p:1), Four of a Kind Lv2(90x10,p:0), Straight Lv2(60x7,p:0), High Card Lv1(5x1,p:3), Three of a Kind Lv1(30x3,p:2), Two Pair Lv1(20x2,p:2) | MostPlayed:Pair
LAST PLAY: Flush (161 x 18.8 = 3,026)
HUD: selecting_hand | A5 | $2 | H:2 D:0 | 9,884/22,000 | Boss:The Fish | Jokers:Sly Joker,Reserved Parking,Half Joker,Ramen,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```


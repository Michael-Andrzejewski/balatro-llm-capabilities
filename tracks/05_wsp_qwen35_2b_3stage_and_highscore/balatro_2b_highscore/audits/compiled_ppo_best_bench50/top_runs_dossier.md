# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_best_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.672352e+4` (log10: `4.223`)
- **Geometric Mean Best Hand:** `5.981989e+3` (mean log10: `3.777`)
- **Max Best Hand:** `197730` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `8.0%` (4/50) | **Mean Ante:** `4.44` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH42` | 1 | 8 | Yes | `197,730` | Yes | **PASS** | `ef7163d8a22f` |
| 2 | `BENCH08` | 1 | 9 | Yes | `78,424` | Yes | **PASS** | `153a01528efd` |
| 3 | `BENCH16` | 1 | 7 | No | `71,077` | Yes | **PASS** | `7cbb97876d8d` |
| 4 | `BENCH44` | 1 | 8 | Yes | `50,687` | Yes | **PASS** | `fef992604966` |
| 5 | `BENCH30` | 1 | 8 | Yes | `48,631` | Yes | **PASS** | `bc40035aacaa` |

## 3.1 Run Detail: Seed `BENCH42` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `197730` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `ef7163d8a22f58f798becd1317755ed5f5ab700927c7bab6678ec523bc29f415`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Odd Todd, Green Joker | - | `524` |
| 2 | The Psychic | Delayed Gratification, Hologram | - | `4,142` |
| 3 | The Wheel | Reserved Parking, Card Sharp, Constellation | - | `3,060` |
| 4 | The Arm | - | - | `9,371` |
| 5 | The Pillar | - | Overstock | `16,096` |
| 6 | The Mark | - | - | `65,664` |
| 7 | The Head | Hanging Chad, Photograph | - | `197,730` |
| 8 | Verdant Leaf | - | Clearance Sale | `54,150` |

### Peak-Hand Turn Snapshot (Turn `196`, Ante `7`)
- **Blind:** `The Head` (`bl_head`) | **Score Breakdown:** `High Card` -> `65.0 x 3042.0000000000014 = 197730`
- **Jokers:** `Hanging Chad, Photograph, Hologram, Card Sharp, Constellation`
- **Vouchers:** `Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 60,480/70,000 | BestHand: 65,664
ACTIVE BLIND: The Head (70,000): All Heart cards are debuffed
VOUCHERS (1): Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Hologram (now:x2.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Constellation (now:x1.8M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Mercury:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (8): [0] QS(Glass,Holo) | [1] AS | [2] AH(DEBUFF) | [3] AD | [4] KD(Lucky) | [5] 6D | [6] 4C | [7] 2H(DEBUFF)
DECK (39/58 left): S:10 H:9 C:12 D:7 Stone:1 | Ranks: K:3 Q:4 J:3 10:2 9:2 8:5 7:3 6:2 5:3 4:4 3:4 2:3
DECK MODS: Enh:Steel:2,Stone:1,Glass:1 | Ed:Foil:1 | Seals:RedSeal:1 | Special:[Steel K:1,Foil Stone Stone:1,RedSeal Steel 8:1,Glass 4:1]
HAND LEVELS: Pair Lv4(55x5,p:17), High Card Lv4(35x4,p:10), Two Pair Lv4(80x5,p:9), Full House Lv3(90x8,p:0), Straight Lv2(60x7,p:5), Three of a Kind Lv2(50x5,p:1), Flush Lv1(35x4,p:3) | MostPlayed:Pair
LAST PLAY: Straight (120 x 504.0 = 60,480)
HUD: selecting_hand | A7 | $0 | H:3 D:2 | 60,480/70,000 | Boss:The Head | Jokers:Hanging Chad,Photograph,Hologram,Card Sharp,Constellation
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH08` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `78424` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `153a01528efd5d6d88bcd9074ad2f6ea3acedab9ce530dbbb9d839f4043433af`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Green Joker, Splash | - | `553` |
| 2 | The Goad | Odd Todd, Hologram, Mystic Summit, Half Joker | - | `3,850` |
| 3 | The Tooth | Mail-In Rebate | - | `6,540` |
| 4 | The Needle | - | - | `9,180` |
| 5 | The Window | - | - | `16,500` |
| 6 | The House | - | - | `22,301` |
| 7 | The Ox | - | - | `39,474` |
| 8 | Verdant Leaf | Hanging Chad | - | `50,740` |
| 9 | The Arm | Cartomancer | - | `78,424` |

### Peak-Hand Turn Snapshot (Turn `204`, Ante `9`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `194.0 x 404.25 = 78424`
- **Jokers:** `Cartomancer, Green Joker, Half Joker, Hanging Chad, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R25 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 43,911/165,000 | BestHand: 63,840
ACTIVE BLIND: Big Blind (165,000)
JOKERS (5/5):
  [0] Cartomancer [Foil] - Create a Tarot card when Blind is selected [sell:$4]
  [1] Green Joker (now:+38M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Hologram (now:x5.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Death:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
  [1] Judgement - Creates a random Joker card (targets:0) [sell:$1]
HAND (8): [0] AC | [1] AD(Holo) | [2] KS | [3] KC | [4] 9S | [5] 7C | [6] 4C | [7] 4D(Holo)
DECK (57/67 left): S:16 H:13 C:13 D:15 | Ranks: A:3 K:1 Q:4 J:8 10:4 9:3 8:5 7:7 6:4 5:3 4:3 3:4 2:8
DECK MODS: Enh:Gold:4,Bonus:3 | Ed:Holo:1,Foil:1 | Seals:BlueSeal:2 | Special:[Bonus J:2,Gold A:1,Gold Q:1,BlueSeal 7:1]
HAND LEVELS: Pair Lv7(100x8,p:32), High Card Lv3(25x3,p:7), Full House Lv2(65x6,p:2), Four of a Kind Lv2(90x10,p:0), Flush Lv1(35x4,p:1), Straight Lv1(30x4,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: High Card (102 x 430.5 = 43,911)
HUD: selecting_hand | A9 | $1 | H:3 D:4 | 43,911/165,000 | Boss:The Arm | Jokers:Cartomancer,Green Joker,Half Joker,Hanging Chad,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH16` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `71077` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `7cbb97876d8d0dfabff2671aec6a911e9a5f93c0ea82e36e56e8f2164746102c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Smiley Face, Gros Michel, To the Moon | - | `1,566` |
| 2 | The Water | Cavendish, Ride the Bus, Hologram | - | `4,617` |
| 3 | The Mouth | Blueprint | - | `4,050` |
| 4 | The Flint | Hanging Chad, Flash Card, Bloodstone | - | `11,208` |
| 5 | The Plant | - | - | `71,077` |
| 6 | The Hook | - | - | `38,340` |
| 7 | - | - | Director's Cut | `61,965` |

### Peak-Hand Turn Snapshot (Turn `111`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `130.0 x 546.75 = 71077`
- **Jokers:** `Hanging Chad, Bloodstone, Hologram, Blueprint, Cavendish`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/16,500 | BestHand: 21,060
ACTIVE BLIND: Big Blind (16,500)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Bloodstone - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
  [2] Hologram (now:x1.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AH | [1] JS | [2] JH | [3] JD | [4] 10H | [5] 8H | [6] 8D | [7] 4H
DECK (42/54 left): S:12 H:9 C:13 D:8 | Ranks: A:4 K:4 Q:4 J:1 10:3 9:4 8:2 7:3 6:5 5:3 4:2 3:4 2:3
DECK MODS: Enh:Gold:1,Glass:1 | Special:[Gold A:1,Glass J:1]
HAND LEVELS: Flush Lv3(65x8,p:4), Pair Lv2(25x3,p:4), Two Pair Lv1(20x2,p:8), Straight Lv1(30x4,p:4), High Card Lv1(5x1,p:3), Three of a Kind Lv1(30x3,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (65 x 324 = 21,060)
HUD: selecting_hand | A5 | $3 | H:4 D:3 | 0/16,500 | Boss:The Plant | Jokers:Hanging Chad,Bloodstone,Hologram,Blueprint,Cavendish
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,5,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH44` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `50687` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `fef992604966a94646bb78b8326ea50b3d030f150731b7afc3356ec13363ea71`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Supernova, Misprint | - | `880` |
| 2 | The Manacle | Golden Joker, Sixth Sense, Clever Joker | Seed Money | `2,176` |
| 3 | The Pillar | Lusty Joker, Satellite, Gros Michel, Chaos the Clown | - | `7,140` |
| 4 | The Wall | Cavendish | - | `16,128` |
| 5 | The Wheel | Ramen | - | `14,892` |
| 6 | The House | - | - | `33,970` |
| 7 | The Fish | Hologram, Photograph | Paint Brush | `39,283` |
| 8 | Verdant Leaf | Trading Card | - | `50,687` |

### Peak-Hand Turn Snapshot (Turn `258`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `150.0 x 337.91999999999996 = 50687`
- **Jokers:** `Trading Card, Supernova, Photograph, Ramen, Cavendish, Hologram`
- **Vouchers:** `Paint Brush, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R21 | PHASE: selecting_hand
Money: $0 (cap:$50) | Hands: 3 Discards: 4 HandSize: 8 | Score: 34,055/75,000 | BestHand: 41,342
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (2): Paint Brush (+1 hand size), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (6/6):
  [0] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
  [1] Supernova [Neg] - Adds times poker hand was played this run to Mult [sell:$5]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Ramen (now:x1.76M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [5] Hologram - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KD(Glass) | [1] KC | [2] 10D | [3] 8H | [4] 8D | [5] 7C | [6] 6C | [7] 4D
DECK (39/52 left): S:12 H:11 C:9 D:7 | Ranks: A:4 K:1 Q:1 J:4 10:2 9:6 8:2 7:2 6:3 5:3 4:3 3:4 2:4
DECK MODS: Enh:Steel:1 | Seals:BlueSeal:1 | Special:[BlueSeal A:1,Steel A:1]
HAND LEVELS: Pair Lv9(130x10,p:23), Two Pair Lv4(80x5,p:10), High Card Lv4(35x4,p:2), Four of a Kind Lv4(150x16,p:0), Straight Lv3(90x10,p:4), Straight Flush Lv3(180x16,p:0), Full House Lv2(65x6,p:2), Flush Lv2(50x6,p:1) | MostPlayed:Pair
LAST PLAY: Pair (150 x 227.0 = 34,055)
HUD: selecting_hand | A8 | $0 | H:3 D:4 | 34,055/75,000 | Boss:Verdant Leaf | Jokers:Trading Card,Supernova,Photograph,Ramen,Cavendish,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH30` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `48631` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `bc40035aacaa0e25a6556a9050773ef031ca01ff871e5dffa6da0e4b8ba0fabd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Lusty Joker, To the Moon, Clever Joker | - | `880` |
| 2 | The Wall | Red Card, Golden Joker | - | `3,249` |
| 3 | The Psychic | - | Paint Brush | `3,458` |
| 4 | The Manacle | Fibonacci, Seeing Double, Card Sharp, Trading Card, Stuntman | - | `16,920` |
| 5 | The Pillar | - | Director's Cut | `13,920` |
| 6 | The Flint | - | - | `29,250` |
| 7 | The Wheel | - | - | `44,100` |
| 8 | Cerulean Bell | Golden Ticket | - | `48,631` |

### Peak-Hand Turn Snapshot (Turn `199`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `321.0 x 151.5 = 48631`
- **Jokers:** `Stuntman, Trading Card, Golden Ticket, Red Card, Fibonacci, Card Sharp`
- **Vouchers:** `Director's Cut, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 3 Discards: 0 HandSize: 7 | Score: 8,612/75,000 | BestHand: 44,100
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Paint Brush (+1 hand size)
JOKERS (6/6):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
  [2] Golden Ticket [Neg] - Played Gold cards earn $4 when scored [sell:$5]
  [3] Red Card [Holo] (now:+9M) - Gains +3 Mult when any Booster Pack is skipped [sell:$4]
  [4] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [5] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Venus: none
HAND (7): [0] AS(Steel) | [1] KS | [2] 8C | [3] 8D | [4] 7H | [5] 7D | [6] 3H
DECK (29/51 left): S:8 H:7 C:5 D:9 | Ranks: A:1 Q:2 J:2 10:3 9:1 8:1 6:4 5:4 4:4 3:3 2:4
DECK MODS: Enh:Gold:1,Steel:1,Glass:1 | Special:[Gold Q:1,Steel J:1,Glass A:1]
HAND LEVELS: High Card Lv5(45x5,p:16), Two Pair Lv5(100x6,p:8), Pair Lv4(55x5,p:14), Straight Lv4(120x13,p:2), Three of a Kind Lv3(70x7,p:2), Flush Lv3(65x8,p:0), Straight Flush Lv3(180x16,p:0), Full House Lv2(65x6,p:4) | MostPlayed:High Card
LAST PLAY: Pair (325 x 26.5 = 8,612)
HUD: selecting_hand | A8 | $1 | H:3 D:0 | 8,612/75,000 | Boss:Cerulean Bell | Jokers:Stuntman,Trading Card,Golden Ticket,Red Card,Fibonacci,Card Sharp
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,6]}}
</tool_call>
```


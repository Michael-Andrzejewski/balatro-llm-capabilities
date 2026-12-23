# Overseer-AI Compliance & High-Score Dossier: `cerebellum_3m_holdout50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.242894e+4` (log10: `4.720`)
- **Geometric Mean Best Hand:** `3.278158e+3` (mean log10: `3.516`)
- **Max Best Hand:** `1299750` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `4.0%` (2/50) | **Mean Ante:** `3.64` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS90008` | 1 | 10 | Yes | `1,299,750` | Yes | **PASS** | `39d633a5ec0e` |
| 2 | `BHS90006` | 1 | 10 | Yes | `982,784` | Yes | **PASS** | `c2c908510819` |
| 3 | `BHS90021` | 1 | 7 | No | `49,219` | Yes | **PASS** | `0afb45d7c209` |
| 4 | `BHS90026` | 1 | 7 | No | `35,568` | Yes | **PASS** | `de55fcfbc52c` |
| 5 | `BHS90019` | 1 | 7 | No | `28,243` | Yes | **PASS** | `28ed169e9f55` |

## 3.1 Run Detail: Seed `BHS90008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1299750` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `39d633a5ec0e0ffb02625d696ae2e7ae3f8cf3343554e70705c049be3f6af03b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Square Joker, Golden Joker, Hanging Chad | - | `384` |
| 2 | The Manacle | Burnt Joker, Ride the Bus | - | `664` |
| 3 | The Water | Gros Michel | - | `2,838` |
| 4 | The Head | Sly Joker, Hologram, Sock and Buskin, Baseball Card | - | `6,318` |
| 5 | The Pillar | Photograph | Clearance Sale | `207,360` |
| 6 | The Serpent | Dusk | Grabber | `103,680` |
| 7 | The Ox | Baseball Card | - | `103,680` |
| 8 | Crimson Heart | Cavendish | - | `226,800` |
| 9 | The Needle | - | - | `349,650` |
| 10 | - | - | Director's Cut | `1,299,750` |

### Peak-Hand Turn Snapshot (Turn `287`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `125.0 x 10398.0 = 1299750`
- **Jokers:** `Hanging Chad, Sly Joker, Sock and Buskin, Photograph, Baseball Card, Cavendish`
- **Vouchers:** `Clearance Sale, Director's Cut, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $23 (cap:$25) | Hands: 1 Discards: 3 HandSize: 8 | Score: 545,572/560,000 | BestHand: 349,650
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round)
JOKERS (6/6):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Sly Joker [Neg] - +50 Chips if played hand contains a Pair [sell:$3]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$2]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Baseball Card [Holo] - Uncommon Jokers each give X1.5 Mult [sell:$4]
  [5] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] AD | [1] KH(Glass) | [2] 9S | [3] 9H | [4] 6H | [5] 3S | [6] 3H | [7] 3C
DECK (37/56 left): S:9 H:7 C:9 D:11 Stone:1 | Ranks: A:3 K:2 Q:5 J:2 10:2 9:2 8:4 7:4 6:2 5:3 4:2 3:1 2:4
DECK MODS: Enh:Lucky:2,Stone:1,Glass:1,Steel:1 | Seals:GoldSeal:1,RedSeal:1 | Special:[Lucky A:1,GoldSeal Stone Stone:1,Glass A:1,RedSeal Q:1]
HAND LEVELS: Pair Lv14(205x15,p:34), High Card Lv9(85x9,p:17), Two Pair Lv5(100x6,p:2), Flush Lv3(65x8,p:4), Straight Lv2(60x7,p:4), Full House Lv2(65x6,p:1), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Pair
LAST PLAY: Pair (271 x 97.5 = 26,422)
HUD: selecting_hand | A10 | $23 | H:1 D:3 | 545,572/560,000 | Boss:The Eye | Jokers:Hanging Chad,Sly Joker,Sock and Buskin,Photograph,Baseball Card,Cavendish
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS90006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `982784` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `c2c908510819982396f398dd3f0dfe766a93d6ef7f6181521d01fc3ef3296daa`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Photograph, Business Card | - | `744` |
| 2 | The Needle | Sock and Buskin, Greedy Joker, Misprint | - | `1,320` |
| 3 | The Psychic | Abstract Joker, Blue Joker | - | `12,545` |
| 4 | The Manacle | Oops! All 6s, Scary Face | Paint Brush | `6,064` |
| 5 | The Club | Smiley Face, Dusk | Grabber | `36,210` |
| 6 | The Window | - | Clearance Sale | `32,832` |
| 7 | The Fish | Hanging Chad | Telescope | `118,944` |
| 8 | Crimson Heart | - | - | `99,680` |
| 9 | The House | - | Palette | `982,784` |
| 10 | - | - | Liquidation | `112,992` |

### Peak-Hand Turn Snapshot (Turn `248`, Ante `9`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `349.0 x 2816.0 = 982784`
- **Jokers:** `Sock and Buskin, Blue Joker, Scary Face, Photograph, Dusk, Hanging Chad`
- **Vouchers:** `Clearance Sale, Grabber, Paint Brush, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R26 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/165,000 | BestHand: 858,880
ACTIVE BLIND: Big Blind (165,000)
VOUCHERS (4): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Paint Brush (+1 hand size), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (6/6):
  [0] Sock and Buskin - Retrigger all played face cards [sell:$2]
  [1] Blue Joker [Neg] - +2 Chips for each remaining card in deck [sell:$3]
  [2] Scary Face - Played face cards give +30 Chips when scored [sell:$1]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Dusk - Retrigger all played cards in final hand of round [sell:$2]
  [5] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KH(GoldSeal) | [1] KD(Glass) | [2] QD | [3] 6S | [4] 5H | [5] 4C | [6] 3H | [7] 3D
DECK (42/50 left): S:13 H:9 C:10 D:10 | Ranks: A:1 K:2 Q:5 J:4 10:4 9:3 8:4 7:4 6:3 5:3 4:3 3:2 2:4
HAND LEVELS: High Card Lv11(105x11,p:17), Pair Lv7(100x8,p:6), Flush Lv6(110x14,p:11), Full House Lv1(40x4,p:5), Straight Lv1(30x4,p:4), Two Pair Lv1(20x2,p:4), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: High Card (305 x 2,816 = 858,880)
HUD: selecting_hand | A9 | $18 | H:5 D:4 | 0/165,000 | Boss:The House | Jokers:Sock and Buskin,Blue Joker,Scary Face,Photograph,Dusk,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS90021` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `49219` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `0afb45d7c209820d13eee132fa5c1ccf7e6b4819d9c43c3f12d2b4e4ea0e994e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Golden Joker, Half Joker | - | `720` |
| 2 | The Club | Mail-In Rebate, Scholar, Odd Todd | - | `1,104` |
| 3 | The Mark | Bloodstone | - | `2,875` |
| 4 | The Goad | - | - | `3,125` |
| 5 | The Plant | Blackboard | - | `18,537` |
| 6 | The Flint | Hanging Chad | - | `49,219` |
| 7 | - | Cartomancer | - | `22,080` |

### Peak-Hand Turn Snapshot (Turn `208`, Ante `6`)
- **Blind:** `The Flint` (`bl_flint`) | **Score Breakdown:** `Pair` -> `209.0 x 235.5 = 49219`
- **Jokers:** `Half Joker, Scholar, Bloodstone, Blackboard, Hanging Chad`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/40,000 | BestHand: 24,885
ACTIVE BLIND: The Flint (40,000): Base Chips and Mult are halved
JOKERS (5/5):
  [0] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [1] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [2] Bloodstone [Foil] - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$4]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] AS(Lucky) | [1] AC(GoldSeal) | [2] KS(Steel) | [3] KC | [4] QC | [5] 10C | [6] 9C | [7] 4C
DECK (33/53 left): S:6 H:7 C:10 D:10 | Ranks: A:3 K:1 Q:2 J:4 10:1 9:3 8:2 7:4 6:2 5:3 4:2 3:3 2:3
DECK MODS: Enh:Glass:1 | Seals:GoldSeal:2 | Special:[GoldSeal A:2,Glass Q:1]
HAND LEVELS: Pair Lv5(70x6,p:32), Two Pair Lv2(40x3,p:2), Flush Lv2(50x6,p:1), High Card Lv1(5x1,p:3), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (182 x 38 = 6,916)
HUD: selecting_hand | A6 | $19 | H:4 D:0 | 0/40,000 | Boss:The Flint | Jokers:Half Joker,Scholar,Bloodstone,Blackboard,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS90026` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `35568` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `de55fcfbc52c487a7630981497f57b0ec38bacdbf13abc2dbd946675e590bb75`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Green Joker, Sly Joker | - | `1,536` |
| 2 | The Goad | The Duo, Four Fingers, Arrowhead | - | `3,040` |
| 3 | The House | - | - | `6,072` |
| 4 | The Mark | Blackboard | - | `23,976` |
| 5 | The Water | Card Sharp | Telescope | `35,568` |
| 6 | The Psychic | Mail-In Rebate | Director's Cut | `18,792` |
| 7 | - | - | Blank | `19,530` |

### Peak-Hand Turn Snapshot (Turn `98`, Ante `5`)
- **Blind:** `The Water` (`bl_water`) | **Score Breakdown:** `Pair` -> `104.0 x 342.0 = 35568`
- **Jokers:** `Green Joker, Arrowhead, The Duo, Blackboard, Card Sharp`
- **Vouchers:** `Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $56 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 7,110/22,000 | BestHand: 31,680
ACTIVE BLIND: The Water (22,000): Start with 0 discards
VOUCHERS (1): Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Green Joker (now:+14M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [2] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] AS | [1] KC | [2] QS(Lucky,BlueSeal) | [3] 10D | [4] 7S | [5] 7C | [6] 6S | [7] 4H
DECK (41/55 left): S:11 H:11 C:11 D:8 | Ranks: A:4 K:2 Q:1 J:4 10:3 9:4 8:3 7:2 6:3 5:4 4:2 3:4 2:5
HAND LEVELS: Pair Lv3(40x4,p:15), Flush Lv2(50x6,p:1), Two Pair Lv1(20x2,p:4), High Card Lv1(5x1,p:2), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (60 x 108 = 6,480)
HUD: selecting_hand | A5 | $56 | H:2 D:0 | 7,110/22,000 | Boss:The Water | Jokers:Green Joker,Arrowhead,The Duo,Blackboard,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,5,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS90019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `28243` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `28ed169e9f557ba187f76cd6b74937a41dec805dd309c87ab1c81da80887fbaf`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Zany Joker | - | `570` |
| 2 | The House | Half Joker, Walkie Talkie, Even Steven | - | `2,640` |
| 3 | The Wheel | Supernova, Ramen | - | `5,280` |
| 4 | The Manacle | Abstract Joker, Mystic Summit | - | `8,740` |
| 5 | The Fish | Card Sharp | - | `23,271` |
| 6 | The Tooth | - | Director's Cut | `28,090` |
| 7 | - | Burnt Joker | - | `28,243` |

### Peak-Hand Turn Snapshot (Turn `160`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `142.0 x 198.89999999999995 = 28243`
- **Jokers:** `Half Joker, Abstract Joker, Mystic Summit, Ramen, Card Sharp`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 27,977/35,000 | BestHand: 28,090
ACTIVE BLIND: Small Blind (35,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (5/5):
  [0] Half Joker [Foil] - +20 Mult if played hand has 3 or fewer cards [sell:$3]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [3] Ramen (now:x1.7M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Magician: none
HAND (8): [0] AH(Lucky) | [1] AH(Bonus) | [2] KD | [3] QC | [4] 10S | [5] 9S | [6] 5H | [7] 3C
DECK (39/51 left): S:10 H:10 C:8 D:11 | Ranks: A:2 K:3 Q:2 J:2 10:2 9:3 8:4 7:2 6:4 5:4 4:4 3:3 2:4
DECK MODS: Enh:Gold:1,Glass:1 | Seals:PurpleSeal:1 | Special:[PurpleSeal A:1,Gold A:1,Glass 5:1]
HAND LEVELS: Flush Lv5(95x12,p:3), Pair Lv3(40x4,p:25), Two Pair Lv3(60x4,p:2), High Card Lv2(15x2,p:3), Four of a Kind Lv2(90x10,p:0), Straight Lv2(60x7,p:0), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (104 x 198.9 = 20,685)
HUD: selecting_hand | A7 | $16 | H:2 D:4 | 27,977/35,000 | Boss:The Serpent | Jokers:Half Joker,Abstract Joker,Mystic Summit,Ramen,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


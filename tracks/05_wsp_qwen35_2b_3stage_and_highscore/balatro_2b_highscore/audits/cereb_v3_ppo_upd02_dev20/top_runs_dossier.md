# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd02_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.750100e+4` (log10: `4.243`)
- **Geometric Mean Best Hand:** `9.830621e+3` (mean log10: `3.993`)
- **Max Best Hand:** `54258` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `4.85` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70014` | 1 | 6 | No | `54,258` | Yes | **PASS** | `0817bce5764c` |
| 2 | `BHS70003` | 1 | 8 | Yes | `53,996` | Yes | **PASS** | `77d5ff2f7459` |
| 3 | `BHS70001` | 1 | 7 | No | `42,163` | Yes | **PASS** | `6ab2b79604e0` |
| 4 | `BHS70018` | 1 | 7 | No | `27,360` | Yes | **PASS** | `1896bd2bfc67` |
| 5 | `BHS70019` | 1 | 6 | No | `22,815` | Yes | **PASS** | `276ff23d0c3b` |

## 3.1 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `54258` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `0817bce5764c374109b6fd055102fea2b6de9d529a69db72eee987dae7a4ce9a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Lusty Joker | - | `644` |
| 2 | The Needle | Riff-raff, Wrathful Joker, Zany Joker | - | `1,273` |
| 3 | The Window | Hanging Chad | - | `3,150` |
| 4 | The Goad | Hologram, Bloodstone | - | `11,300` |
| 5 | The Pillar | Card Sharp | - | `54,258` |
| 6 | The Head | - | - | `17,670` |

### Peak-Hand Turn Snapshot (Turn `116`, Ante `5`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `212.0 x 255.9375 = 54258`
- **Jokers:** `Smiley Face, Lusty Joker, Hanging Chad, Hologram, Bloodstone`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 3 Discards: 1 HandSize: 8 | Score: 7,229/11,000 | BestHand: 11,300
ACTIVE BLIND: Small Blind (11,000)
JOKERS (5/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [1] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Hologram (now:x1.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Bloodstone - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] AC | [1] QH(Bonus) | [2] 9H | [3] 8H(Bonus) | [4] 8D | [5] 7H | [6] 6C | [7] 3H
DECK (29/55 left): S:7 H:7 C:7 D:8 Wild:1 | Ranks: A:3 K:5 Q:2 J:1 10:4 9:1 8:2 7:1 6:3 5:2 4:2 3:2 2:1
DECK MODS: Enh:Gold:1,Wild:1,Bonus:1,Mult:1 | Ed:Foil:1 | Special:[Gold A:1,Foil Wild K:1,Bonus K:1,Mult 6:1]
HAND LEVELS: Pair Lv2(25x3,p:3), Flush Lv1(35x4,p:7), Two Pair Lv1(20x2,p:7), Full House Lv1(40x4,p:4), High Card Lv1(5x1,p:4), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Flush
LAST PLAY: Two Pair (68 x 106.3 = 7,229)
HUD: selecting_hand | A5 | $19 | H:3 D:1 | 7,229/11,000 | Boss:The Pillar | Jokers:Smiley Face,Lusty Joker,Hanging Chad,Hologram,Bloodstone
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `53996` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `77d5ff2f74599f9f795c1ff0186051d916cfd53edb4c1b60adc35ede1c9fe514`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | To the Moon | - | `316` |
| 2 | The House | Mystic Summit, Golden Joker, Mad Joker, Hallucination | - | `1,276` |
| 3 | The Needle | Hologram, Card Sharp | - | `2,610` |
| 4 | The Pillar | - | - | `7,312` |
| 5 | The Wheel | - | - | `13,500` |
| 6 | The Goad | Burnt Joker | - | `20,544` |
| 7 | The Window | - | - | `31,875` |
| 8 | Violet Vessel | - | - | `53,996` |

### Peak-Hand Turn Snapshot (Turn `297`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `Pair` -> `187.0 x 288.75 = 53996`
- **Jokers:** `To the Moon, Mystic Summit, Hologram, Card Sharp, Burnt Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 49,664/300,000 | BestHand: 38,981
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
JOKERS (5/5):
  [0] To the Moon - Extra $1 interest per $5 at end of round [sell:$2]
  [1] Mystic Summit [Holo] - +15 Mult when 0 discards remaining [sell:$4]
  [2] Hologram (now:x2.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AH(PurpleSeal) | [1] AC | [2] KS | [3] KH(Steel) | [4] 10D | [5] 5D(Wild) | [6] 3D | [7] Stone
DECK (21/58 left): S:8 H:4 C:4 D:5 Wild:2 | Ranks: A:1 K:3 J:1 10:2 9:2 8:1 7:2 5:2 4:5 3:1 2:1
DECK MODS: Enh:Wild:2,Lucky:1,Mult:1 | Special:[Lucky 4:1,Wild 10:1,Mult K:1,Wild 4:1]
HAND LEVELS: High Card Lv10(95x10,p:5), Pair Lv8(115x9,p:43), Two Pair Lv6(120x7,p:6), Flush Lv3(65x8,p:6), Three of a Kind Lv2(50x5,p:1), Straight Flush Lv2(140x12,p:0), Straight Lv1(30x4,p:5), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (127 x 288.8 = 36,671)
HUD: selecting_hand | A8 | $18 | H:2 D:0 | 49,664/300,000 | Boss:Violet Vessel | Jokers:To the Moon,Mystic Summit,Hologram,Card Sharp,Burnt Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `42163` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `6ab2b79604e07df9e6d38bcd2eeed003ba7ed35fff66dc059b74cf6abc789955`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,380` |
| 3 | The Hook | Bootstraps, Odd Todd | - | `6,160` |
| 4 | The Wheel | Smiley Face, Arrowhead | Reroll Surplus | `5,394` |
| 5 | The Arm | Card Sharp | - | `19,140` |
| 6 | The House | Ramen | - | `39,390` |
| 7 | The Psychic | Hanging Chad | - | `42,163` |

### Peak-Hand Turn Snapshot (Turn `208`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `160.0 x 263.52 = 42163`
- **Jokers:** `Spare Trousers, Smiley Face, Card Sharp, Ramen, Hanging Chad`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 40,644/52,500 | BestHand: 39,390
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+22M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Ramen (now:x1.83M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KD | [1] KD | [2] 8S | [3] 8C | [4] 8D | [5] 6H | [6] 6D | [7] 2C
DECK (36/51 left): S:7 H:11 C:8 D:10 | Ranks: A:3 Q:4 J:3 10:3 9:4 8:1 7:4 5:4 4:3 3:4 2:3
DECK MODS: Enh:Glass:1,Gold:1,Bonus:1 | Special:[Glass A:1,Gold Q:1,Bonus J:1]
HAND LEVELS: Flush Lv6(110x14,p:9), Pair Lv5(70x6,p:10), High Card Lv4(35x4,p:5), Two Pair Lv3(60x4,p:7), Full House Lv2(65x6,p:4), Three of a Kind Lv2(50x5,p:2), Straight Lv1(30x4,p:3) | MostPlayed:Flush
LAST PLAY: Pair (170 x 97.0 = 16,488)
HUD: selecting_hand | A7 | $17 | H:2 D:4 | 40,644/52,500 | Boss:The Psychic | Jokers:Spare Trousers,Smiley Face,Card Sharp,Ramen,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `27360` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `1896bd2bfc67f4bb0dab6ca5bc009ceaa5686ef442715853f13380b99a4b14a9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Lusty Joker, Hanging Chad | - | `730` |
| 2 | The Mouth | Green Joker, Golden Joker | - | `2,576` |
| 3 | The Fish | Gros Michel, Hologram | - | `2,875` |
| 4 | The Needle | Blue Joker | - | `5,805` |
| 5 | The Psychic | Lusty Joker | - | `8,800` |
| 6 | The Arm | The Duo | - | `17,784` |
| 7 | The Water | - | Clearance Sale | `27,360` |

### Peak-Hand Turn Snapshot (Turn `184`, Ante `7`)
- **Blind:** `The Water` (`bl_water`) | **Score Breakdown:** `Two Pair` -> `380.0 x 72.0 = 27360`
- **Jokers:** `Scary Face, Hanging Chad, Green Joker, Blue Joker, The Duo`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/70,000 | BestHand: 23,680
ACTIVE BLIND: The Water (70,000): Start with 0 discards
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Scary Face - Played face cards give +30 Chips when scored [sell:$1]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [2] Green Joker (now:+28M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [3] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [4] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] KC | [1] QC | [2] QD | [3] 9S | [4] 8D | [5] 5S | [6] 5D | [7] 2D
DECK (45/53 left): S:11 H:14 C:10 D:10 | Ranks: A:4 K:3 Q:4 J:4 10:4 9:3 8:2 7:4 6:4 5:2 4:4 3:4 2:3
DECK MODS: Enh:Gold:1,Steel:1 | Seals:RedSeal:1 | Special:[Gold A:1,RedSeal A:1,Steel 4:1]
HAND LEVELS: Two Pair Lv6(120x7,p:17), Flush Lv5(95x12,p:4), High Card Lv3(25x3,p:15), Straight Lv3(90x10,p:4), Pair Lv2(25x3,p:9), Full House Lv2(65x6,p:1), Three of a Kind Lv2(50x5,p:1), Five of a Kind Lv2(155x15,p:0) | MostPlayed:Two Pair
LAST PLAY: Two Pair (186 x 74 = 13,764)
HUD: selecting_hand | A7 | $16 | H:4 D:0 | 0/70,000 | Boss:The Water | Jokers:Scary Face,Hanging Chad,Green Joker,Blue Joker,The Duo
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `22815` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `276ff23d0c3b552f2e61bd3c61e8916d88686eac35b54e66ce10e4a240c9a866`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Hallucination | - | `332` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Ride the Bus | - | `2,397` |
| 3 | The Water | - | - | `5,676` |
| 4 | The Mouth | - | - | `9,717` |
| 5 | The Wall | - | - | `22,815` |
| 6 | The Head | - | - | `21,060` |

### Peak-Hand Turn Snapshot (Turn `138`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `195.0 x 117.0 = 22815`
- **Jokers:** `Burnt Joker, Hallucination, Shoot the Moon, Card Sharp, Ride the Bus`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 31,547/44,000 | BestHand: 22,196
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Hallucination - 1 in 2 chance to create a Tarot when any Booster Pack is opened [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Ride the Bus (now:+7M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hierophant: none
HAND (8): [0] AC | [1] KS | [2] KC | [3] QS(Glass) | [4] QH(Holo) | [5] 9C | [6] 8S | [7] 3C
DECK (17/51 left): S:2 H:3 C:5 D:7 | Ranks: K:2 Q:1 J:3 9:1 8:1 7:2 6:1 5:4 4:1 3:1
HAND LEVELS: Pair Lv12(175x13,p:26), Flush Lv4(80x10,p:1), Two Pair Lv3(60x4,p:4), High Card Lv3(25x3,p:2), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (179 x 124 = 22,196)
HUD: selecting_hand | A5 | $18 | H:1 D:0 | 31,547/44,000 | Boss:The Wall | Jokers:Burnt Joker,Hallucination,Shoot the Moon,Card Sharp,Ride the Bus
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```


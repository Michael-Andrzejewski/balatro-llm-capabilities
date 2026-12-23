# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd24_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.212255e+4` (log10: `4.084`)
- **Geometric Mean Best Hand:** `8.324572e+3` (mean log10: `3.920`)
- **Max Best Hand:** `39396` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `5.0%` (1/20) | **Mean Ante:** `5.25` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70018` | 1 | 9 | Yes | `39,396` | Yes | **PASS** | `b25f25d45a09` |
| 2 | `BHS70016` | 1 | 6 | No | `26,400` | Yes | **PASS** | `7b69d5bbd5e4` |
| 3 | `BHS70007` | 1 | 6 | No | `22,140` | Yes | **PASS** | `c0a1755dd934` |
| 4 | `BHS70012` | 1 | 7 | No | `19,600` | Yes | **PASS** | `a5bd45fd32e1` |
| 5 | `BHS70015` | 1 | 7 | No | `18,060` | Yes | **PASS** | `d04b7ebaacf3` |

## 3.1 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `39396` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `b25f25d45a090d0f9c3fc9420ffcbeb87d6b8e980c592ece642015f72dc9026b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Ride the Bus, Golden Joker | - | `413` |
| 2 | The Mouth | Green Joker, Shoot the Moon | Wasteful | `1,950` |
| 3 | The Fish | Hologram | - | `3,604` |
| 4 | The Needle | Half Joker, Blue Joker | Seed Money | `11,868` |
| 5 | The Psychic | - | - | `17,860` |
| 6 | The Arm | - | - | `22,137` |
| 7 | The Water | - | Clearance Sale | `37,260` |
| 8 | Verdant Leaf | - | - | `35,685` |
| 9 | - | Trading Card | Tarot Merchant | `39,396` |

### Peak-Hand Turn Snapshot (Turn `239`, Ante `9`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `196.0 x 201.0 = 39396`
- **Jokers:** `Green Joker, Half Joker, Blue Joker, Trading Card, Hologram`
- **Vouchers:** `Clearance Sale, Seed Money, Tarot Merchant, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R25 | PHASE: selecting_hand
Money: $30 (cap:$50) | Hands: 2 Discards: 0 HandSize: 8 | Score: 74,652/110,000 | BestHand: 38,220
ACTIVE BLIND: Small Blind (110,000)
VOUCHERS (4): Clearance Sale (All cards and packs in shop are 25% off), Seed Money (Raise interest cap in each round to $10 ($50 bank)), Tarot Merchant (Tarot cards appear 2x more frequently in shop), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Green Joker (now:+34M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [3] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$2]
  [4] Hologram (now:x3M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] AH(RedSeal) | [1] KD | [2] JS | [3] JC | [4] 8D | [5] 6H | [6] 4D(Steel) | [7] 3C
DECK (38/54 left): S:10 H:10 C:11 D:7 | Ranks: A:1 K:1 Q:1 J:3 10:5 9:5 8:3 7:3 6:1 5:4 4:5 3:2 2:4
DECK MODS: Enh:Glass:1,Mult:1,Gold:1,Steel:1 | Ed:Holo:1 | Seals:BlueSeal:1,GoldSeal:1 | Special:[BlueSeal 10:1,Holo Glass J:1,Mult 8:1,GoldSeal 2:1]
HAND LEVELS: Pair Lv7(100x8,p:38), Two Pair Lv7(140x8,p:0), High Card Lv4(35x4,p:7), Flush Lv3(65x8,p:4), Straight Flush Lv3(180x16,p:1), Straight Lv2(60x7,p:4), Five of a Kind Lv2(155x15,p:0), Flush Five Lv2(210x19,p:0) | MostPlayed:Pair
LAST PLAY: Pair (184 x 198 = 36,432)
HUD: selecting_hand | A9 | $30 | H:2 D:0 | 74,652/110,000 | Boss:The Flint | Jokers:Green Joker,Half Joker,Blue Joker,Trading Card,Hologram
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `26400` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `7b69d5bbd5e43309476eab1840ba18a9b47986e91b36946cf03ed070ed9a7d9c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate, Abstract Joker | - | `936` |
| 2 | The Mouth | Sly Joker | - | `1,742` |
| 3 | The Mark | Clever Joker, Hallucination, Erosion | - | `3,920` |
| 4 | The Goad | Half Joker | - | `6,144` |
| 5 | The Hook | Ancient Joker | - | `11,985` |
| 6 | The Arm | Acrobat | - | `26,400` |

### Peak-Hand Turn Snapshot (Turn `132`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `200.0 x 132.0 = 26400`
- **Jokers:** `Mail-In Rebate, Abstract Joker, Erosion, Ancient Joker, Acrobat`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $23 (cap:$25) | Hands: 1 Discards: 0 HandSize: 7 | Score: 26,136/30,000 | BestHand: 11,985
ACTIVE BLIND: Big Blind (30,000)
JOKERS (5/5):
  [0] Mail-In Rebate (target:9) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Erosion - +4 Mult for each card below starting deck size [sell:$3]
  [3] Ancient Joker [Foil] (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [4] Acrobat [Holo] - X3 Mult on final hand of round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (7): [0] AS | [1] KS | [2] KH | [3] KC | [4] 10S | [5] 3C | [6] 2S
DECK (19/51 left): S:3 H:6 C:6 D:4 | Ranks: A:1 K:1 Q:2 9:3 8:2 7:1 6:1 5:3 4:1 3:2 2:2
DECK MODS: Enh:Steel:1 | Seals:BlueSeal:1 | Special:[Steel K:1,BlueSeal Q:1]
HAND LEVELS: Pair Lv9(130x10,p:25), Two Pair Lv2(40x3,p:4), High Card Lv2(15x2,p:0), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1), Four of a Kind Lv1(60x7,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (200 x 44 = 8,800)
HUD: selecting_hand | A6 | $23 | H:1 D:0 | 26,136/30,000 | Boss:The Arm | Jokers:Mail-In Rebate,Abstract Joker,Erosion,Ancient Joker,Acrobat
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `22140` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `c0a1755dd9340dc39d63ce9944920622e4430df55104f7d0d82cdeddd4a92d49`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Hanging Chad | - | `376` |
| 2 | The Mark | Ride the Bus, Scholar, Shoot the Moon | - | `1,944` |
| 3 | The Arm | Mystic Summit, Smiley Face, Green Joker | Reroll Surplus | `4,560` |
| 4 | The Manacle | Acrobat, Gros Michel, Constellation | - | `6,072` |
| 5 | The Tooth | - | - | `22,140` |
| 6 | - | - | - | `8,775` |

### Peak-Hand Turn Snapshot (Turn `153`, Ante `5`)
- **Blind:** `The Tooth` (`bl_tooth`) | **Score Breakdown:** `Two Pair` -> `120.0 x 184.50000000000006 = 22140`
- **Jokers:** `Hanging Chad, Smiley Face, Green Joker, Acrobat, Constellation`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 6,218/22,000 | BestHand: 13,299
ACTIVE BLIND: The Tooth (22,000): Lose $1 per card played
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Green Joker (now:+6M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] Constellation (now:x1.5M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AD | [1] KC | [2] KD | [3] QH | [4] QC | [5] 7D | [6] 3S | [7] 3D
DECK (15/54 left): S:4 H:3 C:3 D:5 | Ranks: A:2 Q:2 J:1 10:3 9:1 7:1 5:2 3:1 2:2
DECK MODS: Enh:Lucky:1 | Special:[Lucky A:1]
HAND LEVELS: High Card Lv4(35x4,p:18), Flush Lv3(65x8,p:4), Two Pair Lv3(60x4,p:4), Full House Lv3(90x8,p:3), Pair Lv2(25x3,p:2), Straight Lv2(60x7,p:2), Four of a Kind Lv1(60x7,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: High Card (65 x 37.5 = 2,437)
HUD: selecting_hand | A5 | $2 | H:1 D:0 | 6,218/22,000 | Boss:The Tooth | Jokers:Hanging Chad,Smiley Face,Green Joker,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `19600` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `a5bd45fd32e1a2f8946b4dbfa37a0b2a26e65ae5ce9d29de256a0a4b201d2f02`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Jolly Joker, Sly Joker, Hanging Chad, Red Card | - | `1,000` |
| 2 | The Arm | Mystic Summit | - | `1,280` |
| 3 | The Fish | Half Joker | - | `3,565` |
| 4 | The House | Scary Face | - | `7,585` |
| 5 | The Wall | Gros Michel, Bootstraps | - | `15,355` |
| 6 | The Hook | Erosion | - | `19,600` |
| 7 | - | - | - | `12,210` |

### Peak-Hand Turn Snapshot (Turn `159`, Ante `6`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `High Card` -> `175.0 x 112.0 = 19600`
- **Jokers:** `Hanging Chad, Half Joker, Scary Face, Bootstraps, Erosion`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/40,000 | BestHand: 15,355
ACTIVE BLIND: The Hook (40,000): Discards 2 random cards per hand played
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
  [3] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [4] Erosion - +4 Mult for each card below starting deck size [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] AS | [1] AD(Gold) | [2] KS(Glass) | [3] KH(Steel) | [4] JC | [5] 9C | [6] 8H | [7] 5S
DECK (28/51 left): S:6 H:6 C:9 D:7 | Ranks: A:1 K:2 Q:1 J:1 10:3 9:2 8:2 7:4 6:4 5:2 4:2 3:2 2:2
DECK MODS: Enh:Lucky:1 | Seals:PurpleSeal:1 | Special:[PurpleSeal Lucky A:1]
HAND LEVELS: High Card Lv6(55x6,p:14), Pair Lv2(25x3,p:14), Two Pair Lv2(40x3,p:4), Flush Lv2(50x6,p:0), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (165 x 43 = 7,095)
HUD: selecting_hand | A6 | $18 | H:4 D:1 | 0/40,000 | Boss:The Hook | Jokers:Hanging Chad,Half Joker,Scary Face,Bootstraps,Erosion
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `18060` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `d04b7ebaacf3c000a0fe5386e7661a37093aba59c450fe3df2240f2e70fa5685`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `292` |
| 2 | The Wall | Hologram, Greedy Joker, Half Joker | - | `1,610` |
| 3 | The Psychic | Arrowhead | Clearance Sale | `3,577` |
| 4 | The House | Photograph | - | `8,925` |
| 5 | The Mouth | - | - | `12,066` |
| 6 | The Serpent | - | - | `17,200` |
| 7 | The Flint | - | - | `18,060` |

### Peak-Hand Turn Snapshot (Turn `205`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `215.0 x 84.0 = 18060`
- **Jokers:** `Greedy Joker, Half Joker, Arrowhead, Photograph, Hologram`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/52,500 | BestHand: 17,200
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Greedy Joker - Played Diamonds give +3 Mult when scored [sell:$2]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Arrowhead - Played Spades give +50 Chips when scored [sell:$2]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Hologram (now:x2M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KS | [1] QH | [2] QH(Gold,Foil) | [3] JS | [4] JH | [5] 6S | [6] 6C | [7] 2S
DECK (29/55 left): S:4 H:6 C:7 D:11 Wild:1 Stone:1 | Ranks: A:3 K:3 Q:3 J:1 10:1 9:2 8:4 7:1 6:2 5:3 4:1 3:2 2:2
DECK MODS: Enh:Steel:2,Mult:1,Stone:1,Wild:1 | Special:[Steel A:1,Mult 8:1,Stone Stone:1,Steel 5:1]
HAND LEVELS: Pair Lv10(145x11,p:30), High Card Lv8(75x8,p:9), Two Pair Lv5(100x6,p:1), Three of a Kind Lv3(70x7,p:0), Straight Lv2(60x7,p:2), Flush Lv1(35x4,p:5), Full House Lv1(40x4,p:3) | MostPlayed:Pair
LAST PLAY: High Card (135 x 88 = 11,880)
HUD: selecting_hand | A7 | $17 | H:4 D:0 | 0/52,500 | Boss:The Flint | Jokers:Greedy Joker,Half Joker,Arrowhead,Photograph,Hologram
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd32_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.434045e+4` (log10: `4.536`)
- **Geometric Mean Best Hand:** `1.399317e+4` (mean log10: `4.146`)
- **Max Best Hand:** `299436` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `10.0%` (2/20) | **Mean Ante:** `5.30` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 10 | Yes | `299,436` | Yes | **PASS** | `233a532e0407` |
| 2 | `BHS70012` | 1 | 7 | No | `129,350` | Yes | **PASS** | `9053270c8462` |
| 3 | `BHS70003` | 1 | 8 | Yes | `53,352` | Yes | **PASS** | `cf18be15f7be` |
| 4 | `BHS70019` | 1 | 5 | No | `32,640` | Yes | **PASS** | `2b0145e61784` |
| 5 | `BHS70008` | 1 | 7 | No | `26,676` | Yes | **PASS** | `72376cc3ca90` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `299436` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `233a532e0407cece6da9a2b72bcf7a2f5ed6e2bcb3cbb82a313732879afb46bf`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie | - | `640` |
| 2 | The Head | Wrathful Joker, Seeing Double, Constellation, Half Joker | - | `2,548` |
| 3 | The Hook | Brainstorm | - | `2,671` |
| 4 | The Goad | - | - | `6,476` |
| 5 | The Eye | Baseball Card | - | `30,010` |
| 6 | The Window | Blackboard, Card Sharp | - | `86,769` |
| 7 | The Ox | - | - | `143,836` |
| 8 | Amber Acorn | Faceless Joker, Blackboard, Baseball Card, Faceless Joker, Brainstorm, Card Sharp, Constellation | - | `287,043` |
| 9 | The Club | - | Director's Cut | `296,611` |
| 10 | The Manacle | - | - | `299,436` |

### Peak-Hand Turn Snapshot (Turn `259`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `106.0 x 2824.875000000002 = 299436`
- **Jokers:** `Blackboard, Baseball Card, Faceless Joker, Brainstorm, Card Sharp, Constellation`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R27 | PHASE: selecting_hand
Money: $11 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 395,481/560,000 | BestHand: 296,611
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (6/6):
  [0] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [1] Baseball Card - Uncommon Jokers each give X1.5 Mult [sell:$4]
  [2] Faceless Joker [Neg] - Earn $5 if 3+ face cards are discarded at once [sell:$4]
  [3] Brainstorm - Copies ability of leftmost Joker [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [5] Constellation (now:x3.1M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (8): [0] AS | [1] 10C | [2] 9C | [3] 7C | [4] 4C | [5] 3S | [6] 3C | [7] 2S
DECK (30/52 left): S:9 H:5 C:8 D:8 | Ranks: A:1 K:4 Q:2 J:2 10:2 9:1 8:3 7:1 6:3 5:3 4:3 3:2 2:3
DECK MODS: Enh:Gold:1 | Seals:RedSeal:2 | Special:[Gold K:1,RedSeal Q:1,RedSeal K:1]
HAND LEVELS: High Card Lv10(95x10,p:22), Flush Lv5(95x12,p:5), Straight Lv4(120x13,p:5), Two Pair Lv4(80x5,p:2), Full House Lv4(115x10,p:1), Four of a Kind Lv4(150x16,p:0), Pair Lv3(40x4,p:17), Three of a Kind Lv3(70x7,p:1) | MostPlayed:High Card
LAST PLAY: High Card (105 x 2,824.9 = 296,611)
HUD: selecting_hand | A10 | $11 | H:2 D:0 | 395,481/560,000 | Boss:The Manacle | Jokers:Blackboard,Baseball Card,Faceless Joker,Brainstorm,Card Sharp,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `129350` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `9053270c8462035ded4099aed3a62906b7b5ccf7cbf7bdff827077f8865e4a24`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Jolly Joker, Sly Joker, Hanging Chad, Red Card | - | `1,000` |
| 2 | The Arm | Mystic Summit | - | `1,280` |
| 3 | The Fish | Half Joker | - | `3,565` |
| 4 | The House | Scary Face, Arrowhead | - | `7,585` |
| 5 | The Wall | Gros Michel, Bootstraps | - | `49,868` |
| 6 | The Hook | Erosion, Photograph | - | `129,350` |
| 7 | The Serpent | - | - | `56,938` |

### Peak-Hand Turn Snapshot (Turn `158`, Ante `6`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `High Card` -> `325.0 x 398.0 = 129350`
- **Jokers:** `Hanging Chad, Scary Face, Arrowhead, Erosion, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R18 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/40,000 | BestHand: 49,868
ACTIVE BLIND: The Hook (40,000): Discards 2 random cards per hand played
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
  [2] Arrowhead - Played Spades give +50 Chips when scored [sell:$3]
  [3] Erosion - +4 Mult for each card below starting deck size [sell:$3]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hierophant: none
HAND (8): [0] AD(Gold) | [1] KS(Glass) | [2] QH(Gold) | [3] JH | [4] 10D | [5] 8D | [6] 4D | [7] 2S
DECK (42/51 left): S:10 H:11 C:12 D:9 | Ranks: A:1 K:3 Q:3 J:3 10:3 9:4 8:3 7:4 6:4 5:4 4:3 3:4 2:3
DECK MODS: Enh:Steel:1,Lucky:1 | Seals:PurpleSeal:1 | Special:[Steel J:1,PurpleSeal Lucky A:1]
HAND LEVELS: High Card Lv6(55x6,p:9), Pair Lv3(40x4,p:11), Two Pair Lv3(60x4,p:3), Flush Lv3(65x8,p:1), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (325 x 94 = 30,550)
HUD: selecting_hand | A6 | $10 | H:4 D:3 | 0/40,000 | Boss:The Hook | Jokers:Hanging Chad,Scary Face,Arrowhead,Erosion,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `53352` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `cf18be15f7be619d4a12c93f2cf0322922a2e1941ec88626a26e652493fd3ff4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Castle, Greedy Joker | - | `576` |
| 2 | The House | Mystic Summit, Golden Joker | - | `1,978` |
| 3 | The Needle | Green Joker, Hologram, Card Sharp | Tarot Merchant | `3,999` |
| 4 | The Pillar | - | - | `8,568` |
| 5 | The Wheel | - | - | `14,976` |
| 6 | The Goad | - | - | `27,216` |
| 7 | The Window | - | - | `35,328` |
| 8 | Violet Vessel | - | - | `53,352` |

### Peak-Hand Turn Snapshot (Turn `220`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `Pair` -> `171.0 x 312.0 = 53352`
- **Jokers:** `Castle, Mystic Summit, Green Joker, Hologram, Card Sharp`
- **Vouchers:** `Tarot Merchant`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 15,510/300,000 | BestHand: 43,800
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
VOUCHERS (1): Tarot Merchant (Tarot cards appear 2x more frequently in shop)
JOKERS (5/5):
  [0] Castle (now:+111C, target:Hearts) - Gains +3 Chips per discarded card of active suit [sell:$3]
  [1] Mystic Summit [Holo] - +15 Mult when 0 discards remaining [sell:$4]
  [2] Green Joker (now:+18M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Hologram (now:x2M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] KS | [1] KD | [2] KD(Mult) | [3] 6C | [4] 5S | [5] 4S | [6] 4H | [7] 4D
DECK (26/56 left): S:7 H:7 C:6 D:6 | Ranks: K:2 Q:3 J:3 10:2 9:4 8:2 7:1 6:1 5:1 4:1 3:4 2:2
DECK MODS: Enh:Bonus:1 | Special:[Bonus Q:1]
HAND LEVELS: Two Pair Lv5(100x6,p:9), High Card Lv5(45x5,p:4), Pair Lv3(40x4,p:41), Flush Lv3(65x8,p:2), Four of a Kind Lv2(90x10,p:0), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (165 x 94 = 15,510)
HUD: selecting_hand | A8 | $15 | H:3 D:0 | 15,510/300,000 | Boss:Violet Vessel | Jokers:Castle,Mystic Summit,Green Joker,Hologram,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `32640` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `2b0145e6178434ce06a8b6eccb70341dc8263663926a245b7bd68d7b94e693a6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Hallucination | - | `332` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `1,800` |
| 3 | The Water | - | - | `8,064` |
| 4 | The Mouth | Sock and Buskin | - | `5,700` |
| 5 | The Wall | Ice Cream | - | `32,640` |

### Peak-Hand Turn Snapshot (Turn `114`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `170.0 x 192.0 = 32640`
- **Jokers:** `Burnt Joker, Card Sharp, Hanging Chad, Sock and Buskin, Ice Cream`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 11,200/16,500 | BestHand: 11,200
ACTIVE BLIND: Big Blind (16,500)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Ice Cream (now:+95C) - +100 Chips, -5 Chips per hand played [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] KS(Glass) | [1] 10S | [2] 8S | [3] 7S | [4] 5D | [5] 4D | [6] 3D | [7] 2S
DECK (32/51 left): S:4 H:10 C:9 D:9 | Ranks: A:3 K:3 Q:1 J:4 10:3 9:2 7:3 6:4 5:3 4:2 3:1 2:3
HAND LEVELS: Pair Lv11(160x12,p:18), High Card Lv4(35x4,p:3), Flush Lv4(80x10,p:0), Two Pair Lv3(60x4,p:4), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: High Card (175 x 64 = 11,200)
HUD: selecting_hand | A5 | $12 | H:3 D:0 | 11,200/16,500 | Boss:The Wall | Jokers:Burnt Joker,Card Sharp,Hanging Chad,Sock and Buskin,Ice Cream
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `26676` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `72376cc3ca90490bc24f407b77bb3a718acee163601803b213968f15bc82b645`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd | - | `548` |
| 2 | The House | Fibonacci, Zany Joker, Smiley Face, Hologram | - | `12,702` |
| 3 | The Tooth | Mystic Summit | Clearance Sale | `11,025` |
| 4 | The Water | - | - | `12,075` |
| 5 | The Pillar | - | - | `13,700` |
| 6 | The Fish | - | Liquidation | `20,007` |
| 7 | The Serpent | Gros Michel | - | `26,676` |

### Peak-Hand Turn Snapshot (Turn `173`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `216.0 x 123.5 = 26676`
- **Jokers:** `Odd Todd, Fibonacci, Smiley Face, Gros Michel, Hologram`
- **Vouchers:** `Clearance Sale, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 2 Discards: 2 HandSize: 8 | Score: 17,317/52,500 | BestHand: 24,024
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Liquidation (All cards and packs in shop are 50% off)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$1]
  [1] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$2]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [3] Gros Michel - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$1]
  [4] Hologram (now:x3.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] QS | [1] 10H | [2] 9H | [3] 9D | [4] 8H | [5] 8C | [6] 4H | [7] 2D
DECK (37/60 left): S:11 H:8 C:9 D:8 Stone:1 | Ranks: A:3 K:2 Q:2 J:3 10:1 9:3 8:4 7:2 6:4 5:3 4:3 3:4 2:2
DECK MODS: Enh:Bonus:1,Stone:1 | Ed:Holo:1,Foil:1 | Special:[Bonus 4:1,Holo 8:1,Foil 8:1,Stone Stone:1]
HAND LEVELS: Two Pair Lv6(120x7,p:10), Pair Lv6(85x7,p:5), High Card Lv3(25x3,p:6), Flush Lv2(50x6,p:6), Straight Lv2(60x7,p:5), Full House Lv1(40x4,p:4) | MostPlayed:Two Pair
LAST PLAY: Pair (161 x 37.8 = 6,077)
HUD: selecting_hand | A7 | $16 | H:2 D:2 | 17,317/52,500 | Boss:The Serpent | Jokers:Odd Todd,Fibonacci,Smiley Face,Gros Michel,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5]}}
</tool_call>
```


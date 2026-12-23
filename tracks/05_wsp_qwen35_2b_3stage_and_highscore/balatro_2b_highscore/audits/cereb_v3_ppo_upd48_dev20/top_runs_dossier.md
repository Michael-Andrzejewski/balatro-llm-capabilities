# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd48_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.531760e+4` (log10: `4.185`)
- **Geometric Mean Best Hand:** `1.063679e+4` (mean log10: `4.027`)
- **Max Best Hand:** `63995` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `15.0%` (3/20) | **Mean Ante:** `5.50` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70008` | 1 | 8 | Yes | `63,995` | Yes | **PASS** | `9921f39711d0` |
| 2 | `BHS70003` | 1 | 8 | Yes | `49,020` | Yes | **PASS** | `8fe40dc51272` |
| 3 | `BHS70001` | 1 | 8 | Yes | `36,601` | Yes | **PASS** | `2e14a3fe1568` |
| 4 | `BHS70015` | 1 | 7 | No | `24,960` | Yes | **PASS** | `1ad9a1bbf538` |
| 5 | `BHS70012` | 1 | 6 | No | `15,355` | Yes | **PASS** | `e9c8579025a2` |

## 3.1 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `63995` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `9921f39711d0728f1c5dd6e4ee8234bb030512c2c842c5ec95adf1326ceffcf5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd | - | `548` |
| 2 | The House | Fibonacci, Zany Joker, Smiley Face, Hologram | - | `12,702` |
| 3 | The Tooth | Mystic Summit | Clearance Sale | `11,025` |
| 4 | The Water | - | - | `12,075` |
| 5 | The Pillar | - | - | `30,450` |
| 6 | The Fish | Sock and Buskin | Liquidation | `28,392` |
| 7 | The Serpent | - | - | `63,995` |
| 8 | Cerulean Bell | - | - | `36,029` |

### Peak-Hand Turn Snapshot (Turn `192`, Ante `7`)
- **Blind:** `The Serpent` (`bl_serpent`) | **Score Breakdown:** `Flush` -> `203.0 x 315.25 = 63995`
- **Jokers:** `Odd Todd, Fibonacci, Smiley Face, Hologram, Sock and Buskin`
- **Vouchers:** `Clearance Sale, Liquidation`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/70,000 | BestHand: 33,670
ACTIVE BLIND: The Serpent (70,000): After Play or Discard, always draw 3 cards
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Liquidation (All cards and packs in shop are 50% off)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$1]
  [1] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$2]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [3] Hologram (now:x3.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$1]
  [4] Sock and Buskin - Retrigger all played face cards [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (9): [0] JH | [1] JH(Glass,BlueSeal) | [2] 10H | [3] 9C | [4] 8H(Holo) | [5] 6D | [6] 5H | [7] 3H | [8] Stone
DECK (46/60 left): S:11 H:9 C:13 D:13 | Ranks: A:4 K:7 Q:3 J:3 10:3 9:4 8:4 7:3 6:1 5:3 4:4 3:3 2:4
DECK MODS: Enh:Glass:2,Lucky:1 | Seals:BlueSeal:1 | Special:[BlueSeal Glass 5:1,Glass A:1,Lucky K:1]
HAND LEVELS: Pair Lv6(85x7,p:7), High Card Lv6(55x6,p:5), Flush Lv5(95x12,p:7), Two Pair Lv4(80x5,p:8), Straight Lv3(90x10,p:6), Full House Lv1(40x4,p:5) | MostPlayed:Two Pair
LAST PLAY: Straight (192 x 58.5 = 11,232)
HUD: selecting_hand | A7 | $19 | H:4 D:2 | 0/70,000 | Boss:The Serpent | Jokers:Odd Todd,Fibonacci,Smiley Face,Hologram,Sock and Buskin
LEGAL TOOLS: play_hand(cards 0..8), discard(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `49020` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `8fe40dc51272bc26b262fab2a997999980a2bf7a995355f0a3a0244ea28eff97`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Castle, Greedy Joker | - | `576` |
| 2 | The House | Mystic Summit, Golden Joker | - | `1,978` |
| 3 | The Needle | Green Joker, Hologram, Card Sharp | - | `2,581` |
| 4 | The Pillar | - | - | `7,380` |
| 5 | The Wheel | - | - | `18,300` |
| 6 | The Goad | - | - | `36,036` |
| 7 | The Window | - | - | `46,314` |
| 8 | Violet Vessel | - | - | `49,020` |

### Peak-Hand Turn Snapshot (Turn `213`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `Pair` -> `215.0 x 228.0 = 49020`
- **Jokers:** `Castle, Mystic Summit, Green Joker, Hologram, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 15,466/300,000 | BestHand: 48,960
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
JOKERS (5/5):
  [0] Castle (now:+108C, target:Hearts) - Gains +3 Chips per discarded card of active suit [sell:$3]
  [1] Mystic Summit [Holo] - +15 Mult when 0 discards remaining [sell:$4]
  [2] Green Joker (now:+5M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Hologram (now:x2M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AS | [1] AC | [2] 8S | [3] 7H | [4] 7C | [5] 6C | [6] 5D(Wild) | [7] 4H
DECK (29/56 left): S:9 H:7 C:6 D:6 Stone:1 | Ranks: K:2 Q:2 J:3 10:2 9:4 8:2 7:1 6:1 5:2 4:3 3:4 2:2
DECK MODS: Enh:Stone:1 | Special:[Stone Stone:1]
HAND LEVELS: Pair Lv6(85x7,p:35), Two Pair Lv5(100x6,p:7), High Card Lv4(35x4,p:2), Flush Lv3(65x8,p:3), Three of a Kind Lv3(70x7,p:0), Straight Lv1(30x4,p:4), Full House Lv1(40x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (209 x 74 = 15,466)
HUD: selecting_hand | A8 | $18 | H:3 D:0 | 15,466/300,000 | Boss:Violet Vessel | Jokers:Castle,Mystic Summit,Green Joker,Hologram,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `36601` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `2e14a3fe1568d76cb2a21e6bbd12efa0a8da36a95f25415f2470bb1c554996dd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Supernova | - | `1,575` |
| 3 | The Hook | Bootstraps, Odd Todd, Lusty Joker | - | `6,720` |
| 4 | The Wheel | Smiley Face | - | `9,864` |
| 5 | The Arm | - | - | `13,886` |
| 6 | The House | Ramen, Gros Michel | - | `18,288` |
| 7 | The Psychic | Hanging Chad | - | `34,214` |
| 8 | Crimson Heart | - | - | `36,601` |

### Peak-Hand Turn Snapshot (Turn `189`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `160.0 x 228.75999999999996 = 36601`
- **Jokers:** `Spare Trousers, Smiley Face, Gros Michel, Hanging Chad, Ramen`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/50,000 | BestHand: 34,214
ACTIVE BLIND: Small Blind (50,000)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+30M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Gros Michel - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$2]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Ramen (now:x1.72M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] QD(Glass) | [1] QH | [2] QH | [3] 10C | [4] 9S | [5] 7C | [6] 3H | [7] 2S
DECK (43/51 left): S:12 H:10 C:10 D:11 | Ranks: A:3 K:3 Q:3 J:4 10:2 9:3 8:4 7:3 6:4 5:4 4:4 3:3 2:3
DECK MODS: Enh:Steel:2,Glass:1,Mult:1,Bonus:1 | Seals:RedSeal:1 | Special:[Steel Q:2,Glass A:1,Mult J:1,RedSeal K:1]
HAND LEVELS: Flush Lv6(110x14,p:9), Two Pair Lv5(100x6,p:13), High Card Lv5(45x5,p:7), Pair Lv5(70x6,p:4), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Pair (160 x 122.1 = 19,539)
HUD: selecting_hand | A8 | $17 | H:4 D:4 | 0/50,000 | Boss:Crimson Heart | Jokers:Spare Trousers,Smiley Face,Gros Michel,Hanging Chad,Ramen
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `24960` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `1ad9a1bbf538320479616a682cf0bce8b54d0b30a40e61b503bb211c827d8ce2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `372` |
| 2 | The Wall | Hologram, Greedy Joker, Half Joker | - | `1,686` |
| 3 | The Psychic | Arrowhead | Clearance Sale | `3,380` |
| 4 | The House | Photograph | - | `6,358` |
| 5 | The Mouth | - | - | `13,541` |
| 6 | The Serpent | Pareidolia | - | `19,888` |
| 7 | The Flint | - | - | `24,960` |

### Peak-Hand Turn Snapshot (Turn `178`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `260.0 x 96.0 = 24960`
- **Jokers:** `Half Joker, Hologram, Arrowhead, Photograph, Pareidolia`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/52,500 | BestHand: 21,804
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [1] Hologram (now:x2M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
  [2] Arrowhead - Played Spades give +50 Chips when scored [sell:$2]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Pareidolia - All cards are considered face cards [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KS | [1] QH | [2] QH(Gold,Foil) | [3] QC | [4] 10C | [5] 5S | [6] 3H | [7] 3C
DECK (43/56 left): S:9 H:10 C:10 D:14 Wild:1 | Ranks: A:2 K:3 Q:2 J:4 10:2 9:4 8:3 7:2 6:6 5:3 4:4 3:2 2:6
DECK MODS: Enh:Steel:1,Wild:1 | Seals:BlueSeal:1 | Special:[Steel 2:1,BlueSeal K:1,Wild 6:1]
HAND LEVELS: Pair Lv13(190x14,p:27), High Card Lv9(85x9,p:6), Two Pair Lv4(80x5,p:0), Three of a Kind Lv3(70x7,p:0), Straight Lv2(60x7,p:3), Flush Lv1(35x4,p:4), Full House Lv1(40x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (237 x 92 = 21,804)
HUD: selecting_hand | A7 | $20 | H:4 D:3 | 0/52,500 | Boss:The Flint | Jokers:Half Joker,Hologram,Arrowhead,Photograph,Pareidolia
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `15355` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `e9c8579025a2fbe4a882e6f49e4a3f702dd84387c7221ed97b8e906c25186df5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Jolly Joker, Sly Joker, Hanging Chad, Red Card | - | `1,000` |
| 2 | The Arm | Mystic Summit | - | `1,280` |
| 3 | The Fish | Half Joker | - | `3,737` |
| 4 | The House | Scary Face | - | `7,585` |
| 5 | The Wall | Gros Michel, Bootstraps | - | `15,355` |
| 6 | - | Erosion | - | `11,100` |

### Peak-Hand Turn Snapshot (Turn `116`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `185.0 x 83.0 = 15355`
- **Jokers:** `Hanging Chad, Half Joker, Scary Face, Gros Michel, Bootstraps`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $14 (cap:$25) | Hands: 1 Discards: 1 HandSize: 8 | Score: 29,295/44,000 | BestHand: 11,938
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
  [3] Gros Michel [Holo] - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$4]
  [4] Bootstraps - +2 Mult for every $5 you have [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] KS(Glass) | [1] KD | [2] 10S | [3] 7H | [4] 7C | [5] 6S | [6] 5D | [7] 2C
DECK (25/51 left): S:6 H:8 C:7 D:4 | Ranks: A:3 K:2 Q:2 J:3 10:3 9:3 8:1 7:2 6:1 4:1 3:2 2:2
DECK MODS: Enh:Gold:2,Steel:1 | Seals:PurpleSeal:1 | Special:[PurpleSeal Steel A:1,Gold Q:1,Gold A:1]
HAND LEVELS: High Card Lv4(35x4,p:6), Pair Lv2(25x3,p:12), Two Pair Lv2(40x3,p:4), Flush Lv2(50x6,p:0), Full House Lv1(40x4,p:3), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (155 x 63 = 9,765)
HUD: selecting_hand | A5 | $14 | H:1 D:1 | 29,295/44,000 | Boss:The Wall | Jokers:Hanging Chad,Half Joker,Scary Face,Gros Michel,Bootstraps
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


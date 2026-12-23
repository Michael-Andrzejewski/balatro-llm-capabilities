# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd40_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.487175e+4` (log10: `4.396`)
- **Geometric Mean Best Hand:** `1.363144e+4` (mean log10: `4.135`)
- **Max Best Hand:** `209587` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `15.0%` (3/20) | **Mean Ante:** `5.65` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70006` | 1 | 10 | Yes | `209,587` | Yes | **PASS** | `81bc02e069c9` |
| 2 | `BHS70014` | 1 | 8 | Yes | `56,760` | Yes | **PASS** | `4bb654ddfd08` |
| 3 | `BHS70001` | 1 | 8 | Yes | `36,199` | Yes | **PASS** | `9de26f7f4d5d` |
| 4 | `BHS70013` | 1 | 5 | No | `26,786` | Yes | **PASS** | `1cd3901cf5c0` |
| 5 | `BHS70012` | 1 | 5 | No | `18,200` | Yes | **PASS** | `9e9363e47e4e` |

## 3.1 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `209587` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `81bc02e069c9d3852711644966904830d38e7f66db1ae570512dd5fdacaaecb5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie | - | `640` |
| 2 | The Head | Wrathful Joker, Seeing Double, Constellation, Half Joker | - | `1,886` |
| 3 | The Hook | Brainstorm | - | `3,543` |
| 4 | The Goad | - | - | `6,186` |
| 5 | The Eye | Baseball Card | - | `28,509` |
| 6 | The Window | Blackboard | - | `30,946` |
| 7 | The Ox | - | - | `64,164` |
| 8 | Amber Acorn | Faceless Joker, Baseball Card, Brainstorm, Faceless Joker, Constellation, Blackboard, Half Joker | - | `145,872` |
| 9 | The Club | Photograph | Director's Cut | `209,587` |
| 10 | - | - | - | `95,681` |

### Peak-Hand Turn Snapshot (Turn `226`, Ante `9`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `115.0 x 1822.500000000001 = 209587`
- **Jokers:** `Baseball Card, Faceless Joker, Blackboard, Photograph, Constellation, Brainstorm`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R24 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 48,296/110,000 | BestHand: 145,872
ACTIVE BLIND: Small Blind (110,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (6/6):
  [0] Baseball Card - Uncommon Jokers each give X1.5 Mult [sell:$4]
  [1] Faceless Joker [Neg] - Earn $5 if 3+ face cards are discarded at once [sell:$4]
  [2] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Constellation (now:x3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [5] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (8): [0] QS | [1] QC(RedSeal) | [2] 10C | [3] 8C | [4] 8D | [5] 5S | [6] 4C | [7] 3H
DECK (31/52 left): S:7 H:7 C:9 D:8 | Ranks: A:1 K:3 Q:1 J:4 10:1 9:2 8:2 7:4 6:3 5:2 4:3 3:3 2:2
DECK MODS: Enh:Glass:1 | Seals:RedSeal:1 | Special:[Glass A:1,RedSeal K:1]
HAND LEVELS: High Card Lv10(95x10,p:19), Straight Lv5(150x16,p:5), Flush Lv4(80x10,p:3), Two Pair Lv4(80x5,p:2), Full House Lv4(115x10,p:1), Pair Lv3(40x4,p:13), Three of a Kind Lv3(70x7,p:3), Four of a Kind Lv3(120x13,p:0) | MostPlayed:High Card
LAST PLAY: High Card (106 x 455.6 = 48,296)
HUD: selecting_hand | A9 | $16 | H:3 D:0 | 48,296/110,000 | Boss:The Club | Jokers:Baseball Card,Faceless Joker,Blackboard,Photograph,Constellation,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,4,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `56760` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `4bb654ddfd0863562cec811dc826f2035c95c01f03a9f9cdc608af22223f7f68`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Lusty Joker, Business Card | - | `644` |
| 2 | The Needle | Greedy Joker | - | `1,232` |
| 3 | The Window | Bull, Hanging Chad | - | `3,576` |
| 4 | The Goad | Green Joker, Hologram | - | `9,450` |
| 5 | The Pillar | Card Sharp | - | `17,290` |
| 6 | The Head | Acrobat | - | `45,360` |
| 7 | The Arm | - | - | `34,830` |
| 8 | Amber Acorn | - | - | `56,760` |

### Peak-Hand Turn Snapshot (Turn `216`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `215.0 x 264.0 = 56760`
- **Jokers:** `Hanging Chad, Green Joker, Hologram, Card Sharp, Acrobat`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 3 Discards: 3 HandSize: 8 | Score: 13,640/75,000 | BestHand: 45,360
ACTIVE BLIND: Big Blind (75,000)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Green Joker (now:+27M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Hologram (now:x2.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Acrobat - X3 Mult on final hand of round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] KS(Mult) | [1] KH(Wild,Foil) | [2] QC | [3] 10S | [4] 8D | [5] 6C | [6] 5S | [7] 2S(Gold)
DECK (41/54 left): S:9 H:11 C:11 D:9 Stone:1 | Ranks: A:4 K:3 Q:3 J:2 10:3 9:2 8:3 7:2 6:4 5:2 4:4 3:4 2:4
DECK MODS: Enh:Bonus:4,Gold:1,Stone:1,Mult:1 | Special:[Bonus K:2,Gold A:1,Stone Stone:1,Bonus 8:1]
HAND LEVELS: High Card Lv4(35x4,p:12), Pair Lv2(25x3,p:26), Straight Lv2(60x7,p:7), Two Pair Lv2(40x3,p:3), Full House Lv1(40x4,p:6), Flush Lv1(35x4,p:5), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (155 x 88 = 13,640)
HUD: selecting_hand | A8 | $15 | H:3 D:3 | 13,640/75,000 | Boss:Amber Acorn | Jokers:Hanging Chad,Green Joker,Hologram,Card Sharp,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `36199` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `9de26f7f4d5dcb0dc77f59ccd50d52020b6e66aa08692702839e518fdc59452b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `732` |
| 2 | The Pillar | Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Bootstraps, Odd Todd | - | `7,200` |
| 4 | The Wheel | - | - | `9,864` |
| 5 | The Arm | - | - | `10,260` |
| 6 | The House | Ramen, Gros Michel | - | `15,292` |
| 7 | The Psychic | Hanging Chad | - | `32,486` |
| 8 | Crimson Heart | Abstract Joker | - | `36,199` |

### Peak-Hand Turn Snapshot (Turn `219`, Ante `8`)
- **Blind:** `Crimson Heart` (`bl_final_heart`) | **Score Breakdown:** `Flush` -> `221.0 x 163.79999999999998 = 36199`
- **Jokers:** `Spare Trousers, Supernova, Hanging Chad, Abstract Joker, Ramen`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/100,000 | BestHand: 32,486
ACTIVE BLIND: Crimson Heart (100,000): One random Joker disabled every hand
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+38M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Hanging Chad [DEBUFF] - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [4] Ramen (now:x1.8M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AH(Glass) | [1] KC | [2] QH | [3] QH | [4] 10H | [5] 8S | [6] 5H | [7] 2H
DECK (31/51 left): S:9 H:8 C:7 D:7 | Ranks: A:1 K:2 Q:2 J:4 10:2 9:1 8:2 7:3 6:2 5:3 4:3 3:4 2:2
DECK MODS: Enh:Mult:1,Glass:1,Bonus:1 | Seals:RedSeal:1 | Special:[Mult J:1,RedSeal K:1,Glass Q:1,Bonus J:1]
HAND LEVELS: Flush Lv7(125x16,p:5), High Card Lv6(55x6,p:12), Two Pair Lv5(100x6,p:16), Pair Lv5(70x6,p:2), Full House Lv2(65x6,p:3), Straight Lv1(30x4,p:5), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Two Pair
LAST PLAY: High Card (135 x 136.3 = 18,403)
HUD: selecting_hand | A8 | $19 | H:4 D:1 | 0/100,000 | Boss:Crimson Heart | Jokers:Spare Trousers,Supernova,Hanging Chad,Abstract Joker,Ramen
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `26786` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `1cd3901cf5c0f14eef1ac509d381d7931673e17991569886580c187f410ea0a4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Shoot the Moon, The Duo | - | `1,080` |
| 2 | The Window | Scholar, Wily Joker, Zany Joker | - | `4,550` |
| 3 | The Water | Ramen | - | `24,476` |
| 4 | The Wheel | Golden Joker | - | `7,113` |
| 5 | The Serpent | Blackboard, Photograph, Brainstorm | - | `26,786` |

### Peak-Hand Turn Snapshot (Turn `138`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `142.0 x 188.6399999999999 = 26786`
- **Jokers:** `Scholar, The Duo, Ramen, Blackboard, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/16,500 | BestHand: 24,476
ACTIVE BLIND: Big Blind (16,500)
JOKERS (5/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [1] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [2] Ramen (now:x1.31M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Temperance: none
HAND (8): [0] AS | [1] AD | [2] KC | [3] QH | [4] QC | [5] JC | [6] 9S | [7] 5S
DECK (43/54 left): S:10 H:11 C:10 D:12 | Ranks: A:4 K:4 Q:1 J:3 10:3 9:3 8:3 7:4 6:4 5:3 4:4 3:4 2:3
DECK MODS: Enh:Bonus:1 | Seals:GoldSeal:1 | Special:[GoldSeal K:1,Bonus K:1]
HAND LEVELS: Pair Lv3(40x4,p:6), Two Pair Lv3(60x4,p:6), High Card Lv3(25x3,p:1), Flush Lv2(50x6,p:3), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:2), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (102 x 101.8 = 10,387)
HUD: selecting_hand | A5 | $22 | H:4 D:3 | 0/16,500 | Boss:The Serpent | Jokers:Scholar,The Duo,Ramen,Blackboard,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `18200` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `9e9363e47e4e97a238e1192abd1ea9f0cdec550743a1d9fda89f83af84a9c2de`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Jolly Joker, Sly Joker, Hanging Chad, Red Card | - | `1,000` |
| 2 | The Arm | Mystic Summit | - | `1,280` |
| 3 | The Fish | Half Joker | - | `3,565` |
| 4 | The House | Scary Face | - | `7,585` |
| 5 | The Wall | Gros Michel, Bootstraps | - | `18,200` |

### Peak-Hand Turn Snapshot (Turn `114`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Two Pair` -> `280.0 x 65.0 = 18200`
- **Jokers:** `Hanging Chad, Half Joker, Scary Face, Gros Michel, Bootstraps`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/44,000 | BestHand: 13,340
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Scary Face [Holo] - Played face cards give +30 Chips when scored [sell:$3]
  [3] Gros Michel [Holo] - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$4]
  [4] Bootstraps - +2 Mult for every $5 you have [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] KS(Glass) | [1] KD | [2] QS | [3] QC | [4] 9S | [5] 9H | [6] 8C | [7] 6S
DECK (23/51 left): S:5 H:7 C:7 D:4 | Ranks: A:3 K:2 Q:2 J:3 10:3 9:1 8:1 7:2 6:1 4:1 3:2 2:2
DECK MODS: Enh:Gold:2,Steel:1 | Seals:PurpleSeal:1 | Special:[PurpleSeal Steel A:1,Gold Q:1,Gold A:1]
HAND LEVELS: High Card Lv4(35x4,p:3), Pair Lv2(25x3,p:12), Two Pair Lv2(40x3,p:3), Flush Lv2(50x6,p:0), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: High Card (155 x 59 = 9,145)
HUD: selecting_hand | A5 | $16 | H:4 D:0 | 0/44,000 | Boss:The Wall | Jokers:Hanging Chad,Half Joker,Scary Face,Gros Michel,Bootstraps
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```


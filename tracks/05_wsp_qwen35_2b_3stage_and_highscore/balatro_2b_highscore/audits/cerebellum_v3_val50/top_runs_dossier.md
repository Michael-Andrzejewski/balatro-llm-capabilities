# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v3_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.066615e+5` (log10: `5.487`)
- **Geometric Mean Best Hand:** `1.117972e+4` (mean log10: `4.048`)
- **Max Best Hand:** `10644480` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `16.0%` (8/50) | **Mean Ante:** `5.08` | **Max Ante:** `11`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80048` | 1 | 11 | Yes | `1.064e7` | Yes | **PASS** | `bce9067f3215` |
| 2 | `BHS80040` | 1 | 11 | Yes | `3,421,440` | Yes | **PASS** | `744b4ea295d3` |
| 3 | `BHS80027` | 1 | 10 | Yes | `304,920` | Yes | **PASS** | `f80b82eec8ee` |
| 4 | `BHS80010` | 1 | 8 | Yes | `109,076` | Yes | **PASS** | `921be6378e35` |
| 5 | `BHS80001` | 1 | 10 | Yes | `109,025` | Yes | **PASS** | `1626d2498c24` |

## 3.1 Run Detail: Seed `BHS80048` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `10644480` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `bce9067f3215165563868c75a20bc00efe0133337e7af880d0fd121f476d7b7a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Supernova, Fortune Teller | - | `625` |
| 2 | The Manacle | Banner, Superposition | - | `1,672` |
| 3 | The Water | Scary Face, Brainstorm, Abstract Joker | - | `6,840` |
| 4 | The Arm | Hologram, Hanging Chad | Paint Brush | `13,090` |
| 5 | The Serpent | Photograph | Blank | `17,617` |
| 6 | The Ox | - | Grabber | `67,500` |
| 7 | The Club | Baron | Wasteful | `171,000` |
| 8 | Violet Vessel | Dusk | Palette | `325,600` |
| 9 | The Hook | - | Crystal Ball | `2,865,280` |
| 10 | The Needle | - | Overstock | `951,808` |
| 11 | - | - | Overstock Plus | `1.064e7` |

### Peak-Hand Turn Snapshot (Turn `338`, Ante `11`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Five of a Kind` -> `210.0 x 50688.0 = 10644480`
- **Jokers:** `Hanging Chad, Dusk, Photograph, Hologram, Brainstorm`
- **Vouchers:** `Blank, Crystal Ball, Grabber, Overstock, Overstock Plus, Paint Brush, Palette, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 11 R31 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 5 Discards: 1 HandSize: 10 | Score: 0/7,200,000 | BestHand: 2,865,280
ACTIVE BLIND: Small Blind (7,200,000)
VOUCHERS (8): Blank (Does nothing?), Crystal Ball (+1 consumable slot), Grabber (Permanently gain +1 hand per round), Overstock (+1 card slot available in shop), Overstock Plus (+1 card slot available in shop (4 total)), Paint Brush (+1 hand size), Palette (+1 hand size), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Dusk - Retrigger all played cards in final hand of round [sell:$2]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Hologram (now:x2.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/3) | LastTarot/Planet: Justice: none
HAND (10): [0] KS(Glass) | [1] KS(Steel) | [2] KH | [3] KH | [4] KH | [5] KC | [6] QD | [7] JH | [8] JD | [9] 9C
DECK (26/52 left): S:4 H:10 C:7 D:5 | Ranks: A:1 K:1 Q:2 J:1 10:5 9:3 7:3 6:2 5:1 4:2 3:3 2:2
DECK MODS: Enh:Gold:2,Mult:1,Bonus:1,Glass:1 | Ed:Poly:1 | Seals:BlueSeal:1 | Special:[BlueSeal Mult 2:1,Gold A:1,Poly 10:1,Bonus 9:1]
HAND LEVELS: Pair Lv11(160x12,p:21), High Card Lv4(35x4,p:9), Flush Lv3(65x8,p:6), Two Pair Lv1(20x2,p:5), Straight Lv1(30x4,p:3), Four of a Kind Lv1(60x7,p:1), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Flush (169 x 5,632 = 951,808)
HUD: selecting_hand | A11 | $3 | H:5 D:1 | 0/7,200,000 | Boss:The Goad | Jokers:Hanging Chad,Dusk,Photograph,Hologram,Brainstorm
LEGAL TOOLS: play_hand(cards 0..9), discard(cards 0..9), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80040` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3421440` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `744b4ea295d34823c27343c2672e70075b4c742fd6b1647da33532daa86c7ab0`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Blue Joker, Supernova | - | `720` |
| 2 | The Flint | Shoot the Moon | Director's Cut | `3,021` |
| 3 | The Club | Gros Michel, Half Joker | Clearance Sale | `6,254` |
| 4 | The Water | Acrobat, Photograph | - | `6,534` |
| 5 | The Window | Cavendish | - | `12,972` |
| 6 | The Psychic | Hanging Chad | Crystal Ball | `143,616` |
| 7 | The Mouth | Card Sharp | Omen Globe | `73,080` |
| 8 | Amber Acorn | Blueprint, Hanging Chad, Card Sharp, Cavendish, Photograph, Blueprint | Grabber | `352,800` |
| 9 | The Tooth | - | Seed Money | `328,320` |
| 10 | The Ox | - | Overstock | `2,856,960` |
| 11 | - | - | - | `3,421,440` |

### Peak-Hand Turn Snapshot (Turn `300`, Ante `11`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `High Card` -> `165.0 x 20736.0 = 3421440`
- **Jokers:** `Hanging Chad, Card Sharp, Cavendish, Blueprint, Photograph`
- **Vouchers:** `Clearance Sale, Crystal Ball, Director's Cut, Grabber, Omen Globe, Overstock, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 11 R31 | PHASE: selecting_hand
Money: $16 (cap:$50) | Hands: 3 Discards: 0 HandSize: 8 | Score: 2,534,400/7,200,000 | BestHand: 2,856,960
ACTIVE BLIND: Small Blind (7,200,000)
VOUCHERS (7): Clearance Sale (All cards and packs in shop are 25% off), Crystal Ball (+1 consumable slot), Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round), Omen Globe (Spectral cards may appear in any Arcana Pack), Overstock (+1 card slot available in shop), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [2] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$1]
  [3] Blueprint - Copies ability of Joker to the right [sell:$3]
  [4] Photograph [Foil] - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/3) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] AS(Steel) | [1] KH(Glass,BlueSeal) | [2] 10H | [3] 10C | [4] 9C | [5] 9D(Glass) | [6] 8S | [7] 7H
DECK (7/41 left): S:1 H:2 C:3 D:1 | Ranks: J:1 7:1 4:1 3:1 2:3
HAND LEVELS: Pair Lv9(130x10,p:35), High Card Lv9(85x9,p:15), Two Pair Lv4(80x5,p:6), Flush Lv2(50x6,p:0), Straight Lv1(30x4,p:4), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (220 x 8,640 = 1,900,800)
HUD: selecting_hand | A11 | $16 | H:3 D:0 | 2,534,400/7,200,000 | Boss:The Wheel | Jokers:Hanging Chad,Card Sharp,Cavendish,Blueprint,Photograph
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80027` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `304920` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `f80b82eec8eeb3f54113f8d8d5fded4e0168e56d4b06e0b8c851301b6871212d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Mad Joker, Constellation | - | `1,200` |
| 2 | The Window | Scary Face, Green Joker, Shoot the Moon | - | `1,520` |
| 3 | The Tooth | - | - | `3,931` |
| 4 | The Mouth | Smiley Face, Half Joker | Overstock | `7,910` |
| 5 | The Flint | Hanging Chad, Misprint | - | `21,090` |
| 6 | The Psychic | - | Clearance Sale | `31,434` |
| 7 | The Needle | - | Overstock Plus | `53,760` |
| 8 | Amber Acorn | Scary Face, Constellation, Hanging Chad, Misprint, Half Joker, Green Joker | Wasteful | `63,250` |
| 9 | The Pillar | Blackboard, Dusk, Blueprint | - | `143,748` |
| 10 | - | - | - | `304,920` |

### Peak-Hand Turn Snapshot (Turn `279`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `220.0 x 1386.0000000000005 = 304920`
- **Jokers:** `Hanging Chad, Misprint, Dusk, Blueprint, Blackboard, Constellation`
- **Vouchers:** `Clearance Sale, Overstock, Overstock Plus, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 351,607/840,000 | BestHand: 262,310
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (4): Clearance Sale (All cards and packs in shop are 25% off), Overstock (+1 card slot available in shop), Overstock Plus (+1 card slot available in shop (4 total)), Wasteful (Permanently gain +1 discard each round)
JOKERS (6/6):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Misprint [Neg] - +0 to +23 Mult [sell:$3]
  [2] Dusk - Retrigger all played cards in final hand of round [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$3]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$2]
  [5] Constellation [Foil] (now:x4.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] KC | [1] QC | [2] JS | [3] 10S | [4] 10C | [5] 6C | [6] 4C | [7] 2S
DECK (21/50 left): S:5 H:4 C:6 D:6 | Ranks: A:2 K:3 Q:1 10:1 9:3 8:1 7:3 6:1 5:2 4:1 3:1 2:2
DECK MODS: Enh:Glass:1 | Seals:GoldSeal:1,PurpleSeal:1 | Special:[GoldSeal Q:1,Glass A:1,PurpleSeal A:1]
HAND LEVELS: Pair Lv8(115x9,p:13), High Card Lv6(55x6,p:22), Flush Lv6(110x14,p:8), Two Pair Lv6(120x7,p:6), Straight Flush Lv6(300x28,p:0), Four of a Kind Lv4(150x16,p:0), Straight Lv4(120x13,p:0), Three of a Kind Lv2(50x5,p:3) | MostPlayed:High Card
LAST PLAY: Pair (197 x 1,108.8 = 218,433)
HUD: selecting_hand | A10 | $10 | H:2 D:0 | 351,607/840,000 | Boss:The Fish | Jokers:Hanging Chad,Misprint,Dusk,Blueprint,Blackboard,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80010` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `109076` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `921be6378e35978879b942afdfdf4620e4a6e032a8cebff7712d8fba7041f953`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Banner | - | `748` |
| 2 | The Wheel | Hanging Chad, Rocket, Raised Fist, Chaos the Clown | - | `5,278` |
| 3 | The Tooth | Spare Trousers | Crystal Ball | `10,146` |
| 4 | The Window | Supernova, Bootstraps, Photograph | - | `12,920` |
| 5 | The Fish | Ramen | - | `32,120` |
| 6 | The Mouth | Abstract Joker | Telescope | `49,975` |
| 7 | The Psychic | - | Omen Globe | `50,122` |
| 8 | Violet Vessel | Smiley Face | - | `109,076` |

### Peak-Hand Turn Snapshot (Turn `212`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `High Card` -> `85.0 x 1283.2499999999998 = 109076`
- **Jokers:** `Hanging Chad, Rocket, Bootstraps, Photograph, Ramen, Smiley Face`
- **Vouchers:** `Crystal Ball, Omen Globe, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 4 Discards: 2 HandSize: 7 | Score: 0/300,000 | BestHand: 71,760
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
VOUCHERS (3): Crystal Ball (+1 consumable slot), Omen Globe (Spectral cards may appear in any Arcana Pack), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (6/6):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Rocket [Poly] (now:$13/rd) - Earn $1 at end of round (+$2 payout per Boss Blind defeated) [sell:$5]
  [2] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [3] Photograph [Neg] - First played face card gives X2 Mult when scored [sell:$5]
  [4] Ramen (now:x1.74M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [5] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (0/3) | LastTarot/Planet: Pluto: none
HAND (7): [0] KH(Glass) | [1] QC | [2] JH | [3] JD | [4] 10C | [5] 7C | [6] 3C
DECK (31/48 left): S:12 H:6 C:6 D:7 | Ranks: A:2 K:2 Q:3 J:3 9:4 8:2 7:2 6:2 5:4 4:4 3:2 2:1
DECK MODS: Enh:Steel:2,Mult:1,Glass:1 | Ed:Foil:1 | Seals:BlueSeal:1,GoldSeal:1 | Special:[Steel Q:2,Mult K:1,Glass J:1,BlueSeal J:1]
HAND LEVELS: High Card Lv6(55x6,p:23), Pair Lv4(55x5,p:7), Flush Lv3(65x8,p:1), Straight Lv2(60x7,p:0), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:3) | MostPlayed:High Card
LAST PLAY: High Card (75 x 299.9 = 22,493)
HUD: selecting_hand | A8 | $12 | H:4 D:2 | 0/300,000 | Boss:Violet Vessel | Jokers:Hanging Chad,Rocket,Bootstraps,Photograph,Ramen,Smiley Face
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `109025` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `1626d2498c24d8401a2ba5c5d9b65a95b028858c01dae2169acbe7f843861242`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Jolly Joker, Raised Fist | - | `640` |
| 2 | The Wall | Shoot the Moon, Walkie Talkie, Ride the Bus | - | `3,690` |
| 3 | The Manacle | Ramen | - | `3,822` |
| 4 | The Club | Stuntman | - | `27,824` |
| 5 | The Needle | Fibonacci | - | `28,800` |
| 6 | The Water | Scary Face, Mail-In Rebate | - | `23,310` |
| 7 | The Ox | Hanging Chad | - | `45,738` |
| 8 | Violet Vessel | Blackboard | - | `91,665` |
| 9 | The Window | - | - | `103,534` |
| 10 | - | - | - | `109,025` |

### Peak-Hand Turn Snapshot (Turn `215`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `416.0 x 262.0799999999999 = 109025`
- **Jokers:** `Ride the Bus, Ramen, Stuntman, Hanging Chad, Blackboard`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $14 (cap:$25) | Hands: 4 Discards: 0 HandSize: 6 | Score: 0/560,000 | BestHand: 103,534
ACTIVE BLIND: Small Blind (560,000)
JOKERS (5/5):
  [0] Ride the Bus (now:+45M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [1] Ramen (now:x1.56M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [2] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (6): [0] 9S | [1] 9C | [2] 7C | [3] 6D | [4] 3S | [5] 3C
DECK (35/51 left): S:8 H:10 C:9 D:8 | Ranks: A:2 K:2 Q:4 J:3 10:3 9:2 8:4 7:1 6:2 5:3 4:4 3:2 2:3
DECK MODS: Enh:Steel:1,Glass:1 | Special:[Steel A:1,Glass Q:1]
HAND LEVELS: Pair Lv9(130x10,p:25), Flush Lv4(80x10,p:1), High Card Lv3(25x3,p:17), Two Pair Lv2(40x3,p:3), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Pair
LAST PLAY: Pair (385 x 268.9 = 103,534)
HUD: selecting_hand | A10 | $14 | H:4 D:0 | 0/560,000 | Boss:The Hook | Jokers:Ride the Bus,Ramen,Stuntman,Hanging Chad,Blackboard
LEGAL TOOLS: play_hand(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3]}}
</tool_call>
```


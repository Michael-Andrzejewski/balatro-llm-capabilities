# Overseer-AI Compliance & High-Score Dossier: `frankenstein_2b_exp24_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `8.061930e+4` (log10: `4.906`)
- **Geometric Mean Best Hand:** `4.023364e+4` (mean log10: `4.605`)
- **Max Best Hand:** `496207` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `44.0%` (22/50) | **Mean Ante:** `7.44` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH42` | 1 | 10 | Yes | `496,207` | Yes | **PASS** | `0334dc4b83b9` |
| 2 | `BENCH32` | 1 | 10 | Yes | `256,126` | Yes | **PASS** | `2169d87e5e8f` |
| 3 | `BENCH09` | 1 | 10 | Yes | `242,797` | Yes | **PASS** | `3c428672398c` |
| 4 | `BENCH45` | 1 | 8 | Yes | `216,783` | No | **PASS** | `8a2a73452016` |
| 5 | `BENCH36` | 1 | 9 | Yes | `173,137` | Yes | **PASS** | `e5503fa4d3c8` |

## 3.1 Run Detail: Seed `BENCH42` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `496207` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `0334dc4b83b943a7ad7d1dcf3803b57691250601769f31b861b0f4ab478d531e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Odd Todd, Green Joker | - | `708` |
| 2 | The Psychic | Ramen | - | `5,264` |
| 3 | The Wheel | Card Sharp | - | `6,750` |
| 4 | The Arm | Blue Joker, Space Joker | - | `20,460` |
| 5 | The Pillar | - | Overstock | `37,989` |
| 6 | The Mark | - | - | `38,148` |
| 7 | The Head | The Duo | - | `103,483` |
| 8 | Verdant Leaf | Acrobat | Clearance Sale | `125,464` |
| 9 | The House | - | Grabber | `166,561` |
| 10 | The Water | - | Blank | `496,207` |

### Peak-Hand Turn Snapshot (Turn `238`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `212.0 x 2340.6 = 496207`
- **Jokers:** `Green Joker, Card Sharp, Ramen, The Duo, Acrobat`
- **Vouchers:** `Blank, Clearance Sale, Grabber, Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 524,103/840,000 | BestHand: 461,672
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (4): Blank (Does nothing?), Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Green Joker (now:+55M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [2] Ramen (now:x1.81M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$2]
  [3] The Duo [Holo] (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [4] Acrobat - X3 Mult on final hand of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Wheel of Fortune: none
HAND (8): [0] AS(BlueSeal) | [1] AC | [2] KD | [3] QH | [4] 8C(GoldSeal) | [5] 7C | [6] 6S | [7] 2S
DECK (37/60 left): S:9 H:7 C:12 D:9 | Ranks: A:3 K:2 Q:4 J:5 10:3 9:4 8:2 7:1 6:3 5:2 4:2 3:2 2:4
DECK MODS: Enh:Glass:3,Steel:1,Bonus:1 | Ed:Holo:1 | Seals:RedSeal:1 | Special:[Steel K:1,Holo Glass Q:1,RedSeal Bonus J:1,Glass 2:1]
HAND LEVELS: Pair Lv13(190x14,p:55), Straight Lv4(120x13,p:4), Two Pair Lv4(80x5,p:1), Three of a Kind Lv3(70x7,p:1), High Card Lv1(5x1,p:1) | MostPlayed:Pair
LAST PLAY: Pair (210 x 769.3 = 161,561)
HUD: selecting_hand | A10 | $5 | H:1 D:4 | 524,103/840,000 | Boss:The Water | Jokers:Green Joker,Card Sharp,Ramen,The Duo,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH32` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `256126` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `2169d87e5e8fc3170d18ece27d5a098db74ad727f1264d910bd2452bf637f771`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Mail-In Rebate, Even Steven, Mystic Summit | - | `1,817` |
| 2 | The Goad | Blue Joker, Onyx Agate | Grabber | `4,122` |
| 3 | The Eye | Crafty Joker | - | `5,664` |
| 4 | The Pillar | Misprint, Ramen, Sly Joker, Space Joker | - | `13,364` |
| 5 | The House, The Club | Supernova | - | `31,943` |
| 6 | The Psychic | - | Hieroglyph | `41,468` |
| 7 | The Plant | Card Sharp | - | `100,081` |
| 8 | Cerulean Bell | - | Clearance Sale | `139,976` |
| 9 | The Ox | Raised Fist | - | `214,959` |
| 10 | - | - | - | `256,126` |

### Peak-Hand Turn Snapshot (Turn `303`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `350.0 x 731.7899999999998 = 256126`
- **Jokers:** `Onyx Agate, Supernova, Ramen, Card Sharp, Raised Fist`
- **Vouchers:** `Clearance Sale, Grabber, Hieroglyph`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R32 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 305,638/840,000 | BestHand: 247,952
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Hieroglyph (-1 Ante, -1 hand each round)
JOKERS (5/5):
  [0] Onyx Agate [Foil] - Played Clubs give +7 Mult when scored [sell:$3]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Ramen [Poly] (now:x1.73M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$4]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [4] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Earth: none
HAND (8): [0] AC | [1] KS | [2] QH | [3] JS(Gold) | [4] JH | [5] JC | [6] 10C | [7] 2S
DECK (40/55 left): S:11 H:8 C:10 D:11 Wild:1 | Ranks: A:1 K:4 Q:4 J:2 10:3 9:4 8:2 7:3 6:3 5:4 4:4 3:3 2:3
DECK MODS: Enh:Mult:3,Wild:1 | Seals:PurpleSeal:1 | Special:[Wild A:1,Mult Q:1,PurpleSeal Mult 5:1,Mult K:1]
HAND LEVELS: Pair Lv19(280x20,p:46), Straight Lv7(210x22,p:4), Three of a Kind Lv5(110x11,p:0), Two Pair Lv4(80x5,p:2), Full House Lv3(90x8,p:1), Straight Flush Lv2(140x12,p:0) | MostPlayed:Pair
LAST PLAY: Pair (346 x 669.5 = 231,650)
HUD: selecting_hand | A10 | $0 | H:2 D:4 | 305,638/840,000 | Boss:The Tooth | Jokers:Onyx Agate,Supernova,Ramen,Card Sharp,Raised Fist
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH09` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `242797` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `3c428672398cfa9a739ecef6ae2263210b0ff3b064e0d4c147559261851f3f98`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Sly Joker, Certificate | - | `560` |
| 2 | The Goad | Green Joker, Swashbuckler | Telescope | `2,560` |
| 3 | The Arm | Abstract Joker | - | `4,752` |
| 4 | The Hook | - | - | `8,358` |
| 5 | The Manacle | Hologram | Observatory | `17,865` |
| 6 | The Wall | Burglar | - | `26,215` |
| 7 | The Wheel, Amber Acorn | Brainstorm, Abstract Joker, Brainstorm, Hologram, Burglar, Green Joker | - | `62,375` |
| 8 | Cerulean Bell | - | Hieroglyph | `71,708` |
| 9 | The House | - | Clearance Sale | `138,915` |
| 10 | The Flint | - | - | `242,797` |

### Peak-Hand Turn Snapshot (Turn `280`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `405.0 x 599.5 = 242797`
- **Jokers:** `Abstract Joker, Brainstorm, Green Joker, Hologram, Burglar`
- **Vouchers:** `Clearance Sale, Hieroglyph, Observatory, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R32 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 644,407/840,000 | BestHand: 216,810
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (4): Clearance Sale (All cards and packs in shop are 25% off), Hieroglyph (-1 Ante, -1 hand each round), Observatory (Planet cards in consumable area give X1.5 Mult for their specified poker hand), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$1]
  [1] Brainstorm - Copies ability of leftmost Joker [sell:$3]
  [2] Green Joker (now:+57M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [3] Hologram (now:x5.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
  [4] Burglar [Foil] - When Blind selected, gain +3 Hands and lose all discards [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Wheel of Fortune: none
HAND (8): [0] AD | [1] KD(BlueSeal) | [2] QD(BlueSeal) | [3] JS(RedSeal) | [4] JS(Bonus) | [5] 10C(Wild) | [6] 9S(GoldSeal) | [7] 2H(RedSeal)
DECK (62/80 left): S:20 H:15 C:12 D:15 | Ranks: A:4 K:4 Q:5 J:5 10:5 9:4 8:4 7:5 6:7 5:4 4:4 3:6 2:5
DECK MODS: Enh:Steel:2,Gold:1,Bonus:1,Mult:1 | Ed:Foil:1 | Seals:PurpleSeal:6,RedSeal:5,BlueSeal:4,GoldSeal:3 | Special:[PurpleSeal 6:3,RedSeal J:2,GoldSeal A:1,GoldSeal K:1]
HAND LEVELS: Pair Lv20(295x21,p:42), Two Pair Lv8(160x9,p:12), Straight Lv5(150x16,p:3), Three of a Kind Lv2(50x5,p:1), Full House Lv1(40x4,p:3), High Card Lv1(5x1,p:3), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Pair
LAST PLAY: Pair (365 x 594 = 216,810)
HUD: selecting_hand | A10 | $0 | H:3 D:0 | 644,407/840,000 | Boss:The Flint | Jokers:Abstract Joker,Brainstorm,Green Joker,Hologram,Burglar
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH45` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `216783` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `8a2a734520166fbbdb4e06534c8ceaf7379d8d3901e78e23c69305cf154af8a4`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Swashbuckler, Acrobat | - | `420` |
| 2 | The Hook | Wrathful Joker, Sly Joker | - | `1,400` |
| 3 | The Tooth | Card Sharp, Golden Joker, Jolly Joker | - | `3,744` |
| 4 | The Wall | - | Telescope | `12,243` |
| 5 | The House | Supernova, Raised Fist | - | `13,578` |
| 6 | The Fish | - | - | `43,086` |
| 7 | The Window | - | Clearance Sale | `48,600` |
| 8 | Violet Vessel, The Eye | Ice Cream, Blue Joker, Ancient Joker | - | `216,783` |
| 9 | - | - | Hieroglyph | `0` |

### Peak-Hand Turn Snapshot (Turn `251`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `Pair` -> `279.0 x 777.0 = 216783`
- **Jokers:** `Supernova, Acrobat, Card Sharp, Blue Joker, Raised Fist`
- **Vouchers:** `Clearance Sale, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 1 Discards: 2 HandSize: 8 | Score: 184,029/300,000 | BestHand: 82,110
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Acrobat [Holo] - X3 Mult on final hand of round [sell:$3]
  [2] Card Sharp [Holo] - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [4] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AC | [1] KH | [2] KC | [3] QC | [4] JS | [5] JC | [6] JD | [7] 9D
DECK (27/53 left): S:8 H:6 C:8 D:5 | Ranks: A:2 K:2 Q:1 J:1 10:2 9:2 8:3 7:2 6:1 5:3 4:3 3:2 2:3
DECK MODS: Enh:Steel:1 | Special:[Steel K:1]
HAND LEVELS: Pair Lv14(205x15,p:37), Two Pair Lv2(40x3,p:11), Straight Lv2(60x7,p:5), Full House Lv2(65x6,p:2), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Pair
LAST PLAY: Pair (289 x 276 = 79,764)
HUD: selecting_hand | A8 | $5 | H:1 D:2 | 184,029/300,000 | Boss:Violet Vessel | Jokers:Supernova,Acrobat,Card Sharp,Blue Joker,Raised Fist
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[5,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH36` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `173137` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `e5503fa4d3c8cc797b91bba4f6fa8c00eba7076434b1572261319445b500e18d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Splash | - | `316` |
| 2 | The Hook | Gros Michel, Mail-In Rebate | - | `2,146` |
| 3 | The Head | Raised Fist, Green Joker, Jolly Joker | - | `2,590` |
| 4 | The Pillar | Acrobat, Photograph, Mystic Summit, Shoot the Moon | - | `9,000` |
| 5 | The Flint | Flower Pot, Ramen, Cavendish | - | `20,160` |
| 6 | The Goad | Blue Joker | - | `35,520` |
| 7 | The Tooth | Supernova | - | `45,784` |
| 8 | Cerulean Bell | - | - | `52,380` |
| 9 | The Wall | - | Hone | `173,137` |

### Peak-Hand Turn Snapshot (Turn `230`, Ante `9`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `135.0 x 1282.5 = 173137`
- **Jokers:** `Green Joker, Acrobat, Supernova, Ramen, Cavendish`
- **Vouchers:** `Hone`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R27 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 231,800/440,000 | BestHand: 82,336
ACTIVE BLIND: The Wall (440,000): Extra large blind (4x)
VOUCHERS (1): Hone (Foil, Holographic, and Polychrome cards appear 2x more often)
JOKERS (5/5):
  [0] Green Joker (now:+48M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Acrobat - X3 Mult on final hand of round [sell:$3]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Ramen (now:x1.9M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Saturn: none
HAND (8): [0] AS | [1] AD | [2] QS | [3] 10C | [4] 10D | [5] 7C | [6] 7D | [7] 4S
DECK (36/53 left): S:8 H:11 C:7 D:10 | Ranks: A:2 K:4 Q:2 J:2 10:2 9:3 8:4 7:2 6:4 5:4 4:2 3:4 2:1
DECK MODS: Enh:Glass:1,Steel:1 | Special:[Glass 10:1,Steel 9:1]
HAND LEVELS: Pair Lv8(115x9,p:50), Two Pair Lv6(120x7,p:4), Straight Lv3(90x10,p:8), Three of a Kind Lv3(70x7,p:3), Full House Lv3(90x8,p:0), Five of a Kind Lv2(155x15,p:0), Flush Lv2(50x6,p:0), Flush Five Lv2(210x19,p:0) | MostPlayed:Pair
LAST PLAY: Pair (135 x 609.9 = 82,336)
HUD: selecting_hand | A9 | $19 | H:1 D:4 | 231,800/440,000 | Boss:The Wall | Jokers:Green Joker,Acrobat,Supernova,Ramen,Cavendish
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,6]}}
</tool_call>
```


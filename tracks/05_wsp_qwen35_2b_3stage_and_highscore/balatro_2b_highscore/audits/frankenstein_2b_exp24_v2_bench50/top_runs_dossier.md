# Overseer-AI Compliance & High-Score Dossier: `frankenstein_2b_exp24_v2_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.146847e+5` (log10: `5.060`)
- **Geometric Mean Best Hand:** `6.379156e+4` (mean log10: `4.805`)
- **Max Best Hand:** `651592` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `58.0%` (29/50) | **Mean Ante:** `8.40` | **Max Ante:** `11`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH41` | 1 | 11 | Yes | `651,592` | Yes | **PASS** | `0a14701bb255` |
| 2 | `BENCH42` | 1 | 10 | Yes | `524,206` | Yes | **PASS** | `2e0398b1292f` |
| 3 | `BENCH34` | 1 | 10 | Yes | `512,904` | Yes | **PASS** | `89e40d0cf13c` |
| 4 | `BENCH19` | 1 | 10 | Yes | `358,848` | Yes | **PASS** | `fa9c77bc073f` |
| 5 | `BENCH28` | 1 | 10 | Yes | `347,130` | Yes | **PASS** | `ef06d29b30b0` |

## 3.1 Run Detail: Seed `BENCH41` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `651592` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `0a14701bb2552e584823ca4f774ab4b82eea82b41356e3203c2083136d910956`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Card Sharp, Gluttonous Joker, Business Card | - | `1,104` |
| 2 | The Goad | Jolly Joker | - | `1,600` |
| 3 | The Flint | Red Card, Swashbuckler | - | `2,800` |
| 4 | The Manacle | Supernova, Bull, Constellation | - | `7,020` |
| 5 | The Club | Odd Todd, Blue Joker | - | `26,006` |
| 6 | The Psychic | Space Joker | - | `28,350` |
| 7 | The Head, Violet Vessel | Misprint | - | `120,489` |
| 8 | Verdant Leaf | Swashbuckler, Banner, Ramen | Hieroglyph | `154,008` |
| 9 | The Water | - | Grabber | `318,500` |
| 10 | The Hook | - | Clearance Sale | `651,592` |
| 11 | - | - | Overstock | `585,835` |

### Peak-Hand Turn Snapshot (Turn `340`, Ante `10`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Pair` -> `388.0 x 1679.361000000001 = 651592`
- **Jokers:** `Supernova, Card Sharp, Constellation, Banner, Ramen`
- **Vouchers:** `Clearance Sale, Grabber, Hieroglyph`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R33 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 667,345/1,120,000 | BestHand: 529,872
ACTIVE BLIND: The Hook (1,120,000): Discards 2 random cards per hand played
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Hieroglyph (-1 Ante, -1 hand each round)
JOKERS (5/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [2] Constellation (now:x2.9M) - Gains X0.1 Mult every time a Planet card is used [sell:$2]
  [3] Banner - +30 Chips for each remaining discard [sell:$2]
  [4] Ramen (now:x1.96M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] KC | [1] KD(Steel) | [2] QS | [3] 9S | [4] 9S | [5] 7S(Steel) | [6] 5D | [7] 4D
DECK (36/54 left): S:8 H:14 C:7 D:5 Wild:1 Stone:2 | Ranks: A:4 K:1 Q:4 J:1 10:4 9:2 8:3 7:3 6:4 5:2 4:2 3:2 2:2
DECK MODS: Enh:Stone:2,Gold:1,Wild:1 | Ed:Holo:1 | Seals:RedSeal:1 | Special:[Gold 2:1,Wild Q:1,RedSeal Holo Stone Stone:1,Stone Stone:1]
HAND LEVELS: Pair Lv17(250x18,p:58), Straight Lv8(240x25,p:5), Two Pair Lv6(120x7,p:11), Three of a Kind Lv4(90x9,p:1), Straight Flush Lv3(180x16,p:0), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (390 x 1,296.0 = 505,421)
HUD: selecting_hand | A10 | $5 | H:2 D:4 | 667,345/1,120,000 | Boss:The Hook | Jokers:Supernova,Card Sharp,Constellation,Banner,Ramen
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH42` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `524206` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `2e0398b1292f8a2cc1a2d06ed363caa47004940a4f296546f240902e8f78207e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Odd Todd, Green Joker | - | `480` |
| 2 | The Psychic | Ramen | - | `5,264` |
| 3 | The Wheel | Card Sharp | - | `6,750` |
| 4 | The Arm | Blue Joker, Space Joker | - | `20,460` |
| 5 | The Pillar | - | Overstock | `39,123` |
| 6 | The Mark | - | - | `39,270` |
| 7 | The Head | The Duo | - | `105,890` |
| 8 | Verdant Leaf | Acrobat | Clearance Sale | `128,191` |
| 9 | The House | - | Grabber | `162,295` |
| 10 | The Water | - | Blank | `524,206` |

### Peak-Hand Turn Snapshot (Turn `242`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `227.0 x 2309.2799999999997 = 524206`
- **Jokers:** `Green Joker, Card Sharp, Ramen, The Duo, Acrobat`
- **Vouchers:** `Blank, Clearance Sale, Grabber, Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 554,883/840,000 | BestHand: 407,066
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (4): Blank (Does nothing?), Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Green Joker (now:+55M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [2] Ramen (now:x1.76M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$2]
  [3] The Duo [Holo] (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [4] Acrobat - X3 Mult on final hand of round [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Mercury:
  [0] Jupiter - Level up Flush (+15 Chips, +2 Mult) (targets:0) [sell:$1]
HAND (8): [0] AS(BlueSeal) | [1] AC | [2] KD | [3] QH | [4] 8C(GoldSeal) | [5] 7C | [6] 6S | [7] 2S
DECK (37/60 left): S:9 H:7 C:12 D:9 | Ranks: A:3 K:2 Q:4 J:5 10:3 9:4 8:2 7:1 6:3 5:2 4:2 3:2 2:4
DECK MODS: Enh:Glass:3,Steel:1,Bonus:1 | Ed:Holo:1 | Seals:RedSeal:1 | Special:[Steel K:1,Holo Glass Q:1,RedSeal Bonus J:1,Glass 2:1]
HAND LEVELS: Pair Lv14(205x15,p:55), Straight Lv4(120x13,p:4), Two Pair Lv4(80x5,p:1), Three of a Kind Lv3(70x7,p:1), High Card Lv1(5x1,p:2) | MostPlayed:Pair
LAST PLAY: Pair (225 x 759.2 = 170,819)
HUD: selecting_hand | A10 | $4 | H:1 D:4 | 554,883/840,000 | Boss:The Water | Jokers:Green Joker,Card Sharp,Ramen,The Duo,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH34` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `512904` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `89e40d0cf13ca17b4f01db29796df2b46aba69cb5de3edd6d2624ec1bd1c6605`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Blue Joker, Business Card | - | `604` |
| 2 | The Club, The Mouth | Supernova, Constellation | - | `2,574` |
| 3 | The Wall | Matador, Misprint, Raised Fist | Hieroglyph | `9,907` |
| 4 | The Window | Jolly Joker, Space Joker | - | `13,011` |
| 5 | The Arm | The Duo, Shoot the Moon | Overstock | `32,303` |
| 6 | The Pillar, The Ox | Mr. Bones, Card Sharp | Telescope | `82,800` |
| 7 | The Plant | - | Petroglyph | `103,276` |
| 8 | Amber Acorn | Mr. Bones, Supernova, Card Sharp, Constellation, The Duo | - | `143,100` |
| 9 | The Flint | - | Clearance Sale | `190,125` |
| 10 | The Goad | Swashbuckler, Abstract Joker | Planet Merchant | `512,904` |

### Peak-Hand Turn Snapshot (Turn `287`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `280.0 x 1831.800000000001 = 512904`
- **Jokers:** `Supernova, Card Sharp, Constellation, The Duo, Swashbuckler, Abstract Joker`
- **Vouchers:** `Clearance Sale, Hieroglyph, Overstock, Petroglyph, Planet Merchant, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R35 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 1 Discards: 3 HandSize: 7 | Score: 510,465/840,000 | BestHand: 382,320
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (6): Clearance Sale (All cards and packs in shop are 25% off), Hieroglyph (-1 Ante, -1 hand each round), Overstock (+1 card slot available in shop), Petroglyph (-1 Ante, -1 discard each round), Planet Merchant (Planet cards appear 2x more frequently in shop), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (6/6):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [2] Constellation (now:x3.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$2]
  [3] The Duo [Neg] (now:x2M) - X2 Mult if played hand contains a Pair [sell:$5]
  [4] Swashbuckler (now:+12M) - Adds sell value of all other owned Jokers to Mult [sell:$1]
  [5] Abstract Joker - +3 Mult for each Joker card [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: Mercury:
  [0] Jupiter - Level up Flush (+15 Chips, +2 Mult) (targets:0) [sell:$1]
HAND (7): [0] KH(Holo,RedSeal) | [1] KD | [2] 9C | [3] 8S | [4] 5H | [5] 4H | [6] 2H
DECK (43/55 left): S:11 H:8 C:13 D:10 Stone:1 | Ranks: A:4 K:3 Q:5 J:4 10:2 9:3 8:3 7:2 6:5 5:2 4:2 3:4 2:3
DECK MODS: Enh:Stone:1,Glass:1,Steel:1 | Seals:BlueSeal:1 | Special:[BlueSeal Q:1,Stone Stone:1,Glass K:1,Steel 8:1]
HAND LEVELS: Pair Lv17(250x18,p:52), Straight Lv8(240x25,p:4), Three of a Kind Lv4(90x9,p:0), Two Pair Lv3(60x4,p:1), Straight Flush Lv2(140x12,p:0), Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (270 x 1,416.0 = 382,320)
HUD: selecting_hand | A10 | $7 | H:1 D:3 | 510,465/840,000 | Boss:The Goad | Jokers:Supernova,Card Sharp,Constellation,The Duo,Swashbuckler,Abstract Joker
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH19` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `358848` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `fa9c77bc073f4b42b11a1f5c1f5a7bff14c01725e5a41607e386824297a3fa22`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Wrathful Joker | - | `553` |
| 2 | The Fish | Gluttonous Joker, Banner, Walkie Talkie | - | `2,114` |
| 3 | The Flint | Supernova, Sly Joker | Telescope | `2,795` |
| 4 | The Head | Popcorn | - | `8,050` |
| 5 | The Water | Green Joker, Acrobat | Grabber | `12,672` |
| 6 | The Club | Abstract Joker | - | `17,739` |
| 7 | The Hook | Joker Stencil, The Duo, Seeing Double | Nacho Tong | `57,120` |
| 8 | Crimson Heart | - | - | `96,832` |
| 9 | The Tooth | Golden Joker | - | `128,238` |
| 10 | - | - | Overstock | `358,848` |

### Peak-Hand Turn Snapshot (Turn `252`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `267.0 x 1344.0 = 358848`
- **Jokers:** `Green Joker, Supernova, Acrobat, The Duo, Seeing Double, Golden Joker`
- **Vouchers:** `Grabber, Nacho Tong, Overstock, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 1 Discards: 4 HandSize: 7 | Score: 466,383/560,000 | BestHand: 128,238
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (4): Grabber (Permanently gain +1 hand per round), Nacho Tong (Permanently gain an additional +1 hand per round), Overstock (+1 card slot available in shop), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (6/6):
  [0] Green Joker [Foil] (now:+41M) - +1 Mult per hand played, -1 Mult per discard [sell:$3]
  [1] Supernova [Neg] - Adds times poker hand was played this run to Mult [sell:$5]
  [2] Acrobat - X3 Mult on final hand of round [sell:$3]
  [3] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [4] Seeing Double - X2 Mult if hand has a scoring Club and a scoring card of another suit [sell:$3]
  [5] Golden Joker [Foil] - Earn $4 at end of round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: The Lovers: none
HAND (7): [0] AH(Steel) | [1] AC | [2] KH(Wild) | [3] 9H | [4] 6C | [5] 4S(Mult) | [6] 2D
DECK (32/58 left): S:9 H:9 C:6 D:8 | Ranks: A:2 K:1 Q:3 J:2 10:2 9:2 8:3 7:3 6:3 5:3 4:5 3:2 2:1
DECK MODS: Enh:Glass:2,Steel:1 | Seals:PurpleSeal:1,RedSeal:1 | Special:[PurpleSeal Steel 4:1,Glass 4:1,Glass 7:1,RedSeal Q:1]
HAND LEVELS: Pair Lv10(145x11,p:58), Two Pair Lv3(60x4,p:0), Straight Lv2(60x7,p:7), High Card Lv1(5x1,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (265 x 231 = 61,215)
HUD: selecting_hand | A10 | $4 | H:1 D:4 | 466,383/560,000 | Boss:The Serpent | Jokers:Green Joker,Supernova,Acrobat,The Duo,Seeing Double,Golden Joker
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,4,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH28` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `347130` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `ef06d29b30b0543fcd5ad47ab2738e1d4d61f8f5c77dfa49f8c69944f7815682`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Lusty Joker, Sly Joker, Rocket | - | `1,053` |
| 2 | The Needle | Castle, 8 Ball | - | `920` |
| 3 | The Head | Supernova, Banner, Blackboard | - | `4,944` |
| 4 | The Fish | Ice Cream | Telescope | `4,824` |
| 5 | The Club | Flash Card, Abstract Joker, Square Joker | - | `9,880` |
| 6 | The Psychic | - | - | `16,300` |
| 7 | The Goad | Card Sharp | - | `63,180` |
| 8 | Amber Acorn | Card Sharp, Banner, Square Joker, Supernova, Abstract Joker | Overstock | `76,230` |
| 9 | The Window | Ramen, Photograph | Overstock Plus | `233,280` |
| 10 | The Arm | - | - | `347,130` |

### Peak-Hand Turn Snapshot (Turn `284`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `435.0 x 798.0 = 347130`
- **Jokers:** `Banner, Supernova, Card Sharp, Abstract Joker, Ramen, Photograph`
- **Vouchers:** `Overstock, Overstock Plus, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 1 Discards: 4 HandSize: 7 | Score: 659,476/840,000 | BestHand: 328,860
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (3): Overstock (+1 card slot available in shop), Overstock Plus (+1 card slot available in shop (4 total)), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (6/6):
  [0] Banner - +30 Chips for each remaining discard [sell:$2]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Card Sharp [Neg] - X3 Mult if played poker hand was already played this round [sell:$5]
  [3] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [4] Ramen (now:x2M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [5] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Saturn:
  [0] Jupiter - Level up Flush (+15 Chips, +2 Mult) (targets:0) [sell:$1]
HAND (7): [0] AH | [1] KS | [2] KH(Steel,Holo) | [3] QS | [4] QH | [5] QC(Mult) | [6] 6H
DECK (45/59 left): S:12 H:8 C:11 D:14 | Ranks: A:3 K:6 Q:2 J:3 10:4 9:4 8:2 7:4 6:3 5:2 4:4 3:4 2:4
DECK MODS: Enh:Steel:2,Lucky:1 | Ed:Holo:1,Foil:1 | Seals:PurpleSeal:1,BlueSeal:1 | Special:[Steel K:2,PurpleSeal Holo K:1,Lucky J:1,BlueSeal Foil 10:1]
HAND LEVELS: Pair Lv20(295x21,p:57), Straight Lv3(90x10,p:5), Two Pair Lv2(40x3,p:3), Full House Lv2(65x6,p:2), Flush Lv1(35x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (435 x 756 = 328,860)
HUD: selecting_hand | A10 | $0 | H:1 D:4 | 659,476/840,000 | Boss:The Arm | Jokers:Banner,Supernova,Card Sharp,Abstract Joker,Ramen,Photograph
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5]}}
</tool_call>
```


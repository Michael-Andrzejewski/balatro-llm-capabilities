# Overseer-AI Compliance & High-Score Dossier: `ambition_exp20_pv_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.403355e+4` (log10: `4.644`)
- **Geometric Mean Best Hand:** `7.134567e+3` (mean log10: `3.853`)
- **Max Best Hand:** `201734` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `45.0%` (9/20) | **Mean Ante:** `6.75` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `90.0%` | **Replay Verified:** `90.0%` | **Total Flags:** `2`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70012` | 1 | 10 | Yes | `201,734` | Yes | **PASS** | `e3ff8eccb137` |
| 2 | `BHS70001` | 1 | 9 | Yes | `183,582` | Yes | **PASS** | `c179b2653511` |
| 3 | `BHS70003` | 1 | 10 | Yes | `127,008` | Yes | **PASS** | `7ea31195c6b8` |
| 4 | `BHS70008` | 1 | 10 | Yes | `78,588` | Yes | **PASS** | `10b9ee082abb` |
| 5 | `BHS70005` | 1 | 9 | Yes | `67,061` | Yes | **PASS** | `b97cb3af8b5e` |

## 3.1 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `201734` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `e3ff8eccb13753db9021d08a69d522410dc1c28442e5e780d8011c050b1a4258`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Ice Cream, Sly Joker, Hanging Chad, Jolly Joker, Jolly Joker, Abstract Joker | - | `6,075` |
| 2 | The Arm, The Fish | Photograph, Walkie Talkie, Ice Cream, Supernova, To Do List, Gros Michel, Scholar, To Do List, Ice Cream | - | `6,864` |
| 3 | The House | Mail-In Rebate, Popcorn, Ramen, Walkie Talkie, Gros Michel, Constellation, Blue Joker | Hieroglyph | `8,350` |
| 4 | The Wall | Obelisk, Scary Face | Wasteful | `20,047` |
| 5 | The Hook | Banner | - | `24,611` |
| 6 | The Serpent | - | - | `40,799` |
| 7 | The Tooth, Crimson Heart | Green Joker, Sock and Buskin, Misprint | Overstock | `51,415` |
| 8 | Verdant Leaf | Sly Joker | Petroglyph, Grabber | `57,035` |
| 9 | The Psychic | Card Sharp | Seed Money | `182,130` |
| 10 | - | - | Blank | `201,734` |

### Peak-Hand Turn Snapshot (Turn `338`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `563.0 x 358.32 = 201734`
- **Jokers:** `Supernova, Blue Joker, Ramen, Banner, Card Sharp`
- **Vouchers:** `Blank, Grabber, Hieroglyph, Overstock, Petroglyph, Seed Money, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R34 | PHASE: selecting_hand
Money: $20 (cap:$50) | Hands: 3 Discards: 4 HandSize: 8 | Score: 56,292/560,000 | BestHand: 182,130
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (7): Blank (Does nothing?), Grabber (Permanently gain +1 hand per round), Hieroglyph (-1 Ante, -1 hand each round), Overstock (+1 card slot available in shop), Petroglyph (-1 Ante, -1 discard each round), Seed Money (Raise interest cap in each round to $10 ($50 bank)), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Blue Joker [Foil] - +2 Chips for each remaining card in deck [sell:$3]
  [2] Ramen (now:x1.92M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [3] Banner [Holo] - +30 Chips for each remaining discard [sell:$4]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Venus:
  [0] Pluto - Level up High Card (+10 Chips, +1 Mult) (targets:0) [sell:$1]
HAND (8): [0] QC | [1] JS | [2] JH(Bonus) | [3] JD | [4] 8D | [5] 6H(Glass) | [6] 4C | [7] Stone
DECK (44/55 left): S:14 H:9 C:8 D:13 | Ranks: A:3 K:4 Q:5 J:3 10:3 9:4 8:3 7:3 6:4 5:2 4:3 3:3 2:4
DECK MODS: Enh:Glass:4,Steel:2,Lucky:2,Gold:2,Bonus:2,Mult:1 | Ed:Foil:1 | Seals:BlueSeal:3,PurpleSeal:1 | Special:[Glass A:2,Steel Q:2,Lucky 4:2,BlueSeal 10:1]
HAND LEVELS: Pair Lv14(205x15,p:41), Two Pair Lv9(180x10,p:0), Straight Lv4(120x13,p:3), Three of a Kind Lv3(70x7,p:0), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:4) | MostPlayed:Pair
LAST PLAY: Pair (479 x 117.5 = 56,292)
HUD: selecting_hand | A10 | $20 | H:3 D:4 | 56,292/560,000 | Boss:The Manacle | Jokers:Supernova,Blue Joker,Ramen,Banner,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,5,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `183582` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `c179b2653511fd7a7323ba27326f92051a8e10fa5eb73ea28ff29cd57bc4f1e2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `1,088` |
| 2 | The Pillar | Space Joker, Supernova | - | `2,380` |
| 3 | The Hook | Superposition | Hone | `4,256` |
| 4 | The Wheel | Green Joker, Faceless Joker, Mail-In Rebate | Reroll Surplus | `9,696` |
| 5 | The Arm | Card Sharp, Burglar, Constellation | Overstock | `61,650` |
| 6 | The House | Ramen | - | `55,770` |
| 7 | The Psychic | - | Seed Money | `98,666` |
| 8 | Crimson Heart | - | Grabber | `114,794` |
| 9 | The Eye | - | Glow Up | `183,582` |

### Peak-Hand Turn Snapshot (Turn `251`, Ante `9`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `288.0 x 637.44 = 183582`
- **Jokers:** `Supernova, Spare Trousers, Card Sharp, Constellation, Ramen`
- **Vouchers:** `Grabber, Hone, Overstock, Reroll Surplus, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R26 | PHASE: selecting_hand
Money: $35 (cap:$50) | Hands: 4 Discards: 4 HandSize: 7 | Score: 52,480/165,000 | BestHand: 123,660
ACTIVE BLIND: Big Blind (165,000)
VOUCHERS (5): Grabber (Permanently gain +1 hand per round), Hone (Foil, Holographic, and Polychrome cards appear 2x more often), Overstock (+1 card slot available in shop), Reroll Surplus (Rerolls cost $2 less), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Spare Trousers [Foil] (now:+54M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Constellation [Foil] (now:x1.6M) - Gains X0.1 Mult every time a Planet card is used [sell:$4]
  [4] Ramen (now:x1.6M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (7): [0] AH(Steel) | [1] QS | [2] 7C | [3] 4H | [4] 4C | [5] 2C | [6] Stone(GoldSeal)
DECK (45/57 left): S:11 H:13 C:9 D:12 | Ranks: A:2 K:2 Q:3 J:2 10:3 9:4 8:11 7:3 6:5 5:4 4:2 3:4
DECK MODS: Enh:Steel:3,Bonus:1,Gold:1,Glass:1 | Seals:GoldSeal:2 | Special:[Bonus K:1,Gold 6:1,Steel K:1,GoldSeal 9:1]
HAND LEVELS: Two Pair Lv9(180x10,p:25), Pair Lv9(130x10,p:13), Straight Lv2(60x7,p:0), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:3), Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (250 x 209.9 = 52,480)
HUD: selecting_hand | A9 | $35 | H:4 D:4 | 52,480/165,000 | Boss:The Eye | Jokers:Supernova,Spare Trousers,Card Sharp,Constellation,Ramen
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `127008` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `7ea31195c6b882b39d40dbf8a251efab7a00c35aa651b4b3ec3cacb17d1d4718`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | To the Moon, Greedy Joker | - | `480` |
| 2 | The House | Mystic Summit, Sly Joker, Runner | - | `4,740` |
| 3 | The Needle | Green Joker, Hanging Chad, Wrathful Joker, Card Sharp | - | `5,640` |
| 4 | The Pillar | - | - | `6,816` |
| 5 | The Wheel | Supernova | - | `17,820` |
| 6 | The Goad | Blue Joker | - | `36,423` |
| 7 | The Window | Burglar | Telescope | `40,725` |
| 8 | Violet Vessel | - | - | `61,425` |
| 9 | The Serpent | - | - | `96,996` |
| 10 | - | - | - | `127,008` |

### Peak-Hand Turn Snapshot (Turn `285`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `294.0 x 432.0 = 127008`
- **Jokers:** `Green Joker, Supernova, Blue Joker, Burglar, Card Sharp`
- **Vouchers:** `Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R29 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 6 Discards: 0 HandSize: 8 | Score: 41,180/840,000 | BestHand: 113,442
ACTIVE BLIND: Big Blind (840,000)
VOUCHERS (1): Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Green Joker (now:+65M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [3] Burglar - When Blind selected, gain +3 Hands and lose all discards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] KH | [1] KD | [2] JC | [3] 9D | [4] 8D | [5] 4C | [6] 3H | [7] 2H
DECK (42/55 left): S:12 H:9 C:12 D:9 Wild:1 | Ranks: A:4 K:1 Q:4 J:3 10:5 9:2 8:3 7:4 6:4 5:4 4:4 3:1 2:3
DECK MODS: Enh:Wild:1 | Seals:RedSeal:1,BlueSeal:1 | Special:[Wild 10:1,RedSeal 8:1,BlueSeal 4:1]
HAND LEVELS: Pair Lv13(190x14,p:63), Straight Lv6(180x19,p:2), Two Pair Lv3(60x4,p:6), Straight Flush Lv3(180x16,p:0), Three of a Kind Lv3(70x7,p:0), High Card Lv1(5x1,p:4), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (290 x 142 = 41,180)
HUD: selecting_hand | A10 | $4 | H:6 D:0 | 41,180/840,000 | Boss:The Hook | Jokers:Green Joker,Supernova,Blue Joker,Burglar,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `78588` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `10b9ee082abbf56ffc6a918a2721aa2e439661ea4174487dd9255202d38a4fd9`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Chaos the Clown, Abstract Joker, Mail-In Rebate, Splash | - | `1,027` |
| 2 | The House | Zany Joker, Hologram | - | `2,054` |
| 3 | The Tooth | Mystic Summit | - | `6,136` |
| 4 | The Water | Gros Michel, Raised Fist | - | `7,296` |
| 5 | The Pillar | Blue Joker, Bull, Photograph | Wasteful | `11,400` |
| 6 | The Fish | Odd Todd, Misprint, Cavendish | - | `34,056` |
| 7 | The Serpent | - | Grabber | `44,220` |
| 8 | Cerulean Bell | Green Joker | - | `43,248` |
| 9 | The Mouth | Banner | - | `78,588` |
| 10 | - | - | - | `74,592` |

### Peak-Hand Turn Snapshot (Turn `263`, Ante `9`)
- **Blind:** `The Mouth` (`bl_mouth`) | **Score Breakdown:** `Pair` -> `444.0 x 177.0 = 78588`
- **Jokers:** `Abstract Joker, Green Joker, Blue Joker, Cavendish, Banner`
- **Vouchers:** `Grabber, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R27 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 5 HandSize: 8 | Score: 58,872/220,000 | BestHand: 58,872
ACTIVE BLIND: The Mouth (220,000): Play only 1 hand type this round | Mouth locked:Pair
VOUCHERS (2): Grabber (Permanently gain +1 hand per round), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [1] Green Joker (now:+15M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [4] Banner - +30 Chips for each remaining discard [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Temperance:
  [0] Jupiter - Level up Flush (+15 Chips, +2 Mult) (targets:0) [sell:$1]
HAND (8): [0] AC | [1] AD(Glass) | [2] KC | [3] JC | [4] 5S | [5] 3D | [6] 2H | [7] 2D
DECK (41/53 left): S:10 H:12 C:9 D:10 | Ranks: A:3 K:3 Q:4 J:3 10:4 9:3 8:2 7:4 6:4 5:3 4:4 3:2 2:2
HAND LEVELS: Pair Lv13(190x14,p:28), Two Pair Lv9(180x10,p:24), Straight Lv2(60x7,p:2), Three of a Kind Lv2(50x5,p:0), Full House Lv1(40x4,p:2), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Two Pair
LAST PLAY: Pair (446 x 132 = 58,872)
HUD: selecting_hand | A9 | $2 | H:4 D:5 | 58,872/220,000 | Boss:The Mouth | Jokers:Abstract Joker,Green Joker,Blue Joker,Cavendish,Banner
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70005` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `67061` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `b97cb3af8b5edc3955929aba9c56afff211a90de01604483b0327bc748c61f97`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Greedy Joker, Sly Joker | - | `660` |
| 2 | The Wall | Square Joker | - | `1,512` |
| 3 | The Water | Stuntman, Banner, Ramen, Jolly Joker | Overstock | `7,056` |
| 4 | The Mouth | Constellation, Gros Michel | - | `25,088` |
| 5 | The Wheel | Matador, Card Sharp | - | `38,548` |
| 6 | The Mark | - | - | `48,843` |
| 7 | The Ox | - | - | `67,061` |
| 8 | Violet Vessel | Mr. Bones | - | `58,166` |
| 9 | - | - | - | `9,472` |

### Peak-Hand Turn Snapshot (Turn `183`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `415.0 x 161.59499999999997 = 67061`
- **Jokers:** `Matador, Banner, Stuntman, Ramen, Card Sharp`
- **Vouchers:** `Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 3 Discards: 2 HandSize: 5 | Score: 11,069/52,500 | BestHand: 48,843
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Matador [Poly] - Earn $8 if played hand triggers Boss Blind ability [sell:$6]
  [1] Banner - +30 Chips for each remaining discard [sell:$2]
  [2] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [3] Ramen (now:x1.71M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Card Sharp [Poly] - X3 Mult if played poker hand was already played this round [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Uranus:
  [0] Pluto - Level up High Card (+10 Chips, +1 Mult) (targets:0) [sell:$1]
HAND (5): [0] KH(Glass) | [1] KC | [2] QS | [3] 10S | [4] 8H
DECK (43/55 left): S:7 H:11 C:11 D:14 | Ranks: A:4 K:3 Q:7 J:3 10:2 9:4 8:1 7:2 6:4 5:3 4:5 3:3 2:2
DECK MODS: Enh:Steel:1 | Ed:Foil:1 | Special:[Foil 4:1,Steel 6:1]
HAND LEVELS: Pair Lv6(85x7,p:19), Two Pair Lv5(100x6,p:4), Straight Lv3(90x10,p:1), Three of a Kind Lv2(50x5,p:1), Four of a Kind Lv2(90x10,p:0), Straight Flush Lv2(140x12,p:0), Full House Lv1(40x4,p:4), High Card Lv1(5x1,p:2) | MostPlayed:Pair
LAST PLAY: Pair (411 x 26.9 = 11,069)
HUD: selecting_hand | A7 | $25 | H:3 D:2 | 11,069/52,500 | Boss:The Ox | Jokers:Matador,Banner,Stuntman,Ramen,Card Sharp
LEGAL TOOLS: play_hand(cards 0..4), discard(cards 0..4), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


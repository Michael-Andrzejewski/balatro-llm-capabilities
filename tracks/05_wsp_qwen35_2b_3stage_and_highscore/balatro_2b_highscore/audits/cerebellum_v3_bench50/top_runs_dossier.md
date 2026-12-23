# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v3_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.930904e+4` (log10: `4.773`)
- **Geometric Mean Best Hand:** `1.135760e+4` (mean log10: `4.055`)
- **Max Best Hand:** `1609920` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `18.0%` (9/50) | **Mean Ante:** `5.12` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH09` | 1 | 10 | Yes | `1,609,920` | Yes | **PASS** | `e892c0b581fb` |
| 2 | `BENCH42` | 1 | 10 | Yes | `296,582` | Yes | **PASS** | `d361e674fa94` |
| 3 | `BENCH16` | 1 | 8 | Yes | `157,140` | Yes | **PASS** | `e7eb0868a2fd` |
| 4 | `BENCH10` | 1 | 9 | Yes | `132,652` | Yes | **PASS** | `e7852eeff854` |
| 5 | `BENCH38` | 1 | 8 | No | `83,072` | Yes | **PASS** | `4bf7dfe13a73` |

## 3.1 Run Detail: Seed `BENCH09` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1609920` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `e892c0b581fb95e85c966e947f97776d4856b5866595374e7d9853939f13d24b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Arrowhead | - | `560` |
| 2 | The Goad | Photograph, Green Joker, Business Card, Half Joker | - | `2,576` |
| 3 | The Arm | Abstract Joker | - | `4,050` |
| 4 | The Hook | - | - | `6,000` |
| 5 | The Manacle | Hanging Chad | - | `8,455` |
| 6 | The Wall | Baron | - | `46,150` |
| 7 | The Wheel | Brainstorm | - | `49,140` |
| 8 | Amber Acorn | Photograph, Brainstorm, Hanging Chad, Baron, Arrowhead | - | `301,320` |
| 9 | The Fish | DNA, Pareidolia | Clearance Sale | `550,800` |
| 10 | The Mark | - | Telescope | `1,609,920` |

### Peak-Hand Turn Snapshot (Turn `281`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `215.0 x 7488.0 = 1609920`
- **Jokers:** `Photograph, DNA, Hanging Chad, Pareidolia, Brainstorm`
- **Vouchers:** `Clearance Sale, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 239,592/560,000 | BestHand: 550,800
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [1] DNA - If first hand of round is 1 card, add permanent copy to deck and draw it [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [3] Pareidolia - All cards are considered face cards [sell:$2]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KH(Steel) | [1] KC(Steel) | [2] KC | [3] JC(BlueSeal) | [4] JC(BlueSeal) | [5] 10S(Gold) | [6] 8C(RedSeal) | [7] 8D
DECK (32/53 left): S:9 H:10 C:4 D:9 | Ranks: A:2 K:2 J:3 10:3 9:2 8:2 7:4 6:4 5:2 4:2 3:2 2:4
DECK MODS: Seals:BlueSeal:1 | Special:[BlueSeal K:1]
HAND LEVELS: Pair Lv12(175x13,p:26), High Card Lv7(65x7,p:10), Two Pair Lv4(80x5,p:9), Flush Lv4(80x10,p:3), Straight Lv1(30x4,p:5), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (187 x 1,248 = 233,376)
HUD: selecting_hand | A10 | $19 | H:2 D:0 | 239,592/560,000 | Boss:The Mark | Jokers:Photograph,DNA,Hanging Chad,Pareidolia,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH42` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `296582` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `d361e674fa9408b212f5530c76a41847eb46327cf8062de2c15c35acfb5a3134`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Reserved Parking, Hologram, Green Joker | - | `410` |
| 2 | The Psychic | Ramen | - | `1,234` |
| 3 | The Wheel | Joker, Card Sharp | - | `3,609` |
| 4 | The Arm | - | - | `8,987` |
| 5 | The Pillar | - | - | `16,943` |
| 6 | The Mark | - | - | `44,127` |
| 7 | The Head | Mail-In Rebate | - | `65,592` |
| 8 | Verdant Leaf | Acrobat | Clearance Sale | `91,364` |
| 9 | The House | Blueprint | Grabber | `204,663` |
| 10 | - | Dusk | - | `296,582` |

### Peak-Hand Turn Snapshot (Turn `295`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `105.0 x 2824.59375 = 296582`
- **Jokers:** `Green Joker, Card Sharp, Acrobat, Blueprint, Hologram`
- **Vouchers:** `Clearance Sale, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 331,988/560,000 | BestHand: 204,663
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Green Joker (now:+24M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [2] Acrobat - X3 Mult on final hand of round [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$3]
  [4] Hologram (now:x2.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: The Devil:
  [0] The Wheel of Fortune - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker (targets:0) [sell:$1]
HAND (8): [0] AD(Mult) | [1] KS(Steel) | [2] KH(Mult) | [3] KD | [4] JS | [5] 9D | [6] 7C | [7] 6C
DECK (15/59 left): S:6 H:5 C:3 D:1 | Ranks: A:1 Q:3 J:1 10:1 9:2 8:1 5:1 4:2 3:1 2:2
DECK MODS: Enh:Glass:3,Gold:1 | Ed:Holo:2 | Special:[Holo Glass Q:2,Gold A:1,Glass 4:1]
HAND LEVELS: Pair Lv6(85x7,p:54), Flush Lv3(65x8,p:6), Two Pair Lv3(60x4,p:4), High Card Lv2(15x2,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:3), Straight Lv1(30x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (205 x 782.7 = 160,457)
HUD: selecting_hand | A10 | $20 | H:1 D:0 | 331,988/560,000 | Boss:The Water | Jokers:Green Joker,Card Sharp,Acrobat,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH16` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `157140` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `e7eb0868a2fd8e086e0ea0c36afac0e349aed76626c8542390ab5820f8b84af2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Smiley Face, Gros Michel | - | `408` |
| 2 | The Water | Abstract Joker, Cavendish, Hologram, To the Moon | - | `2,652` |
| 3 | The Mouth | Blueprint | - | `7,425` |
| 4 | The Flint | Hanging Chad | - | `14,553` |
| 5 | The Plant | - | Seed Money | `66,528` |
| 6 | The Hook | - | - | `127,575` |
| 7 | The House | - | Director's Cut | `157,140` |
| 8 | Amber Acorn | Mail-In Rebate | Blank | `27,843` |

### Peak-Hand Turn Snapshot (Turn `176`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Straight` -> `97.0 x 1620.0 = 157140`
- **Jokers:** `Smiley Face, Hanging Chad, Blueprint, Cavendish, Hologram`
- **Vouchers:** `Director's Cut, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $33 (cap:$50) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/52,500 | BestHand: 127,575
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Blueprint - Copies ability of Joker to the right [sell:$5]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [4] Hologram (now:x2.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] QH(Glass) | [1] JC | [2] 10S | [3] 9D | [4] 8C | [5] 2S | [6] 2C | [7] 2D
DECK (50/58 left): S:12 H:13 C:11 D:13 Stone:1 | Ranks: A:3 K:5 Q:5 J:2 10:3 9:4 8:3 7:4 6:4 5:5 4:4 3:4 2:3
DECK MODS: Enh:Bonus:2,Steel:2,Stone:1,Glass:1 | Seals:GoldSeal:1,RedSeal:1 | Special:[Stone Stone:1,Glass A:1,Bonus 9:1,GoldSeal 5:1]
HAND LEVELS: Pair Lv6(85x7,p:16), Flush Lv4(80x10,p:2), High Card Lv2(15x2,p:7), Two Pair Lv2(40x3,p:5), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Flush (125 x 562.5 = 70,312) +$3
HUD: selecting_hand | A7 | $33 | H:4 D:4 | 0/52,500 | Boss:The House | Jokers:Smiley Face,Hanging Chad,Blueprint,Cavendish,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH10` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `132652` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `e7852eeff8542491ef64000b164c71e02600e62011c573748493567245ef1a38`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Square Joker, Riff-raff, Abstract Joker, Sly Joker | - | `1,176` |
| 2 | The Mouth | Droll Joker | - | `2,040` |
| 3 | The Goad | Green Joker, Constellation, Blue Joker | Clearance Sale | `4,114` |
| 4 | The Psychic | - | - | `8,553` |
| 5 | The Window | - | Liquidation | `13,744` |
| 6 | The Water | Photograph, Hanging Chad | - | `17,100` |
| 7 | The Ox | - | Seed Money | `73,771` |
| 8 | Crimson Heart | - | - | `132,652` |
| 9 | The Pillar | Mail-In Rebate | Crystal Ball | `116,870` |

### Peak-Hand Turn Snapshot (Turn `169`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `376.0 x 352.8000000000002 = 132652`
- **Jokers:** `Green Joker, Blue Joker, Constellation, Photograph, Hanging Chad`
- **Vouchers:** `Clearance Sale, Liquidation, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $6 (cap:$50) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/50,000 | BestHand: 73,771
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Liquidation (All cards and packs in shop are 50% off), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Green Joker (now:+29M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [1] Blue Joker - +2 Chips for each remaining card in deck [sell:$1]
  [2] Constellation (now:x2.8M) - Gains X0.1 Mult every time a Planet card is used [sell:$1]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$1]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Venus: none
HAND (8): [0] KH(Bonus) | [1] KC | [2] 7S | [3] 7H | [4] 7C | [5] 5C | [6] 3S | [7] 2D
DECK (43/51 left): S:11 H:11 C:10 D:11 | Ranks: A:3 K:2 Q:3 J:4 10:4 9:4 8:4 7:1 6:4 5:3 4:4 3:3 2:4
DECK MODS: Enh:Gold:2,Steel:1,Glass:1 | Seals:GoldSeal:1 | Special:[Gold A:1,Steel K:1,GoldSeal Q:1,Glass K:1]
HAND LEVELS: Pair Lv11(160x12,p:17), High Card Lv3(25x3,p:7), Full House Lv3(90x8,p:2), Three of a Kind Lv3(70x7,p:1), Straight Lv2(60x7,p:6), Two Pair Lv2(40x3,p:4), Flush Lv2(50x6,p:0) | MostPlayed:Pair
LAST PLAY: Pair (270 x 114.8 = 30,996)
HUD: selecting_hand | A8 | $6 | H:4 D:4 | 0/50,000 | Boss:Crimson Heart | Jokers:Green Joker,Blue Joker,Constellation,Photograph,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH38` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `83072` | **Final Ante:** `8` | **Won Ante 8:** `False`
- **Final State Hash:** `4bf7dfe13a73ff6af8e0d8f837a47dcb7b60fef5c8314dd5de44a5fa505b22c0`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Riff-raff, Clever Joker, Crafty Joker, Gluttonous Joker, Swashbuckler | - | `2,312` |
| 2 | The Goad | - | - | `1,955` |
| 3 | The Wall | Blackboard | - | `7,872` |
| 4 | The Eye | Smiley Face, Clever Joker | - | `17,835` |
| 5 | The Pillar | Mystic Summit, Gros Michel, Bootstraps | - | `18,432` |
| 6 | The Head | Ancient Joker | - | `22,176` |
| 7 | The Needle | - | - | `83,072` |
| 8 | - | Burnt Joker | - | `12,600` |

### Peak-Hand Turn Snapshot (Turn `209`, Ante `7`)
- **Blind:** `The Needle` (`bl_needle`) | **Score Breakdown:** `Flush` -> `166.0 x 500.4375 = 83072`
- **Jokers:** `Swashbuckler, Smiley Face, Bootstraps, Blackboard, Ancient Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 1 Discards: 2 HandSize: 8 | Score: 0/35,000 | BestHand: 33,864
ACTIVE BLIND: The Needle (35,000): Play only 1 hand
JOKERS (5/5):
  [0] Swashbuckler (now:+12M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
  [2] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Ancient Joker (target:Hearts) - Each played card of active suit gives X1.5 Mult when scored [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] AH | [1] JS | [2] JH | [3] 10S | [4] 9H | [5] 7H | [6] 4S | [7] 4H
DECK (34/51 left): S:8 H:6 C:12 D:8 | Ranks: A:3 Q:2 J:2 10:2 9:1 8:4 7:3 6:4 5:4 4:2 3:3 2:4
DECK MODS: Enh:Lucky:1,Gold:1 | Special:[Lucky A:1,Gold A:1]
HAND LEVELS: Flush Lv7(125x16,p:13), Pair Lv5(70x6,p:11), Two Pair Lv4(80x5,p:9), High Card Lv3(25x3,p:0), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Flush
LAST PLAY: Two Pair (120 x 144 = 17,280)
HUD: selecting_hand | A7 | $22 | H:1 D:2 | 0/35,000 | Boss:The Needle | Jokers:Swashbuckler,Smiley Face,Bootstraps,Blackboard,Ancient Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,5,7]}}
</tool_call>
```


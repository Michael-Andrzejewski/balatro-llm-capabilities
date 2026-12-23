# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_upd16_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.875515e+4` (log10: `4.273`)
- **Geometric Mean Best Hand:** `1.149568e+4` (mean log10: `4.061`)
- **Max Best Hand:** `72913` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `10.0%` (2/20) | **Mean Ante:** `5.40` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70018` | 1 | 9 | Yes | `72,913` | Yes | **PASS** | `19db19fc234c` |
| 2 | `BHS70015` | 1 | 9 | Yes | `72,187` | Yes | **PASS** | `764eef2e142c` |
| 3 | `BHS70019` | 1 | 7 | No | `41,947` | Yes | **PASS** | `9ca3dab3c509` |
| 4 | `BHS70004` | 1 | 5 | No | `31,984` | Yes | **PASS** | `1408aea8c04f` |
| 5 | `BHS70005` | 1 | 7 | No | `24,742` | Yes | **PASS** | `79b6947d2ceb` |

## 3.1 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `72913` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `19db19fc234cd697ffe10bdd8dcf903515e9d7b2ba193753c2a0f52c294a3a0f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Scary Face, Lusty Joker, Hanging Chad | - | `730` |
| 2 | The Mouth | Green Joker, Golden Joker | - | `2,576` |
| 3 | The Fish | Gros Michel, Hologram | - | `3,125` |
| 4 | The Needle | Blue Joker | Seed Money | `5,737` |
| 5 | The Psychic | - | - | `17,257` |
| 6 | The Arm | - | - | `29,396` |
| 7 | The Water | Burnt Joker | Clearance Sale | `38,692` |
| 8 | Verdant Leaf | Ancient Joker | - | `72,913` |
| 9 | - | Trading Card | Tarot Merchant | `56,265` |

### Peak-Hand Turn Snapshot (Turn `202`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `239.0 x 305.078125 = 72913`
- **Jokers:** `Hanging Chad, Green Joker, Burnt Joker, Hologram, Ancient Joker`
- **Vouchers:** `Clearance Sale, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $44 (cap:$50) | Hands: 3 Discards: 2 HandSize: 8 | Score: 11,935/50,000 | BestHand: 38,692
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Green Joker (now:+34M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [2] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$3]
  [3] Hologram (now:x2.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
  [4] Ancient Joker (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Earth: none
HAND (8): [0] AC(RedSeal) | [1] AD | [2] 10C | [3] 8D | [4] 5H | [5] 4S | [6] 2H | [7] 2C
DECK (42/59 left): S:11 H:8 C:11 D:12 | Ranks: A:1 K:5 Q:3 J:4 10:2 9:4 8:3 7:4 6:3 5:3 4:3 3:4 2:3
DECK MODS: Enh:Steel:2,Glass:1,Mult:1,Bonus:1 | Seals:GoldSeal:1 | Special:[Steel 4:2,Glass A:1,Mult 8:1,Bonus 3:1]
HAND LEVELS: Two Pair Lv9(180x10,p:14), Flush Lv5(95x12,p:2), High Card Lv4(35x4,p:13), Pair Lv3(40x4,p:12), Straight Lv3(90x10,p:2), Full House Lv3(90x8,p:1), Three of a Kind Lv2(50x5,p:2), Five of a Kind Lv2(155x15,p:0) | MostPlayed:Two Pair
LAST PLAY: Pair (80 x 149.2 = 11,935) +$3
HUD: selecting_hand | A8 | $44 | H:3 D:2 | 11,935/50,000 | Boss:Verdant Leaf | Jokers:Hanging Chad,Green Joker,Burnt Joker,Hologram,Ancient Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `72187` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `764eef2e142c26d19aa4884b618615c5fad494ae523faf4cfbfe10213b7e1928`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `292` |
| 2 | The Wall | Hologram, Greedy Joker, Half Joker, Ice Cream | - | `3,877` |
| 3 | The Psychic | Arrowhead | Clearance Sale | `5,032` |
| 4 | The House | Photograph | - | `3,987` |
| 5 | The Mouth | Blackboard | - | `21,870` |
| 6 | The Serpent | - | - | `30,555` |
| 7 | The Flint | - | - | `42,446` |
| 8 | Crimson Heart | - | - | `72,187` |
| 9 | - | - | - | `28,314` |

### Peak-Hand Turn Snapshot (Turn `241`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `275.0 x 262.5 = 72187`
- **Jokers:** `Half Joker, Arrowhead, Photograph, Hologram, Blackboard`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/75,000 | BestHand: 46,410
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [1] Arrowhead - Played Spades give +50 Chips when scored [sell:$2]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Hologram (now:x1.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$2]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] QS | [1] JS(Gold) | [2] JC | [3] 10C | [4] 8S | [5] 3S | [6] 3C | [7] 2S
DECK (38/53 left): S:9 H:11 C:9 D:8 Stone:1 | Ranks: A:1 K:4 Q:5 J:2 10:3 9:3 8:2 7:3 6:3 5:3 4:4 3:1 2:3
DECK MODS: Enh:Mult:1,Stone:1 | Ed:Foil:1 | Seals:BlueSeal:1 | Special:[Mult 8:1,Stone Stone:1,Foil Q:1,BlueSeal K:1]
HAND LEVELS: Pair Lv14(205x15,p:18), High Card Lv9(85x9,p:13), Two Pair Lv7(140x8,p:1), Three of a Kind Lv3(70x7,p:3), Straight Lv2(60x7,p:2), Four of a Kind Lv2(90x10,p:0), Flush Lv1(35x4,p:4), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (254 x 178.5 = 45,339)
HUD: selecting_hand | A8 | $17 | H:4 D:1 | 0/75,000 | Boss:Crimson Heart | Jokers:Half Joker,Arrowhead,Photograph,Hologram,Blackboard
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `41947` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `9ca3dab3c509a50186617d481b4b2bb232051613918e475f4512df7e85394576`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Hallucination | - | `332` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Ride the Bus | - | `2,397` |
| 3 | The Water | - | - | `4,884` |
| 4 | The Mouth | - | - | `9,717` |
| 5 | The Wall | - | - | `21,901` |
| 6 | The Head | - | - | `25,200` |
| 7 | The Club | Four Fingers | - | `41,947` |

### Peak-Hand Turn Snapshot (Turn `202`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `255.0 x 164.5 = 41947`
- **Jokers:** `Burnt Joker, Hallucination, Shoot the Moon, Card Sharp, Ride the Bus`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 22,363/52,500 | BestHand: 25,200
ACTIVE BLIND: Big Blind (52,500)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Hallucination - 1 in 2 chance to create a Tarot when any Booster Pack is opened [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Ride the Bus (now:+9M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] KS | [1] QS(Steel) | [2] QD | [3] JC | [4] 10S | [5] 10H | [6] 5S | [7] 4H
DECK (17/50 left): S:4 H:4 C:5 D:4 | Ranks: A:1 Q:2 J:2 9:1 8:3 7:1 6:1 5:1 4:1 3:3 2:1
DECK MODS: Enh:Glass:1,Mult:1 | Ed:Holo:1 | Special:[Glass Q:1,Holo Q:1,Mult A:1]
HAND LEVELS: Pair Lv16(235x17,p:42), High Card Lv7(65x7,p:1), Two Pair Lv4(80x5,p:3), Flush Lv4(80x10,p:2), Full House Lv1(40x4,p:2) | MostPlayed:Pair
LAST PLAY: High Card (74 x 29 = 2,146)
HUD: selecting_hand | A7 | $22 | H:1 D:0 | 22,363/52,500 | Boss:The Club | Jokers:Burnt Joker,Hallucination,Shoot the Moon,Card Sharp,Ride the Bus
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `31984` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `1408aea8c04f477939289a8e833aea8c12e140fd08ce1e589349fba69133ca07`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Ramen, Scholar, Shoot the Moon | - | `440` |
| 2 | The Goad | Scary Face | - | `3,720` |
| 3 | The Psychic | Business Card | - | `7,305` |
| 4 | The Club | Blackboard, Hanging Chad | - | `13,859` |
| 5 | The Wall | - | - | `31,984` |

### Peak-Hand Turn Snapshot (Turn `101`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `197.0 x 162.35999999999996 = 31984`
- **Jokers:** `Scholar, Ramen, Scary Face, Blackboard, Hanging Chad`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $11 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/16,500 | BestHand: 13,859
ACTIVE BLIND: Big Blind (16,500)
JOKERS (5/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [1] Ramen (now:x1.64M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [2] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AC | [1] 10S | [2] 9C | [3] 8C | [4] 7S | [5] 4S | [6] 4C | [7] 3C
DECK (38/51 left): S:10 H:9 C:8 D:11 | Ranks: A:2 K:4 Q:3 J:3 10:3 9:3 8:2 7:2 6:4 5:4 4:1 3:3 2:4
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal K:1]
HAND LEVELS: Flush Lv4(80x10,p:4), High Card Lv3(25x3,p:10), Pair Lv3(40x4,p:1), Two Pair Lv2(40x3,p:1), Straight Lv1(30x4,p:3), Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: High Card (118 x 114.1 = 13,460)
HUD: selecting_hand | A5 | $11 | H:4 D:2 | 0/16,500 | Boss:The Wall | Jokers:Scholar,Ramen,Scary Face,Blackboard,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70005` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `24742` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `79b6947d2ceb894676ac856b6ceb66c498f0027200540026ab7900eb89c516c6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Zany Joker, Greedy Joker | - | `900` |
| 2 | The Wall | Square Joker | - | `2,736` |
| 3 | The Water | Stuntman, Banner, Ramen, Photograph | - | `5,888` |
| 4 | The Mouth | Constellation | - | `12,629` |
| 5 | The Wheel | - | - | `19,599` |
| 6 | The Mark | - | - | `20,900` |
| 7 | The Ox | Card Sharp | - | `24,742` |

### Peak-Hand Turn Snapshot (Turn `155`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `431.0 x 57.408000000000015 = 24742`
- **Jokers:** `Square Joker, Stuntman, Ramen, Photograph, Constellation`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 4 Discards: 3 HandSize: 6 | Score: 0/52,500 | BestHand: 20,900
ACTIVE BLIND: Big Blind (52,500)
JOKERS (5/5):
  [0] Square Joker [Foil] (now:+36C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$3]
  [1] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [2] Ramen (now:x1.56M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Constellation (now:x2.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Earth: none
HAND (6): [0] KH | [1] JS | [2] 9S | [3] 5S | [4] 4S | [5] 2S
DECK (46/54 left): S:8 H:14 C:12 D:12 | Ranks: A:4 K:5 Q:4 J:3 10:4 9:3 8:4 7:3 6:4 5:3 4:3 3:4 2:2
DECK MODS: Enh:Bonus:1 | Special:[Bonus A:1]
HAND LEVELS: Pair Lv6(85x7,p:29), Two Pair Lv5(100x6,p:2), High Card Lv3(25x3,p:5), Flush Lv3(65x8,p:3), Full House Lv2(65x6,p:1), Straight Lv2(60x7,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: High Card (371 x 21.8 = 8,089)
HUD: selecting_hand | A7 | $22 | H:4 D:3 | 0/52,500 | Boss:The Ox | Jokers:Square Joker,Stuntman,Ramen,Photograph,Constellation
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```


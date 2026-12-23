# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd45_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `4.536600e+4` (log10: `4.657`)
- **Geometric Mean Best Hand:** `1.072803e+4` (mean log10: `4.031`)
- **Max Best Hand:** `284107` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `20.0%` (4/20) | **Mean Ante:** `5.05` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70018` | 1 | 10 | Yes | `284,107` | Yes | **PASS** | `215d89431fea` |
| 2 | `BHS70019` | 1 | 8 | Yes | `184,110` | Yes | **PASS** | `f6cde0e89b53` |
| 3 | `BHS70001` | 1 | 9 | Yes | `137,987` | Yes | **PASS** | `82a2700e571f` |
| 4 | `BHS70006` | 1 | 8 | Yes | `135,626` | Yes | **PASS** | `e4b3e6df26d2` |
| 5 | `BHS70014` | 1 | 7 | No | `40,219` | Yes | **PASS** | `044fcf6b633d` |

## 3.1 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `284107` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `215d89431fea71fff3642147f7e5eab70ae8d2320e8670f2fdf93f8319889278`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Lusty Joker, Scary Face, Golden Joker | - | `432` |
| 2 | The Mouth | Luchador, Green Joker, Shoot the Moon, To the Moon | - | `2,200` |
| 3 | The Fish | Hologram, Mail-In Rebate | - | `5,328` |
| 4 | The Needle | - | - | `7,140` |
| 5 | The Psychic | - | - | `17,000` |
| 6 | The Arm | The Duo | - | `15,444` |
| 7 | The Water | Blue Joker | - | `50,232` |
| 8 | Verdant Leaf | Ancient Joker, The Trio | - | `118,296` |
| 9 | The Flint | - | - | `164,755` |
| 10 | - | - | - | `284,107` |

### Peak-Hand Turn Snapshot (Turn `256`, Ante `10`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `183.0 x 1552.5 = 284107`
- **Jokers:** `Blue Joker, Green Joker, Ancient Joker, The Duo, The Trio, Hologram`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/840,000 | BestHand: 248,976
ACTIVE BLIND: Big Blind (840,000)
JOKERS (6/6):
  [0] Blue Joker [Neg] - +2 Chips for each remaining card in deck [sell:$5]
  [1] Green Joker (now:+59M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Ancient Joker (target:Clubs) - Each played card of active suit gives X1.5 Mult when scored [sell:$4]
  [3] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [4] The Trio (now:x3M) - X3 Mult if played hand contains a Three of a Kind [sell:$4]
  [5] Hologram (now:x3.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: The Chariot:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (8): [0] AS(Steel) | [1] AD | [2] AD(Mult,GoldSeal) | [3] 8S | [4] 6S | [5] 5D | [6] 3D | [7] 2D
DECK (50/58 left): S:10 H:15 C:17 D:8 | Ranks: A:1 K:4 Q:2 J:3 10:8 9:5 8:4 7:3 6:4 5:3 4:5 3:2 2:6
DECK MODS: Enh:Glass:2,Bonus:1,Mult:1,Lucky:1,Steel:1 | Seals:RedSeal:2,GoldSeal:1 | Special:[Bonus 9:1,RedSeal Q:1,Glass 10:1,Mult 8:1]
HAND LEVELS: Two Pair Lv4(80x5,p:24), Straight Lv3(90x10,p:3), Straight Flush Lv3(180x16,p:0), Three of a Kind Lv2(50x5,p:9), Flush Lv2(50x6,p:4), Pair Lv1(10x2,p:22), High Card Lv1(5x1,p:5), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (166 x 465.5 = 77,273)
HUD: selecting_hand | A10 | $1 | H:4 D:4 | 0/840,000 | Boss:The Pillar | Jokers:Blue Joker,Green Joker,Ancient Joker,The Duo,The Trio,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184110` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `f6cde0e89b535ed4cdd21c2144772b03bd2c4fd40f61e557efd1fd43ef2d4a03`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `260` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `4,332` |
| 3 | The Water | - | - | `8,640` |
| 4 | The Mouth | Sock and Buskin | Grabber | `13,110` |
| 5 | The Wall | - | Paint Brush | `184,110` |
| 6 | The Head | - | - | `58,900` |
| 7 | The Club | - | Reroll Surplus | `53,568` |
| 8 | Verdant Leaf | - | - | `71,680` |

### Peak-Hand Turn Snapshot (Turn `139`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `190.0 x 969.0 = 184110`
- **Jokers:** `Burnt Joker, Shoot the Moon, Hanging Chad, Sock and Buskin, Card Sharp`
- **Vouchers:** `Grabber, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 43,848/44,000 | BestHand: 58,900
ACTIVE BLIND: The Wall (44,000): Extra large blind (4x)
VOUCHERS (2): Grabber (Permanently gain +1 hand per round), Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [1] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Mars:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (9): [0] QH(Glass,Holo) | [1] QD | [2] QD | [3] 9D | [4] 7D | [5] 5S | [6] 5C | [7] 4S | [8] 3D
DECK (4/45 left): S:0 H:1 C:1 D:2 | Ranks: A:1 K:1 9:1 7:1
HAND LEVELS: Pair Lv9(130x10,p:21), High Card Lv7(65x7,p:5), Two Pair Lv3(60x4,p:4), Flush Lv3(65x8,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (170 x 108 = 18,360)
HUD: selecting_hand | A5 | $3 | H:2 D:0 | 43,848/44,000 | Boss:The Wall | Jokers:Burnt Joker,Shoot the Moon,Hanging Chad,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `137987` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `82a2700e571f7d747eb5eef1af8bfc6a8e62b8d2904306dd76f63584daf0c26b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | Certificate | - | `5,016` |
| 5 | The Arm | Glass Joker, Blueprint, Trading Card | - | `14,628` |
| 6 | The House | Mime | - | `16,591` |
| 7 | The Psychic | Hanging Chad | - | `71,550` |
| 8 | Crimson Heart | - | - | `98,362` |
| 9 | The Eye | Dusk | Overstock | `137,987` |

### Peak-Hand Turn Snapshot (Turn `226`, Ante `9`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `266.0 x 518.75 = 137987`
- **Jokers:** `Spare Trousers, Mime, Hanging Chad, Blueprint, Glass Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R25 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/110,000 | BestHand: 98,362
ACTIVE BLIND: Small Blind (110,000)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+52M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Mime - Retrigger all card held in hand abilities [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Glass Joker (now:x2.5M) - Gains X0.75 Mult for every Glass Card destroyed [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS(Lucky) | [1] AH | [2] KS | [3] QH | [4] 6S | [5] 6S(GoldSeal) | [6] 6H | [7] 3H
DECK (45/53 left): S:10 H:10 C:11 D:14 | Ranks: A:2 K:3 Q:2 J:3 10:5 9:4 8:4 7:4 6:2 5:4 4:4 3:4 2:4
DECK MODS: Enh:Bonus:1 | Seals:RedSeal:2,BlueSeal:1 | Special:[RedSeal A:1,RedSeal J:1,BlueSeal 3:1,Bonus J:1]
HAND LEVELS: Two Pair Lv8(160x9,p:24), Pair Lv6(85x7,p:5), Flush Lv5(95x12,p:5), Straight Lv2(60x7,p:5), High Card Lv2(15x2,p:3), Full House Lv2(65x6,p:2), Four of a Kind Lv2(90x10,p:0), Straight Flush Lv2(140x12,p:0) | MostPlayed:Two Pair
LAST PLAY: Pair (111 x 356.2 = 39,543)
HUD: selecting_hand | A9 | $2 | H:4 D:4 | 0/110,000 | Boss:The Eye | Jokers:Spare Trousers,Mime,Hanging Chad,Blueprint,Glass Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `135626` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `e4b3e6df26d2ed1bcbd81dcd0918bff7088021959bee3c45cd8fb736566b2d4e`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie | - | `640` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation, Shoot the Moon | Grabber | `3,360` |
| 3 | The Hook | Brainstorm, Photograph, Acrobat | - | `5,175` |
| 4 | The Goad | - | - | `7,843` |
| 5 | The Eye | Baseball Card | - | `44,518` |
| 6 | The Window | Erosion, Blackboard | - | `135,626` |
| 7 | The Ox | - | - | `60,047` |
| 8 | Amber Acorn | Faceless Joker | - | `52,591` |

### Peak-Hand Turn Snapshot (Turn `170`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `156.0 x 869.4000000000003 = 135626`
- **Jokers:** `Blackboard, Photograph, Acrobat, Constellation, Brainstorm`
- **Vouchers:** `Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 5 Discards: 3 HandSize: 8 | Score: 0/30,000 | BestHand: 44,518
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Acrobat - X3 Mult on final hand of round [sell:$3]
  [3] Constellation (now:x2.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AH | [1] KS(Steel) | [2] KH | [3] KC | [4] 10H | [5] 10C | [6] 9H | [7] 6H
DECK (41/51 left): S:11 H:8 C:11 D:11 | Ranks: A:2 K:1 Q:4 J:3 10:2 9:3 8:4 7:4 6:3 5:4 4:4 3:3 2:4
HAND LEVELS: Flush Lv6(110x14,p:4), High Card Lv5(45x5,p:25), Straight Lv4(120x13,p:1), Four of a Kind Lv4(150x16,p:0), Two Pair Lv3(60x4,p:5), Straight Flush Lv3(180x16,p:0), Pair Lv2(25x3,p:3), Full House Lv2(65x6,p:1) | MostPlayed:High Card
LAST PLAY: Flush (142 x 157.3 = 22,339)
HUD: selecting_hand | A6 | $5 | H:5 D:3 | 0/30,000 | Boss:The Window | Jokers:Blackboard,Photograph,Acrobat,Constellation,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,4,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `40219` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `044fcf6b633dac61b73e65d7ee20853a086c6cab07f2467f259420e53304eafb`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Business Card | - | `420` |
| 2 | The Needle | - | - | `1,817` |
| 3 | The Window | Odd Todd, Bull | Seed Money | `3,914` |
| 4 | The Goad | Arrowhead | - | `4,199` |
| 5 | The Pillar | Card Sharp, Constellation | - | `14,840` |
| 6 | The Head | The Duo, Acrobat | - | `40,219` |
| 7 | - | - | Paint Brush | `21,384` |

### Peak-Hand Turn Snapshot (Turn `185`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `84.0 x 478.8000000000001 = 40219`
- **Jokers:** `Swashbuckler, The Duo, Acrobat, Card Sharp, Constellation`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $53 (cap:$50) | Hands: 1 Discards: 0 HandSize: 8 | Score: 19,202/30,000 | BestHand: 18,698
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Swashbuckler (now:+13M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [2] Acrobat - X3 Mult on final hand of round [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Constellation (now:x1.4M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (8): [0] KH(Steel) | [1] 10D | [2] 8H | [3] 8C | [4] 6S | [5] 4H | [6] 4D | [7] 3C
DECK (10/46 left): S:4 H:1 C:3 D:2 | Ranks: A:1 J:1 10:1 9:3 8:1 6:1 5:1 4:1
HAND LEVELS: Two Pair Lv3(60x4,p:18), Flush Lv3(65x8,p:7), Full House Lv3(90x8,p:5), High Card Lv3(25x3,p:5), Straight Lv3(90x10,p:5), Pair Lv2(25x3,p:3), Four of a Kind Lv2(90x10,p:0), Three of a Kind Lv1(30x3,p:3) | MostPlayed:Two Pair
LAST PLAY: Two Pair (84 x 159.6 = 13,406)
HUD: selecting_hand | A6 | $53 | H:1 D:0 | 19,202/30,000 | Boss:The Head | Jokers:Swashbuckler,The Duo,Acrobat,Card Sharp,Constellation
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,5,6]}}
</tool_call>
```


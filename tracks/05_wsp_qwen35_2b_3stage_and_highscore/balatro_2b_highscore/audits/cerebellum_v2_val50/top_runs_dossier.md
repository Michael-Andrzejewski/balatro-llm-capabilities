# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v2_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.298568e+4` (log10: `4.113`)
- **Geometric Mean Best Hand:** `4.960543e+3` (mean log10: `3.696`)
- **Max Best Hand:** `76800` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `6.0%` (3/50) | **Mean Ante:** `4.18` | **Max Ante:** `8`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80047` | 1 | 8 | Yes | `76,800` | Yes | **PASS** | `1488a75a7cfa` |
| 2 | `BHS80003` | 1 | 8 | Yes | `73,841` | Yes | **PASS** | `563128a76b2a` |
| 3 | `BHS80010` | 1 | 6 | No | `54,810` | Yes | **PASS** | `1eca507f637b` |
| 4 | `BHS80044` | 1 | 8 | Yes | `47,880` | Yes | **PASS** | `fd39b6af0c6f` |
| 5 | `BHS80001` | 1 | 8 | No | `38,016` | Yes | **PASS** | `f50bc8a07210` |

## 3.1 Run Detail: Seed `BHS80047` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `76800` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `1488a75a7cfa12cf292bb4103cf182e431cdfb4af52b6a2d3b8dd0d1e6a70073`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Stuntman, Abstract Joker | - | `1,855` |
| 2 | The Pillar | Mail-In Rebate, Mystic Summit | - | `3,445` |
| 3 | The Wheel | Golden Joker | - | `5,202` |
| 4 | The Water | Half Joker, Swashbuckler | - | `17,640` |
| 5 | The Flint | - | - | `17,640` |
| 6 | The Tooth | Blue Joker, Blackboard | - | `73,752` |
| 7 | The Arm | Brainstorm | - | `71,955` |
| 8 | Violet Vessel | - | - | `76,800` |

### Peak-Hand Turn Snapshot (Turn `162`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `640.0 x 120.0 = 76800`
- **Jokers:** `Stuntman, Half Joker, Swashbuckler, Blackboard, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 4 Discards: 4 HandSize: 6 | Score: 0/50,000 | BestHand: 73,752
ACTIVE BLIND: Small Blind (50,000)
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Half Joker [Foil] - +20 Mult if played hand has 3 or fewer cards [sell:$3]
  [2] Swashbuckler (now:+14M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (6): [0] QS | [1] JS | [2] 10S | [3] 10H | [4] 9D | [5] 5S
DECK (44/50 left): S:9 H:13 C:10 D:12 | Ranks: A:3 K:3 Q:3 J:3 10:2 9:3 8:4 7:4 6:4 5:3 4:4 3:4 2:4
DECK MODS: Enh:Glass:1 | Seals:RedSeal:1 | Special:[Glass K:1,RedSeal A:1]
HAND LEVELS: Two Pair Lv7(140x8,p:0), High Card Lv6(55x6,p:13), Pair Lv5(70x6,p:12), Flush Lv3(65x8,p:1), Straight Lv2(60x7,p:1) | MostPlayed:High Card
LAST PLAY: Pair (615 x 117 = 71,955)
HUD: selecting_hand | A8 | $22 | H:4 D:4 | 0/50,000 | Boss:Violet Vessel | Jokers:Stuntman,Half Joker,Swashbuckler,Blackboard,Brainstorm
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `73841` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `563128a76b2a6f065f329902d54332ccd8a4c1fee626f0bc1876dc3d3d15b7f1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Raised Fist, Joker Stencil | - | `2,072` |
| 2 | The Arm | Smiley Face, Green Joker | - | `3,600` |
| 3 | The Head | Supernova, Rocket | - | `2,340` |
| 4 | The Manacle | Bootstraps, Hallucination | - | `3,080` |
| 5 | The Pillar | Hologram, Ramen | - | `13,227` |
| 6 | The Mark | - | - | `27,504` |
| 7 | The Club | - | - | `32,487` |
| 8 | Violet Vessel | Acrobat | - | `73,841` |

### Peak-Hand Turn Snapshot (Turn `236`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `Flush` -> `168.0 x 439.52999999999986 = 73841`
- **Jokers:** `Green Joker, Bootstraps, Hologram, Ramen, Acrobat`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 1 Discards: 0 HandSize: 8 | Score: 90,426/300,000 | BestHand: 34,280
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
JOKERS (5/5):
  [0] Green Joker (now:+35M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Bootstraps - +2 Mult for every $5 you have [sell:$3]
  [2] Hologram (now:x1.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Ramen [Foil] (now:x1.61M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$4]
  [4] Acrobat - X3 Mult on final hand of round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AC | [1] QC | [2] JS | [3] 8C | [4] 5C | [5] 4S | [6] 4C | [7] 2S
DECK (10/48 left): S:2 H:4 C:2 D:2 | Ranks: K:1 Q:2 10:3 8:1 7:1 4:1 3:1
DECK MODS: Enh:Gold:1,Steel:1 | Special:[Gold Q:1,Steel Q:1]
HAND LEVELS: Pair Lv10(145x11,p:37), High Card Lv8(75x8,p:4), Two Pair Lv6(120x7,p:8), Straight Lv4(120x13,p:5), Flush Lv4(80x10,p:0), Four of a Kind Lv4(150x16,p:0), Full House Lv2(65x6,p:2), Three of a Kind Lv2(50x5,p:2) | MostPlayed:Pair
LAST PLAY: Pair (215 x 146.5 = 31,499)
HUD: selecting_hand | A8 | $15 | H:1 D:0 | 90,426/300,000 | Boss:Violet Vessel | Jokers:Green Joker,Bootstraps,Hologram,Ramen,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80010` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `54810` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `1eca507f637bbf61a4d7e690ebed26b9dc0796549f05bcfea019efc83465ef29`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Banner | - | `748` |
| 2 | The Wheel | Hanging Chad, Rocket, Raised Fist, Chaos the Clown | - | `6,600` |
| 3 | The Tooth | Mystic Summit | Crystal Ball | `10,146` |
| 4 | The Window | Baseball Card, Photograph | Blank | `9,450` |
| 5 | The Fish | - | Seed Money | `54,810` |
| 6 | The Mouth | Abstract Joker | Telescope | `32,940` |

### Peak-Hand Turn Snapshot (Turn `125`, Ante `5`)
- **Blind:** `The Fish` (`bl_fish`) | **Score Breakdown:** `Three of a Kind` -> `210.0 x 261.0 = 54810`
- **Jokers:** `Banner, Hanging Chad, Rocket, Baseball Card, Photograph`
- **Vouchers:** `Blank, Crystal Ball, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $42 (cap:$50) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/22,000 | BestHand: 19,350
ACTIVE BLIND: The Fish (22,000): Cards drawn face down after each hand played
VOUCHERS (3): Blank (Does nothing?), Crystal Ball (+1 consumable slot), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Banner - +30 Chips for each remaining discard [sell:$2]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Rocket [Poly] (now:$7/rd) - Earn $1 at end of round (+$2 payout per Boss Blind defeated) [sell:$5]
  [3] Baseball Card - Uncommon Jokers each give X1.5 Mult [sell:$4]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/3) | LastTarot/Planet: Death: none
HAND (8): [0] QH(Mult) | [1] QH(Mult) | [2] QD | [3] JD | [4] KH(Glass) | [5] 6H | [6] 4C | [7] 2D
DECK (38/51 left): S:11 H:9 C:10 D:8 | Ranks: A:1 K:2 Q:2 J:3 10:3 9:4 8:4 7:4 6:3 5:3 4:3 3:3 2:3
DECK MODS: Enh:Lucky:1,Glass:1 | Special:[Lucky 9:1,Glass 6:1]
HAND LEVELS: Pair Lv4(55x5,p:14), High Card Lv3(25x3,p:3), Three of a Kind Lv3(70x7,p:0), Straight Lv2(60x7,p:1), Flush Lv2(50x6,p:0), Two Pair Lv2(40x3,p:0), Full House Lv1(40x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (215 x 90 = 19,350)
HUD: selecting_hand | A5 | $42 | H:4 D:3 | 0/22,000 | Boss:The Fish | Jokers:Banner,Hanging Chad,Rocket,Baseball Card,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80044` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `47880` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `fd39b6af0c6f87c80209879c2c03c8fbd3e67c82e15074f369c9f091f185c6f6`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Arrowhead | - | `924` |
| 2 | The Needle | Green Joker, Banner | Overstock | `1,482` |
| 3 | The Head | Ride the Bus, Abstract Joker, Blackboard | Clearance Sale | `16,458` |
| 4 | The Fish | - | - | `21,750` |
| 5 | The Eye | - | - | `29,412` |
| 6 | The Window | - | - | `39,690` |
| 7 | The House | Hanging Chad | - | `36,720` |
| 8 | Crimson Heart | Photograph, Card Sharp | - | `47,880` |

### Peak-Hand Turn Snapshot (Turn `210`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `95.0 x 504.0 = 47880`
- **Jokers:** `Arrowhead, Blackboard, Hanging Chad, Photograph, Card Sharp`
- **Vouchers:** `Clearance Sale, Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 56,028/75,000 | BestHand: 41,160
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Arrowhead - Played Spades give +50 Chips when scored [sell:$2]
  [1] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] KH | [1] 9C | [2] 7C | [3] 6S | [4] 5S | [5] 3C | [6] 3D | [7] 2S
DECK (29/51 left): S:7 H:6 C:11 D:5 | Ranks: A:1 K:2 Q:3 J:3 10:3 9:1 8:4 7:2 6:1 5:2 4:4 3:1 2:2
DECK MODS: Enh:Gold:1 | Ed:Holo:1 | Special:[Gold K:1,Holo J:1]
HAND LEVELS: High Card Lv7(65x7,p:11), Two Pair Lv3(60x4,p:14), Flush Lv3(65x8,p:5), Pair Lv2(25x3,p:3), Straight Lv1(30x4,p:5), Full House Lv1(40x4,p:1) | MostPlayed:Two Pair
LAST PLAY: High Card (236 x 63 = 14,868)
HUD: selecting_hand | A8 | $18 | H:2 D:0 | 56,028/75,000 | Boss:Crimson Heart | Jokers:Arrowhead,Blackboard,Hanging Chad,Photograph,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `38016` | **Final Ante:** `8` | **Won Ante 8:** `False`
- **Final State Hash:** `f50bc8a0721062df8fe90d20f7c2ad5d2625dbc64cd8a8714629ed2d4f35a393`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Jolly Joker, Raised Fist | - | `640` |
| 2 | The Wall | Shoot the Moon, Walkie Talkie, Ride the Bus | - | `2,666` |
| 3 | The Manacle | Ramen | - | `2,652` |
| 4 | The Club | Stuntman | - | `16,860` |
| 5 | The Needle | Fibonacci | - | `28,688` |
| 6 | The Water | Scary Face | - | `28,480` |
| 7 | The Ox | - | - | `38,016` |
| 8 | - | - | - | `29,640` |

### Peak-Hand Turn Snapshot (Turn `122`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `396.0 x 96.0 = 38016`
- **Jokers:** `Ride the Bus, Ramen, Stuntman, Fibonacci, Scary Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $19 (cap:$25) | Hands: 3 Discards: 4 HandSize: 6 | Score: 29,584/52,500 | BestHand: 29,584
ACTIVE BLIND: Big Blind (52,500)
JOKERS (5/5):
  [0] Ride the Bus (now:+23M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [1] Ramen (now:x2M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [2] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [3] Fibonacci [Foil] - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$5]
  [4] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hierophant: none
HAND (6): [0] 10H | [1] 9H | [2] 7S | [3] 5H | [4] 4H | [5] 3H
DECK (43/51 left): S:10 H:8 C:12 D:13 | Ranks: A:4 K:3 Q:4 J:4 10:3 9:3 8:4 7:3 6:4 5:3 4:3 3:3 2:2
DECK MODS: Enh:Glass:1,Bonus:1 | Special:[Glass Q:1,Bonus J:1]
HAND LEVELS: Pair Lv3(40x4,p:15), Flush Lv3(65x8,p:1), High Card Lv2(15x2,p:9), Two Pair Lv2(40x3,p:4), Three of a Kind Lv1(30x3,p:3), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (344 x 86 = 29,584)
HUD: selecting_hand | A7 | $19 | H:3 D:4 | 29,584/52,500 | Boss:The Ox | Jokers:Ride the Bus,Ramen,Stuntman,Fibonacci,Scary Face
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```


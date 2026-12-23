# Overseer-AI Compliance & High-Score Dossier: `compiled_rulebot_v0_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.216575e+4` (log10: `4.085`)
- **Geometric Mean Best Hand:** `4.503970e+3` (mean log10: `3.654`)
- **Max Best Hand:** `95598` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `4.00` | **Max Ante:** `7`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70001` | 1 | 7 | No | `95,598` | Yes | **PASS** | `b74dc5e417e0` |
| 2 | `BHS70014` | 1 | 6 | No | `31,200` | Yes | **PASS** | `17b19da9e619` |
| 3 | `BHS70005` | 1 | 4 | No | `27,240` | Yes | **PASS** | `ad069b599c74` |
| 4 | `BHS70017` | 1 | 6 | No | `22,401` | Yes | **PASS** | `8d19f6e0273e` |
| 5 | `BHS70007` | 1 | 4 | No | `10,032` | Yes | **PASS** | `651548cdca19` |

## 3.1 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `95598` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `b74dc5e417e0bf9a18ad5ec1da300462df42fff07ed6f7f55e1754bb63ed600c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,536` |
| 4 | The Wheel | Flower Pot | Reroll Surplus | `5,916` |
| 5 | The Arm | Card Sharp, Blueprint, Trading Card | - | `95,598` |
| 6 | The House | Mime, Vampire | - | `81,000` |
| 7 | - | Hanging Chad | - | `12,700` |

### Peak-Hand Turn Snapshot (Turn `117`, Ante `5`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `226.0 x 423.0 = 95598`
- **Jokers:** `Mail-In Rebate, Spare Trousers, Supernova, Blueprint, Card Sharp`
- **Vouchers:** `Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 8,976/16,500 | BestHand: 24,108
ACTIVE BLIND: Big Blind (16,500)
VOUCHERS (1): Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] Mail-In Rebate (target:J) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Spare Trousers [Foil] (now:+26M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [2] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (8): [0] KS | [1] JC | [2] JD(Bonus) | [3] 8S | [4] 5S | [5] 4S | [6] 3S | [7] 3D
DECK (39/51 left): S:6 H:12 C:10 D:11 | Ranks: A:3 K:3 Q:4 J:2 10:2 9:4 8:3 7:2 6:4 5:3 4:3 3:2 2:4
DECK MODS: Enh:Mult:1,Bonus:1 | Special:[Mult A:1,Bonus J:1]
HAND LEVELS: Two Pair Lv6(120x7,p:11), Flush Lv3(65x8,p:3), High Card Lv3(25x3,p:0), Three of a Kind Lv2(50x5,p:2), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:2), Straight Lv1(30x4,p:2), Pair Lv1(10x2,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (204 x 44 = 8,976)
HUD: selecting_hand | A5 | $25 | H:3 D:4 | 8,976/16,500 | Boss:The Arm | Jokers:Mail-In Rebate,Spare Trousers,Supernova,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70014` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `31200` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `17b19da9e619bc21bb097c9538a133f741b797d624f89dfa21623332fe1af63d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Smiley Face, Swashbuckler, Business Card | - | `736` |
| 2 | The Needle | - | - | `1,817` |
| 3 | The Window | Bull, Odd Todd | Seed Money | `6,720` |
| 4 | The Goad | Obelisk | - | `6,333` |
| 5 | The Pillar | Card Sharp, Constellation | - | `10,025` |
| 6 | The Head | The Duo, Acrobat | - | `31,200` |

### Peak-Hand Turn Snapshot (Turn `176`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `160.0 x 195.00000000000003 = 31200`
- **Jokers:** `Swashbuckler, The Duo, Card Sharp, Acrobat, Constellation`
- **Vouchers:** `Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $57 (cap:$50) | Hands: 3 Discards: 1 HandSize: 8 | Score: 11,440/30,000 | BestHand: 12,355
ACTIVE BLIND: Big Blind (30,000)
VOUCHERS (1): Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Swashbuckler (now:+13M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [1] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$4]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Acrobat - X3 Mult on final hand of round [sell:$3]
  [4] Constellation (now:x1.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] JC | [1] 9D | [2] 7C | [3] 7D | [4] 5C | [5] 2S | [6] 2H | [7] 2C
DECK (23/46 left): S:5 H:6 C:6 D:6 | Ranks: A:3 K:1 Q:1 J:3 10:2 9:3 8:3 6:2 5:1 4:3 2:1
DECK MODS: Enh:Gold:1,Steel:1 | Special:[Gold A:1,Steel K:1]
HAND LEVELS: Full House Lv5(140x12,p:10), Straight Lv3(90x10,p:3), Three of a Kind Lv3(70x7,p:1), High Card Lv2(15x2,p:9), Two Pair Lv2(40x3,p:8), Pair Lv2(25x3,p:5), Four of a Kind Lv2(90x10,p:0), Flush Lv1(35x4,p:6) | MostPlayed:High Card
LAST PLAY: Full House (176 x 65.0 = 11,440)
HUD: selecting_hand | A6 | $57 | H:3 D:1 | 11,440/30,000 | Boss:The Head | Jokers:Swashbuckler,The Duo,Card Sharp,Acrobat,Constellation
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,5,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70005` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `27240` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `ad069b599c7474a8ab238ad9c1880b5236878179d9c0502e67f1e4e3994d5a6d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Zany Joker, Juggler, Sly Joker | - | `1,792` |
| 2 | The Wall | Egg, Business Card, Square Joker | - | `2,864` |
| 3 | The Water | Stuntman, Photograph | Overstock | `27,240` |
| 4 | The Mouth | Constellation | Paint Brush | `6,868` |

### Peak-Hand Turn Snapshot (Turn `72`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `454.0 x 60.0 = 27240`
- **Jokers:** `Sly Joker, Square Joker, Stuntman, Zany Joker, Photograph`
- **Vouchers:** `Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 3 Discards: 4 HandSize: 6 | Score: 1,672/3,000 | BestHand: 2,864
ACTIVE BLIND: Big Blind (3,000)
VOUCHERS (1): Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [1] Square Joker [Foil] (now:+12C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$3]
  [2] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [3] Zany Joker - +12 Mult if played hand contains a Three of a Kind [sell:$2]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (1/2) | LastTarot/Planet: Mars:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (6): [0] AS(Lucky) | [1] AC | [2] KH | [3] KC | [4] KD | [5] 9S
DECK (44/54 left): S:10 H:12 C:11 D:11 | Ranks: A:2 K:3 Q:2 J:4 10:4 9:3 8:2 7:4 6:4 5:4 4:4 3:4 2:4
HAND LEVELS: Flush Lv2(50x6,p:3), Four of a Kind Lv2(90x10,p:0), High Card Lv2(15x2,p:0), Two Pair Lv1(20x2,p:6), Pair Lv1(10x2,p:4), Full House Lv1(40x4,p:3), Straight Lv1(30x4,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (418 x 4 = 1,672)
HUD: selecting_hand | A3 | $1 | H:3 D:4 | 1,672/3,000 | Boss:The Water | Jokers:Sly Joker,Square Joker,Stuntman,Zany Joker,Photograph
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `22401` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `8d19f6e0273ec7607fc929bc42f9fb160a7a50e9c242a7fdacd78ee87ac6923b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | The Tribe, Supernova | - | `580` |
| 2 | The Psychic | Hanging Chad, Spare Trousers | - | `1,045` |
| 3 | The Head | Mystic Summit, Hack | - | `2,394` |
| 4 | The Window | - | - | `3,725` |
| 5 | The Arm | Brainstorm | - | `22,401` |
| 6 | - | Blackboard | - | `8,625` |

### Peak-Hand Turn Snapshot (Turn `119`, Ante `5`)
- **Blind:** `The Arm` (`bl_arm`) | **Score Breakdown:** `Flush` -> `171.0 x 131.0 = 22401`
- **Jokers:** `Hanging Chad, Supernova, Spare Trousers, Hack, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $11 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/22,000 | BestHand: 9,180
ACTIVE BLIND: The Arm (22,000): Decreases level of played poker hand
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Spare Trousers - Gains +2 Mult if played hand contains a Two Pair [sell:$3]
  [3] Hack [Foil] - Retrigger each played 2, 3, 4, or 5 [sell:$4]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Mercury:
  [0] The Star - Converts 1-3 selected cards to Diamonds (targets:1-3) [sell:$1]
HAND (8): [0] AD(Glass) | [1] QS | [2] QD | [3] 7D | [4] 4C | [5] 4D | [6] 3D | [7] 2H
DECK (36/52 left): S:9 H:10 C:10 D:7 | Ranks: A:2 K:3 Q:2 J:3 10:4 9:4 8:3 7:2 6:3 5:3 4:2 3:2 2:3
DECK MODS: Enh:Mult:1 | Seals:PurpleSeal:1 | Special:[Mult K:1,PurpleSeal A:1]
HAND LEVELS: Pair Lv6(85x7,p:27), Flush Lv2(50x6,p:2), High Card Lv2(15x2,p:1), Four of a Kind Lv2(90x10,p:0), Two Pair Lv2(40x3,p:0), Three of a Kind Lv1(30x3,p:3), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (168 x 33 = 5,544)
HUD: selecting_hand | A5 | $11 | H:4 D:2 | 0/22,000 | Boss:The Arm | Jokers:Hanging Chad,Supernova,Spare Trousers,Hack,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,5,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `10032` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `651548cdca19ab14136220eb039cd081988b291dc94b1697783a4c1839c31550`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Ice Cream, Castle | - | `417` |
| 2 | The Mark | Ride the Bus, Scholar, To the Moon | - | `2,436` |
| 3 | The Arm | The Family | Reroll Surplus | `9,520` |
| 4 | The Manacle | Hanging Chad, Acrobat, Constellation, Hack | Paint Brush | `10,032` |

### Peak-Hand Turn Snapshot (Turn `86`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Four of a Kind` -> `114.0 x 88.0 = 10032`
- **Jokers:** `To the Moon, Ride the Bus, Hanging Chad, The Family, Acrobat`
- **Vouchers:** `Paint Brush, Reroll Surplus`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 4 Discards: 4 HandSize: 9 | Score: 0/7,500 | BestHand: 9,520
ACTIVE BLIND: Big Blind (7,500)
VOUCHERS (2): Paint Brush (+1 hand size), Reroll Surplus (Rerolls cost $2 less)
JOKERS (5/5):
  [0] To the Moon [Holo] - Extra $1 interest per $5 at end of round [sell:$4]
  [1] Ride the Bus (now:+4M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] The Family (now:x4M) - X4 Mult if played hand contains a Four of a Kind [sell:$4]
  [4] Acrobat - X3 Mult on final hand of round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: The Hierophant:
  [0] The World - Converts 1-3 selected cards to Spades (targets:1-3) [sell:$1]
HAND (9): [0] JH | [1] JD | [2] 9S | [3] 9H | [4] 9C | [5] 9D | [6] 5S | [7] 3S | [8] 2H
DECK (43/52 left): S:10 H:10 C:12 D:11 | Ranks: A:4 K:4 Q:4 J:2 10:4 8:4 7:4 6:4 5:3 4:4 3:3 2:3
DECK MODS: Enh:Bonus:1 | Special:[Bonus A:1]
HAND LEVELS: High Card Lv3(25x3,p:8), Full House Lv2(65x6,p:1), Flush Lv2(50x6,p:0), Pair Lv1(10x2,p:5), Straight Lv1(30x4,p:2), Four of a Kind Lv1(60x7,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:High Card
LAST PLAY: High Card (52 x 51 = 2,652)
HUD: selecting_hand | A4 | $25 | H:4 D:4 | 0/7,500 | Boss:The Manacle | Jokers:To the Moon,Ride the Bus,Hanging Chad,The Family,Acrobat
LEGAL TOOLS: play_hand(cards 0..8), discard(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5]}}
</tool_call>
```


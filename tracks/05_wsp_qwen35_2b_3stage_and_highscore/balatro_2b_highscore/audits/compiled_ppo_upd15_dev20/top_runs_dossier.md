# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_upd15_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `3.949835e+4` (log10: `4.597`)
- **Geometric Mean Best Hand:** `1.083082e+4` (mean log10: `4.035`)
- **Max Best Hand:** `243200` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `20.0%` (4/20) | **Mean Ante:** `4.95` | **Max Ante:** `9`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70016` | 1 | 8 | Yes | `243,200` | Yes | **PASS** | `5aaa36e73e60` |
| 2 | `BHS70019` | 1 | 7 | No | `184,110` | Yes | **PASS** | `ec642a7f0410` |
| 3 | `BHS70006` | 1 | 8 | Yes | `112,711` | Yes | **PASS** | `f19964ddf05b` |
| 4 | `BHS70001` | 1 | 8 | Yes | `96,768` | Yes | **PASS** | `89cc0a1f4ba3` |
| 5 | `BHS70008` | 1 | 9 | Yes | `53,620` | Yes | **PASS** | `c04ade28cfea` |

## 3.1 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `243200` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `5aaa36e73e604e60f23fb1d1ed5c5a81cd546307b2ccada626a73b67cae716db`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Constellation | - | `307` |
| 2 | The Mouth | Sly Joker | - | `616` |
| 3 | The Mark | - | - | `2,400` |
| 4 | The Goad | Raised Fist, Golden Joker, Delayed Gratification | - | `5,740` |
| 5 | The Hook | Even Steven, Ancient Joker, Blueprint, Photograph | - | `17,424` |
| 6 | The Arm | Reserved Parking, Acrobat | - | `29,017` |
| 7 | The Wheel | Dusk | - | `34,025` |
| 8 | Amber Acorn | - | - | `243,200` |

### Peak-Hand Turn Snapshot (Turn `245`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `190.0 x 1280.0000000000007 = 243200`
- **Jokers:** `Dusk, Ancient Joker, Constellation, Blueprint, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 1 Discards: 0 HandSize: 7 | Score: 13,272/75,000 | BestHand: 58,368
ACTIVE BLIND: Big Blind (75,000)
JOKERS (5/5):
  [0] Dusk - Retrigger all played cards in final hand of round [sell:$2]
  [1] Ancient Joker [Foil] (target:Spades) - Each played card of active suit gives X1.5 Mult when scored [sell:$5]
  [2] Constellation (now:x2.5M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (7): [0] JD(Glass) | [1] AD | [2] QD | [3] JC | [4] 7S | [5] 5D | [6] 3D
DECK (15/51 left): S:3 H:4 C:5 D:3 | Ranks: A:1 K:1 Q:2 J:1 10:3 8:1 7:1 6:1 4:2 3:1 2:1
DECK MODS: Enh:Steel:1 | Special:[Steel Q:1]
HAND LEVELS: Pair Lv7(100x8,p:48), Two Pair Lv3(60x4,p:3), Four of a Kind Lv3(120x13,p:1), Straight Lv2(60x7,p:6), High Card Lv2(15x2,p:1), Full House Lv1(40x4,p:4), Flush Lv1(35x4,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Pair
LAST PLAY: Pair (154 x 20.0 = 3,080)
HUD: selecting_hand | A8 | $3 | H:1 D:0 | 13,272/75,000 | Boss:Amber Acorn | Jokers:Dusk,Ancient Joker,Constellation,Blueprint,Photograph
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70019` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `184110` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `ec642a7f04109b25c1c537ae02c8581a0dff0e8b65e8aee0362512eac8fdd24d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Burnt Joker, Reserved Parking | - | `308` |
| 2 | The Arm | Shoot the Moon, Card Sharp, Hanging Chad | - | `4,332` |
| 3 | The Water | - | - | `8,640` |
| 4 | The Mouth | Sock and Buskin | Grabber | `13,110` |
| 5 | The Wall | - | Paint Brush | `184,110` |
| 6 | The Head | - | - | `58,900` |
| 7 | The Club | Mime | - | `53,568` |

### Peak-Hand Turn Snapshot (Turn `139`, Ante `5`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Pair` -> `190.0 x 969.0 = 184110`
- **Jokers:** `Burnt Joker, Shoot the Moon, Hanging Chad, Sock and Buskin, Card Sharp`
- **Vouchers:** `Grabber, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 43,848/44,000 | BestHand: 58,900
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
HAND LEVELS: Pair Lv9(130x10,p:21), High Card Lv7(65x7,p:5), Two Pair Lv3(60x4,p:4), Flush Lv3(65x8,p:1), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (170 x 108 = 18,360)
HUD: selecting_hand | A5 | $1 | H:2 D:0 | 43,848/44,000 | Boss:The Wall | Jokers:Burnt Joker,Shoot the Moon,Hanging Chad,Sock and Buskin,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `112711` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `f19964ddf05b01f3ce58e796a018d46a600666fe83b70c853be0e4f1c1f1da0d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Walkie Talkie, Ice Cream | - | `672` |
| 2 | The Head | Chaos the Clown, Half Joker, Constellation | - | `4,620` |
| 3 | The Hook | Brainstorm | - | `7,424` |
| 4 | The Goad | Cloud 9, Wee Joker, Sock and Buskin | - | `5,845` |
| 5 | The Eye | - | - | `11,627` |
| 6 | The Window | Blackboard, Card Sharp | - | `21,481` |
| 7 | The Ox | - | - | `72,662` |
| 8 | Amber Acorn | Faceless Joker | - | `112,711` |

### Peak-Hand Turn Snapshot (Turn `213`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `115.0 x 980.1000000000012 = 112711`
- **Jokers:** `Constellation, Sock and Buskin, Blackboard, Card Sharp, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $5 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 33,323/75,000 | BestHand: 72,662
ACTIVE BLIND: Big Blind (75,000)
JOKERS (5/5):
  [0] Constellation (now:x3.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [1] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [2] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Pluto:
  [0] Neptune - Level up Straight Flush (+40 Chips, +4 Mult) (targets:0) [sell:$1]
HAND (8): [0] KD | [1] QD | [2] 10S | [3] 8S | [4] 7S | [5] 7C | [6] 5S | [7] 2H
DECK (38/51 left): S:8 H:10 C:12 D:8 | Ranks: A:3 K:3 Q:3 J:4 10:3 9:4 8:3 7:1 6:3 5:2 4:4 3:3 2:2
DECK MODS: Enh:Steel:2 | Seals:RedSeal:2 | Special:[RedSeal K:1,Steel 10:1,RedSeal Q:1,Steel A:1]
HAND LEVELS: High Card Lv10(95x10,p:26), Flush Lv6(110x14,p:3), Two Pair Lv5(100x6,p:8), Full House Lv4(115x10,p:3), Three of a Kind Lv4(90x9,p:3), Straight Lv4(120x13,p:0), Pair Lv3(40x4,p:2), Four of a Kind Lv3(120x13,p:0) | MostPlayed:High Card
LAST PLAY: High Card (102 x 326.7 = 33,323)
HUD: selecting_hand | A8 | $5 | H:3 D:4 | 33,323/75,000 | Boss:Amber Acorn | Jokers:Constellation,Sock and Buskin,Blackboard,Card Sharp,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `96768` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `89cc0a1f4ba315be27496061e39b8346f45ce2342369f4061b3b835237447ab1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `800` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,230` |
| 3 | The Hook | Egg | - | `4,968` |
| 4 | The Wheel | Hit the Road | - | `5,082` |
| 5 | The Arm | Card Sharp, Blueprint, Trading Card | - | `57,600` |
| 6 | The House | Mime | - | `82,080` |
| 7 | The Psychic | Hanging Chad | - | `96,768` |
| 8 | Crimson Heart | - | - | `81,180` |

### Peak-Hand Turn Snapshot (Turn `173`, Ante `7`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Two Pair` -> `168.0 x 576.0 = 96768`
- **Jokers:** `Spare Trousers, Supernova, Mime, Blueprint, Card Sharp`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 12,810/35,000 | BestHand: 82,080
ACTIVE BLIND: Small Blind (35,000)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+38M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Mime - Retrigger all card held in hand abilities [sell:$2]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Neptune:
  [0] The Sun - Converts 1-3 selected cards to Hearts (targets:1-3) [sell:$1]
HAND (8): [0] QC(Lucky) | [1] 9D | [2] 8D | [3] 6S | [4] 6H | [5] 5H | [6] 3S | [7] 3D
DECK (38/51 left): S:9 H:10 C:10 D:9 | Ranks: A:3 K:3 Q:3 J:2 10:4 9:3 8:3 7:4 6:2 5:1 4:4 3:2 2:4
DECK MODS: Enh:Glass:1,Bonus:1 | Special:[Glass A:1,Bonus J:1]
HAND LEVELS: Flush Lv6(110x14,p:3), Two Pair Lv5(100x6,p:17), Pair Lv4(55x5,p:4), High Card Lv3(25x3,p:2), Straight Lv2(60x7,p:3), Full House Lv2(65x6,p:2), Four of a Kind Lv2(90x10,p:0), Straight Flush Lv2(140x12,p:0) | MostPlayed:Two Pair
LAST PLAY: Two Pair (210 x 61 = 12,810)
HUD: selecting_hand | A7 | $4 | H:3 D:4 | 12,810/35,000 | Boss:The Psychic | Jokers:Spare Trousers,Supernova,Mime,Blueprint,Card Sharp
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,3,4,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `53620` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `c04ade28cfeab30a204e6b95d00f9a8cafb445daa728aa23aad6757a89b221bb`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Odd Todd, Abstract Joker | - | `1,240` |
| 2 | The House | Hologram | - | `3,136` |
| 3 | The Tooth | Half Joker | - | `9,240` |
| 4 | The Water | Onyx Agate | - | `9,187` |
| 5 | The Pillar | - | - | `9,360` |
| 6 | The Fish | Sock and Buskin, Blueprint | - | `26,089` |
| 7 | The Serpent | - | Grabber | `39,947` |
| 8 | Cerulean Bell | Mail-In Rebate | - | `53,620` |
| 9 | - | - | - | `41,200` |

### Peak-Hand Turn Snapshot (Turn `173`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `93.0 x 576.5625 = 53620`
- **Jokers:** `Abstract Joker, Half Joker, Sock and Buskin, Blueprint, Hologram`
- **Vouchers:** `Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R21 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 38,812/50,000 | BestHand: 39,947
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (1): Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Hologram (now:x3.75M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Uranus:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Moon - Converts 1-3 selected cards to Clubs (targets:1-3) [sell:$1]
HAND (8): [0] AS(Lucky) | [1] AC(Bonus) | [2] AD(Glass) | [3] 7C | [4] 7D | [5] 6D | [6] 5S | [7] 3S
DECK (49/62 left): S:15 H:12 C:10 D:12 | Ranks: A:4 K:6 Q:4 J:2 10:5 9:3 8:4 7:2 6:3 5:4 4:4 3:3 2:5
DECK MODS: Enh:Mult:1,Bonus:1,Steel:1,Lucky:1 | Ed:Foil:1 | Special:[Mult A:1,Bonus 4:1,Steel A:1,Lucky K:1]
HAND LEVELS: High Card Lv5(45x5,p:15), Two Pair Lv4(80x5,p:11), Flush Lv3(65x8,p:2), Pair Lv2(25x3,p:6), Straight Flush Lv2(140x12,p:1), Three of a Kind Lv1(30x3,p:3), Straight Lv1(30x4,p:2), Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (138 x 281.2 = 38,812)
HUD: selecting_hand | A8 | $3 | H:4 D:4 | 38,812/50,000 | Boss:Cerulean Bell | Jokers:Abstract Joker,Half Joker,Sock and Buskin,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```


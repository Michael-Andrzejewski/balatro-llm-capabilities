# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v2_black10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `5.902400e+3` (log10: `3.771`)
- **Geometric Mean Best Hand:** `4.176475e+3` (mean log10: `3.621`)
- **Max Best Hand:** `15576` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `3.60` | **Max Ante:** `6`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS85007` | 4 | 6 | No | `15,576` | Yes | **PASS** | `8be5cc8e5bfc` |
| 2 | `BHS85009` | 4 | 5 | No | `11,236` | Yes | **PASS** | `94b38ad9028e` |
| 3 | `BHS85006` | 4 | 3 | No | `7,128` | Yes | **PASS** | `71ee6233c40f` |
| 4 | `BHS85000` | 4 | 4 | No | `7,072` | Yes | **PASS** | `b98894cf59d3` |
| 5 | `BHS85008` | 4 | 4 | No | `6,868` | Yes | **PASS** | `e48cf52ac0af` |

## 3.1 Run Detail: Seed `BHS85007` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `15576` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `8be5cc8e5bfc33457c902615e19a341e021d9d39a248325acb6967b0338cc4e1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Cloud 9 | - | `316` |
| 2 | The Pillar | Green Joker, Sly Joker, Raised Fist, Gros Michel | - | `2,730` |
| 3 | The Manacle | Scary Face | - | `4,320` |
| 4 | The Window | Blue Joker | - | `10,340` |
| 5 | The Arm | - | - | `14,700` |
| 6 | - | - | - | `15,576` |

### Peak-Hand Turn Snapshot (Turn `143`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `264.0 x 59.0 = 15576`
- **Jokers:** `Cloud 9, Green Joker, Raised Fist, Scary Face, Blue Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $25 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 7,102/36,000 | BestHand: 14,700
ACTIVE BLIND: Small Blind (36,000)
JOKERS (5/5):
  [0] Cloud 9 [Eternal] - Earn $1 for each 9 in full deck at end of round [sell:$3]
  [1] Green Joker (now:+29M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Raised Fist [Eternal] - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [3] Scary Face - Played face cards give +30 Chips when scored [sell:$2]
  [4] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] KS(RedSeal) | [1] KH(Glass) | [2] KC | [3] QS(Steel) | [4] QH | [5] 10S | [6] 8D | [7] 7C
DECK (37/50 left): S:8 H:9 C:9 D:11 | Ranks: A:2 K:2 Q:2 J:4 10:2 9:3 8:3 7:3 6:4 5:2 4:3 3:4 2:3
DECK MODS: Enh:Gold:1 | Special:[Gold A:1]
HAND LEVELS: Flush Lv4(80x10,p:1), High Card Lv4(35x4,p:1), Pair Lv3(40x4,p:18), Two Pair Lv1(20x2,p:6), Full House Lv1(40x4,p:4), Three of a Kind Lv1(30x3,p:4), Straight Lv1(30x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (134 x 53 = 7,102)
HUD: selecting_hand | A6 | $25 | H:3 D:4 | 7,102/36,000 | Boss:The Eye | Jokers:Cloud 9,Green Joker,Raised Fist,Scary Face,Blue Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS85009` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `11236` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `94b38ad9028e7746a396607c97151f68fc4b872915767122e636ac4edc7e051d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | DNA | - | `480` |
| 2 | The Wheel | Green Joker, Droll Joker, Shoot the Moon, Business Card | - | `1,512` |
| 3 | The House | Riff-raff | - | `2,975` |
| 4 | The Mark | Abstract Joker, Bull | - | `11,236` |
| 5 | - | Mystic Summit | - | `5,185` |

### Peak-Hand Turn Snapshot (Turn `79`, Ante `4`)
- **Blind:** `The Mark` (`bl_mark`) | **Score Breakdown:** `Four of a Kind` -> `212.0 x 53.0 = 11236`
- **Jokers:** `DNA, Green Joker, Shoot the Moon, Business Card, Abstract Joker, Bull`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R12 | PHASE: selecting_hand
Money: $26 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 8,372/16,000 | BestHand: 8,541
ACTIVE BLIND: The Mark (16,000): All face cards are drawn face down
JOKERS (6/6):
  [0] DNA [Foil Eternal] - If first hand of round is 1 card, add permanent copy to deck and draw it [sell:$5]
  [1] Green Joker (now:+11M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Shoot the Moon [Eternal] - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Business Card [Neg] - Played face cards have 1 in 2 chance to give $2 when scored [sell:$4]
  [4] Abstract Joker [Eternal] - +3 Mult for each Joker card [sell:$2]
  [5] Bull - +2 Chips for each $1 you have [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (8): [0] ?? | [1] ?? | [2] 10S | [3] 5S | [4] 5H | [5] 5C | [6] 5D | [7] 2D
DECK (27/56 left): S:7 H:6 C:8 D:6 | Ranks: A:3 K:4 Q:2 J:2 10:1 9:2 8:2 7:2 6:2 4:3 3:2 2:2
DECK MODS: Enh:Glass:1 | Special:[Glass A:1]
HAND LEVELS: Pair Lv2(25x3,p:5), Four of a Kind Lv2(90x10,p:0), High Card Lv1(5x1,p:8), Full House Lv1(40x4,p:4), Two Pair Lv1(20x2,p:3), Flush Lv1(35x4,p:2), Straight Lv1(30x4,p:2) | MostPlayed:High Card
LAST PLAY: High Card (117 x 30 = 3,510) +$2
HUD: selecting_hand | A4 | $26 | H:2 D:0 | 8,372/16,000 | Boss:The Mark | Jokers:DNA,Green Joker,Shoot the Moon,Business Card,Abstract Joker,Bull
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[1, 3, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[3,4,5,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS85006` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `7128` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `71ee6233c40fe3ac4223d77678c8df685f5a2a2851e73b0005f8ab2c2d617718`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Shoot the Moon | - | `728` |
| 2 | The House | Popcorn, Business Card, Card Sharp | - | `3,520` |
| 3 | The Eye | Castle, Supernova | - | `7,128` |

### Peak-Hand Turn Snapshot (Turn `34`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `66.0 x 108.0 = 7128`
- **Jokers:** `Shoot the Moon, Popcorn, Business Card, Card Sharp, Castle`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 1,886/2,600 | BestHand: 3,520
ACTIVE BLIND: Small Blind (2,600)
JOKERS (5/5):
  [0] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [1] Popcorn [Foil] (now:+8M) - +20 Mult, -4 Mult per round played [sell:$3]
  [2] Business Card - Played face cards have 1 in 2 chance to give $2 when scored [sell:$2]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Castle [Eternal] (target:Clubs) - Gains +3 Chips per discarded card of active suit [sell:$3]
CONSUMABLES (0/2): none
HAND (8): [0] QH | [1] QC | [2] 10C | [3] 7C | [4] 4H | [5] 3S | [6] 3H | [7] 3D
DECK (44/54 left): S:11 H:12 C:9 D:12 | Ranks: A:2 K:4 Q:4 J:4 10:3 9:4 8:4 7:3 6:4 5:4 4:3 3:1 2:4
HAND LEVELS: Pair Lv1(10x2,p:4), Straight Lv1(30x4,p:2), Four of a Kind Lv1(60x7,p:1), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Pair
LAST PLAY: Pair (82 x 23 = 1,886)
HUD: selecting_hand | A3 | $15 | H:3 D:4 | 1,886/2,600 | Boss:The Eye | Jokers:Shoot the Moon,Popcorn,Business Card,Card Sharp,Castle
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[5,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS85000` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `7072` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `b98894cf59d32f3c7cc0c64894dbf0b8b4504e4cc2aa88175c6036af312e595d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Showman | - | `648` |
| 2 | The Head | Shoot the Moon, Fortune Teller | - | `1,944` |
| 3 | The Club | Certificate, Trading Card, Mystic Summit | - | `6,380` |
| 4 | The Wall | Ramen, Blue Joker | - | `7,072` |

### Peak-Hand Turn Snapshot (Turn `91`, Ante `4`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Straight` -> `134.0 x 52.779999999999994 = 7072`
- **Jokers:** `Showman, Trading Card, Mystic Summit, Ramen, Blue Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R12 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/32,000 | BestHand: 6,380
ACTIVE BLIND: The Wall (32,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Showman [Holo Eternal] - Joker, Tarot, Planet, and Spectral cards may appear multiple times [sell:$4]
  [1] Trading Card - If first discard of round is 1 card, destroy it and earn $3 [sell:$3]
  [2] Mystic Summit - +15 Mult when 0 discards remaining [sell:$2]
  [3] Ramen (now:x1.82M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [4] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Strength: none
HAND (8): [0] 10D | [1] 9D | [2] 8S | [3] 7S | [4] 6C | [5] 5S | [6] 5D | [7] 4S
DECK (32/53 left): S:6 H:10 C:8 D:8 | Ranks: A:3 K:3 Q:2 J:3 10:2 9:1 8:3 7:1 6:2 5:2 4:4 3:2 2:4
DECK MODS: Seals:GoldSeal:1 | Special:[GoldSeal 4:1]
HAND LEVELS: Flush Lv3(65x8,p:6), High Card Lv3(25x3,p:4), Two Pair Lv2(40x3,p:6), Pair Lv2(25x3,p:4), Full House Lv1(40x4,p:2), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Flush
LAST PLAY: High Card (106 x 25.3 = 2,687)
HUD: selecting_hand | A4 | $17 | H:4 D:0 | 0/32,000 | Boss:The Wall | Jokers:Showman,Trading Card,Mystic Summit,Ramen,Blue Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS85008` (Stake 4)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6868` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `e48cf52ac0af9091caa61bf0b4a2e123c32965b20e9b5f118c3e9dfdf917953c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Arrowhead | - | `508` |
| 2 | The Fish | Wrathful Joker, Square Joker, Lusty Joker | - | `6,175` |
| 3 | The Club | Spare Trousers, Scary Face | - | `3,078` |
| 4 | The Psychic | Hanging Chad, Photograph | - | `6,868` |

### Peak-Hand Turn Snapshot (Turn `82`, Ante `4`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Three of a Kind` -> `404.0 x 17.0 = 6868`
- **Jokers:** `Arrowhead, Square Joker, Spare Trousers, Scary Face, Hanging Chad`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Black Stake | Ante 4 R11 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/12,000 | BestHand: 6,175
ACTIVE BLIND: Big Blind (12,000)
JOKERS (5/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Square Joker [Eternal] (now:+24C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$2]
  [2] Spare Trousers (now:+14M) - Gains +2 Mult if played hand contains a Two Pair [sell:$3]
  [3] Scary Face [Eternal] - Played face cards give +30 Chips when scored [sell:$2]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AS | [1] QS | [2] JS | [3] JC | [4] JD | [5] 4D | [6] 3S | [7] 2H
DECK (43/51 left): S:9 H:11 C:12 D:11 | Ranks: A:3 K:4 Q:3 J:1 10:4 9:3 8:4 7:4 6:4 5:4 4:3 3:3 2:3
HAND LEVELS: Flush Lv2(50x6,p:5), Two Pair Lv1(20x2,p:7), Full House Lv1(40x4,p:5), Straight Lv1(30x4,p:3), Pair Lv1(10x2,p:2), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Flush (149 x 20 = 2,980)
HUD: selecting_hand | A4 | $22 | H:4 D:4 | 0/12,000 | Boss:The Psychic | Jokers:Arrowhead,Square Joker,Spare Trousers,Scary Face,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[2, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```


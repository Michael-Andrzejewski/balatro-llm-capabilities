# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v2_gold10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.392400e+3` (log10: `3.379`)
- **Geometric Mean Best Hand:** `1.161873e+3` (mean log10: `3.065`)
- **Max Best Hand:** `11877` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `2.40` | **Max Ante:** `5`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS86008` | 8 | 5 | No | `11,877` | Yes | **PASS** | `1cfcc66ae8be` |
| 2 | `BHS86006` | 8 | 3 | No | `3,724` | Yes | **PASS** | `c3a50804402d` |
| 3 | `BHS86009` | 8 | 3 | No | `3,100` | Yes | **PASS** | `866ed4de1e82` |
| 4 | `BHS86002` | 8 | 2 | No | `1,500` | Yes | **PASS** | `2f2077f4bf1b` |
| 5 | `BHS86005` | 8 | 2 | No | `1,350` | Yes | **PASS** | `fb251b0eb980` |

## 3.1 Run Detail: Seed `BHS86008` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `11877` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `1cfcc66ae8be4ffd71cdaad3c2b5dc62dfbfc2a38b5d4a1129fc50f8dabcdee5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Arrowhead | - | `1,312` |
| 2 | The Wheel | Banner, Misprint | - | `4,056` |
| 3 | The Needle | Fortune Teller, Ride the Bus, Abstract Joker | - | `7,410` |
| 4 | The Flint | Scholar | - | `11,877` |
| 5 | - | - | - | `5,236` |

### Peak-Hand Turn Snapshot (Turn `86`, Ante `4`)
- **Blind:** `The Flint` (`bl_flint`) | **Score Breakdown:** `Two Pair` -> `321.0 x 37.0 = 11877`
- **Jokers:** `Arrowhead, Banner, Ride the Bus, Abstract Joker, Scholar`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 4 R12 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 2 Discards: 0 HandSize: 8 | Score: 4,394/18,000 | BestHand: 7,410
ACTIVE BLIND: The Flint (18,000): Base Chips and Mult are halved
JOKERS (5/5):
  [0] Arrowhead [Eternal] - Played Spades give +50 Chips when scored [sell:$3]
  [1] Banner - +30 Chips for each remaining discard [sell:$2]
  [2] Ride the Bus - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [3] Abstract Joker [Rental] - +3 Mult for each Joker card [sell:$1]
  [4] Scholar [Foil Rental] - Played Aces give +20 Chips and +4 Mult when scored [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: The World: none
HAND (8): [0] AS(RedSeal) | [1] AC | [2] QC(GoldSeal) | [3] QD | [4] JD(Steel) | [5] 4S | [6] 4D | [7] 2S
DECK (21/52 left): S:6 H:7 C:4 D:4 | Ranks: A:1 K:3 J:2 10:2 9:3 7:3 6:4 5:1 4:2
HAND LEVELS: Pair Lv2(25x3,p:8), Two Pair Lv2(40x3,p:4), Flush Lv2(50x6,p:2), Full House Lv1(40x4,p:3), High Card Lv1(5x1,p:2), Straight Lv1(30x4,p:2), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Pair (133 x 17 = 2,261)
HUD: selecting_hand | A4 | $4 | H:2 D:0 | 4,394/18,000 | Boss:The Flint | Jokers:Arrowhead,Banner,Ride the Bus,Abstract Joker,Scholar
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,6]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS86006` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3724` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `c3a50804402d7d2a37db52c6cd35fdbe9e88a0618c6560629269a590c413f259`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Scary Face, Wrathful Joker | - | `535` |
| 2 | The Wheel | Square Joker, Greedy Joker, Ice Cream | - | `3,724` |
| 3 | The House | - | - | `2,752` |

### Peak-Hand Turn Snapshot (Turn `32`, Ante `2`)
- **Blind:** `The Wheel` (`bl_wheel`) | **Score Breakdown:** `Flush` -> `196.0 x 19.0 = 3724`
- **Jokers:** `Scary Face, Wrathful Joker, Square Joker, Greedy Joker, Ice Cream`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 1 HandSize: 8 | Score: 1,216/2,000 | BestHand: 2,584
ACTIVE BLIND: The Wheel (2,000): 1 in 7 cards get drawn face down
JOKERS (5/5):
  [0] Scary Face [Perish:1] - Played face cards give +30 Chips when scored [sell:$2]
  [1] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
  [2] Square Joker [Rental] (now:+4C) - Gains +4 Chips if played hand has exactly 4 cards [sell:$1]
  [3] Greedy Joker - Played Diamonds give +3 Mult when scored [sell:$2]
  [4] Ice Cream [Perish:5] (now:+95C) - +100 Chips, -5 Chips per hand played [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] QD | [2] ?? | [3] 8D | [4] ?? | [5] 6D | [6] 5D | [7] 3D
DECK (34/52 left): S:9 H:11 C:7 D:7 | Ranks: A:2 K:4 Q:3 J:2 10:2 9:3 8:3 7:4 6:1 5:3 4:1 3:3 2:3
HAND LEVELS: Two Pair Lv1(20x2,p:4), Flush Lv1(35x4,p:3), Full House Lv1(40x4,p:1), High Card Lv1(5x1,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (152 x 8 = 1,216)
HUD: selecting_hand | A2 | $3 | H:3 D:1 | 1,216/2,000 | Boss:The Wheel | Jokers:Scary Face,Wrathful Joker,Square Joker,Greedy Joker,Ice Cream
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,3,5,6,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS86009` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3100` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `866ed4de1e82497decf50913100d3bcb7d54d654ea6fd764dbff8a6df3bf5d11`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Supernova, Arrowhead | - | `905` |
| 2 | The Needle | Shoot the Moon, Smiley Face | - | `2,337` |
| 3 | - | - | - | `3,100` |

### Peak-Hand Turn Snapshot (Turn `31`, Ante `3`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `124.0 x 25.0 = 3100`
- **Jokers:** `Supernova, Arrowhead, Shoot the Moon, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 3 R7 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 3 Discards: 3 HandSize: 8 | Score: 2,448/3,200 | BestHand: 2,448
ACTIVE BLIND: Small Blind (3,200)
JOKERS (4/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Arrowhead [Perish:1 Rental] - Played Spades give +50 Chips when scored [sell:$1]
  [2] Shoot the Moon [Eternal Rental] - Each Queen held in hand gives +13 Mult [sell:$1]
  [3] Smiley Face [Perish:4 Rental] - Played face cards give +5 Mult when scored [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] QH | [1] JD | [2] 10C | [3] 9C | [4] 8S | [5] 7C | [6] 6D | [7] 4C
DECK (40/52 left): S:10 H:11 C:9 D:10 | Ranks: A:4 K:4 Q:3 J:3 10:1 9:3 8:3 7:3 6:3 5:4 4:3 3:4 2:2
HAND LEVELS: Flush Lv1(35x4,p:3), High Card Lv1(5x1,p:2), Straight Lv1(30x4,p:2), Two Pair Lv1(20x2,p:2) | MostPlayed:Flush
LAST PLAY: Two Pair (144 x 17 = 2,448)
HUD: selecting_hand | A3 | $3 | H:3 D:3 | 2,448/3,200 | Boss:The Pillar | Jokers:Supernova,Arrowhead,Shoot the Moon,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS86002` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1500` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `2f2077f4bf1b44643f266442880d1f561cbf525d9d580b235900cd0a784f4309`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Ice Cream | - | `625` |
| 2 | The Flint | Brainstorm, Superposition | - | `1,500` |

### Peak-Hand Turn Snapshot (Turn `18`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `250.0 x 6.0 = 1500`
- **Jokers:** `Ice Cream, Brainstorm`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R3 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 0/1,000 | BestHand: 625
ACTIVE BLIND: Small Blind (1,000)
JOKERS (2/5):
  [0] Ice Cream [Poly] (now:+90C) - +100 Chips, -5 Chips per hand played [sell:$5]
  [1] Brainstorm [Perish:5 Rental] - Copies ability of leftmost Joker [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] AD | [1] 10D | [2] 9C | [3] 8H | [4] 7D | [5] 6H | [6] 3C | [7] 3D
DECK (40/52 left): S:12 H:10 C:9 D:9 | Ranks: A:3 K:4 Q:4 J:4 10:2 9:3 8:2 7:2 6:3 5:4 4:4 3:2 2:3
HAND LEVELS: Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1), Two Pair Lv1(20x2,p:1) | MostPlayed:Three of a Kind
LAST PLAY: Three of a Kind (139 x 4.5 = 625)
HUD: selecting_hand | A2 | $12 | H:4 D:2 | 0/1,000 | Boss:The Flint | Jokers:Ice Cream,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS86005` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1350` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `fb251b0eb98037b571afa8a64e55b5320e379571049a45916fc74a9533f7881d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Droll Joker, Green Joker | - | `1,170` |
| 2 | The Wall | Constellation, Bloodstone | - | `1,350` |

### Peak-Hand Turn Snapshot (Turn `32`, Ante `2`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Flush` -> `75.0 x 18.0 = 1350`
- **Jokers:** `Droll Joker, Green Joker, Constellation, Bloodstone`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/4,000 | BestHand: 1,296
ACTIVE BLIND: The Wall (4,000): Extra large blind (4x)
JOKERS (4/5):
  [0] Droll Joker [Perish:1] - +10 Mult if played hand contains a Flush [sell:$2]
  [1] Green Joker (now:+3M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Constellation [Eternal] - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [3] Bloodstone [Perish:5] - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AD | [1] QD | [2] 10D | [3] 6C | [4] 5D | [5] 4D | [6] 2C | [7] 2D
DECK (36/52 left): S:11 H:11 C:7 D:7 | Ranks: A:3 K:3 Q:3 J:3 10:2 9:4 8:2 7:4 6:3 5:1 4:3 3:4 2:1
HAND LEVELS: Two Pair Lv2(40x3,p:1), Flush Lv1(35x4,p:3), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2), Straight Lv1(30x4,p:1) | MostPlayed:Flush
LAST PLAY: Two Pair (64 x 8 = 512)
HUD: selecting_hand | A2 | $7 | H:4 D:1 | 0/4,000 | Boss:The Wall | Jokers:Droll Joker,Green Joker,Constellation,Bloodstone
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```


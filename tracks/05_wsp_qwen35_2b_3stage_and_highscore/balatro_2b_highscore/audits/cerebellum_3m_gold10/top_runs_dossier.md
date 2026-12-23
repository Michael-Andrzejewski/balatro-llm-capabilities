# Overseer-AI Compliance & High-Score Dossier: `cerebellum_3m_gold10`

## 1. Suite Compliance Summary

- **Seeds Audited:** `10`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.595800e+3` (log10: `3.203`)
- **Geometric Mean Best Hand:** `1.343511e+3` (mean log10: `3.128`)
- **Max Best Hand:** `3591` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/10) | **Mean Ante:** `2.20` | **Max Ante:** `3`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS86009` | 8 | 3 | No | `3,591` | Yes | **PASS** | `6ef07355fe6e` |
| 2 | `BHS86000` | 8 | 2 | No | `2,720` | Yes | **PASS** | `2a7d509b746d` |
| 3 | `BHS86004` | 8 | 3 | No | `2,225` | Yes | **PASS** | `881babd3c05a` |
| 4 | `BHS86005` | 8 | 2 | No | `1,444` | Yes | **PASS** | `4dc6d92e9e19` |
| 5 | `BHS86006` | 8 | 2 | No | `1,386` | Yes | **PASS** | `93f38ce0eb74` |

## 3.1 Run Detail: Seed `BHS86009` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3591` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `6ef07355fe6e887097081b50733ca095f5bf37c24b8ef20c0cda016230d72dac`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Supernova, Arrowhead | - | `474` |
| 2 | The Needle | Popcorn, Smiley Face | - | `3,591` |
| 3 | - | Fortune Teller | - | `3,429` |

### Peak-Hand Turn Snapshot (Turn `22`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight Flush` -> `399.0 x 9.0 = 3591`
- **Jokers:** `Supernova, Arrowhead`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $10 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 240/1,000 | BestHand: 474
ACTIVE BLIND: Small Blind (1,000)
JOKERS (2/5):
  [0] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Arrowhead [Perish:4 Rental] - Played Spades give +50 Chips when scored [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] KS | [1] QS | [2] JS | [3] 10S | [4] 9S | [5] 8D | [6] 4S | [7] 3C
DECK (27/52 left): S:6 H:8 C:7 D:6 | Ranks: A:2 K:3 J:2 10:1 9:2 8:2 7:2 6:4 5:4 4:1 3:2 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:3), Flush Lv1(35x4,p:2), Pair Lv1(10x2,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Three of a Kind (60 x 4 = 240)
HUD: selecting_hand | A2 | $10 | H:3 D:0 | 240/1,000 | Boss:The Needle | Jokers:Supernova,Arrowhead
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS86000` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2720` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `2a7d509b746d9293607f4cf3f5f1a79e33e9263f887f77a5b6d59cf3f283915c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Brainstorm, Crafty Joker | - | `648` |
| 2 | The Fish | Shoot the Moon, Photograph | - | `2,720` |

### Peak-Hand Turn Snapshot (Turn `25`, Ante `2`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `160.0 x 17.0 = 2720`
- **Jokers:** `Brainstorm, Crafty Joker, Shoot the Moon, Photograph`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R4 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 3 Discards: 2 HandSize: 8 | Score: 768/1,000 | BestHand: 768
ACTIVE BLIND: Small Blind (1,000)
JOKERS (4/5):
  [0] Brainstorm - Copies ability of leftmost Joker [sell:$5]
  [1] Crafty Joker [Eternal Rental] - +80 Chips if played hand contains a Flush [sell:$1]
  [2] Shoot the Moon [Perish:5] - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Photograph [Rental] - First played face card gives X2 Mult when scored [sell:$1]
CONSUMABLES (0/2): none
HAND (8): [0] AC | [1] QS | [2] 10C | [3] 9C | [4] 8C | [5] 7H | [6] 7C | [7] 2C
DECK (37/52 left): S:10 H:9 C:6 D:12 | Ranks: A:3 K:4 Q:2 J:4 10:3 9:2 8:3 7:2 6:1 5:3 4:4 3:3 2:3
HAND LEVELS: Three of a Kind Lv1(30x3,p:3), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Three of a Kind
LAST PLAY: Three of a Kind (48 x 16 = 768)
HUD: selecting_hand | A2 | $1 | H:3 D:2 | 768/1,000 | Boss:The Fish | Jokers:Brainstorm,Crafty Joker,Shoot the Moon,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,6]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS86004` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `2225` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `881babd3c05a53553dcb8fdf1e38ed5d8b6826ae85bb096d49414d557968ab00`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Driver's License, Supernova | - | `576` |
| 2 | The Hook | Hologram | - | `1,120` |
| 3 | The Pillar | Superposition, Joker | - | `2,225` |

### Peak-Hand Turn Snapshot (Turn `55`, Ante `3`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `89.0 x 25.0 = 2225`
- **Jokers:** `Supernova, Driver's License, Hologram, Superposition, Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 3 R8 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/4,800 | BestHand: 1,660
ACTIVE BLIND: Big Blind (4,800)
JOKERS (5/5):
  [0] Supernova [Eternal] - Adds times poker hand was played this run to Mult [sell:$2]
  [1] Driver's License [Poly Perish:0 DEBUFF] - X3 Mult if at least 16 Enhanced cards in full deck [sell:$6]
  [2] Hologram - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Superposition [Holo Eternal] - Create a Tarot if poker hand contains an Ace and a Straight [sell:$3]
  [4] Joker [Eternal Rental] - +4 Mult [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Jupiter: none
HAND (8): [0] AD | [1] JD | [2] 10D | [3] 5S | [4] 5D | [5] 3C | [6] 3D | [7] 2C
DECK (44/52 left): S:12 H:13 C:11 D:8 | Ranks: A:3 K:4 Q:4 J:3 10:3 9:4 8:4 7:4 6:4 5:2 4:4 3:2 2:3
HAND LEVELS: Pair Lv2(25x3,p:6), Flush Lv2(50x6,p:4), Full House Lv1(40x4,p:4), Two Pair Lv1(20x2,p:2), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (45 x 19 = 855)
HUD: selecting_hand | A3 | $0 | H:4 D:3 | 0/4,800 | Boss:The Pillar | Jokers:Supernova,Driver's License,Hologram,Superposition,Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS86005` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1444` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `4dc6d92e9e19c959efc30c54872f167ff864927438eec262ccfe6e3a350b5255`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Droll Joker, Green Joker | - | `924` |
| 2 | The Wall | Constellation, Bloodstone, Clever Joker | - | `1,444` |

### Peak-Hand Turn Snapshot (Turn `34`, Ante `2`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `Flush` -> `76.0 x 19.0 = 1444`
- **Jokers:** `Droll Joker, Green Joker, Constellation, Bloodstone, Clever Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/4,000 | BestHand: 1,440
ACTIVE BLIND: The Wall (4,000): Extra large blind (4x)
JOKERS (5/5):
  [0] Droll Joker [Perish:1] - +10 Mult if played hand contains a Flush [sell:$2]
  [1] Green Joker (now:+4M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Constellation [Eternal] - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [3] Bloodstone [Perish:5] - 1 in 2 chance for played Hearts to give X1.5 Mult when scored [sell:$3]
  [4] Clever Joker - +80 Chips if played hand contains a Two Pair [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Hermit: none
HAND (8): [0] AS | [1] AD | [2] QD | [3] 10D | [4] 7D | [5] 4S | [6] 3D | [7] 2D
DECK (32/52 left): S:9 H:11 C:7 D:5 | Ranks: A:2 K:3 Q:3 J:3 10:2 9:4 8:2 7:3 6:3 5:1 4:2 3:3 2:1
HAND LEVELS: Two Pair Lv1(20x2,p:4), Pair Lv1(10x2,p:3), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Two Pair (44 x 9 = 396)
HUD: selecting_hand | A2 | $7 | H:4 D:0 | 0/4,000 | Boss:The Wall | Jokers:Droll Joker,Green Joker,Constellation,Bloodstone,Clever Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,6]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS86006` (Stake 8)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1386` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `93f38ce0eb745b3ef1a469b34a302742dcba45ed5b220f0fe6e0a70003bd4050`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Scary Face, Wrathful Joker | - | `535` |
| 2 | The Wheel | Square Joker, Greedy Joker | - | `1,386` |

### Peak-Hand Turn Snapshot (Turn `28`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `126.0 x 11.0 = 1386`
- **Jokers:** `Scary Face, Wrathful Joker, Square Joker, Greedy Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | Gold Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 1,248/1,500 | BestHand: 1,248
ACTIVE BLIND: Big Blind (1,500)
JOKERS (4/5):
  [0] Scary Face [Perish:2] - Played face cards give +30 Chips when scored [sell:$2]
  [1] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
  [2] Square Joker [Rental] - Gains +4 Chips if played hand has exactly 4 cards [sell:$1]
  [3] Greedy Joker - Played Diamonds give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2): none
HAND (8): [0] AH | [1] AD | [2] KS | [3] KD | [4] QD | [5] JH | [6] 5S | [7] 2S
DECK (27/52 left): S:6 H:9 C:7 D:5 | Ranks: A:2 K:1 Q:2 J:3 10:1 9:2 8:2 7:4 6:2 5:2 4:1 3:3 2:2
HAND LEVELS: Two Pair Lv1(20x2,p:3), Flush Lv1(35x4,p:2), Full House Lv1(40x4,p:2), Pair Lv1(10x2,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Full House (78 x 16 = 1,248)
HUD: selecting_hand | A2 | $4 | H:3 D:0 | 1,248/1,500 | Boss:The Wheel | Jokers:Scary Face,Wrathful Joker,Square Joker,Greedy Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `c11_cfdpo_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.177550e+3` (log10: `3.071`)
- **Geometric Mean Best Hand:** `2.901007e+2` (mean log10: `2.463`)
- **Max Best Hand:** `8835` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.65` | **Max Ante:** `5`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70004` | 1 | 4 | No | `8,835` | Yes | **PASS** | `85782c6f6fda` |
| 2 | `BHS70016` | 1 | 5 | No | `6,308` | Yes | **PASS** | `d96335698136` |
| 3 | `BHS70017` | 1 | 4 | No | `3,570` | Yes | **PASS** | `5723bcf1ec1c` |
| 4 | `BHS70018` | 1 | 3 | No | `1,701` | Yes | **PASS** | `5b76ed71a679` |
| 5 | `BHS70015` | 1 | 2 | No | `728` | Yes | **PASS** | `8f2279655999` |

## 3.1 Run Detail: Seed `BHS70004` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `8835` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `85782c6f6fdab1b71e94bc2827b89ba6e341e4b00ef188eb95b37932174b409d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Scholar, Abstract Joker, Shoot the Moon | - | `396` |
| 2 | The Goad | Even Steven, Scary Face | - | `4,563` |
| 3 | The Psychic | - | - | `4,050` |
| 4 | The Club | - | - | `8,835` |

### Peak-Hand Turn Snapshot (Turn `93`, Ante `4`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Three of a Kind` -> `190.0 x 46.5 = 8835`
- **Jokers:** `Scholar, Abstract Joker, Shoot the Moon, Even Steven, Scary Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R10 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 7 | Score: 0/5,000 | BestHand: 4,563
ACTIVE BLIND: Small Blind (5,000)
JOKERS (5/5):
  [0] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [1] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [2] Shoot the Moon - Each Queen held in hand gives +13 Mult [sell:$2]
  [3] Even Steven - Played even cards (10,8,6,4,2) give +4 Mult when scored [sell:$2]
  [4] Scary Face [Poly] - Played face cards give +30 Chips when scored [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: The Hanged Man: none
HAND (7): [0] KS | [1] KH(RedSeal) | [2] KD | [3] QD | [4] 4H | [5] 4C | [6] 4D
DECK (25/50 left): S:6 H:6 C:8 D:5 | Ranks: A:1 K:1 Q:1 J:2 10:1 9:2 8:3 7:3 6:1 5:1 4:5 3:2 2:2
HAND LEVELS: Pair Lv1(10x2,p:8), High Card Lv1(5x1,p:4), Two Pair Lv1(20x2,p:2), Flush Lv1(35x4,p:1), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (130 x 25.5 = 3,315)
HUD: selecting_hand | A4 | $4 | H:4 D:0 | 0/5,000 | Boss:The Club | Jokers:Scholar,Abstract Joker,Shoot the Moon,Even Steven,Scary Face
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `6308` | **Final Ante:** `5` | **Won Ante 8:** `False`
- **Final State Hash:** `d96335698136b13fbed5687b57623ea0513a70399b365f6a32fb783a5d7d056b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate, Abstract Joker, Faceless Joker | - | `396` |
| 2 | The Mouth | Red Card, Sly Joker | - | `2,698` |
| 3 | The Mark | Riff-raff | - | `4,396` |
| 4 | The Goad | - | - | `4,867` |
| 5 | The Hook | - | - | `6,308` |

### Peak-Hand Turn Snapshot (Turn `186`, Ante `5`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Pair` -> `166.0 x 38.0 = 6308`
- **Jokers:** `Mail-In Rebate, Abstract Joker, Faceless Joker, Red Card, Sly Joker, Riff-raff`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: selecting_hand
Money: $11 (cap:$25) | Hands: 1 Discards: 0 HandSize: 7 | Score: 8,987/22,000 | BestHand: 6,300
ACTIVE BLIND: The Hook (22,000): Discards 2 random cards per hand played
JOKERS (6/6):
  [0] Mail-In Rebate (target:10) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Abstract Joker [Neg] - +3 Mult for each Joker card [sell:$4]
  [2] Faceless Joker - Earn $5 if 3+ face cards are discarded at once [sell:$2]
  [3] Red Card (now:+12M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [5] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: The Empress:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
  [1] The Wheel of Fortune - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker (targets:0) [sell:$1]
HAND (7): [0] 9H | [1] 8H | [2] 8C | [3] 7D | [4] 6C | [5] 4S | [6] 2S
DECK (11/48 left): S:3 H:3 C:3 D:2 | Ranks: K:1 10:1 7:2 6:2 4:1 3:2 2:2
HAND LEVELS: Pair Lv7(100x8,p:18), High Card Lv3(25x3,p:7), Three of a Kind Lv1(30x3,p:4), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Three of a Kind (110 x 37 = 4,070)
HUD: selecting_hand | A5 | $11 | H:1 D:0 | 8,987/22,000 | Boss:The Hook | Jokers:Mail-In Rebate,Abstract Joker,Faceless Joker,Red Card,Sly Joker,Riff-raff
LEGAL TOOLS: play_hand(cards 0..6), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4, 5]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70017` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3570` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `5723bcf1ec1c279362edb8c7eae3a65885dc732cc2b420636a4f2c7540a1bc63`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Diet Cola, Supernova | - | `336` |
| 2 | The Psychic | Hanging Chad, Spare Trousers | - | `1,040` |
| 3 | The Head | Gluttonous Joker | - | `2,945` |
| 4 | The Window | - | - | `3,570` |

### Peak-Hand Turn Snapshot (Turn `124`, Ante `4`)
- **Blind:** `The Window` (`bl_window`) | **Score Breakdown:** `Pair` -> `85.0 x 42.0 = 3570`
- **Jokers:** `Diet Cola, Supernova, Hanging Chad, Spare Trousers, Gluttonous Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 4 R12 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/10,000 | BestHand: 3,325
ACTIVE BLIND: The Window (10,000): All Diamond cards are debuffed
JOKERS (5/5):
  [0] Diet Cola - Sell this card to create a free Double Tag [sell:$3]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Spare Trousers (now:+4M) - Gains +2 Mult if played hand contains a Two Pair [sell:$3]
  [4] Gluttonous Joker - Played Clubs give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (8): [0] AC(PurpleSeal) | [1] KC | [2] KD(DEBUFF) | [3] QC | [4] 10C | [5] 8C | [6] 7H | [7] 6C
DECK (25/52 left): S:5 H:5 C:6 D:9 | Ranks: A:1 Q:1 J:2 10:2 9:2 8:3 7:1 6:1 5:3 4:2 3:4 2:3
HAND LEVELS: Pair Lv4(55x5,p:23), Four of a Kind Lv2(90x10,p:0), Two Pair Lv1(20x2,p:3), Full House Lv1(40x4,p:2), Three of a Kind Lv1(30x3,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Pair
LAST PLAY: Pair (83 x 35 = 2,905)
HUD: selecting_hand | A4 | $0 | H:4 D:0 | 0/10,000 | Boss:The Window | Jokers:Diet Cola,Supernova,Hanging Chad,Spare Trousers,Gluttonous Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70018` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1701` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `5b76ed71a679fb044bdc34c09e58ed1373656493bd90c82925a00a463b40ed1d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Lusty Joker, Golden Joker | - | `416` |
| 2 | The Mouth | Luchador, Green Joker, Mr. Bones | - | `1,701` |
| 3 | - | Gluttonous Joker | - | `450` |

### Peak-Hand Turn Snapshot (Turn `51`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `81.0 x 21.0 = 1701`
- **Jokers:** `Lusty Joker, Golden Joker, Luchador, Green Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R5 | PHASE: selecting_hand
Money: $22 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 294/1,200 | BestHand: 780
ACTIVE BLIND: Big Blind (1,200)
JOKERS (4/5):
  [0] Lusty Joker - Played Hearts give +3 Mult when scored [sell:$2]
  [1] Golden Joker - Earn $4 at end of round [sell:$3]
  [2] Luchador - Sell this card to disable current Boss Blind [sell:$2]
  [3] Green Joker (now:+1M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AH | [1] QH | [2] 10H | [3] 9H | [4] 6H | [5] 6D | [6] 3D | [7] 2H
DECK (16/47 left): S:3 H:1 C:7 D:5 | Ranks: A:1 K:2 Q:1 J:1 10:2 9:1 8:4 6:1 5:1 4:1 2:1
HAND LEVELS: Pair Lv2(25x3,p:3), Two Pair Lv1(20x2,p:7), High Card Lv1(5x1,p:2), Full House Lv1(40x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Two Pair
LAST PLAY: Three of a Kind (42 x 7 = 294)
HUD: selecting_hand | A2 | $22 | H:3 D:0 | 294/1,200 | Boss:The Mouth | Jokers:Lusty Joker,Golden Joker,Luchador,Green Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70015` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `728` | **Final Ante:** `2` | **Won Ante 8:** `False`
- **Final State Hash:** `8f2279655999628b6d6e41944584e08f8e08d5db091bd2ae830ef36e1deb310c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | - | - | `728` |
| 2 | - | Drunkard, Hack, Hologram, Red Card | - | `135` |

### Peak-Hand Turn Snapshot (Turn `7`, Ante `1`)
- **Blind:** `The Pillar` (`bl_pillar`) | **Score Breakdown:** `Four of a Kind` -> `104.0 x 7.0 = 728`
- **Jokers:** `none`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/600 | BestHand: 0
ACTIVE BLIND: The Pillar (600): Cards played previously this Ante are debuffed
TAGS: Investment Tag (After defeating the Boss Blind, gain $25)
JOKERS (0/5): none
CONSUMABLES (0/2): none
HAND (8): [0] AS | [1] AH | [2] AC | [3] AD | [4] JD | [5] 10D | [6] 6C | [7] 2C
DECK (27/52 left): S:8 H:7 C:7 D:5 | Ranks: K:3 Q:3 J:2 9:2 8:3 7:3 6:2 5:2 4:2 3:2 2:3
HUD: selecting_hand | A1 | $8 | H:4 D:0 | 0/600 | Boss:The Pillar | Jokers:none
LEGAL TOOLS: play_hand(cards 0..7), swap_hand, reorder_hand, sort_hand(rank|suit)
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `cerebellum_v2_holdout50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `7.646322e+4` (log10: `4.883`)
- **Geometric Mean Best Hand:** `5.407422e+3` (mean log10: `3.733`)
- **Max Best Hand:** `1773965` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `6.0%` (3/50) | **Mean Ante:** `4.34` | **Max Ante:** `11`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS90006` | 1 | 10 | Yes | `1,773,965` | Yes | **PASS** | `14746cdabfa1` |
| 2 | `BHS90007` | 1 | 11 | Yes | `1,309,903` | Yes | **PASS** | `032cbe36568d` |
| 3 | `BHS90026` | 1 | 10 | Yes | `357,149` | Yes | **PASS** | `d3fd7a7f938f` |
| 4 | `BHS90020` | 1 | 7 | No | `34,200` | Yes | **PASS** | `58d897e4d0ad` |
| 5 | `BHS90013` | 1 | 7 | No | `29,415` | Yes | **PASS** | `fd33de580b4e` |

## 3.1 Run Detail: Seed `BHS90006` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1773965` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `14746cdabfa18a37bf51817f525ac9a8a9b8962bdb7c539e56bfa38e8759d181`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Photograph | - | `624` |
| 2 | The Needle | Sock and Buskin, Sly Joker, Walkie Talkie, Business Card | - | `2,368` |
| 3 | The Psychic | Abstract Joker, Blue Joker | Paint Brush | `6,864` |
| 4 | The Manacle | Scary Face, Gros Michel | Clearance Sale | `17,719` |
| 5 | The Club | Smiley Face, Dusk | - | `14,256` |
| 6 | The Window | Arrowhead | - | `45,200` |
| 7 | The Fish | Hanging Chad | Telescope | `190,494` |
| 8 | Crimson Heart | - | - | `345,600` |
| 9 | The House | - | Grabber | `304,640` |
| 10 | - | - | Liquidation | `1,773,965` |

### Peak-Hand Turn Snapshot (Turn `270`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `185.0 x 9589.0 = 1773965`
- **Jokers:** `Sock and Buskin, Smiley Face, Photograph, Arrowhead, Hanging Chad`
- **Vouchers:** `Clearance Sale, Grabber, Liquidation, Paint Brush, Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $20 (cap:$25) | Hands: 5 Discards: 3 HandSize: 9 | Score: 0/560,000 | BestHand: 345,600
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (5): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round), Liquidation (All cards and packs in shop are 50% off), Paint Brush (+1 hand size), Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Sock and Buskin - Retrigger all played face cards [sell:$1]
  [1] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$1]
  [3] Arrowhead - Played Spades give +50 Chips when scored [sell:$1]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (9): [0] KC(Glass) | [1] KC(Glass) | [2] QC | [3] QD | [4] QD | [5] JH | [6] 6C | [7] 6D | [8] 2C
DECK (36/50 left): S:13 H:8 C:7 D:8 | Ranks: A:1 K:3 Q:2 J:3 10:3 9:3 8:3 7:3 6:2 5:4 4:4 3:3 2:2
DECK MODS: Enh:Mult:1,Gold:1 | Special:[Mult A:1,Gold K:1]
HAND LEVELS: High Card Lv11(105x11,p:14), Pair Lv8(115x9,p:8), Flush Lv5(95x12,p:13), Two Pair Lv3(60x4,p:6), Full House Lv2(65x6,p:3), Four of a Kind Lv2(90x10,p:0), Straight Lv1(30x4,p:3) | MostPlayed:High Card
LAST PLAY: Two Pair (160 x 1,904 = 304,640)
HUD: selecting_hand | A10 | $20 | H:5 D:3 | 0/560,000 | Boss:The Wheel | Jokers:Sock and Buskin,Smiley Face,Photograph,Arrowhead,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..8), discard(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS90007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1309903` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `032cbe36568d3bb858bb67659223f7c8fa18d78fa3b30b129cc2af0dfe333fd5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Brainstorm, Mystic Summit | - | `308` |
| 2 | The Club | Mad Joker, Burnt Joker, Jolly Joker | - | `2,520` |
| 3 | The Flint | Constellation | - | `5,612` |
| 4 | The Eye | Walkie Talkie, Smiley Face | - | `8,365` |
| 5 | The Head | Card Sharp | Clearance Sale | `28,999` |
| 6 | The Hook | - | - | `51,854` |
| 7 | The Water | - | Overstock | `129,190` |
| 8 | Violet Vessel | - | - | `248,371` |
| 9 | The Mouth | - | - | `658,022` |
| 10 | The Arm | - | Paint Brush | `1,309,903` |
| 11 | - | - | - | `735,706` |

### Peak-Hand Turn Snapshot (Turn `438`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `495.0 x 2646.2700000000036 = 1309903`
- **Jokers:** `Constellation, Burnt Joker, Smiley Face, Card Sharp, Brainstorm`
- **Vouchers:** `Clearance Sale, Overstock, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $11 (cap:$25) | Hands: 3 Discards: 0 HandSize: 9 | Score: 172,138/560,000 | BestHand: 658,022
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (3): Clearance Sale (All cards and packs in shop are 25% off), Overstock (+1 card slot available in shop), Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Constellation (now:x3.3M) - Gains X0.1 Mult every time a Planet card is used [sell:$2]
  [1] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$3]
  [2] Smiley Face - Played face cards give +5 Mult when scored [sell:$1]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (9): [0] AH | [1] KH | [2] KC(Glass) | [3] QS(Bonus) | [4] 7S | [5] 6H | [6] 6D | [7] 5H | [8] 5D
DECK (23/54 left): S:4 H:6 C:6 D:7 | Ranks: A:1 Q:2 J:2 10:1 9:3 8:2 7:2 6:1 5:1 4:1 3:4 2:3
DECK MODS: Enh:Gold:2,Steel:1 | Special:[Steel A:1,Gold Q:1,Gold J:1]
HAND LEVELS: Pair Lv32(475x33,p:43), High Card Lv12(115x12,p:3), Flush Lv5(95x12,p:3), Three of a Kind Lv4(90x9,p:1), Two Pair Lv3(60x4,p:4), Full House Lv2(65x6,p:2), Straight Lv2(60x7,p:2), Four of a Kind Lv2(90x10,p:1) | MostPlayed:Pair
LAST PLAY: Pair (479 x 359.4 = 172,138)
HUD: selecting_hand | A10 | $11 | H:3 D:0 | 172,138/560,000 | Boss:The Arm | Jokers:Constellation,Burnt Joker,Smiley Face,Card Sharp,Brainstorm
LEGAL TOOLS: play_hand(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS90026` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `357149` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `d3fd7a7f938f00c2ca9349366d1f1177c4a215f85144c992a3aac57de0476aae`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Stuntman | - | `604` |
| 2 | The Goad | The Duo, Arrowhead | - | `1,120` |
| 3 | The House | Faceless Joker, Hallucination, Reserved Parking | - | `2,082` |
| 4 | The Mark | Hologram | - | `7,472` |
| 5 | The Water | Card Sharp | - | `25,447` |
| 6 | The Psychic | - | Director's Cut | `50,022` |
| 7 | The Manacle | Blueprint | - | `190,944` |
| 8 | Crimson Heart | Hanging Chad | - | `84,893` |
| 9 | The Flint | - | - | `317,322` |
| 10 | - | - | - | `357,149` |

### Peak-Hand Turn Snapshot (Turn `286`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `507.0 x 704.4375 = 357149`
- **Jokers:** `Stuntman, Hanging Chad, Card Sharp, Blueprint, Hologram`
- **Vouchers:** `Director's Cut`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $16 (cap:$25) | Hands: 3 Discards: 1 HandSize: 6 | Score: 241,856/560,000 | BestHand: 317,322
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (1): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll))
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Hanging Chad [Foil] - Retrigger first played scoring card 2 additional times [sell:$3]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Blueprint - Copies ability of Joker to the right [sell:$5]
  [4] Hologram (now:x4.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (6): [0] 9H(RedSeal) | [1] 8S | [2] 8C | [3] 4S | [4] 3C | [5] 3D
DECK (50/67 left): S:13 H:14 C:10 D:13 Wild:2 | Ranks: A:3 K:4 Q:4 J:6 10:2 9:4 8:4 7:2 6:4 5:4 4:4 3:2 2:7
DECK MODS: Enh:Steel:2,Wild:2,Gold:1 | Ed:Foil:1,Poly:1 | Seals:BlueSeal:2 | Special:[Steel K:2,BlueSeal 8:1,Gold 2:1,BlueSeal Q:1]
HAND LEVELS: Pair Lv12(175x13,p:46), Flush Lv7(125x16,p:1), Two Pair Lv4(80x5,p:1), High Card Lv3(25x3,p:4), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (515 x 469.6 = 241,856)
HUD: selecting_hand | A10 | $16 | H:3 D:1 | 241,856/560,000 | Boss:The Mouth | Jokers:Stuntman,Hanging Chad,Card Sharp,Blueprint,Hologram
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS90020` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `34200` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `58d897e4d0ad08baf022cac2a08271191ace853f4e5a308e4e2564c91874a97a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Fortune Teller, Gros Michel, Abstract Joker | - | `780` |
| 2 | The Flint | Golden Joker, Supernova | - | `1,664` |
| 3 | The Window | - | - | `3,256` |
| 4 | The Psychic | Mystic Summit, Blueprint, Hallucination | - | `2,967` |
| 5 | The Mouth | Blackboard | - | `24,255` |
| 6 | The Water | Hanging Chad, Credit Card | - | `34,200` |
| 7 | The House | Mail-In Rebate | - | `26,208` |

### Peak-Hand Turn Snapshot (Turn `183`, Ante `6`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `95.0 x 360.0 = 34200`
- **Jokers:** `Abstract Joker, Hallucination, Blueprint, Blackboard, Hanging Chad`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R17 | PHASE: selecting_hand
Money: $36 (cap:$25) | Hands: 4 Discards: 1 HandSize: 8 | Score: 0/30,000 | BestHand: 24,255
ACTIVE BLIND: Big Blind (30,000)
JOKERS (5/5):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [1] Hallucination - 1 in 2 chance to create a Tarot when any Booster Pack is opened [sell:$2]
  [2] Blueprint - Copies ability of Joker to the right [sell:$5]
  [3] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Magician: none
HAND (8): [0] AC(Gold) | [1] KS | [2] KC(Lucky) | [3] 8C | [4] 6S | [5] 6C | [6] 5S | [7] 2S
DECK (33/50 left): S:9 H:6 C:8 D:10 | Ranks: A:3 K:2 Q:2 J:3 10:2 9:4 8:3 7:3 5:2 4:4 3:4 2:1
DECK MODS: Enh:Steel:1 | Seals:BlueSeal:1 | Special:[Steel K:1,BlueSeal A:1]
HAND LEVELS: Pair Lv4(55x5,p:20), High Card Lv4(35x4,p:2), Flush Lv2(50x6,p:2), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:5), Two Pair Lv1(20x2,p:5), Straight Lv1(30x4,p:3) | MostPlayed:Pair
LAST PLAY: Pair (83 x 180 = 14,940)
HUD: selecting_hand | A6 | $36 | H:4 D:1 | 0/30,000 | Boss:The Water | Jokers:Abstract Joker,Hallucination,Blueprint,Blackboard,Hanging Chad
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS90013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `29415` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `fd33de580b4e92bb3a7058e3b5fc3cf5b4db5c0fdb907b5ed95fd9faebea05cc`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | Half Joker | - | `896` |
| 2 | The Manacle | Spare Trousers, Supernova | - | `2,280` |
| 3 | The Head | Golden Joker, Walkie Talkie, Scary Face | Paint Brush | `3,230` |
| 4 | The Plant | Swashbuckler | - | `7,995` |
| 5 | The Fish | - | - | `12,395` |
| 6 | The House | Card Sharp | - | `25,530` |
| 7 | The Psychic | - | - | `29,415` |

### Peak-Hand Turn Snapshot (Turn `188`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `185.0 x 159.0 = 29415`
- **Jokers:** `Spare Trousers, Supernova, Scary Face, Swashbuckler, Card Sharp`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $17 (cap:$25) | Hands: 2 Discards: 0 HandSize: 9 | Score: 27,375/52,500 | BestHand: 25,530
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Spare Trousers - Gains +2 Mult if played hand contains a Two Pair [sell:$3]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Scary Face [Foil] - Played face cards give +30 Chips when scored [sell:$3]
  [3] Swashbuckler [Holo] (now:+11M) - Adds sell value of all other owned Jokers to Mult [sell:$3]
  [4] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (9): [0] KD | [1] JS | [2] JD | [3] 10C | [4] 10D | [5] 7C | [6] 6S | [7] 4S | [8] 4C
DECK (14/53 left): S:2 H:5 C:4 D:3 | Ranks: A:1 K:2 Q:1 8:3 6:2 5:1 4:1 3:3
DECK MODS: Enh:Gold:1 | Special:[Gold Q:1]
HAND LEVELS: High Card Lv5(45x5,p:8), Pair Lv4(55x5,p:26), Flush Lv4(80x10,p:1), Two Pair Lv4(80x5,p:0), Three of a Kind Lv2(50x5,p:0), Straight Lv1(30x4,p:2) | MostPlayed:Pair
LAST PLAY: Pair (115 x 156 = 17,940)
HUD: selecting_hand | A7 | $17 | H:2 D:0 | 27,375/52,500 | Boss:The Psychic | Jokers:Spare Trousers,Supernova,Scary Face,Swashbuckler,Card Sharp
LEGAL TOOLS: play_hand(cards 0..8), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2]}}
</tool_call>
```


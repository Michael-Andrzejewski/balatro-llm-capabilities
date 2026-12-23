# Overseer-AI Compliance & High-Score Dossier: `frankenstein_2b_exp24_sanity4`

## 1. Suite Compliance Summary

- **Seeds Audited:** `4`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `7.933300e+4` (log10: `4.899`)
- **Geometric Mean Best Hand:** `5.849908e+4` (mean log10: `4.767`)
- **Max Best Hand:** `139740` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `50.0%` (2/4) | **Mean Ante:** `8.25` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70003` | 1 | 10 | Yes | `139,740` | No | **PASS** | `94799df5412f` |
| 2 | `BHS70001` | 1 | 9 | Yes | `121,032` | Yes | **PASS** | `dd9b2f15f782` |
| 3 | `BHS70002` | 1 | 8 | No | `38,640` | Yes | **PASS** | `7f03fc206817` |
| 4 | `BHS70000` | 1 | 6 | No | `17,920` | Yes | **PASS** | `f2545a1893e0` |

## 3.1 Run Detail: Seed `BHS70003` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `139740` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `94799df5412fb49305b29da5709c420f4f1fb434ecfad373905e619e7c412b49`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | To the Moon, Greedy Joker | - | `1,027` |
| 2 | The House | Mystic Summit, Sly Joker | - | `1,770` |
| 3 | The Needle | Green Joker, Wrathful Joker, Superposition, Riff-raff, Card Sharp, Delayed Gratification, Swashbuckler | - | `2,380` |
| 4 | The Pillar | - | - | `8,505` |
| 5 | The Wheel | Supernova | - | `15,500` |
| 6 | The Goad | Blue Joker | - | `26,216` |
| 7 | The Window | Burglar, Banner | Telescope | `24,072` |
| 8 | Violet Vessel | Swashbuckler, Shoot the Moon, Invisible Joker, Popcorn, Gluttonous Joker, Ice Cream | - | `82,566` |
| 9 | The Serpent | Swashbuckler, Ice Cream | - | `111,252` |
| 10 | - | - | - | `139,740` |

### Peak-Hand Turn Snapshot (Turn `278`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `340.0 x 411.0 = 139740`
- **Jokers:** `Green Joker, Supernova, Card Sharp, Burglar, Ice Cream`
- **Vouchers:** `Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R28 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 5 Discards: 0 HandSize: 8 | Score: 164,755/560,000 | BestHand: 123,525
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (1): Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Green Joker (now:+61M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Burglar - When Blind selected, gain +3 Hands and lose all discards [sell:$3]
  [4] Ice Cream (now:+75C) - +100 Chips, -5 Chips per hand played [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AC | [1] KD | [2] 9D | [3] 6C | [4] 5D | [5] 5D | [6] 4S | [7] Stone
DECK (38/53 left): S:7 H:13 C:8 D:10 | Ranks: A:4 K:2 Q:2 J:3 10:3 9:3 8:3 7:4 6:2 5:2 4:3 3:3 2:4
HAND LEVELS: Pair Lv14(205x15,p:59), Straight Lv4(120x13,p:5), Two Pair Lv4(80x5,p:1), Three of a Kind Lv3(70x7,p:3), Straight Flush Lv3(180x16,p:0), Full House Lv2(65x6,p:0), Flush Lv1(35x4,p:2), High Card Lv1(5x1,p:1) | MostPlayed:Pair
LAST PLAY: Pair (305 x 405 = 123,525)
HUD: selecting_hand | A10 | $7 | H:5 D:0 | 164,755/560,000 | Boss:The Hook | Jokers:Green Joker,Supernova,Card Sharp,Burglar,Ice Cream
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[4,5,6,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70001` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `121032` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `dd9b2f15f7827b82aa66bcc2fd84412fe7d13b7a7ee2b95ec756cdf2414e7f6f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Spare Trousers | - | `828` |
| 2 | The Pillar | Space Joker, Mail-In Rebate, Supernova | - | `1,650` |
| 3 | The Hook | Superposition, Blue Joker | - | `4,312` |
| 4 | The Wheel | Green Joker | - | `9,361` |
| 5 | The Arm | Card Sharp, Burglar | - | `25,830` |
| 6 | The House | Ramen | - | `36,750` |
| 7 | The Psychic | - | - | `81,576` |
| 8 | Crimson Heart | - | Grabber | `94,176` |
| 9 | The Eye | - | Overstock | `121,032` |

### Peak-Hand Turn Snapshot (Turn `236`, Ante `9`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `246.0 x 492.0 = 121032`
- **Jokers:** `Spare Trousers, Supernova, Card Sharp, Burglar, Ramen`
- **Vouchers:** `Grabber, Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R26 | PHASE: selecting_hand
Money: $14 (cap:$25) | Hands: 5 Discards: 0 HandSize: 7 | Score: 68,750/165,000 | BestHand: 94,176
ACTIVE BLIND: Big Blind (165,000)
VOUCHERS (2): Grabber (Permanently gain +1 hand per round), Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Spare Trousers [Foil] (now:+50M) - Gains +2 Mult if played hand contains a Two Pair [sell:$4]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [3] Burglar - When Blind selected, gain +3 Hands and lose all discards [sell:$3]
  [4] Ramen (now:x2M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (7): [0] KS | [1] KC | [2] QD | [3] 9S | [4] 8H | [5] 8D | [6] 2H
DECK (32/51 left): S:5 H:10 C:8 D:9 | Ranks: A:3 K:1 Q:3 J:2 10:3 9:1 8:5 7:2 6:1 5:4 4:3 3:3 2:1
DECK MODS: Enh:Steel:2 | Special:[Steel 5:1,Steel 4:1]
HAND LEVELS: Two Pair Lv8(160x9,p:20), Pair Lv6(85x7,p:21), Full House Lv3(90x8,p:5), Straight Lv2(60x7,p:4), Three of a Kind Lv2(50x5,p:2), Straight Flush Lv2(140x12,p:0), High Card Lv1(5x1,p:6), Flush Lv1(35x4,p:5) | MostPlayed:Two Pair
LAST PLAY: Two Pair (246 x 158 = 38,868)
HUD: selecting_hand | A9 | $14 | H:5 D:0 | 68,750/165,000 | Boss:The Eye | Jokers:Spare Trousers,Supernova,Card Sharp,Burglar,Ramen
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70002` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `38640` | **Final Ante:** `8` | **Won Ante 8:** `False`
- **Final State Hash:** `7f03fc206817831508ca71e6c0afd55c74ee1f2da2d80dea3cc20081f9a007e5`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Even Steven | - | `960` |
| 2 | The Manacle | Jolly Joker | - | `2,112` |
| 3 | The Goad | Raised Fist, Acrobat | Grabber | `2,214` |
| 4 | The Water | Ice Cream, Brainstorm | - | `6,700` |
| 5 | The Arm | - | Clearance Sale | `9,440` |
| 6 | The Head | The Duo, Smiley Face, Jolly Joker, Blue Joker | - | `15,312` |
| 7 | The Psychic | - | - | `38,640` |
| 8 | Crimson Heart | Supernova | Wasteful | `38,640` |

### Peak-Hand Turn Snapshot (Turn `216`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `140.0 x 276.0 = 38640`
- **Jokers:** `Raised Fist, Acrobat, Brainstorm, Blue Joker, The Duo`
- **Vouchers:** `Clearance Sale, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $32 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 50,264/52,500 | BestHand: 15,312
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Raised Fist - Adds 2x rank of lowest card held in hand to Mult [sell:$2]
  [1] Acrobat - X3 Mult on final hand of round [sell:$2]
  [2] Brainstorm - Copies ability of leftmost Joker [sell:$3]
  [3] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [4] The Duo (now:x2M) - X2 Mult if played hand contains a Pair [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (8): [0] AS | [1] AD | [2] KS | [3] KH | [4] QS | [5] JS | [6] 10S | [7] 6H
DECK (24/50 left): S:5 H:6 C:7 D:6 | Ranks: A:2 K:2 Q:1 J:2 10:3 9:1 8:3 7:1 6:2 5:2 4:2 3:2 2:1
HAND LEVELS: Pair Lv5(70x6,p:32), Two Pair Lv3(60x4,p:10), Three of a Kind Lv2(50x5,p:4), Straight Lv2(60x7,p:2), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (134 x 60 = 8,040)
HUD: selecting_hand | A7 | $32 | H:1 D:4 | 50,264/52,500 | Boss:The Psychic | Jokers:Raised Fist,Acrobat,Brainstorm,Blue Joker,The Duo
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,5,7]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70000` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `17920` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `f2545a1893e0e7a1327b6dfadc71c3d0d9ba9105fc2c640d9ae452b4cc36a1ce`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Blue Joker, Mystic Summit, Swashbuckler | - | `2,312` |
| 2 | The Hook | To Do List | - | `5,824` |
| 3 | The Mouth | Popcorn | - | `10,191` |
| 4 | The Arm | Sock and Buskin, Hiker | Clearance Sale | `9,392` |
| 5 | The Fish | Lusty Joker | - | `17,920` |
| 6 | The Wall | Green Joker, Supernova | Grabber | `15,463` |

### Peak-Hand Turn Snapshot (Turn `118`, Ante `5`)
- **Blind:** `The Fish` (`bl_fish`) | **Score Breakdown:** `Two Pair` -> `320.0 x 56.0 = 17920`
- **Jokers:** `Blue Joker, Swashbuckler, To Do List, Sock and Buskin, Lusty Joker`
- **Vouchers:** `Clearance Sale`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 5 R15 | PHASE: selecting_hand
Money: $24 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/22,000 | BestHand: 16,585
ACTIVE BLIND: The Fish (22,000): Cards drawn face down after each hand played
VOUCHERS (1): Clearance Sale (All cards and packs in shop are 25% off)
JOKERS (5/5):
  [0] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [1] Swashbuckler [Holo] (now:+10M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [2] To Do List [Foil] (hand:Flush) - Earn $4 if played hand matches active poker hand [sell:$2]
  [3] Sock and Buskin [Holo] - Retrigger all played face cards [sell:$3]
  [4] Lusty Joker [Holo] - Played Hearts give +3 Mult when scored [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Uranus: none
HAND (8): [0] AC | [1] KC(+10c) | [2] QH | [3] QC | [4] 9H | [5] 9D | [6] 6D | [7] 2D
DECK (46/54 left): S:14 H:10 C:10 D:12 | Ranks: A:3 K:4 Q:3 J:4 10:4 9:2 8:4 7:4 6:3 5:4 4:4 3:4 2:3
DECK MODS: Enh:Steel:1,Mult:1,Gold:1 | Special:[Steel Q:1,Mult K:1,Gold J:1]
HAND LEVELS: Two Pair Lv6(120x7,p:5), Pair Lv2(25x3,p:11), Straight Lv2(60x7,p:1), Three of a Kind Lv2(50x5,p:1), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Two Pair (310 x 53.5 = 16,585) +$4
HUD: selecting_hand | A5 | $24 | H:4 D:4 | 0/22,000 | Boss:The Fish | Jokers:Blue Joker,Swashbuckler,To Do List,Sock and Buskin,Lusty Joker
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,7]}}
</tool_call>
```


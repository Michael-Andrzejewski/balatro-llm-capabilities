# Overseer-AI Compliance & High-Score Dossier: `compiled_rulebot_v25_bench50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.611162e+4` (log10: `4.207`)
- **Geometric Mean Best Hand:** `6.164558e+3` (mean log10: `3.790`)
- **Max Best Hand:** `147757` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `6.0%` (3/50) | **Mean Ante:** `4.46` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BENCH08` | 1 | 10 | Yes | `147,757` | Yes | **PASS** | `cd76497f5691` |
| 2 | `BENCH42` | 1 | 8 | Yes | `139,627` | Yes | **PASS** | `ee9cf8f7dafa` |
| 3 | `BENCH11` | 1 | 8 | Yes | `91,203` | Yes | **PASS** | `66e14a4ef8ba` |
| 4 | `BENCH50` | 1 | 8 | No | `41,310` | Yes | **PASS** | `6327f79d9193` |
| 5 | `BENCH03` | 1 | 6 | No | `36,211` | Yes | **PASS** | `7447ad87a264` |

## 3.1 Run Detail: Seed `BENCH08` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `147757` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `cd76497f5691ef9499d995d35e73f2ef13e7a73b8d91c2d4f25101a355d5af0d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Green Joker, Constellation | - | `553` |
| 2 | The Goad | Odd Todd, Hologram, Mystic Summit | - | `3,622` |
| 3 | The Tooth | Mail-In Rebate | - | `7,078` |
| 4 | The Needle | - | - | `21,357` |
| 5 | The Window | - | - | `18,790` |
| 6 | The House | - | - | `28,980` |
| 7 | The Ox | - | - | `54,299` |
| 8 | Verdant Leaf | Mime | - | `82,732` |
| 9 | The Arm | - | Paint Brush | `115,620` |
| 10 | - | - | - | `147,757` |

### Peak-Hand Turn Snapshot (Turn `209`, Ante `10`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Full House` -> `199.0 x 742.5000000000003 = 147757`
- **Jokers:** `Mail-In Rebate, Green Joker, Mime, Constellation, Hologram`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 10 R27 | PHASE: selecting_hand
Money: $12 (cap:$25) | Hands: 1 Discards: 0 HandSize: 9 | Score: 293,922/560,000 | BestHand: 115,620
ACTIVE BLIND: Small Blind (560,000)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Mail-In Rebate (target:6) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Green Joker (now:+44M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [2] Mime [Foil] - Retrigger all card held in hand abilities [sell:$3]
  [3] Constellation (now:x3M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
  [4] Hologram (now:x4.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (1/2) | LastTarot/Planet: Mercury:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (9): [0] KS | [1] KH | [2] KC | [3] KD | [4] 8C | [5] 5C | [6] 3H | [7] 2C | [8] 2D
DECK (27/64 left): S:8 H:8 C:5 D:5 Stone:1 | Ranks: A:2 K:3 Q:2 J:1 10:1 9:3 8:1 7:3 6:1 5:4 4:3 3:2
DECK MODS: Enh:Steel:1,Lucky:1,Bonus:1,Stone:1 | Seals:GoldSeal:1,RedSeal:1,BlueSeal:1 | Special:[GoldSeal K:1,Steel K:1,RedSeal 5:1,BlueSeal A:1]
HAND LEVELS: High Card Lv6(55x6,p:12), Pair Lv5(70x6,p:22), Full House Lv4(115x10,p:5), Three of a Kind Lv2(50x5,p:4), Two Pair Lv2(40x3,p:3), Flush Lv2(50x6,p:2), Four of a Kind Lv2(90x10,p:1), Straight Lv2(60x7,p:1) | MostPlayed:Pair
LAST PLAY: Flush (131 x 729.0 = 95,499)
HUD: selecting_hand | A10 | $12 | H:1 D:0 | 293,922/560,000 | Boss:The Psychic | Jokers:Mail-In Rebate,Green Joker,Mime,Constellation,Hologram
LEGAL TOOLS: play_hand(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,7,8]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BENCH42` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `139627` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `ee9cf8f7dafaa0b006395e9c5a9d57e51be0f571fcb5eb7f5bdae0a569428f28`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Window | Odd Todd, Green Joker | - | `524` |
| 2 | The Psychic | Delayed Gratification, Hologram | - | `4,142` |
| 3 | The Wheel | Reserved Parking, Card Sharp, Constellation | - | `3,060` |
| 4 | The Arm | - | - | `9,371` |
| 5 | The Pillar | - | Overstock | `16,096` |
| 6 | The Mark | - | - | `34,425` |
| 7 | The Head | Hanging Chad, Photograph | - | `139,627` |
| 8 | Verdant Leaf | - | - | `51,840` |

### Peak-Hand Turn Snapshot (Turn `171`, Ante `7`)
- **Blind:** `The Head` (`bl_head`) | **Score Breakdown:** `Straight Flush` -> `169.0 x 826.2000000000003 = 139627`
- **Jokers:** `Hanging Chad, Photograph, Hologram, Card Sharp, Constellation`
- **Vouchers:** `Overstock`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/70,000 | BestHand: 34,425
ACTIVE BLIND: The Head (70,000): All Heart cards are debuffed
VOUCHERS (1): Overstock (+1 card slot available in shop)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [2] Hologram (now:x2.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [3] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$3]
  [4] Constellation (now:x1.7M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (2/2) | LastTarot/Planet: Earth:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (8): [0] KS(Steel) | [1] KD(Lucky) | [2] QD | [3] JD | [4] 10D | [5] 9D | [6] 8H(DEBUFF) | [7] 6D
DECK (38/57 left): S:11 H:10 C:11 D:6 | Ranks: A:2 K:3 Q:2 J:2 10:3 9:1 8:3 7:5 6:3 5:3 4:3 3:4 2:4
DECK MODS: Enh:Lucky:1 | Seals:RedSeal:1 | Special:[Lucky 7:1,RedSeal K:1]
HAND LEVELS: High Card Lv4(35x4,p:11), Two Pair Lv4(80x5,p:9), Pair Lv3(40x4,p:16), Full House Lv3(90x8,p:0), Straight Lv2(60x7,p:4), Three of a Kind Lv2(50x5,p:1), Flush Lv1(35x4,p:3) | MostPlayed:High Card
LAST PLAY: Pair (52 x 482.0 = 25,061)
HUD: selecting_hand | A7 | $2 | H:4 D:0 | 0/70,000 | Boss:The Head | Jokers:Hanging Chad,Photograph,Hologram,Card Sharp,Constellation
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,3,4,5]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BENCH11` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `91203` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `66e14a4ef8ba4d2a0a491ade659f97288c4b2a84cecdb551530ae5ca56ad6cf1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Gros Michel, Onyx Agate | - | `720` |
| 2 | The Needle | Cavendish, Supernova | - | `2,760` |
| 3 | The Flint | - | - | `3,240` |
| 4 | The Psychic | Delayed Gratification, Odd Todd, Hologram | Paint Brush | `8,346` |
| 5 | The Mark | - | - | `34,440` |
| 6 | The Manacle | Golden Ticket, Brainstorm | - | `31,080` |
| 7 | The Eye | Hanging Chad | - | `36,480` |
| 8 | Violet Vessel | - | Overstock | `91,203` |

### Peak-Hand Turn Snapshot (Turn `208`, Ante `8`)
- **Blind:** `Violet Vessel` (`bl_final_vessel`) | **Score Breakdown:** `Two Pair` -> `202.0 x 451.5 = 91203`
- **Jokers:** `Hologram, Supernova, Hanging Chad, Cavendish, Brainstorm`
- **Vouchers:** `Overstock, Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R24 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 4 HandSize: 9 | Score: 52,038/300,000 | BestHand: 53,235
ACTIVE BLIND: Violet Vessel (300,000): Very large blind (6x)
VOUCHERS (2): Overstock (+1 card slot available in shop), Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Hologram (now:x3.5M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [1] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$2]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/2) | LastTarot/Planet: Saturn:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
HAND (9): [0] QH(Bonus) | [1] QD | [2] JH | [3] 9C | [4] 6H | [5] 6D | [6] 5S | [7] 4H | [8] 2C
DECK (48/62 left): S:14 H:9 C:13 D:12 | Ranks: A:2 K:5 Q:1 J:6 10:3 9:1 8:6 7:4 6:3 5:4 4:4 3:5 2:4
DECK MODS: Enh:Steel:4 | Seals:RedSeal:1,GoldSeal:1 | Special:[Steel J:3,Steel A:1,RedSeal 8:1,GoldSeal 2:1]
HAND LEVELS: Two Pair Lv3(60x4,p:28), Full House Lv3(90x8,p:3), Pair Lv2(25x3,p:6), Flush Lv2(50x6,p:5), Straight Lv2(60x7,p:3), High Card Lv2(15x2,p:1), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Two Pair (118 x 441 = 52,038)
HUD: selecting_hand | A8 | $2 | H:3 D:4 | 52,038/300,000 | Boss:Violet Vessel | Jokers:Hologram,Supernova,Hanging Chad,Cavendish,Brainstorm
LEGAL TOOLS: play_hand(cards 0..8), discard(cards 0..8), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,4,5]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BENCH50` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `41310` | **Final Ante:** `8` | **Won Ante 8:** `False`
- **Final State Hash:** `6327f79d91933faf80bf8a503318db0835b5131a918645a72d93396790b0e7b1`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Red Card, Abstract Joker | - | `600` |
| 2 | The Psychic | Ride the Bus, Wee Joker, Walkie Talkie | - | `1,736` |
| 3 | The Flint | Reserved Parking, Throwback, Gros Michel | - | `2,840` |
| 4 | The Hook | Blackboard, Hanging Chad | - | `8,085` |
| 5 | The House | Constellation | - | `16,335` |
| 6 | The Plant | - | Grabber | `15,926` |
| 7 | The Wall | - | - | `41,310` |
| 8 | - | - | - | `19,890` |

### Peak-Hand Turn Snapshot (Turn `177`, Ante `7`)
- **Blind:** `The Wall` (`bl_wall`) | **Score Breakdown:** `High Card` -> `85.0 x 486.0000000000002 = 41310`
- **Jokers:** `Abstract Joker, Ride the Bus, Gros Michel, Hanging Chad, Blackboard, Constellation`
- **Vouchers:** `Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 5 Discards: 3 HandSize: 7 | Score: 0/140,000 | BestHand: 39,244
ACTIVE BLIND: The Wall (140,000): Extra large blind (4x)
VOUCHERS (1): Grabber (Permanently gain +1 hand per round)
JOKERS (6/6):
  [0] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [1] Ride the Bus [Neg] (now:+1M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$5]
  [2] Gros Michel - +15 Mult; 1 in 6 chance destroyed at end of round [sell:$2]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [5] Constellation (now:x2M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (7): [0] KD(Glass) | [1] KC | [2] 3S | [3] 3C | [4] 3D | [5] 2H | [6] 2C
DECK (34/44 left): S:8 H:9 C:8 D:9 | Ranks: A:1 K:1 Q:3 J:2 10:2 9:4 8:4 7:4 6:4 5:2 4:4 3:1 2:2
DECK MODS: Enh:Glass:1,Mult:1 | Special:[Glass K:1,Mult 10:1]
HAND LEVELS: High Card Lv6(55x6,p:16), Pair Lv3(40x4,p:8), Three of a Kind Lv3(70x7,p:5), Full House Lv3(90x8,p:1), Straight Lv3(90x10,p:1), Two Pair Lv2(40x3,p:10), Flush Lv2(50x6,p:4), Four of a Kind Lv2(90x10,p:0) | MostPlayed:High Card
LAST PLAY: High Card (85 x 296.4 = 25,194)
HUD: selecting_hand | A7 | $7 | H:5 D:3 | 0/140,000 | Boss:The Wall | Jokers:Abstract Joker,Ride the Bus,Gros Michel,Hanging Chad,Blackboard,Constellation
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,4,5]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BENCH03` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `36211` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `7447ad87a2646b97dd772fec50129e814911abb583f7c0edb41a339cb175b608`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Square Joker, Ramen | - | `348` |
| 2 | The Hook | Abstract Joker, Mail-In Rebate | - | `5,558` |
| 3 | The Fish | Ice Cream | Blank | `9,167` |
| 4 | The House | Hanging Chad, Stuntman | - | `12,332` |
| 5 | The Manacle | Rocket, Photograph | - | `21,491` |
| 6 | The Plant | - | - | `36,211` |

### Peak-Hand Turn Snapshot (Turn `131`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `410.0 x 88.32 = 36211`
- **Jokers:** `Stuntman, Mail-In Rebate, Hanging Chad, Photograph, Ramen`
- **Vouchers:** `Blank`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R16 | PHASE: selecting_hand
Money: $1 (cap:$25) | Hands: 4 Discards: 4 HandSize: 6 | Score: 0/20,000 | BestHand: 21,491
ACTIVE BLIND: Small Blind (20,000)
VOUCHERS (1): Blank (Does nothing?)
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Mail-In Rebate [Foil] (target:10) - Earn $5 for each discarded card of active rank [sell:$3]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Ramen (now:x1.84M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mercury: none
HAND (6): [0] JS | [1] JD | [2] 10S | [3] 9S | [4] 6S | [5] 5H
DECK (46/52 left): S:8 H:12 C:13 D:13 | Ranks: A:4 K:4 Q:4 J:2 10:3 9:3 8:4 7:4 6:3 5:3 4:4 3:4 2:4
DECK MODS: Enh:Glass:2,Gold:1,Mult:1,Lucky:1 | Special:[Glass A:1,Gold K:1,Mult A:1,Glass Q:1]
HAND LEVELS: Pair Lv5(70x6,p:4), Two Pair Lv4(80x5,p:9), High Card Lv4(35x4,p:6), Flush Lv4(80x10,p:3), Three of a Kind Lv2(50x5,p:2), Five of a Kind Lv2(155x15,p:0), Flush Five Lv2(210x19,p:0), Flush House Lv2(180x18,p:0) | MostPlayed:Two Pair
LAST PLAY: High Card (368 x 7.4 = 2,708)
HUD: selecting_hand | A6 | $1 | H:4 D:4 | 0/20,000 | Boss:The Plant | Jokers:Stuntman,Mail-In Rebate,Hanging Chad,Photograph,Ramen
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


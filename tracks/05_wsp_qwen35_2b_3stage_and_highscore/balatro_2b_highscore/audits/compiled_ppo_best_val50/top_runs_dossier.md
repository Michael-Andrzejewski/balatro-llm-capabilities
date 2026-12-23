# Overseer-AI Compliance & High-Score Dossier: `compiled_ppo_best_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `2.313674e+4` (log10: `4.364`)
- **Geometric Mean Best Hand:** `8.793789e+3` (mean log10: `3.944`)
- **Max Best Hand:** `414720` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `12.0%` (6/50) | **Mean Ante:** `5.02` | **Max Ante:** `10`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80048` | 1 | 10 | Yes | `414,720` | Yes | **PASS** | `0e6c38840428` |
| 2 | `BHS80041` | 1 | 8 | Yes | `129,210` | Yes | **PASS** | `6f272d1405b5` |
| 3 | `BHS80047` | 1 | 8 | Yes | `60,885` | Yes | **PASS** | `2ee6e6faf992` |
| 4 | `BHS80027` | 1 | 8 | Yes | `58,800` | Yes | **PASS** | `63b0c7271622` |
| 5 | `BHS80020` | 1 | 7 | No | `49,500` | Yes | **PASS** | `927b6a19c61a` |

## 3.1 Run Detail: Seed `BHS80048` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `414720` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `0e6c38840428420536d5b0943db4eb4a2f44a8b09e7815300cc82ac6b55b8f85`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Supernova, Devious Joker, Red Card | - | `588` |
| 2 | The Manacle | To Do List, Banner | - | `1,568` |
| 3 | The Water | Brainstorm, Cartomancer, Cloud 9 | - | `3,450` |
| 4 | The Arm | Hologram, Hanging Chad | - | `7,128` |
| 5 | The Serpent | Trading Card, Photograph | - | `51,840` |
| 6 | The Ox | - | Grabber | `61,920` |
| 7 | The Club | Baron | - | `152,320` |
| 8 | Violet Vessel | - | - | `414,720` |
| 9 | The Hook | - | - | `177,612` |
| 10 | - | - | Overstock | `312,000` |

### Peak-Hand Turn Snapshot (Turn `220`, Ante `8`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `120.0 x 3456.0 = 414720`
- **Jokers:** `Hologram, Hanging Chad, Photograph, Baron, Brainstorm`
- **Vouchers:** `Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $28 (cap:$25) | Hands: 5 Discards: 4 HandSize: 8 | Score: 0/50,000 | BestHand: 152,320
ACTIVE BLIND: Small Blind (50,000)
VOUCHERS (1): Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Hologram (now:x4M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Baron - Each King held in hand gives X1.5 Mult [sell:$4]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (0/2) | LastTarot/Planet: Temperance: none
HAND (8): [0] KS(Steel) | [1] KH(Gold) | [2] KD | [3] QD | [4] 9D | [5] 4D | [6] 3C | [7] 2D
DECK (50/58 left): S:15 H:11 C:12 D:11 Stone:1 | Ranks: A:2 K:5 Q:5 J:6 10:4 9:4 8:3 7:4 6:4 5:3 4:2 3:4 2:3
DECK MODS: Enh:Lucky:2,Steel:2,Gold:2,Bonus:1,Stone:1 | Seals:GoldSeal:2,BlueSeal:1 | Special:[Lucky K:2,Bonus A:1,BlueSeal J:1,GoldSeal J:1]
HAND LEVELS: Flush Lv3(65x8,p:3), Three of a Kind Lv3(70x7,p:3), Pair Lv2(25x3,p:18), Four of a Kind Lv2(90x10,p:1), Two Pair Lv1(20x2,p:6), High Card Lv1(5x1,p:4), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Pair
LAST PLAY: Three of a Kind (170 x 896 = 152,320) +$9
HUD: selecting_hand | A8 | $28 | H:5 D:4 | 0/50,000 | Boss:Violet Vessel | Jokers:Hologram,Hanging Chad,Photograph,Baron,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3,4,5,7]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80041` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `129210` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `6f272d1405b564d7549655b61a85710348d49db648231d76226162a68e23261b`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Half Joker, Photograph | - | `484` |
| 2 | The Manacle | Green Joker, Reserved Parking | - | `768` |
| 3 | The Eye | Clever Joker, Ramen, Hologram, Hallucination | - | `3,808` |
| 4 | The Needle | Sock and Buskin | Director's Cut | `10,710` |
| 5 | The Serpent | Hanging Chad | - | `32,670` |
| 6 | The House | - | - | `21,336` |
| 7 | The Tooth | Clever Joker | Retcon | `129,210` |
| 8 | Crimson Heart | Walkie Talkie | - | `94,605` |

### Peak-Hand Turn Snapshot (Turn `179`, Ante `7`)
- **Blind:** `The Tooth` (`bl_tooth`) | **Score Breakdown:** `Pair` -> `365.0 x 354.0 = 129210`
- **Jokers:** `Clever Joker, Half Joker, Green Joker, Sock and Buskin, Hanging Chad, Ramen, Hologram`
- **Vouchers:** `Director's Cut, Retcon`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R19 | PHASE: selecting_hand
Money: $-8 (cap:$25) | Hands: 2 Discards: 4 HandSize: 8 | Score: 61,470/70,000 | BestHand: 32,670
ACTIVE BLIND: The Tooth (70,000): Lose $1 per card played
VOUCHERS (2): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Retcon (Reroll Boss Blind unlimited times ($10 per roll))
JOKERS (7/7):
  [0] Clever Joker [Neg] - +80 Chips if played hand contains a Two Pair [sell:$4]
  [1] Half Joker - +20 Mult if played hand has 3 or fewer cards [sell:$2]
  [2] Green Joker [Neg] (now:+33M) - +1 Mult per hand played, -1 Mult per discard [sell:$4]
  [3] Sock and Buskin - Retrigger all played face cards [sell:$3]
  [4] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [5] Ramen (now:x2M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [6] Hologram (now:x3M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (8): [0] AC | [1] KS(Foil) | [2] KH | [3] 6C | [4] 5S | [5] 3S | [6] 2C | [7] Stone
DECK (44/60 left): S:8 H:12 C:9 D:14 Stone:1 | Ranks: A:4 K:3 Q:3 J:3 10:4 9:4 8:3 7:3 6:5 5:1 4:4 3:3 2:3
DECK MODS: Enh:Steel:1,Gold:1,Stone:1 | Seals:BlueSeal:2,RedSeal:1 | Special:[Steel A:1,RedSeal K:1,Gold 6:1,BlueSeal Stone Stone:1]
HAND LEVELS: Pair Lv4(55x5,p:15), High Card Lv3(25x3,p:14), Flush Lv2(50x6,p:2), Four of a Kind Lv2(90x10,p:0), Straight Flush Lv2(140x12,p:0), Two Pair Lv1(20x2,p:5), Full House Lv1(40x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (138 x 210 = 28,980)
HUD: selecting_hand | A7 | $-8 | H:2 D:4 | 61,470/70,000 | Boss:The Tooth | Jokers:Clever Joker,Half Joker,Green Joker,Sock and Buskin,Hanging Chad,Ramen,+1
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4, 5, 6]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80047` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `60885` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `2ee6e6faf992c12c16b8f1274649445f61b5a01d3a8b625a5608af9cbbac9b5d`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Stuntman, Abstract Joker, Burnt Joker | - | `3,025` |
| 2 | The Pillar | Mail-In Rebate, Scary Face | - | `6,700` |
| 3 | The Wheel | Seeing Double | - | `7,245` |
| 4 | The Water | Golden Joker | - | `10,230` |
| 5 | The Flint | - | - | `11,040` |
| 6 | The Tooth | Blackboard | - | `38,802` |
| 7 | The Arm | - | - | `46,752` |
| 8 | Violet Vessel | - | Paint Brush | `60,885` |

### Peak-Hand Turn Snapshot (Turn `188`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `495.0 x 123.0 = 60885`
- **Jokers:** `Stuntman, Burnt Joker, Golden Joker, Abstract Joker, Blackboard`
- **Vouchers:** `Paint Brush`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $7 (cap:$25) | Hands: 3 Discards: 3 HandSize: 7 | Score: 48,114/75,000 | BestHand: 48,114
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (1): Paint Brush (+1 hand size)
JOKERS (5/5):
  [0] Stuntman - +250 Chips, -2 hand size [sell:$3]
  [1] Burnt Joker - Upgrade level of first discarded poker hand each round [sell:$4]
  [2] Golden Joker [Foil] - Earn $4 at end of round [sell:$4]
  [3] Abstract Joker - +3 Mult for each Joker card [sell:$2]
  [4] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Pluto: none
HAND (7): [0] KC | [1] QD | [2] JS(Glass) | [3] JH | [4] 9S | [5] 7C | [6] 2D
DECK (35/50 left): S:10 H:9 C:9 D:7 | Ranks: A:3 K:2 Q:2 J:2 10:4 9:2 8:3 7:3 6:2 5:4 4:2 3:3 2:3
DECK MODS: Seals:RedSeal:1 | Special:[RedSeal A:1]
HAND LEVELS: High Card Lv18(175x18,p:25), Pair Lv12(175x13,p:6), Full House Lv3(90x8,p:1), Two Pair Lv3(60x4,p:1), Flush Lv3(65x8,p:0), Straight Flush Lv2(140x12,p:0), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: High Card (486 x 99 = 48,114)
HUD: selecting_hand | A8 | $7 | H:3 D:3 | 48,114/75,000 | Boss:Violet Vessel | Jokers:Stuntman,Burnt Joker,Golden Joker,Abstract Joker,Blackboard
LEGAL TOOLS: play_hand(cards 0..6), discard(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,6]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80027` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `58800` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `63b0c727162235780571952d651a1ec0cad1273d00bab92e21d3cb98a577fa8c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Club | Mad Joker, Constellation, Odd Todd | - | `1,536` |
| 2 | The Window | Green Joker | - | `3,648` |
| 3 | The Tooth | Ride the Bus | - | `9,792` |
| 4 | The Mouth | - | - | `10,852` |
| 5 | The Flint | - | - | `18,698` |
| 6 | The Psychic | Rocket | Clearance Sale | `34,964` |
| 7 | The Needle | - | Grabber | `45,570` |
| 8 | Amber Acorn | - | - | `58,800` |

### Peak-Hand Turn Snapshot (Turn `167`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Two Pair` -> `280.0 x 210.00000000000014 = 58800`
- **Jokers:** `Odd Todd, Rocket, Green Joker, Ride the Bus, Constellation`
- **Vouchers:** `Clearance Sale, Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $8 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 46,200/75,000 | BestHand: 46,200
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (2): Clearance Sale (All cards and packs in shop are 25% off), Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Odd Todd [Foil] - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Rocket (now:$5/rd) - Earn $1 at end of round (+$2 payout per Boss Blind defeated) [sell:$2]
  [2] Green Joker (now:+31M) - +1 Mult per hand played, -1 Mult per discard [sell:$1]
  [3] Ride the Bus (now:+21M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$2]
  [4] Constellation [Foil] (now:x3.5M) - Gains X0.1 Mult every time a Planet card is used [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Saturn: none
HAND (8): [0] 10D | [1] 8C | [2] 6H | [3] 6C | [4] 5D | [5] 4D | [6] 3S | [7] 3H
DECK (39/52 left): S:10 H:10 C:10 D:9 | Ranks: A:4 K:2 Q:4 J:4 10:1 9:3 8:3 7:3 6:2 5:3 4:3 3:2 2:5
DECK MODS: Seals:PurpleSeal:1 | Special:[PurpleSeal A:1]
HAND LEVELS: Pair Lv7(100x8,p:12), Two Pair Lv5(100x6,p:16), High Card Lv5(45x5,p:6), Four of a Kind Lv5(180x19,p:0), Straight Flush Lv5(260x24,p:0), Flush Lv3(65x8,p:2), Straight Lv2(60x7,p:3), Three of a Kind Lv1(30x3,p:2) | MostPlayed:Two Pair
LAST PLAY: Pair (220 x 210.0 = 46,200)
HUD: selecting_hand | A8 | $8 | H:4 D:4 | 46,200/75,000 | Boss:Amber Acorn | Jokers:Odd Todd,Rocket,Green Joker,Ride the Bus,Constellation
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,6,7]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80020` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `49500` | **Final Ante:** `7` | **Won Ante 8:** `False`
- **Final State Hash:** `927b6a19c61a979d95a17e764a24221e58db4162cd94e579f87dfa9e6c61b12c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Ride the Bus, Acrobat, Odd Todd | - | `624` |
| 2 | The Hook | Egg | - | `1,452` |
| 3 | The Fish | Green Joker | Grabber | `2,380` |
| 4 | The Goad | - | - | `9,480` |
| 5 | The Head | Delayed Gratification | - | `18,270` |
| 6 | The Wheel | Hallucination, Supernova | - | `11,468` |
| 7 | The Eye | - | - | `49,500` |

### Peak-Hand Turn Snapshot (Turn `183`, Ante `7`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Flush` -> `250.0 x 198.0 = 49500`
- **Jokers:** `Odd Todd, Ride the Bus, Green Joker, Supernova, Acrobat`
- **Vouchers:** `Grabber`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R20 | PHASE: selecting_hand
Money: $3 (cap:$25) | Hands: 1 Discards: 4 HandSize: 8 | Score: 39,120/52,500 | BestHand: 18,270
ACTIVE BLIND: Big Blind (52,500)
VOUCHERS (1): Grabber (Permanently gain +1 hand per round)
JOKERS (5/5):
  [0] Odd Todd - Played odd cards (A,9,7,5,3) give +31 Chips when scored [sell:$2]
  [1] Ride the Bus - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [2] Green Joker (now:+43M) - +1 Mult per hand played, -1 Mult per discard [sell:$2]
  [3] Supernova - Adds times poker hand was played this run to Mult [sell:$2]
  [4] Acrobat [Foil] - X3 Mult on final hand of round [sell:$4]
CONSUMABLES (0/2) | LastTarot/Planet: The Devil: none
HAND (8): [0] QC | [1] JD | [2] 6C | [3] 5C | [4] 4C | [5] 3H | [6] 3C | [7] 2C
DECK (24/51 left): S:7 H:7 C:3 D:7 | Ranks: A:2 K:2 Q:1 J:1 10:1 9:1 8:2 7:3 6:3 5:2 4:2 3:1 2:3
DECK MODS: Enh:Steel:1 | Special:[Steel K:1]
HAND LEVELS: Flush Lv6(110x14,p:7), Pair Lv5(70x6,p:21), Two Pair Lv3(60x4,p:16), High Card Lv1(5x1,p:6), Straight Lv1(30x4,p:3), Three of a Kind Lv1(30x3,p:3), Full House Lv1(40x4,p:2) | MostPlayed:Two Pair
LAST PLAY: Straight (160 x 50 = 8,000)
HUD: selecting_hand | A7 | $3 | H:1 D:4 | 39,120/52,500 | Boss:The Eye | Jokers:Odd Todd,Ride the Bus,Green Joker,Supernova,Acrobat
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,6]}}
</tool_call>
```


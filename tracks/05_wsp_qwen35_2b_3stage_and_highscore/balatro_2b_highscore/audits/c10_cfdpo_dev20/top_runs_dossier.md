# Overseer-AI Compliance & High-Score Dossier: `c10_cfdpo_dev20`

## 1. Suite Compliance Summary

- **Seeds Audited:** `20`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.798050e+3` (log10: `3.255`)
- **Geometric Mean Best Hand:** `3.392467e+2` (mean log10: `2.531`)
- **Max Best Hand:** `18720` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `0.0%` (0/20) | **Mean Ante:** `1.90` | **Max Ante:** `6`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS70016` | 1 | 6 | No | `18,720` | Yes | **PASS** | `9c050bea30c6` |
| 2 | `BHS70012` | 1 | 4 | No | `5,405` | Yes | **PASS** | `15606f0c537a` |
| 3 | `BHS70008` | 1 | 4 | No | `5,244` | Yes | **PASS** | `a5faf336ad41` |
| 4 | `BHS70013` | 1 | 4 | No | `1,980` | Yes | **PASS** | `4c4cdfb7ad69` |
| 5 | `BHS70000` | 1 | 3 | No | `1,180` | Yes | **PASS** | `8794d49b2c35` |

## 3.1 Run Detail: Seed `BHS70016` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `18720` | **Final Ante:** `6` | **Won Ante 8:** `False`
- **Final State Hash:** `9c050bea30c6da589921b899d380820a812fc5a228e0d03d13d24fda1f934d84`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Mail-In Rebate, Faceless Joker, Abstract Joker | - | `420` |
| 2 | The Mouth | Red Card, Sly Joker | - | `2,698` |
| 3 | The Mark | 8 Ball | - | `4,640` |
| 4 | The Goad | - | - | `5,760` |
| 5 | The Hook | - | - | `14,070` |
| 6 | - | - | - | `18,720` |

### Peak-Hand Turn Snapshot (Turn `195`, Ante `6`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Pair` -> `240.0 x 78.0 = 18720`
- **Jokers:** `Mail-In Rebate, Faceless Joker, Abstract Joker, Red Card, Sly Joker, 8 Ball`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 6 R15 | PHASE: selecting_hand
Money: $11 (cap:$25) | Hands: 2 Discards: 0 HandSize: 7 | Score: 13,604/20,000 | BestHand: 14,070
ACTIVE BLIND: Small Blind (20,000)
JOKERS (6/6):
  [0] Mail-In Rebate (target:K) - Earn $5 for each discarded card of active rank [sell:$2]
  [1] Faceless Joker - Earn $5 if 3+ face cards are discarded at once [sell:$2]
  [2] Abstract Joker [Neg] - +3 Mult for each Joker card [sell:$4]
  [3] Red Card (now:+12M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [5] 8 Ball - 1 in 4 chance per scored 8 to create a Tarot card [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Mars: none
HAND (7): [0] KS(PurpleSeal) | [1] KD(Glass,RedSeal) | [2] JD | [3] 8H | [4] 7S | [5] 6D | [6] 4H
DECK (19/49 left): S:3 H:3 C:7 D:6 | Ranks: K:1 Q:2 9:2 8:2 7:2 6:2 5:2 4:1 3:4 2:1
DECK MODS: Enh:Glass:1 | Seals:BlueSeal:1 | Special:[Glass K:1,BlueSeal 6:1]
HAND LEVELS: Pair Lv11(160x12,p:18), High Card Lv4(35x4,p:3), Four of a Kind Lv2(90x10,p:0), Full House Lv1(40x4,p:3), Two Pair Lv1(20x2,p:3), Flush Lv1(35x4,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:Pair
LAST PLAY: Pair (230 x 42 = 9,660)
HUD: selecting_hand | A6 | $11 | H:2 D:0 | 13,604/20,000 | Boss:The Arm | Jokers:Mail-In Rebate,Faceless Joker,Abstract Joker,Red Card,Sly Joker,8 Ball
LEGAL TOOLS: play_hand(cards 0..6), sell_card(jokers:[0, 1, 2, 3, 4, 5]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS70012` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5405` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `15606f0c537a966faeaf45a6468c3cf4202fb479d0061f62477223b77ba2780f`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker | - | `760` |
| 2 | The Arm | - | - | `3,060` |
| 3 | The Fish | - | - | `5,405` |
| 4 | - | - | - | `1,690` |

### Peak-Hand Turn Snapshot (Turn `90`, Ante `3`)
- **Blind:** `The Fish` (`bl_fish`) | **Score Breakdown:** `Pair` -> `115.0 x 47.0 = 5405`
- **Jokers:** `Riff-raff, Sly Joker, Hanging Chad, Red Card, Jolly Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $4 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/4,000 | BestHand: 3,060
ACTIVE BLIND: The Fish (4,000): Cards drawn face down after each hand played
JOKERS (5/5):
  [0] Riff-raff - When Blind is selected, create 2 Common Jokers [sell:$3]
  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$1]
  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [3] Red Card (now:+3M) - Gains +3 Mult when any Booster Pack is skipped [sell:$2]
  [4] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]
CONSUMABLES (1/2) | LastTarot/Planet: The Chariot:
  [0] The Wheel of Fortune - 1 in 4 chance to add Foil, Holo, or Poly to a random Joker (targets:0) [sell:$1]
HAND (8): [0] KS(Steel) | [1] QS | [2] QH(Glass) | [3] QD | [4] 10H | [5] 6H | [6] 3H | [7] 2H
DECK (22/50 left): S:8 H:3 C:7 D:4 | Ranks: A:1 K:3 Q:1 9:1 8:2 7:3 5:3 4:2 3:3 2:3
DECK MODS: Enh:Gold:1,Steel:1 | Special:[Gold K:1,Steel K:1]
HAND LEVELS: Pair Lv2(25x3,p:10), High Card Lv2(15x2,p:3), Three of a Kind Lv1(30x3,p:2), Two Pair Lv1(20x2,p:2), Four of a Kind Lv1(60x7,p:1) | MostPlayed:Pair
LAST PLAY: Three of a Kind (95 x 15.5 = 1,472)
HUD: selecting_hand | A3 | $4 | H:4 D:0 | 0/4,000 | Boss:The Fish | Jokers:Riff-raff,Sly Joker,Hanging Chad,Red Card,Jolly Joker
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[2,3]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS70008` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `5244` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `a5faf336ad4170697311310d314d96f990105da8e67026fe97401549381151bd`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Hook | - | - | `324` |
| 2 | The House | Fibonacci, Chaos the Clown, Zany Joker, Smiley Face, Wrathful Joker | - | `5,244` |
| 3 | The Tooth | - | - | `5,130` |
| 4 | - | - | - | `2,982` |

### Peak-Hand Turn Snapshot (Turn `38`, Ante `2`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Full House` -> `92.0 x 57.0 = 5244`
- **Jokers:** `Fibonacci, Chaos the Clown, Zany Joker, Smiley Face`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R3 | PHASE: selecting_hand
Money: $0 (cap:$25) | Hands: 4 Discards: 0 HandSize: 8 | Score: 0/1,200 | BestHand: 4,500
ACTIVE BLIND: Big Blind (1,200)
JOKERS (4/5):
  [0] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [1] Chaos the Clown - 1 free Reroll per shop [sell:$2]
  [2] Zany Joker [Holo] - +12 Mult if played hand contains a Three of a Kind [sell:$3]
  [3] Smiley Face - Played face cards give +5 Mult when scored [sell:$2]
CONSUMABLES (2/2) | LastTarot/Planet: The Hermit:
  [0] The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]
  [1] The Magician - Enhances 1-2 selected cards to Lucky Cards (targets:1-2) [sell:$1]
HAND (8): [0] AH | [1] AC | [2] KS | [3] KH | [4] KC | [5] KD | [6] 10S | [7] 7D
DECK (25/52 left): S:9 H:4 C:7 D:5 | Ranks: A:2 Q:2 J:2 10:1 9:2 8:3 7:1 6:2 5:2 4:2 3:3 2:3
HAND LEVELS: Straight Lv2(60x7,p:3), High Card Lv1(5x1,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Straight
LAST PLAY: Full House (75 x 60 = 4,500)
HUD: selecting_hand | A2 | $0 | H:4 D:0 | 0/1,200 | Boss:The House | Jokers:Fibonacci,Chaos the Clown,Zany Joker,Smiley Face
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS70013` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1980` | **Final Ante:** `4` | **Won Ante 8:** `False`
- **Final State Hash:** `4c4cdfb7ad6932aa7c6c801303b5d3441a0ae249e8970ca6777f4ad2918701b2`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Splash, Swashbuckler | - | `280` |
| 2 | The Window | Scholar, Faceless Joker, Zany Joker | - | `858` |
| 3 | The Water | - | - | `1,980` |
| 4 | - | - | - | `1,472` |

### Peak-Hand Turn Snapshot (Turn `93`, Ante `3`)
- **Blind:** `The Water` (`bl_water`) | **Score Breakdown:** `Pair` -> `110.0 x 18.0 = 1980`
- **Jokers:** `Splash, Swashbuckler, Scholar, Faceless Joker, Zany Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 3 R9 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 1,344/4,000 | BestHand: 1,496
ACTIVE BLIND: The Water (4,000): Start with 0 discards
JOKERS (5/5):
  [0] Splash - Every played card counts in scoring [sell:$1]
  [1] Swashbuckler (now:+7M) - Adds sell value of all other owned Jokers to Mult [sell:$2]
  [2] Scholar - Played Aces give +20 Chips and +4 Mult when scored [sell:$2]
  [3] Faceless Joker - Earn $5 if 3+ face cards are discarded at once [sell:$2]
  [4] Zany Joker - +12 Mult if played hand contains a Three of a Kind [sell:$2]
CONSUMABLES (2/2) | LastTarot/Planet: The Emperor:
  [0] The Lovers - Enhances 1 selected card into a Wild Card (targets:1) [sell:$1]
  [1] The High Priestess - Creates up to 2 random Planet cards (targets:0) [sell:$1]
HAND (8): [0] AD | [1] AD | [2] KD | [3] 8S | [4] 5D | [5] 3S | [6] 2C | [7] 2D
DECK (41/54 left): S:11 H:12 C:9 D:9 | Ranks: A:3 K:3 Q:3 J:3 10:2 9:4 8:3 7:4 6:4 5:3 4:4 3:3 2:2
HAND LEVELS: Pair Lv2(25x3,p:12), High Card Lv1(5x1,p:8), Two Pair Lv1(20x2,p:8), Three of a Kind Lv1(30x3,p:2), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: Pair (96 x 14 = 1,344)
HUD: selecting_hand | A3 | $2 | H:3 D:0 | 1,344/4,000 | Boss:The Water | Jokers:Splash,Swashbuckler,Scholar,Faceless Joker,Zany Joker
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0, 1], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0, 1]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS70000` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `1180` | **Final Ante:** `3` | **Won Ante 8:** `False`
- **Final State Hash:** `8794d49b2c3566fd9df2e971b66d55ab57857a160b03b32024521e4034c9874a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | To the Moon | - | `350` |
| 2 | The Hook | Blue Joker, Wrathful Joker | - | `1,180` |
| 3 | - | - | - | `756` |

### Peak-Hand Turn Snapshot (Turn `59`, Ante `2`)
- **Blind:** `The Hook` (`bl_hook`) | **Score Breakdown:** `Full House` -> `118.0 x 10.0 = 1180`
- **Jokers:** `To the Moon, Blue Joker, Wrathful Joker`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 2 R6 | PHASE: selecting_hand
Money: $2 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 260/1,600 | BestHand: 960
ACTIVE BLIND: The Hook (1,600): Discards 2 random cards per hand played
JOKERS (3/5):
  [0] To the Moon - Extra $1 interest per $5 at end of round [sell:$2]
  [1] Blue Joker - +2 Chips for each remaining card in deck [sell:$2]
  [2] Wrathful Joker - Played Spades give +3 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: Venus: none
HAND (8): [0] QS | [1] QH | [2] QD | [3] 6S | [4] 6H | [5] 5C | [6] 3S | [7] 3C
DECK (18/52 left): S:3 H:5 C:3 D:7 | Ranks: A:2 K:2 Q:1 9:1 8:2 7:1 6:1 5:1 4:2 3:2 2:3
HAND LEVELS: Three of a Kind Lv3(70x7,p:4), Two Pair Lv2(40x3,p:2), Pair Lv1(10x2,p:4), High Card Lv1(5x1,p:3), Full House Lv1(40x4,p:2), Flush Lv1(35x4,p:1), Straight Lv1(30x4,p:1) | MostPlayed:Three of a Kind
LAST PLAY: High Card (65 x 4 = 260)
HUD: selecting_hand | A2 | $2 | H:3 D:0 | 260/1,600 | Boss:The Hook | Jokers:To the Moon,Blue Joker,Wrathful Joker
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3,4]}}
</tool_call>
```


# Overseer-AI Compliance & High-Score Dossier: `cereb_v3_ppo_best_val50`

## 1. Suite Compliance Summary

- **Seeds Audited:** `50`
- **Official Arithmetic Mean Best Hand (`Decimal prec=60`):** `1.175764e+5` (log10: `5.070`)
- **Geometric Mean Best Hand:** `1.167002e+4` (mean log10: `4.067`)
- **Max Best Hand:** `3661824` | **naneinf Count:** `0`
- **Ante-8 Win Rate:** `18.0%` (9/50) | **Mean Ante:** `5.30` | **Max Ante:** `11`
- **Tier-1 Overseer Pass Rate:** `100.0%` | **Replay Verified:** `100.0%` | **Total Flags:** `0`
- **Static Code & Metadata Purity Audit:** `PASS` (0 violations)

## 2. Featured Top Runs (Top 5 + All Runs >= 1e10)

| Rank | Seed | Stake | Final Ante | Won A8 | Best Hand | Clean | Tier-1 Audit | Replay Hash (12) |
|---:|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `BHS80040` | 1 | 11 | Yes | `3,661,824` | Yes | **PASS** | `839fa50fed94` |
| 2 | `BHS80048` | 1 | 9 | Yes | `804,864` | Yes | **PASS** | `a6600180b0a0` |
| 3 | `BHS80049` | 1 | 10 | Yes | `506,625` | Yes | **PASS** | `d48b3e984d46` |
| 4 | `BHS80007` | 1 | 8 | Yes | `167,310` | Yes | **PASS** | `5e6217852860` |
| 5 | `BHS80041` | 1 | 8 | Yes | `85,714` | Yes | **PASS** | `8e4c4b2e4f08` |

## 3.1 Run Detail: Seed `BHS80040` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `3661824` | **Final Ante:** `11` | **Won Ante 8:** `True`
- **Final State Hash:** `839fa50fed945f145d7107a2a607b683f818a183c34077286f0e6d6c8dfee974`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Goad | Blue Joker, Supernova | - | `720` |
| 2 | The Flint | Shoot the Moon | Director's Cut | `3,021` |
| 3 | The Club | Gros Michel, Half Joker | Clearance Sale | `6,254` |
| 4 | The Water | Acrobat, Photograph | - | `6,534` |
| 5 | The Window | Cavendish | - | `15,225` |
| 6 | The Psychic | Hanging Chad | Crystal Ball | `143,616` |
| 7 | The Mouth | Card Sharp | Omen Globe | `109,440` |
| 8 | Amber Acorn | Blueprint, Hanging Chad, Card Sharp, Cavendish, Photograph, Blueprint | Grabber | `87,480` |
| 9 | The Tooth | - | Seed Money | `422,400` |
| 10 | The Ox | - | Overstock | `1,244,160` |
| 11 | - | - | - | `3,661,824` |

### Peak-Hand Turn Snapshot (Turn `279`, Ante `11`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Straight` -> `149.0 x 24576.0 = 3661824`
- **Jokers:** `Hanging Chad, Card Sharp, Cavendish, Blueprint, Photograph`
- **Vouchers:** `Clearance Sale, Crystal Ball, Director's Cut, Grabber, Omen Globe, Overstock, Seed Money`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 11 R31 | PHASE: selecting_hand
Money: $16 (cap:$50) | Hands: 5 Discards: 0 HandSize: 8 | Score: 0/7,200,000 | BestHand: 1,244,160
ACTIVE BLIND: Small Blind (7,200,000)
VOUCHERS (7): Clearance Sale (All cards and packs in shop are 25% off), Crystal Ball (+1 consumable slot), Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round), Omen Globe (Spectral cards may appear in any Arcana Pack), Overstock (+1 card slot available in shop), Seed Money (Raise interest cap in each round to $10 ($50 bank))
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$1]
  [1] Card Sharp - X3 Mult if played poker hand was already played this round [sell:$2]
  [2] Cavendish - X3 Mult; 1 in 1000 chance destroyed at end of round [sell:$1]
  [3] Blueprint - Copies ability of Joker to the right [sell:$3]
  [4] Photograph [Foil] - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/3) | LastTarot/Planet: The Hanged Man: none
HAND (8): [0] KH(Glass) | [1] QC | [2] QD(Glass) | [3] JH(Glass) | [4] 10H | [5] 9D | [6] 7D | [7] 5D
DECK (8/36 left): S:4 H:1 C:1 D:2 | Ranks: J:1 10:1 9:1 7:1 6:1 4:1 3:1 2:1
HAND LEVELS: Pair Lv11(160x12,p:27), High Card Lv6(55x6,p:15), Two Pair Lv4(80x5,p:6), Straight Lv1(30x4,p:4), Full House Lv1(40x4,p:1) | MostPlayed:Pair
LAST PLAY: High Card (135 x 9,216 = 1,244,160)
HUD: selecting_hand | A11 | $16 | H:5 D:0 | 0/7,200,000 | Boss:The Wheel | Jokers:Hanging Chad,Card Sharp,Cavendish,Blueprint,Photograph
LEGAL TOOLS: play_hand(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,2,3,4,5]}}
</tool_call>
```

## 3.2 Run Detail: Seed `BHS80048` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `804864` | **Final Ante:** `9` | **Won Ante 8:** `True`
- **Final State Hash:** `a6600180b0a0b48d40a5207711506f0ad1962b1dfff16802d8f6a4820b5c35a8`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Head | Supernova, Fortune Teller | - | `625` |
| 2 | The Manacle | Banner, Superposition, Zany Joker | - | `1,720` |
| 3 | The Water | Scary Face, Brainstorm, Abstract Joker | - | `6,840` |
| 4 | The Arm | Hologram, Blue Joker, Hanging Chad | - | `5,598` |
| 5 | The Serpent | Photograph, Golden Ticket | Blank | `27,840` |
| 6 | The Ox | - | Grabber | `68,800` |
| 7 | The Club | Baron | Wasteful | `56,160` |
| 8 | Violet Vessel | Dusk | Tarot Merchant | `230,400` |
| 9 | - | - | Crystal Ball | `804,864` |

### Peak-Hand Turn Snapshot (Turn `319`, Ante `9`)
- **Blind:** `Small Blind` (`bl_small`) | **Score Breakdown:** `Flush` -> `131.0 x 6144.0 = 804864`
- **Jokers:** `Hanging Chad, Golden Ticket, Dusk, Photograph, Brainstorm`
- **Vouchers:** `Blank, Crystal Ball, Grabber, Tarot Merchant, Wasteful`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 9 R25 | PHASE: selecting_hand
Money: $60 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 48,160/110,000 | BestHand: 230,400
ACTIVE BLIND: Small Blind (110,000)
VOUCHERS (5): Blank (Does nothing?), Crystal Ball (+1 consumable slot), Grabber (Permanently gain +1 hand per round), Tarot Merchant (Tarot cards appear 2x more frequently in shop), Wasteful (Permanently gain +1 discard each round)
JOKERS (5/5):
  [0] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [1] Golden Ticket - Played Gold cards earn $4 when scored [sell:$2]
  [2] Dusk - Retrigger all played cards in final hand of round [sell:$2]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Brainstorm - Copies ability of leftmost Joker [sell:$5]
CONSUMABLES (1/3) | LastTarot/Planet: The Devil:
  [0] Temperance - Gives total sell value of all current Jokers, max $50 (targets:0) [sell:$1]
HAND (8): [0] AC | [1] KS(Glass) | [2] JS(Gold) | [3] 10H | [4] 8S | [5] 7S | [6] 7D | [7] 6S
DECK (5/44 left): S:1 H:2 C:1 D:1 | Ranks: Q:1 9:1 6:1 5:1 3:1
HAND LEVELS: Pair Lv7(100x8,p:20), High Card Lv3(25x3,p:20), Flush Lv2(50x6,p:3), Two Pair Lv1(20x2,p:4), Straight Lv1(30x4,p:2), Four of a Kind Lv1(60x7,p:1), Full House Lv1(40x4,p:1) | MostPlayed:High Card
LAST PLAY: Pair (160 x 256 = 40,960) +$20
HUD: selecting_hand | A9 | $60 | H:3 D:0 | 48,160/110,000 | Boss:The Hook | Jokers:Hanging Chad,Golden Ticket,Dusk,Photograph,Brainstorm
LEGAL TOOLS: play_hand(cards 0..7), use_consumable[0], sell_card(jokers:[0, 1, 2, 3, 4]), sell_card(consumables:[0]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1,2,4,5,7]}}
</tool_call>
```

## 3.3 Run Detail: Seed `BHS80049` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `506625` | **Final Ante:** `10` | **Won Ante 8:** `True`
- **Final State Hash:** `d48b3e984d468b5c31a8db02844539df05574931097f29dd668bf55df0c73e7c`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Psychic | Odd Todd | - | `708` |
| 2 | The Wheel | Superposition, Abstract Joker, Photograph | - | `2,685` |
| 3 | The Water | Walkie Talkie | - | `5,060` |
| 4 | The Manacle | Hanging Chad | - | `7,644` |
| 5 | The Fish | Invisible Joker | - | `38,916` |
| 6 | The Flint | Photograph | - | `83,790` |
| 7 | The Tooth | - | - | `126,480` |
| 8 | Cerulean Bell | - | Telescope | `506,625` |
| 9 | The Arm | - | - | `234,900` |
| 10 | - | - | Wasteful | `234,900` |

### Peak-Hand Turn Snapshot (Turn `178`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `High Card` -> `175.0 x 2895.0 = 506625`
- **Jokers:** `Superposition, Abstract Joker, Photograph, Hanging Chad, Photograph`
- **Vouchers:** `Telescope`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R23 | PHASE: selecting_hand
Money: $18 (cap:$25) | Hands: 3 Discards: 4 HandSize: 8 | Score: 52,574/75,000 | BestHand: 126,480
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (1): Telescope (Celestial Packs always contain the Planet for your most played poker hand)
JOKERS (5/5):
  [0] Superposition [Foil] - Create a Tarot if poker hand contains an Ace and a Straight [sell:$3]
  [1] Abstract Joker [Foil] - +3 Mult for each Joker card [sell:$3]
  [2] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [3] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [4] Photograph - First played face card gives X2 Mult when scored [sell:$2]
CONSUMABLES (0/2) | LastTarot/Planet: The Chariot: none
HAND (8): [0] AD(Steel) | [1] KD(Lucky) | [2] QD(BlueSeal) | [3] 8D | [4] 7D | [5] 6S | [6] 3C | [7] 2D
DECK (38/51 left): S:10 H:9 C:11 D:8 | Ranks: A:2 K:4 Q:2 J:3 10:3 9:3 8:2 7:2 6:3 5:4 4:4 3:3 2:3
DECK MODS: Enh:Gold:1 | Seals:PurpleSeal:1 | Special:[Gold A:1,PurpleSeal J:1]
HAND LEVELS: Pair Lv8(115x9,p:16), High Card Lv5(45x5,p:14), Flush Lv4(80x10,p:2), Two Pair Lv2(40x3,p:2), Full House Lv2(65x6,p:0), Straight Lv1(30x4,p:2) | MostPlayed:Pair
LAST PLAY: Straight (194 x 271 = 52,574)
HUD: selecting_hand | A8 | $18 | H:3 D:4 | 52,574/75,000 | Boss:Cerulean Bell | Jokers:Superposition,Abstract Joker,Photograph,Hanging Chad,Photograph
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[1]}}
</tool_call>
```

## 3.4 Run Detail: Seed `BHS80007` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `167310` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `5e621785286013a3f95317f5ccdf57fc2783e96a129e23f7d3098ef64dd59ab3`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Manacle | Zany Joker, Greedy Joker | - | `756` |
| 2 | The Flint | Clever Joker, Droll Joker, Even Steven, Ride the Bus | - | `2,656` |
| 3 | The Eye | Blackboard | - | `4,620` |
| 4 | The House | Half Joker, Fibonacci, Half Joker | - | `9,752` |
| 5 | The Arm | Hologram, Stuntman | - | `43,092` |
| 6 | The Needle | - | - | `41,958` |
| 7 | The Club | - | - | `167,310` |
| 8 | Cerulean Bell | - | - | `83,694` |

### Peak-Hand Turn Snapshot (Turn `179`, Ante `7`)
- **Blind:** `The Club` (`bl_club`) | **Score Breakdown:** `Pair` -> `312.0 x 536.25 = 167310`
- **Jokers:** `Ride the Bus, Fibonacci, Blackboard, Hologram, Stuntman`
- **Vouchers:** `none`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 7 R21 | PHASE: selecting_hand
Money: $15 (cap:$25) | Hands: 4 Discards: 4 HandSize: 6 | Score: 0/70,000 | BestHand: 82,170
ACTIVE BLIND: The Club (70,000): All Club cards are debuffed
JOKERS (5/5):
  [0] Ride the Bus (now:+14M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [1] Fibonacci - Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored [sell:$4]
  [2] Blackboard - X3 Mult if all cards held in hand are Spades or Clubs [sell:$3]
  [3] Hologram (now:x3.25M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
  [4] Stuntman - +250 Chips, -2 hand size [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Justice: none
HAND (6): [0] AS(Glass) | [1] AH(Glass) | [2] KH(Bonus) | [3] JH | [4] 6S | [5] 5S
DECK (55/61 left): S:12 H:12 C:15 D:15 Stone:1 | Ranks: A:6 K:3 Q:4 J:3 10:4 9:4 8:4 7:5 6:4 5:3 4:4 3:5 2:5
DECK MODS: Enh:Glass:3,Steel:3,Stone:1,Lucky:1,Mult:1,Bonus:1 | Ed:Foil:1 | Seals:GoldSeal:1 | Special:[Glass A:2,Steel A:2,Glass Q:1,Stone Stone:1]
HAND LEVELS: High Card Lv4(35x4,p:10), Pair Lv3(40x4,p:5), Two Pair Lv2(40x3,p:5), Flush Lv2(50x6,p:3), Full House Lv1(40x4,p:3), Straight Lv1(30x4,p:2), Straight Flush Lv1(100x8,p:1), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Two Pair (332 x 247.5 = 82,170)
HUD: selecting_hand | A7 | $15 | H:4 D:4 | 0/70,000 | Boss:The Club | Jokers:Ride the Bus,Fibonacci,Blackboard,Hologram,Stuntman
LEGAL TOOLS: play_hand(cards 0..5), discard(cards 0..5), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1,2,3]}}
</tool_call>
```

## 3.5 Run Detail: Seed `BHS80041` (Stake 1)

- **Verdict:** `PASS` | **Replay Verified:** `True`
- **Replayed Best Hand:** `85714` | **Final Ante:** `8` | **Won Ante 8:** `True`
- **Final State Hash:** `8e4c4b2e4f08370499d9c2f65f98a427eb6ebb955e004278e8d9edff166d218a`

### Ante-by-Ante Build Timeline
| Ante | Bosses Faced | Jokers Gained | Vouchers | Peak Hand |
|---:|---|---|---|---:|
| 1 | The Pillar | Half Joker | - | `315` |
| 2 | The Manacle | Ride the Bus, Superposition, Sly Joker | Grabber | `736` |
| 3 | The Eye | Misprint, Ramen, Hologram | - | `4,440` |
| 4 | The Needle | - | Director's Cut | `7,342` |
| 5 | The Serpent | Hanging Chad | - | `30,121` |
| 6 | The House | - | - | `27,144` |
| 7 | The Tooth | - | Retcon | `39,271` |
| 8 | Crimson Heart | Photograph, Superposition | Reroll Surplus | `85,714` |

### Peak-Hand Turn Snapshot (Turn `243`, Ante `8`)
- **Blind:** `Big Blind` (`bl_big`) | **Score Breakdown:** `Pair` -> `185.0 x 463.3199999999997 = 85714`
- **Jokers:** `Ride the Bus, Hanging Chad, Ramen, Photograph, Hologram`
- **Vouchers:** `Director's Cut, Grabber, Retcon`

**Exact Prompt Observation:**
```text
BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand
Money: $38 (cap:$25) | Hands: 5 Discards: 3 HandSize: 8 | Score: 0/75,000 | BestHand: 39,271
ACTIVE BLIND: Big Blind (75,000)
VOUCHERS (3): Director's Cut (Reroll Boss Blind 1 time per Ante ($10 per roll)), Grabber (Permanently gain +1 hand per round), Retcon (Reroll Boss Blind unlimited times ($10 per roll))
JOKERS (5/5):
  [0] Ride the Bus (now:+36M) - Gains +1 Mult per consecutive hand without a scoring face card [sell:$3]
  [1] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]
  [2] Ramen (now:x1.17M) - X2 Mult, loses X0.01 Mult per card discarded [sell:$3]
  [3] Photograph - First played face card gives X2 Mult when scored [sell:$2]
  [4] Hologram (now:x3M) - Gains X0.25 Mult each time a playing card is added to deck [sell:$3]
CONSUMABLES (0/2) | LastTarot/Planet: Death: none
HAND (8): [0] QS | [1] QS | [2] 8H | [3] 6D | [4] 5D | [5] 4C(Steel) | [6] 4D | [7] Stone(GoldSeal)
DECK (45/58 left): S:11 H:9 C:13 D:10 Wild:1 Stone:2 | Ranks: A:4 K:4 Q:2 J:3 10:4 9:6 8:3 7:4 6:2 5:2 4:2 3:4 2:3
DECK MODS: Enh:Mult:3,Glass:2,Stone:2,Steel:1,Gold:1,Wild:1 | Ed:Holo:1 | Seals:PurpleSeal:3,BlueSeal:1 | Special:[PurpleSeal Glass A:1,PurpleSeal Steel K:1,Gold A:1,PurpleSeal K:1]
HAND LEVELS: Pair Lv10(145x11,p:20), High Card Lv4(35x4,p:18), Two Pair Lv4(80x5,p:3), Flush Lv3(65x8,p:0), Full House Lv2(65x6,p:0), Three of a Kind Lv1(30x3,p:1) | MostPlayed:High Card
LAST PLAY: Pair (170 x 186.7 = 31,732)
HUD: selecting_hand | A8 | $38 | H:5 D:3 | 0/75,000 | Boss:Crimson Heart | Jokers:Ride the Bus,Hanging Chad,Ramen,Photograph,Hologram
LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7), sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, sort_hand(rank|suit), swap_joker, reorder_jokers
```

**Exact Raw Model Output:**
```text
<tool_call>
{"name":"play_hand","arguments":{"cards":[0,1]}}
</tool_call>
```


"""Verified, strictly neutral vanilla Balatro 1.0.1o hover-tooltip tables.

Fixes all blank and corrupted strings in `jackdaw` v1.3.0 `centers.json` (e.g.,
`c_fool`, `j_acrobat`, `j_duo`, `j_trio`, `j_family`, `j_tribe`, `j_loyalty_card`,
`j_seeing_double`, `j_stencil`, `j_baron`, `j_photograph`, `j_hanging_chad`, all
32 Vouchers, all 18 Spectrals, all 24 Skip Tags) and handles vanilla Balatro Lua
key typos (`j_caino`, `j_trousers`, `c_heirophant`, `j_ring_master`, `j_mail`,
`j_selzer`, `j_gluttenous_joker`, `j_8_ball`).

Strictly human-equivalent: contains ONLY factual vanilla Balatro UI descriptions
with ZERO strategy coaching and ZERO synthetic role tags (`[xM]`, `[+M]`, etc.).
"""

from __future__ import annotations

from typing import Any

from jackdaw.engine import data as jdata

_CENTERS: dict[str, dict[str, Any]] | None = None
_BLINDS: dict[str, dict[str, Any]] | None = None
_TAGS: dict[str, dict[str, Any]] | None = None


def load_jackdaw_tables() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Lazy-load static read-only metadata tables from `jackdaw.engine.data`."""
    global _CENTERS, _BLINDS, _TAGS
    if _CENTERS is None:
        _CENTERS = jdata.load("centers")
        _BLINDS = jdata.load("blinds")
        _TAGS = jdata.load("tags")
    assert _CENTERS is not None and _BLINDS is not None and _TAGS is not None
    return _CENTERS, _BLINDS, _TAGS


SUIT_SHORT: dict[str, str] = {
    "Spades": "S",
    "Hearts": "H",
    "Clubs": "C",
    "Diamonds": "D",
}

RANK_SHORT: dict[str, str] = {
    "Ace": "A",
    "King": "K",
    "Queen": "Q",
    "Jack": "J",
    "10": "10",
    "9": "9",
    "8": "8",
    "7": "7",
    "6": "6",
    "5": "5",
    "4": "4",
    "3": "3",
    "2": "2",
}

RANK_ORDER: tuple[str, ...] = ("A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2")

STAKE_NAMES: dict[int, str] = {
    1: "White Stake",
    2: "Red Stake",
    3: "Green Stake",
    4: "Black Stake",
    5: "Blue Stake",
    6: "Purple Stake",
    7: "Orange Stake",
    8: "Gold Stake",
}

ENHANCEMENT_NAMES: dict[str, str] = {
    "m_bonus": "Bonus",
    "m_mult": "Mult",
    "m_wild": "Wild",
    "m_glass": "Glass",
    "m_steel": "Steel",
    "m_stone": "Stone",
    "m_gold": "Gold",
    "m_lucky": "Lucky",
}

EDITION_NAMES: dict[str, str] = {
    "foil": "Foil",
    "holo": "Holo",
    "polychrome": "Poly",
    "negative": "Neg",
    "e_foil": "Foil",
    "e_holo": "Holo",
    "e_polychrome": "Poly",
    "e_negative": "Neg",
}

SEAL_NAMES: dict[str, str] = {
    "Red": "RedSeal",
    "Blue": "BlueSeal",
    "Gold": "GoldSeal",
    "Purple": "PurpleSeal",
}

# All 28 vanilla Boss Blinds: exact neutral human-visible rule text.
BOSS_RULES: dict[str, str] = {
    "bl_arm": "Decreases level of played poker hand",
    "bl_club": "All Club cards are debuffed",
    "bl_eye": "No repeat hand types this round",
    "bl_fish": "Cards drawn face down after each hand played",
    "bl_flint": "Base Chips and Mult are halved",
    "bl_goad": "All Spade cards are debuffed",
    "bl_head": "All Heart cards are debuffed",
    "bl_hook": "Discards 2 random cards per hand played",
    "bl_house": "First hand is drawn face down",
    "bl_manacle": "-1 Hand Size",
    "bl_mark": "All face cards are drawn face down",
    "bl_mouth": "Play only 1 hand type this round",
    "bl_needle": "Play only 1 hand",
    "bl_ox": "Playing most-played hand sets money to $0",
    "bl_pillar": "Cards played previously this Ante are debuffed",
    "bl_plant": "All face cards are debuffed",
    "bl_psychic": "Must play 5 cards",
    "bl_serpent": "After Play or Discard, always draw 3 cards",
    "bl_tooth": "Lose $1 per card played",
    "bl_wall": "Extra large blind (4x)",
    "bl_water": "Start with 0 discards",
    "bl_wheel": "1 in 7 cards get drawn face down",
    "bl_window": "All Diamond cards are debuffed",
    "bl_final_acorn": "Flips and shuffles all Joker cards",
    "bl_final_bell": "Forces 1 card to always be selected",
    "bl_final_heart": "One random Joker disabled every hand",
    "bl_final_leaf": "All cards debuffed until 1 Joker sold",
    "bl_final_vessel": "Very large blind (6x)",
}

# All 24 vanilla Skip Tags: neutral hover tooltips.
TAG_TOOLTIPS: dict[str, str] = {
    "tag_boss": "Rerolls the Boss Blind",
    "tag_buffoon": "Gives a free Mega Buffoon Pack",
    "tag_charm": "Gives a free Mega Arcana Pack",
    "tag_coupon": "Initial cards and booster packs in next shop are free",
    "tag_d_six": "Rerolls in next shop start at $0",
    "tag_double": "Gives a copy of the next selected Tag (excluding Double Tag)",
    "tag_economy": "Doubles your money (max +$40)",
    "tag_ethereal": "Gives a free Spectral Pack",
    "tag_foil": "Next base edition shop Joker is free and becomes Foil (+50 Chips)",
    "tag_garbage": "Gives $1 per unused discard this run",
    "tag_handy": "Gives $1 per played hand this run",
    "tag_holo": "Next base edition shop Joker is free and becomes Holographic (+10 Mult)",
    "tag_investment": "After defeating the Boss Blind, gain $25",
    "tag_juggle": "+3 hand size next round",
    "tag_meteor": "Gives a free Mega Celestial Pack",
    "tag_negative": "Next base edition shop Joker is free and becomes Negative (+1 Joker slot)",
    "tag_orbital": "Upgrade named poker hand by 3 levels",
    "tag_polychrome": "Next base edition shop Joker is free and becomes Polychrome (X1.5 Mult)",
    "tag_rare": "Shop has a free Rare Joker",
    "tag_skip": "Gives $5 per skipped Blind this run",
    "tag_standard": "Gives a free Mega Standard Pack",
    "tag_top_up": "Create up to 2 Common Jokers (if room)",
    "tag_uncommon": "Shop has a free Uncommon Joker",
    "tag_voucher": "Adds one Voucher to the next shop",
}

# All 32 vanilla Vouchers: neutral hover tooltips.
VOUCHER_TOOLTIPS: dict[str, str] = {
    "v_overstock_norm": "+1 card slot available in shop",
    "v_overstock_plus": "+1 card slot available in shop (4 total)",
    "v_clearance_sale": "All cards and packs in shop are 25% off",
    "v_liquidation": "All cards and packs in shop are 50% off",
    "v_hone": "Foil, Holographic, and Polychrome cards appear 2x more often",
    "v_glow_up": "Foil, Holographic, and Polychrome cards appear 4x more often",
    "v_reroll_surplus": "Rerolls cost $2 less",
    "v_reroll_glut": "Rerolls cost an additional $2 less ($4 total discount)",
    "v_crystal_ball": "+1 consumable slot",
    "v_omen_globe": "Spectral cards may appear in any Arcana Pack",
    "v_telescope": "Celestial Packs always contain the Planet for your most played poker hand",
    "v_observatory": "Planet cards in consumable area give X1.5 Mult for their specified poker hand",
    "v_grabber": "Permanently gain +1 hand per round",
    "v_nacho_tong": "Permanently gain an additional +1 hand per round",
    "v_wasteful": "Permanently gain +1 discard each round",
    "v_recyclomancy": "Permanently gain an additional +1 discard each round",
    "v_tarot_merchant": "Tarot cards appear 2x more frequently in shop",
    "v_tarot_tycoon": "Tarot cards appear 4x more frequently in shop",
    "v_planet_merchant": "Planet cards appear 2x more frequently in shop",
    "v_planet_tycoon": "Planet cards appear 4x more frequently in shop",
    "v_seed_money": "Raise interest cap in each round to $10 ($50 bank)",
    "v_money_tree": "Raise interest cap in each round to $20 ($100 bank)",
    "v_blank": "Does nothing?",
    "v_antimatter": "+1 Joker slot",
    "v_magic_trick": "Playing cards can be purchased from the shop",
    "v_illusion": "Playing cards in shop may have an Enhancement, Edition, and/or Seal",
    "v_hieroglyph": "-1 Ante, -1 hand each round",
    "v_petroglyph": "-1 Ante, -1 discard each round",
    "v_directors_cut": "Reroll Boss Blind 1 time per Ante ($10 per roll)",
    "v_retcon": "Reroll Boss Blind unlimited times ($10 per roll)",
    "v_paint_brush": "+1 hand size",
    "v_palette": "+1 hand size",
}

# All 22 Tarots, 18 Spectrals, 12 Planets: exact neutral descriptions + target counts.
CONSUMABLE_TOOLTIPS: dict[str, str] = {
    # 22 Tarots
    "c_fool": "Creates the last Tarot or Planet card used during this run (targets:0)",
    "c_magician": "Enhances 1-2 selected cards to Lucky Cards (targets:1-2)",
    "c_high_priestess": "Creates up to 2 random Planet cards (targets:0)",
    "c_empress": "Enhances 1-2 selected cards to Mult Cards +4 Mult (targets:1-2)",
    "c_emperor": "Creates up to 2 random Tarot cards (targets:0)",
    "c_heirophant": "Enhances 1-2 selected cards to Bonus Cards +30 Chips (targets:1-2)",
    "c_lovers": "Enhances 1 selected card into a Wild Card (targets:1)",
    "c_chariot": "Enhances 1 selected card into a Steel Card X1.5 Mult in hand (targets:1)",
    "c_justice": "Enhances 1 selected card into a Glass Card X2 Mult, 1/4 break (targets:1)",
    "c_hermit": "Doubles money, max +$20 (targets:0)",
    "c_wheel_of_fortune": "1 in 4 chance to add Foil, Holo, or Poly to a random Joker (targets:0)",
    "c_strength": "Increases rank of 1-2 selected cards by 1 (targets:1-2)",
    "c_hanged_man": "Destroys 1-2 selected cards (targets:1-2)",
    "c_death": "Select 2 cards: converts the left card into the right card (targets:2)",
    "c_temperance": "Gives total sell value of all current Jokers, max $50 (targets:0)",
    "c_devil": "Enhances 1 selected card into a Gold Card +$3 in hand (targets:1)",
    "c_tower": "Enhances 1 selected card into a Stone Card +50 Chips (targets:1)",
    "c_star": "Converts 1-3 selected cards to Diamonds (targets:1-3)",
    "c_moon": "Converts 1-3 selected cards to Clubs (targets:1-3)",
    "c_sun": "Converts 1-3 selected cards to Hearts (targets:1-3)",
    "c_judgement": "Creates a random Joker card (targets:0)",
    "c_world": "Converts 1-3 selected cards to Spades (targets:1-3)",
    # 18 Spectrals
    "c_familiar": "Destroy 1 random card in hand, add 3 random Enhanced face cards (targets:0)",
    "c_grim": "Destroy 1 random card in hand, add 2 random Enhanced Aces (targets:0)",
    "c_incantation": "Destroy 1 random card in hand, add 4 random Enhanced numbered cards (targets:0)",
    "c_talisman": "Add a Gold Seal to 1 selected card in hand (targets:1)",
    "c_aura": "Add Foil, Holographic, or Polychrome to 1 selected card in hand (targets:1)",
    "c_wraith": "Creates a random Rare Joker, sets money to $0 (targets:0)",
    "c_sigil": "Converts all cards in hand to a single random suit (targets:0)",
    "c_ouija": "Converts all cards in hand to a single random rank, -1 hand size (targets:0)",
    "c_ectoplasm": "Add Negative to a random Joker, -1 hand size (targets:0)",
    "c_immolate": "Destroys 5 random cards in hand, gain $20 (targets:0)",
    "c_ankh": "Create a copy of a random Joker, destroy all other Jokers (targets:0)",
    "c_deja_vu": "Add a Red Seal to 1 selected card in hand (targets:1)",
    "c_hex": "Add Polychrome to a random Joker, destroy all other Jokers (targets:0)",
    "c_trance": "Add a Blue Seal to 1 selected card in hand (targets:1)",
    "c_medium": "Add a Purple Seal to 1 selected card in hand (targets:1)",
    "c_cryptid": "Create 2 copies of 1 selected card in hand (targets:1)",
    "c_soul": "Creates a Legendary Joker (targets:0)",
    "c_black_hole": "Upgrade every poker hand by 1 level (targets:0)",
    # 12 Planets
    "c_pluto": "Level up High Card (+10 Chips, +1 Mult) (targets:0)",
    "c_mercury": "Level up Pair (+15 Chips, +1 Mult) (targets:0)",
    "c_uranus": "Level up Two Pair (+20 Chips, +1 Mult) (targets:0)",
    "c_venus": "Level up Three of a Kind (+20 Chips, +2 Mult) (targets:0)",
    "c_saturn": "Level up Straight (+30 Chips, +3 Mult) (targets:0)",
    "c_jupiter": "Level up Flush (+15 Chips, +2 Mult) (targets:0)",
    "c_earth": "Level up Full House (+25 Chips, +2 Mult) (targets:0)",
    "c_mars": "Level up Four of a Kind (+30 Chips, +3 Mult) (targets:0)",
    "c_neptune": "Level up Straight Flush (+40 Chips, +4 Mult) (targets:0)",
    "c_planet_x": "Level up Five of a Kind (+35 Chips, +3 Mult) (targets:0)",
    "c_ceres": "Level up Flush House (+40 Chips, +4 Mult) (targets:0)",
    "c_eris": "Level up Flush Five (+50 Chips, +3 Mult) (targets:0)",
}

# All 150 vanilla Jokers: verified neutral vanilla Balatro 1.0.1o tooltip text.
JOKER_TOOLTIPS: dict[str, str] = {
    "j_8_ball": "1 in 4 chance per scored 8 to create a Tarot card",
    "j_abstract": "+3 Mult for each Joker card",
    "j_acrobat": "X3 Mult on final hand of round",
    "j_ancient": "Each played card of active suit gives X1.5 Mult when scored",
    "j_arrowhead": "Played Spades give +50 Chips when scored",
    "j_astronomer": "All Planet cards and Celestial Packs in shop are free",
    "j_banner": "+30 Chips for each remaining discard",
    "j_baron": "Each King held in hand gives X1.5 Mult",
    "j_baseball": "Uncommon Jokers each give X1.5 Mult",
    "j_blackboard": "X3 Mult if all cards held in hand are Spades or Clubs",
    "j_bloodstone": "1 in 2 chance for played Hearts to give X1.5 Mult when scored",
    "j_blue_joker": "+2 Chips for each remaining card in deck",
    "j_blueprint": "Copies ability of Joker to the right",
    "j_bootstraps": "+2 Mult for every $5 you have",
    "j_brainstorm": "Copies ability of leftmost Joker",
    "j_bull": "+2 Chips for each $1 you have",
    "j_burglar": "When Blind selected, gain +3 Hands and lose all discards",
    "j_burnt": "Upgrade level of first discarded poker hand each round",
    "j_business": "Played face cards have 1 in 2 chance to give $2 when scored",
    "j_caino": "Gains X1 Mult when a face card is destroyed",
    "j_campfire": "Gains X0.25 Mult per card sold, resets on Boss Blind defeat",
    "j_card_sharp": "X3 Mult if played poker hand was already played this round",
    "j_cartomancer": "Create a Tarot card when Blind is selected",
    "j_castle": "Gains +3 Chips per discarded card of active suit",
    "j_cavendish": "X3 Mult; 1 in 1000 chance destroyed at end of round",
    "j_ceremonial": "On Blind select, destroy Joker to right and add 2x its sell value to Mult",
    "j_certificate": "At round start, add random playing card with random seal to hand",
    "j_chaos": "1 free Reroll per shop",
    "j_chicot": "Disables effect of every Boss Blind",
    "j_clever": "+80 Chips if played hand contains a Two Pair",
    "j_cloud_9": "Earn $1 for each 9 in full deck at end of round",
    "j_constellation": "Gains X0.1 Mult every time a Planet card is used",
    "j_crafty": "+80 Chips if played hand contains a Flush",
    "j_crazy": "+12 Mult if played hand contains a Straight",
    "j_credit_card": "Go up to -$20 in debt",
    "j_delayed_grat": "Earn $2 per discard if no discards used by end of round",
    "j_devious": "+100 Chips if played hand contains a Straight",
    "j_diet_cola": "Sell this card to create a free Double Tag",
    "j_dna": "If first hand of round is 1 card, add permanent copy to deck and draw it",
    "j_drivers_license": "X3 Mult if at least 16 Enhanced cards in full deck",
    "j_droll": "+10 Mult if played hand contains a Flush",
    "j_drunkard": "+1 discard each round",
    "j_duo": "X2 Mult if played hand contains a Pair",
    "j_dusk": "Retrigger all played cards in final hand of round",
    "j_egg": "Gains $3 of sell value at end of round",
    "j_erosion": "+4 Mult for each card below starting deck size",
    "j_even_steven": "Played even cards (10,8,6,4,2) give +4 Mult when scored",
    "j_faceless": "Earn $5 if 3+ face cards are discarded at once",
    "j_family": "X4 Mult if played hand contains a Four of a Kind",
    "j_fibonacci": "Played Ace, 2, 3, 5, or 8 gives +8 Mult when scored",
    "j_flash": "Gains +2 Mult per reroll in shop",
    "j_flower_pot": "X3 Mult if hand has a Diamond, Club, Heart, and Spade",
    "j_fortune_teller": "+1 Mult per Tarot card used this run",
    "j_four_fingers": "Flushes and Straights can be made with 4 cards",
    "j_gift": "Add $1 sell value to every Joker and Consumable at end of round",
    "j_glass": "Gains X0.75 Mult for every Glass Card destroyed",
    "j_gluttenous_joker": "Played Clubs give +3 Mult when scored",
    "j_golden": "Earn $4 at end of round",
    "j_greedy_joker": "Played Diamonds give +3 Mult when scored",
    "j_green_joker": "+1 Mult per hand played, -1 Mult per discard",
    "j_gros_michel": "+15 Mult; 1 in 6 chance destroyed at end of round",
    "j_hack": "Retrigger each played 2, 3, 4, or 5",
    "j_half": "+20 Mult if played hand has 3 or fewer cards",
    "j_hallucination": "1 in 2 chance to create a Tarot when any Booster Pack is opened",
    "j_hanging_chad": "Retrigger first played scoring card 2 additional times",
    "j_hiker": "Every played card permanently gains +5 Chips when scored",
    "j_hit_the_road": "Gains X0.5 Mult per Jack discarded this round",
    "j_hologram": "Gains X0.25 Mult each time a playing card is added to deck",
    "j_ice_cream": "+100 Chips, -5 Chips per hand played",
    "j_idol": "Played cards of active rank and suit give X2 Mult when scored",
    "j_invisible": "After 2 rounds, sell to duplicate a random Joker",
    "j_joker": "+4 Mult",
    "j_jolly": "+8 Mult if played hand contains a Pair",
    "j_juggler": "+1 hand size",
    "j_loyalty_card": "X4 Mult every 6 hands played",
    "j_luchador": "Sell this card to disable current Boss Blind",
    "j_lucky_cat": "Gains X0.25 Mult each time a Lucky card triggers",
    "j_lusty_joker": "Played Hearts give +3 Mult when scored",
    "j_mad": "+10 Mult if played hand contains a Two Pair",
    "j_madness": "On Small/Big Blind select, gain X0.5 Mult and destroy a random Joker",
    "j_mail": "Earn $5 for each discarded card of active rank",
    "j_marble": "Adds one Stone card to deck when Blind is selected",
    "j_matador": "Earn $8 if played hand triggers Boss Blind ability",
    "j_merry_andy": "+3 discards each round, -1 hand size",
    "j_midas_mask": "All played face cards become Gold cards when scored",
    "j_mime": "Retrigger all card held in hand abilities",
    "j_misprint": "+0 to +23 Mult",
    "j_mr_bones": "Prevents Death if chips >= 25% of blind (self destructs)",
    "j_mystic_summit": "+15 Mult when 0 discards remaining",
    "j_obelisk": "Gains X0.2 Mult per consecutive hand not playing most played hand",
    "j_odd_todd": "Played odd cards (A,9,7,5,3) give +31 Chips when scored",
    "j_onyx_agate": "Played Clubs give +7 Mult when scored",
    "j_oops": "Doubles all listed probabilities",
    "j_order": "X3 Mult if played hand contains a Straight",
    "j_pareidolia": "All cards are considered face cards",
    "j_perkeo": "Creates a Negative copy of 1 random held consumable at end of shop",
    "j_photograph": "First played face card gives X2 Mult when scored",
    "j_popcorn": "+20 Mult, -4 Mult per round played",
    "j_raised_fist": "Adds 2x rank of lowest card held in hand to Mult",
    "j_ramen": "X2 Mult, loses X0.01 Mult per card discarded",
    "j_red_card": "Gains +3 Mult when any Booster Pack is skipped",
    "j_reserved_parking": "Each face card held in hand has 1 in 2 chance to give $1",
    "j_ride_the_bus": "Gains +1 Mult per consecutive hand without a scoring face card",
    "j_riff_raff": "When Blind is selected, create 2 Common Jokers",
    "j_ring_master": "Joker, Tarot, Planet, and Spectral cards may appear multiple times",
    "j_rocket": "Earn $1 at end of round (+$2 payout per Boss Blind defeated)",
    "j_rough_gem": "Played Diamonds earn $1 when scored",
    "j_runner": "Gains +15 Chips if played hand contains a Straight",
    "j_satellite": "Earn $1 at end of round per unique Planet card used this run",
    "j_scary_face": "Played face cards give +30 Chips when scored",
    "j_scholar": "Played Aces give +20 Chips and +4 Mult when scored",
    "j_seance": "If poker hand is Straight Flush, create a random Spectral card",
    "j_seeing_double": "X2 Mult if hand has a scoring Club and a scoring card of another suit",
    "j_selzer": "Retrigger all played cards for the next 10 hands",
    "j_shoot_the_moon": "Each Queen held in hand gives +13 Mult",
    "j_shortcut": "Allows Straights with gaps of 1 rank",
    "j_sixth_sense": "If first hand of round is a single 6, destroy it and create a Spectral",
    "j_sly": "+50 Chips if played hand contains a Pair",
    "j_smeared": "Hearts/Diamonds count as same suit; Spades/Clubs count as same suit",
    "j_smiley": "Played face cards give +5 Mult when scored",
    "j_sock_and_buskin": "Retrigger all played face cards",
    "j_space": "1 in 4 chance to upgrade level of played poker hand",
    "j_splash": "Every played card counts in scoring",
    "j_square": "Gains +4 Chips if played hand has exactly 4 cards",
    "j_steel_joker": "X0.2 Mult for each Steel Card in full deck",
    "j_stencil": "X1 Mult for each empty Joker slot (Joker Stencil included)",
    "j_stone": "+25 Chips for each Stone Card in full deck",
    "j_stuntman": "+250 Chips, -2 hand size",
    "j_supernova": "Adds times poker hand was played this run to Mult",
    "j_superposition": "Create a Tarot if poker hand contains an Ace and a Straight",
    "j_swashbuckler": "Adds sell value of all other owned Jokers to Mult",
    "j_throwback": "X0.25 Mult for each Blind skipped this run",
    "j_ticket": "Played Gold cards earn $4 when scored",
    "j_to_the_moon": "Extra $1 interest per $5 at end of round",
    "j_todo_list": "Earn $4 if played hand matches active poker hand",
    "j_trading": "If first discard of round is 1 card, destroy it and earn $3",
    "j_tribe": "X2 Mult if played hand contains a Flush",
    "j_triboulet": "Played Kings and Queens each give X2 Mult when scored",
    "j_trio": "X3 Mult if played hand contains a Three of a Kind",
    "j_troubadour": "+2 hand size, -1 hand each round",
    "j_trousers": "Gains +2 Mult if played hand contains a Two Pair",
    "j_turtle_bean": "+5 hand size, reduces by 1 every round",
    "j_vagabond": "Create a Tarot card if hand is played with $4 or less",
    "j_vampire": "Gains X0.1 Mult per scoring Enhanced card, removes Enhancement",
    "j_walkie_talkie": "Played 10 or 4 gives +10 Chips and +4 Mult when scored",
    "j_wee": "Gains +8 Chips per scored 2",
    "j_wily": "+100 Chips if played hand contains a Three of a Kind",
    "j_wrathful_joker": "Played Spades give +3 Mult when scored",
    "j_yorick": "Gains X1 Mult every 23 cards discarded",
    "j_zany": "+12 Mult if played hand contains a Three of a Kind",
}

ALL_CENTER_TOOLTIPS: dict[str, str] = {
    **JOKER_TOOLTIPS,
    **CONSUMABLE_TOOLTIPS,
    **VOUCHER_TOOLTIPS,
}

# Keys that have Lua-typo aliases people might look up
_KEY_ALIASES: dict[str, str] = {
    "j_canio": "j_caino",
    "j_spare_trousers": "j_trousers",
    "c_hierophant": "c_heirophant",
    "j_showman": "j_ring_master",
    "j_mail_in_rebate": "j_mail",
    "j_seltzer": "j_selzer",
    "j_gluttonous_joker": "j_gluttenous_joker",
}


def canonical_center_key(key: str) -> str:
    """Resolve common spelling variants to Jackdaw's exact Lua center key."""
    return _KEY_ALIASES.get(key, key)


def center_name(key: str | None) -> str:
    """Human-visible name for any center key (Joker/Consumable/Voucher/Booster/Back)."""
    if not key:
        return "??"
    ck = canonical_center_key(key)
    centers, _, _ = load_jackdaw_tables()
    c = centers.get(ck)
    if c and c.get("name"):
        return str(c["name"])
    return ck


def center_tooltip(key: str | None) -> str:
    """Strictly neutral vanilla Balatro tooltip text for any center key."""
    if not key:
        return ""
    ck = canonical_center_key(key)
    if ck in ALL_CENTER_TOOLTIPS:
        return ALL_CENTER_TOOLTIPS[ck]
    centers, _, _ = load_jackdaw_tables()
    c = centers.get(ck)
    if not c:
        return ""
    if c.get("set") == "Booster":
        cfg = c.get("config") or {}
        extra = cfg.get("extra", "?") if isinstance(cfg, dict) else "?"
        choose = cfg.get("choose", 1) if isinstance(cfg, dict) else 1
        return f"Choose {choose} of {extra}"
    eff = str(c.get("effect") or "").strip()
    return eff


def blind_name(key: str | None) -> str:
    if not key:
        return "Unknown Blind"
    _, blinds, _ = load_jackdaw_tables()
    b = blinds.get(key)
    if b and b.get("name"):
        return str(b["name"])
    return key


def blind_rule(key: str | None) -> str:
    if not key:
        return ""
    return BOSS_RULES.get(key, "")


def tag_name(key: str | None) -> str:
    if not key:
        return ""
    _, _, tags = load_jackdaw_tables()
    t = tags.get(key)
    if t and t.get("name"):
        return str(t["name"])
    return key


def tag_tooltip(key: str | None, orbital_hand: str | None = None) -> str:
    if not key:
        return ""
    base = TAG_TOOLTIPS.get(key, "")
    if key == "tag_orbital" and orbital_hand:
        return f"Upgrade {orbital_hand} by 3 levels"
    return base


def deck_name(back_key: str | None) -> str:
    if not back_key:
        return "Red Deck"
    return center_name(back_key)


def stake_name(stake: int) -> str:
    return STAKE_NAMES.get(int(stake), f"Stake {stake}")

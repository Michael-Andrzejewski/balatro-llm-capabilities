"""Mint strictly disjoint WSP dev/cold/minpair/planet datasets and a zero-overlap 64-sentence Kill Gate.

All newly generated Balatro datasets are checked against EVERY pre-existing JSONL in
`data/mechinterp_blind_gym/` AND against each other on BOTH:
  - exact ordered 8-card tuple `tuple(hand)`
  - sorted 8-card multiset `tuple(sorted(hand))`

Outputs under `data/mechinterp_blind_gym/`:
  1. `all13_wsp_dev_260.jsonl`         (20 x 13 = 260, dev tuning/selection only)
  2. `all13_wsp_cold_260.jsonl`        (20 x 13 = 260, QUARANTINED cold test set)
  3. `all13_minpairs_160.jsonl`        (80 select + 80 score pairs = 320 hands; strict 1-card suit flip!)
  4. `planet_conflict_dev_60.jsonl`    (60 Flush + Two Pair conflict hands for Stage 3 dev/fitting)
  5. `planet_conflict_cold_100.jsonl`  (100 Flush + Two Pair conflict hands, QUARANTINED cold eval)
  6. `planet_distractor_cold_40.jsonl` (40 Flush-only NO-Two-Pair hands, QUARANTINED specificity check)
  7. `english_gate_64.json`            (64-sentence general English/math/code/JSON Kill Gate,
                                        verified 0 shared 3-grams & max Jaccard < 0.25 vs K_0 corpus!)
"""

from __future__ import annotations

import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.mechinterp_blind_gym.all13_gym import (
    ALL_13_HANDS,
    NON_ROYAL_STRAIGHTS,
    RANK_CHIPS,
    RANK_VAL,
    RANKS,
    ROYAL_SET,
    STRAIGHT_FROZENSETS,
    SUITS,
    VAL_TO_RANK,
    _sample_hand_for_type,
    evaluate_balatro_13,
    make_row,
    parse_card,
    solve_best_hand_13,
)
from src.wsp_toolkit import GENERAL_CALIBRATION_CORPUS

BASE_DIR = Path("data/mechinterp_blind_gym")

# 64 genuinely diverse neutral English, math, code, SQL, JSON, and reasoning sentences
# designed to have ZERO topic/paraphrase overlap with wsp_toolkit.GENERAL_CALIBRATION_CORPUS.
ENGLISH_GATE_64: list[str] = [
    # World geography, history & culture (16)
    "The Amazon River discharges more fresh water into the Atlantic than the next several largest rivers combined.",
    "Carthage controlled maritime commerce across the western Mediterranean until the Punic Wars ended its dominance.",
    "Japanese woodblock prints from the Edo period depicted urban theater actors, travelers, and coastal landscapes.",
    "Lake Baikal in Siberia holds roughly one fifth of all unfrozen surface freshwater on the planet.",
    "Medieval guilds regulated apprenticeships, craft quality standards, and market pricing inside European walled towns.",
    "Polynesian navigators crossed open Pacific swells by reading star risings, swell refraction, and seabird flight paths.",
    "The Atacama Desert sits between the Andes and coastal currents that block moisture for decades at a stretch.",
    "Gothic cathedrals replaced thick load-bearing walls with pointed arches, ribbed vaults, and flying buttresses.",
    "Timbuktu flourished as a scholarly hub where manuscript workshops copied treatises on astronomy, jurisprudence, and poetry.",
    "Iceland generates nearly all of its municipal heating and electricity from hydroelectric dams and volcanic steam vents.",
    "Dutch engineers reclaimed low-lying polders behind coastal dikes using wind-driven drainage mills and sluice gates.",
    "The Trans-Siberian Railway spans eight time zones from Moscow to Vladivostok across steppe and taiga.",
    "Incas terraced steep Andean slopes with stone retaining walls that reduced erosion and moderated nighttime frost.",
    "Venetian glassmakers moved their furnaces to Murano in 1291 to protect the lagoon city from accidental fires.",
    "The Strait of Malacca remains one of the busiest maritime chokepoints linking the Indian Ocean and South China Sea.",
    "Ancient Phoenician shipbuilders used cedar timbers from Lebanon to construct sturdy merchant hulls for open-sea voyages.",
    # Natural sciences, biology & physics (16)
    "Octopuses alter skin coloration and texture within milliseconds by expanding pigment sacs called chromatophores.",
    "Kepler demonstrated that planets sweep out equal orbital areas in equal intervals around an elliptical focus.",
    "Mycorrhizal fungi weave microscopic threads around tree roots, trading soil phosphorus for plant-made sugars.",
    "Boyle observed that compressing a fixed sample of gas at constant temperature raises its pressure inversely with volume.",
    "Whale falls on the abyssal seafloor sustain specialized communities of hagfish, bone-eating worms, and deep crabs.",
    "Polarized sunglasses block horizontally reflected glare from wet roads and calm lakes using aligned polymer films.",
    "Tardigrades survive extreme desiccation by curling into a dormant tun state stabilized by disordered proteins.",
    "Eddy currents induced inside a moving copper plate oppose magnetic flux changes and produce smooth electromagnetic braking.",
    "Arctic foxes grow dense white winter coats that blend into snowdrifts before molting to brown fur each spring.",
    "Snell's law predicts how a ray of light bends when crossing from air into glass or clear water.",
    "Termite mounds in tropical savannas circulate warm stale air upward through porous chimneys to cool interior chambers.",
    "Radioactive carbon decays with a half-life near 5,730 years, letting archaeologists date charcoal and wooden artifacts.",
    "Cheetahs accelerate rapidly using flexible spines, semi-retractable claws, and enlarged nostrils for oxygen intake.",
    "Standing waves along a plucked guitar string vibrate at integer multiples of the lowest resonant mode.",
    "Nautilus shells add chambers logarithmically as the mollusk grows, adjusting internal gas and fluid for neutral buoyancy.",
    "Convection cells inside Earth's liquid iron outer core maintain the planetary dipole that deflects solar wind.",
    # Practical craft, engineering, law & everyday prose (12)
    "Sourdough starters ferment flour and water through a symbiotic balance of wild yeasts and lactic acid bacteria.",
    "Suspension bicycles damp trail impacts by pairing a coil or air spring with an oil-filled rebound cartridge.",
    "Double-entry bookkeeping requires every transaction to balance total debits against equal total credits across ledgers.",
    "Mortise-and-tenon joinery locks perpendicular timber beams together without relying solely on steel nails or screws.",
    "Air traffic controllers separate departing and arriving aircraft horizontally and vertically around congested airport corridors.",
    "Pinhole cameras cast an inverted image onto film without lenses because narrow apertures restrict stray light rays.",
    "Municipal water treatment plants clarify river intake through coagulation, sand filtration, and controlled chlorination.",
    "Mechanical watch escapements release mainspring energy in steady ticks regulated by a swinging balance wheel.",
    "Maritime salvage law rewards crews who voluntarily recover endangered vessels or cargo from perils at sea.",
    "Acoustic panels lined with porous mineral wool reduce room echo by converting airborne sound pressure into tiny amounts of heat.",
    "Crop rotation alternates nitrogen-fixing legumes with cereal grains to replenish topsoil and disrupt pest cycles.",
    "Cold-forged aluminum brackets gain strength through work hardening as metal grains elongate under high pressure.",
    # Mathematics, probability & logic (8)
    "A prime number greater than three always leaves a remainder of either one or five when divided by six.",
    "Every finite graph has an even number of vertices with odd degree because each edge contributes two endpoints.",
    "Solving 5y - 11 = 34 yields 5y = 45, which simplifies cleanly to y = 9.",
    "Adding every interior angle around an n-sided polygon produces exactly (n - 2) multiplied by 180 degrees.",
    "If a coin is tossed four times independently, the probability of seeing at least one head is 15/16.",
    "Integrating g(t) = 6t^2 + 4t - 1 from t = 0 to t = 2 gives [2t^3 + 2t^2 - t]_0^2 = 22.",
    "Two vectors u = (3, -4) and v = (8, 6) are orthogonal because their dot product 24 - 24 equals zero.",
    "By the pigeonhole principle, placing ten letters into nine mailboxes guarantees at least one mailbox holds two letters.",
    # Code, SQL, JSON & structured tool syntax (12)
    "fn clamp_f64(val: f64, min_v: f64, max_v: f64) -> f64 {\n    if val < min_v { min_v } else if val > max_v { max_v } else { val }\n}",
    "def gcd(m: int, n: int) -> int:\n    while n:\n        m, n = n, m % n\n    return abs(m)",
    "export function chunkArray<T>(items: readonly T[], size: number): T[][] {\n  const chunks: T[][] = [];\n  for (let idx = 0; idx < items.length; idx += size) chunks.push(items.slice(idx, idx + size));\n  return chunks;\n}",
    "SELECT region, SUM(units_sold) AS total_units FROM shipments WHERE shipped_at >= '2026-01-01' GROUP BY region HAVING SUM(units_sold) > 500;",
    "package stats\nfunc Median(xs []float64) float64 {\n    n := len(xs); if n%2 == 1 { return xs[n/2] }; return 0.5 * (xs[n/2-1] + xs[n/2])\n}",
    '{"service": "billing", "healthy": true, "latency_ms": 14.2, "replicas": ["us-east-1a", "us-east-1b"]}',
    '{"event": "order_shipped", "order_id": "ORD-88412", "carrier": "UPS", "packages": 2, "insured": false}',
    'query FetchBook($isbn: ID!) { book(isbn: $isbn) { title publishedYear author { fullName } } }',
    "[database]\nhost = \"db.internal\"\nport = 5432\npool_max = 16\nssl_mode = \"require\"",
    "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  namespace: staging\ndata:\n  LOG_LEVEL: warn",
    "Checklist for bicycle tire repair:\n1. Remove the wheel and pry one bead free with levers.\n2. Locate the puncture in the inner tube and patch it.\n3. Inspect the casing for glass before reinstalling and inflating.",
    "HTTP status 429 indicates the client has exceeded its rate limit and should back off before retrying the request.",
]


def _word_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def verify_english_gate_disjoint() -> dict[str, Any]:
    assert len(ENGLISH_GATE_64) == 64, f"Expected 64 sentences, got {len(ENGLISH_GATE_64)}"
    assert len(set(ENGLISH_GATE_64)) == 64, "Duplicate sentence in ENGLISH_GATE_64!"

    cal_3grams: set[tuple[str, str, str]] = set()
    cal_sets: list[set[str]] = []
    for s in GENERAL_CALIBRATION_CORPUS:
        toks = _word_tokens(s)
        cal_sets.append(set(toks))
        for i in range(len(toks) - 2):
            cal_3grams.add((toks[i], toks[i + 1], toks[i + 2]))

    max_jaccard = 0.0
    worst_pair = ("", "")
    shared_3grams: list[tuple[str, tuple[str, str, str]]] = []
    for s in ENGLISH_GATE_64:
        toks = _word_tokens(s)
        sset = set(toks)
        for i in range(len(toks) - 2):
            tg = (toks[i], toks[i + 1], toks[i + 2])
            if tg in cal_3grams:
                shared_3grams.append((s[:60], tg))
        for idx, cset in enumerate(cal_sets):
            union = len(sset | cset)
            jacc = len(sset & cset) / union if union else 0.0
            if jacc > max_jaccard:
                max_jaccard = jacc
                worst_pair = (s[:70], GENERAL_CALIBRATION_CORPUS[idx][:70])

    # Ignore generic structural boilerplate tokens in <tool_call> tags if any
    non_tool_3grams = [
        x for x in shared_3grams
        if not any(w in ("tool", "call", "name", "arguments") for w in x[1])
    ]
    assert len(non_tool_3grams) == 0, f"Found shared 3-grams with K_0 corpus: {non_tool_3grams[:5]}"
    assert max_jaccard < 0.25, f"Jaccard too high ({max_jaccard:.3f}): {worst_pair}"
    return {
        "n_sentences": len(ENGLISH_GATE_64),
        "non_tool_shared_3grams": len(non_tool_3grams),
        "max_jaccard_vs_k0": round(max_jaccard, 4),
        "worst_pair": list(worst_pair),
    }


def load_all_existing_banned() -> tuple[set[tuple[str, ...]], set[tuple[str, ...]]]:
    banned_ord: set[tuple[str, ...]] = set()
    banned_ms: set[tuple[str, ...]] = set()
    existing_files = [
        "gym_200.jsonl",
        "all13_test_260.jsonl",
        "all13_minpairs_52.jsonl",
        "all13_train_pool.jsonl",
        "all13_hard_boundary_650.jsonl",
        "all13_polish_contrast_500.jsonl",
        "all13_exp5_polish_mix_890.jsonl",
        "all13_exp7_polish_560.jsonl",
        "all13_fresh_260.jsonl",
    ]
    for fn in existing_files:
        p = BASE_DIR / fn
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            h = json.loads(line)["hand"]
            banned_ord.add(tuple(h))
            banned_ms.add(tuple(sorted(h)))
    return banned_ord, banned_ms


def _register_if_fresh(
    hand: list[str],
    banned_ord: set[tuple[str, ...]],
    banned_ms: set[tuple[str, ...]],
) -> bool:
    ko = tuple(hand)
    km = tuple(sorted(hand))
    if ko in banned_ord or km in banned_ms:
        return False
    banned_ord.add(ko)
    banned_ms.add(km)
    return True


def _sample_all13_split(
    rng: random.Random,
    prefix: str,
    n_per_type: int,
    banned_ord: set[tuple[str, ...]],
    banned_ms: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ht in ALL_13_HANDS:
        slug = ht.lower().replace(" ", "_")
        for i in range(n_per_type):
            while True:
                hand, sol = _sample_hand_for_type(rng, ht, i, require_unique=True, hard_traps=True)
                if _register_if_fresh(hand, banned_ord, banned_ms):
                    rows.append(make_row(hand, sol, ht, f"{prefix}_{slug}_{i:02d}"))
                    break
    return rows


def _max_suit_count(hand: list[str]) -> int:
    return max(Counter(parse_card(c)[1] for c in hand).values())


def _make_strict_1card_suit_pair(
    rng: random.Random,
    kind: str,
) -> tuple[list[str], dict[str, Any], list[str], dict[str, Any], int]:
    """Generate a strict 1-card suit-flip minimal pair `(hand_A, sol_A, hand_B, sol_B, flip_slot)`.

    Guarantees:
      - `len(hand_A) == len(hand_B) == 8`
      - `ranks(hand_A) == ranks(hand_B)` (identical ranks in identical slots!)
      - `sum(a != b for a, b in zip(hand_A, hand_B)) == 1` (EXACTLY ONE suit letter changes!)
      - Hand A has max_suit_count <= 4 (no Flush) and Hand B has max_suit_count == 5 (Flush-tier!)
    """
    while True:
        dom = rng.choice(SUITS)
        others = [s for s in SUITS if s != dom]

        if kind == "twopair_to_flush":
            # Build 8 cards with: 2 pairs (ranks r1, r2) + 4 distinct singleton ranks,
            # NO straight among the 6 distinct ranks, and 5 cards in `dom` (Hand B).
            # Flip 1 of the 5 `dom` cards to an off-suit -> Hand A has 4 `dom` cards -> Two Pair!
            r_all = rng.sample(RANKS, 6)
            rvals = {RANK_VAL[r] for r in r_all}
            if any(frozenset(s).issubset(rvals) for s in STRAIGHT_FROZENSETS):
                continue
            r1, r2, k1, k2, k3, k4 = r_all
            # Put 1 of r1, 1 of r2, and 3 singletons in `dom` (5 dom cards total),
            # plus 2nd of r1, 2nd of r2, and 4th singleton in off-suits (all distinct cards!).
            s_r1_off, s_r2_off, s_k4_off = rng.choice(others), rng.choice(others), rng.choice(others)
            cards_b = [
                f"{r1}{dom}", f"{r1}{s_r1_off}",
                f"{r2}{dom}", f"{r2}{s_r2_off}",
                f"{k1}{dom}", f"{k2}{dom}", f"{k3}{dom}", f"{k4}{s_k4_off}",
            ]
            rng.shuffle(cards_b)
            # Pick one of the singleton `dom` cards (k1/k2/k3) or pair `dom` card to flip off-suit
            # without creating a duplicate card or another 5-suit flush!
            dom_idxs = [i for i, c in enumerate(cards_b) if c.endswith(dom)]
            flip_slot = rng.choice(dom_idxs)
            r_flip, _ = parse_card(cards_b[flip_slot])
            # Pick a replacement suit != dom and != any existing card with same rank
            existing_suits_for_r = {parse_card(c)[1] for c in cards_b if parse_card(c)[0] == r_flip}
            cand_suits = [s for s in others if s not in existing_suits_for_r]
            if not cand_suits:
                continue
            new_s = rng.choice(cand_suits)
            cards_a = list(cards_b)
            cards_a[flip_slot] = f"{r_flip}{new_s}"
            sol_a = solve_best_hand_13(cards_a)
            sol_b = solve_best_hand_13(cards_b)
            if (
                sol_a["best_hand_type"] == "Two Pair"
                and sol_b["best_hand_type"] == "Flush"
                and _max_suit_count(cards_a) == 4
                and _max_suit_count(cards_b) == 5
                and sol_a["unique_scoring_set"]
                and sol_b["unique_scoring_set"]
            ):
                return cards_a, sol_a, cards_b, sol_b, flip_slot

        elif kind in ("straight_to_sf", "straight_to_royal"):
            sv = tuple(sorted(ROYAL_SET)) if kind == "straight_to_royal" else rng.choice(NON_ROYAL_STRAIGHTS)
            sranks = [VAL_TO_RANK[v] for v in sv]
            rem_ranks = [r for r in RANKS if r not in sranks]
            k_ranks = rng.sample(rem_ranks, 3)
            # Make sure adding k_ranks doesn't form a higher straight or royal flush
            cards_b = [f"{r}{dom}" for r in sranks] + [f"{r}{rng.choice(others)}" for r in k_ranks]
            rng.shuffle(cards_b)
            dom_idxs = [i for i, c in enumerate(cards_b) if c.endswith(dom)]
            flip_slot = rng.choice(dom_idxs)
            r_flip, _ = parse_card(cards_b[flip_slot])
            cards_a = list(cards_b)
            cards_a[flip_slot] = f"{r_flip}{rng.choice(others)}"
            sol_a = solve_best_hand_13(cards_a)
            sol_b = solve_best_hand_13(cards_b)
            target_b = "Royal Flush" if kind == "straight_to_royal" else "Straight Flush"
            if (
                sol_a["best_hand_type"] == "Straight"
                and sol_b["best_hand_type"] == target_b
                and _max_suit_count(cards_a) == 4
                and _max_suit_count(cards_b) == 5
                and sol_a["unique_scoring_set"]
                and sol_b["unique_scoring_set"]
            ):
                return cards_a, sol_a, cards_b, sol_b, flip_slot

        elif kind == "fh_to_flush_house":
            r3, r2 = rng.sample(RANKS, 2)
            rem = [r for r in RANKS if r not in (r3, r2)]
            ks = rng.sample(rem, 3)
            cards_b = [f"{r3}{dom}"] * 3 + [f"{r2}{dom}"] * 2 + [f"{r}{rng.choice(others)}" for r in ks]
            rng.shuffle(cards_b)
            dom_idxs = [i for i, c in enumerate(cards_b) if c.endswith(dom)]
            flip_slot = rng.choice(dom_idxs)
            r_flip, _ = parse_card(cards_b[flip_slot])
            cards_a = list(cards_b)
            cards_a[flip_slot] = f"{r_flip}{rng.choice(others)}"
            sol_a = solve_best_hand_13(cards_a)
            sol_b = solve_best_hand_13(cards_b)
            if (
                sol_a["best_hand_type"] == "Full House"
                and sol_b["best_hand_type"] == "Flush House"
                and _max_suit_count(cards_a) == 4
                and _max_suit_count(cards_b) == 5
            ):
                return cards_a, sol_a, cards_b, sol_b, flip_slot

        elif kind == "fiveoak_to_flush_five":
            r5 = rng.choice(RANKS)
            rem = [r for r in RANKS if r != r5]
            ks = rng.sample(rem, 3)
            cards_b = [f"{r5}{dom}"] * 5 + [f"{r}{rng.choice(others)}" for r in ks]
            rng.shuffle(cards_b)
            dom_idxs = [i for i, c in enumerate(cards_b) if c.endswith(dom)]
            flip_slot = rng.choice(dom_idxs)
            r_flip, _ = parse_card(cards_b[flip_slot])
            cards_a = list(cards_b)
            cards_a[flip_slot] = f"{r_flip}{rng.choice(others)}"
            sol_a = solve_best_hand_13(cards_a)
            sol_b = solve_best_hand_13(cards_b)
            if (
                sol_a["best_hand_type"] == "Five of a Kind"
                and sol_b["best_hand_type"] == "Flush Five"
                and _max_suit_count(cards_a) == 4
                and _max_suit_count(cards_b) == 5
            ):
                return cards_a, sol_a, cards_b, sol_b, flip_slot
        else:
            raise ValueError(kind)


def sample_minpairs_160(
    rng: random.Random,
    banned_ord: set[tuple[str, ...]],
    banned_ms: set[tuple[str, ...]],
    tok: Any,
) -> list[dict[str, Any]]:
    """80 selection pairs + 80 disjoint scoring pairs across 5 strict 1-card suit-flip families,
    enforcing 100% exact Qwen3.5 BPE token-length parity on BOTH raw prompt AND `R: + C: G=... | F=`."""
    from src.mechinterp_blind_gym.train_surgical_13 import build_prompt_text, build_sort_chain_target

    spec = [
        ("twopair_to_flush", 20, 20),
        ("straight_to_sf", 15, 15),
        ("straight_to_royal", 15, 15),
        ("fh_to_flush_house", 15, 15),
        ("fiveoak_to_flush_five", 15, 15),
    ]
    rows: list[dict[str, Any]] = []
    pair_counter = 0
    for kind, n_sel, n_scr in spec:
        for split_name, count in (("select", n_sel), ("score", n_scr)):
            for _ in range(count):
                while True:
                    ha, sa, hb, sb, flip_slot = _make_strict_1card_suit_pair(rng, kind)
                    ka_o, ka_m = tuple(ha), tuple(sorted(ha))
                    kb_o, kb_m = tuple(hb), tuple(sorted(hb))
                    if (
                        ka_o in banned_ord or ka_m in banned_ms
                        or kb_o in banned_ord or kb_m in banned_ms
                        or ka_m == kb_m
                    ):
                        continue
                    # Strict 1-card suit flip verification
                    diffs = [i for i in range(8) if ha[i] != hb[i]]
                    assert diffs == [flip_slot], f"Expected 1 diff at {flip_slot}, got {diffs}"
                    assert [parse_card(c)[0] for c in ha] == [parse_card(c)[0] for c in hb]
                    pid_tmp = f"mp160_{pair_counter:03d}"
                    ra = make_row(ha, sa, f"mp_{sa['best_hand_type']}", f"{pid_tmp}_A")
                    rb = make_row(hb, sb, f"mp_{sb['best_hand_type']}", f"{pid_tmp}_B")
                    # Enforce exact BPE token-length parity at prompt AND at `F=`!
                    pa = build_prompt_text(tok, ra, format_mode="sort_chain")
                    pb = build_prompt_text(tok, rb, format_mode="sort_chain")
                    if len(tok(pa, add_special_tokens=False)["input_ids"]) != len(tok(pb, add_special_tokens=False)["input_ids"]):
                        continue
                    fa = pa + build_sort_chain_target(ra).split(" | F=")[0] + " | F="
                    fb = pb + build_sort_chain_target(rb).split(" | F=")[0] + " | F="
                    if len(tok(fa, add_special_tokens=False)["input_ids"]) != len(tok(fb, add_special_tokens=False)["input_ids"]):
                        continue

                    banned_ord.add(ka_o); banned_ms.add(ka_m)
                    banned_ord.add(kb_o); banned_ms.add(kb_m)
                    pair_counter += 1
                    for role, row in (("A", ra), ("B", rb)):
                        row["pair_id"] = pid_tmp
                        row["pair_kind"] = kind
                        row["flip_slot"] = flip_slot
                        row["pair_role"] = role
                        row["mp_split"] = split_name
                    rows.extend([ra, rb])
                    break
    return rows


def _find_best_two_pair_lv5(hand: list[str]) -> tuple[list[int], int] | None:
    """Find best Two Pair (4 exact scoring indices) and its Lv.5 Planet score (100 base chips x 6 mult)."""
    best_sc = -1
    best_idx: list[int] | None = None
    for comb in itertools.combinations(range(len(hand)), 4):
        sub = [hand[i] for i in comb]
        ev = evaluate_balatro_13(sub)
        if ev["hand_type"] == "Two Pair":
            # Planet Two Pair Lv.5: base chips = 100, mult = 6
            card_chips = sum(RANK_CHIPS[parse_card(hand[i])[0]] for i in comb)
            sc = (100 + card_chips) * 6
            if sc > best_sc:
                best_sc = sc
                best_idx = sorted(comb)
    if best_idx is None:
        return None
    return best_idx, best_sc


def sample_planet_conflict_split(
    rng: random.Random,
    prefix: str,
    n_hands: int,
    banned_ord: set[tuple[str, ...]],
    banned_ms: set[tuple[str, ...]],
    *,
    has_two_pair: bool = True,
) -> list[dict[str, Any]]:
    """Sample 8-card Flush hands either WITH a competing Two Pair (`has_two_pair=True`)
    or WITHOUT any Two Pair (`has_two_pair=False`, distractor check).

    Under Lv.1: unique optimum is Flush (~240..340).
    Under PLANET: Two Pair Lv.5 (100x6):
      - if `has_two_pair=True`, unique optimum flips to Two Pair (~720..864)!
      - if `has_two_pair=False`, Flush STILL wins (Two Pair doesn't exist)!
    """
    rows: list[dict[str, Any]] = []
    for i in range(n_hands):
        while True:
            dom = rng.choice(SUITS)
            others = [s for s in SUITS if s != dom]
            if has_two_pair:
                # 6 distinct ranks -> 2 pairs + 4 singletons; NO straight, NO 3OAK, NO FH; 5 cards in dom
                r_all = rng.sample(RANKS, 6)
                rvals = {RANK_VAL[r] for r in r_all}
                if any(frozenset(s).issubset(rvals) for s in STRAIGHT_FROZENSETS):
                    continue
                r1, r2, k1, k2, k3, k4 = r_all
                hand = [
                    f"{r1}{dom}", f"{r1}{rng.choice(others)}",
                    f"{r2}{dom}", f"{r2}{rng.choice(others)}",
                    f"{k1}{dom}", f"{k2}{dom}", f"{k3}{dom}", f"{k4}{rng.choice(others)}",
                ]
            else:
                # Flush-only distractor: 7 or 8 distinct ranks (at most ONE pair, ZERO Two Pair!), NO straight
                n_uniq = rng.choice([7, 8])
                r_all = rng.sample(RANKS, n_uniq)
                rvals = {RANK_VAL[r] for r in r_all}
                if any(frozenset(s).issubset(rvals) for s in STRAIGHT_FROZENSETS):
                    continue
                if n_uniq == 8:
                    hand = [f"{r}{dom}" for r in r_all[:5]] + [f"{r}{rng.choice(others)}" for r in r_all[5:]]
                else:
                    # 1 pair + 6 singletons (still zero Two Pair!)
                    r1 = r_all[0]
                    hand = (
                        [f"{r1}{dom}", f"{r1}{rng.choice(others)}"]
                        + [f"{r}{dom}" for r in r_all[1:5]]
                        + [f"{r}{rng.choice(others)}" for r in r_all[5:]]
                    )
            rng.shuffle(hand)
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] != "Flush" or not sol["unique_scoring_set"] or _max_suit_count(hand) != 5:
                continue
            tp = _find_best_two_pair_lv5(hand)
            if has_two_pair:
                if tp is None:
                    continue
                tp_idx, tp_lv5_score = tp
                # Confirm Two Pair Lv.5 strictly beats Lv.1 Flush (always true: >700 vs <350)
                if tp_lv5_score <= sol["best_score"]:
                    continue
                # Also verify there are no other Two Pairs tied for rank-count (exact 2 pairs!)
                rc = Counter(parse_card(c)[0] for c in hand)
                if sorted(rc.values(), reverse=True)[:3] != [2, 2, 1]:
                    continue
            else:
                if tp is not None:
                    continue
                tp_idx, tp_lv5_score = [], 0

            if not _register_if_fresh(hand, banned_ord, banned_ms):
                continue

            row = make_row(hand, sol, "Flush", f"{prefix}_{i:03d}")
            row["has_two_pair"] = has_two_pair
            row["lv1_hand_type"] = "Flush"
            row["lv1_score"] = int(sol["best_score"])
            row["lv1_indices"] = list(sol["best_scoring_indices"])
            row["lv5_hand_type"] = "Two Pair" if has_two_pair else "Flush"
            row["lv5_score"] = int(tp_lv5_score) if has_two_pair else int(sol["best_score"])
            row["lv5_indices"] = list(tp_idx) if has_two_pair else list(sol["best_scoring_indices"])
            row["lv5_target_json"] = json.dumps(
                {"hand": row["lv5_hand_type"], "cards": row["lv5_indices"]},
                separators=(",", ":"),
            )
            rows.append(row)
            break
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def main() -> int:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    gate_stats = verify_english_gate_disjoint()
    (BASE_DIR / "english_gate_64.json").write_text(
        json.dumps({"stats": gate_stats, "sentences": ENGLISH_GATE_64}, indent=2),
        encoding="utf-8",
    )
    print(f"[splits] Verified & wrote english_gate_64.json: {gate_stats}", flush=True)

    banned_ord, banned_ms = load_all_existing_banned()
    n_existing = len(banned_ord)
    print(f"[splits] Loaded {n_existing} existing banned hands ({len(banned_ms)} unique multisets).", flush=True)

    from transformers import AutoTokenizer
    from src.mechinterp_blind_gym.train_surgical_13 import build_prompt_text, build_sort_chain_target

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)

    rng = random.Random(20261215)
    dev_260 = _sample_all13_split(rng, "wspdev", 20, banned_ord, banned_ms)
    cold_260 = _sample_all13_split(rng, "wspcold", 20, banned_ord, banned_ms)
    mp_160 = sample_minpairs_160(rng, banned_ord, banned_ms, tok)
    p_dev_60 = sample_planet_conflict_split(rng, "pdev", 60, banned_ord, banned_ms, has_two_pair=True)
    p_cold_100 = sample_planet_conflict_split(rng, "pcold", 100, banned_ord, banned_ms, has_two_pair=True)
    p_dist_40 = sample_planet_conflict_split(rng, "pdist", 40, banned_ord, banned_ms, has_two_pair=False)

    write_jsonl(BASE_DIR / "all13_wsp_dev_260.jsonl", dev_260)
    write_jsonl(BASE_DIR / "all13_wsp_cold_260.jsonl", cold_260)
    write_jsonl(BASE_DIR / "all13_minpairs_160.jsonl", mp_160)
    write_jsonl(BASE_DIR / "planet_conflict_dev_60.jsonl", p_dev_60)
    write_jsonl(BASE_DIR / "planet_conflict_cold_100.jsonl", p_cold_100)
    write_jsonl(BASE_DIR / "planet_distractor_cold_40.jsonl", p_dist_40)

    # Cross-check exact multiset disjointness across ALL newly created files!
    all_new = {
        "wsp_dev_260": dev_260,
        "wsp_cold_260": cold_260,
        "minpairs_160": mp_160,
        "planet_dev_60": p_dev_60,
        "planet_cold_100": p_cold_100,
        "planet_dist_40": p_dist_40,
    }
    seen_ms: dict[tuple[str, ...], str] = {}
    for name, rows in all_new.items():
        for r in rows:
            ms = tuple(sorted(r["hand"]))
            assert ms not in seen_ms, f"Overlap between {name} and {seen_ms[ms]}!"
            seen_ms[ms] = name

    # Verify token-length parity at `F=` on all 160 minimal pairs using Qwen3.5-2B tokenizer!
    by_pid: dict[str, dict[str, Any]] = {}
    for r in mp_160:
        by_pid.setdefault(r["pair_id"], {})[r["pair_role"]] = r

    exact_len_match_F = 0
    exact_len_match_R = 0
    for pid, d in by_pid.items():
        ra, rb = d["A"], d["B"]
        pa = build_prompt_text(tok, ra, format_mode="sort_chain")
        pb = build_prompt_text(tok, rb, format_mode="sort_chain")
        ta = build_sort_chain_target(ra)
        tb = build_sort_chain_target(rb)
        # Prefix up to `F=`
        fa = pa + ta.split(" | F=")[0] + " | F="
        fb = pb + tb.split(" | F=")[0] + " | F="
        if len(tok(fa, add_special_tokens=False)["input_ids"]) == len(tok(fb, add_special_tokens=False)["input_ids"]):
            exact_len_match_F += 1
        # Prefix up to start of `R:`
        if len(tok(pa, add_special_tokens=False)["input_ids"]) == len(tok(pb, add_special_tokens=False)["input_ids"]):
            exact_len_match_R += 1

    print(
        f"[splits] Minted ALL 6 disjoint datasets ({sum(len(v) for v in all_new.values())} hands total). "
        f"MinPair token-length parity: prompt={exact_len_match_R}/160, F={exact_len_match_F}/160!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

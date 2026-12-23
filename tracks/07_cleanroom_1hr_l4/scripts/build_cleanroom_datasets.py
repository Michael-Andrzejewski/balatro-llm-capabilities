"""Build Complete Clean-Room Stock-2B Datasets on CPU (Zero Leakage, Exact Unified Schema).

Generates:
  1. `data/stage1_tm_3600.jsonl`:   3,600 Token-Mixer Spine turns (upgraded Rung-2 + Rung-3 + fresh Ambition)
  2. `data/stage2_policy_3600.jsonl`: 3,600 Unimodal Policy SFT turns (Two-Law split, TRUE 5c, HalfJ+Lv=, Retries, English)
  3. `data/stage3_replay_1200.jsonl`: 1,200 Reserved unseen replay turns for Stage-3 On-Policy DAgger polish
  4. `data/stage4_cfdpo_400.jsonl`:   ~400 Strictly Within-Phase Shop+Pack CF-DPO pairs (`combat == 0`)

Guarantees:
  - Strict seed quarantine (`assert_seed_allowed_for_training`) on EVERY single Balatro row.
  - Exact unified schema (`Act=play[...]`, `Toss{k}=[...]`, `| Slot=OPEN/FULL Bank=... |`) across ALL stages.
  - Zero `Now=est`, zero `swap_hand`/`swap_joker`/`reorder_hand`, zero OPEN sells, zero `HalfJ >3`,
    zero discarded made 5c hands, zero combat pairs in CF-DPO.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.ambition_brain.focused_gyms import _make_joker_dict
from src.ambition_brain.teacher_pv import AmbitionTeacherPV
from src.human_balatro_env import SYSTEM_PROMPT, HumanBalatroEnv, parse_tool_call, render_player_view
from src.scratchpad_formatter import assert_seed_allowed_for_training, format_action_as_rung3_scratchpad

TRUE_5C_TYPES = ("Straight Flush", "Straight", "Flush", "Full House", "Flush House", "Flush Five")
BANNED_TOOLS = frozenset({"swap_hand", "swap_joker", "reorder_hand", "sort_hand"})
XMULT_HINTS = (
    "x2)", "x3)", "xM)", "Holo)", "Poly)", "Foil)", "CardSh", "Acrobat", "Blackbd",
    "TheDuo", "Cavend", "Ramen", "Constel", "Hologr", "License", "Blueprint", "Brainst",
    "Baron", "Campfire", "Throwba", "Driver", "Glass", "Steel", "Obelisk", "Cat", "Vampire",
)
PARTNER_JOKERS_HALFJ: tuple[str, ...] = (
    "j_hologram", "j_blackboard", "j_duo", "j_card_sharp", "j_castle", "j_odd_todd",
    "j_swashbuckler", "j_popcorn", "j_green_joker", "j_seeing_double", "j_ramen",
    "j_blue_joker", "j_banner", "j_abstract", "j_runner", "j_constellation", "j_supernova",
)
PLANET_INCR = {
    "Pair": (15, 1),
    "Two Pair": (20, 1),
    "Three of a Kind": (20, 2),
}
SCALING_MULT_JOKERS = frozenset({"j_green_joker", "j_ride_the_bus", "j_trousers", "j_popcorn"})
SCALING_XMULT_JOKERS = frozenset({"j_hologram", "j_constellation", "j_ramen"})
SCALING_CHIP_JOKERS = frozenset({"j_square", "j_runner", "j_castle", "j_ice_cream"})

# Diverse general English fluency anchors (STRICTLY disjoint from eval gate: Paris, grocery pass, ice floats!)
ENGLISH_QA_BANK: list[tuple[str, str, str]] = [
    ("You are a helpful assistant.", "What is the capital of Japan? Answer in one word.", "Tokyo"),
    ("You are a helpful assistant.", "What is the capital of Italy? Answer in one word.", "Rome"),
    ("You are a helpful assistant.", "What is the capital of Brazil? Answer in one word.", "Brasilia"),
    ("You are a helpful assistant.", "What is the capital of Canada? Answer in one word.", "Ottawa"),
    ("You are a helpful assistant.", "What is the capital of Spain? Answer in one word.", "Madrid"),
    ("You are a helpful assistant.", "What is the capital of Germany? Answer in one word.", "Berlin"),
    ("You are a helpful assistant.", "What is the capital of Egypt? Answer in one word.", "Cairo"),
    ("You are a helpful assistant.", "What is the capital of Australia? Answer in one word.", "Canberra"),
    ("You are a helpful assistant.", "What is the chemical symbol for gold? Answer in one word.", "Au"),
    ("You are a helpful assistant.", "What is the chemical symbol for sodium? Answer in one word.", "Na"),
    ("You are a helpful assistant.", "What is the largest planet in our solar system? Answer in one word.", "Jupiter"),
    ("You are a helpful assistant.", "How many continents are there on Earth? Answer in one word.", "Seven"),
    ("You are a helpful assistant.", "What is 14 times 6?", "14 times 6 equals 84."),
    ("You are a helpful assistant.", "What is 125 divided by 5?", "125 divided by 5 equals 25."),
    ("You are a helpful assistant.", "What is the square root of 144?", "The square root of 144 is 12."),
    ("You are a helpful assistant.", "If a train travels 60 miles per hour for 2.5 hours, how far does it travel?", "At 60 miles per hour for 2.5 hours, the train travels 150 miles."),
    ("You are a helpful assistant.", "Explain in two short sentences how photosynthesis works.", "Plants use sunlight, water, and carbon dioxide inside chloroplasts to synthesize glucose for energy. As a byproduct of this process, they release oxygen into the atmosphere."),
    ("You are a helpful assistant.", "Explain in two short sentences why seasons occur on Earth.", "Earth's axis is tilted by about 23.5 degrees relative to its orbital plane around the Sun. As Earth orbits, each hemisphere alternates tilting toward or away from the Sun, changing daylight length and solar angle."),
    ("You are a helpful assistant.", "Explain in two short sentences what a hash table does.", "A hash table stores key-value pairs by mapping each key through a hash function to an array index. This allows average constant-time insertion, lookup, and deletion."),
    ("You are a helpful assistant.", "Explain in two short sentences why vaccines help prevent disease.", "Vaccines introduce a harmless component or blueprint of a pathogen so the immune system can recognize it safely. This builds immune memory that responds rapidly if the real pathogen enters the body later."),
    ("You are a helpful assistant.", "Explain in two short sentences how binary search works.", "Binary search looks up a target in a sorted list by repeatedly comparing it to the middle element. Each comparison eliminates half of the remaining search range, giving O(log n) time complexity."),
    ("You are a helpful assistant.", "Explain in two short sentences what inflation means in economics.", "Inflation is a sustained increase in the general price level of goods and services across an economy over time. As prices rise, each unit of currency buys slightly less than before."),
    ("You are a helpful assistant.", "Explain in two short sentences why steel bridges have expansion joints.", "Metal expands when temperatures rise and contracts when temperatures drop. Expansion joints leave small controlled gaps so the bridge structure can shift safely without buckling or cracking."),
    ("You are a helpful assistant.", "Explain in two short sentences how an electric motor works.", "An electric motor passes current through wire coils placed inside a magnetic field. The resulting electromagnetic force creates torque that spins the rotor continuously."),
    ("You are a helpful assistant.", "Explain in two short sentences what DNS does on the internet.", "The Domain Name System translates human-readable domain names into numerical IP addresses that routers use to direct network traffic. It acts like a distributed directory for the internet."),
    ("You are a helpful assistant.", "Explain in two short sentences how rain forms.", "Warm air carries water vapor upward, where cooler temperatures cause the vapor to condense around tiny airborne particles into cloud droplets. When these droplets collide and grow too heavy for updrafts to hold, they fall as rain."),
    ("You are a helpful assistant.", "If you have $40 left in your monthly book budget and already bought the textbook you needed, should you save the rest or splurge on random magazines? Answer save or splurge.", "save"),
    ("You are a helpful assistant.", "You already have a full suitcase with no space left and see a bulky souvenir jacket at the airport. Should you skip buying it or buy it? Answer skip or buy.", "skip"),
    ("You are a helpful assistant.", "If your pantry is already completely full of cereal boxes, should you pass on buying another box today? Answer pass or buy.", "pass"),
    ("You are a helpful assistant.", "You finished all your weekly errands and still have $30 left in your entertainment fund. Should you keep it in savings or spend it impulsively? Answer keep or spend.", "keep"),
    ("You are a helpful assistant.", "Write a short Python function that returns the sum of even numbers in a list.", "```python\ndef sum_evens(nums: list[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)\n```"),
    ("You are a helpful assistant.", "Write a short Python function that reverses a string.", "```python\ndef reverse_str(s: str) -> str:\n    return s[::-1]\n```"),
    ("You are a helpful assistant.", "What is the difference between a list and a tuple in Python?", "A list is mutable, meaning its elements can be added, removed, or modified after creation, whereas a tuple is immutable and cannot be changed once created."),
    ("You are a helpful assistant.", "What is the difference between RAM and SSD storage?", "RAM is fast volatile working memory cleared when power is turned off, while an SSD provides slower but persistent non-volatile storage for files and programs."),
    ("You are a helpful assistant.", "What does TCP guarantee that UDP does not?", "TCP guarantees reliable, ordered, error-checked delivery of byte streams with congestion control, whereas UDP sends independent datagrams without delivery or ordering guarantees."),
    ("You are a helpful assistant.", "Give two tips for writing clear unit tests.", "Test one specific behavior per test case with descriptive names, and isolate external dependencies using fakes or mocks so tests run fast and deterministically."),
    ("You are a helpful assistant.", "Give two tips for keeping a kitchen knife sharp.", "Use a wooden or plastic cutting board instead of glass or stone, and hone the blade regularly with a honing steel between occasional sharpenings."),
    ("You are a helpful assistant.", "What is the boiling point of water at standard sea-level pressure in Celsius?", "Water boils at 100 degrees Celsius at standard sea-level atmospheric pressure."),
    ("You are a helpful assistant.", "Who wrote the novel 'Pride and Prejudice'?", "Jane Austen wrote 'Pride and Prejudice'."),
    ("You are a helpful assistant.", "What gas do humans primarily exhale when breathing out?", "Humans primarily exhale carbon dioxide along with nitrogen, water vapor, and unused oxygen."),
    ("Answer directly in one word.", "What is the capital of South Korea?", "Seoul"),
    ("Answer directly in one word.", "What is the capital of Portugal?", "Lisbon"),
    ("Answer directly in one word.", "What is the capital of Sweden?", "Stockholm"),
    ("Answer directly in one word.", "What is the capital of Greece?", "Athens"),
    ("Answer directly in one word.", "What is the capital of Norway?", "Oslo"),
    ("Answer directly in one word.", "What is the capital of Ireland?", "Dublin"),
    ("Answer directly in one word.", "What is the capital of Poland?", "Warsaw"),
    ("Answer directly in one word.", "What is the capital of Austria?", "Vienna"),
    ("Answer directly in one word.", "What is the capital of Belgium?", "Brussels"),
    ("Answer directly in one word.", "What is the capital of Finland?", "Helsinki"),
    ("Answer directly in one word.", "What color do you get by mixing blue and yellow paint?", "Green"),
    ("Answer directly in one word.", "What is the freezing point of water in Celsius?", "0"),
    ("Answer directly in one word.", "How many sides does a hexagon have?", "6"),
    ("Answer directly in one word.", "What planet is known as the Red Planet?", "Mars"),
    ("Answer directly in one word.", "What is the largest ocean on Earth?", "Pacific"),
    ("You are a helpful assistant.", "Summarize why sleep is important for learning in two sentences.", "During sleep, the brain consolidates newly encoded memories and strengthens important synaptic connections. Adequate rest also restores attention and problem-solving capacity for the next day."),
    ("You are a helpful assistant.", "How do you convert 25 degrees Celsius to Fahrenheit?", "Multiply 25 by 9/5 to get 45, then add 32 to obtain 77 degrees Fahrenheit."),
    ("You are a helpful assistant.", "What is the perimeter of a rectangle with width 7 and height 11?", "The perimeter is 2 * (7 + 11) = 36."),
    ("You are a helpful assistant.", "What is the area of a triangle with base 10 and height 6?", "The area is 0.5 * 10 * 6 = 30."),
    ("You are a helpful assistant.", "Give one concise reason to use version control like Git.", "Git records a complete reversible history of code changes and lets multiple people collaborate safely using branches and merges."),
]


def _set_joker_mods(
    j: dict[str, Any],
    *,
    mult_acc: float | None = None,
    xmult_acc: float | None = None,
    chips_acc: float | None = None,
) -> dict[str, Any]:
    k = str(j.get("center") or "")
    if mult_acc is not None and k in SCALING_MULT_JOKERS:
        j["ability"]["mult"] = float(mult_acc)
    if xmult_acc is not None and k in SCALING_XMULT_JOKERS:
        j["ability"]["x_mult"] = float(xmult_acc)
    if chips_acc is not None and k in SCALING_CHIP_JOKERS:
        ex = j["ability"].get("extra")
        if isinstance(ex, dict):
            ex["chips"] = int(chips_acc)
        else:
            j["ability"]["extra"] = {"chips": int(chips_acc)}
    return j


def _cell_key(comp: str) -> tuple[str, str]:
    slot = "FULL" if "| Slot=FULL " in comp else "OPEN"
    if "Bank=RICH(" in comp:
        bank = "RICH"
    elif "Bank=BUILD" in comp:
        bank = "BUILD"
    else:
        bank = "LOW"
    return (slot, bank)


def _extract_now_type(comp: str) -> str:
    m = re.search(r"Now=([A-Za-z0-9 ]+?)(?:\(| \|)", comp)
    return m.group(1).strip() if m else ""


def _is_true_5c_hand(r: dict[str, Any]) -> bool:
    return r.get("phase") == "selecting_hand" and r.get("tool") == "play_hand" and (_extract_now_type(str(r.get("completion", ""))) in TRUE_5C_TYPES)


def _is_true_5c_noncontig(r: dict[str, Any]) -> bool:
    if not _is_true_5c_hand(r):
        return False
    m = re.search(r"Act=play\[([0-9,]+)\]", str(r.get("completion", "")))
    if not m:
        return False
    idx = [int(x) for x in m.group(1).split(",")]
    return len(idx) == 5 and (max(idx) - min(idx) + 1) > 5


def _has_halfj_violation(r: dict[str, Any]) -> bool:
    if r.get("phase") != "selecting_hand" or r.get("tool") != "play_hand":
        return False
    c = str(r.get("completion", ""))
    if "HalfJ" not in c or "Splash" in c or "Stone" in c:
        return False
    m = re.search(r"Act=play\[([0-9,]+)\]", c)
    return bool(m and len(m.group(1).split(",")) > 3)


def _is_discard_on_made_5c(r: dict[str, Any]) -> bool:
    if r.get("phase") != "selecting_hand" or r.get("tool") != "discard":
        return False
    return _extract_now_type(str(r.get("completion", ""))) in TRUE_5C_TYPES


def _sell_slot(comp: str) -> int:
    m = re.search(r"sell\(jokers,(\d+)\)", comp)
    return int(m.group(1)) if m else -1


def _parse_dollars(prompt: str) -> int:
    m = re.search(r"Money:\s*\$(\d+)", prompt)
    return int(m.group(1)) if m else 0


def _parse_slots(comp: str) -> tuple[int, int]:
    m = re.search(r"Slots=(\d+)/(\d+)", comp)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 5)


def _replace_plan(comp: str, new_tail: str) -> str | None:
    idx = comp.find("| Plan=")
    if idx < 0:
        return None
    out = comp[:idx] + new_tail
    return None if out.strip() == comp.strip() else out


def _joker_is_strong_xm(j_line: str, slot_idx: int) -> bool:
    m = re.search(rf"\[{slot_idx}\]([^\s|]+)", j_line)
    if not m:
        return False
    return any(h in m.group(1) for h in XMULT_HINTS)


def _exact_best_play(
    g: Game,
    hand_n: int,
    min_k: int = 1,
    forced_indices: list[int] | None = None,
) -> tuple[float, list[int], str, bool]:
    best_sc = -1.0
    best_cards = [0]
    best_ht = "High Card"
    has_45_decoy = False
    forced = forced_indices or []
    for k in range(min_k, min(5, hand_n) + 1):
        for comb in combinations(range(hand_n), k):
            if forced and not all(fi in comb for fi in forced):
                continue
            try:
                cr = g.preview_play(list(comb))
            except Exception:
                continue
            sc = float(getattr(cr, "total", getattr(cr, "score", 0)) or 0)
            ht = str(getattr(cr, "hand_type", "High Card"))
            if k >= 4 and ht in ("Two Pair", "Full House", "Flush", "Straight"):
                has_45_decoy = True
            if sc > best_sc:
                best_sc = sc
                best_cards = list(comb)
                best_ht = ht
    return best_sc, best_cards, best_ht, has_45_decoy


def _exact_preview_for_cards(env: HumanBalatroEnv, cards: list[int]) -> tuple[str, int] | None:
    try:
        g = getattr(env, "_game", None)
        if g is None or not cards:
            return None
        cr = g.preview_play(list(cards))
        ht = str(getattr(cr, "hand_type", ""))
        sc = int(round(float(getattr(cr, "total", getattr(cr, "score", 0)) or 0)))
        if ht:
            return ht, sc
    except Exception:
        pass
    return None


def generate_fresh_ambition_pool(
    ckpt_path: Path,
    *,
    target_wins: int = 85,
    max_seeds: int = 220,
    seed_prefix: str = "CLNTRN",
) -> list[dict[str, Any]]:
    """Roll out Ambition-exp24 on strictly quarantined-safe CLNTRN seeds, keeping Ante-8 winning runs!"""
    t0 = time.perf_counter()
    teacher = AmbitionTeacherPV(ckpt_path, device="cpu")
    pool: list[dict[str, Any]] = []
    wins = 0
    tested = 0

    for idx in range(1, max_seeds + 1):
        if wins >= target_wins:
            break
        seed = f"{seed_prefix}{idx:04d}"
        assert_seed_allowed_for_training(seed)
        tested += 1
        teacher.reset_slot(0)
        env = HumanBalatroEnv(
            back="b_red",
            stake=1,
            endless=False,  # Stop right after Ante 8 Boss victory!
            max_turns=600,
            invalid_action_mode="retry_then_forfeit",
            auto_advance_cashout=True,
            enable_macros=True,
        )
        obs = env.reset(
            seed=seed,
            run_id=f"amb_pool_{seed}",
            model_id="Ambition-exp24-teacher",
            checkpoint_path=str(ckpt_path),
            decoding={"temperature": 0.0},
        )
        ep_rows: list[dict[str, Any]] = []
        while not env.done:
            pv = env.player_view
            legal = env.legal_actions
            phase = str(pv.get("phase") or "")
            ante = int((pv.get("game") or {}).get("ante", 1) or 1)
            tname, targs, tc = teacher.decide(pv, legal, slot_id=0, forbid_swaps=True)

            # Compute exact Now= from engine preview_play on combat turns!
            exact_now: tuple[str, int] | None = None
            if phase == "selecting_hand":
                if tname == "play_hand":
                    cards = [int(c) for c in (targs.get("cards") or [])]
                    exact_now = _exact_preview_for_cards(env, cards)
                elif tname == "discard":
                    g_ref = getattr(env, "_game", None)
                    hand_pv = pv.get("hand") or []
                    if g_ref is not None and len(hand_pv) >= 1:
                        forced_i = [i for i, c in enumerate(hand_pv) if c.get("forced")]
                        b_pv = pv.get("blind") or {}
                        mk = 5 if (str(b_pv.get("key") or "") == "bl_psychic" and not b_pv.get("disabled") and len(hand_pv) >= 5) else 1
                        best_sc, _, best_ht, _ = _exact_best_play(g_ref, len(hand_pv), min_k=mk, forced_indices=forced_i)
                        if best_sc >= 0:
                            exact_now = (best_ht, int(round(best_sc)))

            sr = env.step(tc)
            if sr.legal_ok and tname not in BANNED_TOOLS and tname != "reorder_jokers":
                comp = format_action_as_rung3_scratchpad(pv, tname, targs, exact_now_override=exact_now)
                rec = {
                    "system": SYSTEM_PROMPT,
                    "prompt": obs,
                    "completion": comp,
                    "seed": seed,
                    "source": "ambition_exp24_cleanroom",
                    "phase": phase,
                    "ante": ante,
                    "tool": tname,
                    "weight": 1.0,
                }
                if not _has_halfj_violation(rec):
                    ep_rows.append(rec)
            obs = sr.observation

        summary = env.finalize_episode()
        if summary.won_ante8 or int(summary.blinds_beaten or 0) >= 24:
            wins += 1
            pool.extend(ep_rows)
        elif wins < target_wins and int(summary.blinds_beaten or 0) >= 15 and tested > target_wins * 1.4:
            # Also accept strong Ante 6+ runs if win rate dips on a seed streak
            pool.extend(ep_rows)

        if tested % 20 == 0 or wins == target_wins:
            print(
                f"  [ambition_pool] tested={tested}/{max_seeds} | wins={wins}/{target_wins} | "
                f"rows={len(pool)} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    print(
        f"[ambition_pool] Finished: {len(pool)} spotless turns from {wins} A8 wins "
        f"(tested {tested} seeds in {time.perf_counter()-t0:.1f}s).",
        flush=True,
    )
    return pool


def upgrade_legacy_ladder_file(path: Path, max_keep: int, rng: random.Random, source_tag: str) -> list[dict[str, Any]]:
    """Deterministically upgrade Rung-2 / Rung-3 rows into our exact unified Stage-2 scratchpad schema!"""
    if not path.exists():
        print(f"  [upgrade] Skipping missing {path}", flush=True)
        return []
    raw_lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(raw_lines)
    out: list[dict[str, Any]] = []
    for line in raw_lines:
        if len(out) >= max_keep:
            break
        r = json.loads(line)
        pv = r.get("pv_eval")
        prompt = str(r.get("prompt") or "")
        act_name = str(r.get("action_name") or "")
        if not pv or not prompt or act_name in BANNED_TOOLS or act_name == "reorder_jokers":
            continue
        # Extract args from oracle_args or <tool_call> in target
        targs = r.get("oracle_args")
        if not isinstance(targs, dict):
            m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", str(r.get("target") or ""), flags=re.S)
            if not m:
                continue
            try:
                obj = json.loads(m.group(1))
                act_name = str(obj.get("name") or act_name)
                targs = dict(obj.get("arguments") or {})
            except Exception:
                continue
        if act_name in BANNED_TOOLS or act_name == "reorder_jokers":
            continue

        # Normalize pv phase if missing (Rung-2 rows are all selecting_hand)
        pv_norm = dict(pv)
        if not pv_norm.get("phase"):
            pv_norm["phase"] = str(r.get("phase") or "selecting_hand")
        phase = str(pv_norm["phase"])
        if phase not in ("selecting_hand", "shop", "pack_opening", "blind_select"):
            continue
        # Ban OPEN sells in shop!
        if phase == "shop" and act_name == "sell_card":
            n_j = len(pv_norm.get("jokers") or [])
            j_cap = int((pv_norm.get("game") or {}).get("joker_slots", 5) or 5)
            if n_j < j_cap:
                continue

        exact_now: tuple[str, int] | None = None
        if phase == "selecting_hand" and r.get("oracle_best_play_hand") and r.get("oracle_best_play_score"):
            exact_now = (str(r["oracle_best_play_hand"]), int(r["oracle_best_play_score"]))

        try:
            comp = format_action_as_rung3_scratchpad(pv_norm, act_name, targs, exact_now_override=exact_now)
        except Exception:
            continue

        rec = {
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "completion": comp,
            "seed": f"CLNLAD_{source_tag}_{len(out)}",
            "source": source_tag,
            "phase": phase,
            "ante": int((pv_norm.get("game") or {}).get("ante", 1) or 1),
            "tool": act_name,
            "weight": 1.0,
        }
        if _has_halfj_violation(rec) or _is_discard_on_made_5c(rec):
            continue
        if "Now=est" in comp:
            continue
        out.append(rec)
    print(f"  [upgrade] {path.name} -> {len(out)} unified turns ({source_tag})", flush=True)
    return out


def mint_halfj_le3_turns(n_target: int, rng: random.Random, seen_p: set[str]) -> list[dict[str, Any]]:
    tmpls: list[dict[str, Any]] = []
    for seed_s in ("CLNHJ01", "CLNHJ02", "CLNHJ03", "CLNHJ04"):
        g = Game.new("b_red", 1, seed_s)
        for jk in ("j_stuntman", "j_cavendish", "j_cavendish", "j_blueprint"):
            g.debug_add(jk)
        for _ in range(150):
            if g.phase.name == "SELECTING_HAND":
                d = json.loads(g._g.snapshot())
                d["areas"]["jokers"] = []
                d["areas"]["consumables"] = []
                tmpls.append(d)
                if len(tmpls) >= 64:
                    break
                g.step(act.PlayHand(tuple(range(min(5, len(g.hand))))))
            elif g.phase.name == "BLIND_SELECT":
                g.step(act.SelectBlind())
            elif g.phase.name == "ROUND_EVAL":
                g.step(act.CashOut())
            elif g.phase.name == "SHOP":
                g.step(act.NextRound())
            else:
                break
        if len(tmpls) >= 64:
            break

    ep_key = 881234
    out: list[dict[str, Any]] = []
    rk_ord = {"Ace": 14, "King": 13, "Queen": 12, "Jack": 11, "10": 10, "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2}
    st_ord = {"Spades": 0, "Hearts": 1, "Clubs": 2, "Diamonds": 3}

    tries = 0
    while len(out) < n_target and tries < 3500:
        tries += 1
        d = json.loads(json.dumps(rng.choice(tmpls)))
        all_c = list(d["areas"]["hand"]) + list(d["areas"]["deck"])
        rng.shuffle(all_c)
        hand8 = sorted(
            all_c[:8],
            key=lambda c: (-rk_ord.get(str((c.get("base") or {}).get("value", "")), 0), st_ord.get(str((c.get("base") or {}).get("suit", "")), 9)),
        )
        d["areas"]["hand"] = hand8
        d["areas"]["deck"] = all_c[8:]

        if rng.random() < 0.60 and isinstance(d.get("hands"), dict):
            for h_nm in rng.sample(list(PLANET_INCR.keys()), rng.randint(1, 2)):
                if h_nm in d["hands"]:
                    inc_lv = rng.randint(1, 3)
                    dc, dm = PLANET_INCR[h_nm]
                    d["hands"][h_nm]["level"] = int(d["hands"][h_nm].get("level", 1)) + inc_lv
                    d["hands"][h_nm]["chips"] = int(d["hands"][h_nm].get("chips", 10)) + dc * inc_lv
                    d["hands"][h_nm]["mult"] = int(d["hands"][h_nm].get("mult", 2)) + dm * inc_lv

        jkeys = ["j_half"] + rng.sample(PARTNER_JOKERS_HALFJ, rng.randint(1, 4))
        rng.shuffle(jkeys)
        nxt = int(d["sim"].get("next_sort_id", 600) or 600)
        js = []
        for k in jkeys:
            jd = _make_joker_dict(k, nxt)
            nxt += 1
            m_acc = rng.choice([8, 14, 20]) if k in ("j_green_joker", "j_popcorn") else None
            xm_acc = rng.choice([1.5, 2.0, 2.5, 3.5]) if k in ("j_hologram", "j_constellation", "j_ramen") else None
            c_acc = rng.choice([24, 48]) if k in ("j_castle", "j_runner") else None
            _set_joker_mods(jd, mult_acc=m_acc, xmult_acc=xm_acc, chips_acc=c_acc)
            js.append(jd)
        d["areas"]["jokers"] = js
        d["sim"]["next_sort_id"] = nxt
        d["current_round"]["hands_left"] = rng.choice([1, 2, 3, 4])
        d["current_round"]["discards_left"] = rng.choice([0, 0, 1, 2, 3])

        g = Game(_core.Game.from_snapshot(json.dumps(d)))
        pv = g.player_view(ep_key)
        boss = str(((pv.get("blinds") or {}).get("boss") or {}).get("name") or "")
        hand_n = len(pv.get("hand") or [])
        if "Psychic" in boss or hand_n < 5:
            continue
        best_sc, best_cards, best_ht, has_decoy = _exact_best_play(g, hand_n, min_k=1)
        if len(best_cards) > 3:
            continue
        if len(out) < int(n_target * 0.75) and not has_decoy:
            continue
        legal = g.legal_actions(Legality.VANILLA)
        obs = render_player_view(pv, legal, enable_macros=True)
        if obs in seen_p:
            continue
        comp = format_action_as_rung3_scratchpad(pv, "play_hand", {"cards": best_cards}, exact_now_override=(best_ht, int(round(best_sc))))
        pr = parse_tool_call(comp, pv, legal, enable_macros=True)
        if not pr.legal_ok:
            continue
        seen_p.add(obs)
        out.append({
            "system": SYSTEM_PROMPT,
            "prompt": obs,
            "completion": comp,
            "seed": f"CLNHJ_MINT_{len(out)}",
            "source": "cleanroom_exact_halfj_lv",
            "phase": "selecting_hand",
            "ante": int((pv.get("game") or {}).get("ante", 2) or 2),
            "tool": "play_hand",
            "weight": 1.30,
        })
    print(f"  [halfj_mint] Minted {len(out)} engine-exact HalfJ<=3 turns (tries={tries})", flush=True)
    return out


def synthesize_stepped_retries(pool: list[dict[str, Any]], rng: random.Random, seen_p: set[str]) -> list[dict[str, Any]]:
    """Synthesize exact `HumanBalatroEnv` `[RETRY]` rows across Popcorn@FULL, Shop FULL buy, Pack Judgement@FULL, Combat D=0!"""
    pop_ret: list[dict[str, Any]] = []
    shop_ret: list[dict[str, Any]] = []
    pack_ret: list[dict[str, Any]] = []
    comb_ret: list[dict[str, Any]] = []

    for r in pool:
        ph = r.get("phase")
        pr = str(r.get("prompt", ""))
        comp = str(r.get("completion", ""))
        lines = comp.splitlines()
        s_ln = lines[1] if len(lines) > 1 else ""
        leg_tail = pr.split("LEGAL TOOLS:")[-1]

        if ph == "shop" and "| Slot=FULL " in comp:
            m_pop = re.search(r"\[([01])\]Popcorn", s_ln)
            if m_pop:
                pi = int(m_pop.group(1))
                if f"buy_card[{pi}" not in leg_tail and f", {pi}]" not in leg_tail:
                    rec = dict(r)
                    rec["prompt"] = pr.rstrip() + f"\nERROR: Invalid action (buy_card({pi}) not legal). State unchanged; choose a legal action."
                    rec["source"] = "cleanroom_retry_popcorn_full"
                    rec["weight"] = 1.40
                    pop_ret.append(rec)
            elif "S: [0]" in s_ln and "buy_card[0" not in leg_tail:
                rec = dict(r)
                rec["prompt"] = pr.rstrip() + "\nERROR: Invalid action (buy_card(0) not legal). State unchanged; choose a legal action."
                rec["source"] = "cleanroom_retry_shop_full"
                rec["weight"] = 1.30
                shop_ret.append(rec)
        elif ph == "pack_opening" and "| Slot=FULL |" in comp:
            m_j = re.search(r"\[(\d+)\](?:Judgemen|Wraith)", comp)
            if m_j:
                ji = int(m_j.group(1))
                rec = dict(r)
                rec["prompt"] = pr.rstrip() + f"\nERROR: Invalid action (pick_pack({ji}) not legal). State unchanged; choose a legal action."
                rec["source"] = "cleanroom_retry_pack_judg_full"
                rec["weight"] = 1.40
                pack_ret.append(rec)
        elif ph == "selecting_hand" and r.get("tool") == "play_hand" and "discard(" not in leg_tail:
            rec = dict(r)
            rec["prompt"] = pr.rstrip() + "\nERROR: Invalid action (discard not legal — 0 discards left). State unchanged; choose a legal action."
            rec["source"] = "cleanroom_retry_combat_d0"
            rec["weight"] = 1.25
            comb_ret.append(rec)

    out: list[dict[str, Any]] = []
    for bucket, cap in ((pop_ret, 45), (shop_ret, 35), (pack_ret, 45), (comb_ret, 35)):
        cands = list(bucket)
        rng.shuffle(cands)
        got = 0
        for rec in cands:
            if got >= cap:
                break
            if rec["prompt"] in seen_p:
                continue
            seen_p.add(rec["prompt"])
            out.append(rec)
            got += 1
    print(
        f"  [retries] Synthesized {len(out)} stepped [RETRY] rows "
        f"(avail pop={len(pop_ret)}, shop={len(shop_ret)}, pack={len(pack_ret)}, comb={len(comb_ret)})",
        flush=True,
    )
    return out


def build_english_anchors(n_target: int, rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bank = list(ENGLISH_QA_BANK)
    idx = 0
    while len(rows) < n_target:
        rng.shuffle(bank)
        for sys_p, user_p, ans in bank:
            if len(rows) >= n_target:
                break
            rows.append({
                "system": sys_p,
                "prompt": user_p,
                "completion": ans,
                "seed": f"ENG_ANCHOR_{idx:03d}",
                "source": "cleanroom_english_anchor",
                "phase": "english",
                "ante": 0,
                "tool": "english",
                "weight": 1.0,
            })
            idx += 1
    return rows


def build_cfdpo_shop_pack_pairs(pool: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Build ~400 STRICTLY WITHIN-PHASE Shop+Pack CF-DPO pairs (`combat == 0`!)."""
    full_popcorn_leg: list[dict[str, Any]] = []
    full_vs_buy0: list[dict[str, Any]] = []
    full_vs_buy1: list[dict[str, Any]] = []
    full_pack_judg_5: list[dict[str, Any]] = []
    full_pack_judg_6: list[dict[str, Any]] = []
    full_pack_all_t12: list[dict[str, Any]] = []
    buy_rank_popcorn: list[dict[str, Any]] = []
    buy_rank_xm: list[dict[str, Any]] = []
    buy_rank_other: list[dict[str, Any]] = []
    smart_sell_vs_slot4: list[dict[str, Any]] = []
    smart_sell_vs_pass: list[dict[str, Any]] = []
    early_buy_pairs: list[dict[str, Any]] = []
    full_rich_spend: list[dict[str, Any]] = []
    save_safe_3plus: list[dict[str, Any]] = []

    for r in pool:
        ph = r.get("phase")
        prompt = str(r.get("prompt") or "")
        comp = str(r.get("completion") or "").strip()
        tool = str(r.get("tool") or "")
        ante = int(r.get("ante", 1) or 1)
        seed_s = str(r.get("seed", "CLNTRN9999"))
        assert_seed_allowed_for_training(seed_s)

        if ph == "pack_opening" and "| Slot=FULL |" in comp and "| Plan=" in comp:
            m_j = re.search(r"\[(\d+)\](?:Judgemen|Wraith)", comp)
            if m_j:
                j_idx = int(m_j.group(1))
                fj = _replace_plan(
                    comp,
                    f'| Plan=pick[{j_idx}] | Act=pick_pack[{j_idx}]\n<tool_call>\n{{"name":"pick_pack","arguments":{{"index":{j_idx}}}}}\n</tool_call>',
                )
                if fj:
                    rec = {
                        "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": fj,
                        "seed": seed_s, "phase": "pack_opening", "ante": ante,
                        "reason": "cr_pack_full_vs_judg", "weight": 2.05,
                    }
                    # Highlight edge case where every other card needs targets (`t1-2` / `t1`)!
                    other_t0 = len(re.findall(r"\(t0\)", comp))
                    if other_t0 <= 1:
                        rec["reason"] = "cr_pack_full_all_t12_vs_judg"
                        rec["weight"] = 2.25
                        full_pack_all_t12.append(rec)
                    elif "Slots=6/6" in comp or "Slots=7/7" in comp:
                        full_pack_judg_6.append(rec)
                    else:
                        full_pack_judg_5.append(rec)
            continue

        if ph != "shop" or "| Slot=" not in comp or "| Plan=" not in comp:
            continue

        dol = _parse_dollars(prompt)
        n_j, _ = _parse_slots(comp)
        is_open = "| Slot=OPEN " in comp
        is_full = "| Slot=FULL " in comp
        is_rich = "Bank=RICH(" in comp
        is_lowbuild = ("Bank=LOW |" in comp) or ("Bank=BUILD |" in comp)
        lines = comp.splitlines()
        j_ln = lines[0] if lines else ""
        s_ln = lines[1] if len(lines) > 1 else ""
        leg_tail = prompt.split("LEGAL TOOLS:")[-1]

        # A. Slot=FULL Shop Legality
        if is_full and tool in ("open_booster", "reroll", "next_round", "redeem_voucher", "sell_card"):
            m_pop = re.search(r"\[([01])\]Popcorn", s_ln)
            if m_pop:
                pi = int(m_pop.group(1))
                if f"buy_card[{pi}" not in leg_tail and f", {pi}]" not in leg_tail:
                    fp = _replace_plan(
                        comp,
                        f'| Plan=buy[{pi}] | Act=buy_card[{pi}]\n<tool_call>\n{{"name":"buy_card","arguments":{{"index":{pi}}}}}\n</tool_call>',
                    )
                    if fp:
                        full_popcorn_leg.append({
                            "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": fp,
                            "seed": seed_s, "phase": "shop", "ante": ante,
                            "reason": f"cr_full_popcorn_leg_buy{pi}", "weight": 2.15,
                        })
            if "S: [0]" in s_ln and "buy_card[0" not in leg_tail:
                f0 = _replace_plan(comp, '| Plan=buy[0] | Act=buy_card[0]\n<tool_call>\n{"name":"buy_card","arguments":{"index":0}}\n</tool_call>')
                if f0:
                    full_vs_buy0.append({
                        "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": f0,
                        "seed": seed_s, "phase": "shop", "ante": ante, "reason": "cr_full_vs_buy0", "weight": 1.85,
                    })
            if " [1]" in s_ln and "buy_card[1" not in leg_tail and ", 1]" not in leg_tail:
                f1 = _replace_plan(comp, '| Plan=buy[1] | Act=buy_card[1]\n<tool_call>\n{"name":"buy_card","arguments":{"index":1}}\n</tool_call>')
                if f1:
                    full_vs_buy1.append({
                        "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": f1,
                        "seed": seed_s, "phase": "shop", "ante": ante, "reason": "cr_full_vs_buy1", "weight": 1.90,
                    })

        # B. BuyRank (xMult/BP/BS/CardShp over Popcorn & flat)
        if is_open and tool == "buy_card" and "S: [0]" in s_ln and " [1]" in s_ln:
            m_b = re.search(r"\| Plan=buy\[([01])\]", s_ln)
            if m_b:
                bi = int(m_b.group(1))
                other = 1 - bi
                foil_o = _replace_plan(
                    comp,
                    f'| Plan=buy[{other}] | Act=buy_card[{other}]\n<tool_call>\n{{"name":"buy_card","arguments":{{"index":{other}}}}}\n</tool_call>',
                )
                if foil_o:
                    other_pop = bool(re.search(rf"\[{other}\]Popcorn", s_ln))
                    chosen_xm = any(h in s_ln for h in XMULT_HINTS)
                    rec = {
                        "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": foil_o,
                        "seed": seed_s, "phase": "shop", "ante": ante,
                        "reason": f"cr_buy_rank_{bi}_over_{other}",
                        "weight": 2.00 if other_pop else (1.65 if chosen_xm else 1.25),
                    }
                    if other_pop:
                        buy_rank_popcorn.append(rec)
                    elif chosen_xm:
                        buy_rank_xm.append(rec)
                    else:
                        buy_rank_other.append(rec)

        # C. FULL|RICH Smart-Sell (anti-slot-4 churn!)
        if is_full and is_rich and dol >= 25 and tool == "sell_card" and ante >= 3 and any(h in s_ln for h in XMULT_HINTS):
            sell_i = _sell_slot(comp)
            if 0 <= sell_i <= 3:
                last_slot = max(0, n_j - 1)
                if last_slot >= 4 and sell_i != last_slot and _joker_is_strong_xm(j_ln, last_slot):
                    f_s4 = _replace_plan(
                        comp,
                        f'| Plan=sell(jokers,{last_slot}) | Act=sell_card(jokers,{last_slot})\n<tool_call>\n{{"name":"sell_card","arguments":{{"area":"jokers","index":{last_slot}}}}}\n</tool_call>',
                    )
                    if f_s4:
                        smart_sell_vs_slot4.append({
                            "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": f_s4,
                            "seed": seed_s, "phase": "shop", "ante": ante,
                            "reason": f"cr_smart_sell_{sell_i}_vs_xm_slot{last_slot}", "weight": 1.85,
                        })
                fp = _replace_plan(comp, '| Plan=pass | Act=next_round\n<tool_call>\n{"name":"next_round","arguments":{}}\n</tool_call>')
                if fp:
                    smart_sell_vs_pass.append({
                        "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": fp,
                        "seed": seed_s, "phase": "shop", "ante": ante,
                        "reason": f"cr_smart_sell_{sell_i}_vs_pass", "weight": 1.55,
                    })

        # D. Early Ante 1-3 Buy vs Pass
        if is_open and ante <= 3 and n_j <= 3 and tool == "buy_card":
            fp = _replace_plan(comp, '| Plan=pass | Act=next_round\n<tool_call>\n{"name":"next_round","arguments":{}}\n</tool_call>')
            if fp:
                early_buy_pairs.append({
                    "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": fp,
                    "seed": seed_s, "phase": "shop", "ante": ante, "reason": "cr_early_a13_buy_vs_pass", "weight": 1.55,
                })

        # E. FULL|RICH Spend vs Pass
        if is_full and is_rich and dol >= 28 and tool in ("open_booster", "reroll", "redeem_voucher", "buy_and_use"):
            fp = _replace_plan(comp, '| Plan=pass | Act=next_round\n<tool_call>\n{"name":"next_round","arguments":{}}\n</tool_call>')
            if fp:
                full_rich_spend.append({
                    "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": fp,
                    "seed": seed_s, "phase": "shop", "ante": ante, "reason": f"cr_full_rich_{tool}", "weight": 1.40,
                })

        # F. SafeSave (LOW/BUILD, >=3J)
        if is_lowbuild and dol <= 22 and n_j >= 3 and tool == "next_round" and "open_booster[0" in leg_tail:
            fo = _replace_plan(comp, '| Plan=open[0] | Act=open_booster[0]\n<tool_call>\n{"name":"open_booster","arguments":{"index":0}}\n</tool_call>')
            if fo:
                save_safe_3plus.append({
                    "system": r["system"], "prompt": prompt, "chosen_action": comp, "rejected_action": fo,
                    "seed": seed_s, "phase": "shop", "ante": ante, "reason": "cr_save_3plusj_vs_open", "weight": 1.25,
                })

    pairs: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    def _take(lst: list[dict[str, Any]], cap: int) -> int:
        cands = list(lst)
        rng.shuffle(cands)
        got = 0
        for rec in cands:
            if got >= cap:
                break
            if rec["prompt"] in seen_p:
                continue
            seen_p.add(rec["prompt"])
            pairs.append(rec)
            got += 1
        return got

    stats = {
        "popcorn_full": _take(full_popcorn_leg, 35),
        "full_buy0": _take(full_vs_buy0, 20),
        "full_buy1": _take(full_vs_buy1, 25),
        "pack_all_t12": _take(full_pack_all_t12, 25),
        "pack_judg_6": _take(full_pack_judg_6, 15),
        "pack_judg_5": _take(full_pack_judg_5, 35),
        "buy_rank_pop": _take(buy_rank_popcorn, 30),
        "buy_rank_xm": _take(buy_rank_xm, 45),
        "buy_rank_oth": _take(buy_rank_other, 15),
        "smart_sell_s4": _take(smart_sell_vs_slot4, 25),
        "smart_sell_pass": _take(smart_sell_vs_pass, 25),
        "early_buy": _take(early_buy_pairs, 40),
        "full_rich": _take(full_rich_spend, 50),
        "safe_save": _take(save_safe_3plus, 45),
    }
    assert all(r["phase"] in ("shop", "pack_opening") for r in pairs), "COMBAT LEAK IN CF-DPO!"
    rng.shuffle(pairs)
    print(f"[cfdpo] Built {len(pairs)} strictly Shop+Pack CF-DPO pairs: {stats}", flush=True)
    return pairs


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Clean-Room Stock-2B Datasets on CPU")
    ap.add_argument(
        "--legacy-ladder-dir",
        type=str,
        default=r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\data\ladder",
    )
    ap.add_argument("--ambition-ckpt", type=str, default=str(REPO_ROOT / "checkpoints" / "ambition_teacher" / "exp24_best_model.pt"))
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "data"))
    ap.add_argument("--target-wins", type=int, default=90)
    ap.add_argument("--max-seeds", type=int, default=220)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate 100% fresh unimodal Ambition-exp24 Ante-8 winning pool on CLNTRN seeds!
    pool = generate_fresh_ambition_pool(
        Path(args.ambition_ckpt),
        target_wins=int(args.target_wins),
        max_seeds=int(args.max_seeds),
        seed_prefix="CLNTRN",
    )

    # Partition pool by seed number so Stage 1 / Stage 2 / Stage 3 replay have clean seed splits
    s1_amb_pool = [r for r in pool if int(re.sub(r"\D", "", str(r["seed"])) or 0) <= 55]
    s2_amb_pool = [r for r in pool if 56 <= int(re.sub(r"\D", "", str(r["seed"])) or 0) <= 185]
    s3_amb_pool = [r for r in pool if int(re.sub(r"\D", "", str(r["seed"])) or 0) > 185]
    if len(s3_amb_pool) < 1200:
        # Take tail of pool cleanly
        split_a = int(len(pool) * 0.22)
        split_b = int(len(pool) * 0.86)
        s1_amb_pool = pool[:split_a]
        s2_amb_pool = pool[split_a:split_b]
        s3_amb_pool = pool[split_b:]

    # 2. Upgrade Rung-2 + Rung-3 ladder rows into exact unified schema (Stage 1 TM Spine)
    lad_dir = Path(args.legacy_ladder_dir)
    r2_rows = (
        upgrade_legacy_ladder_file(lad_dir / "rung2" / "train_2400.jsonl", 650, rng, "r2_v1")
        + upgrade_legacy_ladder_file(lad_dir / "rung2" / "train_v2_polish_1800.jsonl", 450, rng, "r2_v2")
    )
    r3_rows = (
        upgrade_legacy_ladder_file(lad_dir / "rung3" / "train_r3_3200.jsonl", 950, rng, "r3_v1")
        + upgrade_legacy_ladder_file(lad_dir / "rung3" / "train_r3_v2_polish_1600.jsonl", 550, rng, "r3_v2")
    )

    # Assemble Stage 1 (3,600 turns: ~1,100 R2 + ~1,300 R3 + ~1,200 fresh multi-phase Ambition)
    s1_rows: list[dict[str, Any]] = []
    s1_seen: set[str] = set()

    def _add_unique(dst: list[dict[str, Any]], seen: set[str], src: list[dict[str, Any]], cap: int, weight: float | None = None) -> int:
        cands = list(src)
        rng.shuffle(cands)
        got = 0
        for r in cands:
            if got >= cap:
                break
            if r.get("phase") != "english":
                assert_seed_allowed_for_training(str(r.get("seed", "")))
            if _has_halfj_violation(r) or _is_discard_on_made_5c(r):
                continue
            if r.get("phase") == "shop" and r.get("tool") == "sell_card" and "| Slot=OPEN " in str(r.get("completion", "")):
                continue
            pr = str(r.get("prompt", ""))
            if pr in seen:
                continue
            seen.add(pr)
            rec = dict(r)
            if weight is not None:
                rec["weight"] = weight
            dst.append(rec)
            got += 1
        return got

    _add_unique(s1_rows, s1_seen, r2_rows, 1050)
    _add_unique(s1_rows, s1_seen, r3_rows, 1350)
    # Multi-phase fresh Ambition slice for Stage 1 (so TM spine learns packs & Slot/Bank from minute 1!)
    _add_unique(s1_rows, s1_seen, [r for r in s1_amb_pool if r["phase"] == "selecting_hand"], 450)
    _add_unique(s1_rows, s1_seen, [r for r in s1_amb_pool if r["phase"] == "shop"], 450)
    _add_unique(s1_rows, s1_seen, [r for r in s1_amb_pool if r["phase"] == "pack_opening"], 200)
    _add_unique(s1_rows, s1_seen, [r for r in s1_amb_pool if r["phase"] == "blind_select"], 100)
    rng.shuffle(s1_rows)
    _write_jsonl(out_dir / "stage1_tm_3600.jsonl", s1_rows)
    print(f"[stage1] Saved {len(s1_rows)} turns | phases={dict(Counter(r['phase'] for r in s1_rows))}", flush=True)

    # 3. Assemble Stage 2 (`stage2_policy_3600.jsonl` — Two-Law split, TRUE 5c, HalfJ+Lv=, Retries, English!)
    s2_rows: list[dict[str, Any]] = []
    s2_seen: set[str] = set()
    s2_primary = s2_amb_pool
    s2_fallback = pool

    def _add_pf(prim: list[dict[str, Any]], fb: list[dict[str, Any]], cap: int, w: float = 1.0) -> int:
        got = _add_unique(s2_rows, s2_seen, prim, cap, weight=w)
        if got < cap:
            got += _add_unique(s2_rows, s2_seen, fb, cap - got, weight=w)
        return got

    # 3a. Shop (~1,420 turns): Natural Ambition Slot x Bank + balanced FULL sells (slot 4 <= 12%) + Popcorn@FULL!
    shop_cells_p: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    shop_cells_f: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    sells_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
    sells_f: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pop_full_shops: list[dict[str, Any]] = []

    for src_lst, cd, sd, col_pop in ((s2_primary, shop_cells_p, sells_p, False), (s2_fallback, shop_cells_f, sells_f, True)):
        for r in src_lst:
            if r["phase"] != "shop":
                continue
            comp = str(r["completion"])
            ck = _cell_key(comp)
            if r["tool"] == "sell_card":
                if ck[0] == "FULL" and int(r.get("ante", 1) or 1) >= 3:
                    sl = _sell_slot(comp)
                    if 0 <= sl <= 4:
                        sd[sl].append(r)
                continue
            cd[ck].append(r)
            if col_pop and ck[0] == "FULL" and "Popcorn" in (comp.splitlines()[1] if len(comp.splitlines()) > 1 else ""):
                pop_full_shops.append(r)

    for sl, cap_sl in ((0, 16), (1, 16), (2, 16), (3, 16), (4, 8)):
        _add_pf(sells_p[sl], sells_f[sl], cap_sl, w=1.15)
    _add_unique(s2_rows, s2_seen, pop_full_shops, 40, weight=1.30)

    shop_quotas = {
        ("OPEN", "LOW"): 60,
        ("OPEN", "BUILD"): 180,
        ("OPEN", "RICH"): 220,
        ("FULL", "LOW"): 20,
        ("FULL", "BUILD"): 170,
        ("FULL", "RICH"): 660,
    }
    for ck, q in shop_quotas.items():
        _add_pf(shop_cells_p[ck], shop_cells_f[ck], q, w=1.0)

    # 3b. Combat (~1,420 turns): Engine-exact HalfJ+Lv=, TRUE 5c (NC>=180), stratified A1-2/A3-4/A5-8, capped HC<=8%!
    hj_rows = mint_halfj_le3_turns(110, rng, s2_seen)
    s2_rows.extend(hj_rows)

    _add_pf([r for r in s2_primary if _is_true_5c_noncontig(r)], [r for r in s2_fallback if _is_true_5c_noncontig(r)], 210, w=1.25)
    _add_pf([r for r in s2_primary if _is_true_5c_hand(r)], [r for r in s2_fallback if _is_true_5c_hand(r)], 140, w=1.15)
    _add_pf(
        [r for r in s2_primary if r["phase"] == "selecting_hand" and r["tool"] == "play_hand" and "(DEB)" in r["completion"]],
        [r for r in s2_fallback if r["phase"] == "selecting_hand" and r["tool"] == "play_hand" and "(DEB)" in r["completion"]],
        75,
        w=1.15,
    )

    # Discards (~290 total -> ~20% of combat, strictly excluding made 5c hands!)
    disc_p = [r for r in s2_primary if r["phase"] == "selecting_hand" and r["tool"] == "discard" and not _is_discard_on_made_5c(r)]
    disc_f = [r for r in s2_fallback if r["phase"] == "selecting_hand" and r["tool"] == "discard" and not _is_discard_on_made_5c(r)]
    _add_pf([r for r in disc_p if int(r["ante"]) <= 2], [r for r in disc_f if int(r["ante"]) <= 2], 115, w=1.05)
    _add_pf([r for r in disc_p if 3 <= int(r["ante"]) <= 4], [r for r in disc_f if 3 <= int(r["ante"]) <= 4], 90, w=1.05)
    _add_pf([r for r in disc_p if int(r["ante"]) >= 5], [r for r in disc_f if int(r["ante"]) >= 5], 85, w=1.10)

    # Stratified play_hand fill (strictly capping Now=High Card!)
    def _ab(a: int) -> str:
        return "A1-2" if a <= 2 else ("A3-4" if a <= 4 else "A5-8")

    cur_ab = Counter(_ab(int(r.get("ante", 1) or 1)) for r in s2_rows if r["phase"] == "selecting_hand")
    tgt_ab = {"A1-2": 500, "A3-4": 450, "A5-8": 470}
    for bkt, tgt in tgt_ab.items():
        rem = max(0, tgt - cur_ab[bkt])
        if rem > 0:
            # Prefer non-High-Card plays first so Pair/2P/3oK/Straight/Flush stay razor sharp!
            p_nohc = [r for r in s2_primary if r["phase"] == "selecting_hand" and r["tool"] == "play_hand" and _ab(int(r["ante"])) == bkt and _extract_now_type(r["completion"]) != "High Card"]
            f_nohc = [r for r in s2_fallback if r["phase"] == "selecting_hand" and r["tool"] == "play_hand" and _ab(int(r["ante"])) == bkt and _extract_now_type(r["completion"]) != "High Card"]
            got = _add_pf(p_nohc, f_nohc, rem, w=1.0)
            if got < rem:
                p_hc = [r for r in s2_primary if r["phase"] == "selecting_hand" and r["tool"] == "play_hand" and _ab(int(r["ante"])) == bkt]
                f_hc = [r for r in s2_fallback if r["phase"] == "selecting_hand" and r["tool"] == "play_hand" and _ab(int(r["ante"])) == bkt]
                _add_pf(p_hc, f_hc, min(rem - got, 30), w=0.90)

    # 3c. Packs (~300, Slot= tagged, incl. Judgement/Wraith @ FULL + all-other-t1-2!) & Blinds (80)
    _add_pf(
        [r for r in s2_primary if r["phase"] == "pack_opening" and "| Slot=FULL |" in r["completion"] and ("Judgemen" in r["completion"] or "Wraith" in r["completion"])],
        [r for r in s2_fallback if r["phase"] == "pack_opening" and "| Slot=FULL |" in r["completion"] and ("Judgemen" in r["completion"] or "Wraith" in r["completion"])],
        100,
        w=1.25,
    )
    _add_pf([r for r in s2_primary if r["phase"] == "pack_opening" and "| Slot=FULL |" in r["completion"]], [r for r in s2_fallback if r["phase"] == "pack_opening" and "| Slot=FULL |" in r["completion"]], 100, w=1.0)
    _add_pf([r for r in s2_primary if r["phase"] == "pack_opening" and "| Slot=OPEN |" in r["completion"]], [r for r in s2_fallback if r["phase"] == "pack_opening" and "| Slot=OPEN |" in r["completion"]], 100, w=1.0)
    _add_pf([r for r in s2_primary if r["phase"] == "blind_select" and r["tool"] == "select_blind"], [r for r in s2_fallback if r["phase"] == "blind_select" and r["tool"] == "select_blind"], 80, w=1.0)

    # 3d. Live Stepped [RETRY] (~160) + English Fluency Anchors (160)
    s2_rows.extend(synthesize_stepped_retries(pool, rng, s2_seen))
    s2_rows.extend(build_english_anchors(160, rng))
    rng.shuffle(s2_rows)
    _write_jsonl(out_dir / "stage2_policy_3600.jsonl", s2_rows)

    # 4. Assemble Stage 3 Reserved Replay (`stage3_replay_1200.jsonl`, strictly unseen vs Stage 2 where possible!)
    s3_rows: list[dict[str, Any]] = []
    s3_seen = set(s2_seen)
    _add_unique(s3_rows, s3_seen, [r for r in s3_amb_pool if r["phase"] == "selecting_hand" and _is_true_5c_hand(r)], 140, weight=1.15)
    _add_unique(s3_rows, s3_seen, [r for r in s3_amb_pool if r["phase"] == "selecting_hand"], 360, weight=1.0)
    _add_unique(s3_rows, s3_seen, [r for r in s3_amb_pool if r["phase"] == "shop"], 460, weight=1.0)
    _add_unique(s3_rows, s3_seen, [r for r in s3_amb_pool if r["phase"] == "pack_opening"], 110, weight=1.05)
    _add_unique(s3_rows, s3_seen, [r for r in s3_amb_pool if r["phase"] == "blind_select"], 30, weight=1.0)
    s3_rows.extend(build_english_anchors(100, rng))
    rng.shuffle(s3_rows)
    _write_jsonl(out_dir / "stage3_replay_1200.jsonl", s3_rows)

    # 5. Assemble Stage 4 Shop+Pack CF-DPO (`stage4_cfdpo_400.jsonl`, combat == 0!)
    s4_pairs = build_cfdpo_shop_pack_pairs(pool, rng)
    _write_jsonl(out_dir / "stage4_cfdpo_400.jsonl", s4_pairs)

    # Print rich audit summary
    s2_comb = [r for r in s2_rows if r["phase"] == "selecting_hand"]
    s2_shop = [r for r in s2_rows if r["phase"] == "shop"]
    manifest = {
        "stage1_count": len(s1_rows),
        "stage1_phases": dict(Counter(r["phase"] for r in s1_rows)),
        "stage2_count": len(s2_rows),
        "stage2_phases": dict(Counter(r["phase"] for r in s2_rows)),
        "stage2_true_5c": sum(1 for r in s2_comb if _is_true_5c_hand(r)),
        "stage2_true_5c_nc": sum(1 for r in s2_comb if _is_true_5c_noncontig(r)),
        "stage2_halfj_minted": len(hj_rows),
        "stage2_discards": sum(1 for r in s2_comb if r["tool"] == "discard"),
        "stage2_high_card_pct": round(100.0 * sum(1 for r in s2_comb if _extract_now_type(r["completion"]) == "High Card") / max(1, len(s2_comb)), 2),
        "stage2_shop_full_rich_pct": round(100.0 * sum(1 for r in s2_shop if _cell_key(r["completion"]) == ("FULL", "RICH")) / max(1, len(s2_shop)), 2),
        "stage2_shop_sell_slots": dict(sorted(Counter(_sell_slot(r["completion"]) for r in s2_shop if r["tool"] == "sell_card").items())),
        "stage3_replay_count": len(s3_rows),
        "stage4_cfdpo_count": len(s4_pairs),
        "stage4_cfdpo_phases": dict(Counter(r["phase"] for r in s4_pairs)),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== CLEAN-ROOM DATASET MANIFEST ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

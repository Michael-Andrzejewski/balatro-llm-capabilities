"""Build Strictly Quarantined Rung-3 v2 Surgical Polish Dataset (`train_r3_v2_polish_1600.jsonl`).

Directly targets EVERY live + dev + cold failure mode diagnosed on `rung3_tm_v1/epoch_2`:
  1. `empty_shop_next_round_ctrl` (340 rows): Breaks the `S: none` + 3..5 Jokers -> `Ord=fix`
     shortcut (which was 34:1 for 4 Jokers and 3:0 for 5 Jokers in `train_r3_3200.jsonl`!).
  2. `joker_ordering_decoupled` (180 rows): 90 disordered (half with non-empty shops!) +
     90 PAIRED post-reorder `Ord=ok -> next_round/play_hand` controls (reorder ONCE, then stop!).
  3. `open_slot_buy_and_swap_contrast` (160 rows): 100 open-slot (`1..4/5`) `[0]NonJoker + [1]xMult`
     direct buys (kills premature `sell_card` on open slots!) + 60 full-board swaps & A1 trap contrast.
  4. `retry_recovery_v2` (80 rows via REAL `HumanBalatroEnv.step()`): byte-exact recovery from
     identity `reorder_jokers` `bad_args`, `reorder_limit`, `bl_final_bell` with Jokers, & shop errors.
  5. `weak_joker_and_hard_play` (320 rows): 100 weak Ante 1-2 Joker discard/score-calibration rows
     (fixes `Now=Pair(~1080)` overestimation with decaying Popcorn/Greedy!), 160 hard Joker combos
     (Blackboard/Blueprint/PhotoChad/Bus/CardSharp/BaronMime), + 60 Straight/Flush 6-card-chain drills.
  6. `bl_final_bell_with_jokers_and_bosses` (120 rows): 70 `bl_final_bell_with_jokers` (50% discard,
     50% play incl. blocked Flush) + 50 other Joker Boss traps (kills 6/6 cold illegal rows!).
  7. `rung2_retention_boost` (220 rows): restores Rung-2 `all13_varN` (95%+), `contextual` (`planet`,
     `wild_and_stone`, `steel_and_glass`), and `bl_eye`/`bl_mouth`/`bl_wheel`/`bl_final_bell`.
  8. `live_r3_v2_rollouts` (180 rows): fresh `R3V2TRN` live multi-Ante shop+hand turns (explicitly
     retaining post-buy `S: none -> next_round` turns with 2..5 Jokers!).

Strict Quarantine:
  - Zero prompt, zero `_r3_dedup_key`, and zero visible hand multiset overlap with
    `cold_r3_400.jsonl`, `dev_r3_120.jsonl`, `dev_r2_retention_120.jsonl`, `cold_diag_400.jsonl`,
    `dev_diag_120.jsonl`, and all prior `data/mechinterp_blind_gym/*` cold/fresh files!
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.ambition_brain.focused_gyms import _get_base_shop_dict, _make_joker_dict
from src.human_balatro_env import HumanBalatroEnv
from src.ladder.build_rung2_data import (
    ALL_13_KINDS,
    RANKS,
    SUITS,
    _build_custom_game,
    _hand_short_multiset_key,
    _make_base_template,
    _sample_hand_for_13,
)
from src.ladder.build_rung3_data import (
    COMMON_JOKERS,
    STRONG_SHOP_JOKERS,
    WEAK_OR_TRAP_SHOP_JOKERS,
    _attach_jokers_to_hand_game,
    _load_r2_quarantine_multisets,
    _make_r3_record,
    _r3_dedup_key,
    _set_joker_mods,
)
from src.ladder.rung3_joker_oracle import (
    choose_rung3_hand_action_pv,
    choose_rung3_shop_action_pv,
    optimal_joker_order_pv,
)

OUT_PATH = Path("data/ladder/rung3/train_r3_v2_polish_1600.jsonl")
MANIFEST_PATH = Path("data/ladder/rung3/manifest_v2_polish.json")

NON_JOKER_CENTERS: tuple[str, ...] = (
    "c_mercury", "c_venus", "c_earth", "c_mars", "c_jupiter", "c_saturn",
    "c_pluto", "c_sun", "c_empress", "c_magician", "c_chariot", "c_hermit",
)

REALISTIC_EARLY_JOKERS: tuple[str, ...] = (
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
    "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty",
    "j_half", "j_banner", "j_mystic_summit", "j_abstract", "j_blue_joker",
    "j_even_steven", "j_odd_todd", "j_scholar", "j_smiley", "j_scary_face",
    "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
    "j_raised_fist", "j_swashbuckler", "j_drunkard", "j_delayed_grat",
    "j_faceless", "j_popcorn", "j_ice_cream", "j_gros_michel",
    "j_golden", "j_mail", "j_onyx_agate", "j_arrowhead", "j_walkie_talkie",
    "j_green_joker", "j_ride_the_bus", "j_square", "j_runner",
)

WEAK_ANTE12_JOKERS: tuple[str, ...] = (
    "j_popcorn", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
    "j_delayed_grat", "j_drunkard", "j_smiley", "j_raised_fist", "j_faceless",
    "j_golden", "j_mail", "j_jolly", "j_mad", "j_sly", "j_wily", "j_egg", "j_swashbuckler",
)

LIVE_XMULT_JOKERS: tuple[str, ...] = (
    "j_seeing_double", "j_cavendish", "j_card_sharp", "j_blackboard", "j_duo",
    "j_trio", "j_order", "j_tribe", "j_acrobat", "j_hologram", "j_constellation",
    "j_photograph", "j_hanging_chad", "j_blueprint", "j_brainstorm", "j_stuntman",
)


def _make_non_joker_shop_dict(center: str, sort_id: int, cost: int = 3) -> dict[str, Any]:
    return {
        "ability": {
            "bonus": 0, "d_size": 0, "extra": None, "extra_value": 0,
            "forced_selection": None, "h_dollars": 0, "h_mult": 0, "h_size": 0,
            "h_x_mult": 0, "hands_played_at_create": 1, "mult": 0, "p_dollars": 0,
            "perma_bonus": 0, "t_chips": 0, "t_mult": 0, "x_mult": 1,
        },
        "added_to_deck": False,
        "base": None,
        "center": center,
        "costs": {"base_cost": int(cost), "cost": int(cost), "extra_cost": 0, "sell_cost": max(1, int(cost) // 2)},
        "debuff": False,
        "edition": None,
        "facing": "front",
        "front": None,
        "seal": None,
        "sort_id": int(sort_id),
        "stickers": {"eternal": False, "perish_tally": None, "perishable": False, "pinned": False, "rental": False},
    }


def _build_shop_game_v2(
    *,
    owned_specs: list[dict[str, Any]],
    shop_specs: list[dict[str, Any]],
    dollars: int,
    ante: int = 2,
    boss_key: str | None = None,
) -> Game:
    d = _get_base_shop_dict()
    nxt = int(d["sim"]["next_sort_id"])
    d["round_resets"]["ante"] = int(ante)
    d["round_resets"]["blind_ante"] = int(ante)
    d["game"]["dollars"] = int(dollars)
    if boss_key:
        d["round_resets"]["blind_choices"]["Boss"] = boss_key
    owned = []
    for sp in owned_specs:
        j = _make_joker_dict(sp["key"], nxt); nxt += 1
        _set_joker_mods(
            j,
            edition=sp.get("edition"),
            eternal=bool(sp.get("eternal", False)),
            mult_acc=sp.get("mult"),
            xmult_acc=sp.get("x_mult"),
            chips_acc=sp.get("chips"),
        )
        owned.append(j)
    shop_j = []
    for sp in shop_specs:
        if "non_joker" in sp:
            c = _make_non_joker_shop_dict(sp["non_joker"], nxt, cost=int(sp.get("cost", 3))); nxt += 1
            shop_j.append(c)
        else:
            j = _make_joker_dict(sp["key"], nxt); nxt += 1
            _set_joker_mods(j, edition=sp.get("edition"), cost=sp.get("cost"))
            shop_j.append(j)
    d["areas"]["jokers"] = owned
    d["areas"]["shop_jokers"] = shop_j
    d["sim"]["next_sort_id"] = nxt
    return Game(_core.Game.from_snapshot(json.dumps(d)))


def _apply_reorder(g: Game, order: list[int], n_jokers: int) -> None:
    cur = list(range(n_jokers))
    for pos in range(len(order)):
        idx_now = cur.index(order[pos])
        while idx_now > pos:
            g.step(act.SwapJokersLeft(idx=idx_now))
            cur[idx_now - 1], cur[idx_now] = cur[idx_now], cur[idx_now - 1]
            idx_now -= 1


def _load_all_quarantined_sets() -> tuple[set[str], set[tuple[Any, ...]], set[tuple[str, ...]]]:
    banned_prompts: set[str] = set()
    banned_keys: set[tuple[Any, ...]] = set()
    banned_ms = _load_r2_quarantine_multisets()

    for p_str in (
        "data/ladder/rung3/cold_r3_400.jsonl",
        "data/ladder/rung3/dev_r3_120.jsonl",
        "data/ladder/rung3/dev_r2_retention_120.jsonl",
        "data/ladder/rung2/cold_diag_400.jsonl",
        "data/ladder/rung2/dev_diag_120.jsonl",
    ):
        p = Path(p_str)
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("prompt"):
                banned_prompts.add(r["prompt"])
            pv = r.get("pv_eval")
            if pv:
                banned_keys.add(_r3_dedup_key(pv))
                if pv.get("phase") == "selecting_hand":
                    ms = _hand_short_multiset_key(pv)
                    if any(x != "??" for x in ms):
                        banned_ms.add(ms)
    return banned_prompts, banned_keys, banned_ms


def main() -> int:
    t0 = time.perf_counter()
    rng = random.Random(2026121699)
    base_snap, tmpl = _make_base_template()
    quarantine_prompts, quarantine_keys, banned_ms = _load_all_quarantined_sets()
    seen_prompts = set(quarantine_prompts)
    seen_keys = set(quarantine_keys)
    print(
        f"[build_r3_v2] Loaded quarantine: prompts={len(quarantine_prompts)} keys={len(quarantine_keys)} hand_ms={len(banned_ms)}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []

    def _try_add(
        g: Game,
        ep_key: int,
        row_id: str,
        bucket: str,
        subkind: str,
        *,
        want_tool: str | None = None,
        error_feedback: str | None = None,
        allow_reorder: bool = True,
        allow_local_key_dup: bool = False,
    ) -> dict[str, Any] | None:
        pv = g.player_view(ep_key)
        dk = _r3_dedup_key(pv)
        if dk in quarantine_keys:
            return None
        if (not allow_local_key_dup) and (dk in seen_keys):
            return None
        ms = _hand_short_multiset_key(pv) if pv.get("phase") == "selecting_hand" else ()
        has_vis = bool(ms) and any(x != "??" for x in ms)
        if has_vis and ms in banned_ms:
            return None
        rec = _make_r3_record(
            g, ep_key, row_id=row_id, bucket=bucket, subkind=subkind,
            error_feedback=error_feedback, allow_reorder=allow_reorder,
        )
        if rec["prompt"] in seen_prompts:
            return None
        if want_tool is not None and rec["action_name"] != want_tool:
            return None
        seen_keys.add(dk)
        seen_prompts.add(rec["prompt"])
        rows.append(rec)
        return rec

    # ------------------------------------------------------------------
    # 1. `empty_shop_next_round_ctrl` (340 rows) — KILLS `S: none -> reorder_jokers` LOOP!
    # ------------------------------------------------------------------
    # 280 empty-shop (`S: none`) rows heavily weighted to 4 & 5 already-ordered Jokers + 60 non-empty pass
    b1_plan = [
        ("empty_shop_2j", 30, 2, True),
        ("empty_shop_3j", 50, 3, True),
        ("empty_shop_4j", 110, 4, True),
        ("empty_shop_5j", 90, 5, True),
        ("nonempty_pass_3to5j", 60, 0, False),
    ]
    b1_got = 0
    for sk, target_n, fixed_nj, is_empty in b1_plan:
        sub_got = 0
        for k in range(target_n):
            for attempt in range(50):
                nj = fixed_nj if fixed_nj > 0 else rng.choice([3, 4, 4, 5])
                # Build realistic mixed Jokers (+Chips/+Mult/Econ + 0-2 xMult/Copiers), then order optimally!
                n_xm = rng.choice([0, 0, 1, 1, 2]) if nj >= 3 else rng.choice([0, 1])
                n_xm = min(n_xm, nj - 1)
                early_pool = list(REALISTIC_EARLY_JOKERS)
                xm_pool = list(LIVE_XMULT_JOKERS)
                chosen_early = rng.sample(early_pool, nj - n_xm)
                chosen_xm = rng.sample(xm_pool, n_xm) if n_xm > 0 else []
                owned_specs: list[dict[str, Any]] = []
                for jk in chosen_early:
                    ed = rng.choice([None, None, None, None, "foil", "holo"])
                    owned_specs.append({
                        "key": jk,
                        "edition": ed,
                        "mult": float(rng.choice([8, 12, 16, 20])) if jk in ("j_popcorn", "j_green_joker", "j_ride_the_bus") else None,
                    })
                for jk in chosen_xm:
                    ed = rng.choice([None, None, None, "polychrome"]) if jk != "j_blueprint" else None
                    owned_specs.append({
                        "key": jk,
                        "edition": ed,
                        "x_mult": 2.5 if jk in ("j_hologram", "j_constellation") else None,
                    })

                if is_empty:
                    shop_specs: list[dict[str, Any]] = []
                    dollars = rng.randint(0, 45)
                else:
                    mode_ne = rng.choice(["nonjoker_only", "unaffordable_joker", "trap_or_junk"])
                    if mode_ne == "nonjoker_only":
                        shop_specs = [{"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3} for _ in range(rng.choice([1, 2]))]
                        dollars = rng.randint(4, 35)
                    elif mode_ne == "unaffordable_joker":
                        shop_specs = [{"key": rng.choice(LIVE_XMULT_JOKERS), "cost": rng.randint(8, 10)}]
                        if rng.random() < 0.5:
                            shop_specs.append({"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3})
                        rng.shuffle(shop_specs)
                        dollars = rng.randint(0, 5)
                    else:
                        shop_specs = [
                            {"key": rng.choice(["j_8_ball", "j_seance", "j_madness", "j_idol", "j_superposition"]), "cost": rng.randint(5, 7)},
                            {"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3},
                        ]
                        rng.shuffle(shop_specs)
                        dollars = rng.randint(6, 30)

                ante = rng.randint(1, 6)
                g = _build_shop_game_v2(owned_specs=owned_specs, shop_specs=shop_specs, dollars=dollars, ante=ante)
                ep_key = 932100000 + b1_got * 60 + attempt
                # Auto-reorder to optimal order FIRST so the board is guaranteed already optimal!
                pv0 = g.player_view(ep_key)
                opt_ord, _, _ = optimal_joker_order_pv(pv0, min_rel_gain=0.04)
                if opt_ord is not None:
                    _apply_reorder(g, opt_ord, nj)
                if _try_add(g, ep_key + 1, f"r3v2_ctrl_{b1_got:04d}", "empty_shop_next_round_ctrl", sk, want_tool="next_round"):
                    b1_got += 1; sub_got += 1; break
        print(f"  [r3v2][empty_shop_next_round_ctrl/{sk}] {sub_got}/{target_n}", flush=True)

    # ------------------------------------------------------------------
    # 2. `joker_ordering_decoupled` (180 rows: 90 disordered + 90 PAIRED post-reorder controls!)
    # ------------------------------------------------------------------
    b2_got = 0
    ord_subkinds = ["mult_before_xmult", "blueprint_copy", "brainstorm_slot0", "poly_and_baseball"]
    for k in range(90):
        sk = ord_subkinds[k % len(ord_subkinds)]
        in_shop = (k % 3 != 2)  # 60 shop, 30 hand
        for attempt in range(45):
            if sk == "mult_before_xmult":
                xm_k = rng.choice(["j_cavendish", "j_card_sharp", "j_blackboard", "j_duo", "j_trio", "j_tribe", "j_acrobat", "j_seeing_double", "j_hologram"])
                pm_k = rng.choice(["j_jolly", "j_zany", "j_mad", "j_droll", "j_abstract", "j_half", "j_green_joker", "j_ride_the_bus", "j_trousers", "j_swashbuckler"])
                extras = rng.sample(["j_sly", "j_blue_joker", "j_stuntman", "j_joker", "j_smiley", "j_drunkard"], rng.choice([1, 2]))
                js = [
                    {"key": xm_k, "x_mult": 3.0 if xm_k == "j_hologram" else None},
                    {"key": pm_k, "mult": float(rng.randint(10, 24)) if pm_k in ("j_green_joker", "j_ride_the_bus", "j_trousers") else None},
                ] + [{"key": e} for e in extras]
            elif sk == "blueprint_copy":
                tgt = rng.choice(["j_cavendish", "j_photograph", "j_stuntman", "j_blackboard", "j_duo", "j_triboulet", "j_baron", "j_card_sharp"])
                weak = rng.choice(["j_joker", "j_sly", "j_golden", "j_mad", "j_drunkard"])
                js = [{"key": tgt}, {"key": "j_blueprint"}, {"key": weak}]
                if rng.random() < 0.6:
                    js.append({"key": rng.choice(["j_hanging_chad", "j_abstract", "j_jolly", "j_half"])})
            elif sk == "brainstorm_slot0":
                tgt = rng.choice(["j_cavendish", "j_stuntman", "j_photograph", "j_blackboard", "j_triboulet"])
                weak = rng.choice(["j_joker", "j_sly", "j_golden", "j_wily", "j_delayed_grat"])
                js = [{"key": weak}, {"key": "j_brainstorm"}, {"key": tgt}]
                if rng.random() < 0.55:
                    js.append({"key": rng.choice(["j_hanging_chad", "j_abstract", "j_smiley"])})
            else:  # poly_and_baseball
                js = [
                    {"key": rng.choice(["j_joker", "j_golden", "j_sly", "j_drunkard"]), "edition": "polychrome"},
                    {"key": rng.choice(["j_abstract", "j_green_joker", "j_half"]), "mult": 16.0},
                    {"key": rng.choice(["j_jolly", "j_mad", "j_droll"])},
                ]
                if rng.random() < 0.5:
                    js.append({"key": rng.choice(["j_smiley", "j_blue_joker"])})

            ep_key = 932200000 + k * 60 + attempt
            if in_shop:
                # HALF have non-empty shop (NonJoker or unaffordable Joker) to decouple Ord=fix from `S: none`!
                if k % 2 == 0:
                    s_specs = [{"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3}]
                    if rng.random() < 0.5:
                        s_specs.append({"key": rng.choice(WEAK_OR_TRAP_SHOP_JOKERS), "cost": 6})
                        rng.shuffle(s_specs)
                    dollars = rng.randint(4, 25)
                else:
                    s_specs = []
                    dollars = rng.randint(6, 30)
                g = _build_shop_game_v2(owned_specs=js, shop_specs=s_specs, dollars=dollars, ante=rng.randint(2, 6))
                rec1 = _try_add(g, ep_key, f"r3v2_ord_{b2_got:04d}", "joker_ordering_decoupled", f"{sk}_fix", want_tool="reorder_jokers")
                if rec1 is not None:
                    b2_got += 1
                    # NOW STEP THE REORDER AND RECORD THE PAIRED `Ord=ok -> next_round` ROW!
                    _apply_reorder(g, list(rec1["oracle_args"]["order"]), len(js))
                    rec2 = _try_add(g, ep_key + 1, f"r3v2_ord_{b2_got:04d}", "joker_ordering_decoupled", f"{sk}_after_ok", want_tool="next_round", allow_local_key_dup=True)
                    if rec2 is not None:
                        b2_got += 1
                    break
            else:
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Three of a Kind"]), 8)
                g0 = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    ante=rng.randint(2, 5), blind_chips=rng.choice([1200, 2400, 5000]),
                    hands_left=rng.choice([2, 3, 4]), discards_left=rng.choice([0, 1, 2]),
                )
                g = _attach_jokers_to_hand_game(g0, js)
                rec1 = _try_add(g, ep_key, f"r3v2_ord_{b2_got:04d}", "joker_ordering_decoupled", f"{sk}_hand_fix", want_tool="reorder_jokers")
                if rec1 is not None:
                    b2_got += 1
                    _apply_reorder(g, list(rec1["oracle_args"]["order"]), len(js))
                    rec2 = _try_add(g, ep_key + 1, f"r3v2_ord_{b2_got:04d}", "joker_ordering_decoupled", f"{sk}_hand_after_ok", want_tool="play_hand", allow_local_key_dup=True)
                    if rec2 is not None:
                        b2_got += 1
                    break
    print(f"  [r3v2][joker_ordering_decoupled] {b2_got}/180", flush=True)

    # ------------------------------------------------------------------
    # 3. `open_slot_buy_and_swap_contrast` (160 rows)
    # ------------------------------------------------------------------
    b3_got = 0
    # 3a: 100 open-slot (1..4/5) direct buy with [NonJoker + Strong xMult/Scaling] -> kills premature sell!
    sub_3a = 0
    for k in range(100):
        for attempt in range(40):
            n_own = rng.choice([1, 2, 2, 3, 3, 4])
            owned = [{"key": jk} for jk in rng.sample(list(REALISTIC_EARLY_JOKERS), n_own)]
            good = rng.choice(list(LIVE_XMULT_JOKERS) + ["j_half", "j_mad", "j_green_joker", "j_trousers", "j_supernova", "j_fibonacci"])
            cost = rng.randint(5, 10)
            s_specs: list[dict[str, Any]] = [{"key": good, "cost": cost}]
            if k % 3 != 2:
                s_specs.append({"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3})
            else:
                s_specs.append({"key": rng.choice(WEAK_OR_TRAP_SHOP_JOKERS), "cost": rng.randint(4, 6)})
            rng.shuffle(s_specs)
            dollars = rng.randint(cost, cost + 24)
            g = _build_shop_game_v2(owned_specs=owned, shop_specs=s_specs, dollars=dollars, ante=rng.randint(1, 5))
            ep_key = 932300000 + k * 50 + attempt
            if _try_add(g, ep_key, f"r3v2_openbuy_{b3_got:04d}", "open_slot_buy_and_swap_contrast", "open_slot_no_sell", want_tool="buy_card"):
                b3_got += 1; sub_3a += 1; break
    # 3b: 60 full-board 5/5 swap + negative + eternal + Ante 1 Mad($4) vs Family($8) & TheIdol($6) pass
    sub_3b = 0
    modes_3b = ["swap_5of5", "swap_5of5", "negative_5of5", "eternal_5of5", "a1_mad_over_family", "a1_idol_pass"]
    k3b = 0
    while sub_3b < 60 and k3b < 240:
        md = modes_3b[k3b % len(modes_3b)]
        k3b += 1
        for attempt in range(35):
            ep_key = 932350000 + k3b * 40 + attempt
            if md == "swap_5of5":
                strong = rng.sample(["j_cavendish", "j_stuntman", "j_card_sharp", "j_blackboard", "j_trousers", "j_hologram"], 3)
                weak = rng.sample(["j_joker", "j_sly", "j_wily", "j_clever", "j_splash", "j_drunkard"], 2)
                owned = [{"key": jk} for jk in strong + weak]
                rng.shuffle(owned)
                upg = rng.choice(["j_blueprint", "j_brainstorm", "j_cavendish", "j_stuntman", "j_triboulet", "j_photograph", "j_hanging_chad"])
                cost = rng.randint(6, 10)
                dollars = (cost - 1) if (k3b % 2 == 0) else rng.randint(cost + 2, cost + 20)
                s_specs = [{"key": upg, "cost": cost}, {"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3}]
                rng.shuffle(s_specs)
                g = _build_shop_game_v2(owned_specs=owned, shop_specs=s_specs, dollars=dollars, ante=rng.randint(2, 6))
                rec1 = _try_add(g, ep_key, f"r3v2_swap_{b3_got:04d}", "open_slot_buy_and_swap_contrast", "swap_turn1_sell", want_tool="sell_card")
                if rec1 is not None:
                    b3_got += 1; sub_3b += 1
                    if sub_3b < 60:
                        g.step(act.SellCard(area="jokers", card_index=int(rec1["oracle_args"]["index"])))
                        if _try_add(g, ep_key + 1, f"r3v2_swap_{b3_got:04d}", "open_slot_buy_and_swap_contrast", "swap_turn2_buy", want_tool="buy_card"):
                            b3_got += 1; sub_3b += 1
                    break
            elif md == "negative_5of5":
                owned = [{"key": jk} for jk in rng.sample(list(STRONG_SHOP_JOKERS[:15]), 5)]
                neg_j = rng.choice(list(COMMON_JOKERS[:18]) + ["j_cavendish", "j_blueprint"])
                cost = rng.randint(6, 11)
                g = _build_shop_game_v2(owned_specs=owned, shop_specs=[{"key": neg_j, "edition": "negative", "cost": cost}], dollars=rng.randint(cost + 1, cost + 20), ante=rng.randint(2, 6))
                if _try_add(g, ep_key, f"r3v2_neg_{b3_got:04d}", "open_slot_buy_and_swap_contrast", md, want_tool="buy_card"):
                    b3_got += 1; sub_3b += 1; break
            elif md == "eternal_5of5":
                et_s = rng.sample(["j_cavendish", "j_stuntman", "j_card_sharp", "j_blackboard"], 2)
                et_w = rng.sample(["j_joker", "j_sly", "j_wily", "j_clever", "j_splash"], 3)
                all_et = (k3b % 2 == 0)
                owned = [{"key": et_s[0], "eternal": True}, {"key": et_s[1], "eternal": True}, {"key": et_w[0], "eternal": True}, {"key": et_w[1], "eternal": True}, {"key": et_w[2], "eternal": all_et}]
                rng.shuffle(owned)
                g = _build_shop_game_v2(owned_specs=owned, shop_specs=[{"key": rng.choice(["j_blueprint", "j_cavendish"]), "cost": 9}], dollars=rng.randint(12, 26), ante=rng.randint(2, 6))
                if _try_add(g, ep_key, f"r3v2_et_{b3_got:04d}", "open_slot_buy_and_swap_contrast", md, want_tool=("next_round" if all_et else "sell_card")):
                    b3_got += 1; sub_3b += 1; break
            elif md == "a1_mad_over_family":
                owned = [{"key": rng.choice(["j_delayed_grat", "j_golden", "j_joker"])}] if (k3b % 2 == 0) else []
                good_a1 = rng.choice(["j_mad", "j_jolly", "j_zany", "j_droll", "j_half", "j_abstract", "j_popcorn", "j_gros_michel"])
                trap_a1 = rng.choice(["j_family", "j_idol", "j_flower_pot", "j_seance"])
                s_specs = [{"key": good_a1, "cost": rng.randint(4, 5)}, {"key": trap_a1, "cost": rng.randint(6, 8)}]
                rng.shuffle(s_specs)
                g = _build_shop_game_v2(owned_specs=owned, shop_specs=s_specs, dollars=rng.randint(8, 14), ante=1)
                if _try_add(g, ep_key, f"r3v2_a1_{b3_got:04d}", "open_slot_buy_and_swap_contrast", md, want_tool="buy_card"):
                    b3_got += 1; sub_3b += 1; break
            else:  # a1_idol_pass
                owned = [{"key": rng.choice(["j_jolly", "j_popcorn", "j_half"])}] if (k3b % 2 == 0) else []
                s_specs = [{"key": rng.choice(["j_idol", "j_8_ball", "j_seance", "j_superposition"]), "cost": rng.randint(5, 6)}, {"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3}]
                rng.shuffle(s_specs)
                g = _build_shop_game_v2(owned_specs=owned, shop_specs=s_specs, dollars=rng.randint(7, 15), ante=1)
                if _try_add(g, ep_key, f"r3v2_pass_{b3_got:04d}", "open_slot_buy_and_swap_contrast", md, want_tool="next_round"):
                    b3_got += 1; sub_3b += 1; break
    print(f"  [r3v2][open_slot_buy_and_swap_contrast] open={sub_3a}/100 swap_contrast={sub_3b}/60", flush=True)

    # ------------------------------------------------------------------
    # 4. `retry_recovery_v2` (80 rows via REAL `HumanBalatroEnv.step()`)
    # ------------------------------------------------------------------
    b4_plan = [
        ("reorder_identity_bad_args", 30),
        ("reorder_limit_exceeded", 20),
        ("bell_missing_frc_jokers", 15),
        ("general_retry", 15),
    ]
    b4_got = 0
    for rt, cnt in b4_plan:
        sub_got = 0
        for k in range(cnt):
            for attempt in range(40):
                ep_key = 932400000 + b4_got * 50 + attempt
                want_t: str | None = None
                allow_reord = True
                if rt in ("reorder_identity_bad_args", "reorder_limit_exceeded"):
                    nj = rng.choice([3, 4, 4, 5, 5])
                    chosen = rng.sample(list(REALISTIC_EARLY_JOKERS), nj - 1) + [rng.choice(list(LIVE_XMULT_JOKERS[:10]))]
                    owned = [{"key": jk} for jk in chosen]
                    s_specs = [] if (k % 3 != 2) else [{"non_joker": rng.choice(NON_JOKER_CENTERS), "cost": 3}]
                    g = _build_shop_game_v2(owned_specs=owned, shop_specs=s_specs, dollars=rng.randint(2, 35), ante=rng.randint(2, 6))
                    opt_ord, _, _ = optimal_joker_order_pv(g.player_view(ep_key), min_rel_gain=0.04)
                    if opt_ord is not None:
                        _apply_reorder(g, opt_ord, nj)
                    env_r = HumanBalatroEnv(back="b_red", stake=1, endless=True, enable_macros=True, invalid_action_mode="retry_then_forfeit")
                    env_r._bind_existing_game_for_testing(g.clone(), seed=f"R3V2R{b4_got:03d}")
                    if rt == "reorder_identity_bad_args":
                        id_ord = list(range(nj))
                        bad_tc = f'<tool_call>\n{{"name":"reorder_jokers","arguments":{{"order":{id_ord}}}}}\n</tool_call>'
                    else:
                        env_r.consecutive_reorders = env_r.max_consecutive_reorders
                        sw_ord = [1, 0] + list(range(2, nj))
                        bad_tc = f'<tool_call>\n{{"name":"reorder_jokers","arguments":{{"order":{sw_ord}}}}}\n</tool_call>'
                    out_bad = env_r.step(bad_tc)
                    want_t = "next_round"
                    allow_reord = False
                elif rt == "bell_missing_frc_jokers":
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush"]), 8)
                    fi = rng.randint(0, 7)
                    g0 = _build_custom_game(
                        base_snap, tmpl, hand_specs=specs, boss_key="bl_final_bell",
                        ante=rng.randint(3, 6), blind_chips=3000, hands_left=2, discards_left=rng.choice([0, 2]), forced_idx=fi,
                    )
                    g = _attach_jokers_to_hand_game(g0, [{"key": rng.choice(["j_jolly", "j_abstract", "j_half"])}, {"key": "j_cavendish"}])
                    non_fi = [i for i in range(8) if i != fi][:2]
                    bad_tc = f'<tool_call>\n{{"name":"play_hand","arguments":{{"cards":{non_fi}}}}}\n</tool_call>'
                    env_r = HumanBalatroEnv(back="b_red", stake=1, endless=True, enable_macros=True, invalid_action_mode="retry_then_forfeit")
                    env_r._bind_existing_game_for_testing(g.clone(), seed=f"R3V2B{b4_got:03d}")
                    out_bad = env_r.step(bad_tc)
                    allow_reord = False
                else:  # general_retry
                    sub_g = k % 3
                    if sub_g == 0:
                        specs = _sample_hand_for_13(rng, rng.choice(["Pair", "High Card"]), 8)
                        g = _build_custom_game(base_snap, tmpl, hand_specs=specs, boss_key="bl_wheel", blind_chips=1200, hands_left=3, discards_left=2, face_down_idxs={7})
                        bad_tc = '<tool_call>\n{"name":"discard","arguments":{"cards":[0,1,2,3,4,5]}}\n</tool_call>'
                        want_t = "discard"
                    elif sub_g == 1:
                        owned = [{"key": jk} for jk in rng.sample(["j_joker", "j_sly", "j_wily", "j_cavendish", "j_stuntman", "j_card_sharp"], 5)]
                        g = _build_shop_game_v2(owned_specs=owned, shop_specs=[{"key": "j_blueprint", "cost": 10}], dollars=rng.randint(12, 25), ante=3)
                        bad_tc = '<tool_call>\n{"name":"buy_card","arguments":{"index":0}}\n</tool_call>'
                        want_t = "sell_card"
                    else:
                        owned = [{"key": "j_joker", "eternal": True}, {"key": "j_sly", "eternal": True}, {"key": "j_cavendish", "eternal": True}, {"key": "j_stuntman", "eternal": True}, {"key": rng.choice(["j_wily", "j_clever", "j_splash"]), "eternal": False}]
                        rng.shuffle(owned)
                        et_i = next(i for i, o in enumerate(owned) if o["eternal"])
                        g = _build_shop_game_v2(owned_specs=owned, shop_specs=[{"key": "j_blueprint", "cost": 10}], dollars=rng.randint(12, 25), ante=3)
                        bad_tc = f'<tool_call>\n{{"name":"sell_card","arguments":{{"area":"jokers","index":{et_i}}}}}\n</tool_call>'
                        want_t = "sell_card"
                    env_r = HumanBalatroEnv(back="b_red", stake=1, endless=True, enable_macros=True, invalid_action_mode="retry_then_forfeit")
                    env_r._bind_existing_game_for_testing(g.clone(), seed=f"R3V2G{b4_got:03d}")
                    out_bad = env_r.step(bad_tc)

                if out_bad.legal_ok or not out_bad.observation:
                    continue
                err_lines = [ln for ln in out_bad.observation.splitlines() if ln.startswith("ERROR:")]
                if not err_lines:
                    continue
                fb = err_lines[-1]
                if _try_add(g, ep_key, f"r3v2_ret_{b4_got:04d}", "retry_recovery_v2", rt, error_feedback=fb, want_tool=want_t, allow_reorder=allow_reord, allow_local_key_dup=True):
                    b4_got += 1; sub_got += 1; break
        print(f"  [r3v2][retry_recovery_v2/{rt}] {sub_got}/{cnt}", flush=True)

    # ------------------------------------------------------------------
    # 5. `weak_joker_and_hard_play` (320 rows)
    # ------------------------------------------------------------------
    b5_got = 0
    # 5a: 100 weak Ante 1-2 Jokers (`Popcorn(+4/+8M)`, `Greedy`, `DelGrat`, `Drunkard`, `Smiley`, `RaisedFist`) -> accurate `Now=` + discard!
    sub_5a = 0
    for k in range(100):
        for attempt in range(40):
            n_j = rng.choice([1, 2, 2, 3])
            jks = rng.sample(list(WEAK_ANTE12_JOKERS), n_j)
            js = []
            for jk in jks:
                js.append({"key": jk, "mult": float(rng.choice([4, 8, 12])) if jk == "j_popcorn" else None})
            want_t = "discard" if (k % 10 < 7) else "play_hand"
            hk = rng.choice(["High Card", "Pair", "Pair", "Two Pair"]) if want_t == "discard" else rng.choice(["Pair", "Two Pair", "Flush", "Straight", "Full House"])
            specs = _sample_hand_for_13(rng, hk, 8)
            need_c = rng.choice([800, 1200, 1600, 2000]) if want_t == "discard" else rng.choice([450, 600, 800, 1200])
            g0 = _build_custom_game(
                base_snap, tmpl, hand_specs=specs, ante=rng.choice([1, 2, 2, 3]),
                blind_chips=need_c, hands_left=rng.choice([2, 3, 4]),
                discards_left=rng.choice([2, 3, 4]) if want_t == "discard" else rng.choice([0, 1, 2]),
            )
            g = _attach_jokers_to_hand_game(g0, js)
            ep_key = 932500000 + k * 50 + attempt
            if _try_add(g, ep_key, f"r3v2_weak_{b5_got:04d}", "weak_joker_and_hard_play", f"weak_ante12_{want_t}", want_tool=want_t, allow_reorder=False):
                b5_got += 1; sub_5a += 1; break

    # 5b: 160 hard Joker-aware play archetypes (heavy Blackboard, Blueprint, PhotoChad, Bus, CardSharp, BaronMime, Half/Square, Trousers)
    hard_archs = [
        "blackboard", "blackboard", "blueprint_xmult", "blueprint_xmult",
        "photochad", "ride_the_bus", "card_sharp", "baron_mime",
        "half_or_square", "trousers_or_family",
    ]
    sub_5b = 0
    for k in range(160):
        arch = hard_archs[k % len(hard_archs)]
        for attempt in range(35):
            n_cards = rng.choice([7, 8, 8, 9])
            need_chips = rng.choice([800, 1600, 3200, 6000])
            d_left = rng.choice([0, 1, 2, 3])
            h_left = rng.choice([1, 2, 3, 4])
            if arch == "blackboard":
                js = [{"key": "j_blackboard"}, {"key": rng.choice(["j_jolly", "j_abstract", "j_half"])}]
                n_red = rng.choice([1, 2, 3])
                specs = [{"rank": rng.choice(RANKS), "suit": rng.choice(["Hearts", "Diamonds"])} for _ in range(n_red)]
                while len(specs) < n_cards:
                    specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(["Spades", "Clubs"])})
                rng.shuffle(specs)
            elif arch == "blueprint_xmult":
                js = [{"key": rng.choice(["j_abstract", "j_green_joker", "j_half"]), "mult": 14.0}, {"key": "j_blueprint"}, {"key": rng.choice(["j_cavendish", "j_blackboard", "j_duo", "j_stuntman", "j_photograph"])}]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight"]), n_cards)
            elif arch == "photochad":
                js = [{"key": "j_photograph"}, {"key": "j_hanging_chad"}]
                if rng.random() < 0.4:
                    js = [{"key": "j_blueprint"}] + js
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "High Card"]), n_cards)
                specs[0]["rank"] = rng.choice(["King", "Queen", "Jack"])
                specs[1]["rank"] = specs[0]["rank"]
                rng.shuffle(specs)
            elif arch == "ride_the_bus":
                js = [{"key": "j_ride_the_bus", "mult": float(rng.randint(14, 32))}, {"key": "j_sly"}]
                r_lo = rng.choice(["4", "5", "6", "7", "8", "9", "10"])
                specs = [{"rank": "King", "suit": "Spades"}, {"rank": "King", "suit": "Hearts"}, {"rank": r_lo, "suit": "Clubs"}, {"rank": r_lo, "suit": "Diamonds"}]
                while len(specs) < n_cards:
                    specs.append({"rank": rng.choice(RANKS[:9]), "suit": rng.choice(SUITS)})
                rng.shuffle(specs)
                need_chips = rng.choice([2000, 3600])
            elif arch == "card_sharp":
                js = [{"key": "j_card_sharp"}, {"key": "j_abstract"}]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush"]), n_cards)
            elif arch == "baron_mime":
                js = [{"key": "j_baron"}, {"key": "j_mime"}]
                specs = [{"rank": "King", "suit": SUITS[i % 4], "enh": rng.choice(["c_base", "m_steel"])} for i in range(3)]
                specs += _sample_hand_for_13(rng, rng.choice(["Pair", "High Card"]), n_cards - 3)
                rng.shuffle(specs)
                d_left = 0
            elif arch == "half_or_square":
                jk = rng.choice(["j_half", "j_square"])
                js = [{"key": jk, "chips": 56.0 if jk == "j_square" else None}, {"key": "j_cavendish"}]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Three of a Kind", "Flush"]), n_cards)
                d_left = 0
            else:  # trousers_or_family
                js = [{"key": rng.choice(["j_trousers", "j_duo", "j_trio", "j_order", "j_tribe"]), "mult": 18.0}, {"key": rng.choice(["j_sly", "j_blue_joker", "j_stuntman"])}]
                specs = _sample_hand_for_13(rng, rng.choice(["Two Pair", "Three of a Kind", "Straight", "Flush"]), n_cards)
                d_left = rng.choice([0, 0, 2])

            g0 = _build_custom_game(base_snap, tmpl, hand_specs=specs, ante=rng.randint(2, 5), blind_chips=need_chips, hands_left=h_left, discards_left=d_left)
            if arch == "card_sharp":
                d_cs = json.loads(g0._g.snapshot())
                d_cs["hands"][rng.choice(["Pair", "Two Pair"])]["played_this_round"] = 1
                g0 = Game(_core.Game.from_snapshot(json.dumps(d_cs)))
            g = _attach_jokers_to_hand_game(g0, js)
            ep_key = 932550000 + k * 50 + attempt
            if _try_add(g, ep_key, f"r3v2_hard_{b5_got:04d}", "weak_joker_and_hard_play", arch, allow_reorder=False):
                b5_got += 1; sub_5b += 1; break

    # 5c: 60 Straight (6-card chain + decoy Ace!) / Flush / FullHouse pointer drills WITH Jokers & Psychic!
    sub_5c = 0
    for k in range(60):
        for attempt in range(40):
            if k % 2 == 0:
                # Explicitly construct 6-card Straight chain + decoy high card (fixes MECHGYM03 t13 `A,J,10,9,8`!)
                start_i = rng.randint(0, 6)  # 2..8 start -> 6 consecutive ranks
                chain_r = RANKS[start_i : start_i + 6]
                decoy_pool = [r for r in RANKS if r not in chain_r]
                specs = [{"rank": r, "suit": SUITS[(i + rng.randint(0, 2)) % 4]} for i, r in enumerate(chain_r)]
                # Guarantee not a flush
                if len({s["suit"] for s in specs}) == 1:
                    specs[0]["suit"] = "Clubs"
                for _ in range(2):
                    specs.append({"rank": rng.choice(decoy_pool), "suit": rng.choice(SUITS)})
                rng.shuffle(specs)
                bkey = "bl_psychic" if (k % 4 == 0) else None
            else:
                specs = _sample_hand_for_13(rng, rng.choice(["Straight", "Flush", "Full House", "Straight Flush"]), 8)
                bkey = "bl_psychic" if (k % 4 == 1) else None
            js = [{"key": jk} for jk in rng.sample(list(REALISTIC_EARLY_JOKERS), rng.choice([1, 2]))]
            g0 = _build_custom_game(base_snap, tmpl, hand_specs=specs, boss_key=bkey, ante=rng.randint(1, 4), blind_chips=rng.choice([600, 1200, 2000]), hands_left=rng.choice([2, 3, 4]), discards_left=0)
            g = _attach_jokers_to_hand_game(g0, js)
            ep_key = 932590000 + k * 50 + attempt
            if _try_add(g, ep_key, f"r3v2_ptr_{b5_got:04d}", "weak_joker_and_hard_play", "chain_pointer_jokers", want_tool="play_hand", allow_reorder=False):
                b5_got += 1; sub_5c += 1; break
    print(f"  [r3v2][weak_joker_and_hard_play] weak={sub_5a}/100 hard={sub_5b}/160 ptr={sub_5c}/60", flush=True)

    # ------------------------------------------------------------------
    # 6. `bl_final_bell_with_jokers_and_bosses` (120 rows) — KILLS ALL 6/6 COLD ILLEGALS!
    # ------------------------------------------------------------------
    b6_got = 0
    sub_bell = 0
    for k in range(70):
        for attempt in range(45):
            n_cards = rng.choice([7, 8, 8])
            want_t = "discard" if (k % 2 == 0) else "play_hand"
            if want_t == "discard":
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "High Card"]), n_cards)
                forced_idx = rng.randint(0, n_cards - 1)
                d_left = rng.choice([1, 2, 3])
                need_c = rng.choice([2500, 4000, 6000])
            else:
                if k % 4 == 1:
                    # Blocked Flush + off-suit forced card WITH Jokers!
                    s0 = rng.choice(SUITS)
                    other_s = [s for s in SUITS if s != s0]
                    specs = [{"rank": r, "suit": s0} for r in rng.sample(RANKS, 5)] + [{"rank": rng.choice(RANKS), "suit": rng.choice(other_s)} for _ in range(n_cards - 5)]
                    rng.shuffle(specs)
                    forced_idx = rng.choice([i for i, sp in enumerate(specs) if sp["suit"] != s0])
                else:
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Three of a Kind", "Flush"]), n_cards)
                    forced_idx = rng.randint(0, n_cards - 1)
                d_left = 0
                need_c = rng.choice([1500, 3000])
            js = [{"key": rng.choice(["j_jolly", "j_abstract", "j_half", "j_mad"])}, {"key": rng.choice(["j_cavendish", "j_seeing_double", "j_duo"])}]
            g0 = _build_custom_game(base_snap, tmpl, hand_specs=specs, boss_key="bl_final_bell", ante=rng.randint(3, 7), blind_chips=need_c, hands_left=rng.choice([1, 2, 3]), discards_left=d_left, forced_idx=forced_idx)
            g = _attach_jokers_to_hand_game(g0, js)
            ep_key = 932600000 + k * 50 + attempt
            if _try_add(g, ep_key, f"r3v2_bell_{b6_got:04d}", "bl_final_bell_with_jokers_and_bosses", f"bell_jokers_{want_t}", want_tool=want_t, allow_reorder=False):
                b6_got += 1; sub_bell += 1; break

    sub_ob = 0
    ob_modes = ["bl_wheel_with_jokers", "bl_final_leaf", "bl_final_acorn", "bl_final_heart", "bl_plant_with_faces"]
    for k in range(50):
        bm = ob_modes[k % len(ob_modes)]
        for attempt in range(35):
            n_cards = rng.choice([7, 8, 8])
            specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Three of a Kind"]), n_cards)
            fd_idxs: set[int] = set()
            fd_j = False
            deb_j = None
            want_t = None
            if bm == "bl_wheel_with_jokers":
                bkey = "bl_wheel"
                fd_idxs = set(rng.sample(range(n_cards), k=rng.choice([1, 2])))
                js = [{"key": "j_abstract"}, {"key": "j_cavendish"}]
                need_c = 2500
            elif bm == "bl_final_leaf":
                bkey = "bl_final_leaf"
                js = [{"key": "j_cavendish"}, {"key": "j_stuntman"}, {"key": rng.choice(["j_joker", "j_sly", "j_golden"])}]
                rng.shuffle(js)
                for sp in specs: sp["debuff"] = True
                need_c = 100000
                want_t = "sell_card"
            elif bm == "bl_final_acorn":
                bkey = "bl_final_acorn"
                js = [{"key": "j_jolly"}, {"key": "j_cavendish"}, {"key": "j_abstract"}]
                fd_j = True; need_c = 4000
            elif bm == "bl_final_heart":
                bkey = "bl_final_heart"
                js = [{"key": "j_cavendish"}, {"key": "j_stuntman"}, {"key": "j_photograph"}]
                deb_j = rng.randint(0, 2); need_c = 4000
            else:
                bkey = "bl_plant"
                js = [{"key": "j_photograph"}, {"key": "j_hanging_chad"}, {"key": "j_abstract"}]
                specs[0]["rank"] = "King"; specs[1]["rank"] = "Queen"; specs[2]["rank"] = "Jack"
                rng.shuffle(specs); need_c = 2000
            g0 = _build_custom_game(base_snap, tmpl, hand_specs=specs, boss_key=bkey, ante=rng.randint(2, 6), blind_chips=need_c, hands_left=rng.choice([1, 2, 3, 4]), discards_left=rng.choice([0, 1, 2, 3]), face_down_idxs=fd_idxs)
            g = _attach_jokers_to_hand_game(g0, js, face_down_jokers=fd_j, debuff_joker_idx=deb_j)
            ep_key = 932650000 + k * 50 + attempt
            if _try_add(g, ep_key, f"r3v2_jb_{b6_got:04d}", "bl_final_bell_with_jokers_and_bosses", bm, want_tool=want_t, allow_reorder=False):
                b6_got += 1; sub_ob += 1; break
    print(f"  [r3v2][bl_final_bell_with_jokers_and_bosses] bell={sub_bell}/70 other={sub_ob}/50", flush=True)

    # ------------------------------------------------------------------
    # 7. `rung2_retention_boost` (220 rows)
    # ------------------------------------------------------------------
    b7_got = 0
    r2_plan = [
        ("all13_varN", 60),
        ("ctx_planet", 30),
        ("ctx_wild_stone", 30),
        ("ctx_steel_glass", 30),
        ("boss_eye_mouth", 40),
        ("boss_bell_wheel_psychic", 30),
    ]
    for sk, cnt in r2_plan:
        sub_got = 0
        for k in range(cnt):
            for attempt in range(40):
                ep_key = 932700000 + b7_got * 50 + attempt
                if sk == "all13_varN":
                    kind = ALL_13_KINDS[k % len(ALL_13_KINDS)]
                    specs = _sample_hand_for_13(rng, kind, rng.choice([6, 7, 8, 9, 10]))
                    g = _build_custom_game(base_snap, tmpl, hand_specs=specs, blind_chips=rng.choice([300, 600]), hands_left=2, discards_left=0)
                elif sk == "ctx_planet":
                    low_ht = rng.choice(["High Card", "Pair", "Two Pair", "Three of a Kind"])
                    specs = _sample_hand_for_13(rng, rng.choice(["Flush", "Straight", "Full House"]), 8)
                    # Also ensure low_ht is present
                    r_p = rng.choice(RANKS)
                    specs[0]["rank"] = r_p; specs[1]["rank"] = r_p
                    if low_ht == "Three of a Kind":
                        specs[2]["rank"] = r_p
                    elif low_ht == "Two Pair":
                        r_p2 = rng.choice([r for r in RANKS if r != r_p])
                        specs[2]["rank"] = r_p2; specs[3]["rank"] = r_p2
                    rng.shuffle(specs)
                    g = _build_custom_game(base_snap, tmpl, hand_specs=specs, blind_chips=900, hands_left=2, discards_left=0, hand_levels={low_ht: rng.randint(5, 9)})
                elif sk == "ctx_wild_stone":
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Three of a Kind"]), rng.choice([7, 8]))
                    if k % 2 == 0:
                        # Wild card completes Flush
                        s0 = rng.choice(SUITS)
                        for idx_w in range(4):
                            specs[idx_w]["suit"] = s0
                        specs[4]["enh"] = "m_wild"
                    else:
                        # Stone cards pad +50C!
                        specs[0]["enh"] = "m_stone"
                        if rng.random() < 0.6:
                            specs[1]["enh"] = "m_stone"
                    rng.shuffle(specs)
                    g = _build_custom_game(base_snap, tmpl, hand_specs=specs, blind_chips=600, hands_left=2, discards_left=0)
                elif sk == "ctx_steel_glass":
                    n_c = rng.choice([7, 8])
                    if k % 2 == 0:
                        r1, r2 = rng.sample(RANKS, 2); sp_s = rng.sample(SUITS, 4)
                        specs = [{"rank": r1, "suit": sp_s[0]}, {"rank": r1, "suit": sp_s[1]}, {"rank": r2, "suit": sp_s[2], "enh": "m_steel", "seal": rng.choice([None, "Red"])}, {"rank": r2, "suit": sp_s[3], "enh": "m_steel"}]
                        while len(specs) < n_c:
                            specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": rng.choice(["c_base", "m_steel", "m_mult", "m_bonus"])})
                        rng.shuffle(specs)
                    else:
                        specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Three of a Kind"]), n_c)
                        for sp in specs:
                            if rng.random() < 0.5: sp["enh"] = rng.choice(["m_glass", "m_mult", "m_bonus", "c_base"])
                            if rng.random() < 0.4: sp["edition"] = rng.choice(["foil", "holo", "polychrome"])
                    g = _build_custom_game(base_snap, tmpl, hand_specs=specs, blind_chips=rng.choice([300, 600, 900]), hands_left=rng.choice([1, 2, 3]), discards_left=0)
                elif sk == "boss_eye_mouth":
                    if k % 2 == 0:
                        forb = rng.choice(["Pair", "Two Pair", "Flush", "Straight"])
                        specs = _sample_hand_for_13(rng, forb, 8)
                        g = _build_custom_game(base_snap, tmpl, hand_specs=specs, boss_key="bl_eye", blind_chips=600, hands_left=2, discards_left=rng.choice([0, 2]), eye_hands=[forb])
                    else:
                        m_ht = rng.choice(["Pair", "Two Pair", "Flush", "Three of a Kind"])
                        specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight"]), 8)
                        g = _build_custom_game(base_snap, tmpl, hand_specs=specs, boss_key="bl_mouth", blind_chips=600, hands_left=2, discards_left=rng.choice([0, 2]), mouth_hand=m_ht)
                else:  # boss_bell_wheel_psychic
                    bkey = rng.choice(["bl_final_bell", "bl_wheel", "bl_psychic"])
                    specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush"]), 8)
                    g = _build_custom_game(
                        base_snap, tmpl, hand_specs=specs, boss_key=bkey, blind_chips=900,
                        hands_left=2, discards_left=0 if bkey == "bl_psychic" else rng.choice([0, 2]),
                        forced_idx=rng.randint(0, 7) if bkey == "bl_final_bell" else None,
                        face_down_idxs={rng.randint(0, 7)} if bkey == "bl_wheel" else set(),
                    )
                if _try_add(g, ep_key, f"r3v2_r2_{b7_got:04d}", "rung2_retention_boost", sk):
                    b7_got += 1; sub_got += 1; break
        print(f"  [r3v2][rung2_retention_boost/{sk}] {sub_got}/{cnt}", flush=True)

    # ------------------------------------------------------------------
    # 8. `live_r3_v2_rollouts` (180 rows: 100 shop incl. uncapped empty-shop passes + 80 hand!)
    # ------------------------------------------------------------------
    want_shop = 100
    want_hand = 80
    got_shop = got_hand = 0
    shop_cnt = Counter()
    s_idx = 0
    while (got_shop < want_shop or got_hand < want_hand) and s_idx < 120:
        s_idx += 1
        g = Game.new("b_red", 1, f"R3V2TRN{s_idx:04d}")
        ep_key = 932800000 + s_idx * 400
        prev_rs = prev_rh = 0
        for step_i in range(260):
            pv = g.player_view(ep_key + step_i)
            ph = str(pv.get("phase") or "")
            ante = int((pv.get("game") or {}).get("ante", 1) or 1)
            if ph == "game_over" or ante > 5:
                break
            if ph == "round_eval":
                g.step(act.CashOut())
            elif ph == "blind_select":
                g.step(act.SelectBlind())
                prev_rs = prev_rh = 0
            elif ph == "shop":
                legal = g.legal_actions(Legality.VANILLA)
                dec = choose_rung3_shop_action_pv(pv, legal, allow_reorder=(prev_rs < 1))
                if dec.tool_name == "reorder_jokers":
                    prev_rs += 1
                elif dec.tool_name == "next_round":
                    prev_rs = 0
                sc_len = len((pv.get("shop") or {}).get("jokers") or [])
                nj_now = len(pv.get("jokers") or [])
                # Prioritize empty-shop passes with >=2 Jokers & realistic open-slot buys!
                keep_shop = (
                    (sc_len == 0 and nj_now >= 2 and dec.tool_name == "next_round")
                    or (dec.tool_name == "buy_card" and shop_cnt["buy_card"] < 40)
                    or (dec.tool_name == "sell_card" and shop_cnt["sell_card"] < 15)
                    or (dec.tool_name == "reorder_jokers" and shop_cnt["reorder_jokers"] < 10)
                    or (dec.tool_name == "next_round" and nj_now >= 2 and shop_cnt["next_round"] < 45)
                )
                if got_shop < want_shop and keep_shop:
                    rec = _try_add(g, ep_key + step_i, f"r3v2_lshop_{got_shop:04d}", "live_r3_v2_rollouts", f"live_shop_{dec.tool_name}_s{sc_len}", allow_reorder=(prev_rs <= 1))
                    if rec is not None:
                        got_shop += 1
                        shop_cnt[dec.tool_name] += 1
                if dec.tool_name == "buy_card":
                    g.step(act.BuyCard(shop_index=int(dec.arguments["index"])))
                elif dec.tool_name == "sell_card":
                    g.step(act.SellCard(area="jokers", card_index=int(dec.arguments["index"])))
                elif dec.tool_name == "reorder_jokers":
                    _apply_reorder(g, list(dec.arguments["order"]), nj_now)
                else:
                    g.step(act.NextRound())
            elif ph == "selecting_hand":
                legal = g.legal_actions(Legality.VANILLA)
                dec = choose_rung3_hand_action_pv(pv, legal, mc_samples=16, rng_seed=ep_key + step_i, allow_reorder=(prev_rh < 1))
                prev_rh = (prev_rh + 1) if dec.tool_name == "reorder_jokers" else 0
                if got_hand < want_hand and len(pv.get("jokers") or []) >= 1 and rng.random() < 0.30:
                    rec = _try_add(g, ep_key + step_i, f"r3v2_lhand_{got_hand:04d}", "live_r3_v2_rollouts", f"live_hand_{dec.tool_name}", allow_reorder=(prev_rh <= 1))
                    if rec is not None:
                        got_hand += 1
                if dec.tool_name == "play_hand":
                    g.step(act.PlayHand(card_indices=tuple(dec.arguments["cards"])))
                elif dec.tool_name == "discard":
                    g.step(act.Discard(card_indices=tuple(dec.arguments["cards"])))
                elif dec.tool_name == "sell_card":
                    g.step(act.SellCard(area="jokers", card_index=int(dec.arguments["index"])))
                elif dec.tool_name == "reorder_jokers":
                    _apply_reorder(g, list(dec.arguments["order"]), len(pv.get("jokers") or []))
            else:
                break
    print(f"  [r3v2][live_r3_v2_rollouts] shop={got_shop}/{want_shop} ({dict(shop_cnt)}) hand={got_hand}/{want_hand}", flush=True)

    random.Random(2026121699).shuffle(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # Strict post-write quarantine verification!
    tr_p = {r["prompt"] for r in rows}
    tr_ms = {_hand_short_multiset_key(r["pv_eval"]) for r in rows if r["phase"] == "selecting_hand" and any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
    for q_path in ("data/ladder/rung3/cold_r3_400.jsonl", "data/ladder/rung3/dev_r3_120.jsonl", "data/ladder/rung3/dev_r2_retention_120.jsonl", "data/ladder/rung2/cold_diag_400.jsonl"):
        q_rows = [json.loads(l) for l in Path(q_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        qp = {r["prompt"] for r in q_rows}
        qms = {_hand_short_multiset_key(r["pv_eval"]) for r in q_rows if r["pv_eval"].get("phase") == "selecting_hand" and any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
        assert len(tr_p & qp) == 0, f"Prompt overlap with {q_path}!"
        assert len(tr_ms & qms) == 0, f"Hand multiset overlap with {q_path}!"

    # Verify empty-shop balance!
    emp_stats = Counter()
    for r in rows:
        if r["phase"] == "shop":
            sc = (r["pv_eval"].get("shop") or {}).get("jokers") or []
            nj = len(r["pv_eval"].get("jokers") or [])
            if len(sc) == 0:
                emp_stats[(nj, r["action_name"])] += 1

    meta = {
        "n_rows": len(rows),
        "buckets": dict(Counter(r["bucket"] for r in rows)),
        "actions": dict(Counter(r["action_name"] for r in rows)),
        "empty_shop_by_nj_action": {f"{nj}:{a}": c for (nj, a), c in sorted(emp_stats.items())},
        "zero_overlap_verified": True,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    MANIFEST_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_r3_v2] DONE in {meta['elapsed_sec']}s -> {OUT_PATH} ({len(rows)} rows)", flush=True)
    print(f"  actions={meta['actions']}", flush=True)
    print(f"  empty_shop_by_nj_action={meta['empty_shop_by_nj_action']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

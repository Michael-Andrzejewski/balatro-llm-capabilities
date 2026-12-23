"""Build Strictly Quarantined Rung-3 Datasets (`cold_r3_400`, `dev_r3_120`, `train_r3_3200`).

Cumulative Ladder Discipline:
  - Quarantined `cold_r3_400.jsonl` is minted FIRST with dedicated RNG seed & zero overlap
    against `dev_r3_120`, `train_r3_3200`, `data/ladder/rung2/cold_diag_400.jsonl`, and all
    prior `data/mechinterp_blind_gym/*` cold/fresh files.
  - Uses updated canonical `HumanBalatroEnv` (`JOKERS` + `SHOP CARDS` placed directly above
    `HAND` / `HUD` for GDN recency) and verifies EVERY SINGLE target via `parse_tool_call`.
  - Includes ~24% cumulative Rung-2 replay + surgical Audit #3 fixes (`bl_final_bell` discard
    + blocked-Flush play, `bl_wheel`/`bl_mark` `Toss5` cap, `Steel`/`Glass` contextual play,
    and 80 genuine `HumanBalatroEnv` `[RETRY]` error-recovery examples!).
"""

from __future__ import annotations

import copy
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

from src.ambition_brain.focused_gyms import (
    SYNERGY_JOKER_POOL,
    _get_base_shop_dict,
    _make_joker_dict,
)
from src.human_balatro_env import (
    SYSTEM_PROMPT,
    HumanBalatroEnv,
    parse_tool_call,
    render_player_view,
)
from src.ladder.build_rung2_data import (
    ALL_13_KINDS,
    ALL_NON_JOKER_BOSSES,
    RANKS,
    SUITS,
    _build_custom_game,
    _hand_short_multiset_key,
    _load_prior_banned_multisets,
    _make_base_template,
    _sample_hand_for_13,
)
from src.ladder.exact_scoring_oracle import HAND_BASE_TABLE, choose_rung2_action_pv, format_rung2_target
from src.ladder.rung3_joker_oracle import (
    ECON_JOKERS,
    HARD_TRAP_JOKERS,
    choose_rung3_hand_action_pv,
    choose_rung3_shop_action_pv,
    format_rung3_target,
    optimal_joker_order_pv,
    score_play_with_jokers_pv,
    solve_best_play_with_jokers_pv,
)

OUT_DIR = Path("data/ladder/rung3")

COMMON_JOKERS: tuple[str, ...] = (
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
    "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty",
    "j_half", "j_banner", "j_mystic_summit", "j_abstract", "j_blue_joker",
    "j_even_steven", "j_odd_todd", "j_scholar", "j_smiley", "j_scary_face",
    "j_green_joker", "j_ride_the_bus", "j_square", "j_runner", "j_supernova",
    "j_golden", "j_mail", "j_popcorn", "j_ice_cream", "j_gros_michel",
    "j_photograph", "j_hanging_chad", "j_walkie_talkie", "j_raised_fist",
)

STRONG_SHOP_JOKERS: tuple[str, ...] = (
    "j_blueprint", "j_brainstorm", "j_cavendish", "j_card_sharp", "j_blackboard",
    "j_photograph", "j_hanging_chad", "j_sock_and_buskin", "j_baron", "j_mime",
    "j_stuntman", "j_trousers", "j_hologram", "j_constellation", "j_baseball",
    "j_duo", "j_trio", "j_family", "j_order", "j_tribe", "j_acrobat",
    "j_green_joker", "j_ride_the_bus", "j_supernova", "j_fibonacci",
    "j_rocket", "j_golden", "j_cloud_9", "j_mail", "j_to_the_moon",
    "j_triboulet", "j_yorick", "j_burglar", "j_burnt",
)

WEAK_OR_TRAP_SHOP_JOKERS: tuple[str, ...] = (
    "j_8_ball", "j_seance", "j_superposition", "j_madness", "j_ceremonial",
    "j_joker", "j_sly", "j_wily", "j_credit_card", "j_splash", "j_luchador",
)

JOKER_AWARE_PLAY_ARCHETYPES: tuple[str, ...] = (
    "photochad",
    "baron_mime",
    "blackboard",
    "ride_the_bus",
    "green_or_banner",
    "card_sharp",
    "half_or_square",
    "trousers_or_family",
    "blueprint_xmult",
    "suit_or_rank_jokers",
)


SCALING_MULT_JOKERS: frozenset[str] = frozenset({
    "j_green_joker", "j_ride_the_bus", "j_trousers", "j_red_card", "j_flash", "j_ceremonial", "j_popcorn",
})
SCALING_XMULT_JOKERS: frozenset[str] = frozenset({
    "j_hologram", "j_constellation", "j_glass", "j_lucky_cat", "j_campfire", "j_yorick", "j_caino",
    "j_vampire", "j_madness", "j_throwback", "j_ramen",
})
SCALING_CHIP_JOKERS: frozenset[str] = frozenset({
    "j_square", "j_runner", "j_wee", "j_castle", "j_ice_cream",
})


def _set_joker_mods(
    j: dict[str, Any],
    *,
    edition: str | None = None,
    eternal: bool = False,
    cost: int | None = None,
    mult_acc: float | None = None,
    xmult_acc: float | None = None,
    chips_acc: float | None = None,
) -> dict[str, Any]:
    k = str(j.get("center") or "")
    if edition == "foil":
        j["edition"] = {"foil": True, "type": "foil", "chips": 50}
    elif edition == "holo":
        j["edition"] = {"holo": True, "type": "holo", "mult": 10}
    elif edition == "polychrome":
        j["edition"] = {"polychrome": True, "type": "polychrome", "x_mult": 1.5}
    elif edition == "negative":
        j["edition"] = {"negative": True, "type": "negative"}
    else:
        j["edition"] = None
    if eternal:
        j.setdefault("stickers", {})["eternal"] = True
    if cost is not None:
        j["costs"]["cost"] = int(cost)
        j["costs"]["base_cost"] = int(cost)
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


def _load_r2_quarantine_multisets() -> set[tuple[str, ...]]:
    banned = _load_prior_banned_multisets()
    for fname in ("cold_diag_400.jsonl", "dev_diag_120.jsonl"):
        p = Path("data/ladder/rung2") / fname
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            ms = _hand_short_multiset_key(r["pv_eval"])
            if any(x != "??" for x in ms):
                banned.add(ms)
    return banned


def _r3_dedup_key(pv: dict[str, Any]) -> tuple[Any, ...]:
    ph = str(pv.get("phase") or "")
    jks = tuple(
        sorted(
            (str(j.get("key") or ""), str(j.get("edition") or ""), bool((j.get("stickers") or {}).get("eternal")))
            for j in (pv.get("jokers") or [])
        )
    )
    g = pv.get("game") or {}
    if ph == "shop":
        sc = tuple(
            sorted(
                (str(c.get("key") or ""), int(c.get("cost", 0) or 0), str(c.get("edition") or ""))
                for c in ((pv.get("shop") or {}).get("jokers") or [])
            )
        )
        return ("shop", int(g.get("ante", 1)), int(g.get("dollars", 0)), jks, sc)
    b = pv.get("blind") or {}
    cr = pv.get("current_round") or {}
    return (
        "hand",
        _hand_short_multiset_key(pv),
        jks,
        str(b.get("key") or ""),
        int(b.get("chips", 0) or 0) - int(g.get("chips", 0) or 0),
        int(cr.get("hands_left", 0) or 0),
        int(cr.get("discards_left", 0) or 0),
    )


def _make_r3_record(
    g: Game,
    ep_key: int,
    *,
    row_id: str,
    bucket: str,
    subkind: str,
    error_feedback: str | None = None,
    allow_reorder: bool = True,
    mc_samples: int = 24,
) -> dict[str, Any]:
    pv = g.player_view(ep_key)
    legal = g.legal_actions(Legality.VANILLA)
    ph = str(pv.get("phase") or "")
    obs = render_player_view(pv, legal, enable_macros=True, error_feedback=error_feedback)

    if ph == "shop":
        dec = choose_rung3_shop_action_pv(pv, legal, allow_reorder=allow_reorder)
    elif ph == "selecting_hand":
        dec = choose_rung3_hand_action_pv(pv, legal, mc_samples=mc_samples, rng_seed=ep_key, allow_reorder=allow_reorder)
    else:
        raise RuntimeError(f"Unsupported phase for Rung 3 record: {ph}")

    target = format_rung3_target(pv, dec)
    pr = parse_tool_call(target, pv, legal, enable_macros=True)
    if not pr.legal_ok:
        raise RuntimeError(f"Illegal R3 target {row_id} ({ph}): {pr.error_type} {pr.error_msg}\n{target}")

    ginfo = pv.get("game") or {}
    blind = pv.get("blind") or {}
    cr = pv.get("current_round") or {}
    best_play_score = 0
    best_play_cards: list[int] = []
    if ph == "selecting_hand" and (pv.get("hand") or []):
        bp, _, _ = solve_best_play_with_jokers_pv(pv)
        best_play_score = int(bp.score)
        best_play_cards = list(bp.card_indices)

    need = max(0, int(blind.get("chips", 0) or 0) - int(ginfo.get("chips", 0) or 0)) if ph == "selecting_hand" else 0
    forced = [i for i, c in enumerate(pv.get("hand") or []) if c.get("forced")] if ph == "selecting_hand" else []

    return {
        "id": row_id,
        "bucket": bucket,
        "subkind": subkind,
        "phase": ph,
        "system": SYSTEM_PROMPT,
        "prompt": obs,
        "target": target,
        "action_name": dec.tool_name,
        "oracle_args": dec.arguments,
        "oracle_keep": list(dec.hand_decision.keep_indices) if dec.hand_decision is not None else [],
        "oracle_reason": dec.reason,
        "oracle_best_play_score": best_play_score,
        "oracle_best_play_cards": best_play_cards,
        "need": need,
        "forced_indices": forced,
        "boss_key": str(blind.get("key") or ""),
        "pv_eval": {
            "phase": ph,
            "hand": pv.get("hand") or [],
            "jokers": pv.get("jokers") or [],
            "shop": pv.get("shop"),
            "hands": pv.get("hands") or {},
            "blind": blind,
            "blinds": pv.get("blinds") or {},
            "vouchers": pv.get("vouchers") or [],
            "consumables": pv.get("consumables") or [],
            "game": {
                "ante": ginfo.get("ante", 1),
                "chips": ginfo.get("chips", 0),
                "dollars": ginfo.get("dollars", 0),
                "joker_slots": ginfo.get("joker_slots", 5),
                "most_played_hand": ginfo.get("most_played_hand"),
            },
            "current_round": {
                "hands_left": cr.get("hands_left", 0),
                "discards_left": cr.get("discards_left", 0),
            },
        },
    }


def _build_shop_game(
    rng: random.Random,
    *,
    owned_specs: list[dict[str, Any]],
    shop_specs: list[dict[str, Any]],
    dollars: int,
    ante: int = 2,
    boss_key: str | None = None,
) -> Game:
    d = _get_base_shop_dict()
    nxt = int(d["sim"]["next_sort_id"])
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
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
        j = _make_joker_dict(sp["key"], nxt); nxt += 1
        _set_joker_mods(j, edition=sp.get("edition"), cost=sp.get("cost"))
        shop_j.append(j)
    d["areas"]["jokers"] = owned
    d["areas"]["shop_jokers"] = shop_j
    d["sim"]["next_sort_id"] = nxt
    return Game(_core.Game.from_snapshot(json.dumps(d)))


def _attach_jokers_to_hand_game(
    g: Game,
    joker_specs: list[dict[str, Any]],
    *,
    face_down_jokers: bool = False,
    debuff_joker_idx: int | None = None,
) -> Game:
    d = json.loads(g._g.snapshot())
    nxt = int(d["sim"]["next_sort_id"])
    jlist = []
    for idx, sp in enumerate(joker_specs):
        j = _make_joker_dict(sp["key"], nxt); nxt += 1
        _set_joker_mods(
            j,
            edition=sp.get("edition"),
            eternal=bool(sp.get("eternal", False)),
            mult_acc=sp.get("mult"),
            xmult_acc=sp.get("x_mult"),
            chips_acc=sp.get("chips"),
        )
        if face_down_jokers:
            j["facing"] = "back"
        if debuff_joker_idx is not None and idx == debuff_joker_idx:
            j["debuff"] = True
        jlist.append(j)
    d["areas"]["jokers"] = jlist
    d["sim"]["next_sort_id"] = nxt
    return Game(_core.Game.from_snapshot(json.dumps(d)))


def generate_r3_split(
    split_name: str,
    *,
    seed_base: int,
    live_prefix: str,
    counts: dict[str, int],
    seen_keys: set[tuple[Any, ...]],
    seen_prompts: set[str],
    banned_hand_ms: set[tuple[str, ...]],
    base_snap: dict[str, Any],
    tmpl: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rng = random.Random(seed_base)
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
        ban_hand_ms: bool = True,
    ) -> dict[str, Any] | None:
        pv = g.player_view(ep_key)
        dk = _r3_dedup_key(pv)
        if dk in seen_keys:
            return None
        ms = _hand_short_multiset_key(pv) if pv.get("phase") == "selecting_hand" else ()
        has_vis = bool(ms) and any(x != "??" for x in ms)
        if ban_hand_ms and has_vis and ms in banned_hand_ms:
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
        if split_name == "r3cold" and has_vis:
            banned_hand_ms.add(ms)
        rows.append(rec)
        return rec

    # ------------------------------------------------------------------
    # 1. Joker Ordering (`joker_ordering`): shop + selecting_hand
    # ------------------------------------------------------------------
    n_ord = counts.get("joker_ordering", 0)
    ord_subkinds = ["mult_before_xmult", "blueprint_copy", "brainstorm_slot0", "poly_and_baseball", "already_ordered_ctrl"]
    ord_added = 0
    for k in range(n_ord):
        sk = ord_subkinds[k % len(ord_subkinds)]
        for attempt in range(40):
            in_shop = (k % 2 == 0)
            if sk == "mult_before_xmult":
                xm_k = rng.choice(["j_cavendish", "j_card_sharp", "j_blackboard", "j_duo", "j_trio", "j_tribe", "j_acrobat", "j_hologram"])
                pm_k = rng.choice(["j_jolly", "j_zany", "j_mad", "j_droll", "j_abstract", "j_half", "j_green_joker", "j_ride_the_bus", "j_trousers"])
                extra = rng.choice(["j_sly", "j_blue_joker", "j_stuntman", "j_joker"])
                js = [
                    {"key": xm_k, "x_mult": 3.0 if xm_k == "j_hologram" else None},
                    {"key": pm_k, "mult": rng.randint(10, 24) if pm_k in ("j_green_joker", "j_ride_the_bus", "j_trousers") else None},
                    {"key": extra},
                ]
            elif sk == "blueprint_copy":
                tgt = rng.choice(["j_cavendish", "j_photograph", "j_stuntman", "j_blackboard", "j_duo", "j_triboulet", "j_baron"])
                weak = rng.choice(["j_joker", "j_sly", "j_golden", "j_mad"])
                js = [{"key": tgt}, {"key": "j_blueprint"}, {"key": weak}]
                if rng.random() < 0.5:
                    js.append({"key": rng.choice(["j_hanging_chad", "j_abstract", "j_jolly"])})
            elif sk == "brainstorm_slot0":
                tgt = rng.choice(["j_cavendish", "j_stuntman", "j_photograph", "j_blackboard", "j_triboulet"])
                weak = rng.choice(["j_joker", "j_sly", "j_golden", "j_wily"])
                js = [{"key": weak}, {"key": "j_brainstorm"}, {"key": tgt}]
                if rng.random() < 0.45:
                    js.append({"key": "j_hanging_chad"})
            elif sk == "poly_and_baseball":
                js = [
                    {"key": rng.choice(["j_joker", "j_golden", "j_sly"]), "edition": "polychrome"},
                    {"key": rng.choice(["j_abstract", "j_green_joker", "j_half"]), "mult": 16.0},
                    {"key": rng.choice(["j_jolly", "j_mad", "j_droll"])},
                ]
            else:  # already_ordered_ctrl
                js = [
                    {"key": rng.choice(["j_jolly", "j_abstract", "j_green_joker"]), "mult": 12.0},
                    {"key": "j_blueprint"},
                    {"key": "j_cavendish"},
                ]

            ep_key = seed_base * 100000 + 10000 + k * 50 + attempt
            if in_shop:
                g = _build_shop_game(rng, owned_specs=js, shop_specs=[], dollars=rng.randint(8, 30), ante=rng.randint(2, 6))
                want_t = "next_round" if sk == "already_ordered_ctrl" else "reorder_jokers"
            else:
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Three of a Kind"]), 8)
                g0 = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs,
                    ante=rng.randint(2, 5), blind_chips=rng.choice([1200, 2400, 5000]),
                    hands_left=rng.choice([2, 3, 4]), discards_left=rng.choice([0, 1, 2]),
                )
                g = _attach_jokers_to_hand_game(g0, js)
                want_t = "play_hand" if sk == "already_ordered_ctrl" else "reorder_jokers"

            if _try_add(g, ep_key, f"{split_name}_ord_{ord_added:04d}", "joker_ordering", sk, want_tool=want_t):
                ord_added += 1
                break
    print(f"  [{split_name}][joker_ordering] {ord_added}/{n_ord}", flush=True)

    # ------------------------------------------------------------------
    # 2. Shop Joker Buying & 2-Turn Swapping (`joker_shop_buy_swap`)
    # ------------------------------------------------------------------
    n_shop = counts.get("joker_shop_buy_swap", 0)
    shop_added = 0
    shop_modes = ["open_buy", "swap_2turn", "swap_2turn", "negative_free", "eternal_lock", "interest_or_junk_pass"]
    k_loop = 0
    while shop_added < n_shop and k_loop < n_shop * 4:
        sk = shop_modes[k_loop % len(shop_modes)]
        k_loop += 1
        for attempt in range(35):
            ante = rng.randint(1, 6)
            ep_key = seed_base * 100000 + 20000 + k_loop * 40 + attempt
            if sk == "open_buy":
                n_own = rng.randint(0, 4)
                owned = [{"key": rng.choice(COMMON_JOKERS)} for _ in range(n_own)]
                good = rng.choice(STRONG_SHOP_JOKERS)
                other = rng.choice(WEAK_OR_TRAP_SHOP_JOKERS)
                s_cards = [{"key": good, "cost": rng.randint(5, 10)}, {"key": other, "cost": rng.randint(3, 6)}]
                rng.shuffle(s_cards)
                g = _build_shop_game(rng, owned_specs=owned, shop_specs=s_cards, dollars=rng.randint(10, 35), ante=ante)
                if _try_add(g, ep_key, f"{split_name}_shop_{shop_added:04d}", "joker_shop_buy_swap", sk, want_tool="buy_card"):
                    shop_added += 1
                    break
            elif sk == "swap_2turn":
                # Full 5/5 board with 1-2 weak commons + strong upgrade in shop; test tight `$ + sell >= cost`!
                strong_own = rng.sample(["j_cavendish", "j_stuntman", "j_card_sharp", "j_blackboard", "j_trousers", "j_hologram"], 3)
                weak_own = rng.sample(["j_joker", "j_sly", "j_wily", "j_clever", "j_splash"], 2)
                owned = [{"key": jk} for jk in strong_own + weak_own]
                rng.shuffle(owned)
                upg = rng.choice(["j_blueprint", "j_brainstorm", "j_cavendish", "j_stuntman", "j_triboulet", "j_photograph", "j_hanging_chad", "j_blackboard"])
                cost = rng.randint(6, 10)
                # 50% tight budget where selling is REQUIRED both for slot AND cash (`dollars == cost - 1`)!
                dollars = (cost - 1) if (k_loop % 2 == 0) else rng.randint(cost + 2, cost + 25)
                s_cards = [{"key": upg, "cost": cost}, {"key": rng.choice(WEAK_OR_TRAP_SHOP_JOKERS), "cost": 4}]
                rng.shuffle(s_cards)
                g = _build_shop_game(rng, owned_specs=owned, shop_specs=s_cards, dollars=dollars, ante=max(2, ante))
                rec1 = _try_add(g, ep_key, f"{split_name}_shop_{shop_added:04d}", "joker_shop_buy_swap", "swap_turn1_sell", want_tool="sell_card")
                if rec1 is not None:
                    shop_added += 1
                    # Also step into Turn 2 (now 4/5 slots, cash += sell_cost!) and record the paired `buy_card`!
                    if split_name != "r3cold" and shop_added < n_shop:
                        sell_i = int(rec1["oracle_args"]["index"])
                        g.step(act.SellCard(area="jokers", card_index=sell_i))
                        if _try_add(g, ep_key + 1, f"{split_name}_shop_{shop_added:04d}", "joker_shop_buy_swap", "swap_turn2_buy", want_tool="buy_card"):
                            shop_added += 1
                    break
            elif sk == "negative_free":
                # 5/5 full board + Negative shop Joker -> MUST buy directly (NO sell needed!)
                owned = [{"key": jk} for jk in rng.sample(list(STRONG_SHOP_JOKERS[:15]), 5)]
                neg_j = rng.choice(list(COMMON_JOKERS[:18]) + ["j_cavendish", "j_blueprint"])
                cost = rng.randint(6, 11)
                g = _build_shop_game(
                    rng, owned_specs=owned,
                    shop_specs=[{"key": neg_j, "edition": "negative", "cost": cost}],
                    dollars=rng.randint(cost + 1, cost + 20), ante=max(2, ante),
                )
                if _try_add(g, ep_key, f"{split_name}_shop_{shop_added:04d}", "joker_shop_buy_swap", sk, want_tool="buy_card"):
                    shop_added += 1
                    break
            elif sk == "eternal_lock":
                # 5/5 full board where 4-5 Jokers are Eternal (unsellable!) -> randomized pool + cash so 0 shop_sig collisions!
                et_strong = rng.sample(["j_cavendish", "j_stuntman", "j_card_sharp", "j_blackboard", "j_trousers", "j_hologram"], 2)
                et_weak = rng.sample(["j_joker", "j_sly", "j_wily", "j_clever", "j_devious", "j_splash"], 3)
                all_eternal = (k_loop % 2 == 0)
                owned = [
                    {"key": et_strong[0], "eternal": True},
                    {"key": et_strong[1], "eternal": True},
                    {"key": et_weak[0], "eternal": True},
                    {"key": et_weak[1], "eternal": True},
                    {"key": et_weak[2], "eternal": all_eternal},
                ]
                rng.shuffle(owned)
                upg_k = rng.choice(["j_blueprint", "j_brainstorm", "j_triboulet", "j_cavendish"])
                upg_c = rng.randint(8, 11)
                g = _build_shop_game(
                    rng, owned_specs=owned,
                    shop_specs=[{"key": upg_k, "cost": upg_c}],
                    dollars=rng.randint(upg_c + 2, upg_c + 20), ante=max(2, ante),
                )
                want_t = "next_round" if all_eternal else "sell_card"
                if _try_add(g, ep_key, f"{split_name}_shop_{shop_added:04d}", "joker_shop_buy_swap", sk, want_tool=want_t):
                    shop_added += 1
                    break
            else:  # interest_or_junk_pass
                owned = [{"key": jk} for jk in rng.sample(["j_cavendish", "j_stuntman", "j_card_sharp", "j_trousers", "j_abstract"], rng.randint(2, 4))]
                s_cards = [{"key": rng.choice(WEAK_OR_TRAP_SHOP_JOKERS), "cost": rng.randint(4, 7)} for _ in range(2)]
                g = _build_shop_game(rng, owned_specs=owned, shop_specs=s_cards, dollars=rng.choice([25, 26, 27, 15, 20]), ante=ante)
                if _try_add(g, ep_key, f"{split_name}_shop_{shop_added:04d}", "joker_shop_buy_swap", sk, want_tool="next_round"):
                    shop_added += 1
                    break
    print(f"  [{split_name}][joker_shop_buy_swap] {shop_added}/{n_shop}", flush=True)

    # ------------------------------------------------------------------
    # 3. Joker-Aware Blind Play (`joker_aware_play`)
    # ------------------------------------------------------------------
    n_jp = counts.get("joker_aware_play", 0)
    jp_added = 0
    for k in range(n_jp):
        arch = JOKER_AWARE_PLAY_ARCHETYPES[k % len(JOKER_AWARE_PLAY_ARCHETYPES)]
        for attempt in range(35):
            n_cards = rng.choice([7, 8, 8, 9])
            hand_levels: dict[str, int] = {}
            need_chips = rng.choice([600, 1200, 2400, 5000])
            d_left = rng.choice([0, 1, 2, 3])
            h_left = rng.choice([1, 2, 3, 4])
            js: list[dict[str, Any]] = []
            if arch == "photochad":
                js = [{"key": "j_photograph"}, {"key": "j_hanging_chad"}]
                if rng.random() < 0.4:
                    js = [{"key": "j_blueprint"}] + js
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "High Card"]), n_cards)
                specs[0]["rank"] = rng.choice(["King", "Queen", "Jack"])
                specs[1]["rank"] = specs[0]["rank"]
                rng.shuffle(specs)
            elif arch == "baron_mime":
                js = [{"key": "j_baron"}, {"key": "j_mime"}]
                specs = [{"rank": "King", "suit": SUITS[i % 4], "enh": rng.choice(["c_base", "m_steel"])} for i in range(3)]
                specs += _sample_hand_for_13(rng, rng.choice(["Pair", "High Card"]), n_cards - 3)
                rng.shuffle(specs)
                d_left = 0
            elif arch == "blackboard":
                js = [{"key": "j_blackboard"}, {"key": rng.choice(["j_jolly", "j_abstract"])}]
                # Mix of 5-6 Spades/Clubs and 2-3 Hearts/Diamonds so clearing red triggers x3!
                n_red = rng.choice([1, 2, 3])
                specs = [{"rank": rng.choice(RANKS), "suit": rng.choice(["Hearts", "Diamonds"])} for _ in range(n_red)]
                while len(specs) < n_cards:
                    specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(["Spades", "Clubs"])})
                rng.shuffle(specs)
            elif arch == "ride_the_bus":
                js = [{"key": "j_ride_the_bus", "mult": float(rng.randint(12, 30))}, {"key": "j_sly"}]
                # Both a face pair and a non-face pair -> avoid resetting Bus unless lethal!
                r_lo = rng.choice(["4", "5", "6", "7", "8", "9", "10"])
                specs = [
                    {"rank": "King", "suit": "Spades"}, {"rank": "King", "suit": "Hearts"},
                    {"rank": r_lo, "suit": "Clubs"}, {"rank": r_lo, "suit": "Diamonds"},
                ]
                while len(specs) < n_cards:
                    specs.append({"rank": rng.choice(RANKS[:9]), "suit": rng.choice(SUITS)})
                rng.shuffle(specs)
                need_chips = rng.choice([1800, 3200])
            elif arch == "green_or_banner":
                js = [
                    {"key": rng.choice(["j_green_joker", "j_banner"]), "mult": 18.0},
                    {"key": rng.choice(["j_cavendish", "j_card_sharp", "j_duo"])},
                ]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush"]), n_cards)
            elif arch == "card_sharp":
                js = [{"key": "j_card_sharp"}, {"key": "j_abstract"}]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush"]), n_cards)
            elif arch == "half_or_square":
                jk = rng.choice(["j_half", "j_square"])
                js = [{"key": jk, "chips": 48.0 if jk == "j_square" else None}, {"key": "j_cavendish"}]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Three of a Kind", "Flush"]), n_cards)
                d_left = 0
            elif arch == "trousers_or_family":
                js = [
                    {"key": rng.choice(["j_trousers", "j_duo", "j_trio", "j_order", "j_tribe"]), "mult": 16.0},
                    {"key": rng.choice(["j_sly", "j_blue_joker", "j_stuntman"])},
                ]
                specs = _sample_hand_for_13(rng, rng.choice(["Two Pair", "Three of a Kind", "Straight", "Flush"]), n_cards)
                d_left = rng.choice([0, 0, 2])
            elif arch == "blueprint_xmult":
                js = [
                    {"key": rng.choice(["j_abstract", "j_green_joker"]), "mult": 14.0},
                    {"key": "j_blueprint"},
                    {"key": rng.choice(["j_cavendish", "j_blackboard", "j_duo", "j_stuntman"])},
                ]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight"]), n_cards)
            else:  # suit_or_rank_jokers
                js = [
                    {"key": rng.choice(["j_fibonacci", "j_even_steven", "j_odd_todd", "j_scholar", "j_arrowhead", "j_onyx_agate"])},
                    {"key": rng.choice(["j_jolly", "j_droll", "j_cavendish"])},
                ]
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight", "Three of a Kind"]), n_cards)

            g0 = _build_custom_game(
                base_snap, tmpl, hand_specs=specs,
                ante=rng.randint(2, 5), blind_chips=need_chips,
                hands_left=h_left, discards_left=d_left, hand_levels=hand_levels,
            )
            if arch == "card_sharp":
                d_cs = json.loads(g0._g.snapshot())
                d_cs["hands"][rng.choice(["Pair", "Two Pair"])]["played_this_round"] = 1
                g0 = Game(_core.Game.from_snapshot(json.dumps(d_cs)))
            g = _attach_jokers_to_hand_game(g0, js)
            ep_key = seed_base * 100000 + 30000 + k * 50 + attempt
            if _try_add(g, ep_key, f"{split_name}_jplay_{jp_added:04d}", "joker_aware_play", arch, allow_reorder=False):
                jp_added += 1
                break
    print(f"  [{split_name}][joker_aware_play] {jp_added}/{n_jp}", flush=True)

    # ------------------------------------------------------------------
    # 4. Joker Trap & Boss Interaction (`joker_boss_traps`)
    # ------------------------------------------------------------------
    n_jb = counts.get("joker_boss_traps", 0)
    jb_modes = [
        "bl_final_leaf",
        "bl_final_acorn",
        "bl_final_heart",
        "bl_plant_with_faces",
        "suit_boss_with_jokers",
        "bl_final_bell_with_jokers",
        "bl_psychic_with_jokers",
        "bl_wheel_with_jokers",
    ]
    jb_added = 0
    for k in range(n_jb):
        bm = jb_modes[k % len(jb_modes)]
        for attempt in range(35):
            n_cards = rng.choice([7, 8, 8])
            specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Three of a Kind"]), n_cards)
            forced_idx = None
            fd_idxs: set[int] = set()
            fd_jokers = False
            deb_j_idx = None
            want_t: str | None = None
            if bm == "bl_final_leaf":
                bkey = "bl_final_leaf"
                js = [
                    {"key": "j_cavendish"},
                    {"key": "j_stuntman"},
                    {"key": rng.choice(["j_joker", "j_sly", "j_golden"])},
                ]
                rng.shuffle(js)
                # Debuff all cards to simulate active Verdant Leaf before selling 1 Joker!
                for sp in specs:
                    sp["debuff"] = True
                need_chips = 100000
                want_t = "sell_card"
            elif bm == "bl_final_acorn":
                bkey = "bl_final_acorn"
                js = [{"key": "j_jolly"}, {"key": "j_cavendish"}, {"key": "j_abstract"}]
                fd_jokers = True
                need_chips = 4000
            elif bm == "bl_final_heart":
                bkey = "bl_final_heart"
                js = [{"key": "j_cavendish"}, {"key": "j_stuntman"}, {"key": "j_photograph"}]
                deb_j_idx = rng.randint(0, 2)
                need_chips = 4000
            elif bm == "bl_plant_with_faces":
                bkey = "bl_plant"
                js = [{"key": "j_photograph"}, {"key": "j_hanging_chad"}, {"key": "j_abstract"}]
                specs[0]["rank"] = "King"; specs[1]["rank"] = "Queen"; specs[2]["rank"] = "Jack"
                rng.shuffle(specs)
                need_chips = 2000
            elif bm == "suit_boss_with_jokers":
                bkey = rng.choice(["bl_head", "bl_goad", "bl_window", "bl_club"])
                js = [{"key": rng.choice(["j_arrowhead", "j_onyx_agate", "j_droll", "j_cavendish"])}, {"key": "j_abstract"}]
                need_chips = 2000
            elif bm == "bl_final_bell_with_jokers":
                bkey = "bl_final_bell"
                forced_idx = rng.randint(0, n_cards - 1)
                js = [{"key": rng.choice(["j_jolly", "j_abstract"])}, {"key": "j_cavendish"}]
                need_chips = 3000
            elif bm == "bl_psychic_with_jokers":
                bkey = "bl_psychic"
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Three of a Kind"]), n_cards)
                js = [{"key": "j_jolly"}, {"key": "j_cavendish"}]
                need_chips = 2000
            else:  # bl_wheel_with_jokers
                bkey = "bl_wheel"
                fd_idxs = set(rng.sample(range(n_cards), k=rng.choice([1, 2])))
                js = [{"key": "j_abstract"}, {"key": "j_cavendish"}]
                need_chips = 2000

            g0 = _build_custom_game(
                base_snap, tmpl, hand_specs=specs,
                boss_key=bkey, ante=rng.randint(2, 6), blind_chips=need_chips,
                hands_left=rng.choice([1, 2, 3, 4]),
                discards_left=0 if bm == "bl_psychic_with_jokers" else rng.choice([0, 1, 2, 3]),
                forced_idx=forced_idx, face_down_idxs=fd_idxs,
            )
            g = _attach_jokers_to_hand_game(g0, js, face_down_jokers=fd_jokers, debuff_joker_idx=deb_j_idx)
            ep_key = seed_base * 100000 + 40000 + k * 50 + attempt
            if _try_add(g, ep_key, f"{split_name}_jb_{jb_added:04d}", "joker_boss_traps", bm, want_tool=want_t, allow_reorder=False):
                jb_added += 1
                break
    print(f"  [{split_name}][joker_boss_traps] {jb_added}/{n_jb}", flush=True)

    # ------------------------------------------------------------------
    # 5. Live Multi-Ante Rung-3 Rollouts (`live_r3_rollouts`, train only!)
    # ------------------------------------------------------------------
    n_live = counts.get("live_r3_rollouts", 0)
    if n_live > 0:
        want_shop = n_live // 2
        want_hand = n_live - want_shop
        got_shop = got_hand = 0
        shop_act_caps = {
            "buy_card": int(want_shop * 0.42),
            "sell_card": int(want_shop * 0.14),
            "reorder_jokers": int(want_shop * 0.14),
            "next_round": want_shop,
        }
        shop_act_cnt = Counter()
        s_idx = 0
        while got_shop < want_shop or got_hand < want_hand:
            s_idx += 1
            g = Game.new("b_red", 1, f"{live_prefix}{s_idx:04d}")
            ep_key = seed_base * 10000 + s_idx * 300
            prev_rs = 0
            prev_rh = 0
            for step_i in range(260):
                pv = g.player_view(ep_key + step_i)
                ph = str(pv.get("phase") or "")
                ante = int((pv.get("game") or {}).get("ante", 1) or 1)
                if ph == "game_over" or ante > 6:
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
                    if got_shop < want_shop and shop_act_cnt[dec.tool_name] < shop_act_caps.get(dec.tool_name, want_shop):
                        # Cap next_round so shop slice isn't 75% pass
                        if dec.tool_name != "next_round" or shop_act_cnt["next_round"] < int(want_shop * 0.36):
                            rec = _try_add(
                                g, ep_key + step_i,
                                f"{split_name}_liveshop_{got_shop:04d}",
                                "live_r3_rollouts", f"shop_{dec.tool_name}",
                                allow_reorder=(prev_rs <= 1),
                            )
                            if rec is not None:
                                got_shop += 1
                                shop_act_cnt[dec.tool_name] += 1
                    # Execute primitive action
                    if dec.tool_name == "buy_card":
                        g.step(act.BuyCard(shop_index=int(dec.arguments["index"])))
                    elif dec.tool_name == "sell_card":
                        g.step(act.SellCard(area="jokers", card_index=int(dec.arguments["index"])))
                    elif dec.tool_name == "reorder_jokers":
                        # Apply via swaps
                        cur = list(range(len(pv.get("jokers") or [])))
                        tgt = list(dec.arguments["order"])
                        for pos in range(len(tgt)):
                            idx_now = cur.index(tgt[pos])
                            while idx_now > pos:
                                g.step(act.SwapJokersLeft(idx=idx_now))
                                cur[idx_now - 1], cur[idx_now] = cur[idx_now], cur[idx_now - 1]
                                idx_now -= 1
                    else:
                        g.step(act.NextRound())
                elif ph == "selecting_hand":
                    legal = g.legal_actions(Legality.VANILLA)
                    dec = choose_rung3_hand_action_pv(pv, legal, mc_samples=20, rng_seed=ep_key + step_i, allow_reorder=(prev_rh < 1))
                    prev_rh = (prev_rh + 1) if dec.tool_name == "reorder_jokers" else 0
                    if got_hand < want_hand and len(pv.get("jokers") or []) >= 1 and rng.random() < 0.35:
                        rec = _try_add(
                            g, ep_key + step_i,
                            f"{split_name}_livehand_{got_hand:04d}",
                            "live_r3_rollouts", f"hand_{dec.tool_name}",
                            allow_reorder=(prev_rh <= 1),
                        )
                        if rec is not None:
                            got_hand += 1
                    if dec.tool_name == "play_hand":
                        g.step(act.PlayHand(card_indices=tuple(dec.arguments["cards"])))
                    elif dec.tool_name == "discard":
                        g.step(act.Discard(card_indices=tuple(dec.arguments["cards"])))
                    elif dec.tool_name == "sell_card":
                        g.step(act.SellCard(area="jokers", card_index=int(dec.arguments["index"])))
                    elif dec.tool_name == "reorder_jokers":
                        cur = list(range(len(pv.get("jokers") or [])))
                        tgt = list(dec.arguments["order"])
                        for pos in range(len(tgt)):
                            idx_now = cur.index(tgt[pos])
                            while idx_now > pos:
                                g.step(act.SwapJokersLeft(idx=idx_now))
                                cur[idx_now - 1], cur[idx_now] = cur[idx_now], cur[idx_now - 1]
                                idx_now -= 1
                else:
                    break
            if got_shop >= want_shop and got_hand >= want_hand:
                break
        print(f"  [{split_name}][live_r3_rollouts] shop={got_shop} ({dict(shop_act_cnt)}) hand={got_hand}", flush=True)

    # ------------------------------------------------------------------
    # 6. Cumulative Rung-2 Replay + Audit #3 Surgical Fixes (`rung2_replay_and_fixes`)
    # ------------------------------------------------------------------
    n_r2 = counts.get("rung2_replay_and_fixes", 0)
    if n_r2 > 0:
        r2_plan: list[tuple[str, int]] = [
            ("bell_discard_and_blocked_flush", 90),
            ("wheel_mark_toss5_cap", 80),
            ("steel_and_glass_ctx", 160),
            ("psychic_5card_pad", 60),
            ("all13_and_general_r2", n_r2 - 390),
        ]
        r2_added = 0
        for sk, cnt in r2_plan:
            sub_got = 0
            for k in range(max(0, cnt)):
                for attempt in range(40):
                    ep_key = seed_base * 100000 + 60000 + r2_added * 50 + attempt
                    if sk == "bell_discard_and_blocked_flush":
                        n_cards = rng.choice([7, 8, 8])
                        want_t = "discard" if (k % 2 == 0) else "play_hand"
                        if want_t == "discard":
                            # Force a discard where FRC is inside a tempting Pair/High card so model learns FRC MUST be in Toss!
                            specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair"]), n_cards)
                            forced_idx = rng.randint(0, n_cards - 1)
                            g = _build_custom_game(
                                base_snap, tmpl, hand_specs=specs, boss_key="bl_final_bell",
                                blind_chips=rng.choice([900, 1200, 1600]),
                                hands_left=rng.choice([1, 2, 3]), discards_left=rng.choice([1, 2, 3]),
                                forced_idx=forced_idx,
                            )
                        else:
                            # Blocked Flush trap: 5-card Flush in suit s0 PLUS off-suit forced card!
                            s0 = rng.choice(SUITS)
                            other_s = [s for s in SUITS if s != s0]
                            f5 = rng.sample(RANKS, 5)
                            specs = [{"rank": r, "suit": s0} for r in f5] + [{"rank": rng.choice(RANKS), "suit": rng.choice(other_s)} for _ in range(n_cards - 5)]
                            rng.shuffle(specs)
                            off_idxs = [i for i, sp in enumerate(specs) if sp["suit"] != s0]
                            forced_idx = rng.choice(off_idxs)
                            g = _build_custom_game(
                                base_snap, tmpl, hand_specs=specs, boss_key="bl_final_bell",
                                blind_chips=rng.choice([600, 1200]), hands_left=rng.choice([1, 2, 3]), discards_left=0,
                                forced_idx=forced_idx,
                            )
                        if _try_add(g, ep_key, f"{split_name}_r2fix_{r2_added:04d}", "rung2_replay_and_fixes", sk, want_tool=want_t):
                            r2_added += 1; sub_got += 1; break
                    elif sk == "wheel_mark_toss5_cap":
                        # 8-9 card hand with Pair + face-down cards -> forces `Keep` of length >= N-5 and `Toss5=[...]`!
                        bkey = rng.choice(["bl_wheel", "bl_mark", None])
                        n_cards = 9 if bkey is None else 8
                        specs = _sample_hand_for_13(rng, rng.choice(["Pair", "High Card"]), n_cards)
                        if bkey == "bl_mark":
                            # Ensure >=3 face cards so bl_mark actually deals face-down cards!
                            for fi in range(3):
                                specs[fi]["rank"] = rng.choice(["Jack", "Queen", "King"])
                            rng.shuffle(specs)
                        fd = set(rng.sample(range(n_cards), k=rng.choice([1, 2]))) if bkey == "bl_wheel" else set()
                        g = _build_custom_game(
                            base_snap, tmpl, hand_specs=specs, boss_key=bkey,
                            blind_chips=rng.choice([600, 1200, 1600]),
                            hands_left=rng.choice([2, 3, 4]), discards_left=rng.choice([1, 2, 3]),
                            face_down_idxs=fd,
                        )
                        if _try_add(g, ep_key, f"{split_name}_r2fix_{r2_added:04d}", "rung2_replay_and_fixes", sk, want_tool="discard"):
                            r2_added += 1; sub_got += 1; break
                    elif sk == "steel_and_glass_ctx":
                        n_cards = rng.choice([7, 8, 8, 9])
                        if k % 2 == 0:
                            r1, r2 = rng.sample(RANKS, 2); sp_s = rng.sample(SUITS, 4)
                            specs = [
                                {"rank": r1, "suit": sp_s[0]}, {"rank": r1, "suit": sp_s[1]},
                                {"rank": r2, "suit": sp_s[2], "enh": "m_steel", "seal": rng.choice([None, "Red"])},
                                {"rank": r2, "suit": sp_s[3], "enh": "m_steel"},
                            ]
                            while len(specs) < n_cards:
                                specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(SUITS), "enh": rng.choice(["c_base", "m_steel", "m_mult", "m_bonus"])})
                            rng.shuffle(specs)
                        else:
                            specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight", "Three of a Kind"]), n_cards)
                            for sp in specs:
                                if rng.random() < 0.5: sp["enh"] = rng.choice(["m_glass", "m_mult", "m_bonus", "c_base"])
                                if rng.random() < 0.4: sp["edition"] = rng.choice(["foil", "holo", "polychrome"])
                                if rng.random() < 0.3: sp["seal"] = rng.choice([None, "Red"])
                        g = _build_custom_game(
                            base_snap, tmpl, hand_specs=specs,
                            blind_chips=rng.choice([300, 450, 600, 900]),
                            hands_left=rng.choice([1, 2, 3]), discards_left=rng.choice([0, 0, 2]),
                        )
                        if _try_add(g, ep_key, f"{split_name}_r2fix_{r2_added:04d}", "rung2_replay_and_fixes", sk):
                            r2_added += 1; sub_got += 1; break
                    elif sk == "psychic_5card_pad":
                        n_cards = rng.choice([7, 8, 8])
                        specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Three of a Kind", "High Card"]), n_cards)
                        g = _build_custom_game(
                            base_snap, tmpl, hand_specs=specs, boss_key="bl_psychic",
                            blind_chips=rng.choice([300, 600]), hands_left=rng.choice([1, 2, 3]), discards_left=0,
                        )
                        if _try_add(g, ep_key, f"{split_name}_r2fix_{r2_added:04d}", "rung2_replay_and_fixes", sk, want_tool="play_hand"):
                            r2_added += 1; sub_got += 1; break
                    else:  # all13_and_general_r2
                        mode = k % 4
                        if mode == 0:
                            kind = ALL_13_KINDS[k % len(ALL_13_KINDS)]
                            specs = _sample_hand_for_13(rng, kind, rng.choice([6, 7, 8, 9, 10]))
                            g = _build_custom_game(base_snap, tmpl, hand_specs=specs, blind_chips=rng.choice([300, 600]), hands_left=2, discards_left=0)
                        elif mode == 1:
                            bkey = ALL_NON_JOKER_BOSSES[k % len(ALL_NON_JOKER_BOSSES)]
                            specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush", "Straight"]), 7 if bkey == "bl_manacle" else 8)
                            g = _build_custom_game(
                                base_snap, tmpl, hand_specs=specs, boss_key=bkey,
                                blind_chips=600, hands_left=1 if bkey == "bl_needle" else rng.choice([2, 3]),
                                discards_left=0 if bkey == "bl_water" else rng.choice([0, 1, 2]),
                                forced_idx=0 if bkey == "bl_final_bell" else None,
                                eye_hands=["Pair"] if bkey == "bl_eye" else None,
                                mouth_hand="Flush" if bkey == "bl_mouth" else None,
                            )
                        elif mode == 2:
                            # Tight lethal Pair/TwoPair trap with discards left
                            specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush"]), 8)
                            g = _build_custom_game(
                                base_snap, tmpl, hand_specs=specs, blind_chips=300,
                                current_chips=rng.choice([160, 220, 250]), hands_left=2, discards_left=2,
                            )
                        else:
                            # Planet override replay
                            low_ht = rng.choice(["Pair", "Two Pair", "Three of a Kind"])
                            specs = _sample_hand_for_13(rng, low_ht, 8)
                            g = _build_custom_game(
                                base_snap, tmpl, hand_specs=specs, blind_chips=900,
                                hands_left=2, discards_left=0, hand_levels={low_ht: rng.randint(4, 8)},
                            )
                        if _try_add(g, ep_key, f"{split_name}_r2rep_{r2_added:04d}", "rung2_replay_and_fixes", sk):
                            r2_added += 1; sub_got += 1; break
            print(f"  [{split_name}][r2_replay/{sk}] {sub_got}/{cnt}", flush=True)

    # ------------------------------------------------------------------
    # 7. Genuine `[RETRY]` Error-Recovery Rows via REAL `HumanBalatroEnv.step()`!
    # ------------------------------------------------------------------
    n_ret = counts.get("retry_recovery", 0)
    ret_added = 0
    ret_types = ["toss_gt5", "bell_missing_frc", "shop_buy_full", "shop_sell_eternal"]
    for k in range(n_ret):
        rt = ret_types[k % len(ret_types)]
        for attempt in range(30):
            ep_key = seed_base * 100000 + 80000 + k * 40 + attempt
            if rt == "toss_gt5":
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "High Card"]), 8)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs, boss_key=rng.choice(["bl_wheel", "bl_mark", None]),
                    blind_chips=1200, hands_left=3, discards_left=2,
                    face_down_idxs={7} if k % 2 == 0 else set(),
                )
                bad_tc = '<tool_call>\n{"name":"discard","arguments":{"cards":[0,1,2,3,4,5]}}\n</tool_call>'
                want_t = "discard"
            elif rt == "bell_missing_frc":
                specs = _sample_hand_for_13(rng, rng.choice(["Pair", "Two Pair", "Flush"]), 8)
                fi = rng.randint(0, 7)
                g = _build_custom_game(
                    base_snap, tmpl, hand_specs=specs, boss_key="bl_final_bell",
                    blind_chips=1200, hands_left=2, discards_left=rng.choice([0, 2]), forced_idx=fi,
                )
                non_fi = [i for i in range(8) if i != fi][:2]
                bad_tc = f'<tool_call>\n{{"name":"play_hand","arguments":{{"cards":{non_fi}}}}}\n</tool_call>'
                want_t = None
            elif rt == "shop_buy_full":
                owned = [{"key": jk} for jk in rng.sample(["j_joker", "j_sly", "j_wily", "j_cavendish", "j_stuntman", "j_card_sharp"], 5)]
                g = _build_shop_game(rng, owned_specs=owned, shop_specs=[{"key": "j_blueprint", "cost": 10}], dollars=rng.randint(12, 25), ante=3)
                bad_tc = '<tool_call>\n{"name":"buy_card","arguments":{"index":0}}\n</tool_call>'
                want_t = "sell_card"
            else:  # shop_sell_eternal
                owned = [
                    {"key": "j_joker", "eternal": True}, {"key": "j_sly", "eternal": True},
                    {"key": "j_cavendish", "eternal": True}, {"key": "j_stuntman", "eternal": True},
                    {"key": rng.choice(["j_wily", "j_clever", "j_splash"]), "eternal": False},
                ]
                rng.shuffle(owned)
                et_i = next(i for i, o in enumerate(owned) if o["eternal"])
                g = _build_shop_game(rng, owned_specs=owned, shop_specs=[{"key": "j_blueprint", "cost": 10}], dollars=rng.randint(12, 25), ante=3)
                bad_tc = f'<tool_call>\n{{"name":"sell_card","arguments":{{"area":"jokers","index":{et_i}}}}}\n</tool_call>'
                want_t = "sell_card"

            # Execute real `HumanBalatroEnv.step(bad_tc)` to capture BYTE-EXACT runtime error footer!
            env_r = HumanBalatroEnv(back="b_red", stake=1, endless=True, enable_macros=True, invalid_action_mode="retry_then_forfeit")
            env_r._bind_existing_game_for_testing(g.clone(), seed=f"R3RET{k:03d}")
            out_bad = env_r.step(bad_tc)
            if out_bad.legal_ok or not out_bad.observation:
                continue
            err_lines = [ln for ln in out_bad.observation.splitlines() if ln.startswith("ERROR:")]
            if not err_lines:
                continue
            fb = err_lines[-1]
            if _try_add(g, ep_key, f"{split_name}_retry_{ret_added:04d}", "retry_recovery", rt, error_feedback=fb, want_tool=want_t):
                ret_added += 1; break
    if n_ret > 0:
        print(f"  [{split_name}][retry_recovery] {ret_added}/{n_ret}", flush=True)

    return rows


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_snap, tmpl = _make_base_template()
    seen_keys: set[tuple[Any, ...]] = set()
    seen_prompts: set[str] = set()
    banned_hand_ms = _load_r2_quarantine_multisets()

    # 1. Mint QUARANTINED COLD RUNG-3 SUITE FIRST (`cold_r3_400.jsonl`)
    cold_rows = generate_r3_split(
        "r3cold",
        seed_base=93202616,
        live_prefix="R3CLDLV",
        counts={
            "joker_ordering": 100,
            "joker_shop_buy_swap": 100,
            "joker_aware_play": 100,
            "joker_boss_traps": 100,
        },
        seen_keys=seen_keys,
        seen_prompts=seen_prompts,
        banned_hand_ms=banned_hand_ms,
        base_snap=base_snap,
        tmpl=tmpl,
    )

    # 2. Mint DEV SELECTION SUITE (`dev_r3_120.jsonl`)
    dev_rows = generate_r3_split(
        "r3dev",
        seed_base=73202616,
        live_prefix="R3DEVLV",
        counts={
            "joker_ordering": 30,
            "joker_shop_buy_swap": 30,
            "joker_aware_play": 30,
            "joker_boss_traps": 30,
        },
        seen_keys=seen_keys,
        seen_prompts=seen_prompts,
        banned_hand_ms=banned_hand_ms,
        base_snap=base_snap,
        tmpl=tmpl,
    )

    # 3. Mint TRAINING SUITE (`train_r3_3200.jsonl`)
    train_rows = generate_r3_split(
        "r3trn",
        seed_base=13202616,
        live_prefix="R3TRNLV",
        counts={
            "joker_ordering": 350,
            "joker_shop_buy_swap": 650,
            "joker_aware_play": 550,
            "joker_boss_traps": 250,
            "live_r3_rollouts": 600,
            "rung2_replay_and_fixes": 720,
            "retry_recovery": 80,
        },
        seen_keys=seen_keys,
        seen_prompts=seen_prompts,
        banned_hand_ms=banned_hand_ms,
        base_snap=base_snap,
        tmpl=tmpl,
    )

    random.Random(20261216).shuffle(train_rows)

    for fname, data in [
        ("cold_r3_400.jsonl", cold_rows),
        ("dev_r3_120.jsonl", dev_rows),
        ("train_r3_3200.jsonl", train_rows),
    ]:
        p = OUT_DIR / fname
        with p.open("w", encoding="utf-8") as fh:
            for r in data:
                fh.write(json.dumps(r) + "\n")
        print(
            f"[build_rung3_data] Wrote {len(data):4d} rows -> {p} | "
            f"actions={dict(Counter(r['action_name'] for r in data))} | "
            f"buckets={dict(Counter(r['bucket'] for r in data))}",
            flush=True,
        )

    # Strict quarantine assertions
    tp = {r["prompt"] for r in train_rows}
    dp = {r["prompt"] for r in dev_rows}
    cp = {r["prompt"] for r in cold_rows}
    assert len(tp & cp) == 0 and len(dp & cp) == 0 and len(tp & dp) == 0, "Prompt overlap across R3 splits!"
    r2_cold = [json.loads(l) for l in Path("data/ladder/rung2/cold_diag_400.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    r2_cold_ms = {_hand_short_multiset_key(r["pv_eval"]) for r in r2_cold if any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
    r3_tr_ms = {_hand_short_multiset_key(r["pv_eval"]) for r in train_rows if r["phase"] == "selecting_hand" and any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
    r3_cold_ms = {_hand_short_multiset_key(r["pv_eval"]) for r in cold_rows if r["phase"] == "selecting_hand" and any(x != "??" for x in _hand_short_multiset_key(r["pv_eval"]))}
    assert len(r3_tr_ms & r2_cold_ms) == 0, "R3 train overlaps R2 cold_diag_400 hand multiset!"
    assert len(r3_tr_ms & r3_cold_ms) == 0, "R3 train overlaps R3 cold_r3_400 hand multiset!"

    meta = {
        "train_n": len(train_rows),
        "dev_n": len(dev_rows),
        "cold_n": len(cold_rows),
        "train_actions": dict(Counter(r["action_name"] for r in train_rows)),
        "dev_actions": dict(Counter(r["action_name"] for r in dev_rows)),
        "cold_actions": dict(Counter(r["action_name"] for r in cold_rows)),
        "zero_overlap_verified": True,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_rung3_data] DONE in {meta['elapsed_sec']}s! zero_overlap_verified=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

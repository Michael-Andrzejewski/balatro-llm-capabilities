"""Zero-lookahead Rung-3-compatible micro-scratchpad formatter for all 4 Balatro phases & 18 tools.

Preserves exact `R:` / `C:` (combat) and `J:` / `S:` / `P(...):` (shop/pack/blind) unified grammar
with `| Slot=OPEN/FULL Bank=LOW/BUILD/RICH(+$X) |`, `Act=play[...]`, `Toss{k}=[...]`, and strict
`player_view`-only compliance (zero hidden info!).
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from src.balatro_tooltips import RANK_SHORT, SUIT_SHORT, center_name
from src.drspectred_teacher_v3 import PLANET_HAND_MAP, SINGLE_TARGET_CONS, ZERO_TARGET_CONS
from src.ladder.exact_scoring_oracle import (
    RANK_VAL,
    SUITS_SHORT,
    _card_suit_set,
    _forced_indices,
    _format_chains_pv,
    _score_needed,
    _short_card_tag,
    score_play_pv,
)
from src.ladder.rung3_joker_oracle import (
    _joker_compact_tag,
    _upcoming_boss_target,
    score_play_with_jokers_pv,
    solve_best_play_with_jokers_pv,
)

# ---------------------------------------------------------------------------
# Strict Quarantine Enforcement (NEVER train on any eval/benchmark/cold seed!)
# ---------------------------------------------------------------------------
QUARANTINED_EXACT: frozenset[str] = frozenset({"BENCHMRK"})
QUARANTINED_PREFIXES: tuple[str, ...] = (
    "BENCH", "SEED", "BHS7", "BHS8", "BHS9", "R3COLD", "VAL", "CLNVAL", "COLD", "TEST",
)


def assert_seed_allowed_for_training(seed: str) -> None:
    s = str(seed).strip().upper()
    if s in QUARANTINED_EXACT or any(s.startswith(p) for p in QUARANTINED_PREFIXES):
        raise ValueError(f"QUARANTINE VIOLATION: seed {seed!r} is reserved for evaluation and may NEVER enter training!")


def _short_hand_name(h: str) -> str:
    m = {
        "High Card": "HC",
        "Pair": "Pair",
        "Two Pair": "2P",
        "Three of a Kind": "3oK",
        "Straight": "Str",
        "Flush": "Flsh",
        "Full House": "FH",
        "Four of a Kind": "4oK",
        "Straight Flush": "SF",
        "Five of a Kind": "5oK",
        "Flush House": "FlH",
        "Flush Five": "Fl5",
    }
    return m.get(h, h.replace(" ", "")[:5])


def _most_played_hand(pv: Mapping[str, Any]) -> str:
    hands = pv.get("hands") or {}
    best_h, best_p = "none", 0
    for hn, info in hands.items():
        if isinstance(info, Mapping):
            p = int(info.get("played", 0) or 0)
            if p > best_p:
                best_p = p
                best_h = str(hn)
    return best_h


def _short_item_tag(item: Mapping[str, Any], *, show_cost: bool = False) -> str:
    k = str(item.get("key") or "")
    cost = int(item.get("cost", 0) or 0)
    cs = f"${cost}" if show_cost else ""
    if k.startswith("j_"):
        return _joker_compact_tag(item, show_cost=show_cost)
    if k in PLANET_HAND_MAP:
        hn = _short_hand_name(PLANET_HAND_MAP[k])
        nm = center_name(k).replace(" ", "")[:7]
        return f"{nm}({hn},{cs})" if show_cost else f"{nm}({hn},t0)"
    if k.startswith("c_"):
        nm = center_name(k).replace("The ", "").replace(" ", "")[:8]
        t_hint = "t0" if k in ZERO_TARGET_CONS else ("t1" if k in SINGLE_TARGET_CONS else "t1-2")
        return f"{nm}({cs},{t_hint})" if show_cost else f"{nm}({t_hint})"
    if k.startswith("v_"):
        nm = center_name(k).replace(" ", "")[:10]
        return f"{nm}({cs})" if show_cost else nm
    if "rank" in item and "suit" in item:
        return _short_card_tag(item, int(item.get("_idx", 0)))
    nm = str(item.get("name") or k or "Item").replace(" ", "")[:10]
    return f"{nm}({cs})" if show_cost else nm


def _short_booster_tag(b: Mapping[str, Any]) -> str:
    nm = str(b.get("name") or b.get("key") or "Pack")
    cost = int(b.get("cost", 0) or 0)
    pfx = "M" if "Mega" in nm else ("J" if "Jumbo" in nm else "")
    for kind, sh in (("Celestial", "Cel"), ("Arcana", "Arc"), ("Buffoon", "Buf"), ("Spectral", "Spec"), ("Standard", "Std")):
        if kind.lower() in nm.lower():
            return f"{pfx}{sh}(${cost})"
    return f"{nm.replace(' ', '')[:6]}(${cost})"


def _format_joker_header(pv: Mapping[str, Any], ord_tag: str = "ok") -> str:
    jokers = pv.get("jokers") or []
    ginfo = pv.get("game") or {}
    ante = int(ginfo.get("ante", 1) or 1)
    dollars = int(ginfo.get("dollars", 0) or 0)
    joker_slots = int(ginfo.get("joker_slots", 5) or 5)
    _, boss_chips = _upcoming_boss_target(pv)
    j_owned_s = " ".join(f"[{i}]{_joker_compact_tag(j, show_sell=True)}" for i, j in enumerate(jokers)) if jokers else "none"
    return f"J: {j_owned_s} | Slots={len(jokers)}/{joker_slots} $={dollars} A{ante} Boss={int(boss_chips)} | Ord={ord_tag}"


def _format_hand_lines(
    pv: Mapping[str, Any],
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    exact_now_override: tuple[str, int] | None = None,
) -> tuple[str, str]:
    hand = pv.get("hand") or []
    jokers = pv.get("jokers") or []
    blind = pv.get("blind") or {}
    cur_round = pv.get("current_round") or {}
    hands_info = pv.get("hands") or {}

    reg_items: list[tuple[int, int, str, Mapping[str, Any]]] = []
    stone_items: list[tuple[int, Mapping[str, Any]]] = []
    unknown_items: list[tuple[int, Mapping[str, Any]]] = []
    for i, c in enumerate(hand):
        if c.get("face_down"):
            unknown_items.append((i, c))
        elif str(c.get("key") or "c_base") == "m_stone":
            stone_items.append((i, c))
        else:
            r_str = str(c.get("rank") or "")
            reg_items.append((RANK_VAL.get(r_str, 0), i, RANK_SHORT.get(r_str, "?"), c))
    reg_items.sort(key=lambda x: (-x[0], x[1]))
    r_tokens = (
        [_short_card_tag(c, i) for _, i, _, c in reg_items]
        + [_short_card_tag(c, i) for i, c in stone_items]
        + [_short_card_tag(c, i) for i, c in unknown_items]
    )
    r_line = "R: " + " ".join(r_tokens)

    by_rank: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for rv, i, rs, _ in reg_items:
        by_rank[rv].append((i, rs))
    groups = sorted(((len(v), rv, v) for rv, v in by_rank.items() if len(v) >= 2), reverse=True)
    g_str = (
        ",".join(
            f"{v[0][1]}x{cnt}:[{','.join(str(x[0]) for x in sorted(v, key=lambda t: t[0]))}]"
            for cnt, _, v in groups
        )
        if groups
        else "none"
    )

    by_suit: dict[str, list[tuple[int, int, int, str, bool]]] = defaultdict(list)
    for rv, i, rs, c in reg_items:
        is_deb = bool(c.get("debuff"))
        sort_sc = (0 if is_deb else 100) + rv
        for s_full in _card_suit_set(c):
            by_suit[SUIT_SHORT[s_full]].append((sort_sc, rv, i, rs, is_deb))
    suit_ranked = []
    for s, v in by_suit.items():
        vs = sorted(v, key=lambda t: (-t[0], -t[1], t[2]))
        n_live = sum(1 for t in vs if not t[4])
        suit_ranked.append((len(vs), n_live, -SUITS_SHORT.index(s), s, vs))
    suit_ranked.sort(reverse=True)
    strong_s = [x for x in suit_ranked if x[0] >= 3]
    if strong_s:
        show_s = strong_s[:1] if strong_s[0][0] >= 5 else strong_s[:2]
        f_parts = []
        for cnt, n_live, _, s, vs in show_s:
            deb_t = "(DEB)" if n_live == 0 else (f"({n_live}ok)" if n_live < cnt else "")
            f_parts.append(f"{s}{cnt}{deb_t}:{','.join(f'{rs}[{i}]' for _, _, i, rs, _ in vs[:5])}")
        f_str = ";".join(f_parts)
    elif suit_ranked:
        f_str = f"none({suit_ranked[0][3]}{suit_ranked[0][0]})"
    else:
        f_str = "none(0)"

    ch_str = _format_chains_pv([(rv, i, rs) for rv, i, rs, _ in reg_items])
    j_part = f" | J={','.join(f'[{i}]{_joker_compact_tag(j)}' for i, j in enumerate(jokers))}" if jokers else ""

    need = _score_needed(pv)
    h_left = int(cur_round.get("hands_left", 0) or 0)
    d_left = int(cur_round.get("discards_left", 0) or 0)
    bkey = str(blind.get("key") or "")
    bname = str(blind.get("name") or "")
    disabled = bool(blind.get("disabled"))
    boss_tag = ""
    if blind.get("boss") and not disabled:
        if bkey == "bl_eye" and blind.get("eye_hands"):
            boss_tag = f" Boss=Eye(no:{','.join(blind['eye_hands'])})"
        elif bkey == "bl_mouth" and blind.get("mouth_hand"):
            boss_tag = f" Boss=Mouth({blind['mouth_hand']})"
        elif bkey == "bl_psychic":
            boss_tag = " Boss=Psychic(5cards)"
        elif bkey == "bl_final_bell":
            frc = _forced_indices(hand)
            boss_tag = f" Boss=Bell(FRC={','.join(str(x) for x in frc)},must_include)" if frc else " Boss=Cerulean Bell"
        else:
            boss_tag = f" Boss={bname.replace('The ', '')}"

    lv_tags = [
        f"{hn.replace(' ', '')}L{int(hi['level'])}"
        for hn, hi in sorted(hands_info.items())
        if isinstance(hi, Mapping) and int(hi.get("level", 1)) > 1
    ]
    lv_str = f" Lv={','.join(lv_tags[:4])}" if lv_tags else ""

    now_s = ""
    if exact_now_override is not None:
        now_s = f"Now={exact_now_override[0]}(~{int(exact_now_override[1])})"
    elif tool_name in ("play_hand", "discard"):
        try:
            if tool_name == "play_hand":
                c_idx = tuple(int(x) for x in (arguments.get("cards") or []))
                pe = score_play_with_jokers_pv(pv, c_idx) if jokers else score_play_pv(pv, c_idx)
                now_s = f"Now={pe.hand_type}(~{int(pe.score)})"
            else:
                res = solve_best_play_with_jokers_pv(pv)
                best_pe = res[0] if isinstance(res, tuple) else res
                now_s = f"Now={best_pe.hand_type}(~{int(best_pe.score)})" if best_pe is not None else "Now=High Card(~10)"
        except Exception:
            now_s = "Now=High Card(~10)"

    if tool_name == "play_hand":
        play_idx = ",".join(str(int(x)) for x in (arguments.get("cards") or []))
        tail = f"{now_s} | Act=play[{play_idx}]"
    elif tool_name == "discard":
        toss = sorted(int(x) for x in (arguments.get("cards") or []))
        toss_set = set(toss)
        keep = [i for i in range(len(hand)) if i not in toss_set]
        ks = ",".join(str(i) for i in keep)
        ts = ",".join(str(i) for i in toss)
        tail = f"{now_s} | Act=discard Keep=[{ks}] Toss{len(toss)}=[{ts}]"
    elif tool_name == "reorder_jokers":
        ord_s = ",".join(str(x) for x in arguments.get("order", []))
        tail = f"Ord=fix[{ord_s}] | Act=reorder_jokers"
    elif tool_name == "use_consumable":
        idx = arguments.get("index", 0)
        tgts = arguments.get("targets")
        t_s = f" t=[{','.join(str(x) for x in tgts)}]" if tgts else ""
        tail = f"Act=use_consumable[{idx}]{t_s}"
    elif tool_name == "sell_card":
        tail = f"Act=sell_card({arguments.get('area','jokers')},{arguments.get('index',0)})"
    else:
        tail = f"Act={tool_name}"

    c_line = f"C: G={g_str} | F={f_str} | Ch={ch_str}{j_part} | Need={need} H={h_left} D={d_left}{boss_tag}{lv_str} | {tail}"
    return r_line, c_line


def format_action_as_rung3_scratchpad(
    pv: Mapping[str, Any],
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    exact_now_override: tuple[str, int] | None = None,
) -> str:
    """Format ANY legal Balatro action as our unified 2-line scratchpad + `<tool_call>`."""
    phase = str(pv.get("phase") or "")
    tc = json.dumps({"name": tool_name, "arguments": dict(arguments)}, separators=(",", ":"))

    if phase == "selecting_hand":
        r_line, c_line = _format_hand_lines(pv, tool_name, arguments, exact_now_override=exact_now_override)
        return f"{r_line}\n{c_line}\n<tool_call>\n{tc}\n</tool_call>"

    ord_tag = (
        f"fix[{','.join(str(x) for x in arguments.get('order', []))}]"
        if tool_name == "reorder_jokers"
        else "ok"
    )
    j_line = _format_joker_header(pv, ord_tag=ord_tag)

    if phase == "shop":
        shop = pv.get("shop") or {}
        shop_cards = list(shop.get("jokers") or [])
        boosters = list(shop.get("boosters") or [])
        vouchers = list(shop.get("vouchers") or [])
        cons = list(pv.get("consumables") or [])

        s_parts = [f"[{i}]{_short_item_tag(sc, show_cost=True)}" for i, sc in enumerate(shop_cards)]
        s_str = " ".join(s_parts) if s_parts else "none"
        b_str = f" | B:{' '.join(f'[{i}]{_short_booster_tag(b)}' for i, b in enumerate(boosters))}" if boosters else ""
        v_str = f" | V:{' '.join(f'[{i}]{_short_item_tag(v, show_cost=True)}' for i, v in enumerate(vouchers))}" if vouchers else ""
        c_str = f" | C:{' '.join(f'[{i}]{_short_item_tag(c)}' for i, c in enumerate(cons))}" if cons else ""

        if tool_name == "buy_card":
            act_s = f"Plan=buy[{arguments['index']}] | Act=buy_card[{arguments['index']}]"
        elif tool_name == "buy_and_use":
            act_s = f"Plan=buy_use[{arguments['index']}] | Act=buy_and_use[{arguments['index']}]"
        elif tool_name == "open_booster":
            act_s = f"Plan=open[{arguments['index']}] | Act=open_booster[{arguments['index']}]"
        elif tool_name == "redeem_voucher":
            act_s = f"Plan=redeem[{arguments['index']}] | Act=redeem_voucher[{arguments['index']}]"
        elif tool_name == "reroll":
            act_s = "Plan=reroll | Act=reroll"
        elif tool_name == "sell_card":
            area = arguments.get("area", "jokers")
            idx = arguments.get("index", 0)
            act_s = f"Plan=sell({area},{idx}) | Act=sell_card({area},{idx})"
        elif tool_name == "use_consumable":
            idx = arguments.get("index", 0)
            tgts = arguments.get("targets")
            t_s = f" t=[{','.join(str(x) for x in tgts)}]" if tgts else ""
            act_s = f"Plan=use[{idx}]{t_s} | Act=use_consumable[{idx}]"
        elif tool_name == "reorder_jokers":
            ord_s = ",".join(str(x) for x in arguments.get("order", []))
            act_s = f"Plan=order[{ord_s}] | Act=reorder_jokers"
        else:
            act_s = "Plan=pass | Act=next_round"

        ginfo = pv.get("game") or {}
        dol_s = int(ginfo.get("dollars", 0) or 0)
        n_j = len(pv.get("jokers") or [])
        j_cap = int(ginfo.get("joker_slots", 5) or 5)
        slot_tag = "Slot=FULL" if n_j >= j_cap else "Slot=OPEN"
        bank_tag = f"Bank=RICH(+${dol_s - 25})" if dol_s >= 25 else ("Bank=BUILD" if dol_s >= 10 else "Bank=LOW")
        s_line = f"S: {s_str}{b_str}{v_str}{c_str} | {slot_tag} {bank_tag} | {act_s}"
        return f"{j_line}\n{s_line}\n<tool_call>\n{tc}\n</tool_call>"

    if phase == "pack_opening":
        pack = pv.get("pack") or {}
        p_cards = list(pack.get("cards") or [])
        p_kind = str(pack.get("kind") or "Pack")
        most_h = _short_hand_name(_most_played_hand(pv))
        p_parts = []
        for i, pc in enumerate(p_cards):
            pc_copy = dict(pc)
            pc_copy["_idx"] = i
            p_parts.append(f"[{i}]{_short_item_tag(pc_copy, show_cost=False)}")
        p_str = " ".join(p_parts) if p_parts else "none"

        if tool_name == "pick_pack":
            idx = arguments["index"]
            tgts = arguments.get("targets")
            if tgts:
                t_s = ",".join(str(x) for x in tgts)
                act_s = f"Plan=pick[{idx}],t=[{t_s}] | Act=pick_pack[{idx},t={t_s}]"
            else:
                act_s = f"Plan=pick[{idx}] | Act=pick_pack[{idx}]"
        elif tool_name == "skip_pack":
            act_s = "Plan=skip | Act=skip_pack"
        elif tool_name == "sell_card":
            area = arguments.get("area", "jokers")
            idx = arguments.get("index", 0)
            act_s = f"Plan=sell({area},{idx}) | Act=sell_card({area},{idx})"
        elif tool_name == "reorder_jokers":
            ord_s = ",".join(str(x) for x in arguments.get("order", []))
            act_s = f"Plan=order[{ord_s}] | Act=reorder_jokers"
        else:
            act_s = f"Plan={tool_name} | Act={tool_name}"

        hand_pk = list(pv.get("hand") or [])
        h_part = (
            f" | H:{' '.join(_short_card_tag(hc, hi) for hi, hc in enumerate(hand_pk))}"
            if hand_pk
            else ""
        )
        ginfo = pv.get("game") or {}
        n_j = len(pv.get("jokers") or [])
        j_cap = int(ginfo.get("joker_slots", 5) or 5)
        slot_tag = "Slot=FULL" if n_j >= j_cap else "Slot=OPEN"
        s_line = f"P({p_kind},Most={most_h}): {p_str}{h_part} | {slot_tag} | {act_s}"
        return f"{j_line}\n{s_line}\n<tool_call>\n{tc}\n</tool_call>"

    blinds = pv.get("blinds") or {}
    active_slot, active_name, active_chips, active_tag = "Small", "Small Blind", 300, "none"
    for slot_k, slot_lbl in (("small", "Small"), ("big", "Big"), ("boss", "Boss"), ("Small", "Small"), ("Big", "Big"), ("Boss", "Boss")):
        b = blinds.get(slot_k) or {}
        st = str(b.get("status") or b.get("state") or "").lower()
        if st in ("select", "current"):
            active_slot = slot_lbl
            active_name = str(b.get("name") or slot_lbl)
            active_chips = int(b.get("chips", 0) or 0)
            active_tag = str(b.get("tag_name") or b.get("tag") or "none").replace(" Tag", "")
            break

    if tool_name == "select_blind":
        act_s = "Plan=select | Act=select_blind"
    elif tool_name == "skip_blind":
        act_s = "Plan=skip | Act=skip_blind"
    elif tool_name == "reroll_boss":
        act_s = "Plan=reroll_boss | Act=reroll_boss"
    elif tool_name == "sell_card":
        area = arguments.get("area", "jokers")
        idx = arguments.get("index", 0)
        act_s = f"Plan=sell({area},{idx}) | Act=sell_card({area},{idx})"
    elif tool_name == "reorder_jokers":
        ord_s = ",".join(str(x) for x in arguments.get("order", []))
        act_s = f"Plan=order[{ord_s}] | Act=reorder_jokers"
    else:
        act_s = f"Plan={tool_name} | Act={tool_name}"

    s_line = f"S: {active_slot}={active_name}({active_chips}) Tag={active_tag} | {act_s}"
    return f"{j_line}\n{s_line}\n<tool_call>\n{tc}\n</tool_call>"

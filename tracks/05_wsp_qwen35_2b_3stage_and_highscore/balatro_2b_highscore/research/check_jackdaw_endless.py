"""Comprehensive CPU verification of jackdaw v1.3.0 Endless mode, naneinf/f64 limits,
high-score Joker/Consumable/Boss/Voucher mechanics, and multi-stake support.

Strictly read-only on all external repositories; writes only to stdout and research/.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import math
import os
import traceback
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import jackdaw
from jackdaw import _core
from jackdaw.core import Game
from jackdaw.engine import actions as act
from jackdaw.engine import data as jdata
from jackdaw.env import BalatroEnvironment, BalatroGymnasiumEnv, DirectAdapter, ShapedReward


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def load_snap(g: Game) -> dict[str, Any]:
    return json.loads(g._g.snapshot())


def from_snap(d: dict[str, Any]) -> Game:
    return Game(_core.Game.from_snapshot(json.dumps(d)))


def enter_shop(seed: str = "CHKSHOP1") -> Game:
    g = Game.new("b_red", 1, seed)
    g.debug_add("j_stuntman")
    g.step(act.SelectBlind())
    while g.phase.name == "SELECTING_HAND":
        g.step(act.PlayHand(list(range(min(5, len(g.hand))))))
    if g.phase.name == "ROUND_EVAL":
        g.step(act.CashOut())
    assert g.phase.name == "SHOP", f"Expected SHOP, got {g.phase.name}"
    return g


def enter_blind_with_setup(
    jokers: list[str],
    hand_specs: list[tuple[str, str, str, str | None, str | None]] | None = None,
    *,
    ante: int = 1,
    blind_slot: str = "Small",
    boss_key: str | None = None,
    seed: str = "CHKBLD1",
    vouchers: list[str] | None = None,
    consumables: list[str] | None = None,
    dollars: int = 100,
    hands_left: int | None = None,
    discards_left: int | None = None,
    idol_card: dict[str, Any] | None = None,
    mail_card: dict[str, Any] | None = None,
) -> Game:
    """Create a clean SELECTING_HAND Game with exact jokers/hand/boss via native snapshot."""
    g = Game.new("b_red", 1, seed)
    for jk in jokers:
        g.debug_add(jk)
    for vk in (vouchers or []):
        g.debug_add(vk)
    for ck in (consumables or []):
        g.debug_add(ck)

    d = load_snap(g)
    d["game"]["dollars"] = dollars
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    d["game"]["blind_on_deck"] = blind_slot
    if blind_slot == "Small":
        d["round_resets"]["blind_states"] = {"Small": "Select", "Big": "Upcoming", "Boss": "Upcoming"}
    elif blind_slot == "Big":
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Select", "Boss": "Upcoming"}
    else:
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
        if boss_key:
            d["round_resets"]["blind_choices"]["Boss"] = boss_key
    if idol_card:
        d["current_round"]["idol_card"] = idol_card
    if mail_card:
        d["current_round"]["mail_card"] = mail_card

    g2 = from_snap(d)
    # Strip random Foil/Holo/Poly editions from debug_add jokers so math assertions are exact
    d_clean = load_snap(g2)
    for j in d_clean["areas"]["jokers"]:
        j["edition"] = None
    g2 = from_snap(d_clean)
    g2.record_scoring = True
    g2.step(act.SelectBlind())
    assert g2.phase.name == "SELECTING_HAND", f"Expected SELECTING_HAND, got {g2.phase.name}"

    if hand_specs is not None or hands_left is not None or discards_left is not None:
        d2 = load_snap(g2)
        if hand_specs is not None:
            # Build cards from templates in deck + hand
            all_cards = d2["areas"]["hand"] + d2["areas"]["deck"]
            tmpl_by_rs: dict[tuple[str, str], dict[str, Any]] = {}
            for c in all_cards:
                tmpl_by_rs[(c["base"]["value"], c["base"]["suit"])] = c
            nxt = int(d2["sim"]["next_sort_id"])
            new_hand = []
            for rank, suit, enh, seal, edition in hand_specs:
                tmpl = tmpl_by_rs.get((rank, suit))
                assert tmpl is not None, f"No template for {(rank, suit)}"
                card = json.loads(json.dumps(tmpl))
                card["sort_id"] = nxt
                nxt += 1
                card["center"] = enh or "c_base"
                if card["center"] == "m_steel":
                    card["ability"]["h_x_mult"] = 1.5
                elif card["center"] == "m_glass":
                    card["ability"]["x_mult"] = 2
                    card["ability"]["extra"] = 4
                elif card["center"] == "m_gold":
                    card["ability"]["h_dollars"] = 3
                card["seal"] = seal
                if edition == "Polychrome":
                    card["edition"] = {"polychrome": True, "type": "polychrome", "x_mult": 1.5}
                else:
                    card["edition"] = edition
                new_hand.append(card)
            d2["areas"]["hand"] = new_hand
            d2["sim"]["next_sort_id"] = nxt
        if hands_left is not None:
            d2["current_round"]["hands_left"] = hands_left
        if discards_left is not None:
            d2["current_round"]["discards_left"] = discards_left
        g2 = from_snap(d2)
        g2.record_scoring = True
    return g2


def check_api_and_endless() -> None:
    section("1. JACKDAW VERSION, API, ENDLESS TRANSITION & ANTE SCALING")
    ver = importlib.metadata.version("jackdaw")
    print(f"jackdaw installed version : {ver}")
    print(f"Game.new signature        : {inspect.signature(Game.new)}")
    print(f"BalatroEnvironment.__init__: {inspect.signature(BalatroEnvironment.__init__)}")
    print(f"BalatroGymnasiumEnv.__init__: {inspect.signature(BalatroGymnasiumEnv.__init__)}")

    # Check data files available
    data_files = sorted(p.name for p in jdata.DATA_DIR.glob("*.json"))
    print(f"Data files in jdata.DATA_DIR: {data_files}")

    # Test Ante 8 Boss win -> Endless transition in raw Game vs BalatroGymnasiumEnv
    g = Game.new("b_red", 1, "ENDLESS1")
    d = load_snap(g)
    d["round_resets"]["ante"] = 8
    d["round_resets"]["blind_ante"] = 8
    d["game"]["blind_on_deck"] = "Boss"
    d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
    d["round_resets"]["blind_choices"]["Boss"] = "bl_final_bell"
    # Give huge scoring setup so we one-shot Ante 8 Boss
    g8 = from_snap(d)
    for _ in range(4):
        g8.debug_add("j_triboulet")
    g8.debug_add("j_sock_and_buskin")
    g8.record_scoring = True
    g8.step(act.SelectBlind())
    # Give 5 Kings
    d8 = load_snap(g8)
    k_tmpls = [c for c in d8["areas"]["hand"] + d8["areas"]["deck"] if c["base"]["value"] == "King"]
    nxt = int(d8["sim"]["next_sort_id"])
    new_hand = []
    for i in range(5):
        c = json.loads(json.dumps(k_tmpls[i % len(k_tmpls)]))
        c["sort_id"] = nxt + i
        c["center"] = "m_glass"
        new_hand.append(c)
    d8["areas"]["hand"] = new_hand
    d8["sim"]["next_sort_id"] = nxt + 5
    g8 = from_snap(d8)
    g8.record_scoring = True

    pre_ante, pre_won, pre_phase = g8.ante, g8.won, g8.phase.name
    g8.step(act.PlayHand([0, 1, 2, 3, 4]))
    post_play_ante, post_play_won, post_play_phase = g8.ante, g8.won, g8.phase.name
    score_a8 = g8.last_score.total if g8.last_score is not None else 0.0
    print(f"Ante 8 Boss Play: pre=(ante={pre_ante}, won={pre_won}, phase={pre_phase}) -> "
          f"post_play=(ante={post_play_ante}, won={post_play_won}, phase={post_play_phase}, last_score.total={score_a8:.3e})")
    if g8.phase.name == "ROUND_EVAL":
        g8.step(act.CashOut())
    print(f"After CashOut   : ante={g8.ante}, won={g8.won}, phase={g8.phase.name}")
    if g8.phase.name == "SHOP":
        g8.step(act.NextRound())
    print(f"After NextRound : ante={g8.ante}, won={g8.won}, phase={g8.phase.name}, "
          f"legal_sample={[type(a).__name__ for a in g8.legal_actions()[:5]]}")

    # Check best_hand_score tracking in snapshot & bot_view
    snap_after = load_snap(g8)
    bv = g8.bot_view()
    print(f"Top-level snapshot keys : {sorted(snap_after.keys())}")
    print(f"snapshot['run']         : {snap_after.get('run')}")
    print(f"snapshot['game'] keys   : {sorted(snap_after['game'].keys())}")
    best_keys_snap = [k for k in snap_after["game"].keys() if any(w in k.lower() for w in ("best", "high", "score", "max", "endless", "won", "win"))]
    print(f"Score/win/endless keys in snapshot['game']: { {k: snap_after['game'][k] for k in best_keys_snap} }")
    best_keys_bv = [k for k in bv.keys() if any(w in k.lower() for w in ("best", "high", "score", "max", "endless", "won", "win"))]
    print(f"Score/win/endless keys in bot_view()      : { {k: bv[k] for k in best_keys_bv} }")
    print(f"Game.last_score type={type(g8.last_score).__name__}, total_type={type(score_a8).__name__}, last_score={g8.last_score}")
    # Also check if last_score works when record_scoring=False (default)
    g_def = Game.new("b_red", 1, "DEFREC1")
    g_def.step(act.SelectBlind())
    g_def.step(act.PlayHand([0]))
    print(f"Default (record_scoring={g_def.record_scoring}): last_score={g_def.last_score}, last_play={g_def.last_play}")

    # Check BalatroGymnasiumEnv(end_on_win=True vs False)
    for eow in (True, False):
        # Test via SnapshotAdapter on Ante 8 Boss
        d_env = load_snap(from_snap(d8))
        sjson = json.dumps(d_env)
        env = BalatroGymnasiumEnv(
            adapter_factory=lambda: _SnapAdapter(sjson),
            reward_fn=ShapedReward(loss=0.0),
            end_on_win=eow,
        )
        env.reset()
        # Find PlayHand([0,1,2,3,4]) via factored_to_engine_action
        from jackdaw.env import factored_to_engine_action
        tbl = env._action_table
        play_idx = None
        for idx, fa in enumerate(tbl):
            ea = factored_to_engine_action(fa, env.game)
            if isinstance(ea, act.PlayHand) and sorted(ea.card_indices) == [0, 1, 2, 3, 4]:
                play_idx = idx
                break
        assert play_idx is not None, "Could not find PlayHand([0,1,2,3,4])"
        assert play_idx is not None
        _, rew, term, trunc, info = env.step(play_idx)
        print(f"BalatroGymnasiumEnv(end_on_win={str(eow):5s}): after A8 Boss clear -> "
              f"term={term}, trunc={trunc}, phase={env.game.phase.name}, ante={env.game.ante}, won={env.game.won}, "
              f"info_won={info.get('balatro/won')}, info_ante={info.get('balatro/ante_reached')}")

    # Probe Blind chip requirements across Antes 1..42 (White Stake)
    print("\nWhite Stake Small Blind chip targets across Antes 1..42:")
    g_base = Game.new("b_red", 1, "ANTECHK1")
    d_base = load_snap(g_base)
    targets = []
    for a in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 24, 30, 35, 38, 39, 40, 41]:
        da = json.loads(json.dumps(d_base))
        da["round_resets"]["ante"] = a
        da["round_resets"]["blind_ante"] = a
        da["game"]["blind_on_deck"] = "Small"
        da["round_resets"]["blind_states"] = {"Small": "Select", "Big": "Upcoming", "Boss": "Upcoming"}
        try:
            ga = from_snap(da)
            ga.step(act.SelectBlind())
            chips = ga.blind.chips if ga.blind else None
            targets.append((a, chips, type(chips).__name__))
            if isinstance(chips, float) and (math.isnan(chips) or math.isinf(chips)):
                s_ch = str(chips)
            else:
                s_ch = f"{chips:.4e}" if (chips is not None and chips >= 1e7) else str(chips)
            print(f"  Ante {a:2d}: chips={s_ch} (type={type(chips).__name__}, phase={ga.phase.name})")
        except Exception as e:
            print(f"  Ante {a:2d}: ERROR {type(e).__name__}: {e}")


class _SnapAdapter:
    """Minimal adapter matching BalatroGymnasiumEnv expectations for snapshot testing."""
    def __init__(self, sjson: str) -> None:
        self._sjson = sjson
        self._g: Game | None = None

    def reset(self, back: str = "b_red", stake: int = 1, seed: str | None = None) -> Game:
        self._g = Game(_core.Game.from_snapshot(self._sjson))
        return self._g

    def step(self, action: Any) -> Any:
        assert self._g is not None
        return self._g.step(action)

    @property
    def game(self) -> Game:
        assert self._g is not None
        return self._g

    def close(self) -> None:
        pass


def check_naneinf_and_overflow() -> None:
    section("2. NUMERIC OVERFLOW, e308, naneinf & SNAPSHOT SERIALIZATION")
    # Baron + Mime + 4 Blueprints = 4 Barons + 2 Mimes on Red Seal Steel Kings:
    # Each held Red Seal Steel King triggers (1 steel + 4 baron) * (1 base + 1 red + 2 mime) = 5 * 4 = 20 times of x1.5
    # 1.5^20 = 3325.2567 (log10 = 3.5218 per King!)
    # So:
    #   10 Kings -> ~10^35
    #   45 Kings -> ~10^158
    #   88 Kings -> ~10^310 -> OVERFLOWS f64 (1.7977e308)!
    jokers = ["j_blueprint", "j_blueprint", "j_blueprint", "j_baron", "j_blueprint", "j_mime"]
    # Wait: j_blueprint copies joker to right! So put 3 Blueprints left of Baron and 1 Blueprint left of Mime:
    # [BP, BP, BP, Baron, BP, Mime] -> 4 Barons, 2 Mimes!
    # Check n_kings crossing e308 (with real Steel h_x_mult=1.5: 87 -> ~1e307, 88 -> inf/naneinf!)
    for n_kings in [1, 10, 40, 80, 87, 88, 95]:
        # Play 1 card (2S) while holding n_kings Red Seal Steel Kings!
        specs = [("2", "Spades", "c_base", None, None)] + [
            ("King", "Spades", "m_steel", "Red", None) for _ in range(n_kings)
        ]
        g = enter_blind_with_setup(jokers, specs, ante=16, seed=f"NANE{n_kings}")
        prev = g.preview_play([0])
        g.step(act.PlayHand([0]))
        ls_obj = g.last_score
        ls = float(ls_obj.total) if ls_obj is not None else float("nan")
        ch = g.chips
        lp = g.last_play
        # Try snapshot round-trip!
        snap_ok = True
        snap_err = ""
        try:
            raw_s = g._g.snapshot()
            parsed = json.loads(raw_s)
            g_rt = from_snap(parsed)
            rt_chips = g_rt.chips
        except Exception as e:
            snap_ok = False
            snap_err = f"{type(e).__name__}: {e}"
            rt_chips = None
        # Check observation buffer for NaN/Inf
        import numpy as np
        obs_tuple = g.observation_buffer()
        obs_buf = np.frombuffer(obs_tuple[0], dtype=np.float32) if isinstance(obs_tuple, tuple) else np.asarray(obs_tuple, dtype=np.float32)
        n_nan = int(np.isnan(obs_buf).sum())
        n_inf = int(np.isinf(obs_buf).sum())
        print(
            f"  n_kings={n_kings:2d} | preview.total={prev.total} ({type(prev.total).__name__}) | "
            f"last_score.total={ls} (isnan={math.isnan(ls)}, isinf={math.isinf(ls)}) | g.chips={ch} | phase={g.phase.name} | "
            f"snap_ok={snap_ok} {snap_err} | obs_nan={n_nan} obs_inf={n_inf}"
        )
        if n_kings in (87, 88, 95):
            print(f"    detail n={n_kings}: last_score={ls_obj}")
            if snap_ok:
                print(f"    detail n={n_kings}: snap chips={parsed['game'].get('chips')}, round_rt_chips={rt_chips}")

    # Test playing a naneinf hand on Ante 39 (where blind chips itself is nan/inf)!
    print("\nTesting Ante 39 behavior (does blind clear or softlock?):")
    specs39 = [("2", "Spades", "c_base", None, None)] + [
        ("King", "Spades", "m_steel", "Red", None) for _ in range(95)
    ]
    g39 = enter_blind_with_setup(jokers, specs39, ante=39, seed="ANTE39T")
    print(f"  Ante 39 entry: blind.chips={g39.blind.chips if g39.blind else None}, phase={g39.phase.name}")
    g39.step(act.PlayHand([0]))
    print(f"  Ante 39 after naneinf play: last_score={g39.last_score}, g.chips={g39.chips}, phase={g39.phase.name}, hands_left={g39.hands_left}")


def check_mechanics() -> None:
    section("3. HIGH-SCORE JOKER, CONSUMABLE, BOSS, VOUCHER & ENHANCEMENT VERIFICATION")
    centers = jdata.load("centers")
    blinds = jdata.load("blinds")

    expected_keys = {
        # Jokers
        "Baron": "j_baron",
        "Mime": "j_mime",
        "Blueprint": "j_blueprint",
        "Brainstorm": "j_brainstorm",
        "Perkeo": "j_perkeo",
        "Triboulet": "j_triboulet",
        "The Idol": "j_idol",
        "Sock and Buskin": "j_sock_and_buskin",
        "Photograph": "j_photograph",
        "Hanging Chad": "j_hanging_chad",
        "Dusk": "j_dusk",
        "Seltzer": "j_selzer",
        "Hack": "j_hack",
        "DNA": "j_dna",
        "Burglar": "j_burglar",
        "Showman": "j_ring_master",
        "Invisible Joker": "j_invisible",
        "Bloodstone": "j_bloodstone",
        "Oops! All 6s": "j_oops",
        "Mail-In Rebate": "j_mail",
        "Golden Ticket": "j_ticket",
        # Vouchers
        "Director's Cut": "v_directors_cut",
        "Retcon": "v_retcon",
        # Enhancements
        "Steel": "m_steel",
        "Glass": "m_glass",
        # Consumables
        "Cryptid": "c_cryptid",
        "Deja Vu": "c_deja_vu",
        "Chariot": "c_chariot",
        "Death": "c_death",
        "Hanged Man": "c_hanged_man",
    }
    missing = []
    for label, key in expected_keys.items():
        if key not in centers:
            missing.append((label, key))
    print(f"Center registry check: {len(expected_keys) - len(missing)}/{len(expected_keys)} present. Missing: {missing}")
    print(f"Boss registry check  : bl_serpent present = {'bl_serpent' in blinds}")

    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:34s} | {detail}")

    # 1. Baron + Mime + Blueprint + Brainstorm + Steel + Red Seal exact math
    # Baseline: High Card lvl 1 (5 chips, 1 mult) playing 2S (+2 chips -> 7 chips)
    # Holding 1 plain King + Baron -> 1.5x mult -> 7 * 1.5 = 10.5 -> 10 or 11 (let's check exact!)
    # Better: use 10S (+10 chips -> 15 chips) and High Card level or multiple triggers so rounding is unambiguous.
    g = enter_blind_with_setup(["j_baron"], [("Ace", "Spades", "c_base", None, None), ("King", "Hearts", "c_base", None, None)], seed="M_BARON")
    s_baron = g.preview_play([0]).total  # (5+11) * (1 * 1.5) = 16 * 1.5 = 24
    g_bm = enter_blind_with_setup(["j_baron", "j_mime"], [("Ace", "Spades", "c_base", None, None), ("King", "Hearts", "c_base", None, None)], seed="M_BM")
    s_bm = g_bm.preview_play([0]).total  # 16 * 1.5^2 = 36
    g_bms = enter_blind_with_setup(["j_baron", "j_mime"], [("Ace", "Spades", "c_base", None, None), ("King", "Hearts", "m_steel", "Red", None)], seed="M_BMS")
    # 1 Red Seal Steel King w/ Baron + Mime: (1 steel + 1 baron) * (1 base + 1 red + 1 mime) = 2 * 3 = 6 triggers of 1.5x -> 16 * 1.5^6 = 182.25 -> 182
    s_bms = g_bms.preview_play([0]).total
    g_bp_bs = enter_blind_with_setup(
        ["j_baron", "j_blueprint", "j_mime", "j_brainstorm"],
        [("Ace", "Spades", "c_base", None, None), ("King", "Hearts", "m_steel", "Red", None)],
        seed="M_BPBS",
    )
    # Order: [Baron, Blueprint(copies Mime), Mime, Brainstorm(copies leftmost=Baron)] -> 2 Barons, 2 Mimes
    # (1 steel + 2 baron) * (1 base + 1 red + 2 mime) = 3 * 4 = 12 triggers -> 16 * 1.5^12 = 2075.94 -> 2075/2076
    s_bp_bs = g_bp_bs.preview_play([0]).total
    exp_bp_bs = 16 * (1.5 ** 12)
    record("Baron + Mime + Steel + RedSeal", abs(s_baron - 24) < 1 and abs(s_bm - 36) < 1 and abs(s_bms - 182.25) < 1.5,
           f"Baron={s_baron} (exp 24), Baron+Mime={s_bm} (exp 36), +Steel+Red={s_bms} (exp 182.25)")
    record("Blueprint + Brainstorm chain", abs(s_bp_bs - exp_bp_bs) < 2.0,
           f"[Baron,BP->Mime,Mime,BS->Baron] score={s_bp_bs:.2f} (exp {exp_bp_bs:.2f})")

    # 2. Polychrome + Glass + Photograph + Hanging Chad + Sock and Buskin + Triboulet + The Idol
    g_pc = enter_blind_with_setup(
        ["j_photograph", "j_hanging_chad"],
        [("King", "Spades", "c_base", None, None)],
        seed="M_PC",
    )
    # High card lvl 1 (5, 1) + K (+10 chips x3 triggers = 30 -> 35 chips), Photo x2 x3 triggers = 8 mult -> 35 * 8 = 280
    s_pc = g_pc.preview_play([0]).total
    record("Photograph + Hanging Chad", abs(s_pc - 280) < 1, f"1 King score={s_pc} (exp 280)")

    g_tri = enter_blind_with_setup(
        ["j_triboulet", "j_sock_and_buskin"],
        [("King", "Spades", "m_glass", "Red", "Polychrome")],
        seed="M_TRI",
    )
    # 1 Red Seal Polychrome Glass King w/ Triboulet + Sock:
    # Triggers = 1 base + 1 Red Seal + 1 Sock = 3 triggers
    # Chips = 5 + 10*3 = 35; per trigger mult *= 2(glass) * 1.5(poly) * 2(trib) = 6 -> 6^3 = 216 -> 35 * 216 = 7560
    s_tri = g_tri.preview_play([0]).total
    record("Triboulet+Sock+Glass+Poly+RedSeal", abs(s_tri - 7560) < 2, f"score={s_tri} (exp 7560)")

    g_idol = enter_blind_with_setup(
        ["j_idol", "j_sock_and_buskin"],
        [("King", "Spades", "c_base", None, None)],
        idol_card={"id": 13, "rank": "King", "suit": "Spades"},
        seed="M_IDOL",
    )
    # 2 triggers (base + sock): chips = 5 + 20 = 25; mult = 1 * 2^2 = 4 -> 100
    s_idol = g_idol.preview_play([0]).total
    record("The Idol + Sock and Buskin", abs(s_idol - 100) < 1, f"Idol(KS)+Sock score={s_idol} (exp 100)")

    # 3. Dusk (retriggers on final hand) + Seltzer (retriggers & decrements) + Hack (retriggers 2/3/4/5)
    g_dusk_hi = enter_blind_with_setup(["j_dusk", "j_photograph"], [("King", "Spades", "c_base", None, None)], hands_left=2, seed="M_DUSK1")
    g_dusk_lo = enter_blind_with_setup(["j_dusk", "j_photograph"], [("King", "Spades", "c_base", None, None)], hands_left=1, seed="M_DUSK2")
    s_dusk2, s_dusk1 = g_dusk_hi.preview_play([0]).total, g_dusk_lo.preview_play([0]).total
    # hands_left=2 -> no Dusk: (5+10)*2 = 30; hands_left=1 -> Dusk active: (5+20)*4 = 100
    record("Dusk (final hand retrigger)", abs(s_dusk2 - 30) < 1 and abs(s_dusk1 - 100) < 1,
           f"hands=2 -> {s_dusk2} (exp 30), hands=1 -> {s_dusk1} (exp 100)")

    g_selt = enter_blind_with_setup(["j_selzer", "j_photograph"], [("King", "Spades", "c_base", None, None)], seed="M_SELT")
    s_selt = g_selt.preview_play([0]).total  # (5+20)*4 = 100
    g_selt.step(act.PlayHand([0]))
    selt_extra = g_selt.jokers[0].ability.get("extra") if g_selt.jokers else None
    record("Seltzer (retrigger & countdown)", abs(s_selt - 100) < 1 and selt_extra == 9,
           f"score={s_selt} (exp 100), hands_remaining_after_1={selt_extra} (exp 9)")

    g_hack = enter_blind_with_setup(["j_hack"], [("5", "Spades", "m_glass", None, None)], seed="M_HACK")
    # 5S Glass w/ Hack: 2 triggers -> chips = 5 + 5*2 = 15, mult = 1 * 2^2 = 4 -> 60
    s_hack = g_hack.preview_play([0]).total
    record("Hack (retrigger 2/3/4/5)", abs(s_hack - 60) < 1, f"Glass 5S w/ Hack score={s_hack} (exp 60)")

    # 4. Bloodstone + Oops! All 6s (1/2 -> 2/2 = 100% x1.5 on Hearts)
    g_bs = enter_blind_with_setup(
        ["j_bloodstone", "j_oops"],
        [("King", "Hearts", "c_base", None, None), ("Queen", "Hearts", "c_base", None, None),
         ("Jack", "Hearts", "c_base", None, None), ("10", "Hearts", "c_base", None, None),
         ("9", "Hearts", "c_base", None, None)],
        seed="M_BLOOD",
    )
    # 5-card Straight Flush (100, 8) + 49 chips = 149; 5 Hearts each x1.5 = 1.5^5 = 7.59375 * 8 = 60.75 mult -> 149 * 60.75 = 9051.75
    g_bs.step(act.PlayHand([0, 1, 2, 3, 4]))
    s_bs = float(g_bs.last_score.total)
    exp_bs = 149 * 8 * (1.5 ** 5)
    record("Bloodstone + Oops! All 6s", abs(s_bs - exp_bs) < 2.0,
           f"5-Heart SF score={s_bs:.2f} (exp {exp_bs:.2f} at 100% Bloodstone proc)")

    # 5. DNA (first hand single card -> permanent copy added to hand + deck)
    g_dna = enter_blind_with_setup(
        ["j_blueprint", "j_dna"],
        [("King", "Spades", "m_steel", "Red", None), ("2", "Clubs", "c_base", None, None)],
        ante=8,
        seed="M_DNA",
    )
    deck_pre = len(g_dna.deck) + len(g_dna.hand) + len(g_dna.discard_pile)
    g_dna.step(act.PlayHand([0]))
    deck_post = len(g_dna.deck) + len(g_dna.hand) + len(g_dna.discard_pile)
    all_post = list(g_dna.deck) + list(g_dna.hand) + list(g_dna.discard_pile)
    rs_steel_k = sum(1 for c in all_post if c.rank == "King" and c.key == "m_steel" and str(c.seal).lower() == "red")
    # Blueprint + DNA on 1-card first hand adds 2 copies -> total +2 cards and 3 Red Seal Steel Kings!
    record("DNA (+ Blueprint double copy)", deck_post == deck_pre + 2 and rs_steel_k == 3,
           f"deck_total {deck_pre}->{deck_post} (exp +2), RS-Steel-Kings={rs_steel_k} (exp 3)")

    # 6. Burglar (+3 hands, 0 discards) + Blueprint copying Burglar (+6 hands!)
    g_burg = enter_blind_with_setup(["j_blueprint", "j_burglar"], seed="M_BURG")
    # Red Deck starts with 4 hands, 4 discards. Blueprint+Burglar -> +6 hands = 10 hands, 0 discards!
    record("Burglar (+ Blueprint copy)", g_burg.hands_left == 10 and g_burg.discards_left == 0,
           f"hands_left={g_burg.hands_left} (exp 10), discards_left={g_burg.discards_left} (exp 0)")

    # 7. The Serpent (always draw 3 cards after play/discard -> hand grows!)
    g_serp = enter_blind_with_setup(["j_burglar"], ante=12, blind_slot="Boss", boss_key="bl_serpent", seed="M_SERP")
    h0 = len(g_serp.hand)
    g_serp.step(act.PlayHand([0]))  # play 1 card -> should draw 3 -> hand size grows by +2!
    h1 = len(g_serp.hand)
    g_serp.step(act.PlayHand([0]))  # play 1 card -> grows by +2 again!
    h2 = len(g_serp.hand)
    record("The Serpent (+2 hand/play draw-up)", h1 == h0 + 2 and h2 == h0 + 4,
           f"hand sizes: {h0} -> {h1} -> {h2} (expected +2 per 1-card play)")

    # 8. Director's Cut (1 boss reroll/ante) vs Retcon (unlimited boss rerolls) via real RedeemVoucher
    g_dc = enter_shop("M_DC1")
    d_dc = load_snap(g_dc)
    d_dc["game"]["dollars"] = 200
    d_dc["areas"]["shop_vouchers"][0]["center"] = "v_directors_cut"
    g_dc = from_snap(d_dc)
    g_dc.step(act.RedeemVoucher(0))
    g_dc.step(act.NextRound())
    b0 = load_snap(g_dc)["round_resets"]["blind_choices"]["Boss"]
    can_rr0 = any(isinstance(a, act.RerollBoss) for a in g_dc.legal_actions())
    g_dc.step(act.RerollBoss())
    b1 = load_snap(g_dc)["round_resets"]["blind_choices"]["Boss"]
    can_rr1 = any(isinstance(a, act.RerollBoss) for a in g_dc.legal_actions())
    record("Director's Cut (1 boss reroll)", can_rr0 and (not can_rr1) and b0 != b1,
           f"before={can_rr0}, after1={can_rr1}, boss {b0}->{b1}")

    g_ret = enter_shop("M_RET1")
    d_ret = load_snap(g_ret)
    d_ret["game"]["dollars"] = 200
    d_ret["areas"]["shop_vouchers"][0]["center"] = "v_directors_cut"
    g_ret = from_snap(d_ret)
    g_ret.step(act.RedeemVoucher(0))
    d_ret2 = load_snap(g_ret)
    v_tmpl = load_snap(enter_shop("M_RET2"))["areas"]["shop_vouchers"][0]
    v_tmpl["center"] = "v_retcon"
    v_tmpl["sort_id"] = int(d_ret2["sim"]["next_sort_id"])
    d_ret2["sim"]["next_sort_id"] = v_tmpl["sort_id"] + 1
    d_ret2["areas"]["shop_vouchers"] = [v_tmpl]
    g_ret = from_snap(d_ret2)
    g_ret.step(act.RedeemVoucher(0))
    g_ret.step(act.NextRound())
    seen_bosses = [load_snap(g_ret)["round_resets"]["blind_choices"]["Boss"]]
    rr_count = 0
    for _ in range(5):
        if any(isinstance(a, act.RerollBoss) for a in g_ret.legal_actions()):
            g_ret.step(act.RerollBoss())
            rr_count += 1
            seen_bosses.append(load_snap(g_ret)["round_resets"]["blind_choices"]["Boss"])
    record("Retcon (unlimited boss rerolls)", rr_count == 5 and len(set(seen_bosses)) >= 3,
           f"rerolls_done={rr_count}/5, bosses={seen_bosses}")

    # 9. Perkeo (creates Negative copy of 1 consumable on exiting shop)
    g_pk = enter_shop("M_PERKEO")
    g_pk.debug_add("j_perkeo")
    g_pk.debug_add("c_cryptid")
    c_pre = [(c.key, c.edition) for c in g_pk.consumables]
    g_pk.step(act.NextRound())
    c_post = [(c.key, c.edition) for c in g_pk.consumables]
    has_neg_cryptid = any(k == "c_cryptid" and str(ed).lower() == "negative" for k, ed in c_post)
    record("Perkeo (Negative consumable copy)", len(c_post) == len(c_pre) + 1 and has_neg_cryptid,
           f"pre={c_pre} -> post={c_post}")

    # 10. Cryptid, Deja Vu, Chariot, Death, Hanged Man
    g_cons = enter_blind_with_setup(
        [],
        [
            ("2", "Clubs", "c_base", None, None),
            ("King", "Spades", "m_steel", "Red", None),
            ("3", "Diamonds", "c_base", None, None),
            ("4", "Hearts", "c_base", None, None),
            ("Queen", "Hearts", "c_base", None, None),
        ],
        consumables=["c_death", "c_hanged_man", "c_chariot", "c_deja_vu", "c_cryptid"],
        seed="M_CONS",
    )
    # Increase consumable slots so all 5 hold
    # Wait: default consumable slot limit is 2; test each consumable cleanly one by one!
    # Death: left (idx 0 = 2C) becomes exact copy of right (idx 1 = RS Steel KS)
    g_d = enter_blind_with_setup([], [("2", "Clubs", "c_base", None, None), ("King", "Spades", "m_steel", "Red", None)], consumables=["c_death"], seed="M_DEATH")
    g_d.step(act.UseConsumable(0, target_indices=(0, 1)))
    c0, c1 = g_d.hand[0], g_d.hand[1]
    record("Death (left -> copy of right)",
           c0.rank == "King" and c0.suit == "Spades" and c0.key == "m_steel" and str(c0.seal).lower() == "red",
           f"hand[0] became {c0.rank} of {c0.suit} enh={c0.key} seal={c0.seal}")

    # Hanged Man: destroy 2 cards
    g_hm = enter_blind_with_setup([], [("2", "Clubs", "c_base", None, None), ("3", "Clubs", "c_base", None, None), ("King", "Spades", "c_base", None, None)], consumables=["c_hanged_man"], seed="M_HM")
    g_hm.step(act.UseConsumable(0, target_indices=(0, 1)))
    record("Hanged Man (destroy 2 cards)", len(g_hm.hand) == 1 and g_hm.hand[0].rank == "King",
           f"remaining hand: {[(c.rank, c.suit) for c in g_hm.hand]}")

    # Chariot: make card Steel
    g_ch = enter_blind_with_setup([], [("King", "Spades", "c_base", None, None)], consumables=["c_chariot"], seed="M_CHAR")
    g_ch.step(act.UseConsumable(0, target_indices=(0,)))
    record("Chariot (-> Steel)", g_ch.hand[0].key == "m_steel", f"enh={g_ch.hand[0].key}")

    # Deja Vu: add Red Seal
    g_dv = enter_blind_with_setup([], [("King", "Spades", "c_base", None, None)], consumables=["c_deja_vu"], seed="M_DV")
    g_dv.step(act.UseConsumable(0, target_indices=(0,)))
    record("Deja Vu (-> Red Seal)", str(g_dv.hand[0].seal).lower() == "red", f"seal={g_dv.hand[0].seal}")

    # Cryptid: create 2 exact copies in hand
    g_cr = enter_blind_with_setup([], [("King", "Spades", "m_steel", "Red", None)], consumables=["c_cryptid"], seed="M_CR")
    g_cr.step(act.UseConsumable(0, target_indices=(0,)))
    rs_k = sum(1 for c in g_cr.hand if c.rank == "King" and c.key == "m_steel" and str(c.seal).lower() == "red")
    record("Cryptid (+2 exact copies in hand)", len(g_cr.hand) == 3 and rs_k == 3,
           f"hand_len={len(g_cr.hand)}, matching_RS_Steel_Kings={rs_k}")

    # 11. Mail-In Rebate (+$5/discarded rank) & Golden Ticket (+$4/played Gold card)
    g_mail = enter_blind_with_setup(
        ["j_mail"],
        [("King", "Spades", "c_base", None, None), ("King", "Hearts", "c_base", None, None), ("2", "Clubs", "c_base", None, None)],
        dollars=10,
        mail_card={"id": 13, "rank": "King"},
        seed="M_MAIL",
    )
    g_mail.step(act.Discard([0, 1]))
    record("Mail-In Rebate (+$5/matching disc)", g_mail.dollars == 20, f"dollars 10 -> {g_mail.dollars} (exp 20 for 2 Kings)")

    g_gt = enter_blind_with_setup(
        ["j_ticket"],
        [("King", "Spades", "m_gold", "Red", None)],
        dollars=10,
        seed="M_GT",
    )
    g_gt.step(act.PlayHand([0]))
    # Red Seal Gold King -> triggers twice -> +$8 (10 -> 18)
    record("Golden Ticket (+$4/Gold, x2 Red)", g_gt.dollars == 18, f"dollars 10 -> {g_gt.dollars} (exp 18 w/ Red Seal)")

    # 12. Invisible Joker (2 rounds -> sell duplicates random joker)
    g_inv = enter_blind_with_setup(["j_baron", "j_invisible"], [("Ace", "Spades", "c_base", None, None)], seed="M_INV")
    d_inv = load_snap(g_inv)
    # Manually set invis_rounds = 2 to verify exact duplication trigger on sell
    d_inv["areas"]["jokers"][1]["ability"]["invis_rounds"] = 2
    g_inv2 = from_snap(d_inv)
    g_inv2.step(act.SellCard("jokers", 1))
    jkeys_after = [j.key for j in g_inv2.jokers]
    record("Invisible Joker (sell -> dup)", jkeys_after == ["j_baron", "j_baron"], f"jokers after sell={jkeys_after}")

    # 13. Showman (j_ring_master allows duplicate owned jokers in shop)
    g_show = enter_shop("M_SHOW1")
    g_show.debug_add("j_ring_master")
    g_show.debug_add("j_joker")
    d_sh = load_snap(g_show)
    d_sh["game"]["dollars"] = 1000
    g_show = from_snap(d_sh)
    seen_dup = False
    for _ in range(80):
        if any(j.key in ("j_joker", "j_stuntman", "j_ring_master") for j in g_show.shop_jokers):
            seen_dup = True
            break
        g_show.step(act.Reroll())
    record("Showman (duplicate shop jokers)", seen_dup, f"saw owned joker duplicate within 80 rerolls = {seen_dup}")

    # 14. Glass card break check (1/4 chance, boosted to 4/4 with two Oops! All 6s!)
    g_gl = enter_blind_with_setup(["j_oops", "j_oops"], [("King", "Spades", "m_glass", None, None)], ante=5, seed="M_GLBRK")
    tot_pre = len(g_gl.deck) + len(g_gl.hand) + len(g_gl.discard_pile)
    g_gl.step(act.PlayHand([0]))
    tot_post = len(g_gl.deck) + len(g_gl.hand) + len(g_gl.discard_pile)
    record("Glass shatter (+ 2x Oops -> 100%)", tot_post == tot_pre - 1, f"total cards {tot_pre} -> {tot_post} (exp -1)")

    n_pass = sum(1 for _, ok, _ in results if ok)
    print(f"\nMechanics Summary: {n_pass}/{len(results)} PASSED.")


def check_stakes() -> None:
    section("4. MULTI-STAKE SUPPORT (STAKES 1..8: WHITE -> GOLD)")
    stake_names = {1: "White", 2: "Red", 3: "Green", 4: "Black", 5: "Blue", 6: "Purple", 7: "Orange", 8: "Gold"}
    for st in range(1, 9):
        g = Game.new("b_red", st, "STAKECHK")
        d = load_snap(g)
        # Check ante 2 and ante 8 Small Blind scaling & starting discards & Small Blind reward
        g.step(act.SelectBlind())
        disc = g.discards_left
        sb_chips_a1 = g.blind.chips
        sb_dollars_a1 = g.blind.dollars if hasattr(g.blind, "dollars") else load_snap(g)["game"].get("blind", {}).get("dollars")

        # Check Ante 8 Small Blind target
        d8 = json.loads(json.dumps(d))
        d8["round_resets"]["ante"] = 8
        d8["round_resets"]["blind_ante"] = 8
        g8 = from_snap(d8)
        g8.step(act.SelectBlind())
        sb_chips_a8 = g8.blind.chips

        # Check Eternal/Perishable/Rental sticker generation in shops for stakes 1, 4, 7, 8
        stickers_seen: dict[str, int] = {"eternal": 0, "perishable": 0, "rental": 0}
        if st in (1, 4, 7, 8):
            gs = enter_shop_stake(st, "STKSHP1")
            ds = load_snap(gs)
            ds["game"]["dollars"] = 2000
            gs = from_snap(ds)
            for _ in range(30):
                for j in gs.shop_jokers:
                    for flag in ("eternal", "perishable", "rental"):
                        if getattr(j, flag, False):
                            stickers_seen[flag] += 1
                gs.step(act.Reroll())

        st_str = str({k: v for k, v in stickers_seen.items() if v > 0}) if st in (1, 4, 7, 8) else "-"
        print(
            f"  Stake {st} ({stake_names[st]:6s}): discards={disc} | A1_SB={sb_chips_a1:5.0f} (${sb_dollars_a1}) | "
            f"A8_SB={sb_chips_a8:7.0f} | shop_stickers={st_str}"
        )

    # Also test BalatroGymnasiumEnv(stakes=[1, 3, 8])
    env_ms = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=["b_red"],
        stakes=[1, 3, 8],
        end_on_win=False,
    )
    seen_stakes = set()
    for s in range(15):
        env_ms.reset(seed=100 + s)
        snap = load_snap(env_ms.game)
        seen_stakes.add(snap["run"].get("stake"))
    print(f"BalatroGymnasiumEnv(stakes=[1,3,8]) sampled run.stake across 15 resets: {sorted(seen_stakes)}")


def enter_shop_stake(stake: int, seed: str) -> Game:
    g = Game.new("b_red", stake, seed)
    g.debug_add("j_stuntman")
    g.step(act.SelectBlind())
    while g.phase.name == "SELECTING_HAND":
        g.step(act.PlayHand(list(range(min(5, len(g.hand))))))
    if g.phase.name == "ROUND_EVAL":
        g.step(act.CashOut())
    return g


if __name__ == "__main__":
    try:
        check_api_and_endless()
        check_naneinf_and_overflow()
        check_mechanics()
        check_stakes()
    except Exception:
        traceback.print_exc()
        raise

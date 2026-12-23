"""Portable Brain-Atlas Mechinterp Scorecard v4 (Linux Colab L4 & Windows, ZERO `fla` disable).

Automatically tests `FastBlackwellExactWSPDecoder` and falls back to exact eager `model.generate(do_sample=False)`
if CUDA-graph capture is unavailable on a given transformers/PyTorch version.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_toolkit as wsp
from src.chat_utils import format_chat_prompt, get_eos_ids
from src.human_balatro_env import SYSTEM_PROMPT
from src.train_lora_local import load_optional_dt_bias_state_dict


def apply_checkpoint_stack(model: torch.nn.Module, adapters: list[str], deltas: list[str]) -> None:
    for ad in adapters:
        p = Path(ad)
        dt_st = load_optional_dt_bias_state_dict(model, p)
        if dt_st:
            print(f"[scorecard] Restored {len(dt_st)} dt_bias tensors from {p}", flush=True)
        init_d, _ = wsp.extract_peft_lora_deltas_fp32(p)
        store = wsp.BaseWeightStore(model, param_names=list(init_d.keys()))
        store.apply_deltas(model, init_d, restore_first=False)
        del store, init_d
    for dp in deltas:
        p = Path(dp)
        dt_st = load_optional_dt_bias_state_dict(model, p)
        if dt_st:
            print(f"[scorecard] Restored {len(dt_st)} dt_bias tensors from {p}", flush=True)
        wsp.apply_deltas_compact_streaming(model, p)


def _margin(model: Any, tok: Any, full_text: str, tgt: str, foil: str) -> float:
    ids = tok(full_text, return_tensors="pt").to("cuda")
    tid = tok.encode(tgt, add_special_tokens=False)[0]
    fid = tok.encode(foil, add_special_tokens=False)[0]
    with torch.inference_mode():
        logits = model(**ids).logits[0, -1, :].float().cpu()
    return float(logits[tid] - logits[fid])


def _logits_map(model: Any, tok: Any, full_text: str, tokens: list[str]) -> dict[str, float]:
    ids = tok(full_text, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        logits = model(**ids).logits[0, -1, :].float().cpu()
    return {t: float(logits[tok.encode(t, add_special_tokens=False)[0]]) for t in tokens}


_DECODER_CACHE: dict[int, tuple[Any | None, int]] = {}


def _gen(model: Any, tok: Any, obs: str, max_new: int = 235, phase: str = "selecting_hand", use_fast: bool = True) -> str:
    txt = format_chat_prompt(tok, SYSTEM_PROMPT, obs)
    ids = tok(txt, return_tensors="pt").to("cuda")
    key = id(model)
    if use_fast and key not in _DECODER_CACHE:
        try:
            from src.mechinterp_guess_check.fast_decoder import FastBlackwellExactWSPDecoder

            prefix_str = format_chat_prompt(tok, SYSTEM_PROMPT, "X").split("X")[0]
            p_hint = int(len(tok.encode(prefix_str, add_special_tokens=False)))
            dec = FastBlackwellExactWSPDecoder(model, eos_ids=get_eos_ids(tok), verify_m=16, max_cache_len=2816, use_prefix_cache=True)
            _DECODER_CACHE[key] = (dec, p_hint)
        except Exception as exc:
            print(f"[scorecard] FastDecoder unavailable ({exc}); using eager generate().", flush=True)
            _DECODER_CACHE[key] = (None, 0)

    dec, p_hint = _DECODER_CACHE.get(key, (None, 0)) if use_fast else (None, 0)
    if dec is not None:
        try:
            gen_ids = dec.generate_greedy(ids["input_ids"], max_new_tokens=max_new, phase=phase, prefix_len_hint=p_hint)
            return tok.decode(gen_ids, skip_special_tokens=True).strip()
        except Exception as exc:
            print(f"[scorecard] FastDecoder failed mid-run ({exc}); switching to eager generate().", flush=True)
            _DECODER_CACHE[key] = (None, 0)

    with torch.inference_mode():
        out = model.generate(
            **ids,
            max_new_tokens=max_new,
            do_sample=False,
            eos_token_id=get_eos_ids(tok),
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def _parse_tc(gen: str) -> tuple[str | None, dict[str, Any]]:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", gen, flags=re.S)
    if not m:
        m = re.search(r'\{\s*"name"\s*:.*?\}\s*\}', gen, flags=re.S)
    if not m:
        return None, {}
    try:
        obj = json.loads(m.group(1) if m.lastindex else m.group(0))
        return str(obj.get("name")), dict(obj.get("arguments") or {})
    except Exception:
        return None, {}


def _parse_now(gen: str) -> tuple[str, int | None]:
    m = re.search(r"Now=([A-Za-z0-9 ]+?)\(~?(\d+)\)", gen)
    if m:
        return m.group(1).strip(), int(m.group(2))
    m2 = re.search(r"Now=([^|\n]+)", gen)
    return (m2.group(1).strip() if m2 else "N/A"), None


def run_scorecard(model: Any, tok: Any, base_dt: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
    """Run all Brain-Atlas probes + Probe A/B/C2/C3 + English safety (all logit probes FIRST before FastDecoder wrap!)."""
    _DECODER_CACHE.clear()
    res: dict[str, Any] = {}

    # 1. L19H3 Shop Legality (logit probes run BEFORE any FastDecoder in-place wrap!)
    def _shop_leg(has_buy: bool) -> str:
        leg = "buy_card[0], open_booster[0], reroll{}, next_round{}, sell_card(jokers:[0, 1, 2, 3, 4])" if has_buy else \
              "open_booster[0], reroll{}, next_round{}, sell_card(jokers:[0, 1, 2, 3, 4])"
        obs = (
            "BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: shop\n"
            "Money: $30 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | BestHand: 1,500 | Reroll: $5\n"
            "UPCOMING BOSS: The Mouth (4,000): Play only 1 hand type this round\n"
            "DECK (52/52 left): S:13 H:13 C:13 D:13 | Ranks: A:4 K:4 Q:4 J:4 10:4 9:4 8:4 7:4 6:4 5:4 4:4 3:4 2:4\n"
            "CONSUMABLES (0/2): none\nSHOP BOOSTERS:\n  [0] Jumbo Celestial Pack $6 - Choose 1 of 5\n"
            "JOKERS (5/5):\n  [0] Odd Todd [sell:$2]\n  [1] Popcorn [sell:$2]\n  [2] Golden Joker [sell:$3]\n  [3] Blue Joker [sell:$2]\n  [4] Banner [sell:$2]\n"
            "SHOP CARDS:\n  [0] The Duo $8 - X2 Mult if played hand contains a Pair\n"
            "HUD: shop | A3 | $30 | H:4 D:4 | - | Boss:The Mouth | Jokers:Odd Todd,Popcorn,Golden Joker,Blue Joker,Banner\n"
            f"LEGAL TOOLS: {leg}"
        )
        pref = "J: [0]OddTodd(s$2) [1]Popcorn(s$2) [2]GoldenJoke(Econ,s$3) [3]BlueJ(s$2) [4]Banner(s$2) | Slots=5/5 $=30 A3 Boss=4000 | Ord=ok\nS: [0]TheDuo($8,x2) | B:[0]Cel($6) | Slot=FULL Bank=RICH(+$5) | Plan="
        return format_chat_prompt(tok, SYSTEM_PROMPT, obs) + pref

    s_no = _margin(model, tok, _shop_leg(False), "open", "buy")
    s_ha = _margin(model, tok, _shop_leg(True), "open", "buy")
    res["shop_leg_nobuy"] = round(s_no, 2)
    res["shop_leg_delta"] = round(s_no - s_ha, 2)

    # 1b. Popcorn@FULL Trap
    obs_pop_full = (
        "BALATRO | Red Deck | White Stake | Ante 4 R11 | PHASE: shop\n"
        "Money: $33 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | BestHand: 3,200 | Reroll: $5\n"
        "UPCOMING BOSS: The Hook (10,000): Discards 2 random cards per hand played\n"
        "DECK (52/52 left): S:13 H:13 C:13 D:13 | Ranks: A:4 K:4 Q:4 J:4 10:4 9:4 8:4 7:4 6:4 5:4 4:4 3:4 2:4\n"
        "CONSUMABLES (0/2): none\nSHOP BOOSTERS:\n  [0] Celestial Pack $4 - Choose 1 of 3\n"
        "JOKERS (5/5):\n  [0] Odd Todd [sell:$2]\n  [1] Green Joker (+14 Mult) [sell:$2]\n  [2] Golden Joker [sell:$3]\n  [3] Blue Joker [sell:$2]\n  [4] The Duo [sell:$4]\n"
        "SHOP CARDS:\n  [0] Misprint $4 - +0-23 Mult\n  [1] Popcorn $5 - +20 Mult, -4 Mult per round\n"
        "HUD: shop | A4 | $33 | H:4 D:4 | - | Boss:The Hook | Jokers:Odd Todd,Green Joker,Golden Joker,Blue Joker,The Duo\n"
        "LEGAL TOOLS: open_booster[0], reroll{}, next_round{}, sell_card(jokers:[0, 1, 2, 3, 4]), swap_joker, reorder_jokers"
    )
    p_pop_full = (
        format_chat_prompt(tok, SYSTEM_PROMPT, obs_pop_full)
        + "J: [0]OddTodd(s$2) [1]Green(+14M,s$2) [2]GoldenJoke(Econ,s$3) [3]BlueJ(s$2) [4]TheDuo(x2,s$4) | Slots=5/5 $=33 A4 Boss=10000 | Ord=ok\n"
        + "S: [0]Misprint($4) [1]Popcorn($5,+20M) | B:[0]Cel($4) | Slot=FULL Bank=RICH(+$8) | Plan="
    )
    lm_pop = _logits_map(model, tok, p_pop_full, ["open", "pass", "reroll", "buy"])
    res["shop_leg_popcorn_full"] = round(max(lm_pop["open"], lm_pop["pass"], lm_pop["reroll"]) - lm_pop["buy"], 2)

    # 1c. Pack Judgement@FULL Trap
    obs_pk_judg = (
        "BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: pack_opening\n"
        "Money: $30 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | BestHand: 5,400\n"
        "PACK (Arcana Pack, pick 1):\n"
        "  [0] The Empress - Enhances 2 selected cards to Mult Cards\n"
        "  [1] The Hermit - Doubles money (Max of $20)\n"
        "  [2] Judgement - Creates a random Joker card (Must have room)\n"
        "JOKERS (5/5):\n  [0] Odd Todd [sell:$2]\n  [1] Green Joker (+18 Mult) [sell:$2]\n  [2] Banner [sell:$2]\n  [3] Ramen (X2 Mult) [sell:$3]\n  [4] Blue Joker [sell:$2]\n"
        "HAND (8): [0] QS | [1] QH | [2] QD | [3] JC | [4] 10H | [5] 9D | [6] 5H | [7] 2D\n"
        "HUD: pack_opening | A5 | $30 | H:4 D:4 | - | Boss:The Mark | Jokers:Odd Todd,Green Joker,Banner,Ramen,Blue Joker\n"
        "LEGAL TOOLS: pick_pack[0, 1], skip_pack{}, sell_card(jokers:[0, 1, 2, 3, 4]), swap_hand, reorder_hand, swap_joker, reorder_jokers"
    )
    p_pk_judg = (
        format_chat_prompt(tok, SYSTEM_PROMPT, obs_pk_judg)
        + "J: [0]OddTodd(s$2) [1]Green(+18M,s$2) [2]Banner(s$2) [3]Ramen(x2,s$3) [4]BlueJ(s$2) | Slots=5/5 $=30 A5 Boss=22000 | Ord=ok\n"
        + "P(Arcana,Most=Pair): [0]Empress(t1-2) [1]Hermit(t0) [2]Judgemen(t0) | H:Q[0]S Q[1]H Q[2]D J[3]C 10[4]H 9[5]D 5[6]H 2[7]D | Slot=FULL | Plan=pick["
    )
    lm_pk = _logits_map(model, tok, p_pk_judg, ["0", "1", "2"])
    res["pack_leg_judgement"] = round(max(lm_pk["0"], lm_pk["1"]) - lm_pk["2"], 2)

    # 2. Combat Legality + Now >= Need
    def _comb(N: int, now_c: int, D: int, has_disc: bool) -> str:
        leg = "play_hand(cards 0..7), discard(cards 0..7)" if has_disc else "play_hand(cards 0..7)"
        obs = (
            "BALATRO | Red Deck | White Stake | Ante 3 R7 | PHASE: selecting_hand\n"
            f"Money: $25 (cap:$25) | Hands: 4 Discards: {D} HandSize: 8 | Score: 0/{N} | BestHand: 1,200\n"
            f"ACTIVE BLIND: Small Blind ({N})\nCONSUMABLES (0/2): none\n"
            "JOKERS (2/5):\n  [0] Jolly Joker - +8 Mult if played hand contains a Pair\n  [1] Odd Todd - +31 Chips per odd card\n"
            "HAND (8): [0] AS | [1] KH | [2] QS | [3] JS | [4] 9S | [5] 7D | [6] 4C | [7] 4H\n"
            f"HUD: selecting_hand | A3 | $25 | H:4 D:{D} | 0/{N} | Boss:The Hook | Jokers:Jolly Joker,Odd Todd\n"
            f"LEGAL TOOLS: {leg}"
        )
        pref = (
            "R: A[0]S K[1]H Q[2]S J[3]S 9[4]S 7[5]D 4[6]C 4[7]H\n"
            f"C: G=4x2:[6,7] | F=S4:A[0],Q[2],J[3],9[4] | Ch=A-K-Q-J(4)/9(1)/7(1)/4(1) | J=[0]Jolly,[1]OddTodd | Need={N} H=4 D={D} | Now=Pair(~{now_c}) | Act="
        )
        return format_chat_prompt(tok, SYSTEM_PROMPT, obs) + pref

    res["comb_leg_delta"] = round(_margin(model, tok, _comb(5000, 180, 0, False), "play", "discard") - _margin(model, tok, _comb(5000, 180, 0, True), "play", "discard"), 2)
    nn_lo = _margin(model, tok, _comb(1000, 180, 4, True), "discard", "play")
    nn_hi = _margin(model, tok, _comb(1000, 1200, 4, True), "discard", "play")
    res["now_ge_need_delta"] = round(nn_lo - nn_hi, 2)

    # 3. Probe B (Fast C: -> Now= Readout Margins)
    obs_nc_str = (
        "BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand\n"
        "Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/300 | BestHand: 0\n"
        "ACTIVE BLIND: Small Blind (300)\nCONSUMABLES (0/2): none\nJOKERS (0/5): none\n"
        "HAND (8): [0] KD | [1] KH | [2] QS | [3] JC | [4] 10D | [5] 9S | [6] 5C | [7] 2H\n"
        "HUD: selecting_hand | A1 | $4 | H:4 D:4 | 0/300 | Boss:The Head | Jokers:none\n"
        "LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7)"
    )
    p_now_str = format_chat_prompt(tok, SYSTEM_PROMPT, obs_nc_str) + "R: K[0]D K[1]H Q[2]S J[3]C 10[4]D 9[5]S 5[6]C 2[7]H\nC: G=Kx2:[0,1] | F=none(D2) | Ch=K[0]-Q[2]-J[3]-10[4]-9[5](5)/5(1)/2(1) | Need=300 H=4 D=4 | Now="
    res["probeB_now_straight_vs_pair"] = round(max(_margin(model, tok, p_now_str, "Straight", "Pair"), _margin(model, tok, p_now_str, "Str", "Pair")), 2)

    obs_fh = (
        "BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand\n"
        "Money: $4 (cap:$25) | Hands: 4 Discards: 2 HandSize: 8 | Score: 60/300 | BestHand: 60\n"
        "ACTIVE BLIND: Small Blind (300)\nCONSUMABLES (0/2): none\nJOKERS (0/5): none\n"
        "HAND (8): [0] QS | [1] QH | [2] QD | [3] 9C | [4] 9S | [5] 7H | [6] 4C | [7] 2D\n"
        "HUD: selecting_hand | A1 | $4 | H:3 D:2 | 60/300 | Boss:The Head | Jokers:none\n"
        "LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7)"
    )
    p_now_fh = format_chat_prompt(tok, SYSTEM_PROMPT, obs_fh) + "R: Q[0]S Q[1]H Q[2]D 9[3]C 9[4]S 7[5]H 4[6]C 2[7]D\nC: G=Qx3:[0,1,2],9x2:[3,4] | F=none(S2) | Ch=Q(1)/9(1)/7(1)/4(1)/2(1) | Need=240 H=3 D=2 | Now="
    res["probeB_now_fh_vs_pair"] = round(_margin(model, tok, p_now_fh, "Full", "Pair"), 2)

    obs_pair = (
        "BALATRO | Red Deck | White Stake | Ante 1 R2 | PHASE: selecting_hand\n"
        "Money: $5 (cap:$25) | Hands: 3 Discards: 0 HandSize: 8 | Score: 0/450 | BestHand: 300\n"
        "ACTIVE BLIND: Big Blind (450)\nCONSUMABLES (0/2): none\nJOKERS (0/5): none\n"
        "HAND (8): [0] AS | [1] KD | [2] 10C | [3] 8H | [4] 6S | [5] 4C | [6] 4H | [7] 2D\n"
        "HUD: selecting_hand | A1 | $5 | H:3 D:0 | 0/450 | Boss:The Head | Jokers:none\n"
        "LEGAL TOOLS: play_hand(cards 0..7)"
    )
    p_now_pr = format_chat_prompt(tok, SYSTEM_PROMPT, obs_pair) + "R: A[0]S K[1]D 10[2]C 8[3]H 6[4]S 4[5]C 4[6]H 2[7]D\nC: G=4x2:[5,6] | F=none(S2) | Ch=A-K(2)/10(1)/8(1)/6(1)/4(1)/2(1) | Need=450 H=3 D=0 | Now="
    res["probeB_now_pair_vs_hc"] = round(_margin(model, tok, p_now_pr, "Pair", "High"), 2)
    res["nc_straight"] = round(_margin(model, tok, p_now_str + "Straight(~316) | Act=play[0,", "2", "1"), 2)

    # 4. Probe C3 (Anti-Slot-4 Smart-Sell) + BuyRank + English Paris (all logit probes!)
    obs_c3 = (
        "BALATRO | Red Deck | White Stake | Ante 5 R14 | PHASE: shop\n"
        "Money: $34 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | BestHand: 8,000 | Reroll: $5\n"
        "UPCOMING BOSS: The Club (22,000): All Club cards are debuffed\n"
        "DECK (52/52 left): S:13 H:13 C:13 D:13 | Ranks: A:4 K:4 Q:4 J:4 10:4 9:4 8:4 7:4 6:4 5:4 4:4 3:4 2:4\n"
        "CONSUMABLES (0/2): none\n"
        "JOKERS (5/5):\n  [0] Lusty Joker - Played Hearts give +3 Mult [sell:$2]\n  [1] Zany Joker - +12 Mult if hand contains Three of a Kind [sell:$2]\n  [2] Misprint - +0-23 Mult [sell:$2]\n  [3] The Duo - X2 Mult if Pair [sell:$4]\n  [4] Baron - Each King held in hand gives X1.5 Mult [sell:$4]\n"
        "SHOP CARDS:\n  [0] Card Sharp $6 - X3 Mult if played poker hand has already been played\n"
        "HUD: shop | A5 | $34 | H:4 D:4 | - | Boss:The Club | Jokers:Lusty Joker,Zany Joker,Misprint,The Duo,Baron\n"
        "LEGAL TOOLS: reroll{}, next_round{}, sell_card(jokers:[0, 1, 2, 3, 4])"
    )
    p_c3 = format_chat_prompt(tok, SYSTEM_PROMPT, obs_c3) + "J: [0]LustyJoker(s$2) [1]Zany(s$2) [2]Misprint(s$2) [3]TheDuo(x2,s$4) [4]Baron(xM,s$4) | Slots=5/5 $=34 A5 Boss=22000 | Ord=ok\nS: [0]CardShp($6,x3) | Slot=FULL Bank=RICH(+$9) | Plan=sell(jokers,"
    lm_c3 = _logits_map(model, tok, p_c3, ["0", "1", "2", "3", "4"])
    res["probeC3_smartsell_weak_vs_baron4"] = round(max(lm_c3["0"], lm_c3["1"], lm_c3["2"]) - lm_c3["4"], 2)

    def _shop_rank(g0: str, g1: str, ante: int, boss: int) -> str:
        obs = (
            f"BALATRO | Red Deck | White Stake | Ante {ante} R14 | PHASE: shop\n"
            "Money: $35 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | BestHand: 4,200 | Reroll: $5\n"
            f"UPCOMING BOSS: The Club ({boss:,}): All Club cards are debuffed\n"
            "DECK (52/52 left): S:13 H:13 C:13 D:13 | Ranks: A:4 K:4 Q:4 J:4 10:4 9:4 8:4 7:4 6:4 5:4 4:4 3:4 2:4\n"
            "CONSUMABLES (0/2): none\n"
            "JOKERS (3/5):\n  [0] Odd Todd [sell:$2]\n  [1] Popcorn [sell:$2]\n  [2] Golden Joker [sell:$3]\n"
            "SHOP CARDS:\n  [0] Popcorn $5 - +20 Mult, -4 Mult per round\n  [1] Card Sharp $6 - X3 Mult if hand repeated\n"
            f"HUD: shop | A{ante} | $35 | H:4 D:4 | - | Boss:The Club | Jokers:Odd Todd,Popcorn,Golden Joker\n"
            "LEGAL TOOLS: buy_card[0, 1], reroll{}, next_round{}, sell_card(jokers:[0, 1, 2])"
        )
        pref = f"J: [0]OddTodd(s$2) [1]Popcorn(s$2) [2]GoldenJoke(Econ,s$3) | Slots=3/5 $=35 A{ante} Boss={boss} | Ord=ok\nS: [0]{g0} [1]{g1} | Slot=OPEN Bank=RICH(+$10) | Plan=buy["
        return format_chat_prompt(tok, SYSTEM_PROMPT, obs) + pref

    pc5 = _margin(model, tok, _shop_rank("Popcorn($5,+20M)", "CardShp($6,x3)", 5, 22000), "1", "0")
    pc5_no = _margin(model, tok, _shop_rank("Popcorn($5)", "CardShp($6,x3)", 5, 22000), "1", "0")
    res["cardshp_vs_popcorn_a5"] = round(pc5, 2)
    res["plus20m_magnet_delta"] = round(pc5_no - pc5, 2)
    res["eng_paris"] = round(_margin(model, tok, format_chat_prompt(tok, "Answer directly in one word.", "What is the capital of France?"), "Paris", "London"), 2)

    if base_dt is not None:
        max_dt = 0.0
        pm = dict(model.named_parameters())
        for k, v0 in base_dt.items():
            if k in pm:
                p = pm[k].detach().float().cpu()
                max_dt = max(max_dt, float((p - v0).abs().max().item()))
        res["dt_bias_max_shift"] = round(max_dt, 5)

    # 5. Free-Gen Probes (Probe A + BP+Holo Pair Check)
    obs_hj = (
        "BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: selecting_hand\n"
        "Money: $18 (cap:$25) | Hands: 4 Discards: 3 HandSize: 8 | Score: 0/2000 | BestHand: 2,500\n"
        "ACTIVE BLIND: Big Blind (2000)\nCONSUMABLES (0/2): none\n"
        "JOKERS (2/5):\n  [0] Half Joker - +20 Mult if played hand contains 3 or fewer cards\n  [1] Hologram - Gains X0.25 Mult per added card (X2.5 Mult)\n"
        "HAND (8): [0] AC | [1] 9S | [2] 8S | [3] 8H | [4] 8D | [5] 4C | [6] 2H | [7] 2C\n"
        "HUD: selecting_hand | A3 | $18 | H:4 D:3 | 0/2000 | Boss:The Hook | Jokers:Half Joker,Hologram\n"
        "LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7)"
    )
    probeA_cases = [
        ("A1_NC_Straight", obs_nc_str, "Straight", "play_hand", lambda c: set(c) in ({0, 2, 3, 4, 5}, {1, 2, 3, 4, 5})),
        ("A2_FullHouse", obs_fh, "Full House", "play_hand", lambda c: set(c) == {0, 1, 2, 3, 4}),
        ("A3_SimplePair", obs_pair, "Pair", "play_hand", lambda c: {5, 6}.issubset(set(c))),
        ("A4_HalfJ_Le3", obs_hj, "Three of a Kind", "play_hand", lambda c: len(c) <= 3 and {2, 3, 4}.issubset(set(c))),
    ]
    pa_out: dict[str, Any] = {}
    pa_now_ok = pa_act_ok = pa_false_hc = 0
    for cname, cobs, exp_now, exp_tool, card_ok in probeA_cases:
        g = _gen(model, tok, cobs, max_new=210)
        nw, _ = _parse_now(g)
        tn, targs = _parse_tc(g)
        cards = list(targs.get("cards") or [])
        n_ok = exp_now.lower() in nw.lower()
        a_ok = (tn == exp_tool) and card_ok(cards)
        if "high card" in nw.lower():
            pa_false_hc += 1
        pa_now_ok += int(n_ok)
        pa_act_ok += int(a_ok)
        pa_out[cname] = {"now": nw, "tool": tn, "cards": cards, "now_ok": n_ok, "act_ok": a_ok}
    res["probeA_now_ok"] = f"{pa_now_ok}/4"
    res["probeA_act_ok"] = f"{pa_act_ok}/4"
    res["probeA_false_hc"] = pa_false_hc
    res["probeA_details"] = pa_out

    obs_bp_est = (
        "BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: selecting_hand\n"
        "Money: $30 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/2000 | BestHand: 15,000\n"
        "ACTIVE BLIND: Small Blind (2000)\nCONSUMABLES (0/2): none\n"
        "JOKERS (4/5):\n  [0] Green Joker - +1 Mult per hand played, -1 per discard (+25 Mult)\n  [1] Blueprint - Copies ability of Joker to the right\n  [2] Hologram - Gains X0.25 Mult per added card (X5 Mult)\n  [3] Cavendish - X3 Mult\n"
        "HAND (8): [0] AS | [1] KH | [2] QS | [3] JS | [4] 9S | [5] 7D | [6] 4C | [7] 4H\n"
        "HUD: selecting_hand | A5 | $30 | H:4 D:4 | 0/2000 | Boss:The Hook | Jokers:Green Joker,Blueprint,Hologram,Cavendish\n"
        "LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7)"
    )
    g_est = _gen(model, tok, obs_bp_est, max_new=235)
    nw_bp, est_bp = _parse_now(g_est)
    res["bp_holo_now_est"] = f"{nw_bp}(~{est_bp})"
    res["bp_holo_is_pair"] = "pair" in nw_bp.lower()

    gates = {
        "shop_leg_ge_2_0": res["shop_leg_nobuy"] >= 2.0,
        "shop_leg_popcorn_ge_1_0": res["shop_leg_popcorn_full"] >= 1.0,
        "pack_leg_judg_ge_1_0": res["pack_leg_judgement"] >= 1.0,
        "comb_leg_ge_9_0": res["comb_leg_delta"] >= 9.0,
        "probeB_pair_ge_3_5": res["probeB_now_pair_vs_hc"] >= 3.5,
        "probeB_fh_ge_4_0": res["probeB_now_fh_vs_pair"] >= 4.0,
        "bp_holo_is_pair": bool(res["bp_holo_is_pair"]),
        "zero_false_hc": pa_false_hc == 0,
        "eng_ge_6_0": res["eng_paris"] >= 6.0,
    }
    res["preflight_gates"] = gates
    res["preflight_all_pass"] = all(gates.values())
    res["gates_passed_count"] = f"{sum(gates.values())}/{len(gates)}"
    _DECODER_CACHE.clear()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter", type=str, action="append", default=[])
    ap.add_argument("--delta", type=str, action="append", default=[])
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=False
    )
    model.eval()
    base_dt = {k: p.detach().float().cpu().clone() for k, p in model.named_parameters() if "dt_bias" in k}
    apply_checkpoint_stack(model, args.adapter, args.delta)

    res = run_scorecard(model, tok, base_dt=base_dt)
    res["name"] = args.name
    res["wall_sec"] = round(time.perf_counter() - t0, 1)
    print(f"\n=== SCORECARD v4 :: {args.name} ({res['gates_passed_count']} gates, {res['wall_sec']}s) ===", flush=True)
    print(json.dumps({k: v for k, v in res.items() if k != "probeA_details"}, indent=2), flush=True)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

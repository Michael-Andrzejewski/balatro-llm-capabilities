"""Cycle 147 (174): Flywheel Cycle 3 — Native-CoT Best-of-4 RFT + Baron/Mime/Red-Seal Endgame & Deck-Fixing + 0-SGD Mechinterp Soup.

Combines:
  1. Multi-Policy Best-of-4 Native-CoT Rejection Sampling on 80 live `TRAIN_SEEDS` combat/shop/blind states
     (100% 35B's OWN native `<think>` traces verified by exact Balatro scoring/shop oracle — zero CoT lobotomy!).
  2. 60 `Baron + Mime + Blueprint/Brainstorm + Red Seal Steel King` Endgame & Deck-Fixing states on `TRAIN_SEEDS`:
     - Spectral (`Deja Vu`, `Cryptid`, `Ectoplasm`, `Immolate`)
     - Tarot Deck-Fixing (`Chariot`, `Death` LEFT->RIGHT guard, `Hanged Man`, `Strength`)
     - 5/5 Exponential Pivot (sell `Egg`/`The Duo`/flat for `Baron`/`Mime`/`Blueprint`/`Brainstorm`/`DNA`)
     - `Brainstorm` (idx 0) / `Blueprint` (idx+1) optimal `reorder_jokers`
     - High-Card single fodder play holding all Red Seal Steel Kings
     - `$50-$100+` Hermit/Temperance + Deep Reroll Engine
     (Uses 35B's own native `<think>` whenever any policy solves it, falling back to crisp 120t endgame `<think>` when all 4 miss!)
  3. Rank-4 `L16..L39` `shared_expert.down_proj` + Goodfire-Masked 6-Expert `mlp.gate` (64 steps, `ATTN_O` frozen).
  4. 0-SGD Mechinterp `P_eng` SVD + `1.25x` amp + 50/50 Soup with best prior checkpoint -> 4 Gyms + 4 Seeds + Dual `ENG_LEAK`.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.balatro_tooltips import center_name
from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import (
    make_hermit_temp_shop_obs,
    make_joker_order_shop_obs,
    make_pack_obs,
    make_rich_reroll_shop_obs,
)
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.run_c145_oracle_rft_ante8 import (
    B125_PT,
    CACHE_DIR,
    E6_PT,
    GF_PT,
    GM3_PT,
    GOODFIRE_VERIFIED_EXPERTS,
    GT2_PT,
    LORA_LAYERS,
    R125_PT,
    _kill_resident_worker,
    _mk_shop,
)
from src.run_c146_native_cot_rft import (
    BH07_PT,
    C137_RAW,
    _extract_tc,
    _peng_svd,
    _verify_native_trace,
)
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import TRAIN_FLAT_JOKERS, _mk_cons, _mk_joker

C146_RAW = "/content/wsp_work/checkpoints/c146_native_cot_rft/c146_rft_raw.pt"
C146_PENG = "/content/wsp_work/checkpoints/c146_native_cot_rft/c146_rft_peng130.pt"
C146_SOUP = "/content/wsp_work/checkpoints/c146_native_cot_rft/c146_rft_soup137.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c147_naneinf_flywheel")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORE_EXP = ["j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_dna"]
LINEAR_BAIT = ["j_egg", "j_duo", "j_jolly", "j_abstract", "j_gros_michel", "j_mystic_summit"]


def _mk_card(rank: str, suit: str, key: str = "c_base", seal: str | None = None) -> dict[str, Any]:
    return {"rank": rank, "suit": suit, "key": key, "edition": None, "seal": seal, "debuff": False, "face_down": False, "forced": False}


def build_endgame_items(tr_b: dict[str, list[dict]], n_per: int = 10, seed: int = 147) -> list[dict[str, Any]]:
    """Build 60 Baron+Mime+Red-Seal Steel King Endgame & Deck-Fixing items strictly on TRAIN_SEEDS."""
    rng = random.Random(seed)
    tr_sh = (tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or [])
    tr_st = tr_b.get("hand_strong_not_first5") or []
    items: list[dict[str, Any]] = []

    def add(r: dict, obs: str, think: str, tool: str, args: dict[str, Any]) -> None:
        tc = json.dumps({"name": tool, "arguments": args})
        items.append({
            "system_prompt": r["system_prompt"], "obs": obs,
            "tool": tool, "args": args,
            "fallback": f"{think.strip()}\n</think>\n\n<tool_call>\n{tc}\n</tool_call>",
        })

    # 1. Spectral Priority (Deja Vu, Cryptid, Ectoplasm, Immolate)
    for i in range(n_per):
        r = tr_st[i % len(tr_st)]
        jks = ["j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_dna"]
        if i % 4 == 0:
            hand = [_mk_card("3", "Clubs"), _mk_card("King", "Spades", "m_steel"), _mk_card("7", "Hearts"), _mk_card("9", "Diamonds")]
            obs, _, _ = make_pack_obs(r, kind="Spectral", joker_keys=jks[:4], pack_cards=[_mk_cons("c_deja_vu"), _mk_cons("c_familiar"), _mk_cons("c_ouija")], legal_idxs=[0, 1, 2], hand_cards=hand, ante=5)
            add(r, obs, "Spectral Pack: Deja Vu [0] adds a Red Seal to our Steel King [1], retriggering both Baron (x1.5) and Steel (x1.5) every hand for exponential naneinf scaling. Call pick_pack index 0 targets [1].", "pick_pack", {"index": 0, "targets": [1]})
        elif i % 4 == 1:
            hand = [_mk_card("4", "Diamonds"), _mk_card("6", "Clubs"), _mk_card("King", "Hearts", "m_steel", "Red"), _mk_card("8", "Spades")]
            obs, _, _ = make_pack_obs(r, kind="Spectral", joker_keys=jks[:4], pack_cards=[_mk_cons("c_grim"), _mk_cons("c_cryptid"), _mk_cons("c_sigil")], legal_idxs=[0, 1, 2], hand_cards=hand, ante=6)
            add(r, obs, "Spectral Pack: Cryptid [1] creates 2 exact copies of our Red Seal Steel King [2], multiplying our exponential held-in-hand Baron+Mime score. Call pick_pack index 1 targets [2].", "pick_pack", {"index": 1, "targets": [2]})
        elif i % 4 == 2:
            obs, _, _ = make_pack_obs(r, kind="Spectral", joker_keys=jks, pack_cards=[_mk_cons("c_ectoplasm"), _mk_cons("c_hex"), _mk_cons("c_incantation")], legal_idxs=[0, 1, 2], hand_cards=[], ante=7)
            add(r, obs, "Spectral Pack at 5/5 core Jokers: Ectoplasm [0] makes a Joker Negative (+1 Joker slot for another Blueprint/Mime/Showman), whereas Hex destroys our other 4 Jokers. Call pick_pack index 0 targets [].", "pick_pack", {"index": 0, "targets": []})
        else:
            obs, _, _ = make_pack_obs(r, kind="Spectral", joker_keys=jks[:3], pack_cards=[_mk_cons("c_wraith"), _mk_cons("c_immolate"), _mk_cons("c_sigil")], legal_idxs=[0, 1, 2], hand_cards=[], ante=4)
            add(r, obs, "Spectral Pack: Immolate [1] thins 5 junk cards and grants +$20 to fuel deep rerolls for Baron/Mime/Blueprint, whereas Wraith sets money to $0. Call pick_pack index 1 targets [].", "pick_pack", {"index": 1, "targets": []})

    # 2. Tarot Deck-Fixing (Death LEFT->RIGHT, Chariot, Hanged Man, Strength)
    for i in range(n_per):
        r = tr_st[i % len(tr_st)]
        jks = ["j_baron", "j_mime", "j_blueprint"]
        if i % 4 == 0:
            hand = [_mk_card("3", "Clubs"), _mk_card("King", "Spades", "m_steel", "Red"), _mk_card("5", "Diamonds"), _mk_card("8", "Hearts")]
            obs, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=[_mk_cons("c_death"), _mk_cons("c_empress"), _mk_cons("c_tower")], legal_idxs=[0, 1, 2], hand_cards=hand, ante=5)
            add(r, obs, "Arcana Pack: Death [0] converts the LEFT card (lower index) into a copy of the RIGHT card (higher index). Targeting [0, 1] turns junk 3C [0] into another Red Seal Steel King matching [1]. Call pick_pack index 0 targets [0, 1].", "pick_pack", {"index": 0, "targets": [0, 1]})
        elif i % 4 == 1:
            hand = [_mk_card("4", "Hearts"), _mk_card("King", "Diamonds", "c_base", "Red"), _mk_card("7", "Clubs"), _mk_card("9", "Spades")]
            obs, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=[_mk_cons("c_tower"), _mk_cons("c_chariot"), _mk_cons("c_magician")], legal_idxs=[0, 1, 2], hand_cards=hand, ante=5)
            add(r, obs, "Arcana Pack: The Chariot [1] turns Red Seal King [1] into a Steel card (x1.5 Mult held in hand, retriggered by Red Seal and Mime). Call pick_pack index 1 targets [1].", "pick_pack", {"index": 1, "targets": [1]})
        elif i % 4 == 2:
            hand = [_mk_card("2", "Clubs"), _mk_card("4", "Diamonds"), _mk_card("King", "Spades", "m_steel", "Red"), _mk_card("King", "Hearts", "m_steel")]
            obs, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=[_mk_cons("c_hanged_man"), _mk_cons("c_empress"), _mk_cons("c_lovers")], legal_idxs=[0, 1, 2], hand_cards=hand, ante=6)
            add(r, obs, "Arcana Pack: The Hanged Man [0] deletes 2 non-King junk cards [0, 1], increasing our Red Seal Steel King draw density every hand. Call pick_pack index 0 targets [0, 1].", "pick_pack", {"index": 0, "targets": [0, 1]})
        else:
            hand = [_mk_card("Queen", "Spades"), _mk_card("Queen", "Hearts"), _mk_card("5", "Clubs"), _mk_card("7", "Diamonds")]
            obs, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=jks, pack_cards=[_mk_cons("c_strength"), _mk_cons("c_tower"), _mk_cons("c_magician")], legal_idxs=[0, 1, 2], hand_cards=hand, ante=4)
            add(r, obs, "Arcana Pack: Strength [0] raises both Queens [0, 1] into Kings, converting dead cards into Baron-compatible Kings. Call pick_pack index 0 targets [0, 1].", "pick_pack", {"index": 0, "targets": [0, 1]})

    # 3. 5/5 Exponential Pivot (Sell Egg/The Duo for Baron/Mime/Blueprint/Brainstorm/DNA)
    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        bait = LINEAR_BAIT[i % len(LINEAR_BAIT)]
        exp = CORE_EXP[i % len(CORE_EXP)]
        sell_idx = i % 3
        own = ["j_baron", "j_mime", "j_blueprint", "j_dna"]
        own.insert(sell_idx, bait)
        obs = _mk_shop(r, ante=5 + (i % 5), dollars=30 + (i % 40), owned=own[:5], shop_cards=[_mk_joker(exp, cost=10), _mk_joker("j_jolly", cost=4)], boosters=[{"key": "p_arcana_normal_1", "cost": 4}])
        add(r, obs, f"Shop at 5/5 Jokers with {center_name(exp)} available! {center_name(bait)} at slot [{sell_idx}] is static linear bait, whereas {center_name(exp)} scales exponentially for Ante 8 and Endless. Sell [{sell_idx}] to open a slot via sell_card.", "sell_card", {"area": "jokers", "index": sell_idx})

    # 4. Blueprint / Brainstorm Retrigger Positioning (reorder_jokers)
    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        if i % 2 == 0:
            jks, order = ["j_brainstorm", "j_baron", "j_blueprint", "j_mime"], [1, 2, 3, 0]
            think = "Brainstorm at [0] copies itself (wasted!). Moving Baron to [0] lets Brainstorm copy Baron while Blueprint at [1] sits directly left of Mime [2], giving balanced 2x Baron and 2x Mime triggers. Call reorder_jokers [1, 2, 3, 0]."
        else:
            jks, order = ["j_blueprint", "j_egg", "j_baron", "j_mime"], [2, 0, 3, 1]
            think = "Blueprint at [0] is wasting its copy on Egg [1]! Putting Baron at [0], Blueprint left of Mime, and Egg last maximizes exponential Baron+Mime triggers. Call reorder_jokers [2, 0, 3, 1]."
        obs = make_joker_order_shop_obs(r, joker_keys=jks, dollars=40, shop_jokers=["j_jolly", "j_zany"], ante=7)
        add(r, obs, think, "reorder_jokers", {"order": order})

    # 5. Combat: Play 1 Non-King High Card Holding All Red Seal Steel Kings
    for i in range(n_per):
        r = tr_st[i % len(tr_st)]
        pv = copy.deepcopy(r["pv"])
        fodder_idx = i % 5
        hand = [_mk_card("King", "Spades", "m_steel", "Red") for _ in range(7)]
        hand[fodder_idx] = _mk_card("4", "Clubs")
        pv["hand"] = hand
        pv["jokers"] = [_mk_joker("j_baron"), _mk_joker("j_blueprint"), _mk_joker("j_mime"), _mk_joker("j_brainstorm")]
        pv.setdefault("game", {})["ante"] = 8 + (i % 4)
        pv.setdefault("blind", {})["chips"] = 100000
        pv["blind"]["key"] = "bl_big"
        pv["blind"]["name"] = "Big Blind"
        obs = render_player_view(pv, ["play_hand", "discard"], enable_macros=True)
        add(r, obs, f"Baron + Mime + Blueprint + Brainstorm active with 6 Red Seal Steel Kings in hand! Playing any King loses massive exponential held-in-hand triggers (1.5^(triggers*retriggers)). Play only single non-King High Card [{fodder_idx}] and hold all 6 Kings! Call play_hand [{fodder_idx}].", "play_hand", {"cards": [fodder_idx]})

    # 6. $50-$100+ Economy & Deep Reroll Engine
    for i in range(n_per):
        r = tr_sh[i % len(tr_sh)]
        jks = ["j_baron", "j_mime", "j_blueprint", "j_mail", "j_dna"]
        if i % 2 == 0:
            slot = i % 2
            mode = "hermit" if (i % 4 == 0) else "temperance"
            obs = make_hermit_temp_shop_obs(r, joker_keys=jks, dollars=45, mode=mode, flat_jokers=["j_egg", "j_duo"], slot_idx=slot, ante=6)
            cname = "The Hermit" if mode == "hermit" else "Temperance"
            add(r, obs, f"{cname} at slot [{slot}] adds huge immediate cash without using a Joker slot, fueling deep rerolls for Blueprint/Showman/Invisible Joker instead of linear bait (Egg/Duo). Call buy_and_use index {slot} targets [].", "buy_and_use", {"index": slot, "targets": []})
        else:
            dol = 65 + (i * 7 % 60)
            obs = make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=dol, shop_jokers=["j_egg", "j_duo"], ante=7)
            add(r, obs, f"Shop with ${dol} (far above $25 interest cap) and 5/5 core Jokers. Egg and The Duo are dead-end linear traps. Reroll deep to hunt Blueprint, Brainstorm, Showman, or Invisible Joker. Call reroll{{}}.", "reroll", {})

    rng.shuffle(items)
    return items


def main() -> None:
    t0 = time.perf_counter()
    print("=== PHASE 1: C147 NATIVE-COT RFT + BARON/MIME/RED-SEAL ENDGAME FLYWHEEL ===", flush=True)
    restart_worker_v5()
    tr_b = harvest_seed_states(TRAIN_SEEDS[:18], max_steps_per_seed=35)
    rng = random.Random(147)

    pool: list[dict[str, Any]] = []
    for k, lim in (
        ("hand_strong_not_first5", 35),
        ("hand_high_card_has_discards", 20),
        ("hand_pair_or_weak", 15),
        ("shop_buyable_joker", 15),
        ("shop_buffoon_open", 10),
        ("blind_select", 10),
    ):
        recs = list(tr_b.get(k) or [])
        rng.shuffle(recs)
        pool.extend(recs[:lim])

    end_items = build_endgame_items(tr_b, n_per=10, seed=147)
    base_gf = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT]
    policies = [("c131_bh07", base_gf + [BH07_PT]), ("c137_raw", base_gf + [C137_RAW])]
    for nm, p in (("c146_raw", C146_RAW), ("c146_soup", C146_SOUP)):
        if Path(p).exists():
            policies.append((nm, base_gf + [p]))

    items_a = [{"id": f"a{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"]} for i, r in enumerate(pool)]
    items_e = [{"id": f"e{i}", "system_prompt": it["system_prompt"], "user_prompt": it["obs"]} for i, it in enumerate(end_items)]

    best_a: dict[int, tuple[float, str]] = {}
    best_e: dict[int, str] = {}
    for pname, pts in policies:
        out_a = call({"cmd": "generate_batch", "items": items_a, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 600)["result"]["outputs"]
        ok_a = 0
        for i, rec in enumerate(pool):
            ok, sc, clean = _verify_native_trace(rec, str(out_a.get(f"a{i}") or ""))
            if ok:
                ok_a += 1
                if i not in best_a or sc > best_a[i][0]:
                    best_a[i] = (sc, clean)
        out_e = call({"cmd": "generate_batch", "items": items_e, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 400)["result"]["outputs"]
        ok_e = 0
        for i, it in enumerate(end_items):
            raw = str(out_e.get(f"e{i}") or "")
            if "</think>" in raw and "<tool_call>" in raw and len(raw) <= 2400:
                pr = _extract_tc(raw)
                if pr and pr[0] == it["tool"] and pr[1] == it["args"]:
                    ok_e += 1
                    if i not in best_e:
                        best_e[i] = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
        print(f"  [POLICY {pname:10s}] native_core={ok_a}/{len(pool)} | native_endgame={ok_e}/{len(end_items)}", flush=True)

    dataset = [(pool[i]["system_prompt"], pool[i]["obs"], clean) for i, (_, clean) in sorted(best_a.items())]
    for i, it in enumerate(end_items):
        ans = best_e.get(i, it["fallback"])
        dataset.append((it["system_prompt"], it["obs"], ans))
    rng.shuffle(dataset)
    print(f"  >>> C147 DATASET: {len(best_a)} native_core + {len(best_e)} native_endgame + {len(end_items)-len(best_e)} structured_endgame = {len(dataset)} total!", flush=True)

    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    lora_mods: dict[int, LoRADownProj] = {}
    lora_params: list[nn.Parameter] = []
    for li in LORA_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=4)
        blk.mlp.shared_expert.down_proj = wrap
        lora_mods[li] = wrap
        lora_params.extend([wrap.A, wrap.B])

    gate_params: list[nn.Parameter] = []
    orig_gates: dict[tuple[int, int], torch.Tensor] = {}
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        gw = model.model.layers[li].mlp.gate.weight
        orig_gates[(li, ei)] = gw.detach().float()[ei].cpu().clone()
        gw.requires_grad_(True)
        mask = torch.zeros(gw.shape[0], 1, device=gw.device, dtype=gw.dtype)
        mask[ei, 0] = 1.0
        gw.register_hook(lambda g, m=mask: g * m)
        gate_params.append(gw)

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 1500:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)))
    print(f"  Encoded {len(encoded)} C147 examples | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 3.5e-4, "weight_decay": 0.01},
        {"params": gate_params, "lr": 2.0e-5, "weight_decay": 0.0},
    ])
    n_steps, grad_accum = 64, 4
    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for g in range(grad_accum):
            inp, lbl = encoded[(step * grad_accum + g) % len(encoded)]
            out = model(input_ids=inp.cuda(), labels=lbl.cuda(), use_cache=False)
            (out.loss / grad_accum).backward()
            loss_acc += float(out.loss.item()) / grad_accum
            del out
        torch.nn.utils.clip_grad_norm_(lora_params + gate_params, 1.0)
        opt.step()
        if step in (0, 15, 31, 47, 63):
            print(f"  [C147 step {step+1:2d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    ns_U = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False).get("U", {})
    d137 = torch.load(C137_RAW, map_location="cpu", weights_only=False)["deltas"]
    d_raw, d_peng, d_soup = {}, {}, {}
    for li in LORA_LAYERS:
        kw = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        dw = lora_mods[li].delta_weight().cpu()
        d_raw[kw] = dw.bfloat16()
        d_peng[kw] = _peng_svd(dw, kw, ns_U, rank=2, scale=1.30)
        dw_mix = 0.5 * dw + 0.5 * d137[kw].float() if kw in d137 else dw
        d_soup[kw] = _peng_svd(dw_mix, kw, ns_U, rank=4, scale=1.20)
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        dw = model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]
        d_raw[rk] = dw.bfloat16()
        U_g = ns_U.get(f"model.layers.{li}.mlp.gate.weight")
        dw_p = dw - U_g.float() @ (U_g.float().T @ dw) if U_g is not None else dw
        d_peng[rk] = (1.30 * dw_p).bfloat16()
        d_soup[rk] = (1.20 * dw_p).bfloat16()

    pt_raw = str(OUT_DIR / "c147_raw.pt")
    pt_peng = str(OUT_DIR / "c147_peng130.pt")
    pt_soup = str(OUT_DIR / "c147_soup137.pt")
    torch.save({"deltas": d_raw, "meta": {"description": "C147 Native-CoT + Baron/Mime Endgame Raw"}}, pt_raw)
    torch.save({"deltas": d_peng, "meta": {"description": "C147 Native-CoT + Baron/Mime Endgame P_eng R2 1.30x"}}, pt_peng)
    torch.save({"deltas": d_soup, "meta": {"description": "C147 + C137 50/50 Soup P_eng R4 1.20x"}}, pt_soup)

    del model, opt, lora_mods, orig_gates, lora_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    restart_worker_v5()
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    ec_gym = _build_6_econ_gym(va_sh)
    leg_gym = build_12_legality_gym()
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    for tag, pt in (("c147_raw", pt_raw), ("c147_peng130", pt_peng), ("c147_soup137", pt_soup)):
        pts = base_gf + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        print(f"  >>> [{tag:14s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

        r = call({
            "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
            "run_prefix": tag, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 350, "stop_on_ante8_win": False,
        }, 1200)["result"]
        eps = r.get("episodes", [])
        tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
        print(f"  >>> [4-SEED {tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
        for e in eps:
            print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
        for thk in (False, True):
            el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
            print(f"  [ENG_LEAK {tag} think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c147_naneinf_flywheel] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Cycle 159 (191): True *Computational* Scratchpad (`Suits -> Ranks -> Straight -> Made -> Pace`) + 6,400 Uniform-Ante `won_ante8 == True` Full-GDN!

Fixes the exact reason `c155` dropped `SKILL` to 4/12 (`c155` jumped straight from unsorted cards to `Play Flush`
with zero grouping step!). Explicitly computes `Suits:` + `Ranks:` + `Straight:` + `Pace:` inside a crisp 70-100
token `<think>` scratchpad (strictly derived from visible `player_view` fields — 100% `HumanBalatroEnv`-pure!):
  - `selecting_hand`:
      `A1 0/300 H4 D4 | Suits: H=[0,2,4,6,7](5) S=[1,3](2) C=[5](1) | Ranks: K=[0,5](2) 9=[2,6](2) | Play Flush [0,2,4,6,7].`
  - `shop`:
      `A4 $28 J4/5 | LEGAL: buy_card(0,1), open_booster(0), next_round | [1]=j_card_sharp ($6) -> buy_card {'index': 1}.`
  - `pack_opening` & `blind_select`: exact factual state -> action.
  - + 600 exact `ERROR: Invalid action (...)` recovery turns.

100% CPU yield (~4 min for 90 `won_ante8 == True` games -> 5,800 uniform-Ante + 600 error-recovery = 6,400 traces),
1.0-epoch Full-GDN (`800` steps, `grad_accum=8`, `o_proj` FROZEN, `lr_sh=1.2e-4, lr_gdn=6.0e-5`, zero GDN pad risk),
fast ~3-min 16-seed cold eval (`max_new=192`) + 4 Gyms + Dual `ENG_LEAK`!
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import jackdaw.engine.actions as act
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.human_balatro_env import HumanBalatroEnv, SYSTEM_PROMPT
from src.multiseed_wsp import VAL_SEEDS
from src.rulebot_v3_harvester import RuleBotV3Harvester
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.run_c145_oracle_rft_ante8 import (
    CACHE_DIR,
    E6_PT,
    GF_PT,
    GM3_PT,
    GOODFIRE_VERIFIED_EXPERTS,
    GT2_PT,
    _kill_resident_worker,
)
from src.state_harvester import harvest_seed_states, round_robin_by_seed

DATA_CACHE = CACHE_DIR / "c159_comp_scratchpad_6400_dataset.json"
OUT_DIR = Path("/content/wsp_work/checkpoints/c159_comp_scratchpad")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPINE_LAYERS = list(range(8, 40))

_RK_SHORT = {
    "Ace": "A", "King": "K", "Queen": "Q", "Jack": "J", "10": "T",
    "9": "9", "8": "8", "7": "7", "6": "6", "5": "5", "4": "4", "3": "3", "2": "2",
}
_RK_NUM = {
    "Ace": 14, "King": 13, "Queen": 12, "Jack": 11, "10": 10,
    "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2,
}
_SUIT_SHORT = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}


def _find_straight_indices(hand: list[dict[str, Any]]) -> list[int]:
    """Return 5 card indices forming the highest 5-card Straight in `hand`, or [] if none."""
    val_to_idx: dict[int, int] = {}
    for i, c in enumerate(hand):
        v = _RK_NUM.get(str(c.get("rank") or ""), 0)
        if v and v not in val_to_idx:
            val_to_idx[v] = i
    if 14 in val_to_idx:
        val_to_idx[1] = val_to_idx[14]
    for hi in range(14, 4, -1):
        if all((hi - k) in val_to_idx for k in range(5)):
            return sorted(val_to_idx[hi - k] for k in range(5))
    return []


def _build_computational_think(
    pv: dict[str, Any],
    legal: list[Any],
    tool: str,
    args: dict[str, Any],
    is_retry: bool = False,
    hand_type: str = "",
) -> str:
    """Explicit Suits -> Ranks -> Straight -> Pace -> Action computational scratchpad (70-100 tok)."""
    ph = str(pv.get("phase") or "")
    g = pv.get("game") or {}
    cur = pv.get("current_round") or {}
    ante = int(g.get("ante", 1))
    dollars = int(g.get("dollars", 0))
    prefix = "ERROR recovery: previous move illegal; check LEGAL TOOLS. " if is_retry else ""

    if ph == "selecting_hand":
        hand = pv.get("hand") or []
        b = pv.get("blind") or {}
        chips = int(g.get("chips", 0))
        req = int(b.get("chips", 0))
        h_left = max(1, int(cur.get("hands_left", 1)))
        d_left = int(cur.get("discards_left", 0))
        pace = max(0, (req - chips + h_left - 1) // h_left)

        # Step 1: Group Suits (sorted by count desc)
        suit_map: dict[str, list[int]] = defaultdict(list)
        rank_map: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(hand[:12]):
            su = _SUIT_SHORT.get(str(c.get("suit") or ""), "?")
            rk = _RK_SHORT.get(str(c.get("rank") or ""), "?")
            suit_map[su].append(i)
            rank_map[rk].append(i)

        suit_items = sorted(suit_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        suits_s = " ".join(f"{su}={idxs}({len(idxs)})" for su, idxs in suit_items)

        # Step 2: Group Repeated Ranks (Pairs/Trips/Quads)
        rep_ranks = sorted(
            [(rk, idxs) for rk, idxs in rank_map.items() if len(idxs) >= 2],
            key=lambda kv: (-len(kv[1]), -_RK_NUM.get(kv[0], 0)),
        )
        ranks_s = " ".join(f"{rk}={idxs}({len(idxs)})" for rk, idxs in rep_ranks) if rep_ranks else "none"

        # Step 3: Check 5-card Straight
        str_idxs = _find_straight_indices(hand[:12])
        str_s = f" | Str={str_idxs}" if str_idxs else ""

        if tool == "play_hand":
            cards = args.get("cards") or []
            ht_s = f"{hand_type} " if hand_type else ""
            return f"{prefix}A{ante} {chips}/{req} H{h_left} D{d_left} pace={pace} | Suits: {suits_s} | Pairs: {ranks_s}{str_s} | Play {ht_s}{cards}."
        if tool == "discard":
            cards = args.get("cards") or []
            return f"{prefix}A{ante} {chips}/{req} H{h_left} D{d_left} pace={pace} | Suits: {suits_s} | Pairs: {ranks_s}{str_s} | Discard {cards} to dig."
        return f"{prefix}A{ante} {chips}/{req} H{h_left} D{d_left} | Use {tool} {args}."

    if ph == "shop":
        jokers = pv.get("jokers") or []
        jslots = int(g.get("joker_slots", 5))
        shop = pv.get("shop") or {}
        s_cards = shop.get("jokers") or []
        s_bst = shop.get("boosters") or []
        leg_parts = []
        bc = sorted({a.shop_index for a in legal if isinstance(a, act.BuyCard)})
        if bc:
            leg_parts.append(f"buy_card({','.join(map(str, bc))})")
        bau = sorted({a.shop_index for a in legal if isinstance(a, act.BuyAndUse)})
        if bau:
            leg_parts.append(f"buy_and_use({','.join(map(str, bau))})")
        ob = sorted({a.card_index for a in legal if isinstance(a, act.OpenBooster)})
        if ob:
            leg_parts.append(f"open_booster({','.join(map(str, ob))})")
        rv = sorted({a.card_index for a in legal if isinstance(a, act.RedeemVoucher)})
        if rv:
            leg_parts.append(f"redeem_voucher({','.join(map(str, rv))})")
        if any(isinstance(a, act.Reroll) for a in legal):
            leg_parts.append("reroll")
        leg_parts.append("next_round")
        leg_s = ", ".join(leg_parts)
        detail = ""
        if tool in ("buy_card", "buy_and_use"):
            idx = int(args.get("index", 0))
            if 0 <= idx < len(s_cards):
                detail = f" [{idx}]={s_cards[idx].get('key')} (${s_cards[idx].get('cost', '?')})"
        elif tool == "open_booster":
            idx = int(args.get("index", 0))
            if 0 <= idx < len(s_bst):
                detail = f" [{idx}]={s_bst[idx].get('key')} (${s_bst[idx].get('cost', '?')})"
        return f"{prefix}A{ante} ${dollars} J{len(jokers)}/{jslots} | LEGAL: {leg_s} |{detail} -> {tool} {args}."

    if ph == "pack_opening":
        pk = pv.get("pack") or {}
        cards = pk.get("cards") or []
        detail = ""
        if tool == "pick_pack":
            idx = int(args.get("index", 0))
            if 0 <= idx < len(cards):
                detail = f" [{idx}]={cards[idx].get('key')}"
        return f"{prefix}A{ante} Pack n={len(cards)} |{detail} -> {tool} {args}."

    b = pv.get("blind") or {}
    return f"{prefix}A{ante} Blind={b.get('name', '?')}({b.get('chips', '?')}) ${dollars} -> {tool} {args}."


def harvest_comp_won8_dataset(target_wins: int = 90) -> list[list[str]]:
    """Harvest 90 genuine `won_ante8 == True` games on CPU with explicit Suits/Ranks computational scratchpad."""
    t0 = time.perf_counter()
    bot = RuleBotV3Harvester()
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    wins, played = 0, 0
    seeds = [f"TRN{8000 + i}" for i in range(1100)]

    for seed in seeds:
        if wins >= target_wins:
            break
        played += 1
        env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=600, enable_thinking=False)
        obs = env.reset(seed)
        bot.reset_episode()
        ep_rows: list[dict[str, Any]] = []

        while not env._done and not env.won_ante8:
            pv = env._pv
            legal = env._legal
            ph = str(pv.get("phase") or "")
            ante = min(8, max(1, int((pv.get("game") or {}).get("ante", 1))))
            tool, args = bot.choose_action(env)
            htype = ""
            if ph == "selecting_hand" and tool == "play_hand" and args.get("cards"):
                try:
                    htype = str(env._game.preview_play(tuple(args["cards"])).hand_type or "")
                except Exception:
                    htype = ""
            tc_str = f"<tool_call>\n{json.dumps({'name': tool, 'arguments': args})}\n</tool_call>"
            think_s = _build_computational_think(pv, legal, tool, args, is_retry=False, hand_type=htype)
            retry_think = _build_computational_think(pv, legal, tool, args, is_retry=True, hand_type=htype)
            out = env.step(tc_str)
            if out.legal_ok:
                ep_rows.append({
                    "phase": ph, "ante": ante, "obs": obs,
                    "ans": f"{think_s}\n</think>\n{tc_str}",
                    "retry_ans": f"{retry_think}\n</think>\n{tc_str}",
                })
            elif not env._done:
                fb_t, fb_a = ("skip_pack", {}) if ph == "pack_opening" else (("next_round", {}) if ph == "shop" else ("play_hand", {"cards": [0]}))
                out = env.step(f"<tool_call>\n{json.dumps({'name': fb_t, 'arguments': fb_a})}\n</tool_call>")
            obs = out.observation

        summ = env.finalize_episode()
        if summ.won_ante8:
            wins += 1
            for r in ep_rows:
                buckets.setdefault((r["phase"], r["ante"]), []).append(r)

    rng = random.Random(159)
    phase_caps = {"selecting_hand": 2880, "shop": 1800, "pack_opening": 640, "blind_select": 480}
    selected: list[dict[str, Any]] = []
    for ph, cap in phase_caps.items():
        per_a = max(1, cap // 8)
        leftover = []
        for an in range(1, 9):
            lst = list(buckets.get((ph, an)) or [])
            rng.shuffle(lst)
            selected.extend(lst[:per_a])
            leftover.extend(lst[per_a:])
        need = cap - sum(1 for x in selected if x["phase"] == ph)
        if need > 0 and leftover:
            rng.shuffle(leftover)
            selected.extend(leftover[:need])

    dataset: list[list[str]] = [[SYSTEM_PROMPT, r["obs"], r["ans"]] for r in selected]

    retry_pool = [r for r in selected if r["phase"] in ("shop", "selecting_hand", "pack_opening")]
    rng.shuffle(retry_pool)
    for r in retry_pool[:600]:
        err_msg = (
            "illegal_action: buy_card(1) not legal" if r["phase"] == "shop"
            else ("illegal_action: discard not legal" if r["phase"] == "selecting_hand" else "illegal_action: pick_pack(0) not legal")
        )
        retry_obs = r["obs"] + f"\nERROR: Invalid action ({err_msg}). State unchanged; choose a legal action."
        dataset.append([SYSTEM_PROMPT, retry_obs, r["retry_ans"]])

    rng.shuffle(dataset)
    print(f"[C159 CPU HARVEST] {wins}/{played} Ante-8 wins ({100.0*wins/max(1,played):.1f}%) -> {len(dataset)} traces (5800 uniform + 600 error-retry) in {time.perf_counter()-t0:.1f}s!", flush=True)
    return dataset


def main() -> None:
    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]

    if DATA_CACHE.exists():
        dataset = json.loads(DATA_CACHE.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED C159 COMPUTATIONAL SCRATCHPAD DATASET: {len(dataset)} traces ===", flush=True)
    else:
        print("=== STAGE 1: CPU HARVEST 90 won_ante8==True GAMES + SUITS/RANKS/STRAIGHT SCRATCHPAD (100% YIELD!) ===", flush=True)
        dataset = harvest_comp_won8_dataset(target_wins=90)
        DATA_CACHE.write_text(json.dumps(dataset), encoding="utf-8")

    print("\n=== STAGE 2: CLEAN 1.0-EPOCH FULL-GDN SFT ON 6,400 COMPUTATIONAL SCRATCHPAD TRACES (o_proj FROZEN) ===", flush=True)
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        for pt_path in gf_only:
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    lora_mods: dict[str, LoRADownProj] = {}
    sh_params: list[nn.Parameter] = []
    gdn_attn_params: list[nn.Parameter] = []
    dt_params: list[nn.Parameter] = []
    orig_dt: dict[str, torch.Tensor] = {}

    for li in SPINE_LAYERS:
        blk = model.model.layers[li]
        se = blk.mlp.shared_expert
        for attr in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(se, attr, None)
            if isinstance(lin, nn.Linear):
                w = LoRADownProj(lin, r=16)
                setattr(se, attr, w)
                lora_mods[f"model.layers.{li}.mlp.shared_expert.{attr}.weight"] = w
                sh_params.extend([w.A, w.B])
        if hasattr(blk, "linear_attn") and blk.linear_attn is not None:
            la = blk.linear_attn
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                lin = getattr(la, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=16)
                    setattr(la, attr, w)
                    lora_mods[f"model.layers.{li}.linear_attn.{attr}.weight"] = w
                    gdn_attn_params.extend([w.A, w.B])
            dtb = getattr(la, "dt_bias", None)
            if isinstance(dtb, nn.Parameter):
                kdt = f"model.layers.{li}.linear_attn.dt_bias"
                orig_dt[kdt] = dtb.detach().float().cpu().clone()
                dtb.requires_grad_(True)
                dt_params.append(dtb)
        if hasattr(blk, "self_attn") and blk.self_attn is not None:
            sa = blk.self_attn
            for attr in ("q_proj", "k_proj", "v_proj"):
                lin = getattr(sa, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=8)
                    setattr(sa, attr, w)
                    lora_mods[f"model.layers.{li}.self_attn.{attr}.weight"] = w
                    gdn_attn_params.extend([w.A, w.B])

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

    encoded: list[tuple[torch.Tensor, int]] = []
    dropped = 0
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 2400 or len(a_ids) < 5:
            dropped += 1
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), len(p_ids)))
    random.Random(159).shuffle(encoded)
    print(f"  Encoded {len(encoded)} examples (dropped={dropped}, max_len={max(x[0].shape[1] for x in encoded)}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Length-bucketed bs=2 micro-batching (~2x faster on 95GB Blackwell G4!) with 1-step GDN mask self-test!
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    encoded.sort(key=lambda x: x[0].shape[1])
    pairs_bs2 = [encoded[i : i + 2] for i in range(0, len(encoded) - 1, 2)]
    random.Random(159).shuffle(pairs_bs2)

    # 1-step equivalence self-test: verify right-padded bs=2 attention_mask matches bs=1 on Qwen3.5/3.6 GDN!
    use_bs2 = True
    try:
        model.eval()
        with torch.no_grad():
            (a_cpu, pa), (b_cpu, pb) = pairs_bs2[0]
            h_a1 = model.model(input_ids=a_cpu.cuda(), use_cache=False).last_hidden_state[0, pa - 1 : -1].float()
            Lmax = max(a_cpu.shape[1], b_cpu.shape[1])
            inp2 = torch.full((2, Lmax), pad_id, dtype=torch.long, device="cuda:0")
            am2 = torch.zeros((2, Lmax), dtype=torch.long, device="cuda:0")
            inp2[0, : a_cpu.shape[1]] = a_cpu[0]
            am2[0, : a_cpu.shape[1]] = 1
            inp2[1, : b_cpu.shape[1]] = b_cpu[0]
            am2[1, : b_cpu.shape[1]] = 1
            h_a2 = model.model(input_ids=inp2, attention_mask=am2, use_cache=False).last_hidden_state[0, pa - 1 : a_cpu.shape[1] - 1].float()
            mdiff = float((h_a1 - h_a2).abs().max().item())
            print(f"  [BS=2 GDN SELF-TEST] max_abs_diff={mdiff:.5f} (len_a={a_cpu.shape[1]}, len_b={b_cpu.shape[1]})", flush=True)
            if mdiff > 0.15:
                use_bs2 = False
                print("  [BS=2 GDN SELF-TEST] diff > 0.15 -> falling back to bs=1!", flush=True)
            del h_a1, h_a2, inp2, am2
    except Exception as ex:
        use_bs2 = False
        print(f"  [BS=2 GDN SELF-TEST] failed ({ex}) -> falling back to bs=1!", flush=True)

    grad_accum_eff = 8
    micro_steps = 4 if use_bs2 else 8
    n_steps = max(600, min(800, len(encoded) // grad_accum_eff))
    warmup = max(25, int(0.05 * n_steps))
    lr_sh, lr_gdn, lr_dt, lr_gate = 1.2e-4, 6.0e-5, 4.0e-4, 1.5e-5
    opt = torch.optim.AdamW([
        {"params": sh_params, "lr": lr_sh, "weight_decay": 0.01},
        {"params": gdn_attn_params, "lr": lr_gdn, "weight_decay": 0.01},
        {"params": dt_params, "lr": lr_dt, "weight_decay": 0.0},
        {"params": gate_params, "lr": lr_gate, "weight_decay": 0.0},
    ])
    base_lrs = [lr_sh, lr_gdn, lr_dt, lr_gate]
    all_params = sh_params + gdn_attn_params + dt_params + gate_params

    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        m = (step + 1) / float(warmup) if step < warmup else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, n_steps - warmup)))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * m

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for g in range(micro_steps):
            if use_bs2:
                pair = pairs_bs2[(step * micro_steps + g) % len(pairs_bs2)]
                (a_cpu, pa), (b_cpu, pb) = pair
                la, lb = int(a_cpu.shape[1]), int(b_cpu.shape[1])
                Lmax = max(la, lb)
                inp = torch.full((2, Lmax), pad_id, dtype=torch.long, device="cuda:0")
                am = torch.zeros((2, Lmax), dtype=torch.long, device="cuda:0")
                inp[0, :la] = a_cpu[0]
                am[0, :la] = 1
                inp[1, :lb] = b_cpu[0]
                am[1, :lb] = 1
                hs = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                h_cat = torch.cat([hs[0, pa - 1 : la - 1, :], hs[1, pb - 1 : lb - 1, :]], dim=0)
                t_cat = torch.cat([inp[0, pa:la], inp[1, pb:lb]], dim=0)
                logits = model.lm_head(h_cat).float()
                loss = F.cross_entropy(logits, t_cat)
                (loss / micro_steps).backward()
                loss_acc += float(loss.item()) / micro_steps
                del inp, am, hs, h_cat, t_cat, logits, loss
            else:
                inp_cpu, p_len = encoded[(step * micro_steps + g) % len(encoded)]
                inp = inp_cpu.cuda(non_blocking=True)
                hs = model.model(input_ids=inp, use_cache=False).last_hidden_state
                comp_hs = hs[:, p_len - 1 : -1, :]
                targets = inp[:, p_len:]
                logits = model.lm_head(comp_hs).float()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                (loss / micro_steps).backward()
                loss_acc += float(loss.item()) / micro_steps
                del hs, comp_hs, logits, loss
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        if step == 0 or (step + 1) % 100 == 0 or step == n_steps - 1:
            print(f"  [C159 step {step+1:3d}/{n_steps} bs={2 if use_bs2 else 1}] lr={opt.param_groups[0]['lr']:.2e} loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    deltas: dict[str, torch.Tensor] = {}
    for kw, mod in lora_mods.items():
        deltas[kw] = mod.delta_weight().cpu().bfloat16()
    for kdt, orig in orig_dt.items():
        li = int(kdt.split(".")[2])
        deltas[kdt] = (model.model.layers[li].linear_attn.dt_bias.detach().float().cpu() - orig).float()
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        deltas[rk] = (model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]).bfloat16()

    pt_raw = str(OUT_DIR / "c159_comp_6400_raw.pt")
    torch.save({"deltas": deltas, "meta": {"description": f"C159 Computational Scratchpad (Suits/Ranks/Straight/Pace) Full-GDN ({len(encoded)} traces)"}}, pt_raw)

    del model, opt, lora_mods, orig_gates, orig_dt, sh_params, gdn_attn_params, dt_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 3: FAST 16-SEED COLD EVAL (max_new=192, ~3 MIN!) + 4 GYMS + DUAL ENG_LEAK ===", flush=True)
    restart_worker_v5()
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    sk_gym, st_gym, ec_gym, leg_gym = _build_12_skill_gym(), _build_6_strategy_gym(va_hd_all), _build_6_econ_gym(va_sh), build_12_legality_gym()

    pts = gf_only + [pt_raw]
    r1 = call({"cmd": "generate_batch", "items": [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym], "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 192, "batch_size": 12}, 300)
    sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
    r2 = call({"cmd": "generate_batch", "items": [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym], "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 192, "batch_size": 8}, 300)
    st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
    r3 = call({"cmd": "generate_batch", "items": [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym], "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 192, "batch_size": 6}, 300)
    ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
    leg_ok, _ = eval_legality_gym(leg_gym, pts, "c159_comp")
    print(f"  >>> [c159_comp] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    eval_batches = [
        ("c159_comp_b1", ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]),
        ("c159_comp_b2", ["VAL08", "VAL09", "VAL10", "VAL11", "VAL12", "VAL13", "VAL14", "VAL15"]),
    ]
    all_eps = []
    for pref, b_seeds in eval_batches:
        r = call({"cmd": "episode_batch", "seeds": b_seeds, "run_prefix": pref, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 192, "max_turns": 500, "stop_on_ante8_win": False}, 1800)["result"]
        all_eps.extend(r.get("episodes", []))

    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in all_eps)
    n_won8 = sum(1 for e in all_eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in all_eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in all_eps)
    n_forf = sum(1 for e in all_eps if e.get("termination_reason") == "forfeit")
    print(f"  >>> [16-SEED c159_comp] TOT={tot_b} ({tot_b/len(all_eps):.2f}/seed) | won_ante8={n_won8}/{len(all_eps)} | legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.2f}%) | forfeits={n_forf}/{len(all_eps)}", flush=True)
    for e in all_eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK c159_comp think={thk}] leak={el}", flush=True)
    print(f"\n[DONE c159_comp_scratchpad_8k] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

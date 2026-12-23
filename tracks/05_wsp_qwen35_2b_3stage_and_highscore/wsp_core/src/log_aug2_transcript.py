"""Log a full move-by-move GPU transcript for Aug-2B (seed 10007) and Aug-2A (seed 10013),
recording Qwen3.5-2B Pure-WSP's native top move, Ambition-exp12's top move + prob, and the
fused move at every Blind and Shop."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import eval_harness as eh
import wsp_ops as wsp
from exp12_coprocessor import Exp12Coprocessor
from run_aug2_coprocessor_fusion import Aug2CoprocessorFusionRunner

RESULTS_DIR = ROOT / "results"
BEST_PURE_WSP_PATH = RESULTS_DIR / "best_pure_wsp_delta.pt"


def card_str(c: Any) -> str:
    if hasattr(c, "rank") and hasattr(c, "suit"):
        s = str(c.suit)
        return f"{c.rank}{s[0].upper() if s else '?'}"
    return str(c)


def describe_action(tc: str, g: Any) -> str:
    p = eh.balatro_text.parse_action(tc, g)
    tname = p.tool_name or "invalid"
    try:
        body = tc.split("<tool_call>", 1)[-1].split("</tool_call>", 1)[0].strip()
        args = json.loads(body).get("arguments", {}) if body else {}
    except Exception:
        args = {}
    ph = str(g.phase)
    if tname == "play_hand":
        hand = list(g.hand)
        idxs = list(args.get("cards", []))
        cards = [card_str(hand[i]) for i in idxs if i < len(hand)]
        try:
            prev = g.preview_play(idxs)
            htype = getattr(prev, "hand_type", getattr(prev, "name", "Hand"))
            sc = int(round(getattr(prev, "score", getattr(prev, "total", 0))))
            return f"Played {htype} ({', '.join(cards)}) -> {sc:,} pts"
        except Exception:
            return f"Played cards {idxs}"
    if tname == "discard":
        hand = list(g.hand)
        idxs = list(args.get("cards", []))
        cards = [card_str(hand[i]) for i in idxs if i < len(hand)]
        return f"Discarded {len(cards)} ({', '.join(cards)})"
    if tname in ("buy_card", "buy_and_use"):
        scards = list(getattr(g, "shop_jokers", getattr(g, "shop_cards", [])) or [])
        idx = int(args.get("index", 0))
        nm = eh.balatro_text.center_name(scards[idx].key) if idx < len(scards) else f"#{idx}"
        cost = getattr(scards[idx], "cost", "?") if idx < len(scards) else "?"
        verb = "Bought & used" if tname == "buy_and_use" else "Bought"
        return f"{verb} {nm} (${cost})"
    if tname == "open_booster":
        sboost = list(getattr(g, "shop_boosters", []) or [])
        idx = int(args.get("index", 0))
        nm = eh.balatro_text.center_name(sboost[idx].key) if idx < len(sboost) else f"#{idx}"
        cost = getattr(sboost[idx], "cost", "?") if idx < len(sboost) else "?"
        return f"Opened {nm} (${cost})"
    if tname == "pick_pack":
        pcards = list(getattr(g, "pack_cards", []) or [])
        idx = int(args.get("index", 0))
        pc = pcards[idx] if idx < len(pcards) else None
        nm = eh.balatro_text.center_name(pc.key) if (pc and getattr(pc, "key", None)) else (card_str(pc) if pc else f"#{idx}")
        return f"  -> Picked {nm} from pack"
    if tname == "reroll":
        return f"Rerolled shop (had ${g.dollars})"
    if tname == "next_round":
        return f"Left shop with ${g.dollars}"
    if tname == "sell_card":
        idx = int(args.get("index", 0))
        area = str(args.get("area", "jokers"))
        items = list(g.jokers) if area == "jokers" else list(g.consumables)
        nm = eh.balatro_text.center_name(items[idx].key) if idx < len(items) else f"#{idx}"
        return f"Sold {nm}"
    if tname == "redeem_voucher":
        sv = list(getattr(g, "shop_vouchers", []) or [])
        idx = int(args.get("index", 0))
        nm = eh.balatro_text.center_name(sv[idx].key) if idx < len(sv) else f"#{idx}"
        return f"Redeemed Voucher {nm}"
    if tname == "use_consumable":
        idx = int(args.get("index", 0))
        nm = eh.balatro_text.center_name(g.consumables[idx].key) if idx < len(g.consumables) else f"#{idx}"
        return f"Used {nm}"
    return f"{tname} {args}" if args else tname


def run_one(model: Any, tokenizer: Any, coproc: Exp12Coprocessor, seed: int, active_phases: set[str] | None, tag: str) -> None:
    t0 = time.perf_counter()
    runner = Aug2CoprocessorFusionRunner(
        model=model,
        tokenizer=tokenizer,
        coproc=coproc,
        active_phases=active_phases,
        tau_prior=3.0,
        tau_legal=12.0,
        uniform_prior_ctrl=False,
        max_new_tokens=64,
    )
    env = eh.BalatroSkillEnv(mode="full_run", invalid_action_mode="fallback")
    obs = env.reset(seed)
    runner.reset_envs([id(env)])

    events: list[tuple[str, list[str]]] = []
    cur_section: str | None = None
    cur_lines: list[str] = []
    blind_num = 0
    shop_num = 0
    agrees = 0
    disagrees = 0
    turns = 0

    def flush() -> None:
        nonlocal cur_section, cur_lines
        if cur_section is not None:
            events.append((cur_section, list(cur_lines)))
        cur_section = None
        cur_lines = []

    while not env.done and turns < 350:
        turns += 1
        g = env.game
        ph = str(g.phase)
        exp_out = coproc.infer_batch([g], [id(env)])
        exp_top = exp_out["top_actions"][0]
        exp_dist = exp_out["action_dists"][0]
        exp_p = exp_dist.get(exp_top, 0.0) if exp_dist else 0.0

        texts, _, _ = runner.generate_batch_aug([obs], [g], [id(env)])
        tc = texts[0].strip()
        p = eh.balatro_text.parse_action(tc, g)
        tname = p.tool_name

        # Did fused move match exp12's #1 move?
        matched_exp = (tc == exp_top.strip())
        if matched_exp:
            agrees += 1
        else:
            disagrees += 1

        if ph == "blind_select" and tname == "select_blind":
            flush()
            blind_num += 1
            blines = [ln.strip() for ln in obs.splitlines() if "[SELECT]" in ln]
            bdesc = blines[0] if blines else f"Ante {g.ante}"
            cur_section = f"Blind {blind_num} (Ante {g.ante} | {bdesc} | ${g.dollars})"
        else:
            if ph == "shop" and (cur_section is None or not cur_section.startswith("Shop ")):
                flush()
                shop_num += 1
                jnames = [eh.balatro_text.center_name(j.key) for j in g.jokers]
                jstr = ", ".join(jnames) if jnames else "none"
                cur_section = f"Shop {shop_num} (After Blind {blind_num} | ${g.dollars} | Jokers: {jstr})"
            desc = describe_action(tc, g)
            note = ""
            if not matched_exp and exp_top:
                exp_desc = describe_action(exp_top, g)
                note = f"  [Qwen overruled exp12's #{1}: {exp_desc} (p={exp_p:.2f})]"
            cur_lines.append(desc + note)

        out = env.step(tc)
        runner.on_step_result(id(env), env.game, tc, out.parse)
        obs = out.observation

    flush()
    won = bool(getattr(env, "won", False) or env.game.ante > 8)
    final_jokers = [eh.balatro_text.center_name(j.key) for j in env.game.jokers]
    out_path = RESULTS_DIR / f"{tag}_gpu_transcript_seed_{seed}.txt"
    with out_path.open("w", encoding="utf-8") as f:
        f.write(
            f"{tag} | Seed {seed} | Won={won} | Blinds={blind_num} | Final Ante={env.game.ante} | "
            f"Turns={turns} | Agreed with exp12 #1: {agrees}/{turns} ({100*agrees/max(1,turns):.1f}%) | "
            f"Qwen overrides: {disagrees} | Final Jokers: {', '.join(final_jokers)}\n\n"
        )
        for sec, lines in events:
            f.write(sec + "\n")
            for ln in lines:
                f.write("- " + ln + "\n")
            f.write("\n")
    print(
        f"[{tag}] seed={seed} won={won} blinds={blind_num} turns={turns} "
        f"agree={agrees}/{turns} overrides={disagrees} ({time.perf_counter()-t0:.1f}s) -> {out_path}",
        flush=True,
    )


def main() -> None:
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device="cuda")
    base_store = wsp.BaseWeightStore(model, layers=list(range(16, 24)), include_mlp_in=False, include_attn_out=False)
    raw_ckpt = torch.load(BEST_PURE_WSP_PATH, map_location="cpu", weights_only=True)
    pure_wsp_delta = raw_ckpt["deltas_bf16"] if isinstance(raw_ckpt, dict) and "deltas_bf16" in raw_ckpt else raw_ckpt
    base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)
    coproc = Exp12Coprocessor()

    # 1. Aug-2B (Full-Phase Bayesian Fusion) on winning seed 10007
    run_one(model, tokenizer, coproc, seed=10007, active_phases=None, tag="aug2b")
    # 2. Aug-2A (Shop+Pack only; Qwen3.5-2B Pure-WSP plays 100% of hands natively!) on winning seed 10013
    run_one(model, tokenizer, coproc, seed=10013, active_phases={"shop", "pack_opening"}, tag="aug2a")
    coproc.close()


if __name__ == "__main__":
    main()

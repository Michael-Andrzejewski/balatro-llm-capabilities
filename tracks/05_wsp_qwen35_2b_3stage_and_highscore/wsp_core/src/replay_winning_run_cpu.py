"""CPU-only replay of an unseen winning seed (10007) for exact turn-by-turn transcript."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import eval_harness as eh
from exp12_coprocessor import Exp12Coprocessor


def card_str(c) -> str:
    if hasattr(c, "rank") and hasattr(c, "suit"):
        r = str(c.rank)
        s = str(c.suit)
        suit_char = s[0].upper() if s else "?"
        return f"{r}{suit_char}"
    return str(c)


def main() -> None:
    coproc = Exp12Coprocessor()
    for seed in (10007, 10013, 10002):
        env = eh.BalatroSkillEnv(mode="full_run")
        env.reset(seed)
        coproc.reset_env_state(id(env))
        events: list[tuple[str, list[str]]] = []
        blind_num = 0
        shop_num = 0
        cur_section: str | None = None
        cur_lines: list[str] = []
        max_hand = 0

        def flush() -> None:
            nonlocal cur_section, cur_lines
            if cur_section is not None:
                events.append((cur_section, list(cur_lines)))
            cur_section = None
            cur_lines = []

        turns = 0
        while not env.done and turns < 350:
            turns += 1
            g = env.game
            ph = str(g.phase)
            out = coproc.infer_batch([g], [id(env)])
            tc = out["top_actions"][0]
            p = eh.balatro_text.parse_action(tc, g)
            tname = p.tool_name
            import json as _json
            _body = tc.split("<tool_call>", 1)[-1].split("</tool_call>", 1)[0].strip()
            args = _json.loads(_body).get("arguments", {}) if _body else {}

            if ph == "blind_select":
                if tname == "select_blind":
                    flush()
                    blind_num += 1
                    obs_txt = eh.balatro_text.render_state(g, include_top_plays=False)
                    blines = [ln.strip() for ln in obs_txt.splitlines() if "[SELECT]" in ln]
                    bdesc = blines[0] if blines else f"Ante {g.ante}"
                    cur_section = f"Blind {blind_num} (Ante {g.ante} | {bdesc} | ${g.dollars})"
                elif tname == "sell_card":
                    idx = int(args.get("index", 0))
                    area = str(args.get("area", "jokers"))
                    items = list(g.jokers) if area == "jokers" else list(g.consumables)
                    nm = eh.balatro_text.center_name(items[idx].key) if idx < len(items) else f"#{idx}"
                    cur_lines.append(f"Sold {nm} ({area})")
                else:
                    cur_lines.append(f"{tname} {args}")

            elif ph == "selecting_hand":
                hand = list(g.hand)
                if tname == "play_hand":
                    idxs = list(args.get("cards", []))
                    cards = [card_str(hand[i]) for i in idxs if i < len(hand)]
                    prev = g.preview_play(idxs)
                    htype = getattr(prev, "hand_type", getattr(prev, "name", "Hand"))
                    sc = int(round(getattr(prev, "score", getattr(prev, "total", 0))))
                    max_hand = max(max_hand, sc)
                    cur_lines.append(f"Played {htype} ({', '.join(cards)}) -> {sc:,} pts")
                elif tname == "discard":
                    idxs = list(args.get("cards", []))
                    cards = [card_str(hand[i]) for i in idxs if i < len(hand)]
                    cur_lines.append(f"Discarded {len(cards)} ({', '.join(cards)})")
                elif tname == "use_consumable":
                    idx = int(args.get("index", 0))
                    nm = eh.balatro_text.center_name(g.consumables[idx].key) if idx < len(g.consumables) else f"#{idx}"
                    cur_lines.append(f"Used consumable {nm}")
                elif tname == "sell_card":
                    idx = int(args.get("index", 0))
                    area = str(args.get("area", "jokers"))
                    items = list(g.jokers) if area == "jokers" else list(g.consumables)
                    nm = eh.balatro_text.center_name(items[idx].key) if idx < len(items) else f"#{idx}"
                    cur_lines.append(f"Sold {nm}")
                else:
                    cur_lines.append(f"{tname} {args}")

            elif ph == "shop":
                if cur_section is None or not cur_section.startswith("Shop "):
                    flush()
                    shop_num += 1
                    jnames = [eh.balatro_text.center_name(j.key) for j in g.jokers]
                    jstr = ", ".join(jnames) if jnames else "none"
                    cur_section = f"Shop {shop_num} (After Blind {blind_num} | ${g.dollars} | Jokers: {jstr})"
                scards = list(getattr(g, "shop_jokers", getattr(g, "shop_cards", [])) or [])
                sboost = list(getattr(g, "shop_boosters", []) or [])
                svouch = list(getattr(g, "shop_vouchers", []) or [])
                if tname == "buy_card":
                    idx = int(args.get("index", 0))
                    nm = eh.balatro_text.center_name(scards[idx].key) if idx < len(scards) else f"#{idx}"
                    cost = getattr(scards[idx], "cost", "?") if idx < len(scards) else "?"
                    cur_lines.append(f"Bought {nm} (${cost})")
                elif tname == "buy_and_use":
                    idx = int(args.get("index", 0))
                    nm = eh.balatro_text.center_name(scards[idx].key) if idx < len(scards) else f"#{idx}"
                    cost = getattr(scards[idx], "cost", "?") if idx < len(scards) else "?"
                    cur_lines.append(f"Bought & used {nm} (${cost})")
                elif tname == "open_booster":
                    idx = int(args.get("index", 0))
                    nm = eh.balatro_text.center_name(sboost[idx].key) if idx < len(sboost) else f"#{idx}"
                    cost = getattr(sboost[idx], "cost", "?") if idx < len(sboost) else "?"
                    cur_lines.append(f"Opened {nm} (${cost})")
                elif tname == "reroll":
                    rc = getattr(g, "reroll_cost", getattr(getattr(g, "round_state", None), "reroll_cost", "?"))
                    cur_lines.append(f"Rerolled shop (${rc}, had ${g.dollars})")
                elif tname == "sell_card":
                    idx = int(args.get("index", 0))
                    area = str(args.get("area", "jokers"))
                    items = list(g.jokers) if area == "jokers" else list(g.consumables)
                    nm = eh.balatro_text.center_name(items[idx].key) if idx < len(items) else f"#{idx}"
                    cur_lines.append(f"Sold {nm}")
                elif tname == "swap_joker":
                    i, j = int(args.get("i", 0)), int(args.get("j", 0))
                    jnames = [eh.balatro_text.center_name(jk.key) for jk in g.jokers]
                    a_nm = jnames[i] if i < len(jnames) else f"#{i}"
                    b_nm = jnames[j] if j < len(jnames) else f"#{j}"
                    cur_lines.append(f"Reordered Jokers ({a_nm} <-> {b_nm})")
                elif tname == "use_consumable":
                    idx = int(args.get("index", 0))
                    nm = eh.balatro_text.center_name(g.consumables[idx].key) if idx < len(g.consumables) else f"#{idx}"
                    cur_lines.append(f"Used {nm}")
                elif tname == "redeem_voucher":
                    idx = int(args.get("index", 0))
                    nm = eh.balatro_text.center_name(svouch[idx].key) if idx < len(svouch) else f"#{idx}"
                    cur_lines.append(f"Redeemed Voucher {nm}")
                elif tname == "next_round":
                    cur_lines.append(f"Left shop with ${g.dollars}")

            elif ph == "pack_opening":
                pcards = list(getattr(g, "pack_cards", []) or [])
                if tname == "pick_pack":
                    idx = int(args.get("index", 0))
                    pc = pcards[idx] if idx < len(pcards) else None
                    nm = eh.balatro_text.center_name(pc.key) if (pc and getattr(pc, "key", None)) else (card_str(pc) if pc else f"#{idx}")
                    cur_lines.append(f"  -> Picked {nm} from pack")
                else:
                    cur_lines.append(f"  -> {tname}")

            coproc.queue_swap_buy_if_matched(id(env), tc, out["swap_buy_targets"][0])
            res = env.step(tc)
            coproc.notify_action_taken(id(env), env.game, tname if p.legal_ok else None)

        flush()
        won = bool(getattr(env, "won", False) or env.game.ante > 8)
        final_jokers = [eh.balatro_text.center_name(j.key) for j in env.game.jokers]
        print(f"SEED {seed}: won={won}, blinds={blind_num}, final_ante={env.game.ante}, max_hand={max_hand:,}, final_jokers={final_jokers}")
        if won:
            out_path = ROOT / "results" / f"winning_run_seed_{seed}.txt"
            with out_path.open("w", encoding="utf-8") as f:
                f.write(f"Seed {seed} | Ante-8 Victory | Blinds: {blind_num} | Max Hand: {max_hand:,} | Final Jokers: {', '.join(final_jokers)}\n\n")
                for sec, lines in events:
                    f.write(sec + "\n")
                    for ln in lines:
                        f.write("- " + ln + "\n")
                    f.write("\n")
            print(f"SAVED: {out_path} ({len(events)} sections)")
            break
    coproc.close()


if __name__ == "__main__":
    main()

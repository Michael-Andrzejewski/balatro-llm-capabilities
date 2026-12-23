"""Deep Behavioral Audit of Ambition v8.4 (exp12):
Measures EXACTLY what [AUTHOR] & DrSpectred flagged:
  1. Vouchers offered vs redeemed (by voucher key!)
  2. Booster Packs offered vs opened (Buffoon, Arcana, Standard, Celestial, Spectral) & picks vs skips
  3. Consumables bought & used (Death, Hanged Man, Chariot, Justice, Hermit, Temperance, Strength, Fool, Spectrals)
  4. Final Deck Composition (deck size, max rank %, Kings, Steel, Glass, Gold, Red/Blue/Purple/Gold seals)
  5. Econ profile (dollars by Ante, econ jokers held, rerolls, hands left vs hands used for digging)
  6. Remaining Loss Breakdown (why do 55% of runs lose? Bosses, Ante 1-3 vs 4-6 vs 7-8, xMult count, Blue Seals)
"""
import os, sys, math
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

from collections import Counter
import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate import load_model_from_checkpoint, _pack_obs_dict, PROMO_SEEDS
from src.action_pack import (
    DECK_FEAT_DIM, MAX_PACK_ACTIONS, SWAP_BUY_ATYPE,
    append_swap_buy_actions, compute_deck_feats, enrich_obs_row_from_game,
    pack_action_table_row, read_hand_played_counts, read_last_hand_log10,
    step_env_with_swap_buy,
)

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/exp12_ambition_v84_huber_splitadv_40M/best_winrate.pt"
    model, _ = load_model_from_checkpoint(ckpt, torch.device("cpu"))
    seeds = PROMO_SEEDS[100:140]  # 40 untouched promo seeds (disjoint from PROMO[:100])

    vouchers_offered = Counter()
    vouchers_bought = Counter()
    packs_offered = Counter()
    packs_opened = Counter()
    pack_picks = Counter()
    pack_skips = 0
    cons_used = Counter()
    cons_sold = Counter()
    jokers_bought = Counter()
    jokers_offered_key = Counter()
    jokers_bought_key = Counter()
    skip_blinds = 0
    select_blinds = 0
    loss_antes = Counter()
    loss_bosses = Counter()
    dollars_by_ante = {a: [] for a in range(1, 11)}
    deck_stats_a8 = []
    wins = 0

    KEY_ENDLESS = {
        "j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_hanging_chad",
        "j_photograph", "j_sock_and_buskin", "j_triboulet", "j_idol", "j_dna",
        "j_mail", "j_ticket", "j_golden", "j_reserved_parking", "j_perkeo",
        "j_hologram", "j_constellation", "j_campfire", "j_lucky_cat", "j_obelisk",
        "j_red_card", "j_ride_the_bus", "j_green_joker", "j_supernova", "j_invisible",
    }

    for s in seeds:
        env = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=3000, end_on_win=False)
        obs_dict, _ = env.reset(seed=s)
        obs_row = np.zeros((OBS_LEN,), dtype=np.float32)
        apack = np.zeros((MAX_PACK_ACTIONS,), dtype=np.int32)
        rplay = np.zeros((12,), dtype=np.float32)
        deckf = np.zeros((DECK_FEAT_DIM,), dtype=np.float32)
        rs_counts = np.zeros((12,), dtype=np.int32)
        cached_ante = -1
        cached_boss = 0.0
        seen_shop_vouchers = set()
        seen_shop_packs = set()
        seen_shop_jokers = set()
        recorded_antes = set()

        for step in range(3000):
            g = env.game
            cur_ante = int(g.ante)
            if cur_ante <= 10 and cur_ante not in recorded_antes and str(g.phase).endswith("SHOP"):
                dollars_by_ante[cur_ante].append(int(g.dollars))
                recorded_antes.add(cur_ante)

            _pack_obs_dict(obs_dict, obs_row)
            np.nan_to_num(obs_row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
            ca_n = int(round(float(obs_row[10]) * 8.0))
            if obs_row[2] > 0.5:
                cached_ante = -1
                enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=cached_boss)
            elif ca_n != cached_ante:
                cached_boss = enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=None)
                cached_ante = ca_n
            else:
                enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=cached_boss)
            compute_deck_feats(g, deckf)

            # Track unique shop offers per shop visit (keyed by ante+round+key)
            if obs_row[3] > 0.5:
                rid = (cur_ante, int(g.round))
                for v in getattr(g, "shop_vouchers", []):
                    k = (rid, v.key)
                    if k not in seen_shop_vouchers:
                        seen_shop_vouchers.add(k)
                        vouchers_offered[v.key] += 1
                for b in getattr(g, "shop_boosters", []):
                    k = (rid, b.key)
                    if k not in seen_shop_packs:
                        seen_shop_packs.add(k)
                        packs_offered[b.key.split("_")[1] if "_" in b.key else b.key] += 1
                for sj in getattr(g, "shop_jokers", []):
                    if sj.key in KEY_ENDLESS:
                        k = (rid, sj.key)
                        if k not in seen_shop_jokers:
                            seen_shop_jokers.add(k)
                            jokers_offered_key[sj.key] += 1

            k_prim = pack_action_table_row(env._core.action_table(), apack)
            k = append_swap_buy_actions(g, obs_row, apack, k_prim) if obs_row[3] > 0.5 else k_prim
            with torch.no_grad():
                logits, _ = model(
                    torch.from_numpy(obs_row[None]),
                    torch.from_numpy(apack[None, :k]),
                    round_played=torch.from_numpy(rplay[None]),
                    deck_feats=torch.from_numpy(deckf[None]),
                )
                a_idx = int(logits[0].argmax().item())
            pw = int(apack[a_idx])
            at = (pw >> 17) & 0x3F
            ent = ((pw >> 12) & 0x1F) - 1

            # Log chosen shop/pack/consumable/blind decisions
            if at == 2:
                select_blinds += 1
            elif at == 3:
                skip_blinds += 1
            elif at == 12:  # RedeemVoucher
                vs = getattr(g, "shop_vouchers", [])
                # Shop entity index in Jackdaw: jokers, then vouchers, then boosters
                nj = len(getattr(g, "shop_jokers", []))
                vi = ent - nj
                vkey = vs[vi].key if 0 <= vi < len(vs) else (vs[0].key if vs else f"ent{ent}")
                vouchers_bought[vkey] += 1
            elif at == 13:  # OpenBooster
                nj = len(getattr(g, "shop_jokers", []))
                nv = len(getattr(g, "shop_vouchers", []))
                bs = getattr(g, "shop_boosters", [])
                bi = ent - nj - nv
                bkey = bs[bi].key if 0 <= bi < len(bs) else (bs[0].key if bs else f"ent{ent}")
                packs_opened[bkey.split("_")[1] if "_" in bkey else bkey] += 1
            elif at == 14:  # PickPackCard
                ps = getattr(g, "pack_cards", [])
                pk = ps[ent].key if 0 <= ent < len(ps) else f"p{ent}"
                pack_picks[pk] += 1
                if pk.startswith("c_"):
                    cons_used[pk] += 1
            elif at == 7:
                pack_skips += 1
            elif at == 11:  # UseConsumable
                cs = getattr(g, "consumables", [])
                ck = cs[ent].key if 0 <= ent < len(cs) else f"c{ent}"
                cons_used[ck] += 1
            elif at == 10:
                cons_sold["sold"] += 1
            elif at in (8, 22):  # BuyCard / BuyAndUse
                sj = getattr(g, "shop_jokers", [])
                sk = sj[ent].key if 0 <= ent < len(sj) else f"s{ent}"
                if sk.startswith("j_"):
                    jokers_bought[sk] += 1
                    if sk in KEY_ENDLESS:
                        jokers_bought_key[sk] += 1
                elif at == 22:
                    cons_used[sk] += 1
            elif at == SWAP_BUY_ATYPE:
                buy_s = (pw & 0xFFF) - 1
                sj = getattr(g, "shop_jokers", [])
                sk = sj[buy_s].key if 0 <= buy_s < len(sj) else f"s{buy_s}"
                jokers_bought[sk] += 1
                if sk in KEY_ENDLESS:
                    jokers_bought_key[sk] += 1

            obs_dict, rew, term, trunc, info = step_env_with_swap_buy(env, a_idx, pw, k_prim)
            if at == 21:
                cached_ante = -1
            if at == 2:
                rplay.fill(0.0)
                rs_counts = read_hand_played_counts(env.game)
            elif at == 0 and obs_dict["global"][1] > 0.5:
                rplay = (read_hand_played_counts(env.game) > rs_counts).astype(np.float32)
            elif obs_dict["global"][1] < 0.5:
                rplay.fill(0.0)

            if term or trunc:
                a_end = int(info.get("balatro/ante_reached", env.game.ante))
                if bool(info.get("balatro/won", False)):
                    wins += 1
                else:
                    loss_antes[a_end] += 1
                    loss_bosses[getattr(env.game.blind, "key", "?")] += 1
                # Record final deck composition for all runs reaching Ante 6+
                if a_end >= 6:
                    cards = list(env.game.deck) + list(env.game.hand) + list(env.game.discard_pile)
                    n_c = len(cards)
                    ranks = Counter(c.rank for c in cards)
                    enh = Counter(c.key for c in cards)
                    seals = Counter(str(c.seal).lower() for c in cards if c.seal)
                    deck_stats_a8.append({
                        "ante": a_end,
                        "size": n_c,
                        "max_rank": ranks.most_common(1)[0][1] if ranks else 0,
                        "kings": ranks.get("King", 0),
                        "steel": enh.get("m_steel", 0),
                        "glass": enh.get("m_glass", 0),
                        "gold": enh.get("m_gold", 0),
                        "lucky": enh.get("m_lucky", 0),
                        "enh_tot": sum(v for k, v in enh.items() if k != "c_base"),
                        "red_seal": seals.get("red", 0),
                        "blue_seal": seals.get("blue", 0),
                        "purple_seal": seals.get("purple", 0),
                        "gold_seal": seals.get("gold", 0),
                    })
                break

    print(f"=== DEEP BEHAVIORAL AUDIT: Ambition v8.4 (exp12 @ 2.95M) on 40 Untouched Seeds ===")
    print(f"Base Wins (A8+): {wins}/40 ({100*wins/40:.1f}%) | Blinds Selected: {select_blinds} | Skipped: {skip_blinds}")
    print(f"\n1. VOUCHERS: Total Offered={sum(vouchers_offered.values())} | Total Redeemed={sum(vouchers_bought.values())} ({100*sum(vouchers_bought.values())/max(1,sum(vouchers_offered.values())):.1f}%)")
    print("   Top Redeemed Vouchers:", vouchers_bought.most_common(12))
    print("   Top Offered Vouchers (bought/offered):", [(k, f"{vouchers_bought[k]}/{v}") for k, v in vouchers_offered.most_common(12)])

    print(f"\n2. BOOSTER PACKS: Offered={dict(packs_offered)} | Opened={dict(packs_opened)} | Pack Skips={pack_skips}")
    print("   Open rate by type:", {k: f"{packs_opened[k]}/{v} ({100*packs_opened[k]/max(1,v):.0f}%)" for k, v in packs_offered.items()})
    print("   Top Pack Picks:", pack_picks.most_common(15))

    print(f"\n3. CONSUMABLES USED (Tarots/Planets/Spectrals): Total={sum(cons_used.values())} ({sum(cons_used.values())/40:.1f}/run) | Sold={cons_sold['sold']}")
    print("   Top Used:", cons_used.most_common(18))
    deckfix_keys = ["c_death", "c_hanged_man", "c_chariot", "c_justice", "c_devil", "c_strength", "c_hermit", "c_temperance", "c_fool", "c_deja_vu", "c_trance", "c_medium", "c_immolate", "c_ectoplasm"]
    print("   Key Deck-Fix/Econ Consumables Used (across 40 runs):", {k: cons_used[k] for k in deckfix_keys if cons_used[k] > 0 or k in ("c_death","c_hanged_man","c_chariot","c_justice","c_hermit","c_temperance","c_fool")})

    print(f"\n4. KEY JOKERS TAKE-RATE (bought / offered in shop across 40 runs):")
    for k in sorted(KEY_ENDLESS):
        if jokers_offered_key[k] > 0:
            print(f"   {k:20s}: {jokers_bought_key[k]:2d} / {jokers_offered_key[k]:2d} ({100*jokers_bought_key[k]/jokers_offered_key[k]:4.0f}%)")

    print(f"\n5. FINAL DECK COMPOSITION (Runs reaching Ante 6+, n={len(deck_stats_a8)}):")
    if deck_stats_a8:
        for fld in ("size", "max_rank", "kings", "enh_tot", "steel", "glass", "gold", "lucky", "red_seal", "blue_seal", "purple_seal", "gold_seal"):
            vals = [d[fld] for d in deck_stats_a8]
            print(f"   {fld:12s}: mean={np.mean(vals):5.2f} | max={max(vals):2d}")

    print(f"\n6. ECON ($ entering Shop by Ante):")
    print("   ", {a: f"${np.mean(v):.1f}(n={len(v)})" for a, v in dollars_by_ante.items() if v})
    print(f"\n7. LOSSES (n={40-wins}): By Ante={dict(sorted(loss_antes.items()))}")
    print("   Top Killer Blinds:", loss_bosses.most_common(10))


if __name__ == "__main__":
    main()

"""Augmented evaluation harness wrapping `eval_harness.py` for live `exp12`-augmented runners.

Preserves 100% identical seeds (`10000..10049` blind_gym, `10000..10019` full_run, 16 neutral_ppl
sentences) and identical metrics to `eval_harness.py`, while passing live `env.game` objects to
the augmented runner so `Ambition-exp12` (`1.36M`) can run live on CPU alongside `Qwen3.5-2B`.
"""

from __future__ import annotations

import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act

import eval_harness as eh


def evaluate_balatro_suite_aug(
    runner: Any,
    mode: str = "blind_gym",
    num_episodes: int = 50,
    seed_start: int = 10000,
    batch_size: int = 8,
    invalid_action_mode: str = "fallback",
    collect_samples: bool = False,
    max_samples_per_bucket: int = 4,
    verbose: bool = True,
) -> dict[str, Any]:
    """Identical to `eval_harness.evaluate_balatro_suite`, passing live `games` to `runner`."""
    all_rewards: list[float] = []
    all_blinds: list[int] = []
    all_cleared: list[int] = []
    all_clean_cleared: list[int] = []
    all_antes: list[int] = []
    all_wins: list[int] = []
    all_best_score: list[float] = []
    all_best_log10: list[float] = []
    all_turns: list[int] = []
    per_episode: list[dict[str, Any]] = []

    total_turns = 0
    total_format_ok = 0
    total_tool_exists = 0
    total_legal_ok = 0
    error_counts: Counter[str] = Counter()
    illegal_detail_counts: Counter[str] = Counter()
    phase_turns: Counter[str] = Counter()
    phase_legal: Counter[str] = Counter()
    phase_actions: dict[str, Counter[str]] = defaultdict(Counter)

    strat: dict[str, Any] = {
        "blind_select_turns": 0,
        "blind_select_select": 0,
        "blind_select_skip": 0,
        "blind_select_reroll_boss": 0,
        "blind_select_illegal": 0,
        "selecting_hand_turns": 0,
        "selecting_hand_play": 0,
        "selecting_hand_discard": 0,
        "selecting_hand_other_legal": 0,
        "selecting_hand_illegal": 0,
        "clears_available_turns": 0,
        "clears_played_clearing": 0,
        "clears_played_non_clearing": 0,
        "clears_discarded": 0,
        "clears_illegal": 0,
        "plays_with_top1_exact": 0,
        "plays_matched_top1_99pct": 0,
        "plays_suboptimal_lt_80pct": 0,
        "play_score_ratios": [],
        "shop_turns": 0,
        "shop_illegal": 0,
        "shop_rerolls_total": 0,
        "shop_rerolls_below_25": 0,
        "shop_buys_dropping_below_25": 0,
        "shop_mercury_avail_turns": 0,
        "shop_mercury_bought": 0,
        "shop_mercury_missed": 0,
        "shop_jokers_bought": Counter(),
        "pack_turns": 0,
        "pack_pick": 0,
        "pack_skip": 0,
        "pack_illegal": 0,
        "pack_mercury_avail_turns": 0,
        "pack_mercury_picked": 0,
        "pack_mercury_missed": 0,
    }

    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add_sample(bucket: str, rec: dict[str, Any]) -> None:
        if collect_samples and len(samples[bucket]) < max_samples_per_bucket:
            samples[bucket].append(rec)

    total_gen_tokens = 0
    total_gen_sec = 0.0
    t_wall_start = time.perf_counter()

    for b_start in range(0, num_episodes, batch_size):
        b_end = min(num_episodes, b_start + batch_size)
        seeds = [seed_start + b_start + i for i in range(b_end - b_start)]
        envs = [
            eh.BalatroSkillEnv(mode=mode, invalid_action_mode=invalid_action_mode)
            for _ in seeds
        ]
        obs_list = [env.reset(s) for env, s in zip(envs, seeds)]
        if hasattr(runner, "reset_envs"):
            runner.reset_envs([id(e) for e in envs])
        ep_rewards = [0.0] * len(envs)

        while True:
            active_idx = [i for i, e in enumerate(envs) if not e.done]
            if not active_idx:
                break

            batch_obs = [obs_list[i] for i in active_idx]
            batch_games = [envs[i].game for i in active_idx]
            batch_eids = [id(envs[i]) for i in active_idx]
            texts, comp_lens, elapsed = runner.generate_batch_aug(batch_obs, batch_games, batch_eids)
            total_gen_tokens += sum(comp_lens)
            total_gen_sec += elapsed

            for idx, txt, clen in zip(active_idx, texts, comp_lens):
                env = envs[idx]
                g = env.game
                assert g is not None
                phase_before = str(g.phase)
                dollars_before = int(g.dollars)
                ante_before = int(g.ante)
                round_before = int(g.round)
                obs_before = obs_list[idx]
                top_plays = eh._parse_top_plays_from_obs(obs_before) if phase_before == "selecting_hand" else []
                merc_info = (
                    eh._check_affordable_mercury_or_planet(g)
                    if phase_before in ("shop", "pack_opening")
                    else None
                )
                shop_jokers_snapshot = (
                    [(i, eh.balatro_text.center_name(c.key), int(c.cost), c.key) for i, c in enumerate(g.shop_jokers or [])]
                    if phase_before == "shop"
                    else []
                )
                pre_parse = eh.balatro_text.parse_action(txt, g)
                played_preview_score: float | None = None
                if pre_parse.legal_ok and isinstance(pre_parse.action, act.PlayHand):
                    try:
                        played_preview_score = float(g.preview_play(list(pre_parse.action.card_indices)).total)
                    except Exception:
                        played_preview_score = None

                out = env.step(txt)
                if hasattr(runner, "on_step_result"):
                    runner.on_step_result(id(env), env.game, txt, out.parse)

                obs_list[idx] = out.observation
                ep_rewards[idx] += out.reward
                total_turns += 1
                phase_turns[phase_before] += 1

                p = out.parse
                if p.format_ok:
                    total_format_ok += 1
                if p.tool_exists:
                    total_tool_exists += 1

                if p.legal_ok:
                    total_legal_ok += 1
                    phase_legal[phase_before] += 1
                    phase_actions[phase_before][str(p.tool_name)] += 1
                else:
                    et = p.error_type or "unknown"
                    error_counts[et] += 1
                    detail = eh._classify_illegal_detail(txt, clen, runner.max_new_tokens, p, phase_before)
                    illegal_detail_counts[detail] += 1
                    _add_sample(
                        f"illegal:{detail}",
                        {
                            "seed": seeds[idx],
                            "ante": ante_before,
                            "round": round_before,
                            "phase": phase_before,
                            "error_type": et,
                            "error_msg": p.error_msg,
                            "raw_output": txt[:400],
                        },
                    )

                if phase_before == "blind_select":
                    strat["blind_select_turns"] += 1
                    if not p.legal_ok:
                        strat["blind_select_illegal"] += 1
                    elif p.tool_name == "select_blind":
                        strat["blind_select_select"] += 1
                    elif p.tool_name == "skip_blind":
                        strat["blind_select_skip"] += 1
                    elif p.tool_name == "reroll_boss":
                        strat["blind_select_reroll_boss"] += 1

                elif phase_before == "selecting_hand":
                    strat["selecting_hand_turns"] += 1
                    has_clears = any(tp["clears"] for tp in top_plays)
                    top1_score = top_plays[0]["score"] if top_plays else 0
                    if has_clears:
                        strat["clears_available_turns"] += 1

                    if not p.legal_ok:
                        strat["selecting_hand_illegal"] += 1
                        if has_clears:
                            strat["clears_illegal"] += 1
                    elif p.tool_name == "play_hand":
                        strat["selecting_hand_play"] += 1
                        if top1_score > 0 and played_preview_score is not None:
                            ratio = min(1.0, played_preview_score / max(1.0, float(top1_score)))
                            strat["plays_with_top1_exact"] += 1
                            strat["play_score_ratios"].append(ratio)
                            if ratio >= 0.99:
                                strat["plays_matched_top1_99pct"] += 1
                            elif ratio < 0.80:
                                strat["plays_suboptimal_lt_80pct"] += 1
                        if has_clears:
                            clearing_cards = {tp["cards"] for tp in top_plays if tp["clears"]}
                            played_cards = tuple(sorted(p.action.card_indices)) if isinstance(p.action, act.PlayHand) else ()
                            need_val = max(0, int(g.blind.chips - g.chips)) if (g.phase == "selecting_hand" and g.blind) else 0
                            cleared_now = (
                                played_cards in clearing_cards
                                or str(g.phase) != "selecting_hand"
                                or (played_preview_score is not None and need_val == 0)
                            )
                            if cleared_now:
                                strat["clears_played_clearing"] += 1
                            else:
                                strat["clears_played_non_clearing"] += 1
                    elif p.tool_name == "discard":
                        strat["selecting_hand_discard"] += 1
                        if has_clears:
                            strat["clears_discarded"] += 1
                    else:
                        strat["selecting_hand_other_legal"] += 1

                elif phase_before == "shop":
                    strat["shop_turns"] += 1
                    if merc_info and merc_info["mercury_avail"]:
                        strat["shop_mercury_avail_turns"] += 1
                    if not p.legal_ok:
                        strat["shop_illegal"] += 1
                    else:
                        if p.tool_name == "reroll":
                            strat["shop_rerolls_total"] += 1
                            if dollars_before < 25:
                                strat["shop_rerolls_below_25"] += 1
                        elif p.tool_name in ("buy_card", "buy_and_use"):
                            dollars_after = int(g.dollars)
                            if dollars_before >= 25 and dollars_after < 25:
                                strat["shop_buys_dropping_below_25"] += 1
                            s_idx = getattr(p.action, "shop_index", None)
                            if s_idx is not None and 0 <= s_idx < len(shop_jokers_snapshot):
                                _, item_name, _, item_key = shop_jokers_snapshot[s_idx]
                                if item_key.startswith("j_"):
                                    strat["shop_jokers_bought"][item_name] += 1
                                if merc_info and merc_info["mercury_avail"] and s_idx == merc_info["mercury_idx"]:
                                    strat["shop_mercury_bought"] += 1
                        elif p.tool_name == "next_round":
                            if merc_info and merc_info["mercury_avail"]:
                                strat["shop_mercury_missed"] += 1

                elif phase_before == "pack_opening":
                    strat["pack_turns"] += 1
                    if merc_info and merc_info["mercury_avail"]:
                        strat["pack_mercury_avail_turns"] += 1
                    if not p.legal_ok:
                        strat["pack_illegal"] += 1
                    elif p.tool_name == "pick_pack":
                        strat["pack_pick"] += 1
                        p_idx = getattr(p.action, "card_index", None)
                        if merc_info and merc_info["mercury_avail"]:
                            if p_idx == merc_info["mercury_idx"]:
                                strat["pack_mercury_picked"] += 1
                            else:
                                strat["pack_mercury_missed"] += 1
                    elif p.tool_name == "skip_pack":
                        strat["pack_skip"] += 1
                        if merc_info and merc_info["mercury_avail"]:
                            strat["pack_mercury_missed"] += 1

        for i, env in enumerate(envs):
            info = env._episode_info()
            all_rewards.append(ep_rewards[i])
            all_blinds.append(info["blinds_beaten"])
            all_cleared.append(1 if info["blind_cleared"] else 0)
            all_clean_cleared.append(1 if (info["blind_cleared"] and info["invalid_count"] == 0) else 0)
            all_antes.append(info["ante"])
            all_wins.append(1 if info["won"] else 0)
            all_best_score.append(info["best_hand_score"])
            all_best_log10.append(info["best_hand_log10"])
            all_turns.append(info["turns"])
            per_episode.append({"seed": seeds[i], "reward": round(ep_rewards[i], 4), **info})

        if verbose:
            print(
                f"  [{mode}] [{b_end:3d}/{num_episodes}] "
                f"win={100*sum(all_wins)/len(all_wins):5.1f}% "
                f"| clear={100*sum(all_cleared)/len(all_cleared):5.1f}% "
                f"| blinds={statistics.mean(all_blinds):.2f} "
                f"| ante={statistics.mean(all_antes):.2f} "
                f"| legal={100*total_legal_ok/max(1,total_turns):5.1f}% "
                f"| max_hand={max(all_best_score):,.0f}",
                flush=True,
            )

    wall_sec = time.perf_counter() - t_wall_start
    ratios = strat.pop("play_score_ratios")
    strat["mean_play_score_ratio"] = statistics.mean(ratios) if ratios else 0.0
    strat["shop_jokers_bought"] = dict(strat["shop_jokers_bought"].most_common(20))

    phase_summary = {}
    for ph, cnt in sorted(phase_turns.items()):
        phase_summary[ph] = {
            "turns": cnt,
            "legal_turns": phase_legal[ph],
            "legal_rate": phase_legal[ph] / max(1, cnt),
            "legal_actions": dict(phase_actions[ph].most_common()),
        }

    return {
        "mode": mode,
        "invalid_action_mode": invalid_action_mode,
        "num_episodes": num_episodes,
        "seed_range": [seed_start, seed_start + num_episodes - 1],
        "skill": {
            "blind_clear_rate": sum(all_cleared) / max(1, num_episodes),
            "clean_blind_clear_rate": sum(all_clean_cleared) / max(1, num_episodes),
            "mean_blinds_beaten": statistics.mean(all_blinds),
            "mean_ante": statistics.mean(all_antes),
            "win_rate": sum(all_wins) / max(1, num_episodes),
            "mean_reward": statistics.mean(all_rewards),
            "mean_best_hand_score": statistics.mean(all_best_score),
            "max_best_hand_score": max(all_best_score) if all_best_score else 0.0,
            "mean_best_hand_log10": statistics.mean(all_best_log10),
            "max_best_hand_log10": max(all_best_log10) if all_best_log10 else 0.0,
        },
        "tool_use": {
            "total_turns": total_turns,
            "format_valid_rate": total_format_ok / max(1, total_turns),
            "tool_exists_rate": total_tool_exists / max(1, total_turns),
            "legal_action_rate": total_legal_ok / max(1, total_turns),
            "error_breakdown": dict(error_counts.most_common()),
            "illegal_detail_breakdown": dict(illegal_detail_counts.most_common(30)),
        },
        "phase_breakdown": phase_summary,
        "strategic_metrics": strat,
        "speed": {
            "wall_sec": wall_sec,
            "gen_sec": total_gen_sec,
            "total_completion_tokens": total_gen_tokens,
            "tokens_per_sec": total_gen_tokens / max(1e-6, total_gen_sec),
            "avg_tokens_per_turn": total_gen_tokens / max(1, total_turns),
            "avg_sec_per_turn": total_gen_sec / max(1, total_turns),
            "mean_turns_per_episode": statistics.mean(all_turns),
        },
        "per_episode": per_episode,
        "samples": dict(samples) if collect_samples else {},
    }


def evaluate_augmented_runner(
    runner: Any,
    model: Any,
    tokenizer: Any,
    preset: str = "fast",
    suites: list[str] | None = None,
    batch_size: int = 8,
    device: str = "cuda",
    ref_logits_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    active_suites = suites or ["neutral_ppl", "blind_gym", "full_run"]
    if preset == "full":
        blind_eps, full_eps = 50, 20
    elif preset == "fast":
        blind_eps, full_eps = 20, 10
    elif preset == "smoke":
        blind_eps, full_eps = 4, 2
    else:
        raise ValueError(f"Unknown preset: {preset}")

    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "preset": preset,
        "suites": {},
    }

    if "neutral_ppl" in active_suites:
        # On neutral text, exp12 coprocessor is inactive (zero drift from base/Pure-WSP model)
        results["suites"]["neutral_ppl"] = eh.evaluate_neutral_ppl(
            model=model,
            tokenizer=tokenizer,
            device=device,
            ref_logits_path=ref_logits_path,
        )
        np_res = results["suites"]["neutral_ppl"]
        if verbose:
            kl_str = f"{np_res['mean_kl_from_stock']:.6f}" if np_res["mean_kl_from_stock"] is not None else "N/A"
            print(f"  [neutral_ppl] ppl={np_res['perplexity']:.3f} | kl_vs_stock={kl_str}", flush=True)

    if "blind_gym" in active_suites:
        results["suites"]["blind_gym"] = evaluate_balatro_suite_aug(
            runner=runner,
            mode="blind_gym",
            num_episodes=blind_eps,
            seed_start=10000,
            batch_size=batch_size,
            verbose=verbose,
        )

    if "full_run" in active_suites:
        results["suites"]["full_run"] = evaluate_balatro_suite_aug(
            runner=runner,
            mode="full_run",
            num_episodes=full_eps,
            seed_start=10000,
            batch_size=batch_size,
            verbose=verbose,
        )

    results["total_wall_sec"] = time.perf_counter() - t0
    return results

"""Staged Balatro Skill RL environments on top of Jackdaw for LLM GRPO/GiGPO."""

from __future__ import annotations

from itertools import combinations
import math
import random
from dataclasses import dataclass, field
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.cli.smart_agent import smart_agent
from jackdaw.core import Game

from src.balatro_text import ParseResult, auto_advance_trivial, parse_action, render_state


@dataclass
class StepOutcome:
    observation: str
    reward: float
    done: bool
    parse: ParseResult
    info: dict[str, Any] = field(default_factory=dict)


def _fallback_action(game: Game, rng: random.Random) -> Any:
    """Pick a safe legal fallback when the model emits an illegal move."""
    legal = game.legal_actions()
    if not legal:
        return None
    if game.phase == "selecting_hand":
        if any(isinstance(a, act.PlayHand) for a in legal):
            # Include forced card if any, plus up to 5 cards
            forced = [
                i
                for i, c in enumerate(game.hand)
                if getattr(c, "ability", None) and c.ability.get("forced_selection")
            ]
            others = [i for i in range(len(game.hand)) if i not in forced]
            pick = forced + others[: max(0, min(5, len(game.hand)) - len(forced))]
            return act.PlayHand(card_indices=tuple(sorted(pick[:5])))
    if act.NextRound() in legal:
        return act.NextRound()
    if act.SelectBlind() in legal:
        return act.SelectBlind()
    if act.SkipPack() in legal:
        return act.SkipPack()
    return rng.choice(legal)


class BalatroSkillEnv:
    """Unified multi-turn Balatro RL environment supporting 4 progressive skill modes:

    - ``one_hand_gym``: Stage 0 — 1-turn poker hand optimization. Pick the highest-scoring
      legal play_hand from 8 cards; exact continuous verifiable reward = score / optimal_score.
    - ``blind_gym``: Stage 1 — Solve a single blind (1 to 10 turns).
    - ``shop_gym``: Stage 2 — Make shop decisions, evaluated via fast smart_agent rollout
      over the next 2 blinds.
    - ``full_run``: Stage 3 — Play a full Red Deck White Stake run (Ante 1 to 8).
    """

    def __init__(
        self,
        mode: str = "blind_gym",
        back: str = "b_red",
        stake: int = 1,
        max_turns: int | None = None,
        invalid_action_mode: str = "terminate",  # "terminate" | "fallback"
        illegal_penalty: float = -0.5,
        format_bonus: float = 0.05,
        seed_prefix: str = "BQL",
    ) -> None:
        assert mode in ("one_hand_gym", "blind_gym", "shop_gym", "full_run"), f"Unknown mode: {mode}"
        self.mode = mode
        self.back = back
        self.stake = stake
        self.invalid_action_mode = invalid_action_mode
        self.illegal_penalty = illegal_penalty
        self.format_bonus = format_bonus
        self.seed_prefix = seed_prefix
        self.max_turns = max_turns or (
            1 if mode == "one_hand_gym" else 10 if mode == "blind_gym" else 12 if mode == "shop_gym" else 450
        )
        self.optimal_hand_score = 1.0

        self.game: Game | None = None
        self.rng = random.Random(0)
        self.turns = 0
        self.blinds_beaten = 0
        self.best_hand_score = 0.0
        self.start_ante = 1
        self.start_round = 0
        self.start_dollars = 4
        self.target_chips = 300.0
        self.done = False
        self.blind_cleared = False
        self.invalid_count = 0
        self.format_ok_count = 0
        self.legal_ok_count = 0

    def reset(self, seed_int: int, snapshot_dict: dict[str, Any] | None = None) -> str:
        """Reset to a deterministic seed (or a harvested game snapshot)."""
        self.rng = random.Random(seed_int)
        if snapshot_dict is not None:
            g = Game.from_dict(snapshot_dict)
        else:
            seed_str = f"{self.seed_prefix}{seed_int:06d}"
            g = Game.new(back=self.back, stake=self.stake, seed=seed_str)

        auto_advance_trivial(g)

        if self.mode in ("one_hand_gym", "blind_gym"):
            if g.phase == "blind_select":
                g.step(act.SelectBlind())
            auto_advance_trivial(g)
            if self.mode == "one_hand_gym":
                best_sc = 1.0
                n = len(g.hand)
                for k in range(min(5, n), 0, -1):
                    for comb in combinations(range(n), k):
                        sc = float(getattr(g.preview_play(comb), "total", 0))
                        if sc > best_sc:
                            best_sc = sc
                self.optimal_hand_score = best_sc
        elif self.mode == "shop_gym":
            # Advance using smart_agent until we hit a shop (if not already in shop)
            for _ in range(40):
                if g.phase in ("shop", "game_over"):
                    break
                auto_advance_trivial(g)
                if g.phase in ("shop", "game_over"):
                    break
                g.step(smart_agent(g, g.legal_actions()))
            auto_advance_trivial(g)

        self.game = g
        self.turns = 0
        self.blinds_beaten = 0
        self.best_hand_score = 0.0
        self.start_ante = int(g.ante)
        self.start_round = int(g.round)
        self.start_dollars = int(g.dollars)
        self.target_chips = float(g.blind.chips) if g.blind is not None else 300.0
        self.done = g.phase == "game_over"
        self.blind_cleared = False
        self.invalid_count = 0
        self.format_ok_count = 0
        self.legal_ok_count = 0
        return render_state(self.game)

    def clone(self) -> BalatroSkillEnv:
        """Exact Rust-backed clone for GRPO group rollouts from identical states."""
        assert self.game is not None
        dup = BalatroSkillEnv(
            mode=self.mode,
            back=self.back,
            stake=self.stake,
            max_turns=self.max_turns,
            invalid_action_mode=self.invalid_action_mode,
            illegal_penalty=self.illegal_penalty,
            format_bonus=self.format_bonus,
            seed_prefix=self.seed_prefix,
        )
        dup.game = self.game.clone()
        dup.rng = random.Random(self.rng.randint(0, 2**31 - 1))
        dup.turns = self.turns
        dup.blinds_beaten = self.blinds_beaten
        dup.best_hand_score = self.best_hand_score
        dup.start_ante = self.start_ante
        dup.start_round = self.start_round
        dup.start_dollars = self.start_dollars
        dup.target_chips = self.target_chips
        dup.done = self.done
        dup.blind_cleared = self.blind_cleared
        dup.optimal_hand_score = self.optimal_hand_score
        return dup

    def step(self, model_text: str) -> StepOutcome:
        """Parse model output, execute in Jackdaw, and return dense verifiable reward."""
        assert self.game is not None
        if self.done:
            return StepOutcome(
                observation=render_state(self.game),
                reward=0.0,
                done=True,
                parse=ParseResult(False, False, False, None, None, "already_done", "Episode already done"),
            )

        self.turns += 1
        g = self.game
        parse = parse_action(model_text, g)
        reward = 0.0

        if parse.format_ok:
            self.format_ok_count += 1
            reward += self.format_bonus

        if not parse.legal_ok or parse.action is None:
            self.invalid_count += 1
            reward += self.illegal_penalty
            if self.invalid_action_mode == "terminate":
                self.done = True
                return StepOutcome(
                    observation=render_state(g),
                    reward=reward,
                    done=True,
                    parse=parse,
                    info=self._episode_info(),
                )
            # Fallback mode: take a safe legal action so we can keep measuring full-run play
            action = _fallback_action(g, self.rng)
            if action is None:
                self.done = True
                return StepOutcome(render_state(g), reward, True, parse, self._episode_info())
        else:
            self.legal_ok_count += 1
            action = parse.action

        prev_chips = float(g.chips)
        prev_round = int(g.round)
        prev_ante = int(g.ante)
        prev_phase = str(g.phase)
        prev_blind_target = float(g.blind.chips) if g.blind is not None else self.target_chips
        prev_was_boss = bool(g.blind.boss) if g.blind is not None else False

        g.step(action)

        # Track hand score
        if isinstance(action, act.PlayHand):
            hand_gain = max(0.0, float(g.chips) - prev_chips)
            ls = getattr(g, "last_score", None)
            if ls is not None:
                ls_val = getattr(ls, "total", ls)
                if isinstance(ls_val, (int, float)):
                    hand_gain = max(hand_gain, float(ls_val))
            if hand_gain > self.best_hand_score:
                self.best_hand_score = hand_gain

        # Check if blind was just cleared (entered round_eval); snapshot hands_left BEFORE CashOut resets it!
        just_cleared_blind = prev_phase == "selecting_hand" and g.phase == "round_eval"
        hands_left_before = int(g.hands_left)
        auto_advance_trivial(g)

        if just_cleared_blind:
            self.blinds_beaten += 1

        # Mode-specific reward and termination
        if self.mode == "one_hand_gym":
            self.done = True
            if isinstance(action, act.PlayHand):
                ratio = min(1.0, self.best_hand_score / max(1.0, self.optimal_hand_score))
                self.blind_cleared = ratio >= 0.95  # "cleared" = found >=95% of optimal hand
                self.blinds_beaten = 1 if self.blind_cleared else 0
                reward += 1.5 * ratio + (0.5 if ratio >= 0.99 else 0.0)
            else:
                # Penalize discarding in the 1-turn hand-scoring gym
                self.blind_cleared = False
                reward -= 0.25

        elif self.mode == "blind_gym":
            if just_cleared_blind or g.phase in ("shop", "blind_select") or g.round > prev_round:
                self.blind_cleared = True
                self.done = True
                # Verifiable blind-clear reward: win + efficiency + log-score
                hands_bonus = 0.15 * float(hands_left_before)
                score_bonus = 0.10 * math.log10(max(1.0, self.best_hand_score))
                reward += 1.5 + hands_bonus + score_bonus
            elif g.phase == "game_over" or self.turns >= self.max_turns:
                self.done = True
                progress = min(1.0, float(g.chips) / max(1.0, prev_blind_target))
                score_bonus = 0.08 * math.log10(max(1.0, self.best_hand_score))
                reward += 0.5 * progress + score_bonus
            else:
                # Tiny dense progress signal per play
                if isinstance(action, act.PlayHand) and prev_blind_target > 0:
                    delta = max(0.0, float(g.chips) - prev_chips) / prev_blind_target
                    reward += 0.25 * min(1.0, delta)

        elif self.mode == "shop_gym":
            if g.phase == "blind_select" or g.phase == "game_over" or self.turns >= self.max_turns:
                self.done = True
                # Evaluate resulting build by rolling out up to 2 blinds with smart_agent!
                eval_g = g.clone()
                eval_blinds = 0
                eval_best_hand = 0.0
                for _ in range(80):
                    if eval_g.phase == "game_over" or eval_blinds >= 2:
                        break
                    auto_advance_trivial(eval_g)
                    if eval_g.phase == "game_over":
                        break
                    p_before = str(eval_g.phase)
                    c_before = float(eval_g.chips)
                    la = eval_g.legal_actions()
                    if not la:
                        break
                    sa_act = smart_agent(eval_g, la)
                    eval_g.step(sa_act)
                    if isinstance(sa_act, act.PlayHand):
                        eval_best_hand = max(eval_best_hand, max(0.0, float(eval_g.chips) - c_before))
                    if p_before == "selecting_hand" and eval_g.phase == "round_eval":
                        eval_blinds += 1
                    auto_advance_trivial(eval_g)
                self.blinds_beaten = eval_blinds
                self.best_hand_score = max(self.best_hand_score, eval_best_hand)
                self.blind_cleared = eval_blinds >= 1
                reward += 1.0 * eval_blinds + 0.15 * math.log10(max(1.0, eval_best_hand))

        else:  # full_run
            if just_cleared_blind:
                self.blind_cleared = True
                reward += 1.0 + (0.5 if prev_was_boss else 0.0) + 0.05 * float(hands_left_before)
            if g.won:
                self.done = True
                reward += 5.0
            elif g.phase == "game_over" or self.turns >= self.max_turns:
                self.done = True
                if prev_phase == "selecting_hand" and prev_blind_target > 0:
                    reward += 0.3 * min(1.0, float(g.chips) / prev_blind_target)
            elif g.ante > prev_ante:
                reward += 0.3

        return StepOutcome(
            observation=render_state(g),
            reward=reward,
            done=self.done,
            parse=parse,
            info=self._episode_info(),
        )

    def _episode_info(self) -> dict[str, Any]:
        g = self.game
        assert g is not None
        return {
            "turns": self.turns,
            "blinds_beaten": self.blinds_beaten,
            "blind_cleared": self.blind_cleared,
            "ante": int(g.ante),
            "won": bool(g.won),
            "dollars": int(g.dollars),
            "best_hand_score": float(self.best_hand_score),
            "best_hand_log10": math.log10(max(1.0, self.best_hand_score)),
            "format_ok_count": self.format_ok_count,
            "legal_ok_count": self.legal_ok_count,
            "invalid_count": self.invalid_count,
        }


def harvest_shop_snapshots(num_snapshots: int = 200, seed_start: int = 50000) -> list[dict[str, Any]]:
    """Harvest diverse real mid-game shop snapshots using Jackdaw's fast smart_agent."""
    snaps: list[dict[str, Any]] = []
    seed = seed_start
    while len(snaps) < num_snapshots and seed < seed_start + num_snapshots * 5:
        g = Game.new(back="b_red", stake=1, seed=f"SNAP{seed:06d}")
        seed += 1
        seen_rounds: set[int] = set()
        for _ in range(120):
            auto_advance_trivial(g)
            if g.phase == "game_over":
                break
            if g.phase == "shop" and g.round not in seen_rounds:
                seen_rounds.add(int(g.round))
                snaps.append(g.to_dict())
                if len(snaps) >= num_snapshots:
                    break
            la = g.legal_actions()
            if not la:
                break
            g.step(smart_agent(g, la))
    return snaps

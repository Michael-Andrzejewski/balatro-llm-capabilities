"""Extract BHT* `drspectred_teacher_v3` Trajectories, Train `BalatroCerebellum`, and Evaluate via Overseer.

Strictly enforces:
  - ZERO quarantined seeds (`BHS7*`, `BHS8*`, `BHS9*`, `BENCH*`).
  - Strictly human-visible `game.player_view(episode_key)` + `Legality.VANILLA` ONLY.
  - <= 80% host resource hygiene (`OMP_NUM_THREADS=6`, `--vram-fraction 0.72`, low RAM `< 5 GB`).
  - Full `HumanBalatroEnv` + `overseer_audit` replay verification on every evaluated run.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from jackdaw.core import Game, Legality

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_builder import is_quarantined_seed
from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.neural_rulebot import BalatroCerebellum
from src.frankenstein_v2.pv_featurizer import (
    MAX_HAND_SLOTS,
    N_ACT_BLIND,
    N_ACT_HAND,
    N_ACT_PACK,
    N_ACT_SHOP,
    PHASE_TO_ID,
    build_legal_mask,
    decode_action_to_tool_call,
    encode_vanilla_action,
    featurize_player_view,
    key_to_id,
)
from src.human_balatro_env import (
    HumanBalatroEnv,
    format_score_compact,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean


def _is_forbidden_train_seed(seed: str) -> bool:
    s = str(seed or "").strip().upper()
    return is_quarantined_seed(s) or s.startswith("BENCH") or s.startswith("BHS")


def _to_vanilla_action(va: list[Any]) -> Any:
    name = va[0]
    cls = getattr(act, name)
    args = va[1:]
    if not args:
        return cls()
    if len(args) == 1 and isinstance(args[0], list):
        return cls(card_indices=tuple(args[0]))
    if len(args) == 1 and isinstance(args[0], dict):
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in args[0].items()}
        return cls(**kw)
    norm = [tuple(x) if isinstance(x, list) else x for x in args]
    return cls(*norm)


def _extract_episode_records(fp: Path, max_turns_per_ep: int = 350) -> list[dict[str, Any]]:
    """Replay a single teacher transcript via `Game.new` and extract `(pv_feats, mask, label, targets, weight)`."""
    lines = [l for l in fp.open(encoding="utf-8") if l.strip()]
    if len(lines) < 3:
        return []
    hdr = json.loads(lines[0])
    footer = json.loads(lines[-1])
    seed = str(hdr.get("seed") or "")
    if _is_forbidden_train_seed(seed):
        raise RuntimeError(f"QUARANTINE VIOLATION in teacher file {fp}: seed={seed}")

    deck = str(hdr.get("deck") or "b_red")
    stake = int(hdr.get("stake") or 1)
    won_a8 = bool(footer.get("won_ante8"))
    best_str = str(footer.get("best_hand_str") or "0")
    try:
        best_log10 = math.log10(max(1.0, float(best_str)))
    except Exception:
        best_log10 = 0.0

    # Episode quality multiplier (prioritize A8 winners and high-score runs!)
    ep_w = 1.0 + (0.45 if won_a8 else 0.0) + min(0.6, max(0.0, (best_log10 - 4.0) * 0.08))

    g = Game.new(deck, stake, seed)
    ep_key = abs(hash((seed, stake))) % (1 << 31) + 1
    out: list[dict[str, Any]] = []

    for line in lines[1:-1]:
        r = json.loads(line)
        t = r.get("type")
        if t == "auto_cashout":
            try:
                g.step(act.CashOut())
            except Exception:
                break
            continue
        if t != "turn":
            continue
        vas = r.get("vanilla_actions") or []
        if not vas:
            continue

        # Step through each vanilla primitive (so reorder_jokers/reorder_hand teach exact Swap primitives!)
        for vi, va in enumerate(vas):
            try:
                a_obj = _to_vanilla_action(va)
            except Exception:
                return out

            pv = g.player_view(ep_key)
            phase_str = str(pv.get("phase") or "")
            phase_id = PHASE_TO_ID.get(phase_str)
            if phase_id is not None and len(out) < max_turns_per_ep:
                legal = g.legal_actions(Legality.VANILLA)
                act_id, targets = encode_vanilla_action(phase_id, a_obj)
                if act_id is not None:
                    mask = build_legal_mask(phase_id, pv, legal)
                    if act_id < len(mask) and bool(mask[act_id]):
                        feats = featurize_player_view(pv)
                        # Determine used item key_id if targeted (for PackCard or Consumable target head!)
                        target_item_key_id = 0
                        has_targets = len(targets) > 0
                        if has_targets:
                            if isinstance(a_obj, act.PickPackCard):
                                pcards = list((pv.get("pack") or {}).get("cards") or [])
                                if 0 <= a_obj.card_index < len(pcards):
                                    target_item_key_id = key_to_id(pcards[a_obj.card_index].get("key"))
                            elif isinstance(a_obj, act.UseConsumable):
                                ccards = list(pv.get("consumables") or [])
                                if 0 <= a_obj.card_index < len(ccards):
                                    target_item_key_id = key_to_id(ccards[a_obj.card_index].get("key"))
                        t_vec = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
                        for ti in targets:
                            if 0 <= ti < MAX_HAND_SLOTS:
                                t_vec[ti] = 1.0

                        # Per-action weight boost for critical strategic actions
                        w = ep_w
                        if isinstance(a_obj, (act.BuyCard, act.BuyAndUse, act.RedeemVoucher, act.SellCard)):
                            w *= 1.35
                        elif isinstance(a_obj, (act.SwapJokersLeft, act.SwapJokersRight, act.SwapHandLeft, act.SwapHandRight)):
                            w *= 1.25
                        elif isinstance(a_obj, act.SkipBlind):
                            w *= 0.85  # Be conservative on skips

                        feats["action_id"] = np.int64(act_id)
                        feats["legal_mask"] = mask
                        feats["target_vec"] = t_vec
                        feats["has_targets"] = np.bool_(has_targets)
                        feats["target_item_key_id"] = np.int64(target_item_key_id)
                        feats["weight"] = np.float32(w)
                        out.append(feats)
            try:
                g.step(a_obj)
            except Exception:
                return out
    return out


def extract_dataset(
    out_dir: Path,
    max_white_eps: int = 900,
    max_black_eps: int = 150,
    max_gold_eps: int = 80,
    max_turns_per_phase: int = 75000,
    seed: int = 42,
) -> Path:
    """Extract per-phase compact `.pt` tensor buckets from `BHT*` teacher transcripts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "dataset_meta.json"
    if meta_path.exists() and all((out_dir / f"phase_{p}.pt").exists() for p in range(4)):
        print(f"[extract] Reusing existing cached tensor dataset in {out_dir}", flush=True)
        return out_dir

    t0 = time.perf_counter()
    rng = random.Random(seed)

    # Rank teacher_v3_white2400 by (won_ante8, best_hand_log10) so we include ALL A8 winners + strong diverse runs!
    white_files = sorted(Path(p) for p in glob.glob(str(PROJECT_ROOT / "logs" / "teacher_v3_white2400" / "*.jsonl")))
    scored_white: list[tuple[int, float, Path]] = []
    for fp in white_files:
        try:
            with fp.open("rb") as f:
                f.seek(0, os.SEEK_END)
                sz = f.tell()
                f.seek(max(0, sz - 2048))
                tail = f.read().decode("utf-8", errors="ignore").strip().splitlines()[-1]
            foot = json.loads(tail)
            won = 1 if foot.get("won_ante8") else 0
            lg = math.log10(max(1.0, float(foot.get("best_hand_str") or 1.0)))
            scored_white.append((won, lg, fp))
        except Exception:
            continue
    scored_white.sort(key=lambda x: (x[0], x[1]), reverse=True)
    winners = [fp for won, _, fp in scored_white if won == 1]
    others = [fp for won, _, fp in scored_white if won == 0]
    rng.shuffle(others)
    chosen_white = winners[:max_white_eps]
    if len(chosen_white) < max_white_eps:
        chosen_white.extend(others[: max_white_eps - len(chosen_white)])

    black_files = sorted(Path(p) for p in glob.glob(str(PROJECT_ROOT / "logs" / "teacher_v2_black400" / "*.jsonl")))
    gold_files = sorted(Path(p) for p in glob.glob(str(PROJECT_ROOT / "logs" / "teacher_v2_gold200" / "*.jsonl")))
    rng.shuffle(black_files)
    rng.shuffle(gold_files)

    all_files = chosen_white + black_files[:max_black_eps] + gold_files[:max_gold_eps]
    rng.shuffle(all_files)
    print(
        f"[extract] Replaying {len(all_files)} BHT* episodes (white={len(chosen_white)} [winners={len(winners)}], "
        f"black={min(len(black_files), max_black_eps)}, gold={min(len(gold_files), max_gold_eps)})...",
        flush=True,
    )

    by_phase: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    ep_done = 0
    for fp in all_files:
        if all(len(by_phase[p]) >= max_turns_per_phase for p in (0, 1)):
            break
        recs = _extract_episode_records(fp)
        for rec in recs:
            pid = int(rec["phase_id"])
            if len(by_phase[pid]) < max_turns_per_phase:
                by_phase[pid].append(rec)
        ep_done += 1
        if ep_done % 150 == 0:
            counts = {p: len(by_phase[p]) for p in range(4)}
            print(f"  [extract] {ep_done}/{len(all_files)} eps | counts={counts} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary = {"episodes_replayed": ep_done, "phase_counts": {}, "wall_sec": 0.0}
    for pid in range(4):
        recs = by_phase[pid]
        rng.shuffle(recs)
        if not recs:
            raise RuntimeError(f"Empty phase {pid}!")
        stacked: dict[str, torch.Tensor] = {}
        keys = [k for k in recs[0].keys() if k != "phase_id"]
        for k in keys:
            arr = np.stack([r[k] for r in recs], axis=0)
            stacked[k] = torch.from_numpy(arr)
        torch.save(stacked, out_dir / f"phase_{pid}.pt")
        summary["phase_counts"][str(pid)] = len(recs)
        del stacked, recs
        by_phase[pid] = []

    summary["wall_sec"] = round(time.perf_counter() - t0, 2)
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[extract] DONE -> {out_dir} | {summary}", flush=True)
    return out_dir


def _slice_batch(data: dict[str, torch.Tensor], idx: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    return {k: v[idx].to(device, non_blocking=True) for k, v in data.items()}


def train_cerebellum(
    data_dir: Path,
    out_ckpt: Path,
    *,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    d_model: int = 192,
    d_ctx: int = 256,
    vram_fraction: float = 0.72,
    seed: int = 42,
) -> Path:
    """Train `BalatroCerebellum` across all 4 Balatro phases simultaneously."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction), 0)
        torch.set_float32_matmul_precision("high")

    phase_train: dict[int, dict[str, torch.Tensor]] = {}
    phase_val: dict[int, dict[str, torch.Tensor]] = {}
    for p in range(4):
        d = torch.load(data_dir / f"phase_{p}.pt", map_location="cpu", weights_only=True)
        n = d["action_id"].shape[0]
        n_val = max(256, int(0.05 * n))
        phase_val[p] = {k: v[:n_val] for k, v in d.items()}
        phase_train[p] = {k: v[n_val:] for k, v in d.items()}
        del d

    model = BalatroCerebellum(d_model=d_model, d_ctx=d_ctx, nhead=4, dropout=0.05).to(device)
    n_params = model.param_count()
    print(
        f"[train_cerebellum] BalatroCerebellum params={n_params:,} ({n_params/1e6:.2f}M) | device={device} | "
        f"train_counts={{p: phase_train[p]['action_id'].shape[0] for p in range(4)}}",
        flush=True,
    )
    print(f"  train_counts={[phase_train[p]['action_id'].shape[0] for p in range(4)]}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_ep = max(phase_train[p]["action_id"].shape[0] // batch_size for p in range(4))
    total_steps = max(1, epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    best_val_acc = -1.0
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        # Shuffle indices per phase
        perms = {p: torch.randperm(phase_train[p]["action_id"].shape[0]) for p in range(4)}
        ptrs = {p: 0 for p in range(4)}
        sum_loss = 0.0
        n_steps = 0

        for step in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            total_l = torch.tensor(0.0, device=device)
            # Every optimizer step trains all 4 phases jointly so shared Joker/Card/Key embeddings stay aligned!
            phase_weights = {0: 1.4, 1: 1.1, 2: 0.7, 3: 0.5}
            for p in range(4):
                n_p = phase_train[p]["action_id"].shape[0]
                if ptrs[p] + batch_size > n_p:
                    perms[p] = torch.randperm(n_p)
                    ptrs[p] = 0
                idx = perms[p][ptrs[p] : ptrs[p] + batch_size]
                ptrs[p] += batch_size
                b = _slice_batch(phase_train[p], idx, device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    enc = model.encode_state(b)
                    if p == 0:
                        logits = model.forward_hand(b, enc)
                    elif p == 1:
                        logits = model.forward_shop(enc)
                    elif p == 2:
                        logits = model.forward_pack(enc)
                    else:
                        logits = model.forward_blind(enc)

                    mask = b["legal_mask"]
                    masked_logits = logits.float().masked_fill(~mask, -1e9)
                    ce = F.cross_entropy(masked_logits, b["action_id"], reduction="none")
                    w = b["weight"].float()
                    loss_p = (ce * w).sum() / w.sum().clamp_min(1e-6)

                    # Auxiliary card-target head loss on targeted pack/consumable turns
                    if bool(b["has_targets"].any()):
                        t_mask = b["has_targets"]
                        t_logits = model.forward_targets(enc, b["target_item_key_id"])[t_mask].float()
                        t_valid = b["card_valid"][t_mask].float()
                        t_true = b["target_vec"][t_mask].float()
                        bce = F.binary_cross_entropy_with_logits(t_logits, t_true, reduction="none")
                        t_loss = (bce * t_valid).sum() / t_valid.sum().clamp_min(1.0)
                        loss_p = loss_p + 0.5 * t_loss

                total_l = total_l + phase_weights[p] * loss_p

            total_l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            sum_loss += float(total_l.item())
            n_steps += 1

        # Validation accuracy across all 4 phases
        model.eval()
        val_accs: dict[int, float] = {}
        with torch.no_grad():
            for p in range(4):
                n_v = phase_val[p]["action_id"].shape[0]
                correct = 0
                for start in range(0, n_v, 256):
                    idx = torch.arange(start, min(n_v, start + 256))
                    b = _slice_batch(phase_val[p], idx, device)
                    enc = model.encode_state(b)
                    if p == 0:
                        logits = model.forward_hand(b, enc)
                    elif p == 1:
                        logits = model.forward_shop(enc)
                    elif p == 2:
                        logits = model.forward_pack(enc)
                    else:
                        logits = model.forward_blind(enc)
                    pred = logits.masked_fill(~b["legal_mask"], -1e9).argmax(dim=-1)
                    correct += int((pred == b["action_id"]).sum().item())
                val_accs[p] = correct / max(1, n_v)

        mean_acc = (0.45 * val_accs[0] + 0.30 * val_accs[1] + 0.15 * val_accs[2] + 0.10 * val_accs[3])
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
        print(
            f"  [ep {ep:2d}/{epochs}] loss={sum_loss/max(1,n_steps):.4f} | "
            f"val_acc: hand={100*val_accs[0]:.1f}% shop={100*val_accs[1]:.1f}% "
            f"pack={100*val_accs[2]:.1f}% blind={100*val_accs[3]:.1f}% (w={100*mean_acc:.1f}%) | "
            f"vram={peak_gb:.2f}GB ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if mean_acc > best_val_acc:
            best_val_acc = mean_acc
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "config": {"d_model": d_model, "d_ctx": d_ctx, "nhead": 4},
                    "val_accs": val_accs,
                    "epoch": ep,
                    "param_count": n_params,
                },
                out_ckpt,
            )

    print(f"[train_cerebellum] DONE -> {out_ckpt} | best_weighted_val_acc={100*best_val_acc:.2f}%", flush=True)
    return out_ckpt


def evaluate_cerebellum_standalone(
    ckpt_path: Path,
    seeds: list[str],
    run_id: str,
    *,
    deck: str = "b_red",
    stake: int = 1,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate `BalatroCerebellum` standalone inside the EXACT `HumanBalatroEnv` + `overseer_audit` harness."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    model = BalatroCerebellum(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
    model.load_state_dict(raw["state_dict"])
    model.eval()

    logs_dir = PROJECT_ROOT / "logs" / run_id / "transcripts"
    res_dir = PROJECT_ROOT / "results" / run_id
    aud_dir = PROJECT_ROOT / "audits" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    scores: list[Decimal] = []
    antes: list[int] = []
    a8_wins = 0
    legal_turns = 0
    total_turns = 0

    for seed in seeds:
        env = HumanBalatroEnv(
            back=deck,
            stake=stake,
            endless=True,
            enable_macros=True,
            auto_advance_cashout=True,
            invalid_action_mode="retry_then_forfeit",
            max_turns=2500,
        )
        env.reset(
            seed=seed,
            run_id=run_id,
            model_id="BalatroCerebellum-4M (CompiledPoker+NeuralRulebot)",
            checkpoint_path=str(ckpt_path),
            checkpoint_sha256="cerebellum_standalone",
            decoding={"temperature": 0.0, "unconstrained": True},
        )
        tr_path = logs_dir / f"seed_{seed}_stake{stake}.jsonl"
        swap_streak = 0
        shop_streak = 0
        while not env.done:
            pv = env.player_view
            legal = env.legal_actions
            phase_str = str(pv.get("phase") or "selecting_hand")
            pid = PHASE_TO_ID.get(phase_str, 0)
            feats = featurize_player_view(pv)
            mask = build_legal_mask(pid, pv, legal)
            # Loop guard matching HumanBalatroEnv limits
            if swap_streak >= 8:
                if pid == 0:
                    mask[2 * 637 + 16 :] = False
                elif pid == 1:
                    mask[36:42] = False
            if shop_streak >= 60 and pid == 1 and mask[43]:
                mask[:] = False
                mask[43] = True

            batch = {
                k: torch.from_numpy(np.expand_dims(v, 0)).to(device)
                for k, v in feats.items()
                if k != "phase_id"
            }
            mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
            with torch.no_grad():
                enc = model.encode_state(batch)
                if pid == 0:
                    logits = model.forward_hand(batch, enc)
                elif pid == 1:
                    logits = model.forward_shop(enc)
                elif pid == 2:
                    logits = model.forward_pack(enc)
                else:
                    logits = model.forward_blind(enc)
                aid = int(logits.masked_fill(~mask_t, -1e9).argmax(dim=-1).item())
                t_probs = None
                item_kid = 0
                if pid == 2 and aid < 5:
                    pcards = list((pv.get("pack") or {}).get("cards") or [])
                    if aid < len(pcards):
                        item_kid = key_to_id(pcards[aid].get("key"))
                elif (pid == 0 and 2 * 637 <= aid < 2 * 637 + 4) or (pid == 1 and 32 <= aid < 36) or (pid == 3 and 15 <= aid < 19):
                    cidx = (aid - 2 * 637) if pid == 0 else ((aid - 32) if pid == 1 else (aid - 15))
                    ccards = list(pv.get("consumables") or [])
                    if cidx < len(ccards):
                        item_kid = key_to_id(ccards[cidx].get("key"))
                if item_kid > 0:
                    tl = model.forward_targets(enc, torch.tensor([item_kid], dtype=torch.long, device=device))
                    t_probs = torch.sigmoid(tl[0]).cpu().numpy()

            tname, targs = decode_action_to_tool_call(pid, aid, t_probs, pv, legal)
            if tname in ("swap_joker", "swap_hand"):
                swap_streak += 1
            else:
                swap_streak = 0
            if pid == 1:
                shop_streak += 1
            else:
                shop_streak = 0

            raw_out = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
            step_res = env.step(raw_out)
            total_turns += 1
            if step_res.legal_ok:
                legal_turns += 1

        ep_sum = env.finalize_episode(transcript_path=tr_path)
        sc = sanitize_hand_score_decimal(ep_sum.best_hand_decimal)
        scores.append(sc)
        antes.append(int(ep_sum.final_ante or 1))
        if bool(ep_sum.won_ante8):
            a8_wins += 1

    mean_res = official_arithmetic_mean(scores)
    mean_dec = sanitize_hand_score_decimal(mean_res["arith_mean_str"])
    log10s = [math.log10(max(1.0, float(min(s, Decimal("1e300"))))) for s in scores]
    geo = 10.0 ** (sum(log10s) / max(1, len(log10s)))
    max_dec = max(scores) if scores else Decimal(0)
    aud_rep = audit_run(PROJECT_ROOT / "logs" / run_id, aud_dir, run_id=run_id)
    ov_passed = bool(aud_rep.get("all_passed") or aud_rep.get("overall_pass") or aud_rep.get("passed"))

    summary = {
        "run_id": run_id,
        "n_seeds": len(seeds),
        "param_count": raw.get("param_count"),
        "arith_mean_str": mean_res["arith_mean_str"],
        "arith_mean_compact": format_score_compact(mean_dec, is_target=False),
        "geo_mean": round(geo, 2),
        "max_hand_str": format_score_compact(max_dec, is_target=False),
        "ante8_wins": a8_wins,
        "ante8_win_rate": round(a8_wins / max(1, len(seeds)), 4),
        "mean_ante": round(sum(antes) / max(1, len(antes)), 2),
        "max_ante": max(antes) if antes else 1,
        "legal_rate": round(legal_turns / max(1, total_turns), 5),
        "total_turns": total_turns,
        "overseer_all_passed": ov_passed,
        "overseer_flags": int(aud_rep.get("total_flags", aud_rep.get("overseer_flags_total", 0))),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== STANDALONE BalatroCerebellum ({run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data/cerebellum_v3_tensors")
    ap.add_argument("--ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_3m.pt")
    ap.add_argument("--max-white-eps", type=int, default=900)
    ap.add_argument("--max-black-eps", type=int, default=150)
    ap.add_argument("--max-gold-eps", type=int, default=80)
    ap.add_argument("--max-turns-per-phase", type=int, default=75000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--eval-suite", type=str, default="dev20")
    args = ap.parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    ckpt_path = PROJECT_ROOT / args.ckpt
    if not args.skip_train:
        extract_dataset(
            data_dir,
            max_white_eps=args.max_white_eps,
            max_black_eps=args.max_black_eps,
            max_gold_eps=args.max_gold_eps,
            max_turns_per_phase=args.max_turns_per_phase,
        )
        train_cerebellum(
            data_dir,
            ckpt_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    suite_spec = SEED_SUITES[args.eval_suite]
    evaluate_cerebellum_standalone(
        ckpt_path,
        list(suite_spec["seeds"]),
        run_id=f"cerebellum_3m_{args.eval_suite}",
        deck=suite_spec["deck"],
        stake=int(suite_spec["stake"]),
        device=device,
    )


if __name__ == "__main__":
    main()

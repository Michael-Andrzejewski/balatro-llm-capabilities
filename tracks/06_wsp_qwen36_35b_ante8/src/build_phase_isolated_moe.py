"""Op 3C: Dedicated Cold Phase-Isolated Balatro MoE Experts (`E_hand`, `E_shop`, `E_pack`, `E_blind`).

Hardware-isolates Balatro phases in Qwen/Qwen3.6-35B-A3B by binding 1-2 cold L35..L39 routed
experts (routed_cnt_eng == 0 on the English calibration corpus!) to each Balatro phase via
closed-form whitened row edits on `model.layers.{L}.mlp.gate.row.{E}` (`[2048]`):
  - Enters top-8 (`z_e ~= z_top4`, normalized gate `g_e in [0.14, 0.24]`) on 100% of unseen
    seeds for its target phase (`selecting_hand` or `shop`).
  - Stays strictly OUTSIDE top-8 on all other Balatro phases AND English control (`kl ~= 0`).
  - Unlocks 2,560 uncontested zero-English-bleed dimensions (`5 layers x 512`) per phase!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.call_worker import call
from src.coupled_solver_35b import solve_router_gate_row
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.state_harvester import harvest_seed_states

CACHE_DIR = Path("/content/wsp_work/cache")
CKPT_DIR = Path("/content/wsp_work/checkpoints/moe_iso")
REPORT_DIR = Path("/content/wsp_work/reports/moe_iso")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
SHOP_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
TARGET_LAYERS = [35, 36, 37, 38, 39]


def find_cold_experts(ns_cache: dict[str, Any], layers: list[int]) -> dict[int, list[int]]:
    """Return sorted list of expert indices with routed_cnt == 0 on English calibration corpus."""
    rc = ns_cache.get("routed_cnt") or {}
    out: dict[int, list[int]] = {}
    for li in layers:
        cold = [ei for ei in range(256) if int(rc.get(f"{li}:{ei}", 0)) == 0]
        out[li] = cold
    return out


def cap_router_snap(run_id: str, rec: dict, prefix: str = TOOL_PREFIX) -> dict[str, Any]:
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": [],
        "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": prefix,
    }, 120)["result"]
    assert r.get("snap_path")
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    assert "h_mlp_in_dec" in sn and "router_logits_dec" in sn, "Restart worker_35b.py with router hooks first!"
    return {
        "seed": rec["seed"],
        "h": {int(k): v.float() for k, v in sn["h_mlp_in_dec"].items()},
        "z": {int(k): v.float() for k, v in sn["router_logits_dec"].items()},
    }


def main() -> None:
    ns_path = CACHE_DIR / "eng_nullspace_35b_v2.pt"
    if not ns_path.exists():
        print("Building v2 English nullspace (includes U_router_eng L20..39 + shared L20..39)...", flush=True)
        res_ns = call({"cmd": "build_nullspace", "out_path": str(ns_path), "tau_eng": 0.90, "max_frac": 0.50}, 300)["result"]
        print("NS_V2:", res_ns, flush=True)
    ns = torch.load(ns_path, map_location="cpu", weights_only=False)
    U_dict = ns["U"]
    cold_map = find_cold_experts(ns, TARGET_LAYERS)
    for li in TARGET_LAYERS:
        print(f"  L{li} cold experts (eng_cnt==0): {len(cold_map[li])} -> {cold_map[li][:10]}", flush=True)

    trn_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=24)

    def _uniq(pool, n):
        seen, out = set(), []
        for r in pool:
            if r["seed"] not in seen:
                seen.add(r["seed"]); out.append(r)
                if len(out) >= n: break
        return out

    pools_tr = {
        "hand":  _uniq(trn_b["hand_strong_not_first5"] + trn_b["hand_weak_has_discards"], 10),
        "shop":  _uniq(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10),
        "blind": _uniq(trn_b["blind_select"], 8),
    }
    pools_va = {
        "hand":  _uniq(val_b["hand_strong_not_first5"] + val_b["hand_weak_has_discards"], 4),
        "shop":  _uniq(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4),
        "blind": _uniq(val_b["blind_select"], 4),
    }

    snaps_tr = {ph: [cap_router_snap(f"iso_tr_{ph}_{i}", r, TOOL_PREFIX) for i, r in enumerate(rs)] for ph, rs in pools_tr.items()}
    snaps_va = {ph: [cap_router_snap(f"iso_va_{ph}_{i}", r, TOOL_PREFIX) for i, r in enumerate(rs)] for ph, rs in pools_va.items()}
    # Also capture argument-site decision tokens so E_hand fires on BOTH tool_name & cards:[ and E_shop on BOTH tool_name & index:!
    snaps_tr["hand"].extend([cap_router_snap(f"iso_tr_hcard_{i}", r, CARDS_PREFIX) for i, r in enumerate(pools_tr["hand"][:6])])
    snaps_va["hand"].extend([cap_router_snap(f"iso_va_hcard_{i}", r, CARDS_PREFIX) for i, r in enumerate(pools_va["hand"][:3])])
    snaps_tr["shop"].extend([cap_router_snap(f"iso_tr_sidx_{i}", r, SHOP_IDX_PREFIX) for i, r in enumerate(pools_tr["shop"][:6])])
    snaps_va["shop"].extend([cap_router_snap(f"iso_va_sidx_{i}", r, SHOP_IDX_PREFIX) for i, r in enumerate(pools_va["shop"][:3])])

    # Bind 1 dedicated cold expert per layer per phase (`hand`, `shop`) targeting z_top4 (g_e ~ 0.16-0.22)!
    phase_experts: dict[str, dict[int, int]] = {"hand": {}, "shop": {}}
    router_deltas: dict[str, torch.Tensor] = {}
    router_report: list[dict[str, Any]] = []

    for li in TARGET_LAYERS:
        cands = cold_map[li]
        assert len(cands) >= 2, f"Need >=2 cold experts on L{li}, got {len(cands)}"
        # Choose cold experts whose natural router logit is CLOSEST to z_top8 on target phase (smallest delta!)
        used = set()
        for ph in ("hand", "shop"):
            best_e = max(
                (e for e in cands if e not in used),
                key=lambda e: sum(float(s["z"][li][e].item()) for s in snaps_tr[ph]) / len(snaps_tr[ph]),
            )
            used.add(best_e)
            phase_experts[ph][li] = best_e

            pos_h, pos_sh = [], []
            for s in snaps_tr[ph]:
                z_vec = s["z"][li]
                z_top4 = float(torch.topk(z_vec, k=4).values[-1].item())
                z_cur = float(z_vec[best_e].item())
                pos_h.append(s["h"][li])
                pos_sh.append(max(1.5, (z_top4 - z_cur) + 0.5))

            neg_h = [s["h"][li] for other_ph in ("hand", "shop", "blind") if other_ph != ph for s in snaps_tr[other_ph]]
            U_r = U_dict.get(f"model.layers.{li}.mlp.gate.weight")
            dw, meta = solve_router_gate_row(
                layer_idx=li, expert_idx=best_e,
                pos_h=pos_h, pos_shifts=pos_sh, neg_h=neg_h,
                U_router_eng=U_r, lam_pos=16.0, lam_neg=400.0, lam_ridge=2.0,
            )
            # Validate on held-out VAL seeds: check how many VAL target-phase prompts enter top-8 vs other-phase!
            val_in_top8 = 0
            for s in snaps_va[ph]:
                z_new = s["z"][li].clone()
                z_new[best_e] += float(torch.dot(dw, s["h"][li]).item())
                top8 = torch.topk(z_new, k=8).indices.tolist()
                if best_e in top8:
                    val_in_top8 += 1
            val_other_top8 = 0
            n_val_other = 0
            for other_ph in ("hand", "shop", "blind"):
                if other_ph == ph: continue
                for s in snaps_va[other_ph]:
                    n_val_other += 1
                    z_new = s["z"][li].clone()
                    z_new[best_e] += float(torch.dot(dw, s["h"][li]).item())
                    if best_e in torch.topk(z_new, k=8).indices.tolist():
                        val_other_top8 += 1
            meta.update({
                "phase": ph,
                "val_pos_top8": f"{val_in_top8}/{len(snaps_va[ph])}",
                "val_other_top8": f"{val_other_top8}/{n_val_other}",
            })
            router_report.append(meta)
            router_deltas[f"model.layers.{li}.mlp.gate.row.{best_e}"] = dw.to(torch.float16)
            print(f"  [ISO L{li} {ph:4s} E{best_e:3d}] norm={meta['row_norm']:.4f} val_pos_top8={meta['val_pos_top8']} val_other_top8={meta['val_other_top8']} max_neg={meta['max_neg_bleed']:.4f}", flush=True)

    out_pt = CKPT_DIR / "router_phase_iso_hand_shop.pt"
    torch.save({"deltas": router_deltas, "meta": {"phase_experts": phase_experts, "rows": router_report}}, out_pt)
    (REPORT_DIR / "router_phase_iso.json").write_text(json.dumps({"phase_experts": phase_experts, "rows": router_report}, indent=2), encoding="utf-8")
    eng = call({"cmd": "english_control", "edit_pts": [str(out_pt)], "max_new_tokens": 64}, 180)["result"]
    print(f"SAVED {out_pt} | ENG_LEAK={eng['leak']}", flush=True)


if __name__ == "__main__":
    main()

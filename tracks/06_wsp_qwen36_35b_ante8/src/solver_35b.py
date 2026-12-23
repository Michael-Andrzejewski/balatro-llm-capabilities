"""Pure CPU 0-SGD Multi-Component MoE Joint-OLS Solver for Qwen/Qwen3.6-35B-A3B.

Supports exact closed-form Joint-OLS inside the English nullspace P_eng across:
  - Full-Attention `self_attn.o_proj.weight` ([2048, 4096], e.g. L31/35/39)
  - GatedDeltaNet `linear_attn.out_proj.weight` ([2048, 4096], e.g. L32..38)
  - Shared Expert `mlp.shared_expert.down_proj.weight` ([2048, 512], e.g. L31..39)
  - Active Routed Experts `mlp.experts.down_proj.<E>` ([2048, 512], e.g. L35..39)

Uses exact untied `lm_head.weight` and Qwen3.5/3.6 `(1 + gamma)` RMSNorm,
Gram-Schmidt orthogonal negative bans / pure-positive pushes, thin-QR singular
values, inverse-variance optimal layer allocation, and fast CPU LOOCV checks.
"""

from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

DEFAULT_MODEL_DIR = "/content/hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7"
DEFAULT_NS_PATH = Path("/content/wsp_work/cache/eng_nullspace_35b.pt")


class Qwen36UnembedHelper:
    """Loads exact Qwen3.6-35B-A3B `(1 + gamma)` RMSNorm + untied `lm_head.weight` rows on CPU."""

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR) -> None:
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        wm = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
        self.lm_key = "lm_head.weight"
        self.norm_key = "model.language_model.norm.weight"
        self.lm_path = os.path.join(model_dir, wm[self.lm_key])
        self.norm_path = os.path.join(model_dir, wm[self.norm_key])
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        with safe_open(self.norm_path, framework="pt", device="cpu") as f:
            self.gamma = f.get_tensor(self.norm_key).float()
        self._row_cache: dict[str, torch.Tensor] = {}
        self._orth_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    def token_id(self, token_str: str) -> int:
        if token_str in self.tok.get_vocab():
            return int(self.tok.convert_tokens_to_ids(token_str))
        ids = self.tok.encode(token_str, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Token {token_str!r} is not a single token ID: {ids}")
        return int(ids[0])

    def token_vec(self, token_str: str) -> torch.Tensor:
        if token_str not in self._row_cache:
            tid = self.token_id(token_str)
            with safe_open(self.lm_path, framework="pt", device="cpu") as f:
                sl = f.get_slice(self.lm_key)
                self._row_cache[token_str] = sl[tid, :].float().clone()
        return self._row_cache[token_str]

    def w_tok(self, rms_final: float, token_str: str) -> torch.Tensor:
        return ((1.0 + self.gamma) * self.token_vec(token_str)) / float(rms_final)

    def u_pair(self, rms_final: float, pos_tok: str, neg_tok: str) -> torch.Tensor:
        return ((1.0 + self.gamma) * (self.token_vec(pos_tok) - self.token_vec(neg_tok))) / float(rms_final)

    def v_orth_pure_pos(self, rms_final: float, target_tok: str, protect_toks: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-positive +w_target projected strictly orthogonal to `protect_toks` (cached at rms=1!)."""
        key = ("pos", target_tok, tuple(protect_toks))
        if key not in self._orth_cache:
            wt = self.w_tok(1.0, target_tok)
            if protect_toks:
                W_p = torch.stack([self.w_tok(1.0, t) for t in protect_toks], dim=1)
                Q, _ = torch.linalg.qr(W_p, mode="reduced")
                v = wt - Q @ (Q.T @ wt)
            else:
                v = wt.clone()
            denom = float(torch.dot(v, wt).item())
            assert denom > 1e-9, f"Degenerate pure-pos direction for {target_tok!r}"
            self._orth_cache[key] = ((v / denom).contiguous(), wt.contiguous())
        v1, wt1 = self._orth_cache[key]
        r = float(rms_final)
        return (v1 * r).contiguous(), (wt1 / r).contiguous()

    def v_orth_neg_ban(self, rms_final: float, bad_tok: str, protect_toks: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-negative -w_bad projected strictly orthogonal to `protect_toks` (dot(v, w_bad) == -1.0, cached at rms=1!)."""
        key = ("neg", bad_tok, tuple(protect_toks))
        if key not in self._orth_cache:
            wb = -self.w_tok(1.0, bad_tok)
            if protect_toks:
                W_p = torch.stack([self.w_tok(1.0, t) for t in protect_toks], dim=1)
                Q, _ = torch.linalg.qr(W_p, mode="reduced")
                v = wb - Q @ (Q.T @ wb)
            else:
                v = wb.clone()
            denom = float(torch.dot(v, wb).item())
            assert denom > 1e-9, f"Degenerate neg-ban direction for {bad_tok!r}"
            self._orth_cache[key] = ((v / denom).contiguous(), wb.contiguous())
        v1, wb1 = self._orth_cache[key]
        r = float(rms_final)
        return (v1 * r).contiguous(), (wb1 / r).contiguous()

    def v_orth_pair(self, rms_final: float, pos_tok: str, neg_tok: str, protect_toks: list[str] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Bilateral (w_pos - w_neg) optionally orthogonalized against extra protect_toks (cached at rms=1!)."""
        key = ("pair", pos_tok, neg_tok, tuple(protect_toks or ()))
        if key not in self._orth_cache:
            u = self.u_pair(1.0, pos_tok, neg_tok)
            if protect_toks:
                W_p = torch.stack([self.w_tok(1.0, t) for t in protect_toks], dim=1)
                Q, _ = torch.linalg.qr(W_p, mode="reduced")
                v = u - Q @ (Q.T @ u)
            else:
                v = u.clone()
            denom = float(torch.dot(v, u).item())
            assert denom > 1e-9, f"Degenerate pair direction for {pos_tok!r} vs {neg_tok!r}"
            self._orth_cache[key] = ((v / denom).contiguous(), u.contiguous())
        v1, u1 = self._orth_cache[key]
        r = float(rms_final)
        return (v1 * r).contiguous(), (u1 / r).contiguous()


@dataclass
class ThinSnap35B:
    name: str
    path: str
    rms_final: float
    final_margin: float
    u_exact: torch.Tensor
    attn: dict[int, torch.Tensor]
    gdn: dict[int, torch.Tensor]
    shared: dict[int, torch.Tensor]
    routed: dict[tuple[int, int], torch.Tensor]  # (layer, expert) -> g_e * act_e [512]
    nd_attn: dict[int, torch.Tensor] = field(default_factory=dict)
    nd_gdn: dict[int, torch.Tensor] = field(default_factory=dict)
    nd_shared: dict[int, torch.Tensor] = field(default_factory=dict)
    nd_routed: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)


def load_thin_snap(path: str, *, name: str | None = None, keep_nondec: bool = True, nondec_cap: int = 48) -> ThinSnap35B:
    sn = torch.load(path, map_location="cpu", weights_only=False)

    def _cap(d: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        out = {}
        for k, v in (d or {}).items():
            X = v.float()
            if X.shape[0] > nondec_cap:
                idx = torch.linspace(0, X.shape[0] - 1, nondec_cap).long()
                X = X[idx]
            out[int(k)] = X.clone()
        return out

    routed: dict[tuple[int, int], torch.Tensor] = {}
    for li, dm in (sn.get("routed_act_dec") or {}).items():
        for ei, (_gw, vec) in dm.items():
            routed[(int(li), int(ei))] = vec.float().clone()

    nd_routed: dict[tuple[int, int], torch.Tensor] = {}
    if keep_nondec:
        for li, nm in (sn.get("routed_act_nd") or {}).items():
            for ei, mat in nm.items():
                X = mat.float()
                if X.shape[0] > nondec_cap:
                    idx = torch.linspace(0, X.shape[0] - 1, nondec_cap).long()
                    X = X[idx]
                nd_routed[(int(li), int(ei))] = X.clone()

    thin = ThinSnap35B(
        name=name or os.path.basename(path),
        path=path,
        rms_final=float(sn["rms_final"]),
        final_margin=float(sn.get("final_margin", 0.0)),
        u_exact=sn["u_exact"].float().clone(),
        attn={int(k): v.float().clone() for k, v in (sn.get("attn_o_in_dec") or {}).items()},
        gdn={int(k): v.float().clone() for k, v in (sn.get("gdn_out_in_dec") or {}).items()},
        shared={int(k): v.float().clone() for k, v in (sn.get("shared_act_dec") or {}).items()},
        routed=routed,
        nd_attn=_cap(sn.get("attn_o_in_nd") or {}) if keep_nondec else {},
        nd_gdn=_cap(sn.get("gdn_out_in_nd") or {}) if keep_nondec else {},
        nd_shared=_cap(sn.get("shared_act_nd") or {}) if keep_nondec else {},
        nd_routed=nd_routed,
    )
    del sn
    return thin


def get_comp_vec(th: ThinSnap35B, kind: str, key: Any) -> torch.Tensor | None:
    if kind == "attn": return th.attn.get(int(key))
    if kind == "gdn": return th.gdn.get(int(key))
    if kind == "shared": return th.shared.get(int(key))
    if kind == "routed": return th.routed.get(tuple(key))
    return None


def get_comp_nd(th: ThinSnap35B, kind: str, key: Any) -> torch.Tensor | None:
    if kind == "attn": return th.nd_attn.get(int(key))
    if kind == "gdn": return th.nd_gdn.get(int(key))
    if kind == "shared": return th.nd_shared.get(int(key))
    if kind == "routed": return th.nd_routed.get(tuple(key))
    return None


def eval_deltas_on_thin(deltas: dict[str, torch.Tensor], th: ThinSnap35B, u: torch.Tensor | None = None) -> float:
    u_vec = th.u_exact if u is None else u.float()
    tot = 0.0
    for pname, w in deltas.items():
        parts = pname.split(".")
        li = int(parts[2])
        if "self_attn.o_proj" in pname and li in th.attn:
            tot += float(torch.dot(w.float() @ th.attn[li], u_vec))
        elif "linear_attn.out_proj" in pname and li in th.gdn:
            tot += float(torch.dot(w.float() @ th.gdn[li], u_vec))
        elif "shared_expert.down_proj" in pname and li in th.shared:
            tot += float(torch.dot(w.float() @ th.shared[li], u_vec))
        elif "mlp.experts.down_proj." in pname:
            ei = int(parts[-1])
            if (li, ei) in th.routed:
                tot += float(torch.dot(w.float() @ th.routed[(li, ei)], u_vec))
    return tot


@dataclass
class PosConstraint:
    snap: ThinSnap35B
    v_per_logit: torch.Tensor
    u_eval: torch.Tensor
    desired_shift: float
    weight: float = 1.0
    label: str = ""


@dataclass
class NegConstraint:
    snap: ThinSnap35B
    weight: float = 1.0
    u_eval: torch.Tensor | None = None
    label: str = ""


def default_l39_plan(pos_snaps: list[ThinSnap35B] | None = None, include_routed: bool = True) -> list[tuple[str, Any, str]]:
    """Zero-Hydra L39 plan: L39 FullAttn o_proj + L39 shared expert + L39 shared-active routed experts."""
    plan: list[tuple[str, Any, str]] = [
        ("attn", 39, "model.layers.39.self_attn.o_proj.weight"),
        ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
    ]
    if include_routed and pos_snaps:
        # Include routed experts active across >= half of positive snapshots on L39
        counts: dict[int, int] = {}
        for ps in pos_snaps:
            for (li, ei) in ps.routed.keys():
                if li == 39:
                    counts[ei] = counts.get(ei, 0) + 1
        min_hit = max(1, (len(pos_snaps) + 1) // 2)
        for ei, c in sorted(counts.items()):
            if c >= min_hit:
                plan.append(("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}"))
    return plan


def default_late_plan(pos_snaps: list[ThinSnap35B] | None = None, include_routed: bool = False) -> list[tuple[str, Any, str]]:
    """Multi-layer late plan: L35/39 FullAttn + L36..38 GDN + L35..39 shared experts (+ optional L39 routed)."""
    plan: list[tuple[str, Any, str]] = [
        ("attn", 35, "model.layers.35.self_attn.o_proj.weight"),
        ("attn", 39, "model.layers.39.self_attn.o_proj.weight"),
        ("gdn", 36, "model.layers.36.linear_attn.out_proj.weight"),
        ("gdn", 37, "model.layers.37.linear_attn.out_proj.weight"),
        ("gdn", 38, "model.layers.38.linear_attn.out_proj.weight"),
    ]
    for li in (35, 36, 37, 38, 39):
        plan.append(("shared", li, f"model.layers.{li}.mlp.shared_expert.down_proj.weight"))
    if include_routed and pos_snaps:
        plan.extend([x for x in default_l39_plan(pos_snaps, include_routed=True) if x[0] == "routed"])
    return plan


def solve_joint_moe_wsp(
    *,
    pos_constraints: list[PosConstraint],
    neg_constraints: list[NegConstraint],
    components: list[tuple[str, Any, str]],
    ns_cache: dict[str, Any] | None = None,
    lam_pos: float = 16.0,
    lam_neg: float = 400.0,
    lam_nondec: float = 16.0,
    lam_ridge: float = 2.0,
    max_layer_frac: float = 0.35,
    description: str = "",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Closed-form Dual-Gram FP64 Joint-OLS inside P_eng with inverse-variance optimal allocation."""
    if ns_cache is None and DEFAULT_NS_PATH.exists():
        ns_cache = torch.load(DEFAULT_NS_PATH, map_location="cpu", weights_only=False)
    U_dict = (ns_cache or {}).get("U", {})

    unit_sols = []
    for kind, key, pname in components:
        U_eng = U_dict.get(pname)
        if U_eng is not None:
            U_eng = U_eng.float()
            def _pe(X: torch.Tensor, U: torch.Tensor = U_eng) -> torch.Tensor:
                return X - (X @ U) @ U.T
        else:
            def _pe(X: torch.Tensor) -> torch.Tensor:
                return X

        pk_list, pr_list = [], []
        for pc in pos_constraints:
            kv = get_comp_vec(pc.snap, kind, key)
            if kv is None:
                continue
            sw = math.sqrt(lam_pos * float(pc.weight))
            pk_list.append(kv * sw)
            pr_list.append((pc.v_per_logit * float(pc.desired_shift)) * sw)
        if not pk_list:
            continue

        K_pos = _pe(torch.stack(pk_list, dim=0))
        R_pos = torch.stack(pr_list, dim=0)
        d_out = int(R_pos.shape[1])

        rows_A = [K_pos]
        rows_B = [R_pos]

        nk_list, nw_list = [], []
        for nc in neg_constraints:
            kv = get_comp_vec(nc.snap, kind, key)
            if kv is None:
                continue
            nk_list.append(kv)
            nw_list.append(float(nc.weight))
        if nk_list:
            w_sum = sum(nw_list)
            Kn = _pe(torch.stack(nk_list, dim=0))
            ws = torch.tensor([math.sqrt(lam_neg * w / w_sum) for w in nw_list], dtype=torch.float32).unsqueeze(1)
            rows_A.append(Kn * ws)
            rows_B.append(torch.zeros((len(nk_list), d_out), dtype=torch.float32))

        n_nd = 0
        if lam_nondec > 0.0:
            seen: set[str] = set()
            chunks = []
            for item in list(pos_constraints) + list(neg_constraints):
                sp = item.snap.path
                if sp in seen: continue
                seen.add(sp)
                nd_m = get_comp_nd(item.snap, kind, key)
                if nd_m is not None and nd_m.shape[0] > 0:
                    chunks.append(nd_m)
            if chunks:
                Knd = _pe(torch.cat(chunks, dim=0))
                n_nd = int(Knd.shape[0])
                rows_A.append(Knd * math.sqrt(lam_nondec / float(n_nd)))
                rows_B.append(torch.zeros((n_nd, d_out), dtype=torch.float32))

        A = torch.cat(rows_A, dim=0).double()
        B = torch.cat(rows_B, dim=0).double()
        R_tot = int(A.shape[0])
        G = A @ A.T + float(lam_ridge) * torch.eye(R_tot, dtype=torch.float64)
        alpha = torch.linalg.solve(G, B)
        A_clean = _pe(A.float()).double()
        dW_unit = (alpha.T @ A_clean).float().contiguous()
        if R_tot < min(d_out, int(A_clean.shape[1])):
            R_A = torch.linalg.qr(A_clean.T, mode="r").R
            R_B = torch.linalg.qr(alpha.T, mode="r").R
            unit_svs = torch.linalg.svdvals(R_B @ R_A.T).float()
        else:
            ev = torch.linalg.eigvalsh(dW_unit @ dW_unit.T).clamp(min=0.0).flip(0)
            unit_svs = torch.sqrt(ev)
        unit_sols.append((kind, key, pname, dW_unit, unit_svs, len(pk_list), len(nk_list), n_nd))

    # Inverse-variance optimal allocation with water-filling clamp
    costs = [max(1e-6, float(u[3].norm().item())) for u in unit_sols]
    inv_var = [1.0 / (c * c) for c in costs]
    cap = max(float(max_layer_frac), 1.0 / max(1, len(unit_sols)) + 1e-6)
    fixed: dict[int, float] = {}
    while True:
        rem = 1.0 - sum(fixed.values())
        free = [i for i in range(len(unit_sols)) if i not in fixed]
        fsum = sum(inv_var[i] for i in free)
        over = [i for i in free if rem * inv_var[i] / fsum > cap + 1e-9]
        if not over:
            fracs = [fixed[i] if i in fixed else rem * inv_var[i] / fsum for i in range(len(unit_sols))]
            break
        for i in over:
            fixed[i] = cap

    deltas: dict[str, torch.Tensor] = {}
    diags: dict[str, Any] = {}
    tot_sq = 0.0
    for (kind, key, pname, dW_u, svs_u, n_p, n_n, n_nd), fr in zip(unit_sols, fracs):
        dW = (dW_u * float(fr)).contiguous()
        frob = float(dW.norm().item())
        tot_sq += frob * frob
        svs = svs_u * abs(float(fr))
        ev = svs * svs
        p = ev / (ev.sum() + 1e-12)
        p = p[p > 1e-9]
        erank = float(torch.exp(-(p * torch.log(p)).sum()).item()) if p.numel() > 0 else 0.0
        deltas[pname] = dW.to(torch.float16)
        diags[f"{kind}_{key}"] = {
            "param": pname, "frac": round(fr, 4), "unit_c": round(float(dW_u.norm().item()), 3),
            "frob": round(frob, 5), "erank": round(erank, 2), "n_p": n_p, "n_n": n_n, "n_nd": n_nd,
        }
    del unit_sols
    gc.collect()

    pos_rep = [{"label": pc.label or pc.snap.name, "tgt": round(pc.desired_shift, 2), "pred": round(eval_deltas_on_thin(deltas, pc.snap, pc.u_eval), 3)} for pc in pos_constraints]
    neg_rep = []
    max_bl = 0.0
    for nc in neg_constraints:
        bl = eval_deltas_on_thin(deltas, nc.snap, nc.u_eval)
        max_bl = max(max_bl, abs(bl))
        neg_rep.append({"label": nc.label or nc.snap.name, "bleed": round(bl, 5)})

    meta = {
        "op": "joint_moe_ols",
        "description": description,
        "total_frob": round(math.sqrt(tot_sq), 5),
        "max_abs_neg_bleed": round(max_bl, 5),
        "layer_diags": diags,
        "pos_report": pos_rep,
        "neg_report": neg_rep,
    }
    return deltas, meta

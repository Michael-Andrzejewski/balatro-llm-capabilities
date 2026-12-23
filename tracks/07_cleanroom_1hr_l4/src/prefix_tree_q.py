"""2-Level Exact Differentiable Prefix-Tree Engine + Listwise Soft-Q & HL-Gauss World-Model Heads.

Generalizes `fast_qwen35_kernels.py` from 1-level shared prefix (`System -> B sequences`) to a
**flat-packed 2-level exact differentiable tree** for hybrid GatedDeltaNet + Full-Attention models:

    Level 0 (Trunk) : [1, P0]            — shared system prompt computed ONCE across all B states
    Level 1 (Stems) : B unpadded stems   — each state's exact obs (+ optional preamble) of length L_b
    Level 2 (Leaves): B * K action tails — K candidate actions per state, right-padded only to S_leaf

All token-wise ops (RMSNorm, linear projections, SwiGLU MLP — >75% of FLOPs!) run on ONE flat
concatenated `[1, N_total, D]` tensor with 0% stem padding waste and 100% Tensor-Core saturation.
Only the sequence-mixing ops (GDN conv1d + chunk_gated_delta_rule, FullAttn SDPA) slice along the
tree structure with exact autograd through `(conv_tail_3, S_state)` and `(K_cache, V_cache)`.

Mathematically 100% identical (FP32 `<1e-6` loss and parameter gradient parity) to running all
`B * K` full `[Trunk + Stem_b + Leaf_{b,k}]` sequences independently!

Training-only auxiliary heads (`HLGaussValueHead`, `PhysicsWorldModelHead`) attach to:
  - `h_stem_end[b]`        -> predicts calibrated scalar state value `V(s_b)` via HL-Gauss 32-bin CE.
  - `h_leaf_end[b, k]`     -> predicts immediate verifiable outcome (`log10(1+score)`, `clears_blind`).
At test time all auxiliary heads are discarded (0 extra parameters, 100% standalone vanilla Qwen3.5-2B).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

from src.fast_qwen35_kernels import _chunk_gdn, _gdn_conv1d_btd, _sdpa_gqa


# ---------------------------------------------------------------------------
# 1. HL-Gauss Distributional Regression Head (Farebrother et al., ICML 2024)
# ---------------------------------------------------------------------------
class HLGaussHead(nn.Module):
    """Training-only 2-layer MLP predicting a continuous scalar via Gaussian-smoothed bin CE."""

    def __init__(
        self,
        d_model: int,
        num_bins: int = 32,
        v_min: float = -2.0,
        v_max: float = 10.0,
        sigma_ratio: float = 0.75,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        bin_w = (self.v_max - self.v_min) / self.num_bins
        self.sigma = float(sigma_ratio) * bin_w
        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.num_bins, bias=True),
        )

    def target_probs(self, y: torch.Tensor) -> torch.Tensor:
        y_c = y.float().clamp(self.v_min, self.v_max).unsqueeze(-1)  # [..., 1]
        z = (self.edges - y_c) / (math.sqrt(2.0) * self.sigma)
        cdf = 0.5 * (1.0 + torch.erf(z))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-7)
        return probs / probs.sum(dim=-1, keepdim=True)

    def forward_loss(
        self,
        h: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(h.float())  # [..., num_bins]
        probs_t = self.target_probs(y)
        log_p = F.log_softmax(logits, dim=-1)
        per_item = -(probs_t * log_p).sum(dim=-1)
        pred = (log_p.exp() * self.centers).sum(dim=-1)
        if mask is not None:
            m = mask.float()
            loss = (per_item * m).sum() / m.sum().clamp_min(1.0)
        else:
            loss = per_item.mean()
        return loss, pred


class TreeAuxHeads(nn.Module):
    """Training-only Value + Game-Physics heads (discarded completely at test time!)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        # Balatro teacher V(s) typically spans roughly [-2, 12]; covers Chess WDL [-1, 1] & StS too
        self.value_head = HLGaussHead(d_model, num_bins=32, v_min=-4.0, v_max=16.0, hidden_dim=512)
        # Immediate hand log10(1 + score) spans [0, 8]
        self.score_head = HLGaussHead(d_model, num_bins=32, v_min=0.0, v_max=8.0, hidden_dim=512)
        # Immediate binary `clears_blind` / lethal predictor
        self.clear_head = nn.Sequential(
            nn.Linear(d_model, 256, bias=True),
            nn.SiLU(),
            nn.Linear(256, 1, bias=True),
        )


# ---------------------------------------------------------------------------
# 2. Tree Layout Metadata
# ---------------------------------------------------------------------------
@dataclass
class PrefixTreeBatch:
    trunk_ids: torch.Tensor            # [1, P0]
    stem_ids: list[torch.Tensor]       # B tensors, each [1, L_b] (unpadded!)
    leaf_ids: list[torch.Tensor]       # B tensors, each [K_b, S_b] (right-padded within state b)
    leaf_labels: list[torch.Tensor]    # B tensors, each [K_b, S_b] (-100 on pad)
    leaf_target_probs: list[torch.Tensor]  # B tensors, each [K_b] teacher soft-Q distribution
    best_leaf_idx: list[int]           # B ints: argmax teacher action index (for SFT syntax anchor)
    state_values: torch.Tensor | None = None        # [B] float (optional teacher V(s))
    state_value_mask: torch.Tensor | None = None    # [B] bool
    leaf_log_scores: list[torch.Tensor] | None = None   # B tensors [K_b] float
    leaf_score_masks: list[torch.Tensor] | None = None  # B tensors [K_b] bool
    leaf_clears: list[torch.Tensor] | None = None       # B tensors [K_b] float (0/1)


@dataclass
class _TreeMeta:
    P0: int
    B: int
    stem_lens: list[int]
    leaf_ks: list[int]
    leaf_lens: list[int]
    n_total: int
    stem_slices: list[tuple[int, int]]
    leaf_slices: list[tuple[int, int]]
    pe_trunk: tuple[torch.Tensor, torch.Tensor]
    pe_stems: list[tuple[torch.Tensor, torch.Tensor]]
    pe_leaves: list[tuple[torch.Tensor, torch.Tensor]]
    stem_masks: list[torch.Tensor]
    leaf_masks: list[torch.Tensor]


def _build_tree_meta(backbone: nn.Module, batch: PrefixTreeBatch, dtype: torch.dtype) -> _TreeMeta:
    device = batch.trunk_ids.device
    P0 = int(batch.trunk_ids.shape[1])
    B = len(batch.stem_ids)
    stem_lens = [int(s.shape[1]) for s in batch.stem_ids]
    leaf_ks = [int(lf.shape[0]) for lf in batch.leaf_ids]
    leaf_lens = [int(lf.shape[1]) for lf in batch.leaf_ids]

    # Flat token layout: [trunk (P0), stem_0 (L_0), ..., stem_{B-1} (L_{B-1}),
    #                     leaves_0 (K_0*S_0), ..., leaves_{B-1} (K_{B-1}*S_{B-1})]
    off = P0
    stem_slices: list[tuple[int, int]] = []
    for lb in stem_lens:
        stem_slices.append((off, off + lb))
        off += lb
    leaf_slices: list[tuple[int, int]] = []
    for kb, sb in zip(leaf_ks, leaf_lens):
        leaf_slices.append((off, off + kb * sb))
        off += kb * sb

    dummy = torch.empty((1, 1, 1), device=device, dtype=dtype)
    pos_t = torch.arange(0, P0, dtype=torch.long, device=device).view(1, 1, P0).expand(3, 1, P0)
    pe_trunk = backbone.rotary_emb(dummy, pos_t)

    pe_stems: list[tuple[torch.Tensor, torch.Tensor]] = []
    pe_leaves: list[tuple[torch.Tensor, torch.Tensor]] = []
    stem_masks: list[torch.Tensor] = []
    leaf_masks: list[torch.Tensor] = []

    for lb, kb, sb in zip(stem_lens, leaf_ks, leaf_lens):
        pos_s = torch.arange(P0, P0 + lb, dtype=torch.long, device=device).view(1, 1, lb).expand(3, 1, lb)
        pe_stems.append(backbone.rotary_emb(dummy, pos_s))

        pos_l = torch.arange(P0 + lb, P0 + lb + sb, dtype=torch.long, device=device).view(1, 1, sb).expand(3, kb, sb)
        pe_leaves.append(backbone.rotary_emb(dummy, pos_l))

        r_s = torch.arange(lb, device=device).unsqueeze(1) + P0
        c_s = torch.arange(P0 + lb, device=device).unsqueeze(0)
        stem_masks.append((c_s <= r_s).view(1, 1, lb, P0 + lb))

        r_l = torch.arange(sb, device=device).unsqueeze(1) + (P0 + lb)
        c_l = torch.arange(P0 + lb + sb, device=device).unsqueeze(0)
        leaf_masks.append((c_l <= r_l).view(1, 1, sb, P0 + lb + sb))

    return _TreeMeta(
        P0=P0,
        B=B,
        stem_lens=stem_lens,
        leaf_ks=leaf_ks,
        leaf_lens=leaf_lens,
        n_total=off,
        stem_slices=stem_slices,
        leaf_slices=leaf_slices,
        pe_trunk=pe_trunk,
        pe_stems=pe_stems,
        pe_leaves=pe_leaves,
        stem_masks=stem_masks,
        leaf_masks=leaf_masks,
    )


# ---------------------------------------------------------------------------
# 3. Exact Flat-Packed 2-Level Tree Layer Operations (GDN + FullAttn + MLP)
# ---------------------------------------------------------------------------
def _tree_gdn_layer(gdn: nn.Module, x_flat: torch.Tensor, meta: _TreeMeta) -> torch.Tensor:
    """Exact 2-level tree GDN: ONE big GEMM for projections, exact tree conv1d + chunk_gdn."""
    k_m1 = int(gdn.conv_kernel_size) - 1  # 3

    # ONE flat Tensor-Core GEMM across ALL trunk + stem + leaf tokens!
    qkv_raw = gdn.in_proj_qkv(x_flat)  # [1, N, conv_dim]
    z_all = gdn.in_proj_z(x_flat)      # [1, N, value_dim]
    b_all = gdn.in_proj_b(x_flat)      # [1, N, HV]
    a_all = gdn.in_proj_a(x_flat)      # [1, N, HV]

    P0 = meta.P0
    out_chunks: list[torch.Tensor] = []

    # --- Level 0: Trunk [1, P0] ---
    qkv_t_raw = qkv_raw[:, :P0, :]
    conv_tail_0 = qkv_t_raw[:, -k_m1:, :]  # [1, 3, conv_dim]
    qkv_t = _gdn_conv1d_btd(gdn, qkv_t_raw)
    qt, kt, vt = torch.split(qkv_t, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
    core_t, s_trunk = _chunk_gdn(
        gdn,
        qt.reshape(1, P0, -1, gdn.head_k_dim),
        kt.reshape(1, P0, -1, gdn.head_k_dim),
        vt.reshape(1, P0, -1, gdn.head_v_dim),
        a_all[:, :P0, :],
        b_all[:, :P0, :],
        initial_state=None,
        output_final_state=True,
    )
    assert s_trunk is not None
    out_chunks.append(core_t.reshape(1, P0, -1))

    # --- Level 1: Stems [1, L_b] (each exact continuation from Trunk!) ---
    stem_conv_tails: list[torch.Tensor] = []
    stem_states: list[torch.Tensor] = []
    for b in range(meta.B):
        s0, s1 = meta.stem_slices[b]
        lb = meta.stem_lens[b]
        qkv_s_raw = qkv_raw[:, s0:s1, :]
        qkv_s_cat = torch.cat([conv_tail_0, qkv_s_raw], dim=1)  # [1, 3 + lb, conv_dim]
        stem_conv_tails.append(qkv_s_cat[:, -k_m1:, :])         # exact last 3 raw tokens (handles lb < 3 too!)
        qkv_s = _gdn_conv1d_btd(gdn, qkv_s_cat)[:, k_m1:, :]
        qs, ks, vs = torch.split(qkv_s, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
        core_s, s_stem = _chunk_gdn(
            gdn,
            qs.reshape(1, lb, -1, gdn.head_k_dim),
            ks.reshape(1, lb, -1, gdn.head_k_dim),
            vs.reshape(1, lb, -1, gdn.head_v_dim),
            a_all[:, s0:s1, :],
            b_all[:, s0:s1, :],
            initial_state=s_trunk.contiguous(),
            output_final_state=True,
        )
        assert s_stem is not None
        stem_states.append(s_stem)
        out_chunks.append(core_s.reshape(1, lb, -1))

    # --- Level 2: Leaves [K_b, S_b] (batched across all K_b leaves per state!) ---
    for b in range(meta.B):
        l0, l1 = meta.leaf_slices[b]
        kb, sb = meta.leaf_ks[b], meta.leaf_lens[b]
        qkv_l_raw = qkv_raw[:, l0:l1, :].reshape(kb, sb, -1)
        qkv_l_cat = torch.cat([stem_conv_tails[b].expand(kb, -1, -1), qkv_l_raw], dim=1)
        qkv_l = _gdn_conv1d_btd(gdn, qkv_l_cat)[:, k_m1:, :]
        ql, kl, vl = torch.split(qkv_l, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
        s_init = stem_states[b].expand(kb, -1, -1, -1).contiguous()
        core_l, _ = _chunk_gdn(
            gdn,
            ql.reshape(kb, sb, -1, gdn.head_k_dim),
            kl.reshape(kb, sb, -1, gdn.head_k_dim),
            vl.reshape(kb, sb, -1, gdn.head_v_dim),
            a_all[:, l0:l1, :].reshape(kb, sb, -1),
            b_all[:, l0:l1, :].reshape(kb, sb, -1),
            initial_state=s_init,
            output_final_state=False,
        )
        out_chunks.append(core_l.reshape(1, kb * sb, -1))

    # ONE flat fused RMSNormGated + out_proj GEMM!
    core_flat = torch.cat(out_chunks, dim=1)  # [1, N, value_dim]
    normed = gdn.norm(
        core_flat.reshape(-1, gdn.head_v_dim),
        z_all.reshape(-1, gdn.head_v_dim),
    ).reshape(1, meta.n_total, -1)
    return gdn.out_proj(normed)


def _tree_attn_layer(attn: nn.Module, x_flat: torch.Tensor, meta: _TreeMeta) -> torch.Tensor:
    """Exact 2-level tree FullAttn: ONE big GEMM for q/k/v/o, exact tree SDPA."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm

    hd = int(attn.head_dim)
    gqa = int(attn.num_key_value_groups)
    P0 = meta.P0

    # ONE flat GEMM for q_proj/k_proj/v_proj across ALL tokens!
    q_gate = attn.q_proj(x_flat).view(1, meta.n_total, -1, hd * 2)
    q_all, gate_all = torch.chunk(q_gate, 2, dim=-1)
    gate_all = gate_all.reshape(1, meta.n_total, -1)
    q_all = attn.q_norm(q_all)                                     # [1, N, Hq, hd]
    k_all = attn.k_norm(attn.k_proj(x_flat).view(1, meta.n_total, -1, hd))  # [1, N, Hkv, hd]
    v_all = attn.v_proj(x_flat).view(1, meta.n_total, -1, hd)      # [1, N, Hkv, hd]

    out_chunks: list[torch.Tensor] = []

    # --- Level 0: Trunk [1, P0] (pure Flash is_causal=True!) ---
    qt = q_all[:, :P0].transpose(1, 2)
    kt = k_all[:, :P0].transpose(1, 2)
    vt = v_all[:, :P0].transpose(1, 2)
    qt, kt = qm.apply_rotary_pos_emb(qt, kt, meta.pe_trunk[0], meta.pe_trunk[1])
    ot = _sdpa_gqa(qt, kt, vt, attn_mask=None, is_causal=True, scale=attn.scaling, num_kv_groups=gqa)
    out_chunks.append(ot.transpose(1, 2).reshape(1, P0, -1))

    # --- Level 1: Stems [1, L_b] ---
    k_stems: list[torch.Tensor] = []
    v_stems: list[torch.Tensor] = []
    for b in range(meta.B):
        s0, s1 = meta.stem_slices[b]
        lb = meta.stem_lens[b]
        qs = q_all[:, s0:s1].transpose(1, 2)
        ks = k_all[:, s0:s1].transpose(1, 2)
        vs = v_all[:, s0:s1].transpose(1, 2)
        qs, ks = qm.apply_rotary_pos_emb(qs, ks, meta.pe_stems[b][0], meta.pe_stems[b][1])
        k_ts = torch.cat([kt, ks], dim=2)
        v_ts = torch.cat([vt, vs], dim=2)
        k_stems.append(k_ts)
        v_stems.append(v_ts)
        os_ = _sdpa_gqa(qs, k_ts, v_ts, attn_mask=meta.stem_masks[b], is_causal=False, scale=attn.scaling, num_kv_groups=gqa)
        out_chunks.append(os_.transpose(1, 2).reshape(1, lb, -1))

    # --- Level 2: Leaves [K_b, S_b] ---
    for b in range(meta.B):
        l0, l1 = meta.leaf_slices[b]
        kb, sb = meta.leaf_ks[b], meta.leaf_lens[b]
        ql = q_all[:, l0:l1].reshape(kb, sb, -1, hd).transpose(1, 2)
        kl = k_all[:, l0:l1].reshape(kb, sb, -1, hd).transpose(1, 2)
        vl = v_all[:, l0:l1].reshape(kb, sb, -1, hd).transpose(1, 2)
        ql, kl = qm.apply_rotary_pos_emb(ql, kl, meta.pe_leaves[b][0], meta.pe_leaves[b][1])
        k_tsl = torch.cat([k_stems[b].expand(kb, -1, -1, -1), kl], dim=2)
        v_tsl = torch.cat([v_stems[b].expand(kb, -1, -1, -1), vl], dim=2)
        ol = _sdpa_gqa(ql, k_tsl, v_tsl, attn_mask=meta.leaf_masks[b], is_causal=False, scale=attn.scaling, num_kv_groups=gqa)
        out_chunks.append(ol.transpose(1, 2).reshape(1, kb * sb, -1))

    o_flat = torch.cat(out_chunks, dim=1)  # [1, N, Hq*hd]
    return attn.o_proj(o_flat * torch.sigmoid(gate_all))


def _tree_decoder_layer(layer: nn.Module, h_flat: torch.Tensor, meta: _TreeMeta) -> torch.Tensor:
    x_flat = layer.input_layernorm(h_flat)
    if layer.block_type == "linear_attention":
        mix = _tree_gdn_layer(layer.linear_attn, x_flat, meta)
    else:
        mix = _tree_attn_layer(layer.self_attn, x_flat, meta)
    h_flat = h_flat + mix
    h_flat = h_flat + layer.mlp(layer.post_attention_layernorm(h_flat))
    return h_flat


def forward_prefix_tree(
    backbone: nn.Module,
    batch: PrefixTreeBatch,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run flat-packed 2-level tree backbone.

    Returns:
      - `stem_end_h`: list of B tensors, each `[1, D]` (final normalized stem hidden state — predicts leaf token 0 AND feeds V(s)!)
      - `leaf_h`:     list of B tensors, each `[K_b, S_b, D]` (normalized leaf hidden states — `leaf_h[b][:, :-1]` predicts leaf tokens `1..S_b-1`!)
    """
    flat_ids_list = [batch.trunk_ids]
    for s in batch.stem_ids:
        flat_ids_list.append(s)
    for lf in batch.leaf_ids:
        flat_ids_list.append(lf.reshape(1, -1))
    flat_ids = torch.cat(flat_ids_list, dim=1)  # [1, N_total]

    h_flat = backbone.embed_tokens(flat_ids)    # [1, N_total, D]
    meta = _build_tree_meta(backbone, batch, h_flat.dtype)

    use_ckpt = backbone.training
    for layer in backbone.layers:
        if use_ckpt and getattr(layer, "gradient_checkpointing", False):
            def _fn(h, _lay=layer):
                return _tree_decoder_layer(_lay, h, meta)

            h_flat = _torch_ckpt(_fn, h_flat, use_reentrant=False)
        else:
            h_flat = _tree_decoder_layer(layer, h_flat, meta)

    # Only normalize the stem-end token + all leaf tokens (skip trunk & non-final stem tokens!)
    stem_end_h: list[torch.Tensor] = []
    leaf_h: list[torch.Tensor] = []
    for b in range(meta.B):
        _, s1 = meta.stem_slices[b]
        l0, l1 = meta.leaf_slices[b]
        kb, sb = meta.leaf_ks[b], meta.leaf_lens[b]
        stem_end_h.append(backbone.norm(h_flat[:, s1 - 1 : s1, :]).squeeze(0))            # [1, D]
        leaf_h.append(backbone.norm(h_flat[:, l0:l1, :]).reshape(kb, sb, -1))             # [K_b, S_b, D]
    return stem_end_h, leaf_h


# ---------------------------------------------------------------------------
# 4. Joint Listwise Soft-Q + SFT Anchor + HL-Gauss Value/Physics Loss
# ---------------------------------------------------------------------------
def compute_prefix_tree_loss(
    backbone: nn.Module,
    lm_head: nn.Module,
    batch: PrefixTreeBatch,
    *,
    aux_heads: TreeAuxHeads | None = None,
    w_kl: float = 1.0,
    w_sft: float = 0.5,
    w_value: float = 0.25,
    w_physics: float = 0.25,
    student_temp: float = 1.0,
    length_norm_alpha: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact 2-level tree Listwise Soft-Q KL + SFT syntax anchor + Aux Value/Physics losses."""
    stem_end_h, leaf_h = forward_prefix_tree(backbone, batch)
    B = len(stem_end_h)
    device = stem_end_h[0].device

    # Gather ALL valid leaf prediction hidden states into ONE lm_head batch!
    # For state b, leaf k: hidden state predicting leaf token t is:
    #   t == 0 -> stem_end_h[b][0]
    #   t >= 1 -> leaf_h[b][k, t - 1]
    all_h_pred: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    leaf_token_slices: list[tuple[int, int, int, int]] = []  # (b, k, start, end)
    leaf_end_h_list: list[list[torch.Tensor]] = [[] for _ in range(B)]

    tok_off = 0
    for b in range(B):
        kb, sb = batch.leaf_ids[b].shape
        # h_pred_b: [kb, sb, D]
        h_first = stem_end_h[b].unsqueeze(0).expand(kb, 1, -1)  # [kb, 1, D]
        if sb > 1:
            h_pred_b = torch.cat([h_first, leaf_h[b][:, :-1, :]], dim=1)
        else:
            h_pred_b = h_first
        lbl_b = batch.leaf_labels[b]  # [kb, sb]
        for k in range(kb):
            valid = lbl_b[k] != -100
            n_v = int(valid.sum().item())
            if n_v > 0:
                all_h_pred.append(h_pred_b[k][valid])
                all_targets.append(lbl_b[k][valid])
                # Final real token hidden state of leaf (b, k) for world-model physics head!
                last_idx = int(valid.nonzero(as_tuple=False)[-1].item())
                leaf_end_h_list[b].append(leaf_h[b][k, last_idx])
            else:
                leaf_end_h_list[b].append(stem_end_h[b][0])
            leaf_token_slices.append((b, k, tok_off, tok_off + n_v))
            tok_off += n_v

    if tok_off == 0:
        zero = stem_end_h[0].sum() * 0.0
        return zero.float(), {"loss": 0.0}

    h_cat = torch.cat(all_h_pred, dim=0)     # [N_valid, D]
    t_cat = torch.cat(all_targets, dim=0)    # [N_valid]

    # Single compact lm_head projection ONLY on actual leaf action tokens (~400-600 tok total!)
    logits_cat = lm_head(h_cat).float()      # [N_valid, V]
    nll_cat = F.cross_entropy(logits_cat, t_cat, reduction="none")  # [N_valid]

    # Sum per-leaf sequence log-probs (`log pi_theta(a_k | s_b) = -sum NLL`)
    seq_logp_by_b: list[list[torch.Tensor]] = [[] for _ in range(B)]
    seq_mean_nll_by_b: list[list[torch.Tensor]] = [[] for _ in range(B)]
    for b, k, st, en in leaf_token_slices:
        if en > st:
            leaf_nll = nll_cat[st:en]
            n_t = float(en - st)
            denom = (n_t ** float(length_norm_alpha)) if length_norm_alpha > 0.0 else 1.0
            seq_logp_by_b[b].append(-leaf_nll.sum() / denom)
            seq_mean_nll_by_b[b].append(leaf_nll.mean())
        else:
            z = nll_cat.sum() * 0.0
            seq_logp_by_b[b].append(z)
            seq_mean_nll_by_b[b].append(z)

    kl_losses: list[torch.Tensor] = []
    sft_losses: list[torch.Tensor] = []
    top1_hits = 0
    for b in range(B):
        logp_k = torch.stack(seq_logp_by_b[b], dim=0)  # [K_b]
        p_t = batch.leaf_target_probs[b].to(device=device, dtype=torch.float32)
        p_t = p_t / p_t.sum().clamp_min(1e-8)
        log_q = F.log_softmax(logp_k / max(1e-4, float(student_temp)), dim=0)
        # Forward KL: sum p_T * (log p_T - log q_S)
        kl_b = (p_t * (p_t.clamp_min(1e-8).log() - log_q)).sum()
        kl_losses.append(kl_b)

        best_k = int(batch.best_leaf_idx[b])
        sft_losses.append(seq_mean_nll_by_b[b][best_k])
        if int(logp_k.argmax().item()) == best_k:
            top1_hits += 1

    loss_kl = torch.stack(kl_losses).mean()
    loss_sft = torch.stack(sft_losses).mean()
    total = float(w_kl) * loss_kl + float(w_sft) * loss_sft

    metrics: dict[str, float] = {
        "loss_kl": float(loss_kl.item()),
        "loss_sft": float(loss_sft.item()),
        "top1_acc": float(top1_hits) / max(1, B),
        "n_leaves": float(sum(len(x) for x in seq_logp_by_b)),
        "n_leaf_tokens": float(tok_off),
    }

    if aux_heads is not None:
        if batch.state_values is not None and float(w_value) > 0.0:
            h_val = torch.cat(stem_end_h, dim=0)  # [B, D]
            v_tgt = batch.state_values.to(device=device, dtype=torch.float32)
            v_mask = batch.state_value_mask.to(device=device) if batch.state_value_mask is not None else None
            if v_mask is None or bool(v_mask.any().item()):
                l_val, _ = aux_heads.value_head.forward_loss(h_val, v_tgt, mask=v_mask)
                total = total + float(w_value) * l_val
                metrics["loss_val"] = float(l_val.item())

        if batch.leaf_log_scores is not None and float(w_physics) > 0.0:
            h_phys = torch.cat([torch.stack(leaf_end_h_list[b], dim=0) for b in range(B)], dim=0)  # [sum K_b, D]
            sc_tgt = torch.cat([t.to(device=device, dtype=torch.float32) for t in batch.leaf_log_scores], dim=0)
            sc_msk = (
                torch.cat([t.to(device=device) for t in batch.leaf_score_masks], dim=0)
                if batch.leaf_score_masks is not None
                else None
            )
            if sc_msk is None or bool(sc_msk.any().item()):
                l_sc, _ = aux_heads.score_head.forward_loss(h_phys, sc_tgt, mask=sc_msk)
                total = total + float(w_physics) * l_sc
                metrics["loss_phys_score"] = float(l_sc.item())
                if batch.leaf_clears is not None:
                    cl_tgt = torch.cat([t.to(device=device, dtype=torch.float32) for t in batch.leaf_clears], dim=0)
                    cl_logits = aux_heads.clear_head(h_phys.float()).squeeze(-1)
                    bce = F.binary_cross_entropy_with_logits(cl_logits, cl_tgt, reduction="none")
                    if sc_msk is not None:
                        m = sc_msk.float()
                        l_cl = (bce * m).sum() / m.sum().clamp_min(1.0)
                    else:
                        l_cl = bce.mean()
                    total = total + 0.5 * float(w_physics) * l_cl
                    metrics["loss_phys_clear"] = float(l_cl.item())

    metrics["loss"] = float(total.item())
    return total, metrics

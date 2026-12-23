"""Tiny CPU-only unit tests (<2s, synthetic tensors, ZERO GPU) for next-wave WSP scripts.

Verifies:
  1. `src/run_aug1_gmta_procrustes.py`:
     - Exact Scaled Orthogonal Procrustes isometry (||Q Q^T - I_192||_max < 1e-5)
     - Exact recovery of synthetic scaled orthogonal ground truth
     - Parameter accounting strictly < 2.0B (both shared-Q and per-slot-Q)
     - K=4 entity pool split & K=4 slot injection shape and untouched-token invariance
     - Leak-free predicted-class centering & Y = H C unmentioned-attribute diagnostic
  2. `src/run_exp6_depth_separated_gate_wsp.py`:
     - Exact null-space preservation (||dW U_m||_max < 1e-5, ||dW K_0|| ~ 0) for
       rank-k truncated `mlp.gate_proj` and `linear_attn.in_proj_z` updates
     - Matched-norm random control exact Frobenius norm parity & null-space preservation
     - Forbidden parameter guardrails (`in_proj_a`, `in_proj_b`, `conv1d`, `linear_attn.out_proj`)
     - Depth-separated layer routing & `neutral_ppl` / `KL_vs_stock` kill gates
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import run_aug1_gmta_procrustes as gmta
import run_exp6_depth_separated_gate_wsp as exp6


def test_gmta_scaled_orthogonal_procrustes_isometry_and_params() -> None:
    """Verify exact Q Q^T = I_192 (<1e-5), synthetic recovery, and <2.0B param budget."""
    gen = torch.Generator(device="cpu").manual_seed(101)
    N, d_in, d_out = 220, 192, 2048

    # Create a known ground-truth isometric Q_gt [192, 2048] and scalar s_gt
    G = torch.randn((d_out, d_in), generator=gen, dtype=torch.float32)
    Q_cols, _ = torch.linalg.qr(G, mode="reduced")
    Q_gt = Q_cols.T  # [192, 2048]
    s_gt = 2.75

    X = torch.randn((N, d_in), generator=gen, dtype=torch.float32)
    Y = s_gt * (X @ Q_gt)

    fit = gmta.fit_scaled_orthogonal_procrustes(X, Y)
    Q = fit["Q"]
    assert Q.shape == (192, 2048), f"Unexpected Q shape: {Q.shape}"
    eye_192 = torch.eye(192, dtype=torch.float32)
    iso_err = float((Q @ Q.T - eye_192).abs().max().item())
    assert iso_err < 1e-5, f"Isometry error too large: {iso_err}"
    assert fit["isometry_max_err"] < 1e-5
    assert abs(fit["s_star"] - s_gt) < 1e-4, f"s_star={fit['s_star']} != {s_gt}"

    # Verify exact reconstruction
    Y_hat = fit["s_star"] * (X @ Q)
    max_rec_err = float((Y_hat - Y).abs().max().item())
    assert max_rec_err < 1e-3, f"Reconstruction error too large: {max_rec_err}"

    # Verify random-orthogonal-Q control is also strictly isometric with matched scale
    fit_rand = gmta.fit_scaled_orthogonal_procrustes(X, Y, random_Q_seed=777)
    Q_r = fit_rand["Q"]
    iso_err_r = float((Q_r @ Q_r.T - eye_192).abs().max().item())
    assert iso_err_r < 1e-5, f"Random-Q isometry error too large: {iso_err_r}"
    assert abs(fit_rand["s_star"] - fit["s_star"]) < 1e-6, "Random-Q scale must match true s*"

    # Verify parameter count < 2.0B (shared-Q and per-slot-Q)
    assert fit["n_params"] == 192 * 2048 + 1
    acc_shared = gmta.compute_gmta_param_accounting(bridge_params=fit["n_params"])
    acc_4slot = gmta.compute_gmta_param_accounting(bridge_params=4 * fit["n_params"])
    assert acc_shared["under_2b_budget"], f"Shared-Q exceeded 2B: {acc_shared}"
    assert acc_4slot["under_2b_budget"], f"Per-slot-Q exceeded 2B: {acc_4slot}"
    assert 1.883 <= acc_shared["total_billions"] <= 1.885
    assert 1.883 <= acc_4slot["total_billions"] <= 1.885


def test_gmta_k4_slot_injection_and_leakfree_and_y_eq_hc() -> None:
    """Verify K=4 pool splitting, slot injection shapes, leak-free centering, and Y = H C audit."""
    gen = torch.Generator(device="cpu").manual_seed(202)
    B, T, D = 3, 20, 64  # Tiny synthetic hidden dim for <0.1s runtime
    d_in_small = 16

    # 1. Entity pool split check (768 -> 4 x 192)
    v_in = torch.randn((B, 768), generator=gen)
    pools = gmta.split_exp12_entity_pools(v_in)
    assert pools.shape == (B, 4, 192)
    assert torch.allclose(pools[:, 0, :], v_in[:, :192])
    assert torch.allclose(pools[:, 3, :], v_in[:, 576:])

    # 2. K=4 slot injection shape & untouched non-slot invariance
    h = torch.randn((B, T, D), generator=gen)
    slot_vecs = torch.randn((B, 4, D), generator=gen)
    slot_pos = [[2, 3, 4, 5], [10, 11, 12, 13], [14, 15, 16, 17]]
    h_inj = gmta.inject_k4_slots_into_hidden(h, slot_vecs, slot_pos, inject_op="add", beta=1.0, rho_max=0.25)
    assert h_inj.shape == h.shape
    for b in range(B):
        pos_set = set(slot_pos[b])
        for t in range(T):
            if t in pos_set:
                assert not torch.allclose(h_inj[b, t], h[b, t]), f"Slot ({b},{t}) was not modified"
            else:
                assert torch.allclose(h_inj[b, t], h[b, t]), f"Non-slot ({b},{t}) was unexpectedly modified"

    # 3. Concise non-boilerplate action anchor check
    a1 = gmta.build_concise_action_anchor(
        {
            "phase": "shop",
            "ante": 2,
            "dollars": 14,
            "exp12_value": 8.42,
            "tool_name": "buy_card",
            "target_tool_call": '<tool_call>\n{"name": "buy_card", "arguments": {"index": 1}}\n</tool_call>',
        }
    )
    assert "EXPERT ORACLE HINT" not in a1 and "buy_card" in a1 and "$14" in a1

    # 4. Leak-free predicted-class centering & Y = H C unmentioned-attribute audit
    N_tr, N_va = 80, 30
    classes = ["play_hand", "buy_card", "reroll", "next_round"]
    labels_tr = [classes[i % len(classes)] for i in range(N_tr)]
    anchors_tr = [f"{labels_tr[i]}_sample_{i}" for i in range(N_tr)]

    # Build Z with class signal + continuous attribute signal in dim 0
    Z_tr = torch.randn((N_tr, 4, d_in_small), generator=gen)
    Z_va = torch.randn((N_va, 4, d_in_small), generator=gen)
    attr_tr = torch.randn((N_tr, 2), generator=gen)
    attr_va = torch.randn((N_va, 2), generator=gen)
    Z_tr[:, :, 0] += 3.0 * attr_tr[:, 0:1]
    Z_va[:, :, 0] += 3.0 * attr_va[:, 0:1]

    # Map Z -> Y via fixed orthogonal embedding so Y carries both class + continuous attribute
    G = torch.randn((D, d_in_small), generator=gen)
    Q_true = torch.linalg.qr(G, mode="reduced")[0].T  # [d_in_small, D]
    Y_tr = torch.einsum("nkd,do->nko", Z_tr, Q_true)
    Y_va = torch.einsum("nkd,do->nko", Z_va, Q_true)

    cent = gmta.fit_leak_free_class_centroids(Z_tr, Y_tr, labels_tr)
    pred_c = gmta.predict_class_indices_leak_free(Z_va, cent)
    assert pred_c.shape == (N_va,)

    audit = gmta.run_y_eq_hc_diagnostic(
        Z_pools_train=Z_tr,
        Y_slots_train=Y_tr,
        labels_train=labels_tr,
        anchors_train=anchors_tr,
        Z_pools_val=Z_va,
        Y_slots_val=Y_va,
        attr_train=attr_tr,
        attr_val=attr_va,
        attr_names=["exp12_value", "dollars"],
    )
    assert audit["anchor_uniqueness_ratio"] == 1.0
    # Full concise anchor should recover the continuous attribute far better than Y_proto = H C!
    assert (
        audit["unmentioned_attr_r2_full_anchor"]["exp12_value"]
        > audit["unmentioned_attr_r2_proto_hc"]["exp12_value"] + 0.3
    ), f"Expected full anchor to beat Y=HC on continuous attr: {audit}"


def test_exp6_nullspace_preservation_and_matched_norm_random_control() -> None:
    """Verify exact ||dW K_0|| ~ 0 for rank-k gate_proj & in_proj_z and exact Frobenius norm parity."""
    gen = torch.Generator(device="cpu").manual_seed(303)
    d_in = 64
    d_out_gate = 192
    d_out_z = 64
    m_null = 20
    n_shop = 32

    # Construct synthetic neutral activation matrix K_0 of exact rank m_null
    G0 = torch.randn((d_in, m_null), generator=gen, dtype=torch.float32)
    U_m, _ = torch.linalg.qr(G0, mode="reduced")  # [d_in, m_null], exact orthonormal neutral basis
    K_0 = U_m @ torch.randn((m_null, 40), generator=gen, dtype=torch.float32)  # [d_in, 40] in span(U_m)

    # Synthetic shop inputs & contrastive oracle shifts
    K_shop = torch.randn((d_in, n_shop), generator=gen, dtype=torch.float32)
    R_gate = torch.randn((d_out_gate, n_shop), generator=gen, dtype=torch.float32)
    R_z = torch.randn((d_out_z, n_shop), generator=gen, dtype=torch.float32)

    # 1. Rank-1 & Rank-4 closed-form null-space updates on gate_proj & in_proj_z
    dW_gate_r4 = exp6.compute_rank_k_nullspace_update(
        K=K_shop, R=R_gate, U_m=U_m, rank_k=4, lam_ratio=0.25, scale=0.8, device="cpu"
    )
    dW_z_r1 = exp6.compute_rank_k_nullspace_update(
        K=K_shop, R=R_z, U_m=U_m, rank_k=1, lam_ratio=0.25, scale=0.8, device="cpu"
    )

    assert dW_gate_r4.shape == (d_out_gate, d_in)
    assert dW_z_r1.shape == (d_out_z, d_in)

    # Exact null-space preservation: ||dW K_0||_F ~ 0 even AFTER rank-k SVD truncation!
    err_gate_k0 = float((dW_gate_r4 @ K_0).abs().max().item())
    err_z_k0 = float((dW_z_r1 @ K_0).abs().max().item())
    assert err_gate_k0 < 1e-5, f"gate_proj rank-4 null-space violation: {err_gate_k0}"
    assert err_z_k0 < 1e-5, f"in_proj_z rank-1 null-space violation: {err_z_k0}"

    # Verify exact rank-k truncation
    s_gate = torch.linalg.svdvals(dW_gate_r4)
    s_z = torch.linalg.svdvals(dW_z_r1)
    assert float(s_gate[4].item()) < 1e-5, f"gate_proj rank > 4: sigma_5={s_gate[4]}"
    assert float(s_z[1].item()) < 1e-5, f"in_proj_z rank > 1: sigma_2={s_z[1]}"

    # 2. Matched-norm random control: exact Frobenius norm parity + exact null-space preservation
    p_gate = "model.layers.14.mlp.gate_proj.weight"
    p_z = "model.layers.14.linear_attn.in_proj_z.weight"
    deltas = {p_gate: dW_gate_r4, p_z: dW_z_r1}
    ns_bases = {p_gate: U_m, p_z: U_m}
    ranks = {p_gate: 4, p_z: 1}

    rand_deltas = exp6.make_depth_separated_random_control(
        deltas=deltas, nullspace_bases=ns_bases, ranks_by_param=ranks, seed=2026
    )

    for pname in (p_gate, p_z):
        n_true = float(deltas[pname].norm().item())
        n_rand = float(rand_deltas[pname].norm().item())
        assert abs(n_true - n_rand) < 1e-5, f"Frobenius norm mismatch on {pname}: {n_true} vs {n_rand}"
        null_err_r = float((rand_deltas[pname] @ K_0).abs().max().item())
        assert null_err_r < 1e-5, f"Random control null-space violation on {pname}: {null_err_r}"

    # 3. Architectural routing, forbidden guardrails, and kill gates
    assert exp6.SHOP_LAYERS == list(range(8, 19))
    assert 11 not in exp6.SHOP_GDN_LAYERS and 15 not in exp6.SHOP_GDN_LAYERS
    assert exp6.BLIND_LAYERS == list(range(19, 24))

    for forbidden in (
        "model.layers.10.linear_attn.in_proj_a.weight",
        "model.layers.10.linear_attn.in_proj_b.weight",
        "model.layers.10.linear_attn.conv1d.weight",
        "model.layers.10.linear_attn.out_proj.weight",
        "lm_head.weight",
    ):
        try:
            exp6.assert_exp6_allowed_param(forbidden)
            raise AssertionError(f"Forbidden parameter did not raise: {forbidden}")
        except ValueError:
            pass

    assert exp6.check_neutral_kill_gate(10.2, 10.0, 0.02)["status"] == "PASS"
    assert exp6.check_neutral_kill_gate(10.7, 10.0, 0.03)["status"] == "WARN"
    assert exp6.check_neutral_kill_gate(11.5, 10.0, 0.02)["status"] == "KILL"
    assert exp6.check_neutral_kill_gate(10.1, 10.0, 0.15)["status"] == "KILL"


def main() -> None:
    t0 = time.perf_counter()
    test_gmta_scaled_orthogonal_procrustes_isometry_and_params()
    print("[PASS] test_gmta_scaled_orthogonal_procrustes_isometry_and_params")
    test_gmta_k4_slot_injection_and_leakfree_and_y_eq_hc()
    print("[PASS] test_gmta_k4_slot_injection_and_leakfree_and_y_eq_hc")
    test_exp6_nullspace_preservation_and_matched_norm_random_control()
    print("[PASS] test_exp6_nullspace_preservation_and_matched_norm_random_control")
    print(f"[ALL PASS] CPU-only unit tests completed in {time.perf_counter() - t0:.2f}s (ZERO GPU)")


if __name__ == "__main__":
    main()

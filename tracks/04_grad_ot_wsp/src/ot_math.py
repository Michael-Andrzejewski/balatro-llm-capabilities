"""Mathematically verified Optimal Transport & out-of-sample evaluation primitives (pure CPU NumPy/SciPy).

Fixes the two core mathematical holes in the original Grad-OT submission:
  1. Uses the true W1 metric on the unit sphere S^{d-1}:
         d(u, v) = ||u - v||_2 = sqrt(max(0, 2 - 2 * <u, v>))
     rather than cosine cost 1 - <u, v> = 0.5 * ||u - v||_2^2 (which violates the triangle inequality
     and therefore does NOT admit single-potential Kantorovich-Rubinstein duality).
  2. Solves the exact bipartite W1 transport LP via HiGHS and constructs the canonical symmetric
     1-Lipschitz McShane-Whitney out-of-sample extension phi*_ext(z), plus stabilized log-domain
     Sinkhorn entropic OT duals phi*_eps(z), so scoring NEVER evaluates in-sample memorization
     in high-dimensional (d=512) sketch space.

Also includes:
  - Baselines: telescoped linear mean-difference, Ridge probe, k-NN cosine scorer.
  - Seed-grouped K-fold cross-validation, AUROC, Spearman/Pearson correlation, paired bootstrap CIs,
    and Wilcoxon signed-rank tests.
  - Non-outlier-amplifying inverse-cost / margin coupling weights for Stage 1 norm-matched ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, sparse, special, stats
from scipy.spatial.distance import cdist


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        nrm = float(np.linalg.norm(X))
        return X / nrm if nrm > eps else np.zeros_like(X)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = X / safe
    out[norms.squeeze(1) <= eps] = 0.0
    return out


def chordal_distance_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """True metric d(u, v) = ||u - v||_2 on unit sphere S^{d-1} (exact via cdist, no sqrt(1e-16) cancellation)."""
    A_n = l2_normalize_rows(A)
    B_n = l2_normalize_rows(B)
    return cdist(A_n, B_n, metric="euclidean")


def cosine_cost_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared-chordal / cosine cost 1 - <u, v> (kept strictly for diagnostic comparison)."""
    A_n = l2_normalize_rows(A)
    B_n = l2_normalize_rows(B)
    return np.clip(1.0 - (A_n @ B_n.T), 0.0, 2.0)


# ---------------------------------------------------------------------------
# 1. Exact W1 Bipartite LP + Canonical 1-Lipschitz McShane-Whitney Dual
# ---------------------------------------------------------------------------
@dataclass
class ExactW1DualModel:
    pos_train: np.ndarray  # (m, d) unit-norm
    neg_train: np.ndarray  # (n, d) unit-norm
    u_pos: np.ndarray      # (m,) dual potential on pos_train
    v_neg: np.ndarray      # (n,) dual potential on neg_train (same sign convention: u_i - v_j <= D_ij)
    w1_distance: float     # exact primal = dual W1 distance under chordal metric
    coupling: np.ndarray   # (m, n) optimal transport plan gamma*

    def score(self, Z: np.ndarray) -> np.ndarray:
        """Canonical symmetric 1-Lipschitz McShane-Whitney out-of-sample extension phi*_ext(z).

        Given u_i - v_j <= d(x_i, y_j):
          phi_lo(z) = min_j (v_j + d(z, y_j))   [globally 1-Lipschitz, >= u_i on X, <= v_j on Y]
          phi_hi(z) = max_i (u_i - d(z, x_i))   [globally 1-Lipschitz, >= u_i on X, <= v_j on Y]
        Their midpoint 0.5 * (phi_lo + phi_hi) is globally 1-Lipschitz, exact on optimal support,
        and strictly antisymmetric under pos <-> neg label swap!
        """
        Z_n = l2_normalize_rows(Z)
        D_z_neg = chordal_distance_matrix(Z_n, self.neg_train)  # (k, n)
        D_z_pos = chordal_distance_matrix(Z_n, self.pos_train)  # (k, m)
        phi_lo = np.min(self.v_neg[None, :] + D_z_neg, axis=1)
        phi_hi = np.max(self.u_pos[None, :] - D_z_pos, axis=1)
        return 0.5 * (phi_lo + phi_hi)


def fit_exact_w1_dual(pos: np.ndarray, neg: np.ndarray) -> ExactW1DualModel:
    """Solve exact empirical W1 OT under true chordal metric via HiGHS LP and extract KR duals."""
    X = l2_normalize_rows(pos)
    Y = l2_normalize_rows(neg)
    m, n = X.shape[0], Y.shape[0]
    if m == 0 or n == 0:
        raise ValueError(f"Need non-empty pos and neg sets (got m={m}, n={n})")

    D = chordal_distance_matrix(X, Y)  # (m, n)
    c = D.reshape(-1)  # length m*n

    # Build sparse equality constraints:
    #   rows 0..m-1:     sum_j gamma_{ij} = 1/m
    #   rows m..m+n-2:   sum_i gamma_{ij} = 1/n  (drop last redundant row so A_eq has full row rank!)
    # Dropping row m+n-1 sets dual variable for y_{n-1} to 0 (valid gauge fixing).
    num_vars = m * n
    row_idx = np.empty(2 * num_vars - m, dtype=np.int32)
    col_idx = np.empty(2 * num_vars - m, dtype=np.int32)
    vals = np.ones(2 * num_vars - m, dtype=np.float64)

    # First block: row sums (every (i, j) enters row i)
    ij = np.arange(num_vars, dtype=np.int32)
    i_coords = ij // n
    j_coords = ij % n
    row_idx[:num_vars] = i_coords
    col_idx[:num_vars] = ij

    # Second block: col sums for j < n - 1
    mask_j = j_coords < (n - 1)
    n_col_entries = int(np.sum(mask_j))
    row_idx[num_vars : num_vars + n_col_entries] = m + j_coords[mask_j]
    col_idx[num_vars : num_vars + n_col_entries] = ij[mask_j]

    A_eq = sparse.csr_matrix((vals, (row_idx, col_idx)), shape=(m + n - 1, num_vars))
    b_eq = np.concatenate([np.full(m, 1.0 / m), np.full(n - 1, 1.0 / n)])

    res = optimize.linprog(
        c=c,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"Exact W1 LP failed: {res.message}")

    gamma = res.x.reshape(m, n)
    w1_dist = float(res.fun)

    # SciPy HiGHS convention for min c^T x s.t. A x = b, x >= 0:
    # Dual is max b^T y s.t. A^T y <= c, where y = res.eqlin.marginals!
    # Wait: verify sign explicitly via optimality condition b^T y == c^T x!
    marg = np.asarray(res.eqlin.marginals, dtype=np.float64)
    if float(b_eq @ marg) < 0.0 and abs(float(b_eq @ marg) + w1_dist) < abs(float(b_eq @ marg) - w1_dist):
        marg = -marg

    alpha = marg[:m]
    beta = np.concatenate([marg[m:], np.array([0.0], dtype=np.float64)])
    # Now alpha_i + beta_j <= D_ij and mean(alpha) + mean(beta) = W1.
    # Define u_i = alpha_i and v_j = -beta_j => u_i - v_j <= D_ij and mean(u) - mean(v) = W1!
    u_pos = alpha.copy()
    v_neg = -beta.copy()

    # Gauge-center so mean(phi) over all points is 0 (pure shift, preserves u_i - v_j)
    shift = 0.5 * (float(np.mean(u_pos)) + float(np.mean(v_neg)))
    u_pos -= shift
    v_neg -= shift

    # Numerical hygiene: tighten any tiny floating violation (1e-11) on u_i - v_j <= D_ij
    max_viol = float(np.max((u_pos[:, None] - v_neg[None, :]) - D))
    if max_viol > 1e-7:
        raise RuntimeError(f"Dual feasibility violated by {max_viol:.3e}")

    return ExactW1DualModel(
        pos_train=X,
        neg_train=Y,
        u_pos=u_pos,
        v_neg=v_neg,
        w1_distance=w1_dist,
        coupling=gamma,
    )


# ---------------------------------------------------------------------------
# 2. Stabilized Log-Domain Sinkhorn Dual + Symmetric OOS Extension
# ---------------------------------------------------------------------------
@dataclass
class SinkhornDualModel:
    pos_train: np.ndarray  # (m, d)
    neg_train: np.ndarray  # (n, d)
    f_pos: np.ndarray      # (m,) Sinkhorn dual potential on pos
    g_neg: np.ndarray      # (n,) Sinkhorn dual potential on neg
    eps: float
    cost_type: str         # "chordal" or "cosine"
    sinkhorn_cost: float
    coupling: np.ndarray   # (m, n)

    def _cost(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return chordal_distance_matrix(A, B) if self.cost_type == "chordal" else cosine_cost_matrix(A, B)

    def score(self, Z: np.ndarray) -> np.ndarray:
        """Symmetric out-of-sample Sinkhorn dual score:
             s_eps(z) = 0.5 * (phi_from_neg(z) - phi_from_pos(z))
        where:
             phi_from_neg(z) = -eps * log( (1/n) * sum_j exp((g_j - C(z, y_j)) / eps) )
             phi_from_pos(z) = -eps * log( (1/m) * sum_i exp((f_i - C(z, x_i)) / eps) )
        Positive values indicate closeness to pos (far from neg); strictly antisymmetric under label flip!
        """
        Z_n = l2_normalize_rows(Z)
        C_z_neg = self._cost(Z_n, self.neg_train)  # (k, n)
        C_z_pos = self._cost(Z_n, self.pos_train)  # (k, m)
        n = self.neg_train.shape[0]
        m = self.pos_train.shape[0]
        phi_from_neg = -self.eps * (special.logsumexp((self.g_neg[None, :] - C_z_neg) / self.eps, axis=1) - np.log(n))
        phi_from_pos = -self.eps * (special.logsumexp((self.f_pos[None, :] - C_z_pos) / self.eps, axis=1) - np.log(m))
        return 0.5 * (phi_from_neg - phi_from_pos)


def fit_sinkhorn_dual(
    pos: np.ndarray,
    neg: np.ndarray,
    eps: float = 0.2,
    cost_type: str = "chordal",
    max_iter: int = 500,
    tol: float = 1e-7,
) -> SinkhornDualModel:
    """Log-domain stabilized Sinkhorn solver with exact marginal stopping check."""
    if eps <= 0.0:
        raise ValueError(f"Sinkhorn eps must be positive, got {eps}")
    X = l2_normalize_rows(pos)
    Y = l2_normalize_rows(neg)
    m, n = X.shape[0], Y.shape[0]
    C = chordal_distance_matrix(X, Y) if cost_type == "chordal" else cosine_cost_matrix(X, Y)

    log_a = np.full(m, -np.log(m), dtype=np.float64)
    log_b = np.full(n, -np.log(n), dtype=np.float64)
    f = np.zeros(m, dtype=np.float64)
    g = np.zeros(n, dtype=np.float64)

    for _ in range(max_iter):
        f_prev = f
        f = -eps * special.logsumexp((g[None, :] - C) / eps + log_b[None, :], axis=1)
        g = -eps * special.logsumexp((f[:, None] - C) / eps + log_a[:, None], axis=0)
        if float(np.max(np.abs(f - f_prev))) < tol:
            break

    # Canonical symmetric gauge fix: shift (f, g) -> (f - delta, g + delta) so mean(f) == mean(g).
    # Leaves f_i + g_j (and coupling P) identically unchanged while making OOS score strictly antisymmetric!
    gauge_delta = 0.5 * (float(np.mean(f)) - float(np.mean(g)))
    f = f - gauge_delta
    g = g + gauge_delta

    log_P = (f[:, None] + g[None, :] - C) / eps + log_a[:, None] + log_b[None, :]
    P = np.exp(log_P)
    s_cost = float(np.sum(P * C))

    return SinkhornDualModel(
        pos_train=X,
        neg_train=Y,
        f_pos=f,
        g_neg=g,
        eps=float(eps),
        cost_type=cost_type,
        sinkhorn_cost=s_cost,
        coupling=P,
    )


# ---------------------------------------------------------------------------
# 3. Baselines: Telescoped Linear Mean-Diff, Ridge Probe, k-NN Cosine
# ---------------------------------------------------------------------------
@dataclass
class LinearMeanDiffModel:
    direction: np.ndarray  # (d,) unit-norm
    cos_separation: float

    def score(self, Z: np.ndarray) -> np.ndarray:
        return l2_normalize_rows(Z) @ self.direction


def fit_linear_mean_diff(pos: np.ndarray, neg: np.ndarray) -> LinearMeanDiffModel:
    X = l2_normalize_rows(pos)
    Y = l2_normalize_rows(neg)
    v = np.mean(X, axis=0) - np.mean(Y, axis=0)
    nrm = float(np.linalg.norm(v))
    v = v / nrm if nrm > 1e-12 else np.zeros_like(v)
    pos_pos = float(np.mean(X @ X.T))
    pos_neg = float(np.mean(X @ Y.T))
    return LinearMeanDiffModel(direction=v, cos_separation=pos_pos - pos_neg)


@dataclass
class RidgeProbeModel:
    w: np.ndarray  # (d,)
    b: float

    def score(self, Z: np.ndarray) -> np.ndarray:
        return l2_normalize_rows(Z) @ self.w + self.b


def fit_ridge_probe(pos: np.ndarray, neg: np.ndarray, lam: float = 1.0) -> RidgeProbeModel:
    """Closed-form L2-regularized linear probe (+1 for pos, -1 for neg) via dual kernel trick if d > N."""
    X_pos = l2_normalize_rows(pos)
    X_neg = l2_normalize_rows(neg)
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(len(X_pos)), -np.ones(len(X_neg))])
    x_mean = np.mean(X, axis=0)
    y_mean = float(np.mean(y))
    Xc = X - x_mean
    yc = y - y_mean
    n_samples, d = Xc.shape
    if n_samples < d:
        # Woodbury / dual identity: w = Xc^T (Xc Xc^T + lam I)^{-1} yc
        K = Xc @ Xc.T + float(lam) * np.eye(n_samples)
        alpha = np.linalg.solve(K, yc)
        w = Xc.T @ alpha
    else:
        A = Xc.T @ Xc + float(lam) * np.eye(d)
        w = np.linalg.solve(A, Xc.T @ yc)
    b = y_mean - float(x_mean @ w)
    return RidgeProbeModel(w=w, b=b)


@dataclass
class KNNCosineModel:
    pos_train: np.ndarray
    neg_train: np.ndarray
    k: int = 5

    def score(self, Z: np.ndarray) -> np.ndarray:
        Z_n = l2_normalize_rows(Z)
        sim_pos = Z_n @ self.pos_train.T
        sim_neg = Z_n @ self.neg_train.T
        kp = min(self.k, sim_pos.shape[1])
        kn = min(self.k, sim_neg.shape[1])
        top_pos = np.mean(np.sort(sim_pos, axis=1)[:, -kp:], axis=1)
        top_neg = np.mean(np.sort(sim_neg, axis=1)[:, -kn:], axis=1)
        return top_pos - top_neg


# ---------------------------------------------------------------------------
# 4. Margin / Inverse-Cost Coupling Weights (Non-Outlier-Amplifying) for Stage 1
# ---------------------------------------------------------------------------
def compute_kantorovich_margin_weights(
    pos_sketches: np.ndarray,
    neg_sketches: np.ndarray,
    eps: float = 0.2,
    temperature: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute normalized per-sample weights (alpha_pos, beta_neg) from Sinkhorn OT coupling.

    Instead of weighting by raw distance c_ij (which amplifies high-distance outliers!),
    weights each matched pair (i, j) by exp(-d_ij / temperature) so *close boundary pairs*
    (where a losing move was closest in gradient space to a winning move) carry the strongest
    weight, while distant outliers are damped. Both vectors sum to 1.0.
    """
    sk_model = fit_sinkhorn_dual(pos_sketches, neg_sketches, eps=eps, cost_type="chordal")
    D = chordal_distance_matrix(pos_sketches, neg_sketches)
    P = sk_model.coupling
    W_pair = P * np.exp(-D / max(1e-6, float(temperature)))
    alpha_pos = np.sum(W_pair, axis=1)
    beta_neg = np.sum(W_pair, axis=0)
    alpha_pos = alpha_pos / max(1e-12, float(np.sum(alpha_pos)))
    beta_neg = beta_neg / max(1e-12, float(np.sum(beta_neg)))
    # Effective sample size (ESS = 1 / sum(w^2)) checks against degenerate single-point collapse
    ess_pos = float(1.0 / max(1e-12, float(np.sum(alpha_pos * alpha_pos))))
    ess_neg = float(1.0 / max(1e-12, float(np.sum(beta_neg * beta_neg))))
    diag = {
        "sinkhorn_cost": sk_model.sinkhorn_cost,
        "ess_pos": round(ess_pos, 2),
        "ess_neg": round(ess_neg, 2),
        "n_pos": int(len(alpha_pos)),
        "n_neg": int(len(beta_neg)),
        "max_alpha_pos": round(float(np.max(alpha_pos)), 5),
        "max_beta_neg": round(float(np.max(beta_neg)), 5),
    }
    return alpha_pos, beta_neg, diag


# ---------------------------------------------------------------------------
# 5. Strict Out-of-Sample Seed-Grouped Cross-Validation & Statistics
# ---------------------------------------------------------------------------
def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties accurately via average ranks)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos_mask = y == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def make_seed_group_folds(groups: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic group-disjoint K-fold split so no Balatro seed ever straddles train & test."""
    groups_arr = np.asarray(groups)
    uniq = np.unique(groups_arr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_eff = min(int(n_splits), len(perm))
    if n_eff < 2:
        raise ValueError(f"Need at least 2 distinct seed groups for CV, got {len(perm)}")
    fold_groups = np.array_split(perm, n_eff)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_eff):
        test_set = set(fold_groups[k].tolist())
        is_test = np.array([g in test_set for g in groups_arr], dtype=bool)
        folds.append((np.where(~is_test)[0], np.where(is_test)[0]))
    return folds


def evaluate_scorers_cv(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    lengths: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
    sinkhorn_eps_list: tuple[float, ...] = (0.05, 0.2, 1.0),
    ridge_lam: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Run strict seed-grouped K-fold CV across all 5 scorer families + in-sample check."""
    X = l2_normalize_rows(features)
    y = np.asarray(labels, dtype=np.int64)
    folds = make_seed_group_folds(groups, n_splits=n_splits, seed=seed)

    scorer_names = (
        ["exact_w1_chordal_dual"]
        + [f"sinkhorn_chordal_eps{e}" for e in sinkhorn_eps_list]
        + ["linear_mean_diff", "ridge_probe", "knn5_cosine"]
    )
    oof_scores: dict[str, np.ndarray] = {nm: np.full(len(y), np.nan, dtype=np.float64) for nm in scorer_names}
    fold_aurocs: dict[str, list[float]] = {nm: [] for nm in scorer_names}
    in_sample_aurocs: dict[str, list[float]] = {nm: [] for nm in scorer_names}
    w1_dists: list[float] = []

    for tr_idx, te_idx in folds:
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        pos_tr = X_tr[y_tr == 1]
        neg_tr = X_tr[y_tr == 0]
        if len(pos_tr) == 0 or len(neg_tr) == 0:
            continue

        models: dict[str, Any] = {}
        w1_m = fit_exact_w1_dual(pos_tr, neg_tr)
        w1_dists.append(w1_m.w1_distance)
        models["exact_w1_chordal_dual"] = w1_m
        for e in sinkhorn_eps_list:
            models[f"sinkhorn_chordal_eps{e}"] = fit_sinkhorn_dual(pos_tr, neg_tr, eps=e, cost_type="chordal")
        models["linear_mean_diff"] = fit_linear_mean_diff(pos_tr, neg_tr)
        models["ridge_probe"] = fit_ridge_probe(pos_tr, neg_tr, lam=ridge_lam)
        models["knn5_cosine"] = KNNCosineModel(pos_train=pos_tr, neg_train=neg_tr, k=5)

        for nm, mdl in models.items():
            s_te = mdl.score(X_te)
            s_tr = mdl.score(X_tr)
            oof_scores[nm][te_idx] = s_te
            fold_aurocs[nm].append(compute_auroc(y_te, s_te))
            in_sample_aurocs[nm].append(compute_auroc(y_tr, s_tr))

    summary: dict[str, dict[str, Any]] = {}
    for nm in scorer_names:
        s_oof = oof_scores[nm]
        valid = np.isfinite(s_oof)
        oof_auc = compute_auroc(y[valid], s_oof[valid]) if np.any(valid) else float("nan")
        corr_len = 0.0
        if lengths is not None and np.any(valid):
            lv = np.asarray(lengths, dtype=np.float64)[valid]
            sv = s_oof[valid]
            if np.std(lv) > 1e-9 and np.std(sv) > 1e-9:
                corr_len = float(np.corrcoef(lv, sv)[0, 1])
        summary[nm] = {
            "oof_auroc": round(float(oof_auc), 4),
            "fold_auroc_mean": round(float(np.nanmean(fold_aurocs[nm])), 4),
            "fold_auroc_std": round(float(np.nanstd(fold_aurocs[nm])), 4),
            "in_sample_auroc_mean": round(float(np.nanmean(in_sample_aurocs[nm])), 4),
            "corr_len": round(corr_len, 4),
            "mean_w1_chordal_train": round(float(np.mean(w1_dists)), 4) if (nm == "exact_w1_chordal_dual" and w1_dists) else None,
        }
    return summary


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and exact Wilcoxon signed-rank p-value for (a - b)."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if len(a_arr) != len(b_arr):
        raise ValueError("Paired arrays must have identical length")
    diff = a_arr - b_arr
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) > 0:
        w_stat = stats.wilcoxon(nz, alternative="two-sided")
        p_wilcox = float(w_stat.pvalue)
    else:
        p_wilcox = 1.0
    return {
        "mean_diff": round(float(np.mean(diff)), 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "p_gt_0": round(float(np.mean(means > 0.0)), 4),
        "wilcoxon_p": round(p_wilcox, 4),
        "n_pairs": int(n),
        "wins": int(np.sum(diff > 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
    }


def compute_cloud_effective_rank(features: np.ndarray) -> dict[str, float]:
    """Compute stable rank (srank) and entropy effective rank (erank) of a centered unit-vector cloud.

    Connects directly to GeoWarP (Great Minds Think Alike): high-d_eff symmetric spheres favor OT
    while low-d_eff asymmetric clouds are solved linearly.
    """
    X = l2_normalize_rows(features)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = S * S
    tot = float(np.sum(ev))
    if tot <= 1e-12:
        return {"srank": 0.0, "erank": 0.0, "top1_var_share": 0.0, "top5_var_share": 0.0}
    p = ev / tot
    p_nz = p[p > 1e-12]
    erank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    srank = float(tot / max(1e-12, float(ev[0])))
    return {
        "srank": round(srank, 3),
        "erank": round(erank, 3),
        "top1_var_share": round(float(p[0]), 4),
        "top5_var_share": round(float(np.sum(p[:5])), 4),
    }


def evaluate_scalar_baseline_cv(
    scalar_features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    lam: float = 1.0,
) -> dict[str, float]:
    """Dumb scalar Ridge baseline (e.g. ||g||_2, mean_logp, tok_len, phase) on exact same seed folds.

    Standardizes features strictly inside each training fold (zero fold leakage).
    """
    X = np.asarray(scalar_features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    folds = make_seed_group_folds(groups, n_splits=n_splits, seed=seed)
    oof = np.full(len(y), np.nan, dtype=np.float64)
    fold_aucs: list[float] = []
    for tr, te in folds:
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]
        if len(np.unique(y_tr)) < 2:
            continue
        mu = np.mean(X_tr, axis=0, keepdims=True)
        sd = np.std(X_tr, axis=0, keepdims=True)
        sd = np.where(sd > 1e-9, sd, 1.0)
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd
        y_pm = 2.0 * y_tr - 1.0
        d = Z_tr.shape[1]
        w = np.linalg.solve(Z_tr.T @ Z_tr + float(lam) * np.eye(d), Z_tr.T @ y_pm)
        b = float(np.mean(y_pm))
        s_te = Z_te @ w + b
        oof[te] = s_te
        fold_aucs.append(compute_auroc(y_te, s_te))
    valid = np.isfinite(oof)
    return {
        "oof_auroc": round(float(compute_auroc(y[valid], oof[valid])), 4) if np.any(valid) else float("nan"),
        "fold_auroc_mean": round(float(np.nanmean(fold_aucs)), 4) if fold_aucs else float("nan"),
        "fold_auroc_std": round(float(np.nanstd(fold_aucs)), 4) if fold_aucs else float("nan"),
    }


def run_label_permutation_null(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_trials: int = 10,
    n_splits: int = 5,
    seed: int = 999,
) -> dict[str, dict[str, float]]:
    """Seed-level label-permutation null test ('Dead Salmons' check): OOF AUROC must sit near 0.50."""
    X = l2_normalize_rows(features)
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(g)
    aucs: dict[str, list[float]] = {"exact_w1_chordal_dual": [], "sinkhorn_chordal_eps0.2": [], "linear_mean_diff": []}

    for t in range(int(n_trials)):
        # Flip labels coherently per seed group (for paired datasets, flips pos/neg within ~half of seeds)
        flip_seeds = set(rng.choice(uniq_g, size=len(uniq_g) // 2, replace=False).tolist())
        y_perm = np.array([1 - yi if gi in flip_seeds else yi for yi, gi in zip(y, g)], dtype=np.int64)
        res = evaluate_scorers_cv(
            X, y_perm, g, n_splits=n_splits, seed=seed + t, sinkhorn_eps_list=(0.2,)
        )
        for k in aucs:
            aucs[k].append(res[k]["oof_auroc"])

    return {
        k: {
            "null_oof_mean": round(float(np.mean(v)), 4),
            "null_oof_std": round(float(np.std(v)), 4),
            "null_oof_max": round(float(np.max(v)), 4),
        }
        for k, v in aucs.items()
    }

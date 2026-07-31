"""Two-track alpha* solver for the Q/O and K/V risk tracks.

Each track independently solves:
  max sum(w * alpha)  s.t.  sum(s * alpha^2) <= eps,  0 <= alpha <= alpha_bar
water-filling: alpha_i = clip(w_i/(2*mu*s_i), 0, alpha_bar), mu found by
bisection so the risk constraint is satisfied (Appendix KKT derivation).
"""
import numpy as np


def risk_term(kappa, faith, d, gamma):
    """s_b = exp(gamma*(kappa_b+faith_b)) * d_b -- the paper's Sec 4.3 risk
    weight. kappa, faith, d: same shape (per-head or per-group)."""
    return np.exp(gamma * (kappa + faith)) * d


def group_max(x_h, gqa_ratio, H_kv):
    """Reduce per-head (num_layers, H_q) to per-group (num_layers, H_kv) via
    max over each group's member heads -- protects the worst-case head in
    the group. Used to derive kappa_g/faith_g from their per-head values."""
    assert x_h.shape[1] == gqa_ratio * H_kv, (
        f"H_q={x_h.shape[1]} != gqa_ratio*H_kv={gqa_ratio * H_kv} -- "
        "h_q/h_kv config mismatch would silently drop heads from the group max"
    )
    return np.stack(
        [x_h[:, g * gqa_ratio:(g + 1) * gqa_ratio].max(axis=1) for g in range(H_kv)],
        axis=1,
    )


def solve_budgeted_injection(w, r, alpha_bar, eps, tol=1e-10, max_expand=60):
    """max sum(w*alpha) s.t. sum(r*alpha^2) <= eps, 0<=alpha<=alpha_bar.

    w, r: 1D arrays, same length. r<=0 (zero risk) heads always saturate at
    alpha_bar regardless of mu, since they cost nothing against the budget.
    """
    w = np.asarray(w, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    n = w.shape[0]
    safe = r < 1e-12

    def alpha_of_mu(mu):
        alpha = np.full(n, alpha_bar, dtype=np.float64)
        active = ~safe
        if mu > 0:
            cand = w[active] / (2.0 * mu * r[active])
            alpha[active] = np.minimum(alpha_bar, np.maximum(0.0, cand))
        return alpha

    def risk_of_mu(mu):
        a = alpha_of_mu(mu)
        return float(np.sum(r * a * a))

    max_risk = risk_of_mu(0.0)
    if eps >= max_risk - 1e-15:
        return alpha_of_mu(0.0), 0.0  # budget slack: everyone saturates at alpha_bar

    mu_lo, mu_hi = 1e-12, 1.0
    it = 0
    while risk_of_mu(mu_hi) > eps and it < max_expand:
        mu_hi *= 2.0
        it += 1
    for _ in range(200):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        if risk_of_mu(mu_mid) > eps:
            mu_lo = mu_mid
        else:
            mu_hi = mu_mid
        if mu_hi - mu_lo < tol:
            break
    mu = 0.5 * (mu_lo + mu_hi)
    return alpha_of_mu(mu), mu


def compute_kappa(R_h, delta=1e-8):
    """R_h: any shape. Returns kappa of the same shape, in [0,1] via a
    log-zscore-sigmoid normalization."""
    logR = np.log(R_h + delta)
    mu, s = logR.mean(), logR.std() + 1e-12
    z = (logR - mu) / s
    return 1.0 / (1.0 + np.exp(-z))


def track1_QO(s_h_QO, w_h_QO, alpha_bar, eps_QO):
    """s_h_QO: risk_term(kappa_h, faith, d_h_QO, gamma), shape (num_layers, H_q).
    Returns alpha_h_QO*, same shape."""
    alpha_flat, mu = solve_budgeted_injection(w_h_QO.flatten(), s_h_QO.flatten(), alpha_bar, eps_QO)
    return alpha_flat.reshape(s_h_QO.shape), mu


def track2_KV(s_g_KV, w_g_KV, alpha_bar, eps_KV):
    """s_g_KV: risk_term(kappa_g, faith_g, d_g_KV, gamma), shape (num_layers, H_kv),
    with kappa_g/faith_g already reduced from per-head via group_max() --
    protecting the worst-case head in each GQA group. Returns alpha_g_KV*,
    same shape."""
    alpha_flat, mu = solve_budgeted_injection(w_g_KV.flatten(), s_g_KV.flatten(), alpha_bar, eps_KV)
    return alpha_flat.reshape(s_g_KV.shape), mu


def solve_alphas(kappa_h, faith_h, d_QO, d_KV, w_QO, w_KV, gamma, alpha_bar, frac,
                  gqa_ratio, H_kv, late_start, late_end, late_ceil):
    """Full \\S4.3 allocation, from raw per-head kappa/faith/Fisher terms to
    merge coefficients. kappa_h, faith_h, d_QO, w_QO: (num_layers, H_q).
    d_KV, w_KV: (num_layers, H_kv).

    Returns (a_QO, a_KV, a_F): per-head Q/O, per-group K/V, and per-layer
    FFN coefficients. a_F is the mean of that layer's Q/O coefficients,
    with the late-layer exclusion window [late_start,late_end) clamped to
    late_ceil.
    """
    kappa_g = group_max(kappa_h, gqa_ratio, H_kv)
    faith_g = group_max(faith_h, gqa_ratio, H_kv)

    s_QO = risk_term(kappa_h, faith_h, d_QO, gamma)
    s_KV = risk_term(kappa_g, faith_g, d_KV, gamma)
    eps_QO = frac * alpha_bar ** 2 * s_QO.sum()
    eps_KV = frac * alpha_bar ** 2 * s_KV.sum()

    a_QO, _ = track1_QO(s_QO, w_QO, alpha_bar, eps_QO)
    a_KV, _ = track2_KV(s_KV, w_KV, alpha_bar, eps_KV)

    a_F = a_QO.mean(axis=1).copy()
    a_F[late_start:late_end] = np.minimum(a_F[late_start:late_end], late_ceil)

    return a_QO, a_KV, a_F

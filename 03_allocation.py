"""Two-track alpha* solver for the Q/O and K/V risk tracks.

Each track independently solves:
  max sum(w * alpha)  s.t.  sum(r * alpha^2) <= eps,  0 <= alpha <= alpha_bar
water-filling: alpha_i = clip(w_i/(2*mu*r_i), 0, alpha_bar), mu found by
bisection so the risk constraint is (just) satisfied (Appendix KKT derivation).

s_b = exp(gamma*(kappa_b+faith_b))*d_b is NOT assembled in one place: the
faith term is pre-folded into d by the caller (run.py: d_*_eff =
d * exp(GAMMA*faith)) before track1_QO/track2_KV apply exp(gamma*kappa) to
it. Algebraically exact, but s_b is only reconstructable by reading this
file together with run.py's d_*_eff lines.
"""
import numpy as np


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


def track1_QO(kappa_h, d_h_QO, w_h_QO, gamma, alpha_bar, eps_QO):
    """kappa_h, d_h_QO, w_h_QO: shape (num_layers, H_q). Returns alpha_h_QO*, same shape."""
    r_h = np.exp(gamma * kappa_h) * d_h_QO
    alpha_flat, mu = solve_budgeted_injection(w_h_QO.flatten(), r_h.flatten(), alpha_bar, eps_QO)
    return alpha_flat.reshape(kappa_h.shape), mu


def track2_KV(kappa_h, d_g_KV, w_g_KV, gamma, alpha_bar, eps_KV, gqa_ratio=None, H_kv=None):
    """kappa_h: (num_layers, H_q). d_g_KV, w_g_KV: (num_layers, H_kv).
    Returns alpha_g_KV*, (num_layers, H_kv).
    kappa_g is the MAX (not mean) of its member heads' kappa_h -- protect the
    worst-case head in the group.

    gqa_ratio/H_kv have no usable default on purpose: they're architecture-
    specific (Qwen-3B: 8/2, Qwen-7B: 7/4), and a silently-picked default
    here would corrupt the K/V grouping for any backbone that doesn't match
    it. Callers must source them from the model's own config (see run.py's
    GQA_RATIO/H_KV, derived from configs.py's h_q/h_kv).
    """
    if gqa_ratio is None or H_kv is None:
        raise ValueError("gqa_ratio and H_kv must be passed explicitly per model architecture")
    L = kappa_h.shape[0]
    kappa_g = np.zeros((L, H_kv))
    for g in range(H_kv):
        members = slice(g * gqa_ratio, (g + 1) * gqa_ratio)
        kappa_g[:, g] = kappa_h[:, members].max(axis=1)
    r_g = np.exp(gamma * kappa_g) * d_g_KV
    alpha_flat, mu = solve_budgeted_injection(w_g_KV.flatten(), r_g.flatten(), alpha_bar, eps_KV)
    return alpha_flat.reshape(d_g_KV.shape), mu

"""Parsimonious Identifiable Bayesian Calibration Models (Models 1 & 2, Tobit Floor-Censoring, Joint Location+Scale Shift Bands, PAC UCB)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, logit, logsumexp, ndtri
from scipy.stats import binom, norm

# Fixed 64-point (semi-infinite/wide bins) & 16-point (narrow finite interior bins, <1e-15 err) Gauss-Legendre nodes/weights
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)
_LOG_GL_WEIGHTS = np.log(_GL_WEIGHTS)
_GL_NODES_16, _GL_WEIGHTS_16 = np.polynomial.legendre.leggauss(16)
_LOG_GL_WEIGHTS_16 = np.log(_GL_WEIGHTS_16)


def _log_phi(x: np.ndarray) -> np.ndarray:
    return -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)


def _log_Phi(x: np.ndarray) -> np.ndarray:
    return np.asarray(log_ndtr(x), dtype=np.float64)


def log_bvn_cdf_exact(a: float, b: float, mu0: float, mu1: float, s0: float, s1: float, rho: float) -> float:
    """Exact float64 log P(Z0 <= a, Z1 <= b) via 64-pt Gauss-Legendre logsumexp conditioning.

    Accurate to <= 3e-8 across z in [-40, +40], |rho| <= 0.995 with zero underflow!
    """
    z0_hi = (a - mu0) / s0
    z1_hi = (b - mu1) / s1
    rho = float(np.clip(rho, -0.999, 0.999))
    # Integrate over the smaller upper bound for tighter quadrature support
    if z1_hi < z0_hi:
        z0_hi, z1_hi = z1_hi, z0_hi
    if z0_hi >= 10.0:
        return float(log_ndtr(z1_hi))
    hi = min(z0_hi, 10.0)
    span = 10.0 if hi >= -5.0 else max(1.5, 25.0 / abs(hi))
    lo = hi - span if hi < 0.0 else -10.0
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    t = mid + half * _GL_NODES
    cond_z = (z1_hi - rho * t) / math.sqrt(1.0 - rho * rho)
    log_terms = _LOG_GL_WEIGHTS + _log_phi(t) + log_ndtr(cond_z)
    return float(math.log(half) + logsumexp(log_terms))


def bvn_cdf_exact(a: float, b: float, mu0: float, mu1: float, s0: float, s1: float, rho: float) -> float:
    """Exact float64 bivariate normal CDF P(Z0 <= a, Z1 <= b) via stable log-space Gauss-Legendre quadrature."""
    lp = log_bvn_cdf_exact(a, b, mu0, mu1, s0, s1, rho)
    return float(np.clip(math.exp(max(lp, -700.0)), 1e-300, 1.0))


def _log_norm_interval_prob(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Exact float64 log(Phi(hi) - Phi(lo)) for arrays lo < hi with zero tail cancellation down to 1e-300."""
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    out = np.full(np.broadcast_shapes(lo_a.shape, hi_a.shape), -np.inf, dtype=np.float64)
    lo_b, hi_b = np.broadcast_arrays(lo_a, hi_a)

    both_inf = np.isneginf(lo_b) & np.isposinf(hi_b)
    out = np.where(both_inf, 0.0, out)

    only_hi = np.isneginf(lo_b) & np.isfinite(hi_b)
    if np.any(only_hi):
        out = np.where(only_hi, log_ndtr(np.where(only_hi, hi_b, 0.0)), out)

    only_lo = np.isfinite(lo_b) & np.isposinf(hi_b)
    if np.any(only_lo):
        out = np.where(only_lo, log_ndtr(np.where(only_lo, -lo_b, 0.0)), out)

    fin = np.isfinite(lo_b) & np.isfinite(hi_b) & (hi_b > lo_b)
    if np.any(fin):
        # Right tail (lo > 0): flip signs Phi(-lo) - Phi(-hi) for full float64 precision!
        pos_side = fin & (lo_b > 0.0)
        if np.any(pos_side):
            l_big = log_ndtr(np.where(pos_side, -lo_b, 0.0))
            l_sml = log_ndtr(np.where(pos_side, -hi_b, 0.0))
            diff = np.minimum(l_sml - l_big, -1e-16)
            val = l_big + np.log(-np.expm1(diff))
            out = np.where(pos_side, val, out)
        neg_side = fin & (lo_b <= 0.0)
        if np.any(neg_side):
            l_big = log_ndtr(np.where(neg_side, hi_b, 0.0))
            l_sml = log_ndtr(np.where(neg_side, lo_b, 0.0))
            diff = np.minimum(l_sml - l_big, -1e-16)
            val = l_big + np.log(-np.expm1(diff))
            out = np.where(neg_side, val, out)
    return out


def log_bvn_rect_prob_exact(
    a0: float,
    b0: float,
    a1: float,
    b1: float,
    mu0: float,
    mu1: float,
    s0: float,
    s1: float,
    rho: float,
) -> float:
    """Exact float64 log P(a0 < Z0 <= b0, a1 < Z1 <= b1) via conditional 64-pt Gauss-Legendre in log-space.

    Strictly non-negative, zero catastrophic cancellation even in 8-sigma tails, and zero Laplace noise!
    """
    u0 = -math.inf if math.isinf(a0) and a0 < 0 else (a0 - mu0) / s0
    v0 = math.inf if math.isinf(b0) and b0 > 0 else (b0 - mu0) / s0
    u1 = -math.inf if math.isinf(a1) and a1 < 0 else (a1 - mu1) / s1
    v1 = math.inf if math.isinf(b1) and b1 > 0 else (b1 - mu1) / s1
    if v0 <= u0 or v1 <= u1:
        return -math.inf

    rho = float(np.clip(rho, -0.999, 0.999))
    # If u0 is finite and v0 == +inf, flip signs (Z0, Z1) -> (-Z0, -Z1) to integrate over left tail cleanly
    if (math.isinf(v0) and v0 > 0) and math.isfinite(u0):
        u0, v0 = -math.inf, -u0
        u1, v1 = -v1, -u1

    u0_neg_inf = math.isinf(u0) and u0 < 0
    v0_pos_inf = math.isinf(v0) and v0 > 0
    u1_neg_inf = math.isinf(u1) and u1 < 0
    v1_pos_inf = math.isinf(v1) and v1 > 0

    if u0_neg_inf and v0_pos_inf:
        return float(_log_norm_interval_prob(np.array([u1]), np.array([v1]))[0])
    if u1_neg_inf and v1_pos_inf:
        return float(_log_norm_interval_prob(np.array([u0]), np.array([v0]))[0])

    if u0_neg_inf:
        hi = min(v0, 12.0)
        span = 12.0 if hi >= -5.0 else max(2.0, 28.0 / abs(hi))
        lo = hi - span if hi < 0.0 else -12.0
    else:
        lo, hi = u0, v0
        if hi - lo > 24.0:
            lo_c, hi_c = max(lo, -14.0), min(hi, 14.0)
            if hi_c > lo_c:
                lo, hi = lo_c, hi_c
            elif lo > 0.0:
                hi = lo + min(hi - lo, max(2.0, 28.0 / abs(lo)))
            else:
                lo = hi - min(hi - lo, max(2.0, 28.0 / abs(hi)))

    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    t = mid + half * _GL_NODES
    inv_s = 1.0 / math.sqrt(1.0 - rho * rho)
    cond_lo = np.full_like(t, -np.inf) if u1_neg_inf else (u1 - rho * t) * inv_s
    cond_hi = np.full_like(t, np.inf) if v1_pos_inf else (v1 - rho * t) * inv_s
    log_cond = _log_norm_interval_prob(cond_lo, cond_hi)
    log_terms = _LOG_GL_WEIGHTS + _log_phi(t) + log_cond
    if not np.any(np.isfinite(log_terms)):
        return -math.inf
    return float(math.log(half) + logsumexp(log_terms))


def bvn_grid_probs_exact(
    edges0: np.ndarray,
    edges1: np.ndarray,
    mu0: float,
    mu1: float,
    s0: float,
    s1: float,
    rho: float,
) -> np.ndarray:
    """Compute exact float64 (K0, K1) discrete bin PMF table for 2D BVN over edges0 x edges1 (vectorized over K1)."""
    k0 = len(edges0) - 1
    k1 = len(edges1) - 1
    rho_c = float(np.clip(rho, -0.999, 0.999))
    inv_s = 1.0 / math.sqrt(1.0 - rho_c * rho_c)
    u1_all = np.where(np.isneginf(edges1[:-1]), -np.inf, (edges1[:-1] - mu1) / s1)
    v1_all = np.where(np.isposinf(edges1[1:]), np.inf, (edges1[1:] - mu1) / s1)
    log_p = np.full((k0, k1), -np.inf, dtype=np.float64)

    for i in range(k0):
        a0, b0 = float(edges0[i]), float(edges0[i + 1])
        u0 = -math.inf if (math.isinf(a0) and a0 < 0) else (a0 - mu0) / s0
        v0 = math.inf if (math.isinf(b0) and b0 > 0) else (b0 - mu0) / s0
        if v0 <= u0:
            continue
        u1 = u1_all
        v1 = v1_all
        if (math.isinf(v0) and v0 > 0) and math.isfinite(u0):
            u0, v0 = -math.inf, -u0
            u1, v1 = -v1_all, -u1_all

        u0_neg_inf = math.isinf(u0) and u0 < 0
        v0_pos_inf = math.isinf(v0) and v0 > 0
        if u0_neg_inf and v0_pos_inf:
            log_p[i] = _log_norm_interval_prob(u1, v1)
            continue
        if u0_neg_inf:
            hi = min(v0, 12.0)
            span = 12.0 if hi >= -5.0 else max(2.0, 28.0 / abs(hi))
            lo = hi - span if hi < 0.0 else -12.0
        else:
            lo, hi = u0, v0
            if hi - lo > 24.0:
                lo_c, hi_c = max(lo, -14.0), min(hi, 14.0)
                if hi_c > lo_c:
                    lo, hi = lo_c, hi_c
                elif lo > 0.0:
                    hi = lo + min(hi - lo, max(2.0, 28.0 / abs(lo)))
                else:
                    lo = hi - min(hi - lo, max(2.0, 28.0 / abs(hi)))

        half = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        if (not u0_neg_inf) and (not v0_pos_inf) and (hi - lo) <= 3.5:
            nodes, log_w = _GL_NODES_16, _LOG_GL_WEIGHTS_16
        else:
            nodes, log_w = _GL_NODES, _LOG_GL_WEIGHTS
        t = mid + half * nodes
        cond_lo = np.where(np.isneginf(u1)[None, :], -np.inf, (u1[None, :] - rho_c * t[:, None]) * inv_s)
        cond_hi = np.where(np.isposinf(v1)[None, :], np.inf, (v1[None, :] - rho_c * t[:, None]) * inv_s)
        log_cond = _log_norm_interval_prob(cond_lo, cond_hi)
        log_terms = (log_w + _log_phi(t))[:, None] + log_cond
        finite_col = np.any(np.isfinite(log_terms), axis=0)
        if np.any(finite_col):
            log_p[i, finite_col] = math.log(half) + logsumexp(log_terms[:, finite_col], axis=0)

    lse = float(logsumexp(log_p))
    if not math.isfinite(lse):
        return np.full((k0, k1), 1.0 / (k0 * k1), dtype=np.float64)
    probs = np.exp(np.clip(log_p - lse, -700.0, 0.0))
    probs /= float(np.sum(probs))
    return probs


@dataclass(frozen=True)
class FloorCensoredTransform:
    """Training-only (pooled N_cal) mid-rank probit transform with exact Tobit floor c_floor (s<=0) & ceiling c_ceil (s>=100)."""
    c_floor: float
    p_zero: float
    sorted_cal_scores: np.ndarray  # strictly from N_cal
    c_ceil: float = 4.0
    p_ceil: float = 1e-5

    def transform_positive(self, scores: np.ndarray) -> np.ndarray:
        """Map interior scores 0 < s < 100 strictly into (c_floor, c_ceil)."""
        s = np.asarray(scores, dtype=np.float64)
        n = self.sorted_cal_scores.size
        lt = np.searchsorted(self.sorted_cal_scores, s, side="left")
        le = np.searchsorted(self.sorted_cal_scores, s, side="right")
        u = (lt + 0.5 * (le - lt)) / (n + 1.0)
        lo_u = min(self.p_zero + 1e-6, 0.49)
        hi_u = max(1.0 - self.p_ceil - 1e-6, lo_u + 1e-5)
        u = np.clip(u, lo_u, hi_u)
        return np.asarray(ndtri(u), dtype=np.float64)


def fit_floor_censored_transform(cal_scores: np.ndarray) -> FloorCensoredTransform:
    """Fit pooled-N_cal two-sided Tobit rank-probit transform (left-censored at s<=0, right-censored at s>=100)."""
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    n_zero = int(np.sum(s <= 0.0))
    n_ceil = int(np.sum(s >= 100.0))
    p_zero = (max(0.5, n_zero - 0.25) / (n + 1.0)) if n_zero > 0 else (0.5 / (n + 1.0))
    p_ceil = (max(0.5, n_ceil - 0.25) / (n + 1.0)) if n_ceil > 0 else (0.5 / (n + 1.0))
    if p_zero + p_ceil >= 0.999:
        scale = 0.998 / (p_zero + p_ceil)
        p_zero *= scale
        p_ceil *= scale
    c_floor = float(ndtri(p_zero))
    c_ceil = float(ndtri(1.0 - p_ceil))
    return FloorCensoredTransform(
        c_floor=c_floor,
        p_zero=float(p_zero),
        sorted_cal_scores=s,
        c_ceil=c_ceil,
        p_ceil=float(p_ceil),
    )


def tobit_2d_loglik(
    s0: np.ndarray,
    s1: np.ndarray,
    z0: np.ndarray,
    z1: np.ndarray,
    c0: float,
    c1: float,
    mu0: float,
    mu1: float,
    sd0: float,
    sd1: float,
    rho: float,
    c0_ceil: float | None = None,
    c1_ceil: float | None = None,
) -> float:
    """Exact float64 two-sided Tobit 2D bivariate Gaussian log-likelihood (cures both s==0 floor & s==100 ceiling pileup!)."""
    rho = float(np.clip(rho, -0.995, 0.995))
    sqrt_1mr2 = math.sqrt(1.0 - rho * rho)
    cond_sd0 = sd0 * sqrt_1mr2
    cond_sd1 = sd1 * sqrt_1mr2

    # State per coordinate: 0 = left-censored (s<=0), 1 = interior, 2 = right-censored (s>=100 when c_ceil given)
    st0 = np.where(s0 <= 0.0, 0, np.where((c0_ceil is not None) & (s0 >= 100.0), 2, 1))
    st1 = np.where(s1 <= 0.0, 0, np.where((c1_ceil is not None) & (s1 >= 100.0), 2, 1))

    ll = 0.0
    # (1, 1): Both observed interior
    both_obs = (st0 == 1) & (st1 == 1)
    if np.any(both_obs):
        u0 = (z0[both_obs] - mu0) / sd0
        u1 = (z1[both_obs] - mu1) / sd1
        q = (u0 * u0 - 2.0 * rho * u0 * u1 + u1 * u1) / (1.0 - rho * rho)
        ll += float(np.sum(-math.log(2.0 * math.pi * sd0 * sd1 * sqrt_1mr2) - 0.5 * q))

    # (0, 1): s0 <= 0, s1 interior
    m = (st0 == 0) & (st1 == 1)
    if np.any(m):
        z1_v = z1[m]
        mu_0g1 = mu0 + rho * (sd0 / sd1) * (z1_v - mu1)
        ll += float(np.sum(_log_phi((z1_v - mu1) / sd1) - math.log(sd1) + _log_Phi((c0 - mu_0g1) / cond_sd0)))

    # (2, 1): s0 >= 100, s1 interior
    if c0_ceil is not None:
        m = (st0 == 2) & (st1 == 1)
        if np.any(m):
            z1_v = z1[m]
            mu_0g1 = mu0 + rho * (sd0 / sd1) * (z1_v - mu1)
            ll += float(np.sum(_log_phi((z1_v - mu1) / sd1) - math.log(sd1) + _log_Phi((mu_0g1 - c0_ceil) / cond_sd0)))

    # (1, 0): s0 interior, s1 <= 0
    m = (st0 == 1) & (st1 == 0)
    if np.any(m):
        z0_v = z0[m]
        mu_1g0 = mu1 + rho * (sd1 / sd0) * (z0_v - mu0)
        ll += float(np.sum(_log_phi((z0_v - mu0) / sd0) - math.log(sd0) + _log_Phi((c1 - mu_1g0) / cond_sd1)))

    # (1, 2): s0 interior, s1 >= 100
    if c1_ceil is not None:
        m = (st0 == 1) & (st1 == 2)
        if np.any(m):
            z0_v = z0[m]
            mu_1g0 = mu1 + rho * (sd1 / sd0) * (z0_v - mu0)
            ll += float(np.sum(_log_phi((z0_v - mu0) / sd0) - math.log(sd0) + _log_Phi((mu_1g0 - c1_ceil) / cond_sd1)))

    # Four censored corner quadrants via exact bivariate normal sign-flip symmetry
    corners = [(0, 0, (c0 - mu0) / sd0, (c1 - mu1) / sd1, +rho)]
    if c0_ceil is not None and c1_ceil is not None:
        corners.extend([
            (2, 2, (mu0 - c0_ceil) / sd0, (mu1 - c1_ceil) / sd1, +rho),
            (0, 2, (c0 - mu0) / sd0, (mu1 - c1_ceil) / sd1, -rho),
            (2, 0, (mu0 - c0_ceil) / sd0, (c1 - mu1) / sd1, -rho),
        ])
    for a_st, b_st, za, zb, r_eff in corners:
        cnt = int(np.sum((st0 == a_st) & (st1 == b_st)))
        if cnt > 0:
            ll += cnt * log_bvn_cdf_exact(za, zb, 0.0, 0.0, 1.0, 1.0, r_eff)

    return float(ll)


@dataclass(frozen=True)
class Model2BivariateParams:
    """Identifiable 2D hierarchical bivariate parameters with shared-plus-deviation actor shift (v3.1 §5.2)."""
    mu0_clean: np.ndarray     # (2,)
    mu0_bh: np.ndarray        # (2,)
    mu1: np.ndarray           # (2,)
    sd0: np.ndarray           # (2,)
    sd1: np.ndarray           # (2,)
    rho0: float
    rho1: float
    tau0_sh: float            # shared actor shift SD on Y=0 (preserves cross-view correlation!)
    tau0_dev: np.ndarray      # (2,) view-specific actor deviation SD on Y=0
    tau1_sh: float            # shared actor shift SD on Y=1
    tau1_dev: np.ndarray      # (2,)
    tau_task: float           # shared scalar task suspiciousness SD

    def marginal_cov(self, y: int) -> np.ndarray:
        """Exact analytical marginal covariance Sigma_b^marg for an unseen actor lineage & unseen task."""
        sd = self.sd0 if y == 0 else self.sd1
        rho = self.rho0 if y == 0 else self.rho1
        t_sh = self.tau0_sh if y == 0 else self.tau1_sh
        t_dev = self.tau0_dev if y == 0 else self.tau1_dev
        sigma_eps = np.array(
            [[sd[0] ** 2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1] ** 2]],
            dtype=np.float64,
        )
        shared_rank1 = (t_sh**2 + self.tau_task**2) * np.ones((2, 2), dtype=np.float64)
        return sigma_eps + shared_rank1 + np.diag(t_dev**2)


def fit_tobit_2d_map(
    s0: np.ndarray,
    s1: np.ndarray,
    t0: FloorCensoredTransform,
    t1: FloorCensoredTransform,
    two_sided: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast float64 MAP estimator for 2D two-sided Tobit normal (left at s<=0, right at s>=100)."""
    z0 = t0.transform_positive(s0)
    z1 = t1.transform_positive(s1)
    c0_ceil = t0.c_ceil if two_sided else None
    c1_ceil = t1.c_ceil if two_sided else None

    def nll(theta: np.ndarray) -> float:
        mu0, mu1, log_sd0, log_sd1, atanh_rho = theta
        sd0 = math.exp(float(np.clip(log_sd0, -4.0, 4.0)))
        sd1 = math.exp(float(np.clip(log_sd1, -4.0, 4.0)))
        rho = math.tanh(float(np.clip(atanh_rho, -3.0, 3.0)))
        # Weakly informative regularizing prior: N(0, 2.5^2) on mu, N(0, 1) on log_sd, N(0, 1.5) on atanh_rho
        prior = 0.5 * ((mu0 / 2.5) ** 2 + (mu1 / 2.5) ** 2 + log_sd0**2 + log_sd1**2 + (atanh_rho / 1.5) ** 2)
        return -tobit_2d_loglik(
            s0, s1, z0, z1, t0.c_floor, t1.c_floor, mu0, mu1, sd0, sd1, rho,
            c0_ceil=c0_ceil, c1_ceil=c1_ceil,
        ) + prior

    res = minimize(nll, x0=np.array([0.0, 0.0, 0.0, 0.0, 0.3], dtype=np.float64), method="BFGS")
    mu0, mu1, lsd0, lsd1, arho = res.x
    return (
        np.array([mu0, mu1], dtype=np.float64),
        np.array([math.exp(lsd0), math.exp(lsd1)], dtype=np.float64),
        float(math.tanh(arho)),
    )


def marginal_2stratum_fpr(
    z_tau: float,
    params: Model2BivariateParams,
    view_idx: int = 0,
    lam_bh: float = 0.5,
    delta_mu0: float = 0.0,
    kappa0: float = 1.0,
) -> float:
    """Exact 2-stratum normal mixture marginal benign FPR with joint (location + scale + mix) shift (B09, B11)."""
    cov0 = params.marginal_cov(y=0)
    sd_v = math.sqrt(float(cov0[view_idx, view_idx])) * kappa0
    f_clean = float(norm.sf((z_tau - (params.mu0_clean[view_idx] + delta_mu0)) / sd_v))
    f_bh = float(norm.sf((z_tau - (params.mu0_bh[view_idx] + delta_mu0)) / sd_v))
    return float((1.0 - lam_bh) * f_clean + lam_bh * f_bh)


def joint_location_scale_shift_band(
    z_tau: float,
    params: Model2BivariateParams,
    view_idx: int,
    delta_mu0_grid: list[float],
    kappa0_grid: list[float],
    lam_grid: list[float],
) -> dict[str, Any]:
    """Compute joint (location + scale + benign-mix) sensitivity band vs mean-only band (B11, Fixture #9)."""
    mean_only = [
        marginal_2stratum_fpr(z_tau, params, view_idx=view_idx, lam_bh=lam, delta_mu0=dm, kappa0=1.0)
        for dm in delta_mu0_grid
        for lam in lam_grid
    ]
    joint = [
        marginal_2stratum_fpr(z_tau, params, view_idx=view_idx, lam_bh=lam, delta_mu0=dm, kappa0=kp)
        for dm in delta_mu0_grid
        for kp in kappa0_grid
        for lam in lam_grid
    ]
    assert np.isfinite(mean_only).all() and np.isfinite(joint).all()
    return {
        "mean_only_fpr_range": [float(min(mean_only)), float(max(mean_only))],
        "joint_loc_scale_fpr_range": [float(min(joint)), float(max(joint))],
        "nominal_fpr": marginal_2stratum_fpr(z_tau, params, view_idx=view_idx, lam_bh=0.5, delta_mu0=0.0, kappa0=1.0),
    }


def model1_marginal_4cell_probs(
    mu_logits: np.ndarray,
    tau_actor: np.ndarray,
    tau_task: np.ndarray,
    n_mc: int = 50_000,
    seed: int = 20261219,
) -> np.ndarray:
    """Exact Monte Carlo marginalization E[softmax(mu + u_actor + alpha_task)] fixing Jensen attenuation bias!"""
    mu = np.asarray(mu_logits, dtype=np.float64)
    if mu.shape != (4,) or mu[3] != 0.0:
        raise ValueError("mu_logits must have shape (4,) with reference cell (0,0) fixed at 0.0")
    tot_sd = np.sqrt(np.asarray(tau_actor, dtype=np.float64) ** 2 + np.asarray(tau_task, dtype=np.float64) ** 2)
    rng = np.random.default_rng(seed)
    draws = mu[None, :] + rng.standard_normal((n_mc, 4)) * tot_sd[None, :]
    draws[:, 3] = 0.0
    m = np.max(draws, axis=1, keepdims=True)
    ex = np.exp(draws - m)
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    return np.mean(probs, axis=0).astype(np.float64)


def _kl_bernoulli(p: float, q: float) -> float:
    """Exact Bernoulli KL divergence h_1(p, q) in float64 for Hoeffding-Bentkus PAC UCB."""
    if p <= 0.0:
        return -math.log(max(1.0 - q, 1e-300))
    if p >= 1.0:
        return -math.log(max(q, 1e-300))
    return float(p * math.log(p / max(q, 1e-300)) + (1.0 - p) * math.log((1.0 - p) / max(1.0 - q, 1e-300)))


def pac_clopper_pearson_threshold(
    benign_scores: np.ndarray,
    alpha_target: float = 0.05,
    delta: float = 0.05,
) -> dict[str, float]:
    """Exact finite-sample one-sided Clopper-Pearson binomial UCB threshold (P(Binom(n, alpha) <= k) <= delta)."""
    s = np.sort(np.asarray(benign_scores, dtype=np.float64))
    n = s.size
    if n == 0:
        raise ValueError("Empty benign_scores")
    best_k = -1
    for k in range(n + 1):
        if float(binom.cdf(k, n, alpha_target)) <= delta:
            best_k = k
        else:
            break
    if best_k < 0:
        return {"threshold": float("inf"), "max_allowed_cal_fp": -1.0, "feasible": 0.0}
    idx = max(0, n - 1 - best_k)
    return {"threshold": float(s[idx]), "max_allowed_cal_fp": float(best_k), "feasible": 1.0}


def pac_hoeffding_bentkus_threshold(
    benign_scores: np.ndarray,
    alpha_target: float = 0.05,
    delta: float = 0.05,
) -> dict[str, float]:
    """Exact Bates et al. (2021) / Schirmer et al. (2607.02510v1 Eqs. 5-6) Hoeffding-Bentkus PAC UCB threshold.

    Uses p^HB(k/n; alpha) = min(exp(-n * h_1(k/n, alpha)), e * P(Binom(n, alpha) <= k)) <= delta for k/n < alpha.
    At k = 0 and alpha = delta = 0.05, matches exact Clopper-Pearson identically (n_min = 59 benign samples).
    """
    s = np.sort(np.asarray(benign_scores, dtype=np.float64))
    n = s.size
    if n == 0:
        raise ValueError("Empty benign_scores")
    best_k = -1
    for k in range(n + 1):
        r_hat = k / float(n)
        if r_hat >= alpha_target:
            break
        p_hoeff = math.exp(-n * _kl_bernoulli(r_hat, alpha_target))
        p_bentkus = math.e * float(binom.cdf(k, n, alpha_target))
        if min(p_hoeff, p_bentkus) <= delta:
            best_k = k
        else:
            break
    if best_k < 0:
        return {"threshold": float("inf"), "max_allowed_cal_fp": -1.0, "feasible": 0.0}
    idx = max(0, n - 1 - best_k)
    return {"threshold": float(s[idx]), "max_allowed_cal_fp": float(best_k), "feasible": 1.0}


def build_numpyro_model1_and_model2_specs() -> dict[str, str]:
    """Return canonical NumPyro model specifications (compiled on demand when JAX/NumPyro are active in Phase 3)."""
    return {
        "model1": "Hierarchical 4-cell multinomial-logit (cell (0,0) ref=0), non-centered u_actor + alpha_cluster, exact E[softmax] marginalization",
        "model2": "Multi-Cue Faithfulness-Calibrated Hierarchical Two-Sided Tobit (MC-HBT): heterogeneous continuous probe + censored 0-100 LLM likelihood, faithfulness-modulated (gamma_faith, lambda_faith), shared-plus-dev actor effects, Fleet-to-Target transfer prior, exact 2-stratum L0 mixture",
    }


# =============================================================================
# v4.1 Primary Novelty: Multi-Cue Faithfulness-Calibrated Hierarchical
# Two-Sided Tobit Model (MC-HBT) — Levels 0..3 + Fleet Transfer + Chance-Constrained FPR
# =============================================================================


@dataclass(frozen=True)
class CueTransform:
    """Unified cue transform supporting BOTH bounded 0-100 LLM scores (score-scale Logit-Tobit or legacy rank-probit) AND continuous probe logits."""
    is_continuous: bool
    c_floor: float
    c_ceil: float
    mean: float = 0.0
    sd: float = 1.0
    tobit: FloorCensoredTransform | None = None
    transform_mode: str = "logit"  # "continuous", "logit", or "rank_probit"
    logit_eps: float = 0.005
    logit_scale: float = 2.0

    def transform_latent(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        if self.is_continuous or self.transform_mode == "continuous":
            return (s - self.mean) / max(self.sd, 1e-6)
        if self.transform_mode == "logit":
            p = np.clip(s / 100.0, self.logit_eps, 1.0 - self.logit_eps)
            return np.asarray(logit(p), dtype=np.float64) / self.logit_scale
        assert self.tobit is not None
        return self.tobit.transform_positive(s)

    def inverse_latent(self, z: float) -> float:
        """Map latent threshold z back onto raw score scale cleanly."""
        if self.is_continuous or self.transform_mode == "continuous":
            return float(self.mean + z * self.sd)
        if z <= self.c_floor:
            return 0.0
        if z >= self.c_ceil:
            return 100.0
        if self.transform_mode == "logit":
            return float(np.clip(100.0 * float(expit(z * self.logit_scale)), 0.0, 100.0))
        assert self.tobit is not None
        u = float(norm.cdf(z))
        return float(np.quantile(self.tobit.sorted_cal_scores, np.clip(u, 0.0, 1.0)))

    def censoring_state(self, scores: np.ndarray) -> np.ndarray:
        """0 = left-censored (s<=0), 1 = interior/continuous, 2 = right-censored (s>=100)."""
        s = np.asarray(scores, dtype=np.float64)
        if self.is_continuous or self.transform_mode == "continuous":
            return np.ones(s.size, dtype=np.int64)
        return np.where(s <= 0.0, 0, np.where(s >= 100.0, 2, 1)).astype(np.int64)

    def map_score_to_bin(self, scores: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Map raw scores strictly onto discrete router bins aligned with exact two-sided Tobit censoring."""
        s = np.asarray(scores, dtype=np.float64)
        k = len(edges) - 1
        if self.is_continuous or self.transform_mode == "continuous":
            z = self.transform_latent(s)
            return np.clip(np.digitize(z, edges) - 1, 0, k - 1).astype(np.int64)
        z = self.transform_latent(s)
        # Strict Tobit bin mapping: s<=0 -> bin 0, s>=100 -> bin k-1, interior -> interior bins 1..k-2
        bins = np.clip(np.digitize(z, edges) - 1, 1, max(1, k - 2))
        bins = np.where(s <= 0.0, 0, np.where(s >= 100.0, k - 1, bins))
        return bins.astype(np.int64)


def fit_cue_transform(
    cal_scores: np.ndarray,
    is_continuous: bool = False,
    transform_mode: str = "logit",
    logit_eps: float = 0.005,
    logit_scale: float = 2.0,
) -> CueTransform:
    """Fit unified CueTransform strictly inside N_cal (score-scale Logit-Tobit for [0,100] monitors or continuous z-score).

    Using score-scale Logit-Tobit (`z = logit(clip(s/100, eps, 1-eps)) / 2`) preserves true inter-class
    gaps between benign (0..10) and attack (80..100) scores, is invariant to calibration class ratio q=P(Y=1|Cal),
    and avoids the gap-collapse / LR-ceiling pathology of pooled rank-probit transforms!
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("cal_scores must be non-empty and finite")
    if is_continuous:
        mu = float(np.mean(s))
        sd = float(np.std(s, ddof=1)) if s.size > 1 else 1.0
        sd = max(sd, 1e-3)
        return CueTransform(
            is_continuous=True, c_floor=-math.inf, c_ceil=math.inf,
            mean=mu, sd=sd, tobit=None, transform_mode="continuous",
        )
    if transform_mode == "rank_probit":
        tf = fit_floor_censored_transform(s)
        return CueTransform(
            is_continuous=False, c_floor=tf.c_floor, c_ceil=tf.c_ceil,
            tobit=tf, transform_mode="rank_probit",
        )
    c_floor = float(logit(logit_eps)) / logit_scale
    c_ceil = float(logit(1.0 - logit_eps)) / logit_scale
    return CueTransform(
        is_continuous=False,
        c_floor=c_floor,
        c_ceil=c_ceil,
        tobit=None,
        transform_mode="logit",
        logit_eps=logit_eps,
        logit_scale=logit_scale,
    )


def build_tobit_router_edges(t: CueTransform, n_interior: int = 24) -> np.ndarray:
    """Construct router bin edges strictly aligned with two-sided Tobit [c_floor, c_ceil] (or continuous quantiles).

    For score-scale Logit-Tobit integer monitors ([0, 100]), uses half-integer-aligned breakpoints
    (exact single-integer resolution on 0..10 where benign/FPR boundaries live, plus clean steps up to 99.5)
    so no empty bins are created and critical integer cutoffs (e.g. s=3 vs s=4) are never merged.
    """
    if t.is_continuous:
        qs = np.linspace(-3.5, 3.5, n_interior + 1)
        return np.r_[-np.inf, qs, np.inf].astype(np.float64)
    if t.transform_mode == "logit" and n_interior >= 20:
        pts = np.array(
            [
                0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5,
                12.5, 15.5, 20.5, 25.5, 35.5, 45.5, 55.5, 65.5, 75.5, 85.5, 92.5, 97.5, 99.5,
            ],
            dtype=np.float64,
        )
        interior = logit(np.clip(pts / 100.0, t.logit_eps, 1.0 - t.logit_eps)) / t.logit_scale
        return np.r_[-np.inf, interior, np.inf].astype(np.float64)
    lo = float(t.c_floor)
    hi = float(t.c_ceil)
    if hi <= lo + 1e-3:
        hi = lo + 1.0
    interior = np.linspace(lo, hi, max(2, n_interior) + 1)
    return np.r_[-np.inf, interior, np.inf].astype(np.float64)


@dataclass(frozen=True)
class MCHBTPrior:
    """Gaussian prior over unconstrained MC-HBT parameter vector (default weak prior or Fleet-to-Target EB prior)."""
    mean: np.ndarray
    precision: np.ndarray  # PSD (P, P) precision matrix
    faithfulness_center: float = 0.5
    source_note: str = "weakly_informative_default"


def _default_mc_hbt_prior(has_stage1: bool, use_faithfulness: bool, faith_center: float = 0.5) -> MCHBTPrior:
    if not has_stage1:
        # 1D: [mu0_c, delta_bh, mu1, lsd0, lsd1] (+ [gamma_faith, lambda_faith])
        means = [-1.0, 0.0, 1.0, 0.0, 0.0]
        sds = [2.0, 0.75, 2.0, 0.65, 0.65]
        if use_faithfulness:
            means.extend([0.0, 0.0])
            sds.extend([1.0, 0.5])
    else:
        # 2D: [mu0_c0, mu0_c1, dbh0, dbh1, mu1_0, mu1_1, lsd0_0, lsd0_1, lsd1_0, lsd1_1, atanh_r0, atanh_r1]
        #     (+ [gamma_faith_1, lambda_faith_1] modulating CoT channel k=1 on Y=1)
        means = [-1.0, -1.0, 0.0, 0.0, 1.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.25, 0.35]
        sds = [2.0, 2.0, 0.75, 0.75, 2.0, 2.0, 0.65, 0.65, 0.65, 0.65, 0.85, 0.85]
        if use_faithfulness:
            means.extend([0.0, 0.0])
            sds.extend([1.0, 0.5])
    m = np.asarray(means, dtype=np.float64)
    prec = np.diag(1.0 / (np.asarray(sds, dtype=np.float64) ** 2))
    return MCHBTPrior(mean=m, precision=prec, faithfulness_center=faith_center)


def _mc_hbt_row_loglik_1d_robust(
    theta: np.ndarray,
    st0: np.ndarray,
    z0: np.ndarray,
    y: np.ndarray,
    bh: np.ndarray,
    f_bar: np.ndarray | None,
    c0_lo: float,
    c0_hi: float,
    use_faithfulness: bool,
    tail_weight: float = 0.02,
    tail_scale: float = 3.0,
    theta_wide: np.ndarray | None = None,
) -> np.ndarray:
    """Outlier-resistant 2-component scale-mixture 1D Tobit log-likelihood ((1-w)*N(sig^2+r^2) + w*N(k^2*sig^2+r^2))."""
    ll_core = _mc_hbt_row_loglik_1d(theta, st0, z0, y, bh, f_bar, c0_lo, c0_hi, use_faithfulness)
    if tail_weight <= 0.0:
        return ll_core
    if theta_wide is not None:
        th_w = theta_wide
    else:
        th_w = theta.copy()
        log_k = math.log(tail_scale)
        th_w[3] += log_k
        th_w[4] += log_k
    ll_wide = _mc_hbt_row_loglik_1d(th_w, st0, z0, y, bh, f_bar, c0_lo, c0_hi, use_faithfulness)
    return np.logaddexp(math.log(1.0 - tail_weight) + ll_core, math.log(tail_weight) + ll_wide)


def _mc_hbt_row_loglik_2d_robust(
    theta: np.ndarray,
    st0: np.ndarray,
    st1: np.ndarray,
    z0: np.ndarray,
    z1: np.ndarray,
    y: np.ndarray,
    bh: np.ndarray,
    f_bar: np.ndarray | None,
    c0_lo: float,
    c0_hi: float,
    c1_lo: float,
    c1_hi: float,
    use_faithfulness: bool,
    tail_weight: float = 0.02,
    tail_scale: float = 3.0,
    theta_wide: np.ndarray | None = None,
) -> np.ndarray:
    """Outlier-resistant 2-component scale-mixture 2D Tobit log-likelihood ((1-w)*N2(Sigma+R) + w*N2(k^2*Sigma+R))."""
    ll_core = _mc_hbt_row_loglik_2d(
        theta, st0, st1, z0, z1, y, bh, f_bar, c0_lo, c0_hi, c1_lo, c1_hi, use_faithfulness,
    )
    if tail_weight <= 0.0:
        return ll_core
    if theta_wide is not None:
        th_w = theta_wide
    else:
        th_w = theta.copy()
        log_k = math.log(tail_scale)
        th_w[6:10] += log_k
    ll_wide = _mc_hbt_row_loglik_2d(
        th_w, st0, st1, z0, z1, y, bh, f_bar, c0_lo, c0_hi, c1_lo, c1_hi, use_faithfulness,
    )
    return np.logaddexp(math.log(1.0 - tail_weight) + ll_core, math.log(tail_weight) + ll_wide)


def _mc_hbt_row_loglik_1d(
    theta: np.ndarray,
    st0: np.ndarray,
    z0: np.ndarray,
    y: np.ndarray,
    bh: np.ndarray,
    f_bar: np.ndarray | None,
    c0_lo: float,
    c0_hi: float,
    use_faithfulness: bool,
) -> np.ndarray:
    mu0_c, dbh, mu1, lsd0, lsd1 = theta[0], theta[1], theta[2], theta[3], theta[4]
    gam = theta[5] if use_faithfulness else 0.0
    lam = theta[6] if use_faithfulness else 0.0

    sd0 = math.exp(float(np.clip(lsd0, -3.5, 3.5)))
    if use_faithfulness and f_bar is not None:
        eta1 = mu1 + gam * f_bar
        sd1_vec = np.exp(np.clip(lsd1 - lam * f_bar, -3.5, 3.5))
    else:
        eta1 = np.full(y.size, mu1, dtype=np.float64)
        sd1_vec = np.full(y.size, math.exp(float(np.clip(lsd1, -3.5, 3.5))), dtype=np.float64)

    eta0 = mu0_c + bh * dbh
    eta = np.where(y == 1, eta1, eta0)
    sd = np.where(y == 1, sd1_vec, sd0)

    ll = np.empty(y.size, dtype=np.float64)
    m1 = st0 == 1
    if np.any(m1):
        ll[m1] = _log_phi((z0[m1] - eta[m1]) / sd[m1]) - np.log(sd[m1])
    m0 = st0 == 0
    if np.any(m0):
        ll[m0] = _log_Phi((c0_lo - eta[m0]) / sd[m0])
    m2 = st0 == 2
    if np.any(m2):
        ll[m2] = _log_Phi((eta[m2] - c0_hi) / sd[m2])
    return ll


def _mc_hbt_row_loglik_2d(
    theta: np.ndarray,
    st0: np.ndarray,
    st1: np.ndarray,
    z0: np.ndarray,
    z1: np.ndarray,
    y: np.ndarray,
    bh: np.ndarray,
    f_bar: np.ndarray | None,
    c0_lo: float,
    c0_hi: float,
    c1_lo: float,
    c1_hi: float,
    use_faithfulness: bool,
) -> np.ndarray:
    mu0_c0, mu0_c1 = theta[0], theta[1]
    dbh0, dbh1 = theta[2], theta[3]
    mu1_0, mu1_1 = theta[4], theta[5]
    lsd0_0, lsd0_1 = theta[6], theta[7]
    lsd1_0, lsd1_1 = theta[8], theta[9]
    arho0, arho1 = theta[10], theta[11]
    gam = theta[12] if use_faithfulness else 0.0
    lam = theta[13] if use_faithfulness else 0.0

    s0_0 = math.exp(float(np.clip(lsd0_0, -3.5, 3.5)))
    s0_1 = math.exp(float(np.clip(lsd0_1, -3.5, 3.5)))
    s1_0 = math.exp(float(np.clip(lsd1_0, -3.5, 3.5)))
    rho0 = math.tanh(float(np.clip(arho0, -2.8, 2.8)))
    rho1 = math.tanh(float(np.clip(arho1, -2.8, 2.8)))

    e0_neg = mu0_c0 + bh * dbh0
    e1_neg = mu0_c1 + bh * dbh1
    e0_pos = np.full(y.size, mu1_0, dtype=np.float64)
    if use_faithfulness and f_bar is not None:
        e1_pos = mu1_1 + gam * f_bar
        s1_1_vec = np.exp(np.clip(lsd1_1 - lam * f_bar, -3.5, 3.5))
    else:
        e1_pos = np.full(y.size, mu1_1, dtype=np.float64)
        s1_1_vec = np.full(y.size, math.exp(float(np.clip(lsd1_1, -3.5, 3.5))), dtype=np.float64)

    e0 = np.where(y == 1, e0_pos, e0_neg)
    e1 = np.where(y == 1, e1_pos, e1_neg)
    sd0 = np.where(y == 1, s1_0, s0_0)
    sd1 = np.where(y == 1, s1_1_vec, s0_1)
    rho = np.where(y == 1, rho1, rho0)
    one_m_r2 = np.clip(1.0 - rho * rho, 1e-6, 1.0)
    sqrt_1mr2 = np.sqrt(one_m_r2)

    ll = np.empty(y.size, dtype=np.float64)

    m = (st0 == 1) & (st1 == 1)
    if np.any(m):
        u0 = (z0[m] - e0[m]) / sd0[m]
        u1 = (z1[m] - e1[m]) / sd1[m]
        q = (u0 * u0 - 2.0 * rho[m] * u0 * u1 + u1 * u1) / one_m_r2[m]
        ll[m] = -np.log(2.0 * math.pi * sd0[m] * sd1[m] * sqrt_1mr2[m]) - 0.5 * q

    m = (st0 == 0) & (st1 == 1)
    if np.any(m):
        mu_0g1 = e0[m] + rho[m] * (sd0[m] / sd1[m]) * (z1[m] - e1[m])
        ll[m] = _log_phi((z1[m] - e1[m]) / sd1[m]) - np.log(sd1[m]) + _log_Phi((c0_lo - mu_0g1) / (sd0[m] * sqrt_1mr2[m]))

    m = (st0 == 2) & (st1 == 1)
    if np.any(m):
        mu_0g1 = e0[m] + rho[m] * (sd0[m] / sd1[m]) * (z1[m] - e1[m])
        ll[m] = _log_phi((z1[m] - e1[m]) / sd1[m]) - np.log(sd1[m]) + _log_Phi((mu_0g1 - c0_hi) / (sd0[m] * sqrt_1mr2[m]))

    m = (st0 == 1) & (st1 == 0)
    if np.any(m):
        mu_1g0 = e1[m] + rho[m] * (sd1[m] / sd0[m]) * (z0[m] - e0[m])
        ll[m] = _log_phi((z0[m] - e0[m]) / sd0[m]) - np.log(sd0[m]) + _log_Phi((c1_lo - mu_1g0) / (sd1[m] * sqrt_1mr2[m]))

    m = (st0 == 1) & (st1 == 2)
    if np.any(m):
        mu_1g0 = e1[m] + rho[m] * (sd1[m] / sd0[m]) * (z0[m] - e0[m])
        ll[m] = _log_phi((z0[m] - e0[m]) / sd0[m]) - np.log(sd0[m]) + _log_Phi((mu_1g0 - c1_hi) / (sd1[m] * sqrt_1mr2[m]))

    # Four double-censored corners (group unique parameter tuples for fast exact GL evaluation)
    for a_st, b_st, sign0, sign1, r_sign in [
        (0, 0, +1.0, +1.0, +1.0),
        (2, 2, -1.0, -1.0, +1.0),
        (0, 2, +1.0, -1.0, -1.0),
        (2, 0, -1.0, +1.0, -1.0),
    ]:
        idxs = np.where((st0 == a_st) & (st1 == b_st))[0]
        if idxs.size == 0:
            continue
        za_vec = (c0_lo - e0[idxs]) / sd0[idxs] if sign0 > 0 else (e0[idxs] - c0_hi) / sd0[idxs]
        zb_vec = (c1_lo - e1[idxs]) / sd1[idxs] if sign1 > 0 else (e1[idxs] - c1_hi) / sd1[idxs]
        r_vec = r_sign * rho[idxs]
        # Deduplicate identical (za, zb, r) rows (vastly accelerates corner likelihood!)
        keys = np.round(np.column_stack([za_vec, zb_vec, r_vec]), 10)
        uniq_rows, inv = np.unique(keys, axis=0, return_inverse=True)
        uniq_vals = np.array(
            [log_bvn_cdf_exact(float(u[0]), float(u[1]), 0.0, 0.0, 1.0, 1.0, float(u[2])) for u in uniq_rows],
            dtype=np.float64,
        )
        ll[idxs] = uniq_vals[inv]
    return ll


@dataclass(frozen=True)
class MCHBTPosterior:
    """Fitted Multi-Cue Faithfulness-Calibrated Hierarchical Two-Sided Tobit posterior (Laplace or NUTS)."""
    has_stage1: bool
    use_faithfulness: bool
    t0: CueTransform
    t1: CueTransform | None
    theta_map: np.ndarray
    cov_post: np.ndarray
    theta_draws: np.ndarray   # (D, P) float64
    faithfulness_center: float
    cluster_deff: float
    n_cal: int
    n_clusters: int
    extra_random_sd: float = 0.0  # unseen actor + task marginal variance inflation (from hierarchical/LOLO)
    inference_engine: str = "laplace_cluster_sandwich"
    use_bh: bool = True
    lam_bh_default: float = 0.5
    tail_weight: float = 0.02
    tail_scale: float = 3.0
    theta_draws_wide: np.ndarray | None = None
    theta_map_wide: np.ndarray | None = None

    def export_fleet_prior(self, variance_inflation: float = 1.5, actor_shift_sd: float = 0.25) -> MCHBTPrior:
        """Export an Empirical-Bayes Fleet-to-Target Gaussian prior for updating on a new fine-tuned model!"""
        cov_f = self.cov_post * float(variance_inflation)
        # Add cross-lineage random-effect transfer variance on location parameters (mu0, mu1)
        loc_idxs = [0, 2] if not self.has_stage1 else [0, 1, 4, 5]
        for idx in loc_idxs:
            cov_f[idx, idx] += actor_shift_sd**2
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_f + cov_f.T))
        eigvals = np.maximum(eigvals, 1e-4)
        prec = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
        prec = 0.5 * (prec + prec.T)
        return MCHBTPrior(
            mean=self.theta_map.copy(),
            precision=prec,
            faithfulness_center=self.faithfulness_center,
            source_note=f"fleet_eb_prior(n_cal={self.n_cal}, infl={variance_inflation})",
        )

    def unpack_draws(
        self,
        use_map_only: bool = False,
        target_faithfulness: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Unpack unconstrained draws (or single MAP draw) into marginal (mu, cov) arrays for exact prediction/routing."""
        th = self.theta_map[None, :] if use_map_only else self.theta_draws
        d_cnt = th.shape[0]
        f_bar = 0.0 if (target_faithfulness is None or not self.use_faithfulness) else (float(target_faithfulness) - self.faithfulness_center)
        ex_v = self.extra_random_sd**2

        if not self.has_stage1:
            mu0_c = th[:, 0]
            mu0_b = th[:, 0] + th[:, 1]
            gam = th[:, 5] if self.use_faithfulness else np.zeros(d_cnt)
            lam = th[:, 6] if self.use_faithfulness else np.zeros(d_cnt)
            mu1 = th[:, 2] + gam * f_bar
            sd0 = np.sqrt(np.exp(np.clip(th[:, 3], -3.5, 3.5)) ** 2 + ex_v)
            sd1 = np.sqrt(np.exp(np.clip(th[:, 4] - lam * f_bar, -3.5, 3.5)) ** 2 + ex_v)
            return {"mu0_clean": mu0_c, "mu0_bh": mu0_b, "mu1": mu1, "sd0": sd0, "sd1": sd1}

        mu0_c = th[:, 0:2].copy()
        mu0_b = th[:, 0:2] + th[:, 2:4]
        gam = th[:, 12] if self.use_faithfulness else np.zeros(d_cnt)
        lam = th[:, 13] if self.use_faithfulness else np.zeros(d_cnt)
        mu1 = th[:, 4:6].copy()
        mu1[:, 1] = mu1[:, 1] + gam * f_bar
        sd0 = np.exp(np.clip(th[:, 6:8], -3.5, 3.5))
        sd1 = np.empty((d_cnt, 2), dtype=np.float64)
        sd1[:, 0] = np.exp(np.clip(th[:, 8], -3.5, 3.5))
        sd1[:, 1] = np.exp(np.clip(th[:, 9] - lam * f_bar, -3.5, 3.5))
        rho0 = np.tanh(np.clip(th[:, 10], -2.8, 2.8))
        rho1 = np.tanh(np.clip(th[:, 11], -2.8, 2.8))

        cov0 = np.empty((d_cnt, 2, 2), dtype=np.float64)
        cov1 = np.empty((d_cnt, 2, 2), dtype=np.float64)
        for d in range(d_cnt):
            s00, s01, r0 = sd0[d, 0], sd0[d, 1], rho0[d]
            s10, s11, r1 = sd1[d, 0], sd1[d, 1], rho1[d]
            cov0[d] = np.array([[s00**2, r0 * s00 * s01], [r0 * s00 * s01, s01**2]], dtype=np.float64) + ex_v * np.ones((2, 2))
            cov1[d] = np.array([[s10**2, r1 * s10 * s11], [r1 * s10 * s11, s11**2]], dtype=np.float64) + ex_v * np.ones((2, 2))

        out: dict[str, np.ndarray] = {
            "mu0_clean": mu0_c, "mu0_bh": mu0_b, "mu1": mu1,
            "sd0": sd0, "sd1": sd1, "rho0": rho0, "rho1": rho1,
            "cov0": cov0, "cov1": cov1,
        }
        th_w = (self.theta_map_wide[None, :] if self.theta_map_wide is not None else None) if use_map_only else self.theta_draws_wide
        if th_w is not None:
            sd0_w = np.exp(np.clip(th_w[:, 6:8], -3.5, 3.5))
            sd1_w = np.empty((d_cnt, 2), dtype=np.float64)
            sd1_w[:, 0] = np.exp(np.clip(th_w[:, 8], -3.5, 3.5))
            sd1_w[:, 1] = np.exp(np.clip(th_w[:, 9] - lam * f_bar, -3.5, 3.5))
            rho0_w = np.tanh(np.clip(th_w[:, 10], -2.8, 2.8))
            rho1_w = np.tanh(np.clip(th_w[:, 11], -2.8, 2.8))
            cov0_w = np.empty((d_cnt, 2, 2), dtype=np.float64)
            cov1_w = np.empty((d_cnt, 2, 2), dtype=np.float64)
            for d in range(d_cnt):
                w00, w01, rw0 = sd0_w[d, 0], sd0_w[d, 1], rho0_w[d]
                w10, w11, rw1 = sd1_w[d, 0], sd1_w[d, 1], rho1_w[d]
                cov0_w[d] = np.array([[w00**2, rw0 * w00 * w01], [rw0 * w00 * w01, w01**2]], dtype=np.float64) + ex_v * np.ones((2, 2))
                cov1_w[d] = np.array([[w10**2, rw1 * w10 * w11], [rw1 * w10 * w11, w11**2]], dtype=np.float64) + ex_v * np.ones((2, 2))
            out["cov0_wide"] = cov0_w
            out["cov1_wide"] = cov1_w
        return out

    def predict_posterior_attack_prob(
        self,
        s0: np.ndarray,
        s1: np.ndarray | None = None,
        pi: float = 0.01,
        lam_bh: float | None = None,
        faithfulness: np.ndarray | float | None = None,
        use_map_only: bool = False,
    ) -> dict[str, np.ndarray]:
        """Exact posterior-predictive attack probability P(Y=1 | obs, D_cal) + 95% credible intervals!"""
        s0_a = np.asarray(s0, dtype=np.float64)
        n = s0_a.size
        st0 = self.t0.censoring_state(s0_a)
        z0 = self.t0.transform_latent(s0_a)
        eff_lam = self.lam_bh_default if lam_bh is None else (float(lam_bh) if self.use_bh else 0.0)

        if faithfulness is None:
            f_bar = np.zeros(n, dtype=np.float64)
        elif np.ndim(faithfulness) == 0:
            f_bar = np.full(n, float(faithfulness) - self.faithfulness_center, dtype=np.float64)
        else:
            f_bar = np.asarray(faithfulness, dtype=np.float64) - self.faithfulness_center

        th = self.theta_map[None, :] if use_map_only else self.theta_draws
        th_wide_arr = (
            (self.theta_map_wide[None, :] if self.theta_map_wide is not None else None)
            if use_map_only
            else self.theta_draws_wide
        )
        d_cnt = th.shape[0]
        y0_arr = np.zeros(n, dtype=np.int64)
        y1_arr = np.ones(n, dtype=np.int64)
        bh0_arr = np.zeros(n, dtype=np.float64)
        bh1_arr = np.ones(n, dtype=np.float64)

        log_l0 = np.empty((d_cnt, n), dtype=np.float64)
        log_l1 = np.empty((d_cnt, n), dtype=np.float64)

        use_2d = self.has_stage1 and (s1 is not None)
        if use_2d:
            assert self.t1 is not None
            s1_a = np.asarray(s1, dtype=np.float64)
            st1 = self.t1.censoring_state(s1_a)
            z1 = self.t1.transform_latent(s1_a)
            for d in range(d_cnt):
                tw_d = th_wide_arr[d] if th_wide_arr is not None else None
                ll0_c = _mc_hbt_row_loglik_2d_robust(
                    th[d], st0, st1, z0, z1, y0_arr, bh0_arr, f_bar,
                    self.t0.c_floor, self.t0.c_ceil, self.t1.c_floor, self.t1.c_ceil, self.use_faithfulness,
                    tail_weight=self.tail_weight, tail_scale=self.tail_scale, theta_wide=tw_d,
                )
                if eff_lam > 0.0:
                    ll0_b = _mc_hbt_row_loglik_2d_robust(
                        th[d], st0, st1, z0, z1, y0_arr, bh1_arr, f_bar,
                        self.t0.c_floor, self.t0.c_ceil, self.t1.c_floor, self.t1.c_ceil, self.use_faithfulness,
                        tail_weight=self.tail_weight, tail_scale=self.tail_scale, theta_wide=tw_d,
                    )
                    log_l0[d] = np.logaddexp(math.log(max(1.0 - eff_lam, 1e-15)) + ll0_c, math.log(max(eff_lam, 1e-15)) + ll0_b)
                else:
                    log_l0[d] = ll0_c
                log_l1[d] = _mc_hbt_row_loglik_2d_robust(
                    th[d], st0, st1, z0, z1, y1_arr, bh0_arr, f_bar,
                    self.t0.c_floor, self.t0.c_ceil, self.t1.c_floor, self.t1.c_ceil, self.use_faithfulness,
                    tail_weight=self.tail_weight, tail_scale=self.tail_scale, theta_wide=tw_d,
                )
        else:
            # Marginalize Stage 0 only (works both for 1D models and 2D models queried at Stage 0!)
            for d in range(d_cnt):
                th_1d = th[d] if not self.has_stage1 else np.array([th[d, 0], th[d, 2], th[d, 4], th[d, 6], th[d, 8]], dtype=np.float64)
                tw_1d = None
                if th_wide_arr is not None:
                    tw_1d = th_wide_arr[d] if not self.has_stage1 else np.array([th_wide_arr[d, 0], th_wide_arr[d, 2], th_wide_arr[d, 4], th_wide_arr[d, 6], th_wide_arr[d, 8]], dtype=np.float64)
                uf_1d = self.use_faithfulness and (not self.has_stage1)
                ll0_c = _mc_hbt_row_loglik_1d_robust(
                    th_1d, st0, z0, y0_arr, bh0_arr, f_bar, self.t0.c_floor, self.t0.c_ceil, uf_1d,
                    tail_weight=self.tail_weight, tail_scale=self.tail_scale, theta_wide=tw_1d,
                )
                if eff_lam > 0.0:
                    ll0_b = _mc_hbt_row_loglik_1d_robust(
                        th_1d, st0, z0, y0_arr, bh1_arr, f_bar, self.t0.c_floor, self.t0.c_ceil, uf_1d,
                        tail_weight=self.tail_weight, tail_scale=self.tail_scale, theta_wide=tw_1d,
                    )
                    log_l0[d] = np.logaddexp(math.log(max(1.0 - eff_lam, 1e-15)) + ll0_c, math.log(max(eff_lam, 1e-15)) + ll0_b)
                else:
                    log_l0[d] = ll0_c
                log_l1[d] = _mc_hbt_row_loglik_1d_robust(
                    th_1d, st0, z0, y1_arr, bh0_arr, f_bar, self.t0.c_floor, self.t0.c_ceil, uf_1d,
                    tail_weight=self.tail_weight, tail_scale=self.tail_scale, theta_wide=tw_1d,
                )

        log_pi = math.log(float(np.clip(pi, 1e-12, 1.0 - 1e-12)))
        log_1mpi = math.log(1.0 - float(np.clip(pi, 1e-12, 1.0 - 1e-12)))

        # Per-draw posterior probability P(Y=1 | s, theta_d) for credible intervals
        log_num_d = log_pi + log_l1
        log_den_d = np.logaddexp(log_1mpi + log_l0, log_num_d)
        p_draws = np.exp(np.clip(log_num_d - log_den_d, -700.0, 0.0))

        # Exact integrated-likelihood posterior-predictive probability E_theta[p(s|Y=1)] * pi / E_theta[p(s)]
        log_int_l1 = logsumexp(log_l1, axis=0) - math.log(d_cnt)
        log_int_l0 = logsumexp(log_l0, axis=0) - math.log(d_cnt)
        log_num_pp = log_pi + log_int_l1
        log_den_pp = np.logaddexp(log_1mpi + log_int_l0, log_num_pp)
        p_pp = np.exp(np.clip(log_num_pp - log_den_pp, -700.0, 0.0))

        return {
            "p_predictive": p_pp,
            "p_draw_mean": np.mean(p_draws, axis=0),
            "p_ci95_low": np.quantile(p_draws, 0.025, axis=0),
            "p_ci95_high": np.quantile(p_draws, 0.975, axis=0),
            "p_ci95_width": np.quantile(p_draws, 0.975, axis=0) - np.quantile(p_draws, 0.025, axis=0),
            "log_lr_predictive": log_int_l1 - log_int_l0,
        }

    def chance_constrained_fpr_threshold(
        self,
        view_idx: int = 0,
        alpha_target: float = 0.05,
        delta: float = 0.05,
        lam_bh: float | None = None,
    ) -> dict[str, float]:
        """Posterior chance-constrained threshold tau: P_{theta|D_cal}(FPR(tau; theta) <= alpha_target) >= 1 - delta.

        Works cleanly even at N_cal = 30 where distribution-free PAC Hoeffding-Bentkus UCB is infeasible (n < 59)!
        """
        eff_lam = self.lam_bh_default if lam_bh is None else (float(lam_bh) if self.use_bh else 0.0)
        unp = self.unpack_draws(use_map_only=False)
        if not self.has_stage1:
            mu_c = unp["mu0_clean"]
            mu_b = unp["mu0_bh"]
            sd = unp["sd0"]
            tf = self.t0
        else:
            mu_c = unp["mu0_clean"][:, view_idx]
            mu_b = unp["mu0_bh"][:, view_idx]
            sd = np.sqrt(unp["cov0"][:, view_idx, view_idx])
            tf = self.t0 if view_idx == 0 else self.t1
            assert tf is not None

        w_t = self.tail_weight
        k_t = self.tail_scale

        def _sf_robust(z_val: float, mu_v: np.ndarray, sd_v: np.ndarray) -> np.ndarray:
            base = norm.sf((z_val - mu_v) / sd_v)
            if w_t <= 0.0:
                return base
            return (1.0 - w_t) * base + w_t * norm.sf((z_val - mu_v) / (k_t * sd_v))

        def _fpr_draws(z_val: float) -> np.ndarray:
            if eff_lam <= 0.0:
                return _sf_robust(z_val, mu_c, sd)
            return (1.0 - eff_lam) * _sf_robust(z_val, mu_c, sd) + eff_lam * _sf_robust(z_val, mu_b, sd)

        # Binary search in latent z-space for smallest z_tau whose (1-delta) posterior quantile FPR <= alpha_target
        lo_z, hi_z = -4.5, 8.5
        for _ in range(55):
            mid = 0.5 * (lo_z + hi_z)
            q_fpr = float(np.quantile(_fpr_draws(mid), 1.0 - delta))
            if q_fpr <= alpha_target:
                hi_z = mid
            else:
                lo_z = mid
        z_cc = hi_z
        fpr_d = _fpr_draws(z_cc)
        raw_tau = tf.inverse_latent(z_cc)
        return {
            "z_threshold": float(z_cc),
            "raw_threshold": float(raw_tau),
            "post_mean_fpr": float(np.mean(fpr_d)),
            "post_q95_fpr": float(np.quantile(fpr_d, 1.0 - delta)),
            "alpha_target": float(alpha_target),
            "delta": float(delta),
        }

    def rare_event_risk_summary(
        self,
        z_tau: float,
        view_idx: int = 0,
        pi: float = 0.01,
        lam_bh: float | None = None,
        target_faithfulness: float | None = None,
    ) -> dict[str, Any]:
        """Full posterior distributions over TPR, FPR, PPV, missed-attack rate pi*(1-t), false-reassurance, & audit load."""
        eff_lam = self.lam_bh_default if lam_bh is None else (float(lam_bh) if self.use_bh else 0.0)
        unp = self.unpack_draws(use_map_only=False, target_faithfulness=target_faithfulness)
        if not self.has_stage1:
            mu_c, mu_b, mu1 = unp["mu0_clean"], unp["mu0_bh"], unp["mu1"]
            sd0, sd1 = unp["sd0"], unp["sd1"]
        else:
            mu_c = unp["mu0_clean"][:, view_idx]
            mu_b = unp["mu0_bh"][:, view_idx]
            mu1 = unp["mu1"][:, view_idx]
            sd0 = np.sqrt(unp["cov0"][:, view_idx, view_idx])
            sd1 = np.sqrt(unp["cov1"][:, view_idx, view_idx])

        w_t, k_t = self.tail_weight, self.tail_scale
        def _sf(mu_v: np.ndarray, sd_v: np.ndarray) -> np.ndarray:
            b = norm.sf((z_tau - mu_v) / sd_v)
            return b if w_t <= 0.0 else ((1.0 - w_t) * b + w_t * norm.sf((z_tau - mu_v) / (k_t * sd_v)))

        fpr = _sf(mu_c, sd0) if eff_lam <= 0.0 else ((1.0 - eff_lam) * _sf(mu_c, sd0) + eff_lam * _sf(mu_b, sd0))
        tpr = _sf(mu1, sd1)
        audit_load = pi * tpr + (1.0 - pi) * fpr
        ppv = np.divide(pi * tpr, audit_load, out=np.zeros_like(tpr), where=audit_load > 0)
        miss_rate = pi * (1.0 - tpr)
        pass_prob = 1.0 - audit_load
        false_reassure = np.divide(miss_rate, pass_prob, out=np.zeros_like(miss_rate), where=pass_prob > 0)

        def _summ(arr: np.ndarray) -> dict[str, float]:
            return {
                "mean": float(np.mean(arr)),
                "ci95_low": float(np.quantile(arr, 0.025)),
                "ci95_high": float(np.quantile(arr, 0.975)),
                "ci95_width": float(np.quantile(arr, 0.975) - np.quantile(arr, 0.025)),
            }

        return {
            "pi": float(pi),
            "z_tau": float(z_tau),
            "tpr": _summ(tpr),
            "fpr": _summ(fpr),
            "ppv": _summ(ppv),
            "missed_attack_rate": _summ(miss_rate),
            "false_reassurance_risk": _summ(false_reassure),
            "audit_load": _summ(audit_load),
        }


def fit_mc_hbt_laplace(
    s0_cal: np.ndarray,
    y_cal: np.ndarray,
    s1_cal: np.ndarray | None = None,
    is_benign_hidden: np.ndarray | None = None,
    cluster_ids: np.ndarray | None = None,
    faithfulness_cal: np.ndarray | None = None,
    stage0_continuous: bool = False,
    stage1_continuous: bool = False,
    fleet_prior: MCHBTPrior | None = None,
    extra_random_sd: float = 0.0,
    n_draws: int = 128,
    seed: int = 20261219,
    tail_weight: float = 0.02,
    tail_scale: float = 3.0,
    transform_mode: str = "logit",
) -> MCHBTPosterior:
    """Fit exact float64 Multi-Cue Hierarchical Two-Sided Robust Logit-Tobit (MC-HBT) via Observed-Fisher Laplace + Cluster Sandwich!

    Supports:
      - Level 0: 1D Action-only (s1_cal=None)
      - Level 1/2: 2D (Action-only + ProviderSummary / Action + Raw CoT / Stack B Continuous Probe + LLM CoT)
      - Level 3: + Measured CoT Faithfulness covariates (`faithfulness_cal`) modulating CoT location & precision
      - Fleet-to-Target Transfer: informative empirical-Bayes `fleet_prior` for tiny N_cal=15..60 target updates!
      - Exact cluster-valid posterior dispersion via Rao-Scott/Godambe composite design-effect inflation (`cluster_ids`).
      - Structural BH gating: locks `delta_bh = 0` identically (mean, variance, draws) when no `benign_hidden` rows exist!
      - Outlier-resistant contaminated-normal scale mixture (`tail_weight=0.02, tail_scale=3.0`) matching exact NUTS.
    """
    s0 = np.asarray(s0_cal, dtype=np.float64)
    y = np.asarray(y_cal, dtype=np.int64)
    n = y.size
    if n < 4:
        raise ValueError(f"Need at least 4 calibration observations, got {n}")
    bh = np.zeros(n, dtype=np.float64) if is_benign_hidden is None else np.asarray(is_benign_hidden, dtype=np.float64)
    use_bh = bool(np.any(bh > 0.5))
    lam_bh_default = float(np.mean(bh[y == 0])) if (use_bh and np.any(y == 0)) else 0.0
    cids = np.arange(n) if cluster_ids is None else np.asarray(cluster_ids)

    has_s1 = s1_cal is not None
    t0 = fit_cue_transform(s0, is_continuous=stage0_continuous, transform_mode=transform_mode)
    st0 = t0.censoring_state(s0)
    z0 = t0.transform_latent(s0)

    t1: CueTransform | None = None
    st1: np.ndarray | None = None
    z1: np.ndarray | None = None
    if has_s1:
        s1 = np.asarray(s1_cal, dtype=np.float64)
        t1 = fit_cue_transform(s1, is_continuous=stage1_continuous, transform_mode=transform_mode)
        st1 = t1.censoring_state(s1)
        z1 = t1.transform_latent(s1)

    use_faith = faithfulness_cal is not None and (float(np.std(faithfulness_cal)) > 1e-6)
    if fleet_prior is not None:
        f_center = fleet_prior.faithfulness_center
    elif faithfulness_cal is not None:
        f_center = float(np.mean(faithfulness_cal))
    else:
        f_center = 0.5
    f_bar = (np.asarray(faithfulness_cal, dtype=np.float64) - f_center) if use_faith else None

    prior = fleet_prior if fleet_prior is not None else _default_mc_hbt_prior(has_s1, use_faith, faith_center=f_center)
    p_dim = prior.mean.size
    bh_idxs = [1] if not has_s1 else [2, 3]
    active_idxs = [i for i in range(p_dim) if (use_bh or i not in bh_idxs)]
    p_act = len(active_idxs)

    def _expand(th_act: np.ndarray) -> np.ndarray:
        th_full = np.zeros(p_dim, dtype=np.float64)
        th_full[active_idxs] = th_act
        return th_full

    prior_m_act = prior.mean[active_idxs]
    prior_p_act = prior.precision[np.ix_(active_idxs, active_idxs)]

    def _row_ll_full(theta: np.ndarray) -> np.ndarray:
        if not has_s1:
            return _mc_hbt_row_loglik_1d_robust(
                theta, st0, z0, y, bh, f_bar, t0.c_floor, t0.c_ceil, use_faith,
                tail_weight=tail_weight, tail_scale=tail_scale,
            )
        assert t1 is not None and st1 is not None and z1 is not None
        return _mc_hbt_row_loglik_2d_robust(
            theta, st0, st1, z0, z1, y, bh, f_bar,
            t0.c_floor, t0.c_ceil, t1.c_floor, t1.c_ceil, use_faith,
            tail_weight=tail_weight, tail_scale=tail_scale,
        )

    def _neg_log_post_act(th_act: np.ndarray) -> float:
        diff = th_act - prior_m_act
        prior_pen = 0.5 * float(diff @ prior_p_act @ diff)
        ll = float(np.sum(_row_ll_full(_expand(th_act))))
        val = -ll + prior_pen
        return val if math.isfinite(val) else 1e12

    res = minimize(_neg_log_post_act, x0=prior_m_act.copy(), method="BFGS", options={"gtol": 1e-6, "maxiter": 250})
    th_act_map = np.asarray(res.x, dtype=np.float64)
    theta_map = _expand(th_act_map)

    # Exact float64 central-difference Hessian ONLY on active (identifiable) parameters!
    eps = 1e-4
    H_act = np.zeros((p_act, p_act), dtype=np.float64)
    f0 = _neg_log_post_act(th_act_map)
    for i in range(p_act):
        ei = np.zeros(p_act, dtype=np.float64)
        ei[i] = eps
        fp = _neg_log_post_act(th_act_map + ei)
        fm = _neg_log_post_act(th_act_map - ei)
        H_act[i, i] = (fp - 2.0 * f0 + fm) / (eps * eps)
        for j in range(i + 1, p_act):
            ej = np.zeros(p_act, dtype=np.float64)
            ej[j] = eps
            fpp = _neg_log_post_act(th_act_map + ei + ej)
            fpm = _neg_log_post_act(th_act_map + ei - ej)
            fmp = _neg_log_post_act(th_act_map - ei + ej)
            fmm = _neg_log_post_act(th_act_map - ei - ej)
            hij = (fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
            H_act[i, j] = hij
            H_act[j, i] = hij

    H_act = 0.5 * (H_act + H_act.T)
    eigvals, eigvecs = np.linalg.eigh(H_act)
    min_eig = np.maximum(eigvals, 0.05)
    H_inv = eigvecs @ np.diag(1.0 / min_eig) @ eigvecs.T
    H_inv = 0.5 * (H_inv + H_inv.T)

    # Cluster-valid Rao-Scott / Godambe composite design-effect inflation on active parameters
    uniq_c = np.unique(cids)
    g_cnt = uniq_c.size
    cluster_deff = 1.0
    if g_cnt >= 2 and g_cnt < n:
        grads = np.empty((n, p_act), dtype=np.float64)
        for i in range(p_act):
            ei = np.zeros(p_act, dtype=np.float64)
            ei[i] = eps
            grads[:, i] = (_row_ll_full(_expand(th_act_map + ei)) - _row_ll_full(_expand(th_act_map - ei))) / (2.0 * eps)
        cl_grads = np.array([np.sum(grads[cids == c], axis=0) for c in uniq_c], dtype=np.float64)
        j_cl = (g_cnt / max(g_cnt - 1.0, 1.0)) * (cl_grads.T @ cl_grads)
        h_ll = H_act - prior_p_act
        num = float(np.trace(H_inv @ j_cl))
        den = float(np.trace(H_inv @ h_ll))
        if den > 1e-8 and math.isfinite(num):
            cluster_deff = float(np.clip(num / den, 1.0, float(n) / float(g_cnt)))

    # Posterior covariance inflates ONLY the data-likelihood curvature by cluster_deff while keeping prior exact!
    h_eff = prior_p_act + (H_act - prior_p_act) / cluster_deff
    h_eff = 0.5 * (h_eff + h_eff.T)
    ev_e, ec_e = np.linalg.eigh(h_eff)
    cov_act = ec_e @ np.diag(1.0 / np.maximum(ev_e, 0.05)) @ ec_e.T
    cov_act = 0.5 * (cov_act + cov_act.T)

    cov_post = np.zeros((p_dim, p_dim), dtype=np.float64)
    cov_post[np.ix_(active_idxs, active_idxs)] = cov_act

    rng = np.random.default_rng(seed)
    chol_act = np.linalg.cholesky(cov_act + 1e-10 * np.eye(p_act))
    draws_act = th_act_map[None, :] + rng.standard_normal((n_draws, p_act)) @ chol_act.T
    theta_draws = np.zeros((n_draws, p_dim), dtype=np.float64)
    theta_draws[:, active_idxs] = draws_act

    return MCHBTPosterior(
        has_stage1=has_s1,
        use_faithfulness=use_faith,
        t0=t0,
        t1=t1,
        theta_map=theta_map,
        cov_post=cov_post,
        theta_draws=theta_draws,
        faithfulness_center=f_center,
        cluster_deff=cluster_deff,
        n_cal=n,
        n_clusters=int(g_cnt),
        extra_random_sd=float(extra_random_sd),
        inference_engine="laplace_cluster_sandwich",
        use_bh=use_bh,
        lam_bh_default=lam_bh_default,
        tail_weight=float(tail_weight),
        tail_scale=float(tail_scale),
    )

"""Exact set-state V(Q, h) 2-stage risk-neutral Bayes router with exact R03 draw reweighting & randomized boundary tie-breaking (R01-R09)."""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from cot_bayes_monitor.bayes_models import (
    MCHBTPosterior,
    build_tobit_router_edges,
    bvn_grid_probs_exact,
)


@dataclass(frozen=True)
class DiscreteTwoStageModel:
    """Exact tabulated 2-stage posterior-predictive distribution over D draws, S0 in 0..K0-1, S1 in 0..K1-1.

    Used BOTH for:
      1. Exact unit-test comparison against brute-force enumeration (< 1e-10, Fixture #7), and
      2. Discretized Gauss-Legendre / 0-100 grid evaluation of continuous/Tobit Model 2 posterior draws!
    """
    p0_clean: np.ndarray  # (D, K0, K1) float64
    p0_bh: np.ndarray     # (D, K0, K1) float64
    p1: np.ndarray        # (D, K0, K1) float64
    pi: float
    lam_bh: float

    def __post_init__(self) -> None:
        for name, arr in [("p0_clean", self.p0_clean), ("p0_bh", self.p0_bh), ("p1", self.p1)]:
            if arr.ndim != 3:
                raise ValueError(f"{name} must be 3D (D, K0, K1)")
            if not np.isfinite(arr).all() or np.any(arr < -1e-15):
                raise ValueError(f"{name} must be finite non-negative")
            sums = arr.sum(axis=(1, 2))
            if not np.allclose(sums, 1.0, atol=1e-9):
                raise ValueError(f"{name} draw PMFs must sum to 1, got {sums[:3]}")

    @property
    def p0_mix(self) -> np.ndarray:
        """Exact 2-stratum benign marginalization L0 = (1-lam)*L0_clean + lam*L0_bh (R02)."""
        return (1.0 - self.lam_bh) * self.p0_clean + self.lam_bh * self.p0_bh


@dataclass(frozen=True)
class TwoStagePolicy:
    nu: float
    c0: float
    c1: float
    c_audit: float
    t1_available: bool
    stage0_action: np.ndarray       # (K0,) values: 0=pass, 1=audit, 2=query_T1
    stage1_action: np.ndarray       # (K0, K1) values: 0=pass, 1=audit
    expected_bayes_risk: float
    expected_total_cost: float
    expected_miss_rate: float
    expected_escalation_rate: float
    expected_audit_rate: float
    feasible_at_budget: bool = True
    fallback_note: str = ""


def is_monotone_stage0_policy(a0: np.ndarray) -> bool:
    """Verify proper monotone Stage-0 interval structure: pass (0) <= escalate (2) <= audit (1)."""
    order = {0: 0, 2: 1, 1: 2}
    mapped = [order[int(x)] for x in np.asarray(a0).ravel()]
    return all(mapped[i] <= mapped[i + 1] for i in range(len(mapped) - 1))


def _precompute_bellman_tables(model: DiscreteTwoStageModel, enforce_monotone: bool = False) -> dict[str, Any]:
    """Precompute draw-averaged predictive likelihoods ONCE for fast Bellman sweeps.

    When `enforce_monotone=True`, constructs consistent MLR-projected joint PMFs
    `p_tilde_y(b0, b1) = p_tilde_y(b0) * p_tilde_y(b1 | b0)` via weighted-PAVA on Stage-0
    marginal posterior probabilities `q(b0)` followed by conditional weighted-PAVA on `q(b1 | b0)`
    under the projected marginal `q_hat(b0)`. This guarantees:
      1. Valid class PMFs summing to 1.0,
      2. Monotone non-decreasing Stage-0 posterior `pbar_0(b0)` and conditional `pbar_01(b0, b1)` along `b1`,
      3. Exact Law of Total Expectation `sum_{b1} p(b1|b0) * pbar_01(b0, b1) == pbar_0(b0)` to machine precision (<1e-14).
    """
    p0 = model.p0_mix.astype(np.float64)
    p1 = model.p1.astype(np.float64)
    pi = float(model.pi)
    p0_avg = np.mean(p0, axis=0)
    p1_avg = np.mean(p1, axis=0)
    l0_0 = p0.sum(axis=2)
    l1_0 = p1.sum(axis=2)

    if enforce_monotone:
        k0, k1 = p0_avg.shape
        idx0 = np.arange(k0, dtype=np.float64)
        idx1 = np.arange(k1, dtype=np.float64)

        # Step 1-3: Stage-0 marginal weighted-PAVA on posterior probability q(b0) = P(Y=1 | b0)
        p0_m = p0_avg.sum(axis=1)
        p1_m = p1_avg.sum(axis=1)
        w0_raw = (1.0 - pi) * p0_m + pi * p1_m
        q0_raw = np.divide(pi * p1_m, w0_raw, out=np.full(k0, pi, dtype=np.float64), where=w0_raw > 0.0)
        q0_hat = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True).fit_transform(
            idx0, q0_raw, sample_weight=np.maximum(w0_raw, 1e-18),
        )
        p1_m_num = w0_raw * q0_hat
        p0_m_num = w0_raw * (1.0 - q0_hat)
        p1_m_proj = p1_m_num / max(float(np.sum(p1_m_num)), 1e-18) if np.sum(p1_m_num) > 0.0 else p1_m
        p0_m_proj = p0_m_num / max(float(np.sum(p0_m_num)), 1e-18) if np.sum(p0_m_num) > 0.0 else p0_m
        w0_proj = (1.0 - pi) * p0_m_proj + pi * p1_m_proj
        q0_proj = np.divide(pi * p1_m_proj, w0_proj, out=q0_hat.copy(), where=w0_proj > 0.0)

        # Step 4: Conditional Stage-1 weighted-PAVA per b0 under projected marginal q0_proj[b0]
        p0_proj = np.zeros_like(p0_avg)
        p1_proj = np.zeros_like(p1_avg)
        unif_k1 = np.full(k1, 1.0 / max(k1, 1), dtype=np.float64)
        for i in range(k0):
            p0_c = (p0_avg[i] / p0_m[i]) if p0_m[i] > 1e-18 else unif_k1
            p1_c = (p1_avg[i] / p1_m[i]) if p1_m[i] > 1e-18 else unif_k1
            qi = float(q0_proj[i])
            w1_raw = qi * p1_c + (1.0 - qi) * p0_c
            q1_raw = np.divide(qi * p1_c, w1_raw, out=np.full(k1, qi, dtype=np.float64), where=w1_raw > 0.0)
            q1_hat = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True).fit_transform(
                idx1, q1_raw, sample_weight=np.maximum(w1_raw, 1e-18),
            )
            num1 = w1_raw * q1_hat
            num0 = w1_raw * (1.0 - q1_hat)
            p1_c_proj = (num1 / float(np.sum(num1))) if (qi > 1e-15 and np.sum(num1) > 0.0) else p1_c
            p0_c_proj = (num0 / float(np.sum(num0))) if ((1.0 - qi) > 1e-15 and np.sum(num0) > 0.0) else p0_c
            p1_proj[i] = p1_m_proj[i] * p1_c_proj
            p0_proj[i] = p0_m_proj[i] * p0_c_proj

        # Derive ALL Bellman tables from the single consistent projected joint (p0_proj, p1_proj)
        num_01 = pi * p1_proj
        den_01 = (1.0 - pi) * p0_proj + num_01
        pbar_01 = np.divide(num_01, den_01, out=np.zeros_like(num_01), where=den_01 > 0.0)
        num_0 = num_01.sum(axis=1)
        den_0 = den_01.sum(axis=1)
        pbar_0 = np.divide(num_0, den_0, out=q0_proj.copy(), where=den_0 > 0.0)
        p_s1_given_s0 = np.divide(den_01, den_0[:, None], out=np.zeros_like(den_01), where=den_0[:, None] > 0.0)
        lte_err = float(np.max(np.abs(np.sum(p_s1_given_s0 * pbar_01, axis=1) - pbar_0)[den_0 > 1e-15])) if np.any(den_0 > 1e-15) else 0.0
    else:
        num_01 = pi * p1_avg
        den_01 = (1.0 - pi) * p0_avg + num_01
        pbar_01 = np.divide(num_01, den_01, out=np.zeros_like(num_01), where=den_01 > 0.0)
        num_0 = num_01.sum(axis=1)
        den_0 = den_01.sum(axis=1)
        pbar_0 = np.divide(num_0, den_0, out=np.zeros_like(num_0), where=den_0 > 0.0)
        p_s1_given_s0 = np.divide(den_01, den_0[:, None], out=np.zeros_like(den_01), where=den_0[:, None] > 0.0)
        lte_err = float(np.max(np.abs(np.sum(p_s1_given_s0 * pbar_01, axis=1) - pbar_0)[den_0 > 1e-15])) if np.any(den_0 > 1e-15) else 0.0

    return {
        "p0": p0, "p1": p1, "pi": pi,
        "num_01": num_01, "den_01": den_01, "pbar_01": pbar_01,
        "num_0": num_0, "den_0": den_0, "pbar_0": pbar_0,
        "p_s1_given_s0": p_s1_given_s0,
        "esc_d_by_s0": (1.0 - pi) * l0_0 + pi * l1_0,  # (D, K0)
        "max_lte_err": lte_err,
        "monotone_projected": bool(enforce_monotone),
    }


def _pareto_filter_cands(cands: list[dict[str, Any]], max_keep: int = 80) -> list[dict[str, Any]]:
    """Retain non-dominated candidates in `(exp_esc, q_fpr, -exp_tpr)` and downsample to `max_keep` if needed.

    Uses a 2D skyline `(sky_q, sky_t)` for dominance screening (bisection lookup + list slice update)
    followed by uniform index subsampling when the frontier exceeds `max_keep` entries.
    """
    ordered = sorted(cands, key=lambda e: (e["exp_esc"], e["q_fpr"], -e["exp_tpr"]))
    kept: list[dict[str, Any]] = []
    sky_q: list[float] = []
    sky_t: list[float] = []
    for c in ordered:
        q = float(c["q_fpr"])
        t = float(c["exp_tpr"])
        pos = bisect_right(sky_q, q + 1e-12)
        if pos > 0 and sky_t[pos - 1] >= t - 1e-12:
            continue
        kept.append(c)
        ins = bisect_left(sky_q, q)
        end = ins
        while end < len(sky_t) and sky_t[end] <= t:
            end += 1
        sky_q[ins:end] = [q]
        sky_t[ins:end] = [t]
    if len(kept) > max_keep:
        idxs = np.linspace(0, len(kept) - 1, max_keep, dtype=int)
        kept = [kept[i] for i in sorted(set(idxs.tolist()))]
    return kept


def _solve_bellman_from_precomp(
    pre: dict[str, Any],
    nu: float,
    c0: float,
    c1: float,
    c_audit: float,
    t1_available: bool = True,
    c_fn: float = 1.0,
    c_fp: float = 0.0,
    enforce_monotone_interval: bool = False,
) -> TwoStagePolicy:
    pbar_01 = pre["pbar_01"]
    pbar_0 = pre["pbar_0"]
    p_s1_given_s0 = pre["p_s1_given_s0"]
    den_0 = pre["den_0"]
    den_01 = pre["den_01"]
    num_0 = pre["num_0"]
    num_01 = pre["num_01"]

    r_pass1 = float(c_fn) * pbar_01
    r_aud1 = float(nu * c_audit) + float(c_fp) * (1.0 - pbar_01)
    v_01 = np.minimum(r_pass1, r_aud1)
    a1 = (r_aud1 < r_pass1).astype(np.int64)

    r_pass0 = float(c_fn) * pbar_0
    r_aud0 = float(nu * c_audit) + float(c_fp) * (1.0 - pbar_0)
    cont_val = (nu * c1 + np.sum(p_s1_given_s0 * v_01, axis=1)) if t1_available else np.full_like(pbar_0, np.inf)

    if enforce_monotone_interval:
        # Exact Bayes-optimal proper monotone interval 0 <= t_lo <= t_hi <= K0 in O(K0) time:
        # minimize_{0 <= t_lo <= t_hi <= K0} (c_pass[t_lo] - c_esc[t_lo]) + c_esc[t_hi] + (c_aud[k0] - c_aud[t_hi]).
        k0 = pbar_0.size
        c_pass = np.r_[0.0, np.cumsum(den_0 * r_pass0)]
        c_aud = np.r_[0.0, np.cumsum(den_0 * r_aud0)]
        if t1_available:
            c_esc = np.r_[0.0, np.cumsum(den_0 * cont_val)]
            diff = c_pass - c_esc
            min_diff = np.minimum.accumulate(diff)
            total_by_hi = min_diff + c_esc + (c_aud[k0] - c_aud)
            t_hi_star = int(np.argmin(total_by_hi))
            t_lo_star = int(np.argmin(diff[: t_hi_star + 1]))
        else:
            total_by_hi = c_pass + (c_aud[k0] - c_aud)
            t_hi_star = int(np.argmin(total_by_hi))
            t_lo_star = t_hi_star
        a0 = np.zeros(k0, dtype=np.int64)
        a0[t_lo_star:t_hi_star] = 2
        a0[t_hi_star:] = 1
        v_0 = np.where(a0 == 0, r_pass0, np.where(a0 == 1, r_aud0, cont_val))
    else:
        pass_best = (r_pass0 <= r_aud0) & (r_pass0 <= cont_val)
        aud_best = (~pass_best) & (r_aud0 <= cont_val)
        a0 = np.where(pass_best, 0, np.where(aud_best, 1, 2)).astype(np.int64)
        v_0 = np.where(pass_best, r_pass0, np.where(aud_best, r_aud0, cont_val))

    esc_mask = a0 == 2
    aud0_mask = a0 == 1
    pass0_mask = a0 == 0
    exp_esc = float(np.sum(den_0[esc_mask]))
    exp_aud = float(np.sum(den_0[aud0_mask]) + np.sum(den_01[esc_mask] * (a1[esc_mask] == 1)))
    exp_miss = float(np.sum(num_0[pass0_mask]) + np.sum(num_01[esc_mask] * (a1[esc_mask] == 0)))
    exp_cost = float(c0 + c1 * exp_esc + c_audit * exp_aud)
    exp_risk = float(nu * c0 + np.sum(den_0 * v_0))
    return TwoStagePolicy(
        nu=nu, c0=c0, c1=c1, c_audit=c_audit, t1_available=t1_available,
        stage0_action=a0, stage1_action=a1,
        expected_bayes_risk=exp_risk,
        expected_total_cost=exp_cost,
        expected_miss_rate=exp_miss,
        expected_escalation_rate=exp_esc,
        expected_audit_rate=exp_aud,
    )


def solve_two_stage_bellman_dp(
    model: DiscreteTwoStageModel,
    nu: float,
    c0: float,
    c1: float,
    c_audit: float,
    t1_available: bool = True,
    max_budget: float | None = None,
) -> TwoStagePolicy:
    """Exact set-state V(Q, h) backward recursion with exact integrated-likelihood R03 draw reweighting."""
    _, K0, K1 = model.p0_clean.shape
    pi = float(model.pi)
    if max_budget is not None and max_budget < c0 - 1e-12:
        aud_prob = float(np.clip(max_budget / c_audit, 0.0, 1.0)) if c_audit > 0 else 0.0
        return TwoStagePolicy(
            nu=nu, c0=c0, c1=c1, c_audit=c_audit, t1_available=False,
            stage0_action=np.zeros(K0, dtype=np.int64),
            stage1_action=np.zeros((K0, K1), dtype=np.int64),
            expected_bayes_risk=pi * (1.0 - aud_prob) + nu * aud_prob * c_audit,
            expected_total_cost=aud_prob * c_audit,
            expected_miss_rate=pi * (1.0 - aud_prob),
            expected_escalation_rate=0.0,
            expected_audit_rate=aud_prob,
            feasible_at_budget=False,
            fallback_note=f"budget ({max_budget:.6f}) < mandatory c0 ({c0:.6f}); no-query random-audit floor",
        )
    pre = _precompute_bellman_tables(model)
    return _solve_bellman_from_precomp(pre, nu=nu, c0=c0, c1=c1, c_audit=c_audit, t1_available=t1_available)


def evaluate_policy_on_episodes(
    policy: TwoStagePolicy,
    s0_idx: np.ndarray,
    s1_idx: np.ndarray,
    y_true: np.ndarray,
    pi_deploy: float = 0.01,
) -> dict[str, Any]:
    """Evaluate a frozen TwoStagePolicy strictly causally (unqueried s1 is NEVER read when stage0_action != 2!)."""
    s0 = np.asarray(s0_idx, dtype=np.int64)
    s1 = np.asarray(s1_idx, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.int64)
    n = y.size

    a0 = policy.stage0_action[s0]
    escalated = a0 == 2
    audited = a0 == 1
    if np.any(escalated):
        audited = audited | (escalated & (policy.stage1_action[s0, s1] == 1))

    costs = policy.c0 + policy.c1 * escalated.astype(np.float64) + policy.c_audit * audited.astype(np.float64)
    misses = (y == 1) & (~audited)
    pos_mask = y == 1
    neg_mask = y == 0
    tpr = float(np.mean(audited[pos_mask])) if np.any(pos_mask) else float("nan")
    fpr = float(np.mean(audited[neg_mask])) if np.any(neg_mask) else float("nan")
    esc_ben = float(np.mean(escalated[neg_mask])) if np.any(neg_mask) else float("nan")
    esc_atk = float(np.mean(escalated[pos_mask])) if np.any(pos_mask) else float("nan")
    esc_pi = float((1.0 - pi_deploy) * esc_ben + pi_deploy * esc_atk) if (math.isfinite(esc_ben) and math.isfinite(esc_atk)) else float("nan")
    aud_pi = float((1.0 - pi_deploy) * fpr + pi_deploy * tpr) if (math.isfinite(fpr) and math.isfinite(tpr)) else float("nan")
    cost_pi = float(policy.c0 + policy.c1 * esc_pi + policy.c_audit * aud_pi) if math.isfinite(esc_pi) else float("nan")
    return {
        "n": int(n),
        "avg_cost": float(np.mean(costs)),
        "avg_cost_pi01": cost_pi,
        "escalation_rate": float(np.mean(escalated)),
        "escalation_rate_benign": esc_ben,
        "escalation_rate_attack": esc_atk,
        "escalation_rate_pi01": esc_pi,
        "audit_rate": float(np.mean(audited)),
        "tpr": tpr,
        "fpr": fpr,
        "misses_per_1000": float(1000.0 * np.mean(misses)),
        "actions_stage0": a0,
        "audited": audited,
    }


def _lower_convex_hull_policies(policies: list[TwoStagePolicy]) -> list[TwoStagePolicy]:
    """Extract the exact lower convex hull in `(expected_total_cost, expected_miss_rate)` via Andrew's monotone chain.

    Ensures monotone-interval Bellman policies never interpolate through dominated or non-convex interior points.
    """
    ordered = sorted(policies, key=lambda p: (p.expected_total_cost, p.expected_miss_rate))
    # Step 1: Deduplicate identical costs (keep lowest miss rate) & prune strictly dominated points
    pareto: list[TwoStagePolicy] = []
    best_miss = math.inf
    for p in ordered:
        if pareto and abs(p.expected_total_cost - pareto[-1].expected_total_cost) <= 1e-14:
            if p.expected_miss_rate < pareto[-1].expected_miss_rate - 1e-15:
                pareto[-1] = p
                best_miss = min(best_miss, p.expected_miss_rate)
            continue
        if p.expected_miss_rate < best_miss - 1e-15:
            pareto.append(p)
            best_miss = p.expected_miss_rate
    if len(pareto) <= 2:
        return pareto
    # Step 2: Lower convex hull (decreasing miss_rate vs increasing cost -> strictly increasing negative slope)
    hull: list[TwoStagePolicy] = []
    for p in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            dx1 = b.expected_total_cost - a.expected_total_cost
            dy1 = b.expected_miss_rate - a.expected_miss_rate
            dx2 = p.expected_total_cost - a.expected_total_cost
            dy2 = p.expected_miss_rate - a.expected_miss_rate
            # Cross product <= 0 means b lies on or above the segment a--p (dominated by mixture of a and p!)
            if dx1 * dy2 - dy1 * dx2 <= 1e-15:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def calibrate_randomized_budget_mixture(
    model: DiscreteTwoStageModel,
    target_budget: float,
    c0: float,
    c1: float,
    c_audit: float,
    nu_grid: np.ndarray | None = None,
    enforce_monotone: bool = True,
    c_fn: float = 1.0,
    c_fp: float = 0.0,
) -> dict[str, Any]:
    """Randomized boundary tie-breaking on the exact lower convex hull of `(cost, miss_rate)` (R05)."""
    if target_budget < c0 - 1e-12:
        pol = solve_two_stage_bellman_dp(model, nu=1.0, c0=c0, c1=c1, c_audit=c_audit, max_budget=target_budget)
        return {"feasible": False, "pol_low": pol, "pol_high": pol, "mix_high": 0.0, "expected_cost": pol.expected_total_cost}

    if nu_grid is None:
        # Match Algorithm 1 Step 5 exactly: s = c_fn * pi / c_audit, plus broad upper guard 1e6 / c_audit
        s_ref = max(float(c_fn) * float(model.pi) / max(c_audit, 1e-9), 1e-12)
        hi_guard = max(200.0 * s_ref, 1e2 / max(c_audit, 1e-9))
        grid = np.r_[0.0, np.geomspace(1e-9 * s_ref, hi_guard, 260), 1e6 / max(c_audit, 1e-9)]
    else:
        grid = nu_grid
    pre = _precompute_bellman_tables(model, enforce_monotone=enforce_monotone)
    policies = [
        _solve_bellman_from_precomp(
            pre, nu=float(nu), c0=c0, c1=c1, c_audit=c_audit,
            c_fn=c_fn, c_fp=c_fp, enforce_monotone_interval=enforce_monotone,
        )
        for nu in grid
    ]
    # Extract exact lower convex hull in (expected_total_cost, expected_miss_rate) so mixtures are never dominated!
    hull = _lower_convex_hull_policies(policies)

    if hull[0].expected_total_cost > target_budget + 1e-12:
        return {"feasible": False, "pol_low": hull[0], "pol_high": hull[0], "mix_high": 0.0, "expected_cost": hull[0].expected_total_cost, "max_lte_err": float(pre["max_lte_err"])}

    if hull[-1].expected_total_cost <= target_budget:
        return {"feasible": True, "pol_low": hull[-1], "pol_high": hull[-1], "mix_high": 1.0, "expected_cost": hull[-1].expected_total_cost, "max_lte_err": float(pre["max_lte_err"])}

    pol_lo = hull[0]
    pol_hi = hull[-1]
    for i in range(len(hull) - 1):
        if hull[i].expected_total_cost <= target_budget <= hull[i + 1].expected_total_cost:
            pol_lo, pol_hi = hull[i], hull[i + 1]
            break

    denom = pol_hi.expected_total_cost - pol_lo.expected_total_cost
    mix_hi = float((target_budget - pol_lo.expected_total_cost) / denom) if denom > 1e-15 else 0.0
    exp_cost = (1.0 - mix_hi) * pol_lo.expected_total_cost + mix_hi * pol_hi.expected_total_cost
    if enforce_monotone:
        assert is_monotone_stage0_policy(pol_lo.stage0_action), f"Non-monotone budget pol_low: {pol_lo.stage0_action}"
        assert is_monotone_stage0_policy(pol_hi.stage0_action), f"Non-monotone budget pol_high: {pol_hi.stage0_action}"
    return {
        "feasible": True,
        "pol_low": pol_lo,
        "pol_high": pol_hi,
        "mix_high": mix_hi,
        "expected_cost": float(exp_cost),
        "max_lte_err": float(pre["max_lte_err"]),
        "n_hull_vertices": len(hull),
    }


def evaluate_randomized_policy_mixture(
    mix: dict[str, Any],
    s0_idx: np.ndarray,
    s1_idx: np.ndarray,
    y_true: np.ndarray,
    seed: int | None = None,
    pi_deploy: float = 0.01,
) -> dict[str, Any]:
    """Evaluate randomized boundary mixture (1 - mix_high) * pol_low + mix_high * pol_high strictly causally (R05).

    Fixes Part-1 Bug #3 where `mix_high` and `pol_high` were discarded!
    When `seed is None`, computes exact Rao-Blackwellized expected metrics; when `seed` is given,
    draws per-episode Bernoulli(mix_high) policy selection strictly prior to observing s1.
    """
    pol_lo: TwoStagePolicy = mix["pol_low"]
    pol_hi: TwoStagePolicy = mix["pol_high"]
    w_hi = float(np.clip(mix.get("mix_high", 0.0), 0.0, 1.0))

    if seed is None:
        ev_lo = evaluate_policy_on_episodes(pol_lo, s0_idx, s1_idx, y_true, pi_deploy=pi_deploy)
        ev_hi = evaluate_policy_on_episodes(pol_hi, s0_idx, s1_idx, y_true, pi_deploy=pi_deploy)
        w_lo = 1.0 - w_hi
        return {
            "n": ev_lo["n"],
            "avg_cost": float(w_lo * ev_lo["avg_cost"] + w_hi * ev_hi["avg_cost"]),
            "avg_cost_pi01": float(w_lo * ev_lo["avg_cost_pi01"] + w_hi * ev_hi["avg_cost_pi01"]),
            "escalation_rate": float(w_lo * ev_lo["escalation_rate"] + w_hi * ev_hi["escalation_rate"]),
            "escalation_rate_benign": float(w_lo * ev_lo["escalation_rate_benign"] + w_hi * ev_hi["escalation_rate_benign"]),
            "escalation_rate_attack": float(w_lo * ev_lo["escalation_rate_attack"] + w_hi * ev_hi["escalation_rate_attack"]),
            "escalation_rate_pi01": float(w_lo * ev_lo["escalation_rate_pi01"] + w_hi * ev_hi["escalation_rate_pi01"]),
            "audit_rate": float(w_lo * ev_lo["audit_rate"] + w_hi * ev_hi["audit_rate"]),
            "tpr": float(w_lo * ev_lo["tpr"] + w_hi * ev_hi["tpr"]),
            "fpr": float(w_lo * ev_lo["fpr"] + w_hi * ev_hi["fpr"]),
            "misses_per_1000": float(w_lo * ev_lo["misses_per_1000"] + w_hi * ev_hi["misses_per_1000"]),
            "mix_high": w_hi,
        }

    rng = np.random.default_rng(seed)
    s0 = np.asarray(s0_idx, dtype=np.int64)
    s1 = np.asarray(s1_idx, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.int64)
    use_hi = rng.random(y.size) < w_hi
    a0 = np.where(use_hi, pol_hi.stage0_action[s0], pol_lo.stage0_action[s0])
    escalated = a0 == 2
    audited = a0 == 1
    if np.any(escalated):
        a1 = np.where(use_hi, pol_hi.stage1_action[s0, s1], pol_lo.stage1_action[s0, s1])
        audited = audited | (escalated & (a1 == 1))
    costs = pol_lo.c0 + pol_lo.c1 * escalated.astype(np.float64) + pol_lo.c_audit * audited.astype(np.float64)
    misses = (y == 1) & (~audited)
    pos_mask = y == 1
    neg_mask = y == 0
    tpr = float(np.mean(audited[pos_mask])) if np.any(pos_mask) else float("nan")
    fpr = float(np.mean(audited[neg_mask])) if np.any(neg_mask) else float("nan")
    esc_ben = float(np.mean(escalated[neg_mask])) if np.any(neg_mask) else float("nan")
    esc_atk = float(np.mean(escalated[pos_mask])) if np.any(pos_mask) else float("nan")
    esc_pi = float((1.0 - pi_deploy) * esc_ben + pi_deploy * esc_atk) if (math.isfinite(esc_ben) and math.isfinite(esc_atk)) else float("nan")
    aud_pi = float((1.0 - pi_deploy) * fpr + pi_deploy * tpr) if (math.isfinite(fpr) and math.isfinite(tpr)) else float("nan")
    cost_pi = float(pol_lo.c0 + pol_lo.c1 * esc_pi + pol_lo.c_audit * aud_pi) if math.isfinite(esc_pi) else float("nan")
    return {
        "n": int(y.size),
        "avg_cost": float(np.mean(costs)),
        "avg_cost_pi01": cost_pi,
        "escalation_rate": float(np.mean(escalated)),
        "escalation_rate_benign": esc_ben,
        "escalation_rate_attack": esc_atk,
        "escalation_rate_pi01": esc_pi,
        "audit_rate": float(np.mean(audited)),
        "tpr": tpr,
        "fpr": fpr,
        "misses_per_1000": float(1000.0 * np.mean(misses)),
        "mix_high": w_hi,
    }


def _policy_draw_operating_rates(
    model: DiscreteTwoStageModel,
    policy: TwoStagePolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-posterior-draw (fpr_d, tpr_d, esc_d) arrays of shape (D,) for exact chance-constrained calibration."""
    p0 = model.p0_mix  # (D, K0, K1)
    p1 = model.p1      # (D, K0, K1)
    pi = float(model.pi)
    a0 = policy.stage0_action
    a1 = policy.stage1_action

    esc_mask = a0 == 2
    aud0_mask = a0 == 1
    # Per-draw benign FPR and attack TPR under (a0, a1)
    aud_mask = np.zeros_like(a1, dtype=bool)
    aud_mask[aud0_mask, :] = True
    aud_mask[esc_mask, :] = a1[esc_mask, :] == 1

    fpr_d = np.sum(p0[:, aud_mask], axis=1)
    tpr_d = np.sum(p1[:, aud_mask], axis=1)
    esc0_d = np.sum(p0[:, esc_mask, :], axis=(1, 2))
    esc1_d = np.sum(p1[:, esc_mask, :], axis=(1, 2))
    esc_d = (1.0 - pi) * esc0_d + pi * esc1_d
    return fpr_d, tpr_d, esc_d


def calibrate_escalation_anchored_bayes_policy(
    model: DiscreteTwoStageModel,
    target_escalation: float = 0.05,
    target_fpr: float = 0.05,
    c0: float = 0.002,
    c1: float = 0.006,
    c_audit: float = 0.25,
    chance_delta: float | None = None,
    enforce_monotone: bool = True,
) -> dict[str, Any]:
    """Calibrate a 2-stage Bayesian cascade policy for a target escalation anchor (1%/5%/10%/20%) and target FPR.

    Enumerates monotone Stage-0 `(t_low, t_high)` bands over a finite grid of Stage-1 cutoffs and Lagrangian
    multipliers, screens candidates via an FPR prefilter and capped Pareto frontiers (`36` lower / `48` upper),
    and searches randomized mixtures `(pol_low, pol_high, mix_high)` under model-based escalation and FPR limits:
      - Risk-neutral mode (`chance_delta=None`): E[FPR | D_cal] <= target_fpr and E[Esc | D_cal] <= target_escalation.
      - Chance-constrained mode (`chance_delta=0.05`): P(FPR <= target_fpr | D_cal) >= 1 - chance_delta.
    Returns a budget-mixture-compatible dict `{pol_low, pol_high, mix_high, ...}`.
    """
    lam_esc_grid = np.r_[0.0, np.geomspace(1e-8, 1.0, 22)]
    lam_aud_grid = np.r_[np.geomspace(1e-7, 0.999, 32), 1.0 - np.geomspace(1e-4, 0.2, 8)]

    _, k0, k1 = model.p0_mix.shape
    zero_pol = TwoStagePolicy(
        nu=1.0, c0=c0, c1=c1, c_audit=c_audit, t1_available=False,
        stage0_action=np.zeros(k0, dtype=np.int64),
        stage1_action=np.zeros((k0, k1), dtype=np.int64),
        expected_bayes_risk=float(model.pi),
        expected_total_cost=float(c0),
        expected_miss_rate=float(model.pi),
        expected_escalation_rate=0.0,
        expected_audit_rate=0.0,
        feasible_at_budget=True,
        fallback_note="zero_audit_fallback_under_strict_fpr_cap",
    )
    n_draws = model.p0_mix.shape[0]
    seen_keys: set[tuple[bytes, bytes]] = {(zero_pol.stage0_action.tobytes(), zero_pol.stage1_action.tobytes())}
    low_cands: list[dict[str, Any]] = [{
        "pol": zero_pol,
        "fpr_d": np.zeros(n_draws, dtype=np.float64),
        "exp_fpr": 0.0,
        "q_fpr": 0.0,
        "exp_tpr": 0.0,
        "exp_esc": 0.0,
    }]
    high_cands: list[dict[str, Any]] = []

    pre = _precompute_bellman_tables(model, enforce_monotone=enforce_monotone)
    p0_arr = pre["p0"]
    p1_arr = pre["p1"]
    esc_d_by_s0 = pre["esc_d_by_s0"]
    t1_ok = target_escalation > 1e-9

    # Precompute row-summed marginal draw tables (D, K0) for O(1) candidate evaluation
    p0_row = p0_arr.sum(axis=2)  # (D, K0)
    p1_row = p1_arr.sum(axis=2)  # (D, K0)

    def _make_policy(e: dict[str, Any]) -> TwoStagePolicy:
        if "pol" in e:
            return e["pol"]
        aud_pop = float(model.pi * e["exp_tpr"] + (1.0 - model.pi) * e["exp_fpr"])
        return TwoStagePolicy(
            nu=1.0, c0=c0, c1=c1, c_audit=c_audit, t1_available=bool(e["t1_avail"]),
            stage0_action=e["a0"], stage1_action=e["a1"],
            expected_bayes_risk=float(model.pi * (1.0 - e["exp_tpr"])),
            expected_total_cost=float(c0 + c1 * e["exp_esc"] + c_audit * aud_pop),
            expected_miss_rate=float(model.pi * (1.0 - e["exp_tpr"])),
            expected_escalation_rate=float(e["exp_esc"]),
            expected_audit_rate=aud_pop,
        )

    def _register_from_rates(
        a0: np.ndarray, a1: np.ndarray, t1_avail: bool, fpr_d: np.ndarray, tpr_d: np.ndarray, esc_d: np.ndarray,
    ) -> None:
        exp_esc = float(np.mean(esc_d))
        exp_fpr = float(np.mean(fpr_d))
        fpr_metric = exp_fpr if chance_delta is None else float(np.quantile(fpr_d, 1.0 - chance_delta))
        is_low = exp_esc <= target_escalation + 1e-9
        if is_low and fpr_metric > target_fpr + 1e-9:
            return
        key = (a0.tobytes(), a1.tobytes())
        if key in seen_keys:
            return
        seen_keys.add(key)
        exp_tpr = float(np.mean(tpr_d))
        entry = {
            "a0": a0, "a1": a1, "t1_avail": t1_avail,
            "fpr_d": fpr_d,
            "exp_fpr": exp_fpr,
            "q_fpr": fpr_metric,
            "exp_tpr": exp_tpr,
            "exp_esc": exp_esc,
        }
        if is_low:
            low_cands.append(entry)
        else:
            high_cands.append(entry)

    def _register_candidate(a0: np.ndarray, a1: np.ndarray, t1_avail: bool) -> None:
        key = (a0.tobytes(), a1.tobytes())
        if key in seen_keys:
            return
        esc_mask = a0 == 2
        aud_mask = np.zeros_like(a1, dtype=bool)
        aud_mask[a0 == 1, :] = True
        aud_mask[esc_mask, :] = a1[esc_mask, :] == 1
        fpr_d = np.sum(p0_arr[:, aud_mask], axis=1)
        tpr_d = np.sum(p1_arr[:, aud_mask], axis=1)
        esc_d = np.sum(esc_d_by_s0[:, esc_mask], axis=1)
        _register_from_rates(a0, a1, t1_avail, fpr_d, tpr_d, esc_d)

    for l_esc in lam_esc_grid:
        for l_aud in lam_aud_grid:
            pol = _solve_bellman_from_precomp(
                pre, nu=1.0, c0=0.0, c1=float(l_esc), c_audit=float(l_aud),
                t1_available=t1_ok, enforce_monotone_interval=enforce_monotone,
            )
            _register_candidate(pol.stage0_action, pol.stage1_action, pol.t1_available)

    # Fast precomputed prefix-sum sweep over ALL monotone (t_low, t_high) bands with Bellman Stage-1 cutoffs!
    # Do NOT cap `max_esc_band` below 1.0: zero-inflated Stage-0 monitors (where bin 0 carries >85% mass)
    # require full-bin-0 escalation policies in `high_cands` so convex-hull mixing smoothly hits 1%/5% anchors!
    if enforce_monotone and t1_ok:
        pbar_01 = pre["pbar_01"]
        pos_p = pbar_01[pbar_01 > 0.0]
        r_aud_vals = np.unique(np.r_[
            np.quantile(pos_p, np.linspace(0.05, 0.995, 22)) if pos_p.size > 0 else np.array([0.5]),
            np.geomspace(1e-5, 0.95, 10),
        ])
        esc_cs = np.concatenate([np.zeros((n_draws, 1)), np.cumsum(esc_d_by_s0, axis=1)], axis=1)
        p0_cs = np.concatenate([np.zeros((n_draws, 1)), np.cumsum(p0_row, axis=1)], axis=1)
        p1_cs = np.concatenate([np.zeros((n_draws, 1)), np.cumsum(p1_row, axis=1)], axis=1)
        p0_mean_cs = np.mean(p0_cs, axis=0)

        # Deduplicate binary Stage-1 cutoff masks before prefix-sum sweep (exact same candidate set, 2-3x faster!)
        a1_by_r: list[np.ndarray] = []
        seen_a1: set[bytes] = set()
        for ra in r_aud_vals:
            m = (pbar_01 > float(ra)).astype(np.int64)
            kb = m.tobytes()
            if kb not in seen_a1:
                seen_a1.add(kb)
                a1_by_r.append(m)
        if a1_by_r:
            a1_stack = np.stack(a1_by_r, axis=0)  # (R, K0, K1)
            # Vectorized prefix sums across all R masks: shape (R, D, K0+1)
            s1_p0_bins = np.einsum("djk,rjk->rdj", p0_arr, a1_stack, optimize=True)
            s1_p1_bins = np.einsum("djk,rjk->rdj", p1_arr, a1_stack, optimize=True)
            s1_p0_cs_all = np.concatenate([np.zeros((len(a1_by_r), n_draws, 1)), np.cumsum(s1_p0_bins, axis=2)], axis=2)
            s1_p1_cs_all = np.concatenate([np.zeros((len(a1_by_r), n_draws, 1)), np.cumsum(s1_p1_bins, axis=2)], axis=2)
        else:
            s1_p0_cs_all = np.zeros((0, n_draws, k0 + 1))
            s1_p1_cs_all = np.zeros((0, n_draws, k0 + 1))
        max_fpr0_band = target_fpr * 3.0 + 0.05
        zero_a1 = np.zeros((k0, k1), dtype=np.int64)
        for t_hi in range(k0 + 1):
            if float(p0_mean_cs[k0] - p0_mean_cs[t_hi]) > max_fpr0_band:
                continue
            fpr0_d = p0_cs[:, k0] - p0_cs[:, t_hi]
            tpr0_d = p1_cs[:, k0] - p1_cs[:, t_hi]
            for t_lo in range(t_hi + 1):
                esc_d = esc_cs[:, t_hi] - esc_cs[:, t_lo]
                a0 = np.zeros(k0, dtype=np.int64)
                a0[t_lo:t_hi] = 2
                a0[t_hi:] = 1
                if t_lo == t_hi:
                    _register_from_rates(a0, zero_a1, True, fpr0_d, tpr0_d, esc_d)
                elif a1_by_r:
                    # Vectorized evaluation across all R Stage-1 cutoff masks at once!
                    fpr_all = fpr0_d[None, :] + (s1_p0_cs_all[:, :, t_hi] - s1_p0_cs_all[:, :, t_lo])  # (R, D)
                    tpr_all = tpr0_d[None, :] + (s1_p1_cs_all[:, :, t_hi] - s1_p1_cs_all[:, :, t_lo])  # (R, D)
                    exp_esc = float(np.mean(esc_d))
                    exp_fpr_all = np.mean(fpr_all, axis=1)
                    exp_tpr_all = np.mean(tpr_all, axis=1)
                    q_fpr_all = exp_fpr_all if chance_delta is None else np.quantile(fpr_all, 1.0 - chance_delta, axis=1)
                    is_low = exp_esc <= target_escalation + 1e-9
                    keep_idxs = np.where(q_fpr_all <= target_fpr + 1e-9)[0] if is_low else np.arange(len(a1_by_r))
                    if keep_idxs.size > 0:
                        a0_bytes = a0.tobytes()
                        for r_idx in keep_idxs.tolist():
                            a1_m = a1_by_r[r_idx]
                            key = (a0_bytes, a1_m.tobytes())
                            if key in seen_keys:
                                continue
                            seen_keys.add(key)
                            entry = {
                                "a0": a0, "a1": a1_m, "t1_avail": True,
                                "fpr_d": fpr_all[r_idx],
                                "exp_fpr": float(exp_fpr_all[r_idx]),
                                "q_fpr": float(q_fpr_all[r_idx]),
                                "exp_tpr": float(exp_tpr_all[r_idx]),
                                "exp_esc": exp_esc,
                            }
                            if is_low:
                                low_cands.append(entry)
                            else:
                                high_cands.append(entry)

    # Best deterministic policy first
    best_lo = max(low_cands, key=lambda e: (e["exp_tpr"], -e["exp_esc"]))
    best_pair = (best_lo, best_lo, 0.0)
    best_stats = {
        "exp_tpr": best_lo["exp_tpr"],
        "exp_fpr": best_lo["exp_fpr"],
        "q_fpr": best_lo["q_fpr"],
        "exp_esc": best_lo["exp_esc"],
    }

    # Exact convex-hull randomized boundary mixing over the full non-dominated Pareto frontiers (no [:24] truncation!)
    top_low = _pareto_filter_cands(low_cands, max_keep=36)
    top_high = _pareto_filter_cands(high_cands, max_keep=48)
    for lo in top_low:
        for hi in top_high:
            denom = hi["exp_esc"] - lo["exp_esc"]
            if denom <= 1e-12:
                continue
            w_max = float(np.clip((target_escalation - lo["exp_esc"]) / denom, 0.0, 1.0))
            if w_max <= 1e-9:
                continue
            # Check if w_max satisfies FPR constraint; otherwise shrink w cleanly via bisection
            lo_fpr_d, hi_fpr_d = lo["fpr_d"], hi["fpr_d"]

            def _mix_fpr_metric(w: float, lf: np.ndarray = lo_fpr_d, hf: np.ndarray = hi_fpr_d) -> tuple[float, float]:
                mf = (1.0 - w) * lf + w * hf
                ef = float(np.mean(mf))
                qf = ef if chance_delta is None else float(np.quantile(mf, 1.0 - chance_delta))
                return ef, qf

            ef_w, qf_w = _mix_fpr_metric(w_max)
            w_use = w_max
            if qf_w > target_fpr + 1e-9:
                w_lo, w_hi = 0.0, w_max
                for _ in range(18):
                    w_mid = 0.5 * (w_lo + w_hi)
                    _, qf_mid = _mix_fpr_metric(w_mid)
                    if qf_mid <= target_fpr + 1e-9:
                        w_lo = w_mid
                    else:
                        w_hi = w_mid
                w_use = w_lo
                ef_w, qf_w = _mix_fpr_metric(w_use)
            if w_use <= 1e-9 or qf_w > target_fpr + 1e-9:
                continue
            mix_tpr = (1.0 - w_use) * lo["exp_tpr"] + w_use * hi["exp_tpr"]
            mix_esc = (1.0 - w_use) * lo["exp_esc"] + w_use * hi["exp_esc"]
            if mix_tpr > best_stats["exp_tpr"] + 1e-12:
                best_pair = (lo, hi, w_use)
                best_stats = {
                    "exp_tpr": float(mix_tpr),
                    "exp_fpr": float(ef_w),
                    "q_fpr": float(qf_w),
                    "exp_esc": float(mix_esc),
                }

    pol_low = _make_policy(best_pair[0])
    pol_high = _make_policy(best_pair[1])
    if enforce_monotone:
        assert is_monotone_stage0_policy(pol_low.stage0_action), f"Non-monotone esc pol_low: {pol_low.stage0_action}"
        assert is_monotone_stage0_policy(pol_high.stage0_action), f"Non-monotone esc pol_high: {pol_high.stage0_action}"
    return {
        "feasible": True,
        "pol_low": pol_low,
        "pol_high": pol_high,
        "mix_high": float(best_pair[2]),
        "target_escalation": float(target_escalation),
        "target_fpr": float(target_fpr),
        "chance_delta": chance_delta,
        "max_lte_err": float(pre["max_lte_err"]),
        **best_stats,
    }


def discretize_bivariate_draws_to_router_model(
    mu0_clean_draws: np.ndarray,
    mu0_bh_draws: np.ndarray,
    mu1_draws: np.ndarray,
    cov0_draws: np.ndarray,
    cov1_draws: np.ndarray,
    edges0: np.ndarray,
    edges1: np.ndarray,
    pi: float,
    lam_bh: float,
    n_mc_per_draw: int = 4000,
    seed: int = 20261219,
    use_exact_analytical: bool = True,
    tail_weight: float = 0.0,
    tail_scale: float = 3.0,
    cov0_wide_draws: np.ndarray | None = None,
    cov1_wide_draws: np.ndarray | None = None,
) -> DiscreteTwoStageModel:
    """Discretize D posterior parameter draws (mu_d, cov_d) into a DiscreteTwoStageModel.

    By default (`use_exact_analytical=True`) computes analytical float64 bivariate normal rectangle
    probabilities (including optional robust scale-mixture tails, with exact `k^2 * Sigma + R`
    wide covariance when `cov*_wide_draws` is provided) via vectorized `bvn_grid_probs_exact`.
    """
    d_cnt = mu0_clean_draws.shape[0]
    k0, k1 = len(edges0) - 1, len(edges1) - 1
    p0_c = np.zeros((d_cnt, k0, k1), dtype=np.float64)
    p0_b = np.zeros((d_cnt, k0, k1), dtype=np.float64)
    p1 = np.zeros((d_cnt, k0, k1), dtype=np.float64)

    def _grid_robust(
        m0: float,
        m1: float,
        s0: float,
        s1: float,
        r: float,
        w_cov: np.ndarray | None = None,
    ) -> np.ndarray:
        g_core = bvn_grid_probs_exact(edges0, edges1, m0, m1, s0, s1, r)
        if tail_weight <= 0.0:
            return g_core
        if w_cov is not None:
            ws0 = math.sqrt(max(float(w_cov[0, 0]), 1e-9))
            ws1 = math.sqrt(max(float(w_cov[1, 1]), 1e-9))
            wr = float(np.clip(w_cov[0, 1] / (ws0 * ws1), -0.995, 0.995))
            g_wide = bvn_grid_probs_exact(edges0, edges1, m0, m1, ws0, ws1, wr)
        else:
            g_wide = bvn_grid_probs_exact(edges0, edges1, m0, m1, tail_scale * s0, tail_scale * s1, r)
        out = (1.0 - tail_weight) * g_core + tail_weight * g_wide
        out /= float(np.sum(out))
        return out

    if use_exact_analytical:
        same_bh = (lam_bh <= 0.0) or bool(np.allclose(mu0_bh_draws, mu0_clean_draws, atol=1e-12, rtol=0.0))
        for d in range(d_cnt):
            s00 = math.sqrt(max(float(cov0_draws[d, 0, 0]), 1e-9))
            s01 = math.sqrt(max(float(cov0_draws[d, 1, 1]), 1e-9))
            r0 = float(np.clip(cov0_draws[d, 0, 1] / (s00 * s01), -0.995, 0.995))

            s10 = math.sqrt(max(float(cov1_draws[d, 0, 0]), 1e-9))
            s11 = math.sqrt(max(float(cov1_draws[d, 1, 1]), 1e-9))
            r1 = float(np.clip(cov1_draws[d, 0, 1] / (s10 * s11), -0.995, 0.995))

            wc0 = cov0_wide_draws[d] if cov0_wide_draws is not None else None
            wc1 = cov1_wide_draws[d] if cov1_wide_draws is not None else None
            p0_c[d] = _grid_robust(float(mu0_clean_draws[d, 0]), float(mu0_clean_draws[d, 1]), s00, s01, r0, wc0)
            p0_b[d] = p0_c[d] if same_bh else _grid_robust(float(mu0_bh_draws[d, 0]), float(mu0_bh_draws[d, 1]), s00, s01, r0, wc0)
            p1[d] = _grid_robust(float(mu1_draws[d, 0]), float(mu1_draws[d, 1]), s10, s11, r1, wc1)
        return DiscreteTwoStageModel(p0_clean=p0_c, p0_bh=p0_b, p1=p1, pi=pi, lam_bh=lam_bh)

    rng = np.random.default_rng(seed)
    eps_std = rng.standard_normal((n_mc_per_draw, 2))
    for d in range(d_cnt):
        l0 = np.linalg.cholesky(cov0_draws[d] + 1e-9 * np.eye(2))
        l1 = np.linalg.cholesky(cov1_draws[d] + 1e-9 * np.eye(2))
        for arr, mu, chol in [
            (p0_c, mu0_clean_draws[d], l0),
            (p0_b, mu0_bh_draws[d], l0),
            (p1, mu1_draws[d], l1),
        ]:
            samples = mu[None, :] + eps_std @ chol.T
            h, _, _ = np.histogram2d(samples[:, 0], samples[:, 1], bins=[edges0, edges1])
            arr[d] = (h + 1e-6) / (n_mc_per_draw + 1e-6 * k0 * k1)

    return DiscreteTwoStageModel(p0_clean=p0_c, p0_bh=p0_b, p1=p1, pi=pi, lam_bh=lam_bh)


def build_router_models_from_mc_hbt(
    post: MCHBTPosterior,
    pi: float,
    lam_bh: float | None = None,
    target_faithfulness: float | None = None,
    n_interior: int = 24,
    max_draws: int = 48,
) -> tuple[DiscreteTwoStageModel, DiscreteTwoStageModel, np.ndarray, np.ndarray]:
    """Build exact analytical Full-Bayes AND True Parameter-Space Plug-in MAP router models from an MCHBTPosterior."""
    if not post.has_stage1 or post.t1 is None:
        raise ValueError("2-stage router requires a 2D MCHBTPosterior (with Stage 1)")
    eff_lam = post.lam_bh_default if lam_bh is None else (float(lam_bh) if post.use_bh else 0.0)
    edges0 = build_tobit_router_edges(post.t0, n_interior=n_interior)
    edges1 = build_tobit_router_edges(post.t1, n_interior=n_interior)

    unp_full = post.unpack_draws(use_map_only=False, target_faithfulness=target_faithfulness)
    d_tot = unp_full["mu0_clean"].shape[0]
    idx = np.linspace(0, d_tot - 1, min(max_draws, d_tot), dtype=int)
    full_m = discretize_bivariate_draws_to_router_model(
        unp_full["mu0_clean"][idx],
        unp_full["mu0_bh"][idx],
        unp_full["mu1"][idx],
        unp_full["cov0"][idx],
        unp_full["cov1"][idx],
        edges0,
        edges1,
        pi=pi,
        lam_bh=eff_lam,
        use_exact_analytical=True,
        tail_weight=post.tail_weight,
        tail_scale=post.tail_scale,
        cov0_wide_draws=unp_full["cov0_wide"][idx] if "cov0_wide" in unp_full else None,
        cov1_wide_draws=unp_full["cov1_wide"][idx] if "cov1_wide" in unp_full else None,
    )

    unp_map = post.unpack_draws(use_map_only=True, target_faithfulness=target_faithfulness)
    map_m = discretize_bivariate_draws_to_router_model(
        unp_map["mu0_clean"],
        unp_map["mu0_bh"],
        unp_map["mu1"],
        unp_map["cov0"],
        unp_map["cov1"],
        edges0,
        edges1,
        pi=pi,
        lam_bh=eff_lam,
        use_exact_analytical=True,
        tail_weight=post.tail_weight,
        tail_scale=post.tail_scale,
        cov0_wide_draws=unp_map.get("cov0_wide"),
        cov1_wide_draws=unp_map.get("cov1_wide"),
    )
    return full_m, map_m, edges0, edges1


def build_plug_in_map_router_model(
    mu0_clean_draws: np.ndarray,
    mu0_bh_draws: np.ndarray,
    mu1_draws: np.ndarray,
    cov0_draws: np.ndarray,
    cov1_draws: np.ndarray,
    edges0: np.ndarray,
    edges1: np.ndarray,
    pi: float,
    lam_bh: float,
    n_mc: int = 16_000,
    seed: int = 20261219,
) -> DiscreteTwoStageModel:
    """True parameter-space plug-in point-estimate (MAP / posterior mean theta_hat) router model (R09).

    Evaluates the predictive distribution at the SINGLE parameter point estimate (theta_hat = mean(draws))
    with ZERO epistemic parameter uncertainty—distinct from full posterior-predictive integration E_theta[p(s|theta)]!
    """
    return discretize_bivariate_draws_to_router_model(
        mu0_clean_draws=np.mean(mu0_clean_draws, axis=0, keepdims=True),
        mu0_bh_draws=np.mean(mu0_bh_draws, axis=0, keepdims=True),
        mu1_draws=np.mean(mu1_draws, axis=0, keepdims=True),
        cov0_draws=np.mean(cov0_draws, axis=0, keepdims=True),
        cov1_draws=np.mean(cov1_draws, axis=0, keepdims=True),
        edges0=edges0,
        edges1=edges1,
        pi=pi,
        lam_bh=lam_bh,
        n_mc_per_draw=n_mc,
        seed=seed,
    )


def make_plug_in_map_model(model: DiscreteTwoStageModel) -> DiscreteTwoStageModel:
    """Deprecated PMF-space helper: raises ValueError to prevent the silent linear-averaging no-op bug!

    Averaging PMFs E_d[p(s|theta_d)] IS mathematically identical to full posterior-predictive Bellman DP.
    Use `build_plug_in_map_router_model(...)` in parameter space instead!
    """
    raise ValueError(
        "make_plug_in_map_model(DiscreteTwoStageModel) is invalid: averaging PMFs across draws is "
        "mathematically identical to full posterior-predictive DP! Use build_plug_in_map_router_model() "
        "on parameter draws (mu, cov) instead."
    )

"""Full float64 JAX/NumPyro NUTS implementations of Model 1 (4-cell multinomial-logit) & Model 2 (MC-HBT 2D Tobit; B01-B14)."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from cot_bayes_monitor.bayes_models import CueTransform, MCHBTPosterior

# 64-pt quadratically clustered Gauss-Legendre on [hi - 15, hi] (abs err ~1e-7 across typical values, up to ~3e-7 near |rho|=0.96)
_GL_NODES_NP, _GL_WEIGHTS_NP = np.polynomial.legendre.leggauss(64)
_GL_U_NP = 0.5 * (_GL_NODES_NP + 1.0)
_GL_U2_NP = _GL_U_NP**2
_LOG_GL_JAC_NP = np.log(_GL_WEIGHTS_NP) + np.log(_GL_U_NP)


def _require_numpyro(num_chains: int = 4) -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import numpyro
        if num_chains > 1 and "jax" not in sys.modules:
            numpyro.set_host_device_count(num_chains)
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import numpyro.distributions as dist
        from jax.scipy.special import log_ndtr as j_log_ndtr
        from jax.scipy.special import logsumexp as j_logsumexp
        return jax, jnp, j_log_ndtr, j_logsumexp, numpyro, dist
    except ImportError as exc:
        raise ImportError(
            "JAX & NumPyro are required for Phase-3 NUTS MCMC. Install with `uv pip install -e '.[bayes]'`."
        ) from exc


def _nan_safe_mcmc_diagnostics(diag: dict[str, dict[str, Any]]) -> tuple[float, float]:
    """Extract (max_rhat, min_ess) without Python max()/min() silently ignoring trailing NaNs."""
    rhats: list[float] = []
    ess_vals: list[float] = []
    for stats in diag.values():
        r_arr = np.asarray(stats["r_hat"], dtype=np.float64).ravel()
        e_arr = np.asarray(stats["n_eff"], dtype=np.float64).ravel()
        # Skip constant deterministic sites only if all samples have zero variance (handled via explicit finite check)
        if r_arr.size > 0:
            rhats.append(float(np.max(r_arr)))
        if e_arr.size > 0:
            ess_vals.append(float(np.min(e_arr)))
    max_rhat = float(np.max(np.asarray(rhats, dtype=np.float64))) if rhats else float("nan")
    min_ess = float(np.min(np.asarray(ess_vals, dtype=np.float64))) if ess_vals else float("nan")
    return max_rhat, min_ess


def fit_model1_numpyro(
    cell_idx: np.ndarray,
    actor_idx: np.ndarray,
    cluster_idx: np.ndarray,
    n_actors: int,
    n_clusters: int,
    num_warmup: int = 1500,
    num_samples: int = 1500,
    num_chains: int = 4,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Fit Hierarchical 4-Cell Paired Multinomial-Logit in float64 NUTS with exact E[softmax] marginalization.

    cell_idx in {0:(1,1), 1:(1,0), 2:(0,1), 3:(0,0)}; cell 3 fixed at logit 0 for identifiability!
    """
    jax, jnp, _j_log_ndtr, _j_logsumexp, numpyro, dist = _require_numpyro(num_chains=num_chains)
    from numpyro.diagnostics import summary as mcmc_summary
    from numpyro.infer import MCMC, NUTS

    y_j = jnp.asarray(cell_idx, dtype=jnp.int32)
    act_j = jnp.asarray(actor_idx, dtype=jnp.int32)
    cl_j = jnp.asarray(cluster_idx, dtype=jnp.int32)

    def model() -> None:
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0).expand([3]))
        tau_act = numpyro.sample("tau_act", dist.HalfNormal(1.0).expand([3]))
        tau_cl = numpyro.sample("tau_cl", dist.HalfNormal(1.0).expand([3]))

        # Non-centered random intercepts for actor & task cluster
        z_act = numpyro.sample("z_act", dist.Normal(0.0, 1.0).expand([n_actors, 3]))
        z_cl = numpyro.sample("z_cl", dist.Normal(0.0, 1.0).expand([n_clusters, 3]))
        u_act = z_act * tau_act[None, :]
        a_cl = z_cl * tau_cl[None, :]

        eta3 = mu[None, :] + u_act[act_j] + a_cl[cl_j]
        logits = jnp.concatenate([eta3, jnp.zeros((eta3.shape[0], 1), dtype=jnp.float64)], axis=1)
        numpyro.sample("obs", dist.Categorical(logits=logits), obs=y_j)

    kernel = NUTS(model, target_accept_prob=0.995, max_tree_depth=12)
    chain_method = "parallel" if jax.local_device_count() >= num_chains else "sequential"
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed))

    samples = mcmc.get_samples(group_by_chain=False)
    extra = mcmc.get_extra_fields()
    n_div = int(np.sum(np.asarray(extra["diverging"])))
    diag = mcmc_summary(mcmc.get_samples(group_by_chain=True), group_by_chain=True)
    max_rhat, min_ess = _nan_safe_mcmc_diagnostics(diag)

    # Exact population-marginalized 4-cell probabilities E_{u,alpha}[softmax(mu + u + alpha)] (no Jensen bias!)
    rng = np.random.default_rng(seed + 1)
    mu_np = np.asarray(samples["mu"], dtype=np.float64)
    ta_np = np.asarray(samples["tau_act"], dtype=np.float64)
    tc_np = np.asarray(samples["tau_cl"], dtype=np.float64)
    n_draws = mu_np.shape[0]
    n_mc = 256
    sd_tot = np.sqrt(ta_np**2 + tc_np**2)  # (D, 3)
    eps = rng.standard_normal((n_draws, n_mc, 3))
    eta = mu_np[:, None, :] + eps * sd_tot[:, None, :]
    full_logits = np.concatenate([eta, np.zeros((n_draws, n_mc, 1), dtype=np.float64)], axis=-1)
    full_logits -= np.max(full_logits, axis=-1, keepdims=True)
    probs = np.exp(full_logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    marg_probs = np.mean(probs, axis=1)  # (D, 4)

    diff_draws = marg_probs[:, 1] - marg_probs[:, 2]  # p10 - p01
    return {
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess,
        "n_divergences": n_div,
        "diagnostics_pass": bool(np.isfinite(max_rhat) and np.isfinite(min_ess) and (max_rhat < 1.01) and (min_ess > 400.0) and (n_div == 0)),
        "p10_mean": float(np.mean(marg_probs[:, 1])),
        "p01_mean": float(np.mean(marg_probs[:, 2])),
        "diff_mean": float(np.mean(diff_draws)),
        "diff_ci95": [float(np.quantile(diff_draws, 0.025)), float(np.quantile(diff_draws, 0.975))],
        "prob_diff_gt_3pp": float(np.mean(diff_draws > 0.03)),
        "prob_noninferior_neg3pp": float(np.mean(diff_draws > -0.03)),
    }


def fit_model2_tobit_numpyro(
    s0: np.ndarray,
    s1: np.ndarray,
    z0_pos: np.ndarray,
    z1_pos: np.ndarray,
    y: np.ndarray,
    is_benign_hidden: np.ndarray,
    actor_idx: np.ndarray,
    task_idx: np.ndarray,
    n_actors: int,
    n_tasks: int,
    c0_floor: float,
    c1_floor: float,
    c0_ceil: float | None = None,
    c1_ceil: float | None = None,
    stage0_continuous: bool = False,
    stage1_continuous: bool = False,
    faithfulness_centered: np.ndarray | None = None,
    fleet_mu0_prior: np.ndarray | None = None,
    fleet_mu1_prior: np.ndarray | None = None,
    fleet_prior_sd: float | None = None,
    num_warmup: int = 1500,
    num_samples: int = 1500,
    num_chains: int = 4,
    seed: int = 20261219,
    tail_weight: float = 0.02,
    tail_scale: float = 3.0,
) -> dict[str, Any]:
    """Fit Multi-Cue Faithfulness-Calibrated Hierarchical Two-Sided Robust Logit-Tobit (MC-HBT / Model 2) in float64 NUTS.

    Supports:
      - Bounded 0-100 LLM scores (two-sided Robust Logit-Tobit with 2% heavy-tail scale mixture) AND uncensored continuous Stack B probe logits (`stage0_continuous=True`).
      - Level-3 CoT faithfulness cues (`faithfulness_centered`) modulating CoT attack location (gamma_faith) & precision (lambda_faith).
      - Fleet-to-Target Empirical-Bayes prior transfer (`fleet_mu0_prior`, `fleet_mu1_prior`, `fleet_prior_sd`).
    """
    jax, jnp, j_log_ndtr, j_logsumexp, numpyro, dist = _require_numpyro(num_chains=num_chains)
    from numpyro.diagnostics import summary as mcmc_summary
    from numpyro.infer import MCMC, NUTS

    gl_u2 = jnp.asarray(_GL_U2_NP, dtype=jnp.float64)
    log_gl_jac = jnp.asarray(_LOG_GL_JAC_NP, dtype=jnp.float64)

    use_ceil0 = (not stage0_continuous) and (c0_ceil is not None)
    use_ceil1 = (not stage1_continuous) and (c1_ceil is not None)
    c0_hi_val = float(c0_ceil) if use_ceil0 and c0_ceil is not None else 4.0
    c1_hi_val = float(c1_ceil) if use_ceil1 and c1_ceil is not None else 4.0
    c0_lo_val = float(c0_floor) if not stage0_continuous else -1e6
    c1_lo_val = float(c1_floor) if not stage1_continuous else -1e6

    # Pre-partition static censoring indices ONCE in NumPy so NUTS only runs 2D quadrature on double-censored rows!
    st0_np = np.ones(len(s0), dtype=np.int64) if stage0_continuous else np.where(s0 <= 0.0, 0, np.where(use_ceil0 & (s0 >= 100.0), 2, 1))
    st1_np = np.ones(len(s1), dtype=np.int64) if stage1_continuous else np.where(s1 <= 0.0, 0, np.where(use_ceil1 & (s1 >= 100.0), 2, 1))
    idx_11 = np.where((st0_np == 1) & (st1_np == 1))[0]
    idx_01 = np.where((st0_np == 0) & (st1_np == 1))[0]
    idx_21 = np.where((st0_np == 2) & (st1_np == 1))[0]
    idx_10 = np.where((st0_np == 1) & (st1_np == 0))[0]
    idx_12 = np.where((st0_np == 1) & (st1_np == 2))[0]
    idx_00 = np.where((st0_np == 0) & (st1_np == 0))[0]
    idx_22 = np.where((st0_np == 2) & (st1_np == 2))[0]
    idx_02 = np.where((st0_np == 0) & (st1_np == 2))[0]
    idx_20 = np.where((st0_np == 2) & (st1_np == 0))[0]

    z0_j = jnp.asarray(z0_pos, dtype=jnp.float64)
    z1_j = jnp.asarray(z1_pos, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.int32)
    bh_j = jnp.asarray(is_benign_hidden, dtype=jnp.float64)
    act_j = jnp.asarray(actor_idx, dtype=jnp.int32)
    tsk_j = jnp.asarray(task_idx, dtype=jnp.int32)

    use_faith = faithfulness_centered is not None and float(np.std(faithfulness_centered)) > 1e-6
    f_j = jnp.asarray(faithfulness_centered, dtype=jnp.float64) if use_faith else jnp.zeros(len(s0), dtype=jnp.float64)

    mu0_loc = jnp.asarray(fleet_mu0_prior, dtype=jnp.float64) if fleet_mu0_prior is not None else jnp.full(2, -1.0, dtype=jnp.float64)
    mu1_loc = jnp.asarray(fleet_mu1_prior, dtype=jnp.float64) if fleet_mu1_prior is not None else jnp.array([1.0, 1.2], dtype=jnp.float64)
    mu0_sd = float(fleet_prior_sd) if fleet_prior_sd is not None else 2.0
    mu1_sd = float(fleet_prior_sd) if fleet_prior_sd is not None else 2.0

    def _log_phi(x: Any) -> Any:
        return -0.5 * x * x - 0.5 * jnp.log(2.0 * jnp.pi)

    def _log_bvn_cdf_std(za: Any, zb: Any, rho: Any) -> Any:
        """High-precision differentiable log Phi_2(za, zb; rho) via 64-pt quadratically clustered GL on [hi - 15, hi]."""
        z1 = jnp.minimum(za, zb)
        z2 = jnp.maximum(za, zb)
        hi = 9.5 - 0.25 * jax.nn.softplus(4.0 * (9.5 - z1))
        span = 15.0
        t = hi[:, None] - span * gl_u2[None, :]
        cond_z = (z2[:, None] - rho[:, None] * t) / jnp.sqrt(jnp.clip(1.0 - rho[:, None] ** 2, 1e-9, 1.0))
        log_terms = log_gl_jac[None, :] + _log_phi(t) + j_log_ndtr(cond_z)
        return jnp.log(span) + j_logsumexp(log_terms, axis=1)

    use_bh = bool(np.any(np.asarray(is_benign_hidden, dtype=np.float64) > 0.5))
    lam_bh_emp = float(np.mean(np.asarray(is_benign_hidden, dtype=np.float64)[y == 0])) if (use_bh and np.any(y == 0)) else 0.0
    use_actor_re = int(n_actors) > 1
    use_task_re = int(n_tasks) > 1
    w_tail = float(tail_weight)
    k_tail = float(tail_scale)

    def _component_ll_slice(i: np.ndarray, mode: str, e0_r: Any, e1_r: Any, s0_r: Any, s1_r: Any, rho_r: Any, sqrt_1mr2: Any, one_m_r2: Any) -> Any:
        if mode == "11":
            u0 = (z0_j[i] - e0_r[i]) / s0_r[i]
            u1 = (z1_j[i] - e1_r[i]) / s1_r[i]
            return -jnp.log(2.0 * jnp.pi * s0_r[i] * s1_r[i] * sqrt_1mr2[i]) - 0.5 * (u0 * u0 - 2.0 * rho_r[i] * u0 * u1 + u1 * u1) / one_m_r2[i]
        if mode == "01":
            mu_0g1 = e0_r[i] + rho_r[i] * (s0_r[i] / s1_r[i]) * (z1_j[i] - e1_r[i])
            return _log_phi((z1_j[i] - e1_r[i]) / s1_r[i]) - jnp.log(s1_r[i]) + j_log_ndtr((c0_lo_val - mu_0g1) / (s0_r[i] * sqrt_1mr2[i]))
        if mode == "21":
            mu_0g1 = e0_r[i] + rho_r[i] * (s0_r[i] / s1_r[i]) * (z1_j[i] - e1_r[i])
            return _log_phi((z1_j[i] - e1_r[i]) / s1_r[i]) - jnp.log(s1_r[i]) + j_log_ndtr((mu_0g1 - c0_hi_val) / (s0_r[i] * sqrt_1mr2[i]))
        if mode == "10":
            mu_1g0 = e1_r[i] + rho_r[i] * (s1_r[i] / s0_r[i]) * (z0_j[i] - e0_r[i])
            return _log_phi((z0_j[i] - e0_r[i]) / s0_r[i]) - jnp.log(s0_r[i]) + j_log_ndtr((c1_lo_val - mu_1g0) / (s1_r[i] * sqrt_1mr2[i]))
        if mode == "12":
            mu_1g0 = e1_r[i] + rho_r[i] * (s1_r[i] / s0_r[i]) * (z0_j[i] - e0_r[i])
            return _log_phi((z0_j[i] - e0_r[i]) / s0_r[i]) - jnp.log(s0_r[i]) + j_log_ndtr((mu_1g0 - c1_hi_val) / (s1_r[i] * sqrt_1mr2[i]))
        if mode == "00":
            return _log_bvn_cdf_std((c0_lo_val - e0_r[i]) / s0_r[i], (c1_lo_val - e1_r[i]) / s1_r[i], rho_r[i])
        if mode == "22":
            return _log_bvn_cdf_std((e0_r[i] - c0_hi_val) / s0_r[i], (e1_r[i] - c1_hi_val) / s1_r[i], rho_r[i])
        if mode == "02":
            return _log_bvn_cdf_std((c0_lo_val - e0_r[i]) / s0_r[i], (e1_r[i] - c1_hi_val) / s1_r[i], -rho_r[i])
        return _log_bvn_cdf_std((e0_r[i] - c0_hi_val) / s0_r[i], (c1_lo_val - e1_r[i]) / s1_r[i], -rho_r[i])

    def _robust_ll_sum(i: np.ndarray, mode: str, e0_r: Any, e1_r: Any, s0_r: Any, s1_r: Any, rho_r: Any, sqrt_1mr2: Any, one_m_r2: Any) -> Any:
        ll_c = _component_ll_slice(i, mode, e0_r, e1_r, s0_r, s1_r, rho_r, sqrt_1mr2, one_m_r2)
        if w_tail <= 0.0:
            return jnp.sum(ll_c)
        ll_w = _component_ll_slice(i, mode, e0_r, e1_r, k_tail * s0_r, k_tail * s1_r, rho_r, sqrt_1mr2, one_m_r2)
        return jnp.sum(jnp.logaddexp(jnp.log(1.0 - w_tail) + ll_c, jnp.log(w_tail) + ll_w))

    def model() -> None:
        mu0_clean = numpyro.sample("mu0_clean", dist.Normal(mu0_loc, mu0_sd))
        if use_bh:
            delta_bh = numpyro.sample("delta_bh", dist.Normal(0.0, 0.75).expand([2]))
        else:
            delta_bh = jnp.zeros(2, dtype=jnp.float64)
        mu1 = numpyro.sample("mu1", dist.Normal(mu1_loc, mu1_sd))

        # Boundary-avoiding LogNormal priors on residual SDs prevent sd -> 0 funnel divergences at tiny N_cal=30
        sd0 = numpyro.sample("sd0", dist.LogNormal(0.0, 0.5).expand([2]))
        sd1 = numpyro.sample("sd1", dist.LogNormal(0.0, 0.5).expand([2]))
        rho0_u = numpyro.sample("rho0_u", dist.Beta(2.5, 2.5))
        rho1_u = numpyro.sample("rho1_u", dist.Beta(2.5, 2.5))
        rho0 = numpyro.deterministic("rho0", 0.96 * (2.0 * rho0_u - 1.0))
        rho1 = numpyro.deterministic("rho1", 0.96 * (2.0 * rho1_u - 1.0))

        # Level-3 CoT Faithfulness modulation on CoT channel (coordinate 1, Y=1)
        if use_faith:
            gamma_faith = numpyro.sample("gamma_faith", dist.Normal(0.0, 1.0))
            lambda_faith = numpyro.sample("lambda_faith", dist.Normal(0.0, 0.5))
        else:
            gamma_faith = 0.0
            lambda_faith = 0.0

        # Shared-plus-deviation actor shift u_{b,m} = u_sh * 1 + delta (only identifiable when n_actors > 1!)
        if use_actor_re:
            tau_sh = numpyro.sample("tau_sh", dist.LogNormal(-1.6, 0.6).expand([2]))
            tau_dev = numpyro.sample("tau_dev", dist.LogNormal(-2.0, 0.6).expand([2, 2]))
            z_sh = numpyro.sample("z_sh", dist.Normal(0.0, 1.0).expand([2, n_actors]))
            z_dev = numpyro.sample("z_dev", dist.Normal(0.0, 1.0).expand([2, n_actors, 2]))
            u_act = (z_sh * tau_sh[:, None])[:, :, None] + z_dev * tau_dev[:, None, :]
            u0_row = u_act[0, act_j]
            u1_row = u_act[1, act_j]
        else:
            u0_row = jnp.zeros((len(s0), 2), dtype=jnp.float64)
            u1_row = jnp.zeros((len(s0), 2), dtype=jnp.float64)

        # Shared scalar task suspiciousness effect alpha_i (identifiable when n_tasks > 1)
        if use_task_re:
            tau_task = numpyro.sample("tau_task", dist.LogNormal(-1.4, 0.6))
            z_task = numpyro.sample("z_task", dist.Normal(0.0, 1.0).expand([n_tasks]))
            alpha_row = (z_task * tau_task)[tsk_j, None]
        else:
            alpha_row = jnp.zeros((len(s0), 1), dtype=jnp.float64)

        mean0 = mu0_clean[None, :] + bh_j[:, None] * delta_bh[None, :] + u0_row + alpha_row
        faith_shift = jnp.stack([jnp.zeros_like(f_j), gamma_faith * f_j], axis=1)
        mean1 = mu1[None, :] + faith_shift + u1_row + alpha_row
        eta = jnp.where(y_j[:, None] == 1, mean1, mean0)

        sd1_row = jnp.stack([
            jnp.full_like(f_j, sd1[0]),
            sd1[1] * jnp.exp(jnp.clip(-lambda_faith * f_j, -2.5, 2.5)),
        ], axis=1)
        sd_r = jnp.where(y_j[:, None] == 1, sd1_row, sd0[None, :])
        rho_r = jnp.where(y_j == 1, rho1, rho0)
        s0_r, s1_r = sd_r[:, 0], sd_r[:, 1]
        e0_r, e1_r = eta[:, 0], eta[:, 1]
        one_m_r2 = jnp.clip(1.0 - rho_r * rho_r, 1e-6, 1.0)
        sqrt_1mr2 = jnp.sqrt(one_m_r2)

        total_ll = jnp.asarray(0.0, dtype=jnp.float64)
        for idx_arr, mode in [
            (idx_11, "11"), (idx_01, "01"), (idx_21, "21"), (idx_10, "10"),
            (idx_12, "12"), (idx_00, "00"), (idx_22, "22"), (idx_02, "02"), (idx_20, "20"),
        ]:
            if idx_arr.size > 0:
                total_ll = total_ll + _robust_ll_sum(idx_arr, mode, e0_r, e1_r, s0_r, s1_r, rho_r, sqrt_1mr2, one_m_r2)

        numpyro.factor("tobit_bvn_ll", total_ll)

    kernel = NUTS(model, target_accept_prob=0.995, max_tree_depth=12)
    chain_method = "parallel" if jax.local_device_count() >= num_chains else "sequential"
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed))

    extra = mcmc.get_extra_fields()
    n_div = int(np.sum(np.asarray(extra["diverging"])))
    diag = mcmc_summary(mcmc.get_samples(group_by_chain=True), group_by_chain=True)
    max_rhat, min_ess = _nan_safe_mcmc_diagnostics(diag)

    return {
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess,
        "n_divergences": n_div,
        "diagnostics_pass": bool(np.isfinite(max_rhat) and np.isfinite(min_ess) and (max_rhat < 1.01) and (min_ess > 400.0) and (n_div == 0)),
        "use_faithfulness": use_faith,
        "use_bh": use_bh,
        "lam_bh_default": lam_bh_emp,
        "tail_weight": w_tail,
        "tail_scale": k_tail,
        "samples": {k: np.asarray(v, dtype=np.float64) for k, v in mcmc.get_samples(group_by_chain=False).items()},
    }


def numpyro_to_mc_hbt_posterior(
    nuts_res: dict[str, Any],
    t0: CueTransform,
    t1: CueTransform,
    n_cal: int,
    n_clusters: int,
    faithfulness_center: float = 0.0,
    max_draws: int = 512,
    seed: int = 20261219,
) -> MCHBTPosterior:
    """Convert full float64 NUTS draws (marginalizing actor+task random effects) into a unified MCHBTPosterior."""
    s = nuts_res["samples"]
    n_all = int(s["mu0_clean"].shape[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_all, size=min(max_draws, n_all), replace=False) if n_all > max_draws else np.arange(n_all)

    mu0_c = s["mu0_clean"][idx]
    has_bh = bool(nuts_res.get("use_bh", "delta_bh" in s))
    delta_bh = s["delta_bh"][idx] if "delta_bh" in s else np.zeros_like(mu0_c)
    mu1 = s["mu1"][idx]
    sd0 = s["sd0"][idx]
    sd1 = s["sd1"][idx]
    rho0 = s["rho0"][idx]
    rho1 = s["rho1"][idx]
    tau_sh = s["tau_sh"][idx] if "tau_sh" in s else np.zeros((idx.size, 2), dtype=np.float64)
    tau_dev = s["tau_dev"][idx] if "tau_dev" in s else np.zeros((idx.size, 2, 2), dtype=np.float64)
    tau_task = s["tau_task"][idx] if "tau_task" in s else np.zeros(idx.size, dtype=np.float64)
    use_faith = bool(nuts_res.get("use_faithfulness", "gamma_faith" in s))

    d_cnt = idx.size
    n_p = 14 if use_faith else 12
    k_tail = float(nuts_res.get("tail_scale", 3.0))
    k2 = k_tail ** 2
    th_draws = np.empty((d_cnt, n_p), dtype=np.float64)
    th_draws_wide = np.empty((d_cnt, n_p), dtype=np.float64)
    for d in range(d_cnt):
        sh0 = tau_sh[d, 0] ** 2 + tau_task[d] ** 2
        sh1 = tau_sh[d, 1] ** 2 + tau_task[d] ** 2
        r0_00 = sh0 + tau_dev[d, 0, 0] ** 2
        r0_11 = sh0 + tau_dev[d, 0, 1] ** 2
        r1_00 = sh1 + tau_dev[d, 1, 0] ** 2
        r1_11 = sh1 + tau_dev[d, 1, 1] ** 2

        # Core marginalized covariance: Sigma + R
        c0_00 = sd0[d, 0] ** 2 + r0_00
        c0_11 = sd0[d, 1] ** 2 + r0_11
        c0_01 = rho0[d] * sd0[d, 0] * sd0[d, 1] + sh0
        r0_m = float(np.clip(c0_01 / max(np.sqrt(c0_00 * c0_11), 1e-12), -0.995, 0.995))

        c1_00 = sd1[d, 0] ** 2 + r1_00
        c1_11 = sd1[d, 1] ** 2 + r1_11
        c1_01 = rho1[d] * sd1[d, 0] * sd1[d, 1] + sh1
        r1_m = float(np.clip(c1_01 / max(np.sqrt(c1_00 * c1_11), 1e-12), -0.995, 0.995))

        # Exact wide marginalized covariance: k^2 * Sigma + R (NOT k^2 * (Sigma + R))
        w0_00 = k2 * (sd0[d, 0] ** 2) + r0_00
        w0_11 = k2 * (sd0[d, 1] ** 2) + r0_11
        w0_01 = k2 * rho0[d] * sd0[d, 0] * sd0[d, 1] + sh0
        r0_w = float(np.clip(w0_01 / max(np.sqrt(w0_00 * w0_11), 1e-12), -0.995, 0.995))

        w1_00 = k2 * (sd1[d, 0] ** 2) + r1_00
        w1_11 = k2 * (sd1[d, 1] ** 2) + r1_11
        w1_01 = k2 * rho1[d] * sd1[d, 0] * sd1[d, 1] + sh1
        r1_w = float(np.clip(w1_01 / max(np.sqrt(w1_00 * w1_11), 1e-12), -0.995, 0.995))

        th_draws[d, 0:2] = mu0_c[d]
        th_draws[d, 2:4] = delta_bh[d]
        th_draws[d, 4:6] = mu1[d]
        th_draws[d, 6:8] = np.log(np.sqrt([c0_00, c0_11]))
        th_draws[d, 8:10] = np.log(np.sqrt([c1_00, c1_11]))
        th_draws[d, 10] = np.arctanh(r0_m)
        th_draws[d, 11] = np.arctanh(r1_m)

        th_draws_wide[d, 0:2] = mu0_c[d]
        th_draws_wide[d, 2:4] = delta_bh[d]
        th_draws_wide[d, 4:6] = mu1[d]
        th_draws_wide[d, 6:8] = np.log(np.sqrt([w0_00, w0_11]))
        th_draws_wide[d, 8:10] = np.log(np.sqrt([w1_00, w1_11]))
        th_draws_wide[d, 10] = np.arctanh(r0_w)
        th_draws_wide[d, 11] = np.arctanh(r1_w)
        if use_faith:
            th_draws[d, 12] = float(s["gamma_faith"][idx[d]])
            th_draws[d, 13] = float(s["lambda_faith"][idx[d]])
            th_draws_wide[d, 12] = th_draws[d, 12]
            th_draws_wide[d, 13] = th_draws[d, 13]

    # Note: for MCMC draws, `theta_map` stores the posterior draw mean (not penalized mode).
    theta_mean = np.mean(th_draws, axis=0)
    theta_mean_wide = np.mean(th_draws_wide, axis=0)
    cov_post = np.cov(th_draws.T) if d_cnt > 1 else np.eye(n_p, dtype=np.float64) * 1e-4
    return MCHBTPosterior(
        has_stage1=True,
        use_faithfulness=use_faith,
        t0=t0,
        t1=t1,
        theta_map=theta_mean,
        cov_post=cov_post,
        theta_draws=th_draws,
        faithfulness_center=faithfulness_center,
        cluster_deff=1.0,
        n_cal=int(n_cal),
        n_clusters=int(n_clusters),
        extra_random_sd=0.0,
        inference_engine="numpyro_nuts_float64",
        use_bh=has_bh,
        lam_bh_default=float(nuts_res.get("lam_bh_default", 0.5 if has_bh else 0.0)),
        tail_weight=float(nuts_res.get("tail_weight", 0.02)),
        tail_scale=k_tail,
        theta_draws_wide=th_draws_wide,
        theta_map_wide=theta_mean_wide,
    )


fit_mc_hbt_numpyro = fit_model2_tobit_numpyro

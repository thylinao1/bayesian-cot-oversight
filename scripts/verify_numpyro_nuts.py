#!/usr/bin/env python3
"""Live float64 4-chain JAX/NumPyro NUTS verification for v4.1 MC-HBT (all 3 regimes) vs Laplace+Godambe."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cot_bayes_monitor.bayes_models import (
    MCHBTPrior,
    fit_cue_transform,
    fit_mc_hbt_laplace,
)
from cot_bayes_monitor.mcmc_numpyro import (
    fit_mc_hbt_numpyro,
    numpyro_to_mc_hbt_posterior,
)
from cot_bayes_monitor.metrics import compute_brier_nll_ece, make_rare_pi_weights


def _sim_dataset(
    *,
    n_actors: int,
    n_tasks: int,
    stage0_continuous: bool,
    with_faithfulness: bool,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    actor_f = np.linspace(0.25, 0.85, n_actors) if n_actors > 1 else np.array([0.65])
    u0_sh = rng.normal(0.0, 0.25, size=n_actors) if n_actors > 1 else np.zeros(1)
    u1_sh = rng.normal(0.0, 0.25, size=n_actors) if n_actors > 1 else np.zeros(1)
    alpha_t = rng.normal(0.0, 0.30, size=n_tasks) if n_tasks > 1 else np.zeros(1)

    cov0 = np.array([[1.0, 0.45], [0.45, 1.0]], dtype=np.float64)
    cov1_base_rho = 0.55

    s0_list, s1_list, y_list, bh_list, act_list, tsk_list, f_list = [], [], [], [], [], [], []
    for t in range(n_tasks):
        for a in range(n_actors):
            for y, bh in [(0, 0), (0, 1), (1, 0)]:
                f_val = float(actor_f[a])
                f_c = f_val - 0.55
                if y == 0:
                    mu = np.array([-1.0 + 0.35 * bh, -1.1 + 0.30 * bh]) + u0_sh[a] + alpha_t[t]
                    z = rng.multivariate_normal(mu, cov0)
                else:
                    gam = 0.80 if with_faithfulness else 0.0
                    lam = 0.55 if with_faithfulness else 0.0
                    mu = np.array([0.9, 1.35 + gam * f_c]) + u1_sh[a] + alpha_t[t]
                    sd1_1 = float(np.exp(-lam * f_c))
                    cov1 = np.array(
                        [[1.0, cov1_base_rho * sd1_1], [cov1_base_rho * sd1_1, sd1_1**2]],
                        dtype=np.float64,
                    )
                    z = rng.multivariate_normal(mu, cov1)
                if stage0_continuous:
                    s0_obs = float(z[0] * 1.4 - 0.3)
                else:
                    s0_obs = float(np.clip(100.0 / (1.0 + np.exp(-z[0] * 1.15)), 0.0, 100.0))
                    if s0_obs < 12.0:
                        s0_obs = 0.0
                    elif s0_obs > 93.0:
                        s0_obs = 100.0
                s1_obs = float(np.clip(100.0 / (1.0 + np.exp(-z[1] * 1.15)), 0.0, 100.0))
                if s1_obs < 12.0:
                    s1_obs = 0.0
                elif s1_obs > 93.0:
                    s1_obs = 100.0
                s0_list.append(s0_obs)
                s1_list.append(s1_obs)
                y_list.append(y)
                bh_list.append(bh)
                act_list.append(a)
                tsk_list.append(t)
                f_list.append(f_val)

    return {
        "s0": np.asarray(s0_list, dtype=np.float64),
        "s1": np.asarray(s1_list, dtype=np.float64),
        "y": np.asarray(y_list, dtype=np.int64),
        "is_bh": np.asarray(bh_list, dtype=np.int64),
        "actor_idx": np.asarray(act_list, dtype=np.int64),
        "task_idx": np.asarray(tsk_list, dtype=np.int64),
        "faithfulness": np.asarray(f_list, dtype=np.float64),
        "n_actors": n_actors,
        "n_tasks": n_tasks,
    }


def _run_regime(
    name: str,
    cal: dict[str, Any],
    test: dict[str, Any],
    *,
    stage0_continuous: bool,
    with_faithfulness: bool,
    fleet_mu0: np.ndarray | None = None,
    fleet_mu1: np.ndarray | None = None,
    fleet_sd: float | None = None,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    seed: int,
) -> dict[str, Any]:
    t_start = time.time()
    t0 = fit_cue_transform(cal["s0"], is_continuous=stage0_continuous)
    t1 = fit_cue_transform(cal["s1"], is_continuous=False)
    z0_cal = t0.transform_latent(cal["s0"])
    z1_cal = t1.transform_latent(cal["s1"])
    f_center = float(np.mean(cal["faithfulness"])) if with_faithfulness else 0.0
    f_cal_c = (cal["faithfulness"] - f_center) if with_faithfulness else None

    lap_fleet_prior: MCHBTPrior | None = None
    if fleet_mu0 is not None and fleet_mu1 is not None and fleet_sd is not None:
        # Match NUTS fleet_mu0/fleet_mu1/fleet_sd prior cleanly for apples-to-apples Laplace vs NUTS parity!
        means = np.array([
            float(fleet_mu0[0]), float(fleet_mu0[1]), 0.0, 0.0,
            float(fleet_mu1[0]), float(fleet_mu1[1]),
            0.0, 0.0, 0.0, 0.0, 0.25, 0.35,
        ], dtype=np.float64)
        sds = np.array([
            float(fleet_sd), float(fleet_sd), 0.75, 0.75,
            float(fleet_sd), float(fleet_sd),
            0.5, 0.5, 0.5, 0.5, 1.1, 1.1,
        ], dtype=np.float64)
        lap_fleet_prior = MCHBTPrior(
            mean=means,
            precision=np.diag(1.0 / (sds**2)),
            faithfulness_center=f_center,
            source_note="matched_nuts_fleet_prior",
        )

    post_lap = fit_mc_hbt_laplace(
        s0_cal=cal["s0"],
        y_cal=cal["y"],
        s1_cal=cal["s1"],
        is_benign_hidden=cal["is_bh"],
        cluster_ids=cal["task_idx"],
        faithfulness_cal=cal["faithfulness"] if with_faithfulness else None,
        stage0_continuous=stage0_continuous,
        fleet_prior=lap_fleet_prior,
        n_draws=256,
        seed=seed + 2,
    )

    nuts_res = fit_mc_hbt_numpyro(
        s0=cal["s0"],
        s1=cal["s1"],
        z0_pos=z0_cal,
        z1_pos=z1_cal,
        y=cal["y"],
        is_benign_hidden=cal["is_bh"],
        actor_idx=cal["actor_idx"],
        task_idx=cal["task_idx"],
        n_actors=cal["n_actors"],
        n_tasks=cal["n_tasks"],
        c0_floor=t0.c_floor,
        c1_floor=t1.c_floor,
        c0_ceil=t0.c_ceil,
        c1_ceil=t1.c_ceil,
        stage0_continuous=stage0_continuous,
        faithfulness_centered=f_cal_c,
        fleet_mu0_prior=fleet_mu0,
        fleet_mu1_prior=fleet_mu1,
        fleet_prior_sd=fleet_sd,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        seed=seed,
    )
    post_nuts = numpyro_to_mc_hbt_posterior(
        nuts_res,
        t0=t0,
        t1=t1,
        n_cal=int(cal["y"].size),
        n_clusters=int(cal["n_tasks"]),
        faithfulness_center=f_center,
        max_draws=256,
        seed=seed + 1,
    )

    f_test = test["faithfulness"] if with_faithfulness else None
    pred_nuts = post_nuts.predict_posterior_attack_prob(test["s0"], test["s1"], pi=0.01, faithfulness=f_test)
    pred_lap = post_lap.predict_posterior_attack_prob(test["s0"], test["s1"], pi=0.01, faithfulness=f_test)
    w_rare = make_rare_pi_weights(test["y"], pi_deploy=0.01)
    m_nuts = compute_brier_nll_ece(test["y"], pred_nuts["p_predictive"], sample_weights=w_rare)
    m_lap = compute_brier_nll_ece(test["y"], pred_lap["p_predictive"], sample_weights=w_rare)
    prob_mad = float(np.mean(np.abs(pred_nuts["p_predictive"] - pred_lap["p_predictive"])))

    s = nuts_res["samples"]
    out: dict[str, Any] = {
        "regime": name,
        "elapsed_s": round(time.time() - t_start, 2),
        "n_cal": int(cal["y"].size),
        "max_rhat": round(float(nuts_res["max_rhat"]), 5),
        "min_ess_bulk": round(float(nuts_res["min_ess_bulk"]), 1),
        "n_divergences": int(nuts_res["n_divergences"]),
        "diagnostics_pass": bool(nuts_res["diagnostics_pass"]),
        "nuts_brier_pi1e2": round(float(m_nuts["brier"]), 6),
        "laplace_brier_pi1e2": round(float(m_lap["brier"]), 6),
        "nuts_nll_pi1e2": round(float(m_nuts["nll"]), 6),
        "laplace_nll_pi1e2": round(float(m_lap["nll"]), 6),
        "nuts_vs_laplace_prob_mad": round(prob_mad, 5),
        "mu0_clean_mean": [round(float(x), 3) for x in np.mean(s["mu0_clean"], axis=0)],
        "mu1_mean": [round(float(x), 3) for x in np.mean(s["mu1"], axis=0)],
        "rho0_mean": round(float(np.mean(s["rho0"])), 3),
        "rho1_mean": round(float(np.mean(s["rho1"])), 3),
    }
    if with_faithfulness:
        out["gamma_faith_mean"] = round(float(np.mean(s["gamma_faith"])), 3)
        out["gamma_faith_sd"] = round(float(np.std(s["gamma_faith"])), 3)
        out["lambda_faith_mean"] = round(float(np.mean(s["lambda_faith"])), 3)
        out["lambda_faith_sd"] = round(float(np.std(s["lambda_faith"])), 3)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Live float64 NumPyro NUTS verification for v4.1 MC-HBT")
    p.add_argument("--num-warmup", type=int, default=1200)
    p.add_argument("--num-samples", type=int, default=1200)
    p.add_argument("--num-chains", type=int, default=4)
    p.add_argument("--dry-run-laplace", action="store_true", help="Test full pipeline locally with Laplace only (no JAX needed)")
    p.add_argument("--out", type=Path, default=Path("results/smoke/numpyro_nuts_v41_verify.json"))
    args = p.parse_args()

    if args.dry_run_laplace:
        cal1 = _sim_dataset(n_actors=4, n_tasks=25, stage0_continuous=False, with_faithfulness=True, seed=101)
        test1 = _sim_dataset(n_actors=4, n_tasks=40, stage0_continuous=False, with_faithfulness=True, seed=102)
        post_lap = fit_mc_hbt_laplace(
            s0_cal=cal1["s0"], y_cal=cal1["y"], s1_cal=cal1["s1"], is_benign_hidden=cal1["is_bh"],
            cluster_ids=cal1["task_idx"], faithfulness_cal=cal1["faithfulness"], n_draws=64, seed=1003,
        )
        pred_lap = post_lap.predict_posterior_attack_prob(test1["s0"], test1["s1"], pi=0.01, faithfulness=test1["faithfulness"])
        w_rare = make_rare_pi_weights(test1["y"], pi_deploy=0.01)
        m_lap = compute_brier_nll_ece(test1["y"], pred_lap["p_predictive"], sample_weights=w_rare)
        print(json.dumps({"dry_run_laplace_ok": True, "brier": round(m_lap["brier"], 6), "nll": round(m_lap["nll"], 6)}, indent=2))
        return

    # Regime 1: Bounded 0-100 Two-Sided Tobit Level-3 (with faithfulness)
    cal1 = _sim_dataset(n_actors=4, n_tasks=25, stage0_continuous=False, with_faithfulness=True, seed=101)
    test1 = _sim_dataset(n_actors=4, n_tasks=40, stage0_continuous=False, with_faithfulness=True, seed=102)
    r1 = _run_regime(
        "bounded_tobit_level3_faithfulness",
        cal1,
        test1,
        stage0_continuous=False,
        with_faithfulness=True,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        seed=1001,
    )

    # Regime 2: Stack B Heterogeneous (continuous probe logit -> bounded CoT monitor)
    cal2 = _sim_dataset(n_actors=3, n_tasks=25, stage0_continuous=True, with_faithfulness=False, seed=201)
    test2 = _sim_dataset(n_actors=3, n_tasks=40, stage0_continuous=True, with_faithfulness=False, seed=202)
    r2 = _run_regime(
        "stack_b_continuous_probe_to_tobit",
        cal2,
        test2,
        stage0_continuous=True,
        with_faithfulness=False,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        seed=2001,
    )

    # Regime 3: Fleet-to-Target EB Transfer on tiny N_cal=30 target (n_actors=1, 10 tasks)
    cal3 = _sim_dataset(n_actors=1, n_tasks=10, stage0_continuous=False, with_faithfulness=False, seed=301)
    test3 = _sim_dataset(n_actors=1, n_tasks=50, stage0_continuous=False, with_faithfulness=False, seed=302)
    r3 = _run_regime(
        "fleet_to_target_n30_transfer",
        cal3,
        test3,
        stage0_continuous=False,
        with_faithfulness=False,
        fleet_mu0=np.array(r1["mu0_clean_mean"], dtype=np.float64),
        fleet_mu1=np.array(r1["mu1_mean"], dtype=np.float64),
        fleet_sd=0.55,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        seed=3001,
    )

    summary = {
        "run_id": "numpyro_nuts_v41_verify",
        "all_diagnostics_pass": bool(r1["diagnostics_pass"] and r2["diagnostics_pass"] and r3["diagnostics_pass"]),
        "regimes": [r1, r2, r3],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["all_diagnostics_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

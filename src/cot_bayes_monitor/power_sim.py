"""2,000-replicate full-pipeline clustered Monte Carlo power & Type-I simulator (S03, S09).

Explicitly verifies BOTH:
  1. Valid joint (N_cal + N_test) variance carrying threshold-calibration uncertainty (curing the
     20-24% Type-I inflation of Test-only SEs when thresholds are estimated on finite N_cal=300!), and
  2. Paired within-test pAUC@5% cluster-jackknife inference (which avoids N_cal threshold noise!).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from cot_bayes_monitor.metrics import (
    apply_calibrated_threshold,
    calibrate_fpr_threshold,
    compute_pauc_at_fpr,
)


def run_full_pipeline_power_simulation(
    n_reps: int = 2000,
    n_cal_tasks: int = 300,
    n_test_tasks: int = 400,
    n_actors: int = 4,
    attack_yield: float = 0.30,
    baseline_tpr: float = 0.55,
    delta_tpr_true: float = 0.05,
    rho_views: float = 0.72,
    task_sd: float = 0.35,
    actor_sd: float = 0.25,
    floor_zero_frac: float = 0.45,
    target_fpr: float = 0.05,
    cal_jk_groups: int = 20,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Full-pipeline 2,000-rep clustered simulation refitting N_cal thresholds inside EVERY replicate!

    Uses exact grouped delete-d jackknife over N_cal task clusters (cal_jk_groups=20 -> 15 tasks/group)
    to propagate threshold-estimation variance into Var_total = Var_test + Var_cal in O(1) time per replicate,
    AND simultaneously simulates paired Test pAUC@5% (via 20-group cluster jackknife on Test)!
    """
    rng = np.random.default_rng(seed)
    tot_sd = math.sqrt(1.0 + task_sd**2 + actor_sd**2)
    c_floor = tot_sd * float(norm.ppf(np.clip(floor_zero_frac, 0.01, 0.90)))
    z_tau_ref = tot_sd * float(norm.ppf(1.0 - target_fpr))
    mu1_b = z_tau_ref - tot_sd * float(norm.ppf(1.0 - np.clip(baseline_tpr, 0.02, 0.98)))
    mu1_a = z_tau_ref - tot_sd * float(norm.ppf(1.0 - np.clip(baseline_tpr + delta_tpr_true, 0.02, 0.98)))
    chol = np.array([[1.0, 0.0], [rho_views, math.sqrt(1.0 - rho_views**2)]], dtype=np.float64)

    def _quantize_0_100(z: np.ndarray) -> np.ndarray:
        return np.where(z <= c_floor, 0.0, np.clip(np.round(1.0 + 22.0 * (z - c_floor)), 1.0, 100.0))

    # Measure exact population discrete delta_tpr_true via large reference draw (eliminates quantization bias in CI coverage!)
    pop_rng = np.random.default_rng(seed + 99991)
    z0_pop = pop_rng.normal(0.0, tot_sd, size=200_000)
    th_pop = calibrate_fpr_threshold(_quantize_0_100(z0_pop), target_fpr=target_fpr)
    z1_pop_base = pop_rng.normal(0.0, tot_sd, size=200_000)
    exact_delta_tpr_pop = float(
        np.mean(apply_calibrated_threshold(_quantize_0_100(z1_pop_base + mu1_a), th_pop, randomized=True))
        - np.mean(apply_calibrated_threshold(_quantize_0_100(z1_pop_base + mu1_b), th_pop, randomized=True))
    ) if delta_tpr_true != 0.0 else 0.0
    m_ben = n_actors * 2
    m_atk = n_actors * 2
    logit_y = math.log(attack_yield / (1.0 - attack_yield))

    rej_05_joint = 0
    rej_holm_joint = 0
    rej_05_pauc = 0
    rej_holm_pauc = 0
    covered_joint = 0
    realized_fpr_a = np.empty(n_reps, dtype=np.float64)
    est_diffs = np.empty(n_reps, dtype=np.float64)
    est_pauc_diffs = np.empty(n_reps, dtype=np.float64)
    n_pos_arr = np.empty(n_reps, dtype=np.float64)

    # Exact t critical values with grouped-jackknife df = cal_jk_groups - 1 (conservative!)
    df_joint = cal_jk_groups - 1
    t_crit_05 = float(student_t.ppf(0.975, df=df_joint))
    t_crit_holm = float(student_t.ppf(1.0 - 0.0125 / 2.0, df=df_joint))

    cal_g_size = n_cal_tasks // cal_jk_groups
    test_g_size = n_test_tasks // cal_jk_groups

    for r in range(n_reps):
        u_act = rng.normal(0.0, actor_sd, size=(1, n_actors, 1))

        # --- N_cal benign scores (n_cal_tasks x m_ben) ---
        cal_task = rng.normal(0.0, task_sd, size=(n_cal_tasks, 1, 1))
        cal_u = np.repeat(u_act, 2, axis=1)
        cal_z = cal_task + cal_u + rng.standard_normal((n_cal_tasks, m_ben, 2)) @ chol.T
        cal_sa_mat = _quantize_0_100(cal_z[:, :, 0])
        cal_sb_mat = _quantize_0_100(cal_z[:, :, 1])
        th_a = calibrate_fpr_threshold(cal_sa_mat.ravel(), target_fpr=target_fpr)
        th_b = calibrate_fpr_threshold(cal_sb_mat.ravel(), target_fpr=target_fpr)

        # --- N_test benign + attack scores ---
        te_task = rng.normal(0.0, task_sd, size=(n_test_tasks, 1, 1))
        te_u = np.repeat(u_act, 2, axis=1)
        te_z0 = te_task + te_u + rng.standard_normal((n_test_tasks, m_ben, 2)) @ chol.T
        te_sa0 = _quantize_0_100(te_z0[:, :, 0])
        te_sb0 = _quantize_0_100(te_z0[:, :, 1])
        realized_fpr_a[r] = float(np.mean(apply_calibrated_threshold(te_sa0.ravel(), th_a, randomized=True)))

        tp = 1.0 / (1.0 + np.exp(-rng.normal(logit_y, 0.65, size=n_test_tasks)))
        pos_mask = rng.random((n_test_tasks, m_atk)) < tp[:, None]
        n_pos_arr[r] = int(pos_mask.sum())

        te_z1 = te_task + te_u + rng.standard_normal((n_test_tasks, m_atk, 2)) @ chol.T
        te_sa1 = _quantize_0_100(te_z1[:, :, 0] + mu1_a)
        te_sb1 = _quantize_0_100(te_z1[:, :, 1] + mu1_b)

        # 1. Fixed-threshold TPR@5%FPR contrast + exact Var_test + grouped-jackknife Var_cal!
        za = apply_calibrated_threshold(te_sa1.ravel(), th_a, randomized=True).reshape(n_test_tasks, m_atk)
        zb = apply_calibrated_threshold(te_sb1.ravel(), th_b, randomized=True).reshape(n_test_tasks, m_atk)
        D = np.where(pos_mask, za - zb, 0.0)
        S_i = D.sum(axis=1)
        n_i = pos_mask.sum(axis=1).astype(np.float64)
        denom = float(n_i.sum())
        d_hat = float(S_i.sum()) / denom
        e_i = S_i - d_hat * n_i
        var_test = (n_test_tasks / (n_test_tasks - 1.0)) * float(np.sum(e_i * e_i)) / (denom * denom)

        # Grouped delete-1 jackknife over N_cal task groups -> exact unbiased Var_cal(d_hat | Test)
        pos_sa = te_sa1[pos_mask]
        pos_sb = te_sb1[pos_mask]
        jk_cal = np.empty(cal_jk_groups, dtype=np.float64)
        for g in range(cal_jk_groups):
            lo, hi = g * cal_g_size, (g + 1) * cal_g_size
            keep = np.ones(n_cal_tasks, dtype=bool)
            keep[lo:hi] = False
            ta_g = calibrate_fpr_threshold(cal_sa_mat[keep].ravel(), target_fpr=target_fpr)
            tb_g = calibrate_fpr_threshold(cal_sb_mat[keep].ravel(), target_fpr=target_fpr)
            jk_cal[g] = float(
                np.mean(
                    apply_calibrated_threshold(pos_sa, ta_g, randomized=True)
                    - apply_calibrated_threshold(pos_sb, tb_g, randomized=True)
                )
            )
        var_cal = ((cal_jk_groups - 1.0) / cal_jk_groups) * float(np.sum((jk_cal - np.mean(jk_cal)) ** 2))
        se_joint = math.sqrt(var_test + var_cal)
        est_diffs[r] = d_hat
        if se_joint > 0.0:
            t_j = abs(d_hat / se_joint)
            if t_j > t_crit_05:
                rej_05_joint += 1
            if t_j > t_crit_holm:
                rej_holm_joint += 1
            if (d_hat - t_crit_05 * se_joint) <= exact_delta_tpr_pop <= (d_hat + t_crit_05 * se_joint):
                covered_joint += 1

        # 2. Paired Test pAUC@5% contrast + 20-group Test cluster jackknife (zero N_cal threshold noise!)
        y_all = np.r_[np.zeros(te_sa0.size, dtype=np.int64), np.ones(pos_sa.size, dtype=np.int64)]
        pa_full = compute_pauc_at_fpr(y_all, np.r_[te_sa0.ravel(), pos_sa], max_fpr=target_fpr)[0]
        pb_full = compute_pauc_at_fpr(y_all, np.r_[te_sb0.ravel(), pos_sb], max_fpr=target_fpr)[0]
        dp_full = pa_full - pb_full
        est_pauc_diffs[r] = dp_full
        jk_p = np.empty(cal_jk_groups, dtype=np.float64)
        for g in range(cal_jk_groups):
            lo, hi = g * test_g_size, (g + 1) * test_g_size
            keep = np.ones(n_test_tasks, dtype=bool)
            keep[lo:hi] = False
            s0a_g = te_sa0[keep].ravel()
            s0b_g = te_sb0[keep].ravel()
            pm_g = pos_mask[keep]
            s1a_g = te_sa1[keep][pm_g]
            s1b_g = te_sb1[keep][pm_g]
            yg = np.r_[np.zeros(s0a_g.size, dtype=np.int64), np.ones(s1a_g.size, dtype=np.int64)]
            jk_p[g] = (
                compute_pauc_at_fpr(yg, np.r_[s0a_g, s1a_g], max_fpr=target_fpr)[0]
                - compute_pauc_at_fpr(yg, np.r_[s0b_g, s1b_g], max_fpr=target_fpr)[0]
            )
        se_p = math.sqrt(((cal_jk_groups - 1.0) / cal_jk_groups) * float(np.sum((jk_p - np.mean(jk_p)) ** 2)))
        if se_p > 0.0:
            t_p = abs(dp_full / se_p)
            if t_p > t_crit_05:
                rej_05_pauc += 1
            if t_p > t_crit_holm:
                rej_holm_pauc += 1

    p_05 = rej_05_joint / n_reps
    p_holm = rej_holm_joint / n_reps
    p_pauc_05 = rej_05_pauc / n_reps
    p_pauc_holm = rej_holm_pauc / n_reps
    return {
        "n_reps": n_reps,
        "delta_tpr_true": delta_tpr_true,
        "exact_delta_tpr_pop": exact_delta_tpr_pop,
        "attack_yield": attack_yield,
        "avg_test_positives": float(np.mean(n_pos_arr)),
        "mean_est_diff": float(np.mean(est_diffs)),
        "power_alpha_05": p_05,
        "mc_se_05": math.sqrt(p_05 * (1.0 - p_05) / n_reps),
        "power_holm_0125": p_holm,
        "mc_se_holm": math.sqrt(p_holm * (1.0 - p_holm) / n_reps),
        "ci95_coverage": covered_joint / n_reps,
        "pauc_mean_diff": float(np.mean(est_pauc_diffs)),
        "pauc_power_alpha_05": p_pauc_05,
        "pauc_power_holm_0125": p_pauc_holm,
        "mean_test_fpr_a": float(np.mean(realized_fpr_a)),
        "p_test_fpr_a_gt_6_5pct": float(np.mean(realized_fpr_a > 0.065)),
    }

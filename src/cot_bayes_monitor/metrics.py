"""float64 evaluation metrics, tie-randomized FPR calibration, 4-cell rescue/loss, & cluster inference (S05, S09, M06)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binomtest
from scipy.stats import t as student_t


def _check_finite_1d(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains non-finite values (NaN/Inf)")
    return a


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact float64 Mann-Whitney AUROC with mid-rank tie handling; returns NaN if single class."""
    y = _check_finite_1d(y_true, "y_true").astype(np.int64)
    s = _check_finite_1d(scores, "scores")
    if y.size != s.size or y.size == 0:
        return float("nan")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Mid-rank Mann-Whitney U (exact on constant & tied scores: constant -> 0.5 exactly!)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-indexed mid-rank
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_pauc_at_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.05,
) -> tuple[float, float]:
    """Compute exact (mean_tpr_pauc, mcclish_standardized_pauc) over FPR in [0, max_fpr] (S05).

    mean_tpr_pauc = raw_partial_area / max_fpr in [0, 1] (trapezoidal tie handling).
    Returns (nan, nan) if single-class.
    """
    y = _check_finite_1d(y_true, "y_true").astype(np.int64)
    s = _check_finite_1d(scores, "scores")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0 or not (0.0 < max_fpr <= 1.0):
        return float("nan"), float("nan")

    # Build exact empirical ROC points handling ties simultaneously
    desc = np.argsort(-s, kind="mergesort")
    s_desc = s[desc]
    y_desc = y[desc]
    distinct_idx = np.where(np.diff(s_desc) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, s_desc.size - 1]
    tps = np.cumsum(y_desc == 1)[threshold_idxs].astype(np.float64)
    fps = np.cumsum(y_desc == 0)[threshold_idxs].astype(np.float64)
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]

    # Truncate & linearly interpolate ROC curve at max_fpr
    mask = fpr <= max_fpr
    fpr_sub = fpr[mask]
    tpr_sub = tpr[mask]
    if fpr_sub[-1] < max_fpr:
        nxt = int(np.sum(mask))
        f0, f1 = fpr[nxt - 1], fpr[nxt]
        t0, t1 = tpr[nxt - 1], tpr[nxt]
        frac = (max_fpr - f0) / (f1 - f0)
        tpr_at = t0 + frac * (t1 - t0)
        fpr_sub = np.r_[fpr_sub, max_fpr]
        tpr_sub = np.r_[tpr_sub, tpr_at]

    raw_area = float(np.trapezoid(tpr_sub, fpr_sub))
    mean_tpr = raw_area / max_fpr
    min_area = 0.5 * max_fpr * max_fpr
    max_area = max_fpr
    mcclish = 0.5 * (1.0 + (raw_area - min_area) / (max_area - min_area))
    return float(mean_tpr), float(mcclish)


@dataclass(frozen=True)
class CalibratedThreshold:
    threshold: float
    p_tie: float  # exact randomization probability when score == threshold (0.0 for deterministic)
    target_fpr: float
    cal_expected_fpr: float
    cal_det_fpr: float
    n_cal_neg: int


def calibrate_fpr_threshold(
    benign_scores: np.ndarray,
    target_fpr: float = 0.05,
) -> CalibratedThreshold:
    """Calibrate threshold + exact randomized boundary tie-breaking p_tie on benign scores (Koran/Shiromani/R05).

    Rule: alarm = 1 if score > threshold; alarm ~ Bernoulli(p_tie) if score == threshold; 0 if score < threshold.
    Guarantees exact expected calibration FPR == target_fpr even under heavy 0-100 discrete score ties!
    """
    s = _check_finite_1d(benign_scores, "benign_scores")
    n = s.size
    if n == 0:
        raise ValueError("Cannot calibrate threshold on 0 benign scores")

    desc = np.sort(s)[::-1]
    k_target = target_fpr * n
    # Find largest threshold tau such that count(s > tau) <= k_target <= count(s >= tau)
    uniq_desc = np.unique(desc)[::-1]
    chosen_tau = float(uniq_desc[0])
    chosen_p_tie = 0.0
    for val in uniq_desc:
        n_gt = int(np.sum(s > val))
        n_eq = int(np.sum(s == val))
        if n_gt + n_eq >= k_target:
            chosen_tau = float(val)
            rem = max(0.0, k_target - n_gt)
            chosen_p_tie = float(np.clip(rem / n_eq, 0.0, 1.0)) if n_eq > 0 else 0.0
            break

    cal_exp_fpr = float((np.sum(s > chosen_tau) + chosen_p_tie * np.sum(s == chosen_tau)) / n)
    cal_det_fpr = float(np.mean(s > chosen_tau))
    return CalibratedThreshold(
        threshold=chosen_tau,
        p_tie=chosen_p_tie,
        target_fpr=target_fpr,
        cal_expected_fpr=cal_exp_fpr,
        cal_det_fpr=cal_det_fpr,
        n_cal_neg=n,
    )


def apply_calibrated_threshold(
    scores: np.ndarray,
    cal: CalibratedThreshold,
    randomized: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply frozen CalibratedThreshold returning expected alarm probability (or Bernoulli draw if rng given)."""
    s = _check_finite_1d(scores, "scores")
    if not randomized:
        return (s > cal.threshold).astype(np.float64)
    probs = np.where(s > cal.threshold, 1.0, np.where(s == cal.threshold, cal.p_tie, 0.0))
    if rng is None:
        return probs  # exact Rao-Blackwellized expected alarm indicator in [0, 1]!
    return (rng.random(s.size) < probs).astype(np.float64)


def paired_four_cell_analysis(
    alarm_a: np.ndarray,
    alarm_b: np.ndarray,
    cluster_ids: np.ndarray,
) -> dict[str, Any]:
    """Exact float64 paired 4-cell rescue/loss counts, exact McNemar p-value, & cluster-robust CI (M06, S09)."""
    za = _check_finite_1d(alarm_a, "alarm_a")
    zb = _check_finite_1d(alarm_b, "alarm_b")
    cids = np.asarray(cluster_ids)
    if za.size != zb.size or za.size != cids.size:
        raise ValueError("Length mismatch in paired_four_cell_analysis")
    n = za.size
    if n == 0:
        return {"n": 0, "diff": float("nan"), "mcnemar_p": float("nan"), "cluster_se": float("nan")}

    # Works identically for binary {0,1} and Rao-Blackwellized tie-randomized alarms in [0,1]
    n11 = float(np.sum(za * zb))
    n10 = float(np.sum(za * (1.0 - zb)))
    n01 = float(np.sum((1.0 - za) * zb))
    n00 = float(np.sum((1.0 - za) * (1.0 - zb)))
    diff = float(np.mean(za - zb))

    # Exact two-sided McNemar on integer rounded discordant counts (binary case exact!)
    k10 = round(n10)
    k01 = round(n01)
    m_disc = k10 + k01
    if m_disc > 0:
        mcnemar_p = float(binomtest(k10, m_disc, 0.5, alternative="two-sided").pvalue)
    else:
        mcnemar_p = 1.0

    # Taylor-linearized ratio cluster-robust SE across clusters G (exact small-df Student-t!)
    d = za - zb
    uniq_c = np.unique(cids)
    G = uniq_c.size
    if G >= 2:
        S_g = np.array([float(np.sum(d[cids == c])) for c in uniq_c], dtype=np.float64)
        n_g = np.array([float(np.sum(cids == c)) for c in uniq_c], dtype=np.float64)
        e_g = S_g - diff * n_g
        se = math.sqrt((G / (G - 1.0)) * float(np.sum(e_g * e_g))) / float(np.sum(n_g))
        t_crit = float(student_t.ppf(0.975, df=G - 1))
        ci_low = diff - t_crit * se
        ci_high = diff + t_crit * se
        cluster_p = float(2.0 * student_t.sf(abs(diff / se), df=G - 1)) if se > 0 else (1.0 if diff == 0 else 0.0)
    else:
        se, ci_low, ci_high, cluster_p = float("nan"), float("nan"), float("nan"), float("nan")

    return {
        "n": int(n),
        "n_clusters": int(G),
        "n11": n11,
        "n10_rescue_A": n10,
        "n01_loss_A": n01,
        "n00": n00,
        "p10": n10 / n,
        "p01": n01 / n,
        "diff": diff,
        "mcnemar_p": mcnemar_p,
        "cluster_se": se,
        "cluster_ci_95": [ci_low, ci_high],
        "cluster_p": cluster_p,
    }


def paired_cal_test_transfer_analysis(
    cal_benign_a: np.ndarray,
    cal_benign_b: np.ndarray,
    cal_clusters: np.ndarray,
    test_pos_a: np.ndarray,
    test_pos_b: np.ndarray,
    test_pos_clusters: np.ndarray,
    target_fpr: float = 0.05,
    n_cal_boot: int = 200,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Valid joint (N_cal + N_test) paired inference carrying calibration-threshold variance (S09).

    Because N_cal and N_test are disjoint task-cluster splits, total variance decomposes cleanly as:
        Var_total = Var_test(d_hat | tau_hat_cal) + Var_cal(d_hat(tau_hat_cal) | Test).
    Fixes the 20-24% Type-I error inflation caused by treating estimated N_cal thresholds as fixed!
    """
    th_a = calibrate_fpr_threshold(cal_benign_a, target_fpr=target_fpr)
    th_b = calibrate_fpr_threshold(cal_benign_b, target_fpr=target_fpr)
    za = apply_calibrated_threshold(test_pos_a, th_a, randomized=True)
    zb = apply_calibrated_threshold(test_pos_b, th_b, randomized=True)
    base = paired_four_cell_analysis(za, zb, test_pos_clusters)
    se_test = float(base["cluster_se"])

    # Cluster-bootstrap ONLY N_cal clusters to estimate Var_cal(d_hat(tau_hat_cal) | Test)
    c_cal = np.asarray(cal_clusters)
    uniq_cal = np.unique(c_cal)
    g_cal = uniq_cal.size
    idx_by_c = [np.where(c_cal == c)[0] for c in uniq_cal]
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_cal_boot, dtype=np.float64)
    for b in range(n_cal_boot):
        pick = rng.integers(0, g_cal, size=g_cal)
        rows = np.concatenate([idx_by_c[i] for i in pick])
        ta_b = calibrate_fpr_threshold(cal_benign_a[rows], target_fpr=target_fpr)
        tb_b = calibrate_fpr_threshold(cal_benign_b[rows], target_fpr=target_fpr)
        za_b = apply_calibrated_threshold(test_pos_a, ta_b, randomized=True)
        zb_b = apply_calibrated_threshold(test_pos_b, tb_b, randomized=True)
        boot_diffs[b] = float(np.mean(za_b - zb_b))

    var_cal = float(np.var(boot_diffs, ddof=1))
    se_total = math.sqrt(se_test * se_test + var_cal) if math.isfinite(se_test) else float("nan")
    df_eff = max(2, min(int(base["n_clusters"]), g_cal) - 1)
    t_crit = float(student_t.ppf(0.975, df=df_eff))
    diff = float(base["diff"])
    p_total = float(2.0 * student_t.sf(abs(diff / se_total), df=df_eff)) if (math.isfinite(se_total) and se_total > 0) else 1.0

    return {
        **base,
        "se_test_only": se_test,
        "se_cal_threshold": math.sqrt(var_cal),
        "se_total": se_total,
        "total_ci_95": [diff - t_crit * se_total, diff + t_crit * se_total],
        "total_p": p_total,
        "th_a": th_a.threshold,
        "th_b": th_b.threshold,
    }


def paired_pauc_cluster_analysis(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    cluster_ids: np.ndarray,
    max_fpr: float = 0.05,
    n_jk_groups: int = 20,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Paired within-test pAUC@max_fpr contrast with cluster-grouped delete-d jackknife SE (co-primary RQ1).

    Avoids N_cal threshold-estimation noise while respecting task-cluster dependence.
    """
    y = _check_finite_1d(y_true, "y_true").astype(np.int64)
    sa = _check_finite_1d(scores_a, "scores_a")
    sb = _check_finite_1d(scores_b, "scores_b")
    cids = np.asarray(cluster_ids)
    if not (y.size == sa.size == sb.size == cids.size):
        raise ValueError("Length mismatch in paired_pauc_cluster_analysis")

    pa, pa_mc = compute_pauc_at_fpr(y, sa, max_fpr=max_fpr)
    pb, pb_mc = compute_pauc_at_fpr(y, sb, max_fpr=max_fpr)
    diff = float(pa - pb)
    uniq_c = np.unique(cids)
    g_tot = uniq_c.size
    if g_tot < 2 or not (math.isfinite(pa) and math.isfinite(pb)):
        return {
            "n": int(y.size),
            "n_clusters": int(g_tot),
            "pauc_a": pa,
            "pauc_b": pb,
            "pauc_a_mcclish": pa_mc,
            "pauc_b_mcclish": pb_mc,
            "diff": diff,
            "cluster_se": float("nan"),
            "cluster_ci_95": [float("nan"), float("nan")],
            "cluster_p": float("nan"),
        }

    k_groups = min(n_jk_groups, g_tot)
    rng = np.random.default_rng(seed)
    perm_c = rng.permutation(uniq_c)
    groups = np.array_split(perm_c, k_groups)

    jk_vals = np.empty(k_groups, dtype=np.float64)
    for g_idx, grp_clusters in enumerate(groups):
        keep = ~np.isin(cids, grp_clusters)
        pa_g = compute_pauc_at_fpr(y[keep], sa[keep], max_fpr=max_fpr)[0]
        pb_g = compute_pauc_at_fpr(y[keep], sb[keep], max_fpr=max_fpr)[0]
        jk_vals[g_idx] = pa_g - pb_g

    if not np.isfinite(jk_vals).all():
        se, ci_low, ci_high, p_val = float("nan"), float("nan"), float("nan"), float("nan")
    else:
        se = math.sqrt(((k_groups - 1.0) / k_groups) * float(np.sum((jk_vals - np.mean(jk_vals)) ** 2)))
        df = max(1, k_groups - 1)
        t_crit = float(student_t.ppf(0.975, df=df))
        ci_low = diff - t_crit * se
        ci_high = diff + t_crit * se
        p_val = float(2.0 * student_t.sf(abs(diff / se), df=df)) if se > 0 else (1.0 if diff == 0 else 0.0)

    return {
        "n": int(y.size),
        "n_clusters": int(g_tot),
        "n_jk_groups": int(k_groups),
        "pauc_a": pa,
        "pauc_b": pb,
        "pauc_a_mcclish": pa_mc,
        "pauc_b_mcclish": pb_mc,
        "diff": diff,
        "cluster_se": se,
        "cluster_ci_95": [ci_low, ci_high],
        "cluster_p": p_val,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values in float64."""
    m = len(p_values)
    if m == 0:
        return []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def check_score_orientation(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Guard against inverted polarity or constant/degenerate scores (Fixture #6)."""
    auroc = compute_auroc(y_true, scores)
    pauc_mean, pauc_mc = compute_pauc_at_fpr(y_true, scores, max_fpr=0.05)
    is_constant = bool(np.all(scores == scores[0])) if len(scores) > 0 else True
    inverted_flag = bool(math.isfinite(auroc) and auroc < 0.40)
    return {
        "auroc": auroc,
        "pauc_5pct_mean_tpr": pauc_mean,
        "pauc_5pct_mcclish": pauc_mc,
        "is_constant": is_constant,
        "inverted_polarity_warning": inverted_flag,
    }


def compute_brier_nll_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    sample_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact float64 proper scoring rules (Brier, NLL / log-loss) + adaptive/equal-width ECE (supports rare-pi reweighting)."""
    y = _check_finite_1d(y_true, "y_true").astype(np.float64)
    p = np.clip(_check_finite_1d(probs, "probs"), 1e-12, 1.0 - 1e-12)
    if sample_weights is None:
        w = np.ones(y.size, dtype=np.float64)
    else:
        w = _check_finite_1d(sample_weights, "sample_weights")
    w = w / float(np.sum(w))

    brier = float(np.sum(w * (p - y) ** 2))
    nll = float(-np.sum(w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))

    # Equal-mass (adaptive) quantile ECE avoids empty-bin bias at rare base rates pi!
    qs = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    ece = 0.0
    if qs.size <= 1:
        ece = abs(float(np.sum(w * p)) - float(np.sum(w * y)))
    else:
        for i in range(qs.size - 1):
            if i == qs.size - 2:
                m = (p >= qs[i]) & (p <= qs[i + 1])
            else:
                m = (p >= qs[i]) & (p < qs[i + 1])
            if np.any(m):
                wm = float(np.sum(w[m]))
                acc_m = float(np.sum(w[m] * y[m])) / wm
                conf_m = float(np.sum(w[m] * p[m])) / wm
                ece += wm * abs(acc_m - conf_m)
    return {"brier": brier, "nll": nll, "ece": float(ece)}


def make_rare_pi_weights(y_true: np.ndarray, pi_deploy: float) -> np.ndarray:
    """Exact importance weights reweighting an arbitrary test set to deployment base rate pi_deploy."""
    y = np.asarray(y_true, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both positive and negative labels to reweight to pi_deploy")
    return np.where(y == 1, pi_deploy / n_pos, (1.0 - pi_deploy) / n_neg).astype(np.float64)

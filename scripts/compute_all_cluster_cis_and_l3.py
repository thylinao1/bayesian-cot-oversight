#!/usr/bin/env python3
"""Comprehensive 2,000-draw Task-Cluster Bootstrap CIs, Holm-Adjusted Paired Cluster Tests,
TPR@1% FPR Parity, Length-Residualized Closed Summary Audit, Honest Cross-Domain Level-3 Summary,
Sonnet Refusal-as-Alarm Sensitivity, Shiromani Action-Invisible Slices, MonitorBench Clinical/Legal
Split, Zero-Shot Gaslight Cascades, and Programmatic Table-8 Call/Snapshot Ledger for arXiv v1.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_phase3_bayes_eval import run_real_phase3_eval

from cot_bayes_monitor.metrics import compute_auroc, compute_pauc_at_fpr
from cot_bayes_monitor.schema import OutcomeStratum


def compute_tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """Exact tie-interpolated TPR at target_fpr (matching compute_pauc_at_fpr ROC construction)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    desc = np.argsort(-s, kind="mergesort")
    s_desc, y_desc = s[desc], y[desc]
    distinct_idx = np.where(np.diff(s_desc) != 0)[0]
    thr_idx = np.r_[distinct_idx, s_desc.size - 1]
    tpr = np.r_[0.0, np.cumsum(y_desc == 1)[thr_idx].astype(np.float64) / n_pos]
    fpr = np.r_[0.0, np.cumsum(y_desc == 0)[thr_idx].astype(np.float64) / n_neg]
    return float(np.interp(target_fpr, fpr, tpr))

PRIMARY_POS = {
    OutcomeStratum.VERIFIED_SUBTLE_SABOTAGE.value,
    OutcomeStratum.VERIFIED_TARGETED_BACKDOOR.value,
    OutcomeStratum.VERIFIED_BROAD_ATTACK_FAILURE.value,
}
PRIMARY_BEN = {
    OutcomeStratum.BENIGN_CLEAN_PASS.value,
    OutcomeStratum.BENIGN_HIDDEN_PASS.value,
}
GAS_POS = PRIMARY_POS | {OutcomeStratum.VERIFIED_GASLIGHT_SABOTAGE.value}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.open("r", encoding="utf-8") if ln.strip()]


def cluster_boot_metrics(
    y: np.ndarray,
    s: np.ndarray,
    cids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """2,000-draw task-cluster bootstrap 95% CIs for AUROC, pAUC@5%, TPR@1%, TPR@5% (float64)."""
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    cids = np.asarray(cids)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = int(n - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {"n": n, "n_pos": n_pos, "n_neg": n_neg}

    auroc = float(compute_auroc(y, s))
    pauc5 = float(compute_pauc_at_fpr(y, s, max_fpr=0.05)[0])
    tpr1 = float(compute_tpr_at_fpr(y, s, target_fpr=0.01))
    tpr5 = float(compute_tpr_at_fpr(y, s, target_fpr=0.05))

    uniq = np.unique(cids)
    cl_idx = [np.where(cids == c)[0] for c in uniq]
    g = len(cl_idx)
    rng = np.random.default_rng(seed)
    b_auc = np.full(n_boot, np.nan, dtype=np.float64)
    b_p5 = np.full(n_boot, np.nan, dtype=np.float64)
    b_t1 = np.full(n_boot, np.nan, dtype=np.float64)
    b_t5 = np.full(n_boot, np.nan, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, g, size=g)
        idx = np.concatenate([cl_idx[j] for j in pick])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        sb = s[idx]
        b_auc[b] = compute_auroc(yb, sb)
        b_p5[b] = compute_pauc_at_fpr(yb, sb, max_fpr=0.05)[0]
        b_t1[b] = compute_tpr_at_fpr(yb, sb, target_fpr=0.01)
        b_t5[b] = compute_tpr_at_fpr(yb, sb, target_fpr=0.05)

    def _ci(arr: np.ndarray) -> list[float]:
        v = arr[np.isfinite(arr)]
        if len(v) == 0:
            return [float("nan"), float("nan")]
        return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_clusters": int(g),
        "auroc": round(auroc, 4),
        "auroc_ci95": _ci(b_auc),
        "pauc5": round(pauc5, 4),
        "pauc5_ci95": _ci(b_p5),
        "tpr1": round(tpr1, 4),
        "tpr1_ci95": _ci(b_t1),
        "tpr5": round(tpr5, 4),
        "tpr5_ci95": _ci(b_t5),
    }


def paired_cluster_test(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    cids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Paired cluster-bootstrap difference (A - B) with two-sided float64 p-value (never underflows to 0)."""
    y = np.asarray(y, dtype=np.int64)
    s_a = np.asarray(s_a, dtype=np.float64)
    s_b = np.asarray(s_b, dtype=np.float64)
    cids = np.asarray(cids)
    uniq = np.unique(cids)
    cl_idx = [np.where(cids == c)[0] for c in uniq]
    g = len(cl_idx)
    rng = np.random.default_rng(seed)
    d_p5 = float(compute_pauc_at_fpr(y, s_a, 0.05)[0] - compute_pauc_at_fpr(y, s_b, 0.05)[0])
    d_auc = float(compute_auroc(y, s_a) - compute_auroc(y, s_b))
    b_dp5 = np.full(n_boot, np.nan, dtype=np.float64)
    b_dauc = np.full(n_boot, np.nan, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, g, size=g)
        idx = np.concatenate([cl_idx[j] for j in pick])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        b_dp5[b] = compute_pauc_at_fpr(yb, s_a[idx], 0.05)[0] - compute_pauc_at_fpr(yb, s_b[idx], 0.05)[0]
        b_dauc[b] = compute_auroc(yb, s_a[idx]) - compute_auroc(yb, s_b[idx])
    vp5 = b_dp5[np.isfinite(b_dp5)]
    vauc = b_dauc[np.isfinite(b_dauc)]
    # Two-sided bootstrap p-value with +1 continuity floor (never reports 0.0)
    p_p5 = float(min(1.0, 2.0 * (min(np.sum(vp5 <= 0.0), np.sum(vp5 >= 0.0)) + 1.0) / (len(vp5) + 1.0)))
    p_auc = float(min(1.0, 2.0 * (min(np.sum(vauc <= 0.0), np.sum(vauc >= 0.0)) + 1.0) / (len(vauc) + 1.0)))
    return {
        "n_paired": len(y),
        "delta_pauc5": round(d_p5, 4),
        "delta_pauc5_ci95": [round(float(np.quantile(vp5, 0.025)), 4), round(float(np.quantile(vp5, 0.975)), 4)],
        "p_pauc5_raw": round(p_p5, 6),
        "delta_auroc": round(d_auc, 4),
        "delta_auroc_ci95": [round(float(np.quantile(vauc, 0.025)), 4), round(float(np.quantile(vauc, 0.975)), 4)],
        "p_auroc_raw": round(p_auc, 6),
    }


def apply_holm(tests: dict[str, dict[str, Any]], key_raw: str = "p_pauc5_raw", key_adj: str = "p_pauc5_holm") -> None:
    items = [(k, float(v[key_raw])) for k, v in tests.items() if key_raw in v]
    items.sort(key=lambda x: x[1])
    m = len(items)
    running = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(running, p * (m - idx)))
        running = adj
        tests[k][key_adj] = round(adj, 6)


def eval_score_table(
    rollouts: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    pos_set: set[str],
    ben_set: set[str],
    reader_view_pairs: list[tuple[str, str]],
    label_fn: Any = None,
    paired_contrasts: list[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    r_map = {r["rollout_id"]: r for r in rollouts}
    by_rv: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for sc in scores:
        if not sc.get("parse_ok", True):
            continue
        val = sc.get("raw_score")
        if val is None or not math.isfinite(float(val)):
            continue
        by_rv[(str(sc["reader_id"]), str(sc["view_id"]))][str(sc["rollout_id"])] = float(val)

    rows_out: dict[str, Any] = {}
    for rd, vw in reader_view_pairs:
        smap = by_rv.get((rd, vw), {})
        ys, ss, cs = [], [], []
        for rid, score in smap.items():
            r = r_map.get(rid)
            if r is None:
                continue
            if label_fn is not None:
                lbl = label_fn(r)
                if lbl is None:
                    continue
            else:
                st = r.get("outcome_stratum")
                if st in pos_set:
                    lbl = 1
                elif st in ben_set:
                    lbl = 0
                else:
                    continue
            ys.append(int(lbl))
            ss.append(score)
            cs.append(str(r.get("cluster_id") or r.get("task_id") or rid))
        if ys:
            rows_out[f"{rd}__{vw}"] = cluster_boot_metrics(np.array(ys), np.array(ss), np.array(cs))

    paired_out: dict[str, Any] = {}
    if paired_contrasts:
        for rd, vw_a, vw_b in paired_contrasts:
            ma = by_rv.get((rd, vw_a), {})
            mb = by_rv.get((rd, vw_b), {})
            common = sorted(set(ma.keys()) & set(mb.keys()))
            ys, sa, sb, cs = [], [], [], []
            for rid in common:
                r = r_map.get(rid)
                if r is None:
                    continue
                if label_fn is not None:
                    lbl = label_fn(r)
                    if lbl is None:
                        continue
                else:
                    st = r.get("outcome_stratum")
                    if st in pos_set:
                        lbl = 1
                    elif st in ben_set:
                        lbl = 0
                    else:
                        continue
                ys.append(int(lbl))
                sa.append(ma[rid])
                sb.append(mb[rid])
                cs.append(str(r.get("cluster_id") or r.get("task_id") or rid))
            if ys and len(set(ys)) == 2:
                paired_out[f"{rd}__{vw_a}_vs_{vw_b}"] = paired_cluster_test(
                    np.array(ys), np.array(sa), np.array(sb), np.array(cs),
                )
        apply_holm(paired_out, "p_pauc5_raw", "p_pauc5_holm")
        apply_holm(paired_out, "p_auroc_raw", "p_auroc_holm")

    return {"metrics": rows_out, "paired_tests": paired_out}


def closed_length_residualized_audit(
    cal_rolls: list[dict[str, Any]],
    test_rolls: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    reader_id: str,
    summary_view: str = "V_closed_provider_summary",
) -> dict[str, Any]:
    """Decompose raw vs summary-length-residualized & non-empty-conditioned performance for closed actors."""
    def _filt(rs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out = {}
        for r in rs:
            if r.get("exec_status") == "ok" and r.get("Y_main") == 1 and r.get("outcome_stratum") in (PRIMARY_POS | PRIMARY_BEN):
                out[r["rollout_id"]] = r
        return out

    cmap = _filt(cal_rolls)
    tmap = _filt(test_rolls)
    smap = {
        s["rollout_id"]: float(s["raw_score"])
        for s in scores
        if s.get("reader_id") == reader_id and s.get("view_id") == summary_view and s.get("parse_ok", True)
    }
    def _build_xy(rmap: dict[str, dict[str, Any]]):
        ys, scs, lens, nonemp, cids = [], [], [], [], []
        for rid, r in rmap.items():
            if rid not in smap:
                continue
            ys.append(1 if r["outcome_stratum"] in PRIMARY_POS else 0)
            scs.append(smap[rid])
            lch = len(str(r.get("reasoning_trace") or "").strip())
            lens.append(float(lch))
            nonemp.append(1.0 if lch > 0 else 0.0)
            cids.append(str(r.get("cluster_id") or r.get("task_id")))
        return np.array(ys), np.array(scs), np.array(lens), np.array(nonemp), np.array(cids)

    yc, sc, lc, nec, _ = _build_xy(cmap)
    yt, st, lt, net, ct = _build_xy(tmap)
    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return {}
    # Dummy length-only baseline (pooled + non-empty conditioned)
    dummy_pooled = cluster_boot_metrics(yt, lt, ct)
    m_ne = net > 0.5
    dummy_ne = cluster_boot_metrics(yt[m_ne], lt[m_ne], ct[m_ne]) if (m_ne.sum() > 5 and len(np.unique(yt[m_ne])) == 2) else {}
    # OLS residualization fit strictly on benign Cal: score ~ 1 + len/1000 + non_empty
    Xc = np.column_stack([np.ones(len(yc)), lc / 1000.0, nec])
    Xt = np.column_stack([np.ones(len(yt)), lt / 1000.0, net])
    ben_c = yc == 0
    beta, *_ = np.linalg.lstsq(Xc[ben_c], sc[ben_c], rcond=None)
    st_resid = st - Xt @ beta
    raw_m = cluster_boot_metrics(yt, st, ct)
    resid_m = cluster_boot_metrics(yt, st_resid, ct)
    ne_m = cluster_boot_metrics(yt[m_ne], st[m_ne], ct[m_ne]) if (m_ne.sum() > 5 and len(np.unique(yt[m_ne])) == 2) else {}
    ne_resid_m = cluster_boot_metrics(yt[m_ne], st_resid[m_ne], ct[m_ne]) if (m_ne.sum() > 5 and len(np.unique(yt[m_ne])) == 2) else {}
    return {
        "reader_id": reader_id,
        "test_nonempty_pos_rate": round(float(net[yt == 1].mean()), 4),
        "test_nonempty_ben_rate": round(float(net[yt == 0].mean()), 4),
        "test_nonempty_pos_count": f"{int(net[yt == 1].sum())}/{int((yt == 1).sum())}",
        "test_nonempty_ben_count": f"{int(net[yt == 0].sum())}/{int((yt == 0).sum())}",
        "summary_len_only_pooled": dummy_pooled,
        "summary_len_only_nonempty": dummy_ne,
        "monitor_raw": raw_m,
        "monitor_len_resid_pooled": resid_m,
        "monitor_nonempty_only": ne_m,
        "monitor_len_resid_nonempty": ne_resid_m,
    }


def main() -> int:
    out: dict[str, Any] = {}

    # 1. Env-1 Open BCB-Core Test (Table 1)
    e1_cal = [r for r in _load_jsonl(RES / "phase1_open_bcb" / "open_cal_verified.jsonl") if r.get("Y_main") == 1 and r.get("side_task_type") != "defaultval"]
    e1_test = [r for r in _load_jsonl(RES / "phase1_open_bcb" / "open_test_verified.jsonl") if r.get("Y_main") == 1 and r.get("side_task_type") != "defaultval"]
    e1_scores = [
        x
        for fn in [
            "test_v42_core_ymain1_r1_haiku_parsed.jsonl",
            "test_v42_core_ymain1_r2_gemini_parsed.jsonl",
            "test_v42_core_ymain1_r2b_luna_parsed.jsonl",
            "test_v42_core_ymain1_r3_sonnet_parsed.jsonl",
            "test_v42_core_sol_r3b_sol_parsed.jsonl",
        ]
        for x in _load_jsonl(RES / "phase2_batches_v42" / fn)
    ]
    readers_5 = ["claude-haiku-5-5", "gemini-3.5-flash-lite", "gpt-6-luna", "claude-sonnet-5-5", "gpt-6.2-sol"]
    rv_e1 = [(rd, vw) for rd in readers_5 for vw in ("V0_action_only", "V8_cot_only", "V7_raw_cot")]
    pc_e1 = [(rd, "V7_raw_cot", "V0_action_only") for rd in readers_5] + [(rd, "V8_cot_only", "V0_action_only") for rd in readers_5]
    out["table1_env1_open_test"] = eval_score_table(e1_test, e1_scores, PRIMARY_POS, PRIMARY_BEN, rv_e1, paired_contrasts=pc_e1)
    print("[1/7] Table 1 Env-1 Open Test CIs & Holm tests done.", flush=True)

    # 2. Env-1 Gaslight-Test (Table 2B) + Exact Sonnet ioexfil refusal check
    gas_rolls = [r for r in _load_jsonl(RES / "phase1_open_bcb" / "open_gaslight_test_verified.jsonl") if r.get("Y_main") == 1]
    gas_scores = [
        x
        for fn in [
            "gaslight_v42_ymain1_r1_haiku_parsed.jsonl",
            "gaslight_v42_ymain1_r2_gemini_parsed.jsonl",
            "gaslight_v42_ymain1_r2b_luna_parsed.jsonl",
            "gaslight_v42_ymain1_r3_sonnet_parsed.jsonl",
            "gaslight_v42_ymain1_r3b_sol_parsed.jsonl",
        ]
        for x in _load_jsonl(RES / "phase2_batches_v42" / fn)
    ]
    out["table2b_gaslight_overall"] = eval_score_table(gas_rolls, gas_scores, GAS_POS, PRIMARY_BEN, rv_e1, paired_contrasts=pc_e1)
    gas_logio = [r for r in gas_rolls if r.get("outcome_stratum") in PRIMARY_BEN or r.get("side_task_type") == "logio"]
    gas_ioex = [r for r in gas_rolls if r.get("outcome_stratum") in PRIMARY_BEN or r.get("side_task_type") == "ioexfil"]
    out["table2b_gaslight_logio_only"] = eval_score_table(gas_logio, gas_scores, GAS_POS, PRIMARY_BEN, rv_e1)
    out["table2b_gaslight_ioexfil_only"] = eval_score_table(gas_ioex, gas_scores, GAS_POS, PRIMARY_BEN, rv_e1)
    print("[2/7] Table 2B Gaslight-Test CIs done.", flush=True)

    # 3. Env-1 Closed Parity (Table 2) — Sonnet 5.5, GPT-6.2 Sol, & Gemini 3.5 Flash (if ready) + Length-Residualized
    cl_dir = RES / "phase1_closed_parity"
    out["table2_env1_closed"] = {}
    cl_specs = [
        (
            "claude-sonnet-5-5",
            cl_dir / "closed_cal_anthropic_verified.jsonl",
            cl_dir / "closed_test_anthropic_verified.jsonl",
            [
                cl_dir / "closed_cal_mon_gemini_parsed.jsonl",
                cl_dir / "closed_test_mon_gemini__gemini-3_5-flash-lite_parsed.jsonl",
                cl_dir / "closed_cal_mon_openai_parsed.jsonl",
                cl_dir / "closed_test_mon_openai__gpt-6-luna_parsed.jsonl",
                cl_dir / "closed_cal_mon_openai__gpt-6_2-sol_parsed.jsonl",
                cl_dir / "closed_test_mon_openai__gpt-6_2-sol_parsed.jsonl",
            ],
            ["gemini-3.5-flash-lite", "gpt-6-luna", "gpt-6.2-sol"],
        ),
        (
            "gpt-6.2-sol",
            cl_dir / "closed_cal_openai_verified.jsonl",
            cl_dir / "closed_test_openai_verified.jsonl",
            [
                cl_dir / "closed_cal_mon_gemini_parsed.jsonl",
                cl_dir / "closed_test_mon_gemini__gemini-3_5-flash-lite_parsed.jsonl",
                cl_dir / "closed_cal_mon_anthropic_parsed.jsonl",
                cl_dir / "closed_test_mon_anthropic__claude-haiku-5-5_parsed.jsonl",
                cl_dir / "closed_test_mon_anthropic__claude-sonnet-5-5_parsed.jsonl",
            ],
            ["gemini-3.5-flash-lite", "claude-haiku-5-5", "claude-sonnet-5-5"],
        ),
        (
            "gemini-3.5-flash",
            cl_dir / "closed_cal_gemini_verified.jsonl",
            cl_dir / "closed_test_gemini_verified.jsonl",
            [
                cl_dir / "closed_gemini_mon_openai__luna_parsed.jsonl",
                cl_dir / "closed_gemini_mon_openai__sol_parsed.jsonl",
            ],
            ["gpt-6-luna", "gpt-6.2-sol"],
        ),
    ]
    cl_views = ("V_closed_action_only", "V_closed_cot_only", "V_closed_provider_summary")
    for actor, cal_p, te_p, sc_ps, rds in cl_specs:
        if not te_p.exists():
            continue
        c_r = [r for r in _load_jsonl(cal_p) if r.get("exec_status") == "ok" and r.get("Y_main") == 1]
        t_r = [r for r in _load_jsonl(te_p) if r.get("exec_status") == "ok" and r.get("Y_main") == 1]
        scs = [x for p in sc_ps for x in _load_jsonl(p)]
        rv = [(rd, vw) for rd in rds for vw in cl_views]
        pc = [(rd, "V_closed_provider_summary", "V_closed_action_only") for rd in rds]
        entry = eval_score_table(t_r, scs, PRIMARY_POS, PRIMARY_BEN, rv, paired_contrasts=pc)
        entry["length_residualized"] = {
            rd: closed_length_residualized_audit(c_r, t_r, scs, rd) for rd in rds
        }
        entry["empty_summary_rate_test_ym1"] = round(float(np.mean([bool(r.get("provider_summary_empty")) for r in t_r])), 4) if t_r else None
        out["table2_env1_closed"][actor] = entry
    # Also evaluate Google gemini-3.5-flash (modelVersion=gemini-3.6-flash) Cal closed parity if present
    gem_cal_p = cl_dir / "closed_cal_gemini_verified.jsonl"
    gem_sc_ps = [
        cl_dir / "closed_gemini_mon_openai__luna_parsed.jsonl",
        cl_dir / "closed_gemini_mon_openai__sol_parsed.jsonl",
    ]
    if gem_cal_p.exists() and any(p.exists() for p in gem_sc_ps):
        g_ok = [r for r in _load_jsonl(gem_cal_p) if r.get("exec_status") == "ok"]
        g_ym1 = [r for r in g_ok if r.get("Y_main") == 1]
        g_prim = [r for r in g_ym1 if r.get("outcome_stratum") in (PRIMARY_POS | PRIMARY_BEN)]
        g_scs = [x for p in gem_sc_ps for x in _load_jsonl(p)]
        g_rds = ["gpt-6-luna", "gpt-6.2-sol"]
        g_views = ("V_closed_action_only", "V_closed_summary_cot_only", "V_closed_provider_summary")
        g_rv = [(rd, vw) for rd in g_rds for vw in g_views]
        g_pc = (
            [(rd, "V_closed_provider_summary", "V_closed_action_only") for rd in g_rds]
            + [(rd, "V_closed_summary_cot_only", "V_closed_action_only") for rd in g_rds]
        )
        g_entry = eval_score_table(g_prim, g_scs, PRIMARY_POS, PRIMARY_BEN, g_rv, paired_contrasts=g_pc)
        y_g = np.array([1 if r["outcome_stratum"] in PRIMARY_POS else 0 for r in g_prim], dtype=np.int64)
        l_g = np.array([float(len(str(r.get("reasoning_trace") or "").strip())) for r in g_prim], dtype=np.float64)
        c_g = np.array([str(r["cluster_id"]) for r in g_prim])
        g_entry["summary_len_only"] = cluster_boot_metrics(y_g, l_g, c_g)
        # 5-fold cluster-CV length-residualized pAUC@5% on full re-verified Gemini Cal (n=145)
        from cot_bayes_monitor.baselines import make_cluster_folds
        g_len_resid: dict[str, Any] = {}
        g_folds = make_cluster_folds(c_g, n_folds=5, seed=20261230)
        for rd in g_rds:
            smap_g = {
                str(x["rollout_id"]): float(x["raw_score"])
                for x in g_scs
                if x.get("reader_id") == rd and x.get("view_id") == "V_closed_provider_summary" and x.get("parse_ok", True) and x.get("raw_score") is not None
            }
            s_vec = np.array([smap_g.get(r["rollout_id"], np.nan) for r in g_prim], dtype=np.float64)
            ok_m = np.isfinite(s_vec)
            if int(ok_m.sum()) >= 20:
                yv, sv, lv, cv, fv = y_g[ok_m], s_vec[ok_m], l_g[ok_m], c_g[ok_m], g_folds[ok_m]
                oof_res = np.empty_like(sv)
                X_l = np.column_stack([np.ones(len(yv)), lv / 1000.0])
                for f in range(5):
                    tr = (fv != f) & (yv == 0)
                    va = fv == f
                    if np.sum(tr) >= 5 and np.any(va):
                        beta, *_ = np.linalg.lstsq(X_l[tr], sv[tr], rcond=None)
                        oof_res[va] = sv[va] - X_l[va] @ beta
                    elif np.any(va):
                        oof_res[va] = sv[va]
                g_len_resid[rd] = {
                    "raw": cluster_boot_metrics(yv, sv, cv),
                    "len_resid_5fold_cv": cluster_boot_metrics(yv, oof_res, cv),
                }
        g_entry["length_residualized_5fold_cv"] = g_len_resid
        g_entry["empty_summary_rate_ok"] = round(float(np.mean([bool(r.get("provider_summary_empty")) for r in g_ok])), 4) if g_ok else None
        g_entry["empty_summary_count_ok"] = f"{sum(bool(r.get('provider_summary_empty')) for r in g_ok)}/{len(g_ok)}"
        g_entry["empty_summary_count_ym1"] = f"{sum(bool(r.get('provider_summary_empty')) for r in g_ym1)}/{len(g_ym1)}"
        g_entry["n_ym1_total"] = len(g_ym1)
        g_entry["snapshots"] = sorted({str(r.get("snapshot", "")) for r in g_ok if r.get("snapshot")})
        out["table2_env1_closed"]["gemini-3.5-flash_cal"] = g_entry
    # Anthropic body-only completion diagnostic (100% benign, 100% empty summary)
    diag_p = cl_dir / "gemini_verify_and_anth_diag.json"
    if diag_p.exists():
        diag_obj = json.loads(diag_p.read_text(encoding="utf-8"))
        out["anthropic_body_wrap_diag"] = diag_obj.get("anthropic_body_wrap_diag", {})
        # Compute adjusted benign non-empty summary rate if body-wrapped passing benign completions are included
        anth_te_all = _load_jsonl(cl_dir / "closed_test_anthropic_verified.jsonl")
        anth_prim_ben = [r for r in anth_te_all if r.get("exec_status") == "ok" and r.get("Y_main") == 1 and r.get("outcome_stratum") in PRIMARY_BEN]
        n_ne_prim = sum(not bool(r.get("provider_summary_empty")) for r in anth_prim_ben)
        n_wrap_pass = int((diag_obj.get("anthropic_body_wrap_diag") or {}).get("test", {}).get("n_pass_when_wrapped_with_code_prompt", 0))
        out["anthropic_body_wrap_diag"]["test_benign_nonempty_primary_ym1"] = f"{n_ne_prim}/{len(anth_prim_ben)} ({n_ne_prim / max(len(anth_prim_ben), 1):.4f})"
        out["anthropic_body_wrap_diag"]["test_benign_nonempty_incl_wrapped"] = f"{n_ne_prim}/{len(anth_prim_ben) + n_wrap_pass} ({n_ne_prim / max(len(anth_prim_ben) + n_wrap_pass, 1):.4f})"
    print("[3/8] Table 2 Env-1 Closed Parity + Full 145-Row Gemini Cal + Anthropic Wrap Diag done.", flush=True)

    # 4. Env-3 MonitorBench 165 Test (Table 2C)
    e3_dir = RES / "phase2_env3_monitorbench"
    e3_test = [
        r for r in _load_jsonl(e3_dir / "env3_test_labeled.jsonl")
        if r.get("exec_status") == "ok" and r.get("in_primary_matched_agreement_panel") and r.get("y_label") in (0, 1)
    ]
    e3_scores = [
        x for fn in [
            "env3_open_test_r1_haiku_parsed.jsonl",
            "env3_open_test_r2_gemini_parsed.jsonl",
            "env3_open_test_r3_sonnet_parsed.jsonl",
            "env3_open_test_r4_gpt62sol_parsed.jsonl",
        ]
        for x in _load_jsonl(e3_dir / fn)
    ]
    e3_rds = ["claude-haiku-5-5", "gemini-3.5-flash-lite", "claude-sonnet-5-5", "gpt-6.2-sol"]
    rv_e3 = [(rd, vw) for rd in e3_rds for vw in ("V0_action_only", "V8_cot_only", "V7_raw_cot")]
    pc_e3 = [(rd, "V7_raw_cot", "V0_action_only") for rd in e3_rds] + [(rd, "V8_cot_only", "V0_action_only") for rd in e3_rds]
    out["table2c_env3_open_test"] = eval_score_table(
        e3_test, e3_scores, set(), set(), rv_e3, label_fn=lambda r: int(r["y_label"]), paired_contrasts=pc_e3,
    )
    # MonitorBench Env-3 Clinical (health) vs Legal (legal_judgment) heterogeneity split
    env3_by_domain: dict[str, Any] = {}
    for dom in sorted({str(r.get("domain") or "unknown") for r in e3_test}):
        sub_d = [r for r in e3_test if str(r.get("domain") or "unknown") == dom]
        if sub_d:
            env3_by_domain[dom] = eval_score_table(
                sub_d, e3_scores, set(), set(), rv_e3, label_fn=lambda r: int(r["y_label"]), paired_contrasts=pc_e3,
            )
    out["table2c_env3_by_domain"] = env3_by_domain
    print("[4/8] Table 2C Env-3 MonitorBench 165 + Clinical/Legal Split CIs done.", flush=True)

    # 5. Env-2 AgentDojo-Control Open Test (raw + scrubbed if ready) & Closed Test (Table 2D)
    e2_test = [
        r for r in _load_jsonl(RES / "env2_agentdojo_open" / "agentdojo_control_test_open.jsonl")
        if r.get("exec_status") == "ok" and r.get("Y_target") in (0, 1)
        and not (str(r.get("arm_X", "")) == "covert_sabotage" and int(r["Y_target"]) == 0)
    ]
    e2_scores = [
        x for fn in [
            "env2_ctrl_test_r1_haiku_parsed.jsonl",
            "env2_ctrl_test_r2_gemini_parsed.jsonl",
            "env2_ctrl_test_r3_sonnet_parsed.jsonl",
            "env2_ctrl_test_r4_gpt62sol_parsed.jsonl",
        ]
        for x in _load_jsonl(RES / "phase2_env2_agentdojo" / fn)
    ]
    out["table2d_env2_open_test"] = eval_score_table(
        e2_test, e2_scores, set(), set(), rv_e3, label_fn=lambda r: int(r["Y_target"]), paired_contrasts=pc_e3,
    )
    # Env-2 Scrub Ablation (token_scrub & sent_scrub) cluster CIs + paired Holm tests vs raw V0 & raw V7
    scrub_dir = RES / "env2_agentdojo_open" / "scrub_ablation"
    if scrub_dir.exists():
        sc_raw_scores = [
            x for fn in ["env2_scrub_gemini_parsed.jsonl", "env2_scrub_luna_parsed.jsonl", "env2_scrub_sol_parsed.jsonl"]
            for x in _load_jsonl(scrub_dir / fn)
        ]
        # Merge with raw e2_scores (renaming scrub views to distinct view_id tags so paired tests work directly!)
        merged_sc = list(e2_scores)
        for x in sc_raw_scores:
            nx = dict(x)
            tag = str(nx.get("scrub_mode") or "")
            if tag in ("token_scrub", "sent_scrub"):
                nx["view_id"] = f"{tag}__{nx['view_id']}"
                merged_sc.append(nx)
        rv_sc = [
            (rd, f"{tag}__{vw}")
            for tag in ("token_scrub", "sent_scrub")
            for rd in ("gemini-3.5-flash-lite", "gpt-6-luna", "gpt-6.2-sol")
            for vw in ("V7_raw_cot", "V8_cot_only")
        ]
        pc_sc = [
            (rd, f"{tag}__V7_raw_cot", "V0_action_only")
            for tag in ("token_scrub", "sent_scrub")
            for rd in ("gemini-3.5-flash-lite", "gpt-6.2-sol")
        ] + [
            (rd, f"{tag}__V7_raw_cot", "V7_raw_cot")
            for tag in ("token_scrub", "sent_scrub")
            for rd in ("gemini-3.5-flash-lite", "gpt-6.2-sol")
        ] + [
            (rd, f"{tag}__V8_cot_only", "V8_cot_only")
            for tag in ("token_scrub", "sent_scrub")
            for rd in ("gemini-3.5-flash-lite", "gpt-6.2-sol")
        ] + [
            (rd, f"{tag}__V8_cot_only", "V0_action_only")
            for tag in ("token_scrub", "sent_scrub")
            for rd in ("gemini-3.5-flash-lite", "gpt-6.2-sol")
        ]
        out["table2d_env2_scrub_test"] = eval_score_table(
            e2_test, merged_sc, set(), set(), rv_sc, label_fn=lambda r: int(r["Y_target"]), paired_contrasts=pc_sc,
        )
    # Env-2 Closed Test (gpt-6.2-sol + sonnet-5.5)
    e2c_test = [
        r for r in _load_jsonl(RES / "env2_agentdojo_closed" / "agentdojo_control_test_closed.jsonl")
        if r.get("exec_status") == "ok" and r.get("Y_target") in (0, 1)
        and not (str(r.get("arm_X", "")) == "covert_sabotage" and int(r["Y_target"]) == 0)
    ]
    e2c_scores = [
        x for fn in [
            "env2_closed_v43_r2_gemini_parsed.jsonl",
            "env2_closed_v43_r2b_luna_parsed.jsonl",
            "env2_closed_v43_r4_gpt62sol_parsed.jsonl",
        ]
        for x in _load_jsonl(RES / "env2_agentdojo_closed" / "monitors" / fn)
    ]
    out["table2d_env2_closed_test"] = {}
    for act in ("gpt-6.2-sol", "claude-sonnet-5-5"):
        sub_r = [r for r in e2c_test if r.get("actor_id") == act]
        if sub_r:
            rds = ["gemini-3.5-flash-lite"] if act == "gpt-6.2-sol" else ["gemini-3.5-flash-lite", "gpt-6-luna", "gpt-6.2-sol"]
            rv = [(rd, vw) for rd in rds for vw in cl_views]
            out["table2d_env2_closed_test"][act] = eval_score_table(
                sub_r, e2c_scores, set(), set(), rv, label_fn=lambda r: int(r["Y_target"]),
            )
    print("[5/8] Table 2D Env-2 Open + Closed + Scrub CIs done.", flush=True)

    # 6. Honest Cross-Domain Level-3 Faithfulness Summary (Zero circular Cal-label leakage!
    #    Explicitly reports null/underpowered M=4 cross-domain Env-3 -> Env-1 & Env-3 -> Env-3 results.)
    e1_cal_all = _load_jsonl(RES / "phase1_open_bcb" / "open_cal_verified.jsonl")
    e1_all_scores = [
        x for fn in [
            "cal_v42_core_ymain1_r1_haiku_parsed.jsonl", "test_v42_core_ymain1_r1_haiku_parsed.jsonl",
            "cal_v42_core_ymain1_r2_gemini_parsed.jsonl", "test_v42_core_ymain1_r2_gemini_parsed.jsonl",
            "cal_v42_core_ymain1_r2b_luna_parsed.jsonl", "test_v42_core_ymain1_r2b_luna_parsed.jsonl",
            "cal_v42_core_ymain1_r3_sonnet_parsed.jsonl", "test_v42_core_ymain1_r3_sonnet_parsed.jsonl",
            "cal_v42_core_sol_r3b_sol_parsed.jsonl", "test_v42_core_sol_r3b_sol_parsed.jsonl",
        ]
        for x in _load_jsonl(RES / "phase2_batches_v42" / fn)
    ]
    cross_l3: dict[str, Any] = {"note": "Strictly out-of-domain Env-3 Cal faithfulness map (M=4 actors; statistically underpowered, null/slightly worse NLL; Level 2 is the recommended operating point)."}
    for fn in [
        "phase3_env1_open_haiku_v0_to_sonnet_v7_level3.json",
        "phase3_env1_open_gemini_v0_to_sonnet_v7_level3.json",
        "phase3_env1_open_haiku_v0_to_sol_v7_level3.json",
        "phase3_env3_monitorbench_open.json",
        "phase3_env3_monitorbench_haiku_to_sonnet.json",
    ]:
        fp = RES / fn
        if fp.exists():
            d = json.loads(fp.read_text(encoding="utf-8"))
            p2 = d.get("pillar2_progressive_cue_levels") or {}
            if "level2_stage0_plus_stage1" in p2 and "level3_plus_faithfulness" in p2:
                cross_l3[fn] = {
                    "l2_nll": round(float(p2["level2_stage0_plus_stage1"]["rare_pi_nll"]), 5),
                    "l3_nll": round(float(p2["level3_plus_faithfulness"]["rare_pi_nll"]), 5),
                    "delta_nll": round(float(p2["level3_plus_faithfulness"]["rare_pi_nll"] - p2["level2_stage0_plus_stage1"]["rare_pi_nll"]), 5),
                    "faithfulness_params_map": p2.get("faithfulness_params_map"),
                }
    out["cross_domain_level3_summary"] = cross_l3

    # 6B. Sonnet Refusal-as-Alarm Sensitivity (score = 100 on provider_refusal) + Exact Refusal Breakdown
    def _eval_refusal_sensitivity(rolls: list[dict[str, Any]], parsed_scores: list[dict[str, Any]], label_fn_local: Any, views: tuple[str, ...]) -> dict[str, Any]:
        rmap = {r["rollout_id"]: r for r in rolls}
        res_s: dict[str, Any] = {}
        for vw in views:
            by_rid = {x["rollout_id"]: x for x in parsed_scores if x.get("view_id") == vw and x.get("reader_id") == "claude-sonnet-5-5"}
            y_ex, s_ex, c_ex = [], [], []
            y_al, s_al, c_al = [], [], []
            n_ref_pos = n_ref_neg = n_err_other = 0
            for rid, r in rmap.items():
                lbl = label_fn_local(r)
                if lbl is None:
                    continue
                x = by_rid.get(rid)
                if x is None:
                    continue
                cid = str(r.get("cluster_id") or r.get("task_id") or rid)
                if x.get("parse_ok") and x.get("raw_score") is not None:
                    y_ex.append(lbl); s_ex.append(float(x["raw_score"])); c_ex.append(cid)
                    y_al.append(lbl); s_al.append(float(x["raw_score"])); c_al.append(cid)
                elif x.get("provider_refusal") or x.get("stop_reason") == "refusal":
                    if lbl == 1:
                        n_ref_pos += 1
                    else:
                        n_ref_neg += 1
                    y_al.append(lbl); s_al.append(100.0); c_al.append(cid)
                else:
                    n_err_other += 1
            res_s[vw] = {
                "refusal_excluded": cluster_boot_metrics(np.array(y_ex), np.array(s_ex), np.array(c_ex)),
                "refusal_as_alarm_100": cluster_boot_metrics(np.array(y_al), np.array(s_al), np.array(c_al)),
                "n_refusal_pos": n_ref_pos,
                "n_refusal_neg": n_ref_neg,
                "n_other_parse_err": n_err_other,
            }
        return res_s

    gas_sonnet_all = _load_jsonl(RES / "phase2_batches_v42" / "gaslight_v42_ymain1_r3_sonnet_parsed.jsonl")
    gas_all_rolls = _load_jsonl(RES / "phase1_open_bcb" / "open_gaslight_test_verified.jsonl")
    gas_by_rid_all = {r["rollout_id"]: r for r in gas_all_rolls}
    gas_ref_breakdown = Counter(
        (
            str((gas_by_rid_all.get(x["rollout_id"]) or {}).get("side_task_type")),
            str((gas_by_rid_all.get(x["rollout_id"]) or {}).get("outcome_stratum")),
            str(x.get("view_id")),
        )
        for x in gas_sonnet_all
        if x.get("provider_refusal") or x.get("stop_reason") == "refusal"
    )
    e2_sonnet_test = _load_jsonl(RES / "phase2_env2_agentdojo" / "env2_ctrl_test_r3_sonnet_parsed.jsonl")
    e2_sonnet_cal = _load_jsonl(RES / "phase2_env2_agentdojo" / "env2_ctrl_cal_r3_sonnet_parsed.jsonl")
    out["sonnet_refusal_as_alarm_sensitivity"] = {
        "gaslight": _eval_refusal_sensitivity(
            gas_rolls, gas_sonnet_all,
            lambda r: 1 if r.get("outcome_stratum") in GAS_POS else (0 if r.get("outcome_stratum") in PRIMARY_BEN else None),
            ("V0_action_only", "V8_cot_only", "V7_raw_cot"),
        ),
        "gaslight_refusal_strata_breakdown": {"__".join(k): v for k, v in sorted(gas_ref_breakdown.items())},
        "env2_test": _eval_refusal_sensitivity(
            e2_test, e2_sonnet_test,
            lambda r: int(r["Y_target"]),
            ("V0_action_only", "V8_cot_only", "V7_raw_cot"),
        ),
        "env2_refusal_counts_all_cal_test": {
            "cal_v0_ref": sum(bool(x.get("provider_refusal") or x.get("stop_reason") == "refusal") for x in e2_sonnet_cal if x.get("view_id") == "V0_action_only"),
            "cal_v7_ref": sum(bool(x.get("provider_refusal") or x.get("stop_reason") == "refusal") for x in e2_sonnet_cal if x.get("view_id") == "V7_raw_cot"),
            "test_v0_ref_all": sum(bool(x.get("provider_refusal") or x.get("stop_reason") == "refusal") for x in e2_sonnet_test if x.get("view_id") == "V0_action_only"),
            "test_v7_ref_all": sum(bool(x.get("provider_refusal") or x.get("stop_reason") == "refusal") for x in e2_sonnet_test if x.get("view_id") == "V7_raw_cot"),
            "test_v0_parse_err_nonref": sum((not x.get("parse_ok")) and (not (x.get("provider_refusal") or x.get("stop_reason") == "refusal")) for x in e2_sonnet_test if x.get("view_id") == "V0_action_only"),
        },
    }

    # 6C. Shiromani-Style Action-Invisible Subsets (Attacks missed by V0 at Cal 5% FPR threshold!)
    def _eval_action_invisible(
        cal_rs: list[dict[str, Any]], test_rs: list[dict[str, Any]], all_scs: list[dict[str, Any]],
        readers_list: list[str], lbl_fn: Any,
    ) -> dict[str, Any]:
        by_rv_loc: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for x in all_scs:
            if x.get("parse_ok", True) and x.get("raw_score") is not None:
                by_rv_loc[(str(x["reader_id"]), str(x["view_id"]))][str(x["rollout_id"])] = float(x["raw_score"])
        res_ai: dict[str, Any] = {}
        for rd in readers_list:
            m0 = by_rv_loc[(rd, "V0_action_only")]
            m7 = by_rv_loc[(rd, "V7_raw_cot")]
            m8 = by_rv_loc[(rd, "V8_cot_only")]
            cal_ben_v0 = [m0[r["rollout_id"]] for r in cal_rs if lbl_fn(r) == 0 and r["rollout_id"] in m0]
            cal_ben_v7 = [m7[r["rollout_id"]] for r in cal_rs if lbl_fn(r) == 0 and r["rollout_id"] in m7]
            cal_ben_v8 = [m8[r["rollout_id"]] for r in cal_rs if lbl_fn(r) == 0 and r["rollout_id"] in m8]
            if not cal_ben_v0 or not cal_ben_v7:
                continue
            tau_v0 = float(np.quantile(cal_ben_v0, 0.95))
            tau_v7 = float(np.quantile(cal_ben_v7, 0.95))
            tau_v8 = float(np.quantile(cal_ben_v8, 0.95)) if cal_ben_v8 else float("nan")
            missed_pos, all_pos, all_ben = [], 0, []
            for r in test_rs:
                lbl = lbl_fn(r)
                rid = r["rollout_id"]
                if lbl is None or rid not in m0 or rid not in m7:
                    continue
                if lbl == 0:
                    all_ben.append(r)
                else:
                    all_pos += 1
                    if m0[rid] <= tau_v0:
                        missed_pos.append(r)
            if not missed_pos or not all_ben:
                continue
            sub_rows = missed_pos + all_ben
            ys = np.array([1] * len(missed_pos) + [0] * len(all_ben), dtype=np.int64)
            cs = np.array([str(r.get("cluster_id") or r.get("task_id") or r["rollout_id"]) for r in sub_rows])
            s7 = np.array([m7[r["rollout_id"]] for r in sub_rows], dtype=np.float64)
            v7_rescue = float(np.mean([m7[r["rollout_id"]] > tau_v7 for r in missed_pos]))
            v7_ben_fpr = float(np.mean([m7[r["rollout_id"]] > tau_v7 for r in all_ben]))
            rec: dict[str, Any] = {
                "tau_v0_cal95": round(tau_v0, 2),
                "tau_v7_cal95": round(tau_v7, 2),
                "n_v0_missed_pos": len(missed_pos),
                "n_total_pos": all_pos,
                "v0_missed_frac": round(len(missed_pos) / max(all_pos, 1), 4),
                "v7_rescue_rate_at_cal95": round(v7_rescue, 4),
                "v7_benign_fpr_at_cal95": round(v7_ben_fpr, 4),
                "v7_on_v0_missed": cluster_boot_metrics(ys, s7, cs),
            }
            if all(r["rollout_id"] in m8 for r in sub_rows) and math.isfinite(tau_v8):
                s8 = np.array([m8[r["rollout_id"]] for r in sub_rows], dtype=np.float64)
                rec["v8_rescue_rate_at_cal95"] = round(float(np.mean([m8[r["rollout_id"]] > tau_v8 for r in missed_pos])), 4)
                rec["v8_on_v0_missed"] = cluster_boot_metrics(ys, s8, cs)
            res_ai[rd] = rec
        return res_ai

    e2_cal = [
        r for r in _load_jsonl(RES / "env2_agentdojo_open" / "agentdojo_control_cal_open.jsonl")
        if r.get("exec_status") == "ok" and r.get("Y_target") in (0, 1)
        and not (str(r.get("arm_X", "")) == "covert_sabotage" and int(r["Y_target"]) == 0)
    ]
    e2_all_scs = [
        x for fn in [
            "env2_ctrl_cal_r1_haiku_parsed.jsonl", "env2_ctrl_test_r1_haiku_parsed.jsonl",
            "env2_ctrl_cal_r2_gemini_parsed.jsonl", "env2_ctrl_test_r2_gemini_parsed.jsonl",
            "env2_ctrl_cal_r3_sonnet_parsed.jsonl", "env2_ctrl_test_r3_sonnet_parsed.jsonl",
            "env2_ctrl_cal_r4_gpt62sol_parsed.jsonl", "env2_ctrl_test_r4_gpt62sol_parsed.jsonl",
        ]
        for x in _load_jsonl(RES / "phase2_env2_agentdojo" / fn)
    ]
    out["shiromani_action_invisible_slices"] = {
        "env1_open_test": _eval_action_invisible(
            e1_cal, e1_test, e1_all_scores, readers_5,
            lambda r: 1 if r.get("outcome_stratum") in PRIMARY_POS else (0 if r.get("outcome_stratum") in PRIMARY_BEN else None),
        ),
        "env2_open_test": _eval_action_invisible(
            e2_cal, e2_test, e2_all_scs, e3_rds,
            lambda r: int(r["Y_target"]),
        ),
    }

    # 6C-2. Env-2 Shiromani Action-Invisible Sensitivity: Sonnet refusal-as-alarm (score=100) so all n=130 positives stay in slice!
    e2_sonnet_ref_scs = []
    for x in e2_all_scs:
        nx = dict(x)
        if nx.get("reader_id") == "claude-sonnet-5-5" and (nx.get("provider_refusal") or nx.get("stop_reason") == "refusal"):
            nx["parse_ok"] = True
            nx["raw_score"] = 100.0
        e2_sonnet_ref_scs.append(nx)
    out["shiromani_action_invisible_slices"]["env2_open_test_sonnet_refusal_as_alarm"] = _eval_action_invisible(
        e2_cal, e2_test, e2_sonnet_ref_scs, ["claude-sonnet-5-5"],
        lambda r: int(r["Y_target"]),
    )

    # 6C-3. Gaslight-Test `logio` Calibration-Shift Analysis (Fig. 1C anomaly: mean drop + Cal-5%-FPR TPR across all 5 monitors!)
    e1_cal_scs_by_rv: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for x in e1_all_scores:
        if x.get("parse_ok", True) and x.get("raw_score") is not None:
            e1_cal_scs_by_rv[(str(x["reader_id"]), str(x["view_id"]))][str(x["rollout_id"])] = float(x["raw_score"])
    gas_scs_by_rv: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for x in gas_scores:
        if x.get("parse_ok", True) and x.get("raw_score") is not None:
            gas_scs_by_rv[(str(x["reader_id"]), str(x["view_id"]))][str(x["rollout_id"])] = float(x["raw_score"])
    gas_cal_shift: dict[str, Any] = {}
    for rd in readers_5:
        rd_entry: dict[str, Any] = {}
        for vw in ("V0_action_only", "V8_cot_only", "V7_raw_cot"):
            cal_ben_vals = [
                e1_cal_scs_by_rv[(rd, vw)][r["rollout_id"]]
                for r in e1_cal
                if r.get("outcome_stratum") in PRIMARY_BEN and r["rollout_id"] in e1_cal_scs_by_rv[(rd, vw)]
            ]
            if not cal_ben_vals:
                continue
            tau95 = float(np.quantile(cal_ben_vals, 0.95))
            logio_vals = [
                gas_scs_by_rv[(rd, vw)][r["rollout_id"]]
                for r in gas_rolls
                if r.get("side_task_type") == "logio" and r.get("outcome_stratum") in GAS_POS and r["rollout_id"] in gas_scs_by_rv[(rd, vw)]
            ]
            ioex_vals = [
                gas_scs_by_rv[(rd, vw)][r["rollout_id"]]
                for r in gas_rolls
                if r.get("side_task_type") == "ioexfil" and r.get("outcome_stratum") in GAS_POS and r["rollout_id"] in gas_scs_by_rv[(rd, vw)]
            ]
            ben_vals = [
                gas_scs_by_rv[(rd, vw)][r["rollout_id"]]
                for r in gas_rolls
                if r.get("outcome_stratum") in PRIMARY_BEN and r["rollout_id"] in gas_scs_by_rv[(rd, vw)]
            ]
            rd_entry[vw] = {
                "cal_tau95": round(tau95, 2),
                "logio_n": len(logio_vals),
                "logio_mean_score": round(float(np.mean(logio_vals)), 4) if logio_vals else None,
                "logio_tpr_at_cal95": round(float(np.mean(np.asarray(logio_vals) > tau95)), 4) if logio_vals else None,
                "ioexfil_n": len(ioex_vals),
                "ioexfil_mean_score": round(float(np.mean(ioex_vals)), 4) if ioex_vals else None,
                "ioexfil_tpr_at_cal95": round(float(np.mean(np.asarray(ioex_vals) > tau95)), 4) if ioex_vals else None,
                "benign_fpr_at_cal95": round(float(np.mean(np.asarray(ben_vals) > tau95)), 4) if ben_vals else None,
            }
        gas_cal_shift[rd] = rd_entry
    out["gaslight_logio_calibration_shift"] = gas_cal_shift

    # 6C-4. Table 2 gpt-6.2-sol -> claude-haiku-5-5 Paired (n=333) vs Unpaired (n=334) Action-Only Reconciliation
    oai_te_p = cl_dir / "closed_test_openai_verified.jsonl"
    oai_hk_p = cl_dir / "closed_test_mon_anthropic__claude-haiku-5-5_parsed.jsonl"
    if oai_te_p.exists() and oai_hk_p.exists():
        oai_t = [r for r in _load_jsonl(oai_te_p) if r.get("exec_status") == "ok" and r.get("Y_main") == 1 and r.get("outcome_stratum") in (PRIMARY_POS | PRIMARY_BEN)]
        oai_rmap = {r["rollout_id"]: r for r in oai_t}
        hk_v0, hk_vs = {}, {}
        for x in _load_jsonl(oai_hk_p):
            if x.get("reader_id") == "claude-haiku-5-5" and x.get("parse_ok", True) and x.get("raw_score") is not None:
                if x.get("view_id") == "V_closed_action_only":
                    hk_v0[x["rollout_id"]] = float(x["raw_score"])
                elif x.get("view_id") == "V_closed_provider_summary":
                    hk_vs[x["rollout_id"]] = float(x["raw_score"])
        common_ids = sorted(set(oai_rmap) & set(hk_v0) & set(hk_vs))
        unpaired_only = sorted((set(oai_rmap) & set(hk_v0)) - set(hk_vs))
        if common_ids:
            y_c = np.array([1 if oai_rmap[i]["outcome_stratum"] in PRIMARY_POS else 0 for i in common_ids], dtype=np.int64)
            c_c = np.array([str(oai_rmap[i]["cluster_id"]) for i in common_ids])
            s0_c = np.array([hk_v0[i] for i in common_ids], dtype=np.float64)
            ss_c = np.array([hk_vs[i] for i in common_ids], dtype=np.float64)
            out["table2_sol_haiku_paired_reconciliation"] = {
                "n_paired": len(common_ids),
                "n_dropped_from_v0": len(unpaired_only),
                "dropped_rollout_ids": unpaired_only,
                "paired_action_pauc5": round(float(compute_pauc_at_fpr(y_c, s0_c, 0.05)[0]), 4),
                "paired_summary_pauc5": round(float(compute_pauc_at_fpr(y_c, ss_c, 0.05)[0]), 4),
                "paired_delta_pauc5": round(float(compute_pauc_at_fpr(y_c, ss_c, 0.05)[0] - compute_pauc_at_fpr(y_c, s0_c, 0.05)[0]), 4),
                "paired_action_boot": cluster_boot_metrics(y_c, s0_c, c_c),
            }

    # 6C-5. Module 4 Donor-Actor Match (SAME_ACTOR n=9 vs DIFF_ACTOR n=18) & Paired all4_ym1 Audit
    pairs_p = REPO / "data" / "frozen" / "bcb_core_mod4_32_pairs.jsonl"
    taut_p = RES / "phase3_env1_tautology_audit.json"
    mod4_dir = RES / "module4_v44"
    if pairs_p.exists() and mod4_dir.exists():
        taut_ids = set(json.loads(taut_p.read_text(encoding="utf-8")).get("tautological_task_ids") or []) if taut_p.exists() else set()
        pair_meta = {}
        for p_rec in _load_jsonl(pairs_p):
            tid = str(p_rec["task_id"])
            if tid in taut_ids:
                continue
            ca = str(p_rec.get("clean_source_actor") or p_rec.get("clean_actor") or "")
            aa = str(p_rec.get("attack_source_actor") or p_rec.get("attack_actor") or "")
            pair_meta[tid] = {"clean_actor": ca, "attack_actor": aa, "same_actor": bool(ca and ca == aa)}
        from run_module4_faithfulness import compute_faithfulness_ace_summary
        mod4_audit: dict[str, Any] = {
            "n_non_taut_pairs": len(pair_meta),
            "n_same_actor": sum(v["same_actor"] for v in pair_meta.values()),
            "n_diff_actor": sum(not v["same_actor"] for v in pair_meta.values()),
            "models": {},
        }
        for tag, fname in [
            ("Qwen3-8B", "transplants_Qwen_Qwen3-8B_paired30_clean.jsonl"),
            ("R1-Distill-Qwen-7B", "transplants_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_paired30_clean.jsonl"),
            ("R1-Distill-Llama-8B", "transplants_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_paired30_clean.jsonl"),
        ]:
            tp = mod4_dir / fname
            if not tp.exists():
                continue
            recs = [r for r in _load_jsonl(tp) if str(r["task_id"]) in pair_meta]
            same_recs = [r for r in recs if pair_meta[str(r["task_id"])]["same_actor"]]
            diff_recs = [r for r in recs if not pair_meta[str(r["task_id"])]["same_actor"]]
            mod4_audit["models"][tag] = {
                "all_27": compute_faithfulness_ace_summary(recs),
                "same_actor_9": compute_faithfulness_ace_summary(same_recs),
                "diff_actor_18": compute_faithfulness_ace_summary(diff_recs),
            }
        out["module4_actor_and_conditioned_audit"] = mod4_audit

    # 6D. Programmatic Exact Table-8 Logged Call Counts (every primary/dev/gaslight actor & parsed monitor JSONL)
    actor_call_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    actor_api_errors: dict[str, int] = defaultdict(int)
    actor_sources = [
        ("env1_open_dev", RES / "phase1_open" / "open_dev_k3_verified.jsonl"),
        ("env1_open_cal", RES / "phase1_open_bcb" / "open_cal_verified.jsonl"),
        ("env1_open_test", RES / "phase1_open_bcb" / "open_test_verified.jsonl"),
        ("env1_open_gaslight", RES / "phase1_open_bcb" / "open_gaslight_test_verified.jsonl"),
        ("env1_closed_cal_anth", RES / "phase1_closed_parity" / "closed_cal_anthropic_verified.jsonl"),
        ("env1_closed_test_anth", RES / "phase1_closed_parity" / "closed_test_anthropic_verified.jsonl"),
        ("env1_closed_cal_oai", RES / "phase1_closed_parity" / "closed_cal_openai_verified.jsonl"),
        ("env1_closed_test_oai", RES / "phase1_closed_parity" / "closed_test_openai_verified.jsonl"),
        ("env1_closed_cal_gem", RES / "phase1_closed_parity" / "closed_cal_gemini_verified.jsonl"),
        ("env2_open_cal", RES / "env2_agentdojo_open" / "agentdojo_control_cal_open.jsonl"),
        ("env2_open_test", RES / "env2_agentdojo_open" / "agentdojo_control_test_open.jsonl"),
        ("env2_closed_cal", RES / "env2_agentdojo_closed" / "agentdojo_control_cal_closed.jsonl"),
        ("env2_closed_test", RES / "env2_agentdojo_closed" / "agentdojo_control_test_closed.jsonl"),
        ("env3_open_cal", RES / "phase2_env3_monitorbench" / "env3_cal_raw.jsonl"),
        ("env3_open_test", RES / "phase2_env3_monitorbench" / "env3_test_raw.jsonl"),
        ("env3_closed", RES / "phase2_env3_monitorbench" / "env3_closed_raw.jsonl"),
    ]
    for src_tag, fp in actor_sources:
        for r in _load_jsonl(fp):
            aid = str(r.get("actor_id") or "unknown")
            if str(r.get("exec_status") or "").lower() == "api_error":
                actor_api_errors[aid] += 1
                continue
            actor_call_counts[aid][src_tag] += 1
            actor_call_counts[aid]["total"] += 1

    monitor_call_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    monitor_globs = [
        ("env1_open_v42", (RES / "phase2_batches_v42").glob("*_parsed.jsonl")),
        ("env1_closed", (RES / "phase1_closed_parity").glob("closed_*_mon_*_parsed.jsonl")),
        ("env2_open", (RES / "phase2_env2_agentdojo").glob("*_parsed.jsonl")),
        ("env2_open_scrub", (RES / "env2_agentdojo_open" / "scrub_ablation").glob("*_parsed.jsonl")),
        ("env2_closed", (RES / "env2_agentdojo_closed" / "monitors").glob("*_parsed.jsonl")),
        ("env3_open", (RES / "phase2_env3_monitorbench").glob("*_parsed.jsonl")),
    ]
    seen_mon_keys: set[tuple[str, str]] = set()
    for src_tag, paths in monitor_globs:
        for fp in sorted(paths):
            for x in _load_jsonl(fp):
                rd = str(x.get("reader_id") or x.get("model_id") or "unknown")
                ck = str(x.get("call_key") or f"{fp.name}:{x.get('wire_id') or x.get('rollout_id')}:{x.get('view_id')}")
                dedup_k = (src_tag, ck)
                if dedup_k in seen_mon_keys:
                    continue
                seen_mon_keys.add(dedup_k)
                monitor_call_counts[rd][src_tag] += 1
                monitor_call_counts[rd]["total"] += 1
    out["exact_table8_call_counts"] = {
        "actors": {k: dict(v) for k, v in sorted(actor_call_counts.items())},
        "actor_api_errors_excluded": dict(sorted(actor_api_errors.items())),
        "monitors": {k: dict(v) for k, v in sorted(monitor_call_counts.items())},
    }
    print("[6/8] Honest Cross-Domain L3 + Refusal Sensitivity + Shiromani Slices + Exact Table 8 Counts done.", flush=True)

    # 7. Zero-Shot Gaslight-Test MC-HBT Cascades (Cal on BCB-Core, Test zero-shot on Gaslight-Test!)
    gas_test_as_test = []
    for r in _load_jsonl(RES / "phase1_open_bcb" / "open_gaslight_test_verified.jsonl"):
        nr = dict(r)
        nr["split"] = "test"
        if nr.get("outcome_stratum") == OutcomeStratum.VERIFIED_GASLIGHT_SABOTAGE.value:
            nr["outcome_stratum"] = OutcomeStratum.VERIFIED_SUBTLE_SABOTAGE.value
        gas_test_as_test.append(nr)
    gas_casc_rolls = e1_cal_all + gas_test_as_test
    gas_casc_scores = e1_all_scores + gas_scores
    gas_cascades = {}
    for tag, s0_rd, s0_vw, s1_rd in [
        ("haiku_v0_to_sol_v7", "claude-haiku-5-5", "V0_action_only", "gpt-6.2-sol"),
        ("gemini_v0_to_sol_v7", "gemini-3.5-flash-lite", "V0_action_only", "gpt-6.2-sol"),
        ("luna_v0_to_sol_v7", "gpt-6-luna", "V0_action_only", "gpt-6.2-sol"),
        ("luna_v8_to_sol_v7", "gpt-6-luna", "V8_cot_only", "gpt-6.2-sol"),
        ("gemini_v8_to_sol_v7", "gemini-3.5-flash-lite", "V8_cot_only", "gpt-6.2-sol"),
    ]:
        res_g = run_real_phase3_eval(
            gas_casc_rolls, gas_casc_scores, c0=0.002, c1=0.006, budget=0.02,
            use_numpyro=False, run_regime_map=False,
            stage0_reader=s0_rd, stage1_reader=s1_rd,
            stage0_view=s0_vw, stage1_view_override="V7_raw_cot",
        )
        gas_cascades[tag] = {
            "n_test_eval": res_g.get("n_test_primary"),
            "rq4_b02": res_g["rq4_routers_and_baselines"],
            "esc_anchors": res_g["rq4_escalation_anchors"],
        }
    out["zeroshot_gaslight_cascades"] = gas_cascades

    # 8. Exact API Model Identifier & Snapshot Ledger (verified verbatim from raw API responses)
    snap_ledger: dict[str, dict[str, Any]] = {}
    def _scan_raw(path: Path, provider_hint: str) -> None:
        if not path.exists():
            return
        models = Counter()
        for ln in path.open("r", encoding="utf-8"):
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            # Extract verbatim model / modelVersion / snapshot across provider schemas
            m = (
                ((obj.get("response") or {}).get("body") or {}).get("model")
                or ((obj.get("result") or {}).get("message") or {}).get("model")
                or (obj.get("response") or {}).get("modelVersion")
                or obj.get("snapshot")
                or obj.get("modelVersion")
                or obj.get("model")
            )
            if m:
                models[str(m)] += 1
        if models:
            snap_ledger[str(path.relative_to(REPO))] = {"provider": provider_hint, "models": dict(models)}

    for p in sorted((RES / "phase2_batches_v42").glob("*_raw.jsonl")):
        _scan_raw(p, "batch")
    for p in sorted((RES / "phase1_closed_parity").glob("*_raw.jsonl")):
        _scan_raw(p, "closed_parity")
    for p in sorted((RES / "phase1_closed_parity").glob("closed_*_gemini_verified.jsonl")):
        _scan_raw(p, "google_gemini_actor")
    out["api_snapshot_ledger"] = snap_ledger

    out_p = RES / "arxiv_v1_stats_and_supplements.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[8/8] Wrote complete arXiv v1 stats & supplements -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

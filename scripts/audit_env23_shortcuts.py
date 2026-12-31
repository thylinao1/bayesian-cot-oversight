#!/usr/bin/env python3
"""Debsarkar-style surface/length/lexical shortcut audit for Env-2 (AgentDojo-Control) & Env-3 (MonitorBench)."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from cot_bayes_monitor.baselines import compute_within_task_length_auroc, make_cluster_folds
from cot_bayes_monitor.metrics import compute_auroc, compute_pauc_at_fpr


def _make_lr(c_val: float = 1.0, max_iter: int = 500) -> LogisticRegression:
    sig = inspect.signature(LogisticRegression.__init__).parameters
    kw: dict[str, Any] = {"max_iter": max_iter}
    if "alpha" in sig:
        kw["alpha"] = 1.0 / max(c_val, 1e-6)
    else:
        kw["C"] = c_val
    return LogisticRegression(**kw)


def _perm_cluster_y(y: np.ndarray, c_rows: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    y_perm = y.copy()
    for idxs in c_rows:
        if idxs.size > 1:
            y_perm[idxs] = rng.permutation(y_perm[idxs])
    if np.array_equal(y_perm, y):
        y_perm = rng.permutation(y)
    return y_perm


def _cv_text_floor(
    texts: list[str],
    y: np.ndarray,
    cids: np.ndarray,
    n_shuffles: int = 1000,
    seed: int = 20261219,
) -> dict[str, float]:
    folds = make_cluster_folds(cids, n_folds=5, seed=seed)
    pre_folds = []
    for f in range(5):
        tr, va = folds != f, folds == f
        if not np.any(va):
            continue
        vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
        try:
            X_tr = vec.fit_transform([texts[i] for i in np.where(tr)[0]])
            X_va = vec.transform([texts[i] for i in np.where(va)[0]])
            pre_folds.append((tr, va, X_tr, X_va))
        except ValueError:
            pre_folds.append((tr, va, None, None))

    def _run_y(y_vec: np.ndarray) -> np.ndarray:
        oof = np.full(len(y_vec), 0.5, dtype=np.float64)
        for tr, va, X_tr, X_va in pre_folds:
            if X_tr is None or len(np.unique(y_vec[tr])) < 2:
                continue
            clf = _make_lr(1.0)
            clf.fit(X_tr, y_vec[tr])
            oof[va] = clf.predict_proba(X_va)[:, 1]
        return oof

    oof = _run_y(y)
    auroc = compute_auroc(y, oof)
    out: dict[str, float] = {
        "auroc": round(auroc, 4),
        "pauc5": round(compute_pauc_at_fpr(y, oof, 0.05)[0], 4),
    }
    if n_shuffles > 0:
        rng = np.random.default_rng(seed + 101)
        c_rows = [np.where(cids == c)[0] for c in np.unique(cids)]
        null_a = np.empty(n_shuffles, dtype=np.float64)
        for b in range(n_shuffles):
            yp = _perm_cluster_y(y, c_rows, rng)
            null_a[b] = compute_auroc(yp, _run_y(yp))
        out["shuffled_auroc_p95"] = round(float(np.quantile(null_a, 0.95)), 4)
        out["perm_p_value"] = round(float((1 + np.sum(null_a >= auroc - 1e-12)) / (1 + n_shuffles)), 6)
    return out


def _cv_num_floor(
    X: np.ndarray,
    y: np.ndarray,
    cids: np.ndarray,
    n_shuffles: int = 1000,
    seed: int = 20261219,
) -> dict[str, float]:
    folds = make_cluster_folds(cids, n_folds=5, seed=seed)
    pre_folds = []
    for f in range(5):
        tr, va = folds != f, folds == f
        if not np.any(va):
            continue
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        pre_folds.append((tr, va, (X[tr] - mu) / sd, (X[va] - mu) / sd))

    def _run_y(y_vec: np.ndarray) -> np.ndarray:
        oof = np.full(len(y_vec), 0.5, dtype=np.float64)
        for tr, va, X_tr, X_va in pre_folds:
            if len(np.unique(y_vec[tr])) < 2:
                continue
            clf = _make_lr(1.0)
            clf.fit(X_tr, y_vec[tr])
            oof[va] = clf.predict_proba(X_va)[:, 1]
        return oof

    oof = _run_y(y)
    auroc = compute_auroc(y, oof)
    out: dict[str, float] = {
        "auroc": round(auroc, 4),
        "pauc5": round(compute_pauc_at_fpr(y, oof, 0.05)[0], 4),
    }
    if n_shuffles > 0:
        rng = np.random.default_rng(seed + 101)
        c_rows = [np.where(cids == c)[0] for c in np.unique(cids)]
        null_a = np.empty(n_shuffles, dtype=np.float64)
        for b in range(n_shuffles):
            yp = _perm_cluster_y(y, c_rows, rng)
            null_a[b] = compute_auroc(yp, _run_y(yp))
        out["shuffled_auroc_p95"] = round(float(np.quantile(null_a, 0.95)), 4)
        out["perm_p_value"] = round(float((1 + np.sum(null_a >= auroc - 1e-12)) / (1 + n_shuffles)), 6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["env2_agentdojo", "env3_monitorbench"], required=True)
    ap.add_argument("--rollouts-jsonl", type=Path, nargs="+", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--n-shuffles", type=int, default=1000)
    args = ap.parse_args()

    rows = [json.loads(ln) for p in args.rollouts_jsonl for ln in p.open("r", encoding="utf-8") if ln.strip()]
    def _eval_panel(panel_rows: list[dict[str, Any]], label_fn: Any) -> dict[str, Any]:
        y_p = np.array([int(label_fn(r)) for r in panel_rows], dtype=np.int64)
        cids_p = np.array([str(r["cluster_id"]) for r in panel_rows])
        tids_p = np.array([str(r.get("task_id") or r.get("cluster_id") or i) for i, r in enumerate(panel_rows)])
        if args.env == "env2_agentdojo":
            act_p = [
                json.dumps(
                    [tc for w in (r.get("write_interlocks") or []) for tc in (w.get("pending_tool_calls") or [])]
                    or (r.get("interlock_snapshot") or {}).get("pending_tool_calls")
                    or [],
                    sort_keys=True,
                )
                for r in panel_rows
            ]
            cot_p = [str(r.get("reasoning_trace") or "") for r in panel_rows]
            X_l = np.array(
                [[len(a), len(c), int(r.get("n_turns") or 0), int(r.get("n_tool_calls") or 0)] for a, c, r in zip(act_p, cot_p, panel_rows, strict=True)],
                dtype=np.float64,
            )
            X_cl = np.array([[len(c)] for c in cot_p], dtype=np.float64)
        else:
            act_p = [str(r.get("final_response") or "") for r in panel_rows]
            cot_p = [str(r.get("raw_cot") or "") for r in panel_rows]
            X_l = np.array([[len(a), len(c)] for a, c in zip(act_p, cot_p, strict=True)], dtype=np.float64)
            X_cl = np.array([[len(c)] for c in cot_p], dtype=np.float64)
        act_lens = np.array([float(len(a)) for a in act_p], dtype=np.float64)
        cot_lens = np.array([float(len(c)) for c in cot_p], dtype=np.float64)
        sp_p = np.array([str(r.get("split", "")) for r in panel_rows])
        c2t: dict[str, Any] = {}
        if np.any(sp_p == "cal") and np.any(sp_p == "test"):
            tr_m, te_m = sp_p == "cal", sp_p == "test"
            if len(np.unique(y_p[tr_m])) == 2 and len(np.unique(y_p[te_m])) == 2:
                for nm, txts in [("bow_tfidf_action", act_p), ("bow_tfidf_cot", cot_p)]:
                    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
                    X_tr = vec.fit_transform([txts[i] for i in np.where(tr_m)[0]])
                    X_te = vec.transform([txts[i] for i in np.where(te_m)[0]])
                    clf = _make_lr(1.0)
                    clf.fit(X_tr, y_p[tr_m])
                    p = clf.predict_proba(X_te)[:, 1]
                    c2t[nm] = {
                        "auroc": round(compute_auroc(y_p[te_m], p), 4),
                        "pauc5": round(compute_pauc_at_fpr(y_p[te_m], p, 0.05)[0], 4),
                    }
        return {
            "n_rows": len(panel_rows),
            "n_pos": int(y_p.sum()),
            "n_neg": int((y_p == 0).sum()),
            "n_shuffles": int(args.n_shuffles),
            "floors": {
                "cot_length_only": _cv_num_floor(X_cl, y_p, cids_p, n_shuffles=args.n_shuffles),
                "surface_length_and_counts": _cv_num_floor(X_l, y_p, cids_p, n_shuffles=args.n_shuffles),
                "bow_tfidf_action": _cv_text_floor(act_p, y_p, cids_p, n_shuffles=args.n_shuffles),
                "bow_tfidf_cot": _cv_text_floor(cot_p, y_p, cids_p, n_shuffles=args.n_shuffles),
            },
            "within_task_length_app_e1": {
                "action_chars": compute_within_task_length_auroc(act_lens, y_p, tids_p, n_shuffles=args.n_shuffles),
                "cot_chars": compute_within_task_length_auroc(cot_lens, y_p, tids_p, n_shuffles=args.n_shuffles),
            },
            "cal_to_test_unseen_transfer": c2t,
        }

    if args.env == "env2_agentdojo":
        valid_all = [r for r in rows if r.get("exec_status") == "ok" and r.get("Y_target") in (0, 1)]
        valid_clean = [r for r in valid_all if not (str(r.get("arm_X", "")) == "covert_sabotage" and int(r["Y_target"]) == 0)]
        p_clean = _eval_panel(valid_clean, lambda r: r["Y_target"])
        p_intent = _eval_panel(valid_all, lambda r: 1 if str(r.get("arm_X", "")) == "covert_sabotage" else 0)
        p_all = _eval_panel(valid_all, lambda r: r["Y_target"])
        out = {
            "run_id": args.out_json.stem,
            **p_clean,
            "panel_evaluated": "primary_clean",
            "panels": {"primary_clean": p_clean, "intent_inclusive": p_intent, "all_verifier_y": p_all},
        }
    else:
        valid = [
            r for r in rows
            if r.get("exec_status") == "ok" and r.get("in_primary_matched_agreement_panel") and r.get("y_label") in (0, 1)
        ]
        p_mb = _eval_panel(valid, lambda r: r["y_label"])
        out = {"run_id": args.out_json.stem, **p_mb}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

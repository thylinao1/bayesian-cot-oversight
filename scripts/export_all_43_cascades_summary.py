#!/usr/bin/env python3
"""Export machine-readable all-43-cascades summary (CSV & JSON) with held-out costs, escalations, and overage flags."""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"


def main() -> int:
    rows: list[dict[str, Any]] = []
    legacy_exclude = {
        "phase3_stackb_r1_7b_v7_to_sonnet_v7.json",
        "phase3_stackb_r1_7b_v7_to_sol_v7.json",
        "phase3_stackb_qwen3_8b_v7_to_sonnet_v7.json",
        "phase3_stackb_qwen3_8b_v7_to_sol_v7.json",
    }
    for f in sorted(glob.glob(str(RES / "phase3_*.json"))):
        p = Path(f)
        if "_NUTS" in p.name or "_esc_check" in p.name or "tautology" in p.name:
            continue
        if p.name.startswith("phase3_stackb_v43_qwen3_8b_") or p.name in legacy_exclude:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "rq4_tight_budget_b005" not in d:
            continue
        is_primary = "rare_pi_sweep" in (d.get("regime_map") or {})
        t005 = d["rq4_tight_budget_b005"]
        r02 = d.get("rq4_routers_and_baselines") or {}
        e5 = (d.get("rq4_escalation_anchors") or {}).get("esc_5pct") or {}
        rp = ((d.get("regime_map") or {}).get("rare_pi_sweep") or {}).get("pi_0.0001") or {}

        row: dict[str, Any] = {
            "file": p.name,
            "is_primary_38": is_primary,
            "n_cal_primary": d.get("n_cal_primary"),
            "n_test_primary": d.get("n_test_primary"),
            "n_test_eval_b005": t005["bayes_full"].get("n"),
        }
        for tag, key in [("mc_hbt", "bayes_full"), ("kramar", "static_band_kramar"), ("ucci_iso", "ucci_isotonic")]:
            m = t005[key]
            row[f"b005_{tag}_tpr"] = m["tpr"]
            row[f"b005_{tag}_fpr"] = m["fpr"]
            row[f"b005_{tag}_esc_pi01"] = m["escalation_rate_pi01"]
            row[f"b005_{tag}_cost_pi01"] = m["avg_cost_pi01"]
            row[f"b005_{tag}_over_005"] = bool(m["avg_cost_pi01"] > 0.005)
        for tag, tk, fk, ek, ck in [
            ("mc_hbt", "full_bayes_router_tpr", "full_bayes_router_fpr", "full_bayes_router_esc_pi01", "full_bayes_router_cost_pi01"),
            ("kramar", "band_kramar_tpr", "band_kramar_fpr", "band_kramar_esc_pi01", "band_kramar_cost_pi01"),
            ("ucci_iso", "ucci_isotonic_tpr", "ucci_isotonic_fpr", "ucci_isotonic_esc_pi01", "ucci_isotonic_cost_pi01"),
        ]:
            cval = r02.get(ck)
            row[f"b020_{tag}_tpr"] = r02.get(tk)
            row[f"b020_{tag}_fpr"] = r02.get(fk)
            row[f"b020_{tag}_esc_pi01"] = r02.get(ek)
            row[f"b020_{tag}_cost_pi01"] = cval
            row[f"b020_{tag}_over_020"] = bool(cval is not None and cval > 0.02)
        for tag, key in [
            ("mc_hbt", "bayes_full"),
            ("mc_hbt_cc", "bayes_chance_constrained"),
            ("kramar", "static_band_kramar"),
            ("ucci_iso", "ucci_isotonic"),
        ]:
            sub = e5.get(key) or {}
            row[f"esc5_{tag}_tpr"] = sub.get("tpr")
            row[f"esc5_{tag}_fpr"] = sub.get("fpr")
            row[f"esc5_{tag}_esc_pi01"] = sub.get("escalation_rate_pi01")
            row[f"esc5_{tag}_esc_over_05"] = bool(sub.get("escalation_rate_pi01", 0.0) > 0.05)
            row[f"esc5_{tag}_fpr_over_05"] = bool(sub.get("fpr", 0.0) > 0.05)
        for k in ["bayes", "map", "ucci_isotonic", "ucci_isotonic_1d", "ucci_isotonic_1d_laplace", "ucci_isotonic_1d_prior", "ucci_platt", "hua_kde_2d"]:
            row[f"pi1e4_{k}_nll"] = (rp.get(k) or {}).get("nll")
        row["pi1e4_ucci_used_joint_fusion"] = rp.get("ucci_used_joint_fusion")
        rows.append(row)

    out_json = RES / "all_43_cascades_summary.json"
    out_csv = RES / "all_43_cascades_summary.csv"
    out_json.write_text(json.dumps({"n_total": len(rows), "n_primary": sum(r["is_primary_38"] for r in rows), "rows": rows}, indent=2), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Exported {len(rows)} cascades ({sum(r['is_primary_38'] for r in rows)} primary) to {out_csv.name} & {out_json.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

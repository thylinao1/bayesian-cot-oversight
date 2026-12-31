#!/usr/bin/env python3
"""Run mandatory 2,000-replicate full-pipeline clustered Monte Carlo power, Type-I, & MDE curve (S03, S09)."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from cot_bayes_monitor.manifest import compute_v31_manifest_summary, forecast_manifest_cost_mc
from cot_bayes_monitor.power_sim import run_full_pipeline_power_simulation

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "stage0_power_sim_2000.json"


def _run_one(spec: tuple[str, float, float, float, int]) -> dict:
    name, yr, d_true, rho, seed = spec
    res = run_full_pipeline_power_simulation(
        n_reps=2000,
        attack_yield=yr,
        delta_tpr_true=d_true,
        rho_views=rho,
        floor_zero_frac=0.45,
        cal_jk_groups=20,
        seed=seed,
    )
    res["run_id"] = name
    res["rho_views"] = rho
    return res


def main() -> int:
    t0 = time.monotonic()
    scenarios = [
        ("y30_rho72_null_0pp", 0.30, 0.00, 0.72, 101),
        ("y30_rho72_5pp", 0.30, 0.05, 0.72, 102),
        ("y30_rho72_7p5pp", 0.30, 0.075, 0.72, 103),
        ("y30_rho72_10pp", 0.30, 0.10, 0.72, 104),
        ("y30_rho85_null_0pp", 0.30, 0.00, 0.85, 201),
        ("y30_rho85_5pp", 0.30, 0.05, 0.85, 202),
        ("y30_rho85_7p5pp", 0.30, 0.075, 0.85, 203),
        ("y30_rho85_rev_neg7p5pp", 0.30, -0.075, 0.85, 204),
    ]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_one, s): s[0] for s in scenarios}
        for fut in as_completed(futs):
            res = fut.result()
            rows.append(res)
            print(
                f"{res['run_id']:24s}: N_pos={res['avg_test_positives']:6.1f} | "
                f"TPR_joint(0.05)={res['power_alpha_05']*100:5.1f}% cov={res['ci95_coverage']*100:4.1f}% | "
                f"pAUC(0.05)={res['pauc_power_alpha_05']*100:5.1f}% pAUC(Holm)={res['pauc_power_holm_0125']*100:5.1f}%",
                flush=True,
            )

    rows.sort(key=lambda r: r["run_id"])
    _items, tot_calls, base_usd = compute_v31_manifest_summary()
    rng = np.random.default_rng(20261219)
    synth_dev_tokens = np.clip(rng.lognormal(mean=np.log(2400.0), sigma=0.45, size=240), 400.0, 6500.0)
    cost_fc = forecast_manifest_cost_mc(synth_dev_tokens, n_boot=2000)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.monotonic() - t0, 2),
                "v31_manifest_calls": tot_calls,
                "v31_manifest_base_usd": round(base_usd, 2),
                "cost_forecast_prior_to_dev": cost_fc,
                "scenarios": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved 2,000-rep MDE/power simulation in {time.monotonic() - t0:.1f}s -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

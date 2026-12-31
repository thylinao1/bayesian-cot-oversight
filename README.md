# Multi-Cue Bayesian Oversight for Chain-of-Thought Monitoring and Two-Stage Safety Cascades

Code, frozen evaluation manifests, and aggregated result artifacts for **"Multi-Cue Bayesian Oversight for Chain-of-Thought Monitoring and Two-Stage Safety Cascades"** (Maksim Silchenko, School of Computing, National University of Singapore, December 2026).

## Overview

This repository accompanies the December 2026 preprint manuscript and provides the evaluation harness, confounder audits, off-policy white-box activation probes, forced reasoning-prefix transplants, and **Multi-Cue Hierarchical Bayesian Tobit (MC-HBT)** two-stage oversight cascade library across three deterministic environments:

1. **Coding Sabotage (BigCodeBench-Instruct / BCB-Core & Gaslight-Test):** Disjoint Dev/Cal/Test task clusters with lossless comment stripping, surface/lexical shortcut audits, three-lab closed API summary observations (Google Cal split, Anthropic Test, OpenAI Test), and benign-framing stress tests.
2. **Controlled Multi-Turn Enterprise Tool Use (AgentDojo-Control):** Atomic user/injection splits across all four AgentDojo v1.2.2 suites with deterministic token- and sentence-level prompt-echo scrub ablations.
3. **Clinical and Legal Cue Reliance (MonitorBench 165):** Matched improper cue flips versus benign independent agreements across 65 clinical ICD-10 and 100 legal judgment cases.
4. **MC-HBT Calibration & Monotone-Interval Routing:** Score-scale two-component Gaussian-contamination logit-Tobit likelihood, coupled weighted-PAVA discrete monotone likelihood-ratio (MLR) projection (internal Law-of-Total-Expectation discrepancy `< 1e-15` on positive-mass rows), exact `O(K_0)` fixed-multiplier monotone-interval Bellman updates (given `O(K_0 K_1)` Stage-1 costs), finite-grid lower-convex-hull budget mixing, approximate Pareto-screened escalation search (`36` lower / `48` upper frontier caps), 4-chain float64 JAX/NumPyro NUTS diagnostics, and six comparator families (Kramar et al. App. E randomized bands, adapted gated UCCI/CAUC-Isotonic and Platt, smoothed and unsmoothed 1D isotonic, standardized Hua 2D KDE, Conformal Risk Control, and Hoeffding-Bentkus PAC UCB).

## Availability & Reproducibility Scope

- **Directly reproducible without paid APIs or GPUs:**
  - Mathematical and routing regression tests (`tests/test_core_invariants.py`), including exact `k^2 * Sigma + R` wide-component covariance tests for the NUTS adapter.
  - Manuscript-to-JSON numeric, citation, and invariant verification (`scripts/verify_paper_tex_parity.py`).
  - All 4 vector PDF/PNG figures (`scripts/build_arxiv_v1_figures.py`), generated programmatically from `results/`.
  - All-43-cascades held-out cost, escalation, and rare-event supplement (`results/all_43_cascades_summary.csv`, `scripts/export_all_43_cascades_summary.py`).
  - Local LaTeX compilation of `paper/main.tex`.
- **Not redistributed in this repository:** Raw per-rollout LLM API transcript logs, raw provider billing records, individual MCMC chains, and unaggregated per-repeat resample dumps. Rerunning full LLM monitoring, GPU activation probes, prefix transplants, or 4-chain NUTS fits requires live API credentials or GPU/CPU compute.

## Artifact-to-Table Map

- **Tables 1, 4--8 (monitoring, shortcut audits, action-missed recovery, closed APIs, & tool-use scrubbing):** `results/arxiv_v1_stats_and_supplements.json` (`table1_env1_open_test`, `table2_env1_closed`, `table2d_env2_open_test`, `table2d_env2_scrub_test`, `table2c_env3_open_test`), `results/phase1_open_bcb/debsarkar_shortcut_audit_cal_test_core.json`, `results/env2_agentdojo_open/scrub_ablation/env2_scrub_ablation_summary.json`, and `results/phase3_env1_tautology_audit.json`.
- **Tables 2--3 (API identifiers, call counts, & dataset sizes):** `results/arxiv_v1_stats_and_supplements.json` (`exact_table8_call_counts`) and `data/frozen/` split manifests.
- **Table 9 (4-chain float64 NUTS diagnostics):** Six `results/*_NUTS_v3.json` files and `results/smoke/numpyro_nuts_v43_verify.json`.
- **Tables 10--12 (all 43 cascades / 38 primary sweeps):** `results/all_43_cascades_summary.csv`, `results/all_43_cascades_summary.json`, and individual `results/phase3_*.json` files.
- **Tables 13--14 (activation probes on coding & under shift):** `results/stack_b_probes_v43/`, `results/stack_b_v44/`, `results/audit-20261230/probes/`, and `results/audit-20261230/onpolicy/` (aligned EMA files in `audit-20261230/probes/` supersede earlier unaligned `v43` variants).
- **Table 15 (forced reasoning prefixes):** `results/module4_faithfulness/`, `results/module4_v44/`, and `results/audit-20261230/mod4/`.

## Quickstart & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run linter and mathematical/routing invariant tests
ruff check src/ scripts/ tests/
PYTHONPATH=src pytest -v tests/test_core_invariants.py

# 2. Verify raw-JSON-to-manuscript numeric and citation parity
python scripts/verify_paper_tex_parity.py

# 3. Regenerate all four vector figures from results/ (requires matplotlib)
python scripts/build_arxiv_v1_figures.py

# 4. Regenerate the all-43-cascades CSV/JSON supplement
python scripts/export_all_43_cascades_summary.py
```

Optional full hierarchical MCMC (`scripts/verify_numpyro_nuts.py`) requires `pip install -e ".[bayes]"` (JAX + NumPyro in float64). Note that `mcmc_numpyro.py`, `bayes_models.py`, and `router.py` evaluate exact `k^2 * Sigma + R` wide-component covariance when random effects are marginalized; the archived predictive comparison columns in `*_NUTS_v3.json` and `numpyro_nuts_v43_verify.json` predate this fix (documented in Appendix D of the paper).

## Citation

```bibtex
@misc{silchenko2026mchbt,
  title={Multi-Cue Bayesian Oversight for Chain-of-Thought Monitoring and Two-Stage Safety Cascades},
  author={Silchenko, Maksim},
  year={2026},
  month={dec},
  note={Preprint manuscript; code at https://github.com/thylinao1/bayesian-cot-oversight}
}
```

## License

MIT License. See [LICENSE](./LICENSE).

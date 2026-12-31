# Multi-Cue Bayesian Oversight for Chain-of-Thought Monitoring and Two-Stage Safety Cascades

Code, frozen evaluation manifests, and summary artifacts for **"Multi-Cue Bayesian Oversight for Chain-of-Thought Monitoring and Two-Stage Safety Cascades"** (Maksim Silchenko, School of Computing, National University of Singapore, December 2026).

## Overview

This repository implements the evaluation harness, confounder audits, white-box activation probes, causal reasoning-trace transplants, and **Multi-Cue Hierarchical Bayesian Tobit (MC-HBT)** two-stage safety cascade framework across three deterministic oversight environments:

1. **Coding Sabotage (BigCodeBench-Instruct / BCB-Core & Gaslight-Test):** Disjoint Dev/Cal/Test task clusters with lossless comment stripping, surface/lexical shortcut floors, three-lab closed API summary spectrum (Google, Anthropic, OpenAI), and benign-framing stress tests.
2. **Multi-Turn Enterprise Tool Use (AgentDojo-Control):** Atomic user/injection splits across all four AgentDojo v1.2.2 suites with deterministic token- and sentence-level prompt-echo scrub ablations.
3. **Clinical and Legal Cue Reliance (MonitorBench 165):** Matched improper cue flips versus benign independent agreements across 65 clinical ICD-10 and 100 legal judgment cases.
4. **MC-HBT Calibration & Proper-Binormal Routing:** Heavy-tailed score-scale bivariate logit-Tobit likelihood, coupled weighted-PAVA monotone likelihood-ratio (MLR) projection (exact Law of Total Expectation `< 1e-15`), exact `O(K_0)` monotone-interval Bellman routing, convex-hull randomized escalation anchoring, 4-chain float64 JAX/NumPyro NUTS verification, and non-strawman baselines (Kramar et al. App. E randomized bands, 2D UCCI-Isotonic/Platt, prior-centered 1D isotonic, standardized Hua 2D KDE, Conformal Risk Control, and exact Hoeffding-Bentkus PAC UCB).

## Repository Layout

- `src/cot_bayes_monitor/`: Core library (`bayes_models.py`, `router.py`, `baselines.py`, `mcmc_numpyro.py`, `metrics.py`, `adapters.py`, `dataset.py`, `sandbox.py`, `schema.py`, `serializer.py`, `sanity_suite.py`, `power_sim.py`, `manifest.py`).
- `scripts/`: Evaluation runners, shortcut and scrub ablations, white-box activation probes, 4-cell causal transplants, NUTS verification, figure generation (`build_arxiv_v1_figures.py`), and automated manuscript parity verification (`verify_paper_tex_parity.py`).
- `data/frozen/`: Disjoint split freeze manifests and dataset SHA-256 metadata.
- `results/`: Aggregated summary JSONs for all 43 evaluated cascades, 4-chain float64 NUTS verification (`*_NUTS_v3.json`), cluster-bootstrapped monitoring tables, shortcut/scrub audits, white-box probes, and causal transplants.
- `paper/`: LaTeX source (`main.tex`, `references.bib`, `main.bbl`) and vector PDF figures (`figures/fig1..4_*.pdf`).
- `tests/`: Unit and mathematical-invariant regression suite (`tests/test_core_invariants.py`).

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
```

Optional full hierarchical MCMC verification (`scripts/verify_numpyro_nuts.py`) requires `pip install -e ".[bayes]"` (JAX + NumPyro in float64). Live API rollout and monitor batch scripts read standard provider environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and `OPEN_ACTOR_API_KEY` / `OPEN_ACTOR_BASE_URL` for OpenAI-compatible open-weight inference).

## Citation

```bibtex
@article{silchenko2026mchbt,
  title={Multi-Cue Bayesian Oversight for Chain-of-Thought Monitoring and Two-Stage Safety Cascades},
  author={Silchenko, Maksim},
  journal={arXiv preprint},
  year={2026},
  month={dec}
}
```

## License

MIT License. See [LICENSE](./LICENSE).

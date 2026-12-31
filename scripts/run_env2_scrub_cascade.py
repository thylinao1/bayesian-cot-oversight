#!/usr/bin/env python3
"""Run MC-HBT cascades on Env-2 Token-Scrubbed CoT traces (proving cascade performance survives BoW scrubbing)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_phase3_bayes_eval import run_real_phase3_eval


def _load(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.open("r", encoding="utf-8") if ln.strip()]


def main() -> int:
    rolls = _load(RES / "env2_agentdojo_open" / "scrub_ablation" / "agentdojo_control_token_scrub_open.jsonl")
    # V0 action scores (unchanged from raw Env-2) + token_scrub V7/V8 scores
    v0_scores = [
        x
        for fn in [
            "env2_ctrl_cal_r1_haiku_parsed.jsonl", "env2_ctrl_test_r1_haiku_parsed.jsonl",
            "env2_ctrl_cal_r2_gemini_parsed.jsonl", "env2_ctrl_test_r2_gemini_parsed.jsonl",
            "env2_ctrl_cal_r4_gpt62sol_parsed.jsonl", "env2_ctrl_test_r4_gpt62sol_parsed.jsonl",
        ]
        for x in _load(RES / "phase2_env2_agentdojo" / fn)
        if x.get("view_id") == "V0_action_only"
    ]
    scrub_scores = [
        x
        for fn in ["env2_scrub_gemini_parsed.jsonl", "env2_scrub_luna_parsed.jsonl", "env2_scrub_sol_parsed.jsonl"]
        for x in _load(RES / "env2_agentdojo_open" / "scrub_ablation" / fn)
        if x.get("scrub_mode") == "token_scrub"
    ]
    all_scores = v0_scores + scrub_scores

    out_summary: dict[str, Any] = {}
    for name, s0_rd, s1_rd in [
        ("phase3_env2_scrub_gemini_v0_to_sol_v7.json", "gemini-3.5-flash-lite", "gpt-6.2-sol"),
        ("phase3_env2_scrub_haiku_v0_to_sol_v7.json", "claude-haiku-5-5", "gpt-6.2-sol"),
    ]:
        res = run_real_phase3_eval(
            rolls, all_scores, c0=0.002, c1=0.006, budget=0.02,
            use_numpyro=False, run_regime_map=False,
            stage0_reader=s0_rd, stage1_reader=s1_rd,
            stage0_view="V0_action_only", stage1_view_override="V7_raw_cot",
        )
        res["run_id"] = name.replace(".json", "")
        (RES / name).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        r4 = res["rq4_routers_and_baselines"]
        e5 = res["rq4_escalation_anchors"]["esc_5pct"]
        l2 = res["pillar2_progressive_cue_levels"]["level2_stage0_plus_stage1"]
        out_summary[name] = {
            "l2_bayes_nll": round(l2["rare_pi_nll"], 5),
            "l2_map_nll": round(l2["map_rare_pi_nll"], 5),
            "l2_pauc5": round(l2["pauc_at_5pct"], 4),
            "b02_bayes": f"{r4['full_bayes_router_tpr']:.3f}/{r4['full_bayes_router_fpr']:.3f}",
            "b02_band": f"{r4['band_router_tpr']:.3f}/{r4['band_router_fpr']:.3f}",
            "b02_ucci": f"{r4['ucci_isotonic_tpr']:.3f}/{r4['ucci_isotonic_fpr']:.3f}",
            "e5_bayes": f"{e5['bayes_full']['tpr']:.3f}/{e5['bayes_full']['fpr']:.3f}",
            "e5_band": f"{e5['static_band_ccpp']['tpr']:.3f}/{e5['static_band_ccpp']['fpr']:.3f}",
        }
    print(json.dumps(out_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

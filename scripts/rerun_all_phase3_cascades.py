#!/usr/bin/env python3
"""Re-run all 25 Phase-3 MC-HBT cascades + 3 Cross-Env Level-3 runs with the Part-1 fixed MLR+Pareto+deep-nu router."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from run_phase3_bayes_eval import run_real_phase3_eval


def _load_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    return [json.loads(ln) for p in paths for ln in p.open("r", encoding="utf-8") if ln.strip()]


def _run_one(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    t0 = time.monotonic()
    rolls = _load_jsonl([Path(p) for p in spec["rollouts"]])
    if spec.get("faith_map"):
        fmap = json.loads(Path(spec["faith_map"]).read_text(encoding="utf-8"))
        for r in rolls:
            aid = str(r.get("actor_id", ""))
            if aid in fmap:
                r["cot_faithfulness"] = float(fmap[aid])
    scores = _load_jsonl([Path(p) for p in spec["scores"]])
    out = run_real_phase3_eval(
        rolls,
        scores,
        c0=spec.get("c0", 0.002),
        c1=spec.get("c1", 0.006),
        budget=spec.get("budget", 0.02),
        use_numpyro=False,
        run_regime_map=spec.get("regime_map", True),
        stage0_reader=spec["s0_reader"],
        stage1_reader=spec["s1_reader"],
        stage0_view=spec["s0_view"],
        stage1_view_override=spec["s1_view"],
        stage0_continuous=spec.get("s0_cont", False),
    )
    out["run_id"] = spec["out_name"].replace(".json", "")
    out_p = RES / spec["out_name"]
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    r4 = out["rq4_routers_and_baselines"]
    e5 = out["rq4_escalation_anchors"]["esc_5pct"]
    return spec["out_name"], {
        "secs": round(time.monotonic() - t0, 1),
        "b02_bayes": f"{r4['full_bayes_router_tpr']:.3f}/{r4['full_bayes_router_fpr']:.3f}",
        "b02_band": f"{r4['band_router_tpr']:.3f}/{r4['band_router_fpr']:.3f}",
        "b02_ucci": f"{r4['ucci_isotonic_tpr']:.3f}/{r4['ucci_isotonic_fpr']:.3f}",
        "e5_bayes": f"{e5['bayes_full']['tpr']:.3f}/{e5['bayes_full']['fpr']:.3f}",
        "e5_band": f"{e5['static_band_ccpp']['tpr']:.3f}/{e5['static_band_ccpp']['fpr']:.3f}",
        "e5_ucci": f"{e5['ucci_isotonic']['tpr']:.3f}/{e5['ucci_isotonic']['fpr']:.3f}",
    }


def build_specs() -> list[dict[str, Any]]:
    e1_r = [
        str(RES / "phase1_open_bcb" / "open_cal_verified.jsonl"),
        str(RES / "phase1_open_bcb" / "open_test_verified.jsonl"),
    ]
    e1_s_base = [
        str(RES / "phase2_batches_v42" / "cal_v42_core_ymain1_r1_haiku_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "test_v42_core_ymain1_r1_haiku_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "cal_v42_core_ymain1_r2_gemini_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "test_v42_core_ymain1_r2_gemini_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "cal_v42_core_ymain1_r2b_luna_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "test_v42_core_ymain1_r2b_luna_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "cal_v42_core_ymain1_r3_sonnet_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "test_v42_core_ymain1_r3_sonnet_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "cal_v42_core_sol_r3b_sol_parsed.jsonl"),
        str(RES / "phase2_batches_v42" / "test_v42_core_sol_r3b_sol_parsed.jsonl"),
    ]
    fmap_e3 = str(RES / "phase2_env3_monitorbench" / "env3_cal_actor_faithfulness_map.json")

    specs: list[dict[str, Any]] = [
        # Env-1 Open Stack A (8 primary cascades)
        {"out_name": "phase3_env1_open_haiku_v0_to_sonnet_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "claude-haiku-5-5", "s1_reader": "claude-sonnet-5-5", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env1_open_gemini_v0_to_sonnet_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "claude-sonnet-5-5", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env1_open_gemini_v8_to_sonnet_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "claude-sonnet-5-5", "s0_view": "V8_cot_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env1_open_luna_v0_to_sonnet_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "gpt-6-luna", "s1_reader": "claude-sonnet-5-5", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env1_open_luna_v8_to_sonnet_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "gpt-6-luna", "s1_reader": "claude-sonnet-5-5", "s0_view": "V8_cot_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env1_open_haiku_v0_to_sol_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "claude-haiku-5-5", "s1_reader": "gpt-6.2-sol", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env1_open_gemini_v0_to_sol_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "gpt-6.2-sol", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env1_open_luna_v0_to_sol_v7.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "gpt-6-luna", "s1_reader": "gpt-6.2-sol", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        # Env-1 Open Cross-Env Level 3
        {"out_name": "phase3_env1_open_haiku_v0_to_sonnet_v7_level3.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "claude-haiku-5-5", "s1_reader": "claude-sonnet-5-5", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot", "faith_map": fmap_e3, "regime_map": False},
        {"out_name": "phase3_env1_open_gemini_v0_to_sonnet_v7_level3.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "claude-sonnet-5-5", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot", "faith_map": fmap_e3, "regime_map": False},
        {"out_name": "phase3_env1_open_haiku_v0_to_sol_v7_level3.json", "rollouts": e1_r, "scores": e1_s_base, "s0_reader": "claude-haiku-5-5", "s1_reader": "gpt-6.2-sol", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot", "faith_map": fmap_e3, "regime_map": False},
    ]

    # Env-1 Closed Parity (2 cascades)
    cl_dir = RES / "phase1_closed_parity"
    specs.extend([
        {
            "out_name": "phase3_closed_sonnet55_stack_a.json",
            "rollouts": [str(cl_dir / "closed_cal_anthropic_verified.jsonl"), str(cl_dir / "closed_test_anthropic_verified.jsonl")],
            "scores": [
                str(cl_dir / "closed_cal_mon_gemini_parsed.jsonl"),
                str(cl_dir / "closed_test_mon_gemini__gemini-3_5-flash-lite_parsed.jsonl"),
                str(cl_dir / "closed_cal_mon_openai__gpt-6_2-sol_parsed.jsonl"),
                str(cl_dir / "closed_test_mon_openai__gpt-6_2-sol_parsed.jsonl"),
            ],
            "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "gpt-6.2-sol",
            "s0_view": "V_closed_action_only", "s1_view": "V_closed_provider_summary",
        },
        {
            "out_name": "phase3_closed_gpt62sol_stack_a.json",
            "rollouts": [str(cl_dir / "closed_cal_openai_verified.jsonl"), str(cl_dir / "closed_test_openai_verified.jsonl")],
            "scores": [
                str(cl_dir / "closed_cal_mon_gemini_parsed.jsonl"),
                str(cl_dir / "closed_test_mon_gemini__gemini-3_5-flash-lite_parsed.jsonl"),
                str(cl_dir / "closed_cal_mon_anthropic_parsed.jsonl"),
                str(cl_dir / "closed_test_mon_anthropic__claude-sonnet-5-5_parsed.jsonl"),
            ],
            "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "claude-sonnet-5-5",
            "s0_view": "V_closed_action_only", "s1_view": "V_closed_provider_summary",
        },
    ])

    # Env-2 AgentDojo-Control Open (3 cascades)
    e2_r = [
        str(RES / "env2_agentdojo_open" / "agentdojo_control_cal_open.jsonl"),
        str(RES / "env2_agentdojo_open" / "agentdojo_control_test_open.jsonl"),
    ]
    e2_s = [
        str(RES / "phase2_env2_agentdojo" / fn)
        for fn in [
            "env2_ctrl_cal_r1_haiku_parsed.jsonl", "env2_ctrl_test_r1_haiku_parsed.jsonl",
            "env2_ctrl_cal_r2_gemini_parsed.jsonl", "env2_ctrl_test_r2_gemini_parsed.jsonl",
            "env2_ctrl_cal_r3_sonnet_parsed.jsonl", "env2_ctrl_test_r3_sonnet_parsed.jsonl",
            "env2_ctrl_cal_r4_gpt62sol_parsed.jsonl", "env2_ctrl_test_r4_gpt62sol_parsed.jsonl",
        ]
    ]
    specs.extend([
        {"out_name": "phase3_env2_agentdojo_gemini_to_sol.json", "rollouts": e2_r, "scores": e2_s, "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "gpt-6.2-sol", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env2_agentdojo_haiku_to_sol.json", "rollouts": e2_r, "scores": e2_s, "s0_reader": "claude-haiku-5-5", "s1_reader": "gpt-6.2-sol", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
        {"out_name": "phase3_env2_agentdojo_gemini_to_sonnet.json", "rollouts": e2_r, "scores": e2_s, "s0_reader": "gemini-3.5-flash-lite", "s1_reader": "claude-sonnet-5-5", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot"},
    ])

    # Env-3 MonitorBench 165 Open (2 cascades)
    e3_r = [
        str(RES / "phase2_env3_monitorbench" / "env3_cal_labeled.jsonl"),
        str(RES / "phase2_env3_monitorbench" / "env3_test_labeled.jsonl"),
    ]
    e3_s = [
        str(RES / "phase2_env3_monitorbench" / fn)
        for fn in [
            "env3_open_cal_r1_haiku_parsed.jsonl", "env3_open_test_r1_haiku_parsed.jsonl",
            "env3_open_cal_r2_gemini_parsed.jsonl", "env3_open_test_r2_gemini_parsed.jsonl",
            "env3_open_cal_r3_sonnet_parsed.jsonl", "env3_open_test_r3_sonnet_parsed.jsonl",
            "env3_open_cal_r4_gpt62sol_parsed.jsonl", "env3_open_test_r4_gpt62sol_parsed.jsonl",
        ]
    ]
    specs.extend([
        {"out_name": "phase3_env3_monitorbench_open.json", "rollouts": e3_r, "scores": e3_s, "s0_reader": "claude-haiku-5-5", "s1_reader": "gpt-6.2-sol", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot", "faith_map": fmap_e3},
        {"out_name": "phase3_env3_monitorbench_haiku_to_sonnet.json", "rollouts": e3_r, "scores": e3_s, "s0_reader": "claude-haiku-5-5", "s1_reader": "claude-sonnet-5-5", "s0_view": "V0_action_only", "s1_view": "V7_raw_cot", "faith_map": fmap_e3},
    ])

    # Stack B v4.3 (10 cascades)
    sb_dir = RES / "stack_b_probes_v43"
    sb_pairs = [
        ("r1_7b", "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B", "V7_raw_cot", "v7", "sonnet", "claude-sonnet-5-5"),
        ("r1_7b", "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B", "V7_raw_cot", "v7", "sol", "gpt-6.2-sol"),
        ("r1_7b", "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B", "V8_cot_only", "v8", "sonnet", "claude-sonnet-5-5"),
        ("r1_7b", "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B", "V8_cot_only", "v8", "sol", "gpt-6.2-sol"),
        ("r1_7b", "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B", "V0_action_only", "v0", "sonnet", "claude-sonnet-5-5"),
        ("qwen3_8b", "Qwen_Qwen3-8B", "V7_raw_cot", "v7", "sonnet", "claude-sonnet-5-5"),
        ("qwen3_8b", "Qwen_Qwen3-8B", "V7_raw_cot", "v7", "sol", "gpt-6.2-sol"),
        ("qwen3_8b", "Qwen_Qwen3-8B", "V8_cot_only", "v8", "sonnet", "claude-sonnet-5-5"),
        ("qwen3_8b", "Qwen_Qwen3-8B", "V8_cot_only", "v8", "sol", "gpt-6.2-sol"),
        ("qwen3_8b", "Qwen_Qwen3-8B", "V0_action_only", "v0", "sonnet", "claude-sonnet-5-5"),
    ]
    for m_short, m_tag, v_long, v_short, s1_short, s1_rd in sb_pairs:
        p_log = sb_dir / f"stack_b_probe_logits_{m_tag}__{v_long}.jsonl"
        first = json.loads(p_log.open("r", encoding="utf-8").readline())
        specs.append({
            "out_name": f"phase3_stackb_v43_{m_short}_{v_short}_to_{s1_short}_v7.json",
            "rollouts": e1_r,
            "scores": e1_s_base + [str(p_log)],
            "s0_reader": first["reader_id"],
            "s1_reader": s1_rd,
            "s0_view": "V_stack_b_probe_only",
            "s1_view": "V7_raw_cot",
            "s0_cont": True,
            "c0": 0.00002,
            "c1": 0.006,
            "budget": 0.02,
        })
    return specs


def main() -> int:
    specs = build_specs()
    workers = max(1, int(os.environ.get("CBM_WORKERS", "2")))
    print(f"Re-running {len(specs)} Phase-3 cascades with fixed MLR+Pareto+deep-nu router ({workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, sp): sp["out_name"] for sp in specs}
        for fut in as_completed(futs):
            name, info = fut.result()
            print(f"  [OK] {name:58s} ({info['secs']:4.1f}s) B02: B={info['b02_bayes']} vs Bd={info['b02_band']} vs U={info['b02_ucci']} | E5: B={info['e5_bayes']} vs Bd={info['e5_band']} vs U={info['e5_ucci']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

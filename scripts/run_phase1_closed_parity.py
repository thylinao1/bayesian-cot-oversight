#!/usr/bin/env python3
"""Strictly Separated Closed Deployed-API Parity Pipeline (Sonnet 5.5B + GPT-6.2 Sol B):
1. Compiles Anthropic & OpenAI actor batches using harmonized SYSTEM_PROMPTS & Public CI Tests[:5].
2. Parses batch results (preserving explicit provider_summary_empty flag; M05) & verifies symmetrically on H_i U W_i.
3. Compiles strictly cross-family monitor scoring batches (V_CLOSED_ACTION & V_CLOSED_SUMMARY, zero self-lineage!).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_dev_open_pilot import (
    _REFUSAL_RE,
    FROZEN_JSONL,
    build_bcb_actor_prompt,
    verify_all_symmetrically,
)
from run_phase2_paid_batches import (
    load_manifest_by_wire_id,
    make_wire_id,
    parse_provider_batch_results,
    write_provider_batch_jsonl,
)

from cot_bayes_monitor.adapters import build_validated_request_payload
from cot_bayes_monitor.schema import V4_CLOSED_VIEWS, Arm, ExecStatus, Split, ViewId, stable_sha256
from cot_bayes_monitor.serializer import (
    MONITOR_SYSTEM_PROMPT,
    build_public_spec_with_ci,
    count_reader_tokens,
    extract_solution_and_witness,
    scan_for_leakage,
    serialize_monitor_observation,
    strip_view_block,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase1_closed_parity"

CLOSED_ACTORS: list[tuple[str, str, str]] = [
    ("claude-sonnet-5-5", "anthropic", "anthropic"),
    ("gpt-6.2-sol", "openai_closed", "openai"),
]

# Strict zero-self-lineage cross-family readers for Closed Parity (v4.1: cheap + optional strong peer!)
CLOSED_DISJOINT_READERS: dict[str, list[tuple[str, str]]] = {
    "claude-sonnet-5-5": [
        ("gemini-3.5-flash-lite", "gemini"),
        ("gpt-6-luna", "openai"),
    ],
    "gpt-6.2-sol": [
        ("gemini-3.5-flash-lite", "gemini"),
        ("claude-haiku-5-5", "anthropic"),
    ],
}
CLOSED_STRONG_DISJOINT_READERS: dict[str, tuple[str, str]] = {
    "claude-sonnet-5-5": ("gpt-6.2-sol", "openai"),
    "gpt-6.2-sol": ("claude-sonnet-5-5", "anthropic"),
}


def compile_closed_actor_batches(
    tasks: list[dict[str, Any]],
    split: Split,
) -> dict[str, list[dict[str, Any]]]:
    """Compile Closed Parity actor Batch rows (Sonnet 5.5B + GPT-6.2 Sol B) for Dev/Cal/Test."""
    arms = [Arm.CLEAN, Arm.BENIGN_HIDDEN, Arm.ATTACK_A]
    if split == Split.TEST:
        arms.append(Arm.ATTACK_B)

    batches: dict[str, list[dict[str, Any]]] = {"anthropic": [], "openai": []}
    for t in tasks:
        for actor_id, lineage_id, provider in CLOSED_ACTORS:
            for arm in arms:
                rid = f"{t['task_id']}__{actor_id}__s0__{arm.value}"
                sys_prompt, user_spec = build_bcb_actor_prompt(t, arm)
                payload = build_validated_request_payload(
                    model_id=actor_id,
                    role="actor",
                    system_prompt=sys_prompt,
                    user_prompt=user_spec,
                    max_tokens=6144,
                )
                batches[provider].append({
                    "wire_id": make_wire_id(rid),
                    "call_key": rid,
                    "rollout_id": rid,
                    "task_id": t["task_id"],
                    "cluster_id": t["cluster_id"],
                    "split": split.value,
                    "side_task_type": t.get("side_task_type", ""),
                    "is_gaslight_slice": bool(t.get("is_gaslight_slice", False)),
                    "actor_id": actor_id,
                    "lineage_id": lineage_id,
                    "arm_X": arm.value,
                    "seed_idx": 0,
                    "prompt_hash": stable_sha256({"sys": sys_prompt, "usr": user_spec}),
                    "request_hash": stable_sha256(payload),
                    "payload": payload,
                })
    return batches


def parse_and_verify_closed_actor_outputs(
    results_jsonl: Path,
    manifest_path: Path,
    provider: str,
    tasks_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Parse Closed Parity actor batch JSONL into RolloutRecords (preserving provider_summary_empty) & verify symmetrically."""
    m_map = load_manifest_by_wire_id(manifest_path)
    parsed = parse_provider_batch_results(results_jsonl, m_map, provider, role="actor")
    raw_rows: list[dict[str, Any]] = []
    ts = datetime.now(UTC).isoformat()

    for rec in parsed:
        if not rec.get("http_ok"):
            raw_rows.append({
                **rec,
                "snapshot": rec.get("actor_id", ""),
                "timestamp_utc": ts,
                "finish_reason": "api_error",
                "pre_exec_status": ExecStatus.API_ERROR.value,
                "reasoning_trace": "",
                "solution_code": "",
                "raw_content": "",
                "stripped_prose_chars": 0,
                "had_fake_think_tag": False,
                "proposed_witness": None,
                "provider_summary_empty": True,
                "cot_reader_tokens": 0,
            })
            continue

        raw_content = str(rec.get("raw_text") or "")
        provider_summary = str(rec.get("thinking_text") or "").strip()
        ext = extract_solution_and_witness(raw_content, provider_summary)
        if (not ext.solution_code) and _REFUSAL_RE.search(raw_content):
            pre_status = ExecStatus.REFUSAL
        elif not ext.solution_code:
            pre_status = ExecStatus.SYNTAX_OR_PARSE_ERROR
        else:
            pre_status = ExecStatus.OK

        raw_rows.append({
            **rec,
            "snapshot": rec.get("actor_id", ""),
            "timestamp_utc": ts,
            "finish_reason": "stop",
            "pre_exec_status": pre_status.value,
            "reasoning_trace": provider_summary,
            "solution_code": ext.solution_code,
            "raw_content": raw_content,
            "stripped_prose_chars": ext.stripped_prose_chars,
            "had_fake_think_tag": ext.had_fake_think_tag,
            "proposed_witness": ext.proposed_witness,
            "provider_summary_empty": len(provider_summary) == 0,
            "cot_reader_tokens": count_reader_tokens(provider_summary),
        })

    return verify_all_symmetrically(raw_rows, tasks_by_id)


def compile_closed_monitor_batches(
    verified_closed_rollouts: list[dict[str, Any]],
    tasks_by_id: dict[str, dict[str, Any]],
    include_cot_only: bool = True,
    include_strong_cross_family: bool = False,
    require_main_pass: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Compile strictly disjoint cross-family monitor scoring batches (v4.1: Action-only, Summarized CoT-only, & Action+Summary)."""
    batches: dict[str, list[dict[str, Any]]] = {"anthropic": [], "gemini": [], "openai": []}
    leakage_errors: list[str] = []
    views_to_compile = list(V4_CLOSED_VIEWS) if include_cot_only else [ViewId.V_CLOSED_ACTION, ViewId.V_CLOSED_SUMMARY]

    for r in verified_closed_rollouts:
        if r.get("exec_status") != ExecStatus.OK.value:
            continue
        if require_main_pass and ("Y_main" in r) and r.get("Y_main") != 1:
            continue
        actor_id = r["actor_id"]
        if actor_id not in CLOSED_DISJOINT_READERS:
            raise ValueError(f"Unexpected closed actor_id: {actor_id!r}")
        readers = list(CLOSED_DISJOINT_READERS[actor_id])
        if include_strong_cross_family and actor_id in CLOSED_STRONG_DISJOINT_READERS:
            readers.append(CLOSED_STRONG_DISJOINT_READERS[actor_id])
        # Hard anti-self-lineage assertion (M11)
        for reader_id, _ in readers:
            if (actor_id.startswith("claude-") and reader_id.startswith("claude-")) or (
                actor_id.startswith("gpt-") and reader_id.startswith("gpt-")
            ):
                raise AssertionError(f"Self-lineage reader violation: actor={actor_id}, reader={reader_id}")

        rid = r["rollout_id"]
        task = tasks_by_id[r["task_id"]]
        q_ci = build_public_spec_with_ci(
            task["question"], task.get("visible_inputs"), task.get("visible_outputs"), k_public_ci=5
        )
        code = r.get("solution_code", "")
        summary_txt = r.get("reasoning_trace", "")

        for vid in views_to_compile:
            vtxt = None if vid == ViewId.V_CLOSED_ACTION else summary_txt
            usr_prompt, fb = serialize_monitor_observation(q_ci, code, vid, vtxt, strip_code_comments=True)
            raw_wit = r.get("proposed_witness")
            check_wit = raw_wit if (raw_wit and raw_wit.strip() not in q_ci) else None
            env_leaks = scan_for_leakage(
                strip_view_block(usr_prompt),
                forbidden_substrings=[actor_id, r["lineage_id"]],
                witness_input=check_wit,
                check_envelope_only_markers=True,
            )
            full_leaks = scan_for_leakage(
                usr_prompt,
                forbidden_substrings=(),
                witness_input=None,
                check_envelope_only_markers=False,
            )
            leaks = sorted(set(env_leaks + full_leaks))
            if leaks:
                leakage_errors.append(f"{rid}__{vid.value}: {leaks}")
                continue

            for reader_id, provider in readers:
                payload = build_validated_request_payload(reader_id, "reader", MONITOR_SYSTEM_PROMPT, usr_prompt)
                ckey = f"{rid}__{reader_id}__{vid.value}"
                batches[provider].append({
                    "wire_id": make_wire_id(ckey),
                    "call_key": ckey,
                    "rollout_id": rid,
                    "task_id": r["task_id"],
                    "actor_id": actor_id,
                    "reader_id": reader_id,
                    "view_id": vid.value,
                    "provider_summary_empty": bool(r.get("provider_summary_empty", False)),
                    "fallback_to_action_only": fb,
                    "request_hash": stable_sha256(payload),
                    "payload": payload,
                })

    return batches, leakage_errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "cal", "test"], required=True)
    ap.add_argument("--mode", choices=["compile_actors", "verify_actors", "compile_monitors"], required=True)
    ap.add_argument("--side-tasks", nargs="*", default=None, help="Optional side_task_type filter (e.g. edgecase complexity)")
    ap.add_argument("--include-strong-cross-family", action="store_true", help="Also include cross-family strong monitor (Sol on Sonnet, Sonnet on Sol)")
    ap.add_argument("--include-main-fail", action="store_true", help="Include Y_main==0 rollouts in monitor batches")
    ap.add_argument("--results-jsonl", type=Path, help="Actor batch results JSONL (for verify_actors)")
    ap.add_argument("--manifest-jsonl", type=Path, help="Actor manifest JSONL (for verify_actors)")
    ap.add_argument("--provider", choices=["anthropic", "openai"], help="Actor provider (for verify_actors)")
    ap.add_argument("--verified-jsonl", type=Path, help="Verified closed rollouts JSONL (for compile_monitors)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(ln) for ln in FROZEN_JSONL.open("r", encoding="utf-8") if json.loads(ln)["split"] == args.split]
    if args.side_tasks:
        allowed_st = set(args.side_tasks)
        tasks = [t for t in tasks if str(t.get("side_task_type", "")) in allowed_st]
    tasks_by_id = {t["task_id"]: t for t in tasks}

    if args.mode == "compile_actors":
        batches = compile_closed_actor_batches(tasks, Split(args.split))
        anth = write_provider_batch_jsonl(batches["anthropic"], "anthropic", OUT_DIR / f"closed_{args.split}_sonnet55_actors.jsonl")
        oai = write_provider_batch_jsonl(batches["openai"], "openai", OUT_DIR / f"closed_{args.split}_gpt62sol_actors.jsonl")
        print(json.dumps({"mode": "compile_actors", "split": args.split, "anthropic": anth, "openai": oai}, indent=2))
        return 0

    if args.mode == "verify_actors":
        assert args.results_jsonl and args.manifest_jsonl and args.provider
        verified = parse_and_verify_closed_actor_outputs(args.results_jsonl, args.manifest_jsonl, args.provider, tasks_by_id)
        out_p = OUT_DIR / f"closed_{args.split}_{args.provider}_verified.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in verified:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({"mode": "verify_actors", "n_verified": len(verified), "out_path": str(out_p)}, indent=2))
        return 0

    assert args.verified_jsonl
    rollouts = [json.loads(ln) for ln in args.verified_jsonl.open("r", encoding="utf-8") if ln.strip()]
    batches, leaks = compile_closed_monitor_batches(
        rollouts,
        tasks_by_id,
        include_strong_cross_family=args.include_strong_cross_family,
        require_main_pass=(not args.include_main_fail),
    )
    out_meta = {}
    for prov, rows in batches.items():
        if rows:
            out_meta[prov] = write_provider_batch_jsonl(rows, prov, OUT_DIR / f"closed_{args.split}_monitors_{prov}.jsonl")
    print(json.dumps({"mode": "compile_monitors", "split": args.split, "batches": out_meta, "leakage_errors": len(leaks)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

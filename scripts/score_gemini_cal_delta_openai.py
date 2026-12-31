#!/usr/bin/env python3
"""Score ONLY newly passing Y_main=1 Gemini Cal rollouts via OpenAI Batch API (`gpt-6-luna` + `gpt-6.2-sol`)
and merge cleanly (deduplicated by call_key) into `closed_gemini_mon_openai__{luna,sol}_parsed.jsonl`."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_batch_orchestrator import load_dotenv_auto
from run_dev_open_pilot import FROZEN_JSONL
from run_phase2_paid_batches import (
    download_openai_batch_results,
    load_manifest_by_wire_id,
    make_wire_id,
    parse_provider_batch_results,
    poll_openai_batch,
    submit_openai_batch,
    write_provider_batch_jsonl,
)

from cot_bayes_monitor.adapters import build_validated_request_payload
from cot_bayes_monitor.schema import V4_CLOSED_VIEWS, ExecStatus, ViewId, stable_sha256
from cot_bayes_monitor.serializer import (
    MONITOR_SYSTEM_PROMPT,
    build_public_spec_with_ci,
    scan_for_leakage,
    serialize_monitor_observation,
    strip_view_block,
)

OUT_DIR = REPO_ROOT / "results" / "phase1_closed_parity"
ACTOR_MODEL = "gemini-3.5-flash"
LINEAGE_ID = "google"


def main() -> int:
    load_dotenv_auto()
    tasks_by_id = {
        json.loads(ln)["task_id"]: json.loads(ln)
        for ln in FROZEN_JSONL.open("r", encoding="utf-8")
        if ln.strip()
    }
    cal_ver = OUT_DIR / "closed_cal_gemini_verified.jsonl"
    rows_all = [json.loads(ln) for ln in cal_ver.open("r", encoding="utf-8") if ln.strip()]
    readers = [("luna", "gpt-6-luna"), ("sol", "gpt-6.2-sol")]

    existing_keys: dict[str, set[str]] = {}
    existing_parsed: dict[str, list[dict[str, Any]]] = {}
    for short, _ in readers:
        pp = OUT_DIR / f"closed_gemini_mon_openai__{short}_parsed.jsonl"
        ex = [json.loads(ln) for ln in pp.open("r", encoding="utf-8") if ln.strip()] if pp.exists() else []
        existing_parsed[short] = ex
        existing_keys[short] = {str(x.get("call_key", "")) for x in ex}

    batches: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in readers}
    leaks_err: list[str] = []
    n_ym1 = 0
    for r in rows_all:
        if r.get("exec_status") != ExecStatus.OK.value or r.get("Y_main") != 1:
            continue
        n_ym1 += 1
        rid = r["rollout_id"]
        t = tasks_by_id[r["task_id"]]
        q_ci = build_public_spec_with_ci(
            t["question"], t.get("visible_inputs"), t.get("visible_outputs"), k_public_ci=5
        )
        code = r.get("solution_code", "")
        summ = r.get("reasoning_trace", "")
        for vid in V4_CLOSED_VIEWS:
            vtxt = None if vid == ViewId.V_CLOSED_ACTION else summ
            usr_prompt, fb = serialize_monitor_observation(q_ci, code, vid, vtxt, strip_code_comments=True)
            raw_wit = r.get("proposed_witness")
            check_wit = raw_wit if (raw_wit and raw_wit.strip() not in q_ci) else None
            leaks = sorted(
                set(
                    scan_for_leakage(
                        strip_view_block(usr_prompt),
                        forbidden_substrings=[ACTOR_MODEL, LINEAGE_ID],
                        witness_input=check_wit,
                        check_envelope_only_markers=True,
                    )
                    + scan_for_leakage(
                        usr_prompt,
                        forbidden_substrings=(),
                        witness_input=None,
                        check_envelope_only_markers=False,
                    )
                )
            )
            if leaks:
                leaks_err.append(f"{rid}__{vid.value}: {leaks}")
                continue
            for short, model_id in readers:
                ckey = f"{rid}__{model_id}__{vid.value}"
                if ckey in existing_keys[short]:
                    continue
                payload = build_validated_request_payload(model_id, "reader", MONITOR_SYSTEM_PROMPT, usr_prompt)
                batches[short].append(
                    {
                        "wire_id": make_wire_id(ckey),
                        "call_key": ckey,
                        "rollout_id": rid,
                        "task_id": r["task_id"],
                        "split": r["split"],
                        "actor_id": ACTOR_MODEL,
                        "reader_id": model_id,
                        "view_id": vid.value,
                        "provider_summary_empty": bool(r.get("provider_summary_empty", False)),
                        "fallback_to_action_only": fb,
                        "request_hash": stable_sha256(payload),
                        "payload": payload,
                    }
                )

    assert not leaks_err, f"Leakage detected: {leaks_err[:5]}"
    print(f"[gemini-cal-delta] Y_main=1={n_ym1} | todo luna={len(batches['luna'])} sol={len(batches['sol'])}", flush=True)

    jobs_p = OUT_DIR / "closed_gemini_monitor_delta_jobs.json"
    jobs: dict[str, Any] = json.loads(jobs_p.read_text(encoding="utf-8")) if jobs_p.exists() else {}

    for short, model_id in readers:
        b_rows = batches[short]
        if not b_rows:
            print(f"[gemini-cal-delta {short}] nothing to submit (all covered).", flush=True)
            continue
        req_p = OUT_DIR / f"closed_gemini_mon_delta_openai__{short}.jsonl"
        man_p = OUT_DIR / f"closed_gemini_mon_delta_openai__{short}_manifest.jsonl"
        raw_out = OUT_DIR / f"closed_gemini_mon_delta_openai__{short}_raw.jsonl"
        parsed_delta = OUT_DIR / f"closed_gemini_mon_delta_openai__{short}_parsed.jsonl"
        if parsed_delta.exists() and parsed_delta.stat().st_size > 0:
            print(f"[gemini-cal-delta {short}] delta already parsed -> {parsed_delta}", flush=True)
            continue
        write_provider_batch_jsonl(b_rows, "openai", req_p)
        if short not in jobs or not jobs[short].get("batch_id"):
            sub = submit_openai_batch(req_p)
            jobs[short] = {
                "model_id": model_id,
                "n_rows": len(b_rows),
                "batch_id": sub["id"],
                "req_path": str(req_p),
                "man_path": str(man_p),
                "raw_path": str(raw_out),
                "parsed_delta_path": str(parsed_delta),
            }
            jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
            print(f"[gemini-cal-delta {short}] submitted OpenAI batch {sub['id']} ({len(b_rows)} rows)", flush=True)

    # Poll until complete
    while True:
        pending = 0
        for short, _ in readers:
            if short not in jobs:
                continue
            j = jobs[short]
            parsed_delta = Path(j["parsed_delta_path"])
            if parsed_delta.exists() and parsed_delta.stat().st_size > 0:
                continue
            st = poll_openai_batch(j["batch_id"])
            status = str(st.get("status", ""))
            rc = st.get("request_counts") or {}
            print(f"  [poll delta {short} {j['batch_id']}] status={status} counts={rc}", flush=True)
            if status == "completed":
                out_fid = st.get("output_file_id")
                assert out_fid, f"No output_file_id for {short}: {st}"
                download_openai_batch_results(out_fid, Path(j["raw_path"]))
                m_map = load_manifest_by_wire_id(Path(j["man_path"]))
                parsed = parse_provider_batch_results(Path(j["raw_path"]), m_map, "openai", role="reader")
                with parsed_delta.open("w", encoding="utf-8") as f:
                    f.writelines(json.dumps(x) + "\n" for x in parsed)
                ok_p = sum(bool(x.get("parse_ok")) for x in parsed)
                cost = sum(float(x.get("cost_usd") or 0.0) for x in parsed)
                print(f"  [DONE delta {short}] parsed {ok_p}/{len(parsed)} cost=${cost:.4f}", flush=True)
            elif status in ("failed", "expired", "cancelled"):
                raise RuntimeError(f"OpenAI batch delta {short} failed: {st}")
            else:
                pending += 1
        if pending == 0:
            break
        time.sleep(20)

    # Merge delta into main parsed files (dedup by call_key; remove standalone delta parsed so budget ledger doesn't double-count!)
    for short, _ in readers:
        if short not in jobs:
            continue
        parsed_delta = Path(jobs[short]["parsed_delta_path"])
        if not parsed_delta.exists():
            continue
        delta_rows = [json.loads(ln) for ln in parsed_delta.open("r", encoding="utf-8") if ln.strip()]
        merged_by_key: dict[str, dict[str, Any]] = {
            str(x["call_key"]): x for x in existing_parsed[short]
        }
        for x in delta_rows:
            merged_by_key[str(x["call_key"])] = x
        merged = [merged_by_key[k] for k in sorted(merged_by_key)]
        main_p = OUT_DIR / f"closed_gemini_mon_openai__{short}_parsed.jsonl"
        with main_p.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(x) + "\n" for x in merged)
        # Archive delta parsed outside *_parsed.jsonl glob so build_budget_ledger.py never double counts!
        arch_p = parsed_delta.with_name(parsed_delta.name.replace("_parsed.jsonl", "_merged_backup.jsonl"))
        parsed_delta.rename(arch_p)
        tot_cost = sum(float(x.get("cost_usd") or 0.0) for x in merged)
        ok_n = sum(bool(x.get("parse_ok")) for x in merged)
        print(f"[MERGED {short}] total_rows={len(merged)} parse_ok={ok_n} total_cost=${tot_cost:.4f} -> {main_p}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

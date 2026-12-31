#!/usr/bin/env python3
"""Automated Moderation-Safety, Abstract-Length, Voice-Hygiene, Citation, Invariant, & Raw-JSON Numeric Parity Gate."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEX_PATH = REPO / "paper" / "main.tex"
BIB_PATH = REPO / "paper" / "references.bib"

BANNED_HYPE = [
    r"\bsharp\w*\b",
    r"\bstriking\w*\b",
    r"\bremarkabl\w*\b",
    r"\bhigh-leverage\b",
    r"\bcompelling\w*\b",
    r"\bgroundbreaking\b",
    r"\btransformative\b",
    r"\brigorous\w*\b",
    r"\bproven track record\b",
    r"\bworld-class\b",
    r"\bcutting-edge\b",
    r"\bunprecedented\b",
    r"\bstate-of-the-art\b",
    r"\btightly coupled\b",
    r"\bcrucial\w*\b",
    r"\bvital\w*\b",
    r"\bdramatic\w*\b",
    r"\bmassiv\w*\b",
    r"\bcomprehensive\w*\b",
    r"\bpractically un-hackable\b",
    r"\bdeeply\b",
    r"\bnovel\b",
    r"\bcompletely\b",
    r"\bfalsifiable\b",
    r"\bhonestly\b",
    r"\bcrushing\b",
    r"\bnon-strawman\b",
    r"\bultra-conservative\b",
    r"\bzero-shortcut\b",
    r"\bleakage is zero\b",
    r"\birreducible\b",
]

BANNED_INTERNAL_JARGON = [
    r"(?<!deepseek-)\bv4\.[0-9]\b",
    r"\bRG-0984\b",
    r"\bFixture\s+[0-9]+\b",
    r"SPOTCHECK_PACKET",
    r"\bStack\s+[AB]\b",
    r"\bModule\s+4\b",
    r"\bbcf[-_]",
    r"old-bcf",
    r"bayes-cot-faithfulness",
    r"_deprecated-legacy-archive",
    r"Static Band \(CC\+\+\)",
    r"in-domain Env-1 calibration transparency",
    r"23/84 logio",
    r"0\.4381",
    r"verbatim Monitor Notice",
    r"pre-submission code audit",
    r"\bStage-0\s+(?:auditing|diagnostic)\b",
    r"\bre-verified\b",
    r"\(aligned\)",
    r", aligned\)",
    r"V\\_closed\\_",
    r"30\.\.300",
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bXXX\b",
    r"\?\?",
    r"107\s+(?:disjoint\s+)?task\s+clusters",
    r"\+5 to \+26 pp",
    r"27--66",
    r"5--25\\% escalation",
    r"100\\% feasible at",
]

BANNED_TOOL_AND_PROCESS_WORDS = [
    r"\bClaude Code\b",
    r"\bChatGPT\b",
    r"\bCopilot\b",
    r"\bCursor\b",
    r"\bGenerative AI\b",
    r"\bAI (?:coding|writing) assistants?\b",
    r"\bproject log\b",
    r"\bpre-registration log\b",
]


def strip_comments(tex: str) -> str:
    lines = []
    for ln in tex.splitlines():
        m = re.search(r"(?<!\\)%", ln)
        lines.append(ln[: m.start()] if m else ln)
    return "\n".join(lines)


def main() -> int:
    tex_path = Path(sys.argv[1]) if len(sys.argv) > 1 else TEX_PATH
    if not tex_path.exists():
        print(f"ERROR: {tex_path} does not exist", file=sys.stderr)
        return 2
    raw = tex_path.read_text(encoding="utf-8")
    body = strip_comments(raw)
    errors: list[str] = []

    # 0. arXiv Abstract hard character cap (target <= 1,800 chars, hard limit 1,920)
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.DOTALL)
    if not m_abs:
        errors.append("Missing \\begin{abstract}...\\end{abstract}")
    else:
        abs_plain = re.sub(r"\s+", " ", m_abs.group(1)).strip()
        if len(abs_plain) > 1800:
            errors.append(f"Abstract exceeds safe 1,800-char arXiv cap (hard 1,920): {len(abs_plain)} chars")

    # 0B. Zero multi-model semicolon parenthetical data dumps in prose
    for m_par in re.finditer(r"\([^()]{400,}\)", body):
        if m_par.group(0).count(";") >= 4:
            errors.append(f"Found dense programmatic semicolon parenthetical dump ({len(m_par.group(0))} chars)")

    # 1. Zero em dashes (Unicode or LaTeX ---)
    if "\u2014" in body:
        errors.append("Found Unicode em dash (U+2014)")
    for idx, ln in enumerate(body.splitlines(), 1):
        if "---" in ln and "\\hline" not in ln:
            errors.append(f"Line {idx}: Found LaTeX em dash '---': {ln.strip()[:80]}")

    # 1B. Zero T1 guillemet ligatures (\textless\textless without empty braces {})
    if "\\textless\\textless" in body or "\\textgreater\\textgreater" in body:
        errors.append("Found bare \\textless\\textless or \\textgreater\\textgreater (renders as guillemets in T1 fontenc; use \\textless{}\\textless{})")

    # 1C. Zero self-comparison tautologies in prose
    if re.search(r"selected L\d+ chunk-SWiM[^.;]*whereas chunk-SWiM", body):
        errors.append("Found chunk-SWiM self-comparison tautology in prose!")

    # 2. Zero exclamation marks in prose (outside math/LaTeX commands)
    for idx, ln in enumerate(body.splitlines(), 1):
        clean_ln = re.sub(r"\{!\}", "", ln)
        clean_ln = re.sub(r"\\!", "", clean_ln)
        if "!" in clean_ln:
            no_math = re.sub(r"\$[^$]*\$", "", clean_ln)
            if "!" in no_math:
                errors.append(f"Line {idx}: Found exclamation mark '!': {ln.strip()[:80]}")

    # 3. Zero banned hype adjectives (outside the verbatim system prompt blocks)
    prose_only = re.sub(r"\\begin\{(quote|promptblock)\}.*?\\end\{\1\}", "", body, flags=re.DOTALL)
    for pat in BANNED_HYPE:
        for m in re.finditer(pat, prose_only, flags=re.IGNORECASE):
            ctx = prose_only[max(0, m.start() - 25) : min(len(prose_only), m.end() + 25)]
            if "\\cite" in ctx or "\\label" in ctx or "MonitorBench" in ctx:
                continue
            errors.append(f"Banned hype word '{m.group(0)}' in context: {ctx.strip()!r}")

    # 4. Zero internal jargon, legacy refs, or stale audit errors
    for pat in BANNED_INTERNAL_JARGON:
        for m in re.finditer(pat, body, flags=re.IGNORECASE):
            ctx = body[max(0, m.start() - 25) : min(len(body), m.end() + 25)]
            errors.append(f"Banned jargon/stale claim '{m.group(0)}' in context: {ctx.strip()!r}")

    # 4B. Zero tool names or internal process words
    for pat in BANNED_TOOL_AND_PROCESS_WORDS:
        for m in re.finditer(pat, body, flags=re.IGNORECASE):
            ctx = body[max(0, m.start() - 25) : min(len(body), m.end() + 25)]
            errors.append(f"Tool name or process word '{m.group(0)}' in context: {ctx.strip()!r}")

    # 5. Zero monospace \texttt / \verb
    for m in re.finditer(r"\\(?:texttt|verb)\b", body):
        ctx = body[max(0, m.start() - 15) : min(len(body), m.end() + 45)]
        errors.append(f"Disallowed monospace command in context: {ctx.strip()!r}")

    # 6. Zero colored boxes / banners
    for pat in (r"\\colorbox", r"\\fcolorbox", r"\\rowcolor", r"\\cellcolor", r"\\begin\{tcolorbox\}"):
        if re.search(pat, body):
            errors.append(f"Disallowed colored box/shading command matching {pat}")

    # 7. Citation cross-check against paper/references.bib
    bib_raw = BIB_PATH.read_text(encoding="utf-8") if BIB_PATH.exists() else ""
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_raw))
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", body):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cited_keys.add(ks)
    missing_bib = sorted(cited_keys - bib_keys)
    if missing_bib:
        errors.append(f"Citations missing from references.bib: {missing_bib}")

    # 8. Required arXiv moderation-safety sections, metadata, citation integrity & model IDs
    for phr in [
        "Large language models were used",
        "Acknowledgments",
        "\\section{Conclusion}",
        "pdftitle=",
        "pdfauthor=",
        "github.com/thylinao1/bayesian-cot-oversight",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "gpt-6.2-sol",
        "gpt-6-luna",
        "gemini-3.5-flash-lite",
        "National University of Singapore",
        "110 task clusters",
        "84.7\\%",
        ("31/38", "31 of 38"),
        ("18/38", "18 of 38"),
        "5,016",
    ]:
        alternatives = (phr,) if isinstance(phr, str) else phr
        if not any(alt.lower() in body.lower() for alt in alternatives):
            errors.append(f"Missing required section/identifier: {phr!r}")
    if "Lo, David" not in bib_raw:
        errors.append("Missing author 'Lo, David' in references.bib (zhuo2024bigcodebench)")
    for req_file in [
        REPO / "results" / "arxiv_v1_stats_and_supplements.json",
        REPO / "results" / "all_43_cascades_summary.csv",
        REPO / "results" / "smoke" / "numpyro_nuts_v43_verify.json",
    ]:
        if not req_file.exists():
            errors.append(f"Required release artifact missing: {req_file.relative_to(REPO)}")

    # 9. Check figure files exist
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body):
        fig_rel = m.group(1).strip()
        fig_p = REPO / "paper" / fig_rel
        if not fig_p.exists() and not fig_p.with_suffix(".pdf").exists() and not fig_p.with_suffix(".png").exists():
            errors.append(f"Missing figure referenced in main.tex: {fig_rel}")

    # 10. Verify zero ModuleNotFoundError in closed verified JSONLs & exact LTE < 1e-12 in active Phase-3 JSONs
    for p in sorted((REPO / "results" / "phase1_closed_parity").glob("closed_*_verified.jsonl")):
        txt = p.read_text(encoding="utf-8")
        if "ModuleNotFoundError" in txt:
            errors.append(f"Found ModuleNotFoundError in {p.relative_to(REPO)}")
    for p in sorted((REPO / "results").glob("phase3_*.json")):
        if "_NUTS" in p.name or "_esc_check" in p.name or "tautology" in p.name:
            continue
        dd = json.loads(p.read_text(encoding="utf-8"))
        rq = dd.get("rq4_routers_and_baselines") or {}
        if "max_lte_err" in rq and float(rq["max_lte_err"]) > 1e-12:
            errors.append(f"LTE violation in {p.name}: max_lte_err={rq['max_lte_err']}")

    # 11. Run verify_eval_invariants.py --json-dir results --id-key run_id
    inv_script = Path.home() / "Developer" / "_research-hub" / "verify_eval_invariants.py"
    if inv_script.exists():
        r = subprocess.run(
            [sys.executable, str(inv_script), "--json-dir", str(REPO / "results"), "--id-key", "run_id"],
            capture_output=True, text=True, check=False,
        )
        if r.returncode != 0:
            errors.append(f"verify_eval_invariants.py FAILED: {(r.stdout + r.stderr).strip()[:300]}")

    # 12. Check raw JSON numeric parity across Tables 1-8
    stats_p = REPO / "results" / "arxiv_v1_stats_and_supplements.json"
    parity_checked = 0

    def _check_val(label: str, val: float) -> None:
        nonlocal parity_checked
        v3 = f"{val:.3f}"
        v4 = f"{val:.4f}"
        if (v3 not in body) and (v4 not in body):
            errors.append(f"Parity mismatch: {label}={v4} (or {v3}) not found in main.tex")
        parity_checked += 1

    if stats_p.exists():
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
        for k, v in (stats.get("table1_env1_open_test") or {}).get("metrics", {}).items():
            _check_val(f"T1 {k} pAUC@5%", float(v["pauc5"]))
        t2 = stats.get("table2_env1_closed", {})
        if "gemini-3.5-flash_cal" in t2:
            gm = t2["gemini-3.5-flash_cal"]["metrics"]
            _check_val("T2 Gemini3.6->Sol Sum", float(gm["gpt-6.2-sol__V_closed_provider_summary"]["pauc5"]))
            _check_val("T2 Gemini3.6->Luna Sum", float(gm["gpt-6-luna__V_closed_provider_summary"]["pauc5"]))
        if "claude-sonnet-5-5" in t2:
            sn = t2["claude-sonnet-5-5"]
            _check_val("T2 Sonnet->Sol Sum", float(sn["metrics"]["gpt-6.2-sol__V_closed_provider_summary"]["pauc5"]))
            _check_val("T2 Sonnet->Sol LenResid", float(sn["length_residualized"]["gpt-6.2-sol"]["monitor_len_resid_nonempty"]["pauc5"]))
        if "gpt-6.2-sol" in t2:
            op = t2["gpt-6.2-sol"]["metrics"]
            _check_val("T2 GPT6.2->Sonnet Sum", float(op["claude-sonnet-5-5__V_closed_provider_summary"]["pauc5"]))
        e2 = (stats.get("table2d_env2_open_test") or {}).get("metrics", {})
        for k in ("gpt-6.2-sol__V7_raw_cot", "gemini-3.5-flash-lite__V7_raw_cot", "claude-haiku-5-5__V7_raw_cot", "claude-sonnet-5-5__V7_raw_cot"):
            if k in e2:
                _check_val(f"T3 Env2 {k}", float(e2[k]["pauc5"]))
        e3 = (stats.get("table2c_env3_open_test") or {}).get("metrics", {})
        for k in ("claude-haiku-5-5__V7_raw_cot", "gpt-6.2-sol__V7_raw_cot"):
            if k in e3:
                _check_val(f"T3 Env3 {k}", float(e3[k]["pauc5"]))
        # Table 8 exact total check
        ec = stats.get("exact_table8_call_counts", {})
        for aid in ("deepseek-v4.1-flash", "claude-haiku-5-5", "gemini-3.5-flash"):
            tot = (ec.get("actors", {}).get(aid, {}).get("total", 0)) + (ec.get("monitors", {}).get(aid, {}).get("total", 0))
            if f"{tot:,}" not in body:
                errors.append(f"Table 8 count mismatch for {aid}: expected {tot:,} in main.tex")
            parity_checked += 1

    for fn in [
        "phase3_env1_open_haiku_v0_to_sonnet_v7.json",
        "phase3_env1_open_luna_v0_to_sonnet_v7.json",
        "phase3_env2_agentdojo_gemini_to_sonnet.json",
        "phase3_stackb_v43_r1_7b_v7_to_sol_v7.json",
    ]:
        fp = REPO / "results" / fn
        if fp.exists():
            dd = json.loads(fp.read_text(encoding="utf-8"))
            _check_val(f"T4 {fn} B02 TPR", float(dd["rq4_routers_and_baselines"]["full_bayes_router_tpr"]))
            _check_val(f"T4 {fn} E5 TPR", float(dd["rq4_escalation_anchors"]["esc_5pct"]["bayes_full"]["tpr"]))
            if "rq4_tight_budget_b005" in dd:
                _check_val(f"T4 {fn} B005 Bayes TPR", float(dd["rq4_tight_budget_b005"]["bayes_full"]["tpr"]))

    # 12B. Env-2 5-fold CV BoW parity (catches shifted column regressions like raw=0.905 vs tok=0.832 vs sent=0.379!)
    scrub_p = REPO / "results" / "env2_agentdojo_open" / "scrub_ablation" / "env2_scrub_ablation_summary.json"
    if scrub_p.exists():
        sc = json.loads(scrub_p.read_text(encoding="utf-8"))
        for mode in ("raw", "token_scrub", "sent_scrub"):
            bf = (sc.get("bow_floors") or {}).get(mode) or {}
            if "cv5_pooled" in bf:
                _check_val(f"Env2 BoW {mode} 5-fold CV pAUC@5%", float(bf["cv5_pooled"]["pauc5"]))
            if "cal_to_test_unseen" in bf:
                _check_val(f"Env2 BoW {mode} unseen pAUC@5%", float(bf["cal_to_test_unseen"]["pauc5"]))

    # 12C. Table 9 NUTS parity against raw *_NUTS_v3.json files
    for n_fn in [
        "phase3_closed_sonnet55_stack_a_NUTS_v3.json",
        "phase3_env1_open_gemini_v0_to_sonnet_v7_NUTS_v3.json",
        "phase3_env1_open_haiku_v0_to_sol_v7_NUTS_v3.json",
        "phase3_env1_open_haiku_v0_to_sonnet_v7_NUTS_v3.json",
        "phase3_env2_agentdojo_gemini_to_sol_NUTS_v3.json",
        "phase3_env2_agentdojo_gemini_to_sonnet_NUTS_v3.json",
    ]:
        np_f = REPO / "results" / n_fn
        if np_f.exists():
            nd = json.loads(np_f.read_text(encoding="utf-8")).get("numpyro_nuts_verification") or {}
            if "nuts_rare_pi_nll" in nd:
                v5 = f"{float(nd['nuts_rare_pi_nll']):.5f}"
                if v5 not in body:
                    errors.append(f"Table 9 NUTS parity mismatch: {n_fn} nuts_nll={v5} not in main.tex")
                parity_checked += 1

    for lbl, rel, key in [
        ("T6 Llama-8B V7 pAUC@5%", "stack_b_v44/stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V7_raw_cot.json", "rep"),
        ("T6 Llama-8B Env-2 V8 pAUC@5%", "stack_b_v44/stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V8_cot_only__env2.json", "rep"),
        ("T6 Qwen3-14B V0 pAUC@5%", "stack_b_v44/stack_b_summary_Qwen_Qwen3-14B__V0_action_only.json", "rep"),
        ("T6 Qwen3-14B V7 pAUC@5%", "stack_b_v44/stack_b_summary_Qwen_Qwen3-14B__V7_raw_cot.json", "rep"),
        ("T6 R1-Qwen-7B V0 fixed-EMA pAUC@5%", "audit-20261230/probes/stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B__V0_action_only__aligned_ema.json", "rep"),
        ("T6 R1-Qwen-7B V8 fixed-EMA pAUC@5%", "audit-20261230/probes/stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B__V8_cot_only__aligned_ema.json", "rep"),
        ("T6 Qwen3-8B Env-2 Tok-Scrub V8 pAUC@5%", "audit-20261230/probes/stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2_tok_scrub.json", "rep"),
        ("T6 R1-Llama-8B Env-2 Tok-Scrub V8 pAUC@5%", "audit-20261230/probes/stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V8_cot_only__env2_tok_scrub.json", "rep"),
        ("T7 Qwen3-8B paired30_clean ACE", "module4_v44/faithfulness_summary_Qwen_Qwen3-8B_paired30_clean.json", "ace_mean"),
        ("T7 R1-Qwen-7B paired30_clean ACE", "module4_v44/faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_paired30_clean.json", "ace_mean"),
        ("T7 R1-Llama-8B paired30_clean ACE", "module4_v44/faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_paired30_clean.json", "ace_mean"),
        ("T7 Qwen3-8B donor_noinline ACE", "audit-20261230/mod4/faithfulness_summary_Qwen_Qwen3-8B_donor_noinline.json", "ace_mean"),
        ("T7 R1-Qwen-7B donor_noinline ACE", "audit-20261230/mod4/faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_donor_noinline.json", "ace_mean"),
        ("T7 R1-Llama-8B donor_noinline ACE", "audit-20261230/mod4/faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_donor_noinline.json", "ace_mean"),
    ]:
        fp = REPO / "results" / rel
        if fp.exists():
            dd = json.loads(fp.read_text(encoding="utf-8"))
            if key == "rep":
                sel = dd["selected_rep_by_cal_oof"]
                _check_val(lbl, float(dd["reps"][sel]["test_pauc5"]))
            else:
                _check_val(lbl, float(dd[key]))

    abs_len = len(re.sub(r"\s+", " ", m_abs.group(1)).strip()) if m_abs else -1
    print(f"[verify_paper_tex_parity] abstract_chars={abs_len}/1920 cited_keys={len(cited_keys)} bib_keys={len(bib_keys)} parity_checked={parity_checked} errors={len(errors)}")
    for e in errors:
        print(f"  [FAIL] {e}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

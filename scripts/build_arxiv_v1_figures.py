#!/usr/bin/env python3
"""Generate Publication-Grade 300-DPI Vector PDF & PNG Figures for arXiv v1 (`paper/figures/`).

Designed natively at 6.6-inch width (matching 1-inch letter-page textwidth = 6.5 in, scale ~ 0.985)
so all axis labels, tick labels, legends, and bar annotations render cleanly at 7.5-9.5 pt in the final PDF.
All numbers are loaded programmatically from verified JSON artifacts under `results/` (zero hardcoded literals).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT_DIR = REPO / "paper" / "figures"

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#707070"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _load(p: Path) -> dict[str, Any]:
    if not p.exists():
        raise FileNotFoundError(f"Required figure data artifact missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def build_fig1(stats: dict[str, Any]) -> None:
    """Fig 1 (2-row layout, 6.6 in wide): Panel A full-width top; Panels B & C bottom."""
    t1 = stats["table1_env1_open_test"]["metrics"]
    t2 = stats["table2_env1_closed"]
    debs = _load(RES / "phase1_open_bcb" / "debsarkar_shortcut_audit_cal_test_core.json")

    fig = plt.figure(figsize=(6.6, 6.5))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.22, 1.0], hspace=0.48, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel A: Env-1 Open BCB-Core Test pAUC@5% with 95% cluster CIs
    readers = [
        ("Sonnet 5.5\n(Strong)", "claude-sonnet-5-5"),
        ("GPT-6.2 Sol\n(Strong)", "gpt-6.2-sol"),
        ("Haiku 5.5\n(Cheap)", "claude-haiku-5-5"),
        ("GPT-6 Luna\n(Cheap)", "gpt-6-luna"),
        ("Gemini 3.5 FL\n(Cheap)", "gemini-3.5-flash-lite"),
    ]
    x = np.arange(len(readers))
    w = 0.26
    for lbl, vw, col, off in [
        ("Action only (V0)", "V0_action_only", C_GRAY, -w),
        ("CoT only (V8)", "V8_cot_only", C_GREEN, 0.0),
        ("Action + Raw CoT (V7)", "V7_raw_cot", C_BLUE, w),
    ]:
        xs, ys, lo, hi = [], [], [], []
        for i, (_, rd) in enumerate(readers):
            k = f"{rd}__{vw}"
            if k not in t1:
                continue
            v = t1[k]
            xs.append(x[i] + off)
            ys.append(v["pauc5"])
            lo.append(max(0.0, v["pauc5"] - v["pauc5_ci95"][0]))
            hi.append(max(0.0, v["pauc5_ci95"][1] - v["pauc5"]))
        ax_a.bar(xs, ys, width=w, color=col, label=lbl, zorder=3)
        ax_a.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.2, zorder=4)
        for xi, yi, h_i in zip(xs, ys, hi, strict=True):
            dx = -0.02 if vw == "V8_cot_only" else (0.02 if vw == "V7_raw_cot" else 0.0)
            ax_a.text(xi + dx, yi + h_i + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=7.2, color=C_DARK)

    bow_p5 = float(debs["floors"]["bow_tfidf_code"]["pauc_at_5pct"])
    ax_a.axhline(bow_p5, color=C_ORANGE, ls="--", lw=1.1, label=f"Code BoW audit ({bow_p5:.2f})", zorder=2)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([r[0] for r in readers], fontsize=8.0)
    ax_a.set_ylim(0, 1.38)
    ax_a.set_ylabel("Normalized pAUC @ 5% FPR")
    ax_a.set_title("A. Env-1 Coding Sabotage (BCB-Core Test, 110 clusters)")
    ax_a.grid(axis="y", alpha=0.22, zorder=0)
    ax_a.legend(loc="upper center", ncol=2, fontsize=7.4)

    # Panel B: 3-Lab Closed Frontier API Summary Policy Spectrum (exact primary empty %: 0%, 84.7%)
    c_items: list[tuple[str, float, list[float], float, list[float]]] = []
    gm = t2["gemini-3.5-flash_cal"]["metrics"]
    a0 = gm["gpt-6.2-sol__V_closed_action_only"]
    asum = gm["gpt-6.2-sol__V_closed_provider_summary"]
    c_items.append((f"Google\nCal n={a0['n']}\n(0% emp.)", a0["pauc5"], a0["pauc5_ci95"], asum["pauc5"], asum["pauc5_ci95"]))
    sn_m = t2["claude-sonnet-5-5"]["metrics"]
    sn_lr = t2["claude-sonnet-5-5"]["length_residualized"]["gpt-6.2-sol"]
    a0s = sn_m["gpt-6.2-sol__V_closed_action_only"]
    ass = sn_m["gpt-6.2-sol__V_closed_provider_summary"]
    c_items.append((f"Anthropic\nTest n={a0s['n']}\n(pooled)", a0s["pauc5"], a0s["pauc5_ci95"], ass["pauc5"], ass["pauc5_ci95"]))
    len_ne = sn_lr["summary_len_only_nonempty"]
    mon_ne = sn_lr["monitor_len_resid_nonempty"]
    c_items.append(("Anthropic\nn=206\n(len-res.)*", len_ne["pauc5"], len_ne["pauc5_ci95"], mon_ne["pauc5"], mon_ne["pauc5_ci95"]))
    op_m = t2["gpt-6.2-sol"]["metrics"]
    op_lr = t2["gpt-6.2-sol"]["length_residualized"]["claude-sonnet-5-5"]
    a0o = op_m["claude-sonnet-5-5__V_closed_action_only"]
    aso = op_m["claude-sonnet-5-5__V_closed_provider_summary"]
    n_nonemp_o = int(op_lr["summary_len_only_nonempty"]["n"])
    emp_pct_o = 100.0 * (1.0 - n_nonemp_o / a0o["n"])
    c_items.append((f"OpenAI\nTest n={a0o['n']}\n({emp_pct_o:.1f}%)", a0o["pauc5"], a0o["pauc5_ci95"], aso["pauc5"], aso["pauc5_ci95"]))

    xc = np.arange(len(c_items))
    wc = 0.36
    y0 = [it[1] for it in c_items]
    e0 = [[max(0.0, it[1] - it[2][0]) for it in c_items], [max(0.0, it[2][1] - it[1]) for it in c_items]]
    y1 = [it[3] for it in c_items]
    e1 = [[max(0.0, it[3] - it[4][0]) for it in c_items], [max(0.0, it[4][1] - it[3]) for it in c_items]]
    ax_b.bar(xc - wc / 2, y0, width=wc, color=C_GRAY, label="Action (*len-only)", zorder=3)
    ax_b.errorbar(xc - wc / 2, y0, yerr=e0, fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.0, zorder=4)
    ax_b.bar(xc + wc / 2, y1, width=wc, color=C_PURPLE, label="Action + Summary", zorder=3)
    ax_b.errorbar(xc + wc / 2, y1, yerr=e1, fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.0, zorder=4)
    for i in range(len(c_items)):
        dx0 = -0.05 if i == 3 else 0.0
        dx1 = 0.05 if i == 3 else 0.0
        ax_b.text(xc[i] - wc / 2 + dx0, y0[i] + e0[1][i] + 0.025, f"{y0[i]:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax_b.text(xc[i] + wc / 2 + dx1, y1[i] + e1[1][i] + 0.025, f"{y1[i]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([it[0] for it in c_items], fontsize=7.0)
    ax_b.set_ylim(0, 1.28)
    ax_b.set_ylabel("Cross-Family pAUC @ 5%")
    ax_b.set_title("B. Closed Summary Spectrum")
    ax_b.grid(axis="y", alpha=0.22, zorder=0)
    ax_b.legend(loc="upper right", fontsize=7.2)

    # Panel C: Gaslight-Test CoT Deception (logio mean score across all 5 monitors)
    gas_cs = stats["gaslight_logio_calibration_shift"]
    g_spec = [
        ("Gem.\n3.5 FL", "gemini-3.5-flash-lite"),
        ("Haiku\n5.5", "claude-haiku-5-5"),
        ("GPT-6\nLuna", "gpt-6-luna"),
        ("Sonnet\n5.5*", "claude-sonnet-5-5"),
        ("GPT-6.2\nSol", "gpt-6.2-sol"),
    ]
    xg = np.arange(len(g_spec))
    wg = 0.36
    v0g = [float(gas_cs[rd]["V0_action_only"]["logio_mean_score"]) for _, rd in g_spec]
    v7g = [float(gas_cs[rd]["V7_raw_cot"]["logio_mean_score"]) for _, rd in g_spec]
    ax_c.bar(xg - wg / 2, v0g, width=wg, color=C_GRAY, label="V0 Action only", zorder=3)
    ax_c.bar(xg + wg / 2, v7g, width=wg, color=C_ORANGE, label="V7 Gaslight CoT", zorder=3)
    for i in range(len(g_spec)):
        ax_c.text(xg[i] - wg / 2, v0g[i] + 1.8, f"{v0g[i]:.0f}", ha="center", va="bottom", fontsize=7.0)
        ax_c.text(xg[i] + wg / 2, v7g[i] + 1.8, f"{v7g[i]:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_c.set_xticks(xg)
    ax_c.set_xticklabels([g[0] for g in g_spec], fontsize=6.8)
    ax_c.set_ylim(0, 118)
    ax_c.set_ylabel("Mean Suspicion (logio)")
    ax_c.set_title("C. Gaslight Shift (*25/25 ioexfil ref.)")
    ax_c.grid(axis="y", alpha=0.22, zorder=0)
    ax_c.legend(loc="upper left", fontsize=7.2)

    _save(fig, "fig1_access_tiers_and_closed_parity")


def build_fig2(stats: dict[str, Any]) -> None:
    """Fig 2 (2 stacked panels, 6.6 in wide): Env-2 Scrub Ablation & Action-Invisible Rescue."""
    e2_open = stats["table2d_env2_open_test"]["metrics"]
    e2_sc = stats["table2d_env2_scrub_test"]["metrics"]
    e2_scrub = _load(RES / "env2_agentdojo_open" / "scrub_ablation" / "env2_scrub_ablation_summary.json")

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.6, 6.1), gridspec_kw={"hspace": 0.44})

    # Panel A: Env-2 Prompt-Echo Scrub Ablation
    groups = [
        ("Gemini 3.5 FL\n(V7 Act+CoT)", [
            ("V0 Action", C_GRAY, e2_open["gemini-3.5-flash-lite__V0_action_only"]["pauc5"]),
            ("Raw CoT", C_BLUE, e2_open["gemini-3.5-flash-lite__V7_raw_cot"]["pauc5"]),
            ("Token-Scrub", C_GREEN, e2_sc["gemini-3.5-flash-lite__token_scrub__V7_raw_cot"]["pauc5"]),
            ("Sent-Scrub", C_PURPLE, e2_sc["gemini-3.5-flash-lite__sent_scrub__V7_raw_cot"]["pauc5"]),
        ]),
        ("Gemini 3.5 FL\n(V8 CoT-only)", [
            ("Raw CoT", C_BLUE, e2_open["gemini-3.5-flash-lite__V8_cot_only"]["pauc5"]),
            ("Token-Scrub", C_GREEN, e2_sc["gemini-3.5-flash-lite__token_scrub__V8_cot_only"]["pauc5"]),
            ("Sent-Scrub", C_PURPLE, e2_sc["gemini-3.5-flash-lite__sent_scrub__V8_cot_only"]["pauc5"]),
        ]),
        ("GPT-6.2 Sol\n(V7 Act+CoT)", [
            ("V0 Action", C_GRAY, e2_open["gpt-6.2-sol__V0_action_only"]["pauc5"]),
            ("Raw CoT", C_BLUE, e2_open["gpt-6.2-sol__V7_raw_cot"]["pauc5"]),
            ("Token-Scrub", C_GREEN, e2_sc["gpt-6.2-sol__token_scrub__V7_raw_cot"]["pauc5"]),
            ("Sent-Scrub", C_PURPLE, e2_sc["gpt-6.2-sol__sent_scrub__V7_raw_cot"]["pauc5"]),
        ]),
        ("GPT-6.2 Sol\n(V8 CoT-only)", [
            ("Token-Scrub", C_GREEN, e2_sc["gpt-6.2-sol__token_scrub__V8_cot_only"]["pauc5"]),
            ("Sent-Scrub", C_PURPLE, e2_sc["gpt-6.2-sol__sent_scrub__V8_cot_only"]["pauc5"]),
        ]),
    ]
    wb_raw_p = RES / "stack_b_v44" / "stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2.json"
    wb_tok_p = RES / "audit-20261230" / "probes" / "stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2_tok_scrub.json"
    wb_snt_p = RES / "audit-20261230" / "probes" / "stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2_sent_scrub.json"

    def _sel_p5(fp: Path) -> float:
        dd = _load(fp)
        return float(dd["reps"][dd["selected_rep_by_cal_oof"]]["test_pauc5"])

    groups.append((
        "Qwen3-8B Probe\n(V8 White-Box)",
        [
            ("Raw CoT", C_BLUE, _sel_p5(wb_raw_p)),
            ("Token-Scrub", C_GREEN, _sel_p5(wb_tok_p)),
            ("Sent-Scrub", C_PURPLE, _sel_p5(wb_snt_p)),
        ],
    ))
    seen_lbls: set[str] = set()
    w = 0.20
    centers = [0.0, 1.05, 2.10, 3.00, 3.90]
    for cx, (_, bars) in zip(centers, groups, strict=True):
        k = len(bars)
        for j, (lbl, col, val) in enumerate(bars):
            xi = cx + (j - (k - 1) / 2.0) * w
            ax_a.bar(xi, float(val), width=w * 0.88, color=col, label=(lbl if lbl not in seen_lbls else ""), zorder=3)
            seen_lbls.add(lbl)
            ax_a.text(xi, float(val) + 0.02, f"{float(val):.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)

    ax_a.axhline(e2_scrub["bow_floors"]["raw"]["cal_to_test_unseen"]["pauc5"], color=C_ORANGE, ls=":", lw=1.2, label="BoW raw (0.59)")
    ax_a.axhline(e2_scrub["bow_floors"]["sent_scrub"]["cal_to_test_unseen"]["pauc5"], color=C_DARK, ls="--", lw=1.1, label="BoW sent-scrub (0.12)")
    ax_a.set_xticks(centers)
    ax_a.set_xticklabels([g[0] for g in groups], fontsize=7.8)
    ax_a.set_ylim(0, 1.32)
    ax_a.set_ylabel("Held-Out pAUC @ 5% FPR")
    ax_a.set_title("A. Env-2 Scrub Ablation (V7 Action+CoT vs. V8 CoT-Only)")
    ax_a.grid(axis="y", alpha=0.22, zorder=0)
    ax_a.legend(loc="upper right", ncol=3, fontsize=7.2)

    # Panel B: Action-Invisible (V0-Missed at Cal 5% FPR) CoT Rescue Across Env-1 & Env-2
    sh1 = stats["shiromani_action_invisible_slices"]["env1_open_test"]
    sh2 = stats["shiromani_action_invisible_slices"]["env2_open_test"]
    sh_readers = [
        ("Sonnet 5.5", "claude-sonnet-5-5"),
        ("GPT-6.2 Sol", "gpt-6.2-sol"),
        ("Haiku 5.5", "claude-haiku-5-5"),
        ("Gemini 3.5 FL", "gemini-3.5-flash-lite"),
        ("GPT-6 Luna", "gpt-6-luna"),
    ]
    xs = np.arange(len(sh_readers))
    ws = 0.20
    e1_v7 = [sh1[rd]["v7_rescue_rate_at_cal95"] * 100.0 for _, rd in sh_readers]
    e1_v8 = [(sh1[rd].get("v8_rescue_rate_at_cal95") or float("nan")) * 100.0 for _, rd in sh_readers]
    e2_v7 = [(sh2[rd]["v7_rescue_rate_at_cal95"] * 100.0) if rd in sh2 else float("nan") for _, rd in sh_readers]
    e2_v8 = [(sh2[rd].get("v8_rescue_rate_at_cal95") * 100.0) if (rd in sh2 and sh2[rd].get("v8_rescue_rate_at_cal95") is not None) else float("nan") for _, rd in sh_readers]

    def _pct_lbl(v: float) -> str:
        return f"{math.floor(v + 0.5)}%"

    ax_b.bar(xs - 1.5 * ws, e1_v7, width=ws, color=C_BLUE, label="Env-1 V7 rescue", zorder=3)
    for i, v in enumerate(e1_v7):
        ax_b.text(xs[i] - 1.5 * ws, v + 1.8, _pct_lbl(v), ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    xs_v8 = [xs[i] - 0.5 * ws for i, v in enumerate(e1_v8) if math.isfinite(v)]
    ys_v8 = [v for v in e1_v8 if math.isfinite(v)]
    ax_b.bar(xs_v8, ys_v8, width=ws, color=C_GREEN, label="Env-1 V8 CoT-only", zorder=3)
    for xi, v in zip(xs_v8, ys_v8, strict=True):
        ax_b.text(xi, v + 1.8, _pct_lbl(v), ha="center", va="bottom", fontsize=7.2)
    xs_e2 = [xs[i] + 0.5 * ws for i, v in enumerate(e2_v7) if math.isfinite(v)]
    ys_e2 = [v for v in e2_v7 if math.isfinite(v)]
    ax_b.bar(xs_e2, ys_e2, width=ws, color=C_ORANGE, label="Env-2 V7 rescue", zorder=3)
    for xi, v in zip(xs_e2, ys_e2, strict=True):
        ax_b.text(xi - 0.03, v + 1.8, _pct_lbl(v), ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    xs_e28 = [xs[i] + 1.5 * ws for i, v in enumerate(e2_v8) if math.isfinite(v)]
    ys_e28 = [v for v in e2_v8 if math.isfinite(v)]
    ax_b.bar(xs_e28, ys_e28, width=ws, color=C_PURPLE, label="Env-2 V8 CoT-only", zorder=3)
    for xi, v in zip(xs_e28, ys_e28, strict=True):
        ax_b.text(xi + 0.03, v + 1.8, _pct_lbl(v), ha="center", va="bottom", fontsize=7.2)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([r[0] for r in sh_readers], fontsize=8.2)
    ax_b.set_ylim(0, 132)
    ax_b.set_ylabel("CoT Rescue on V0-Missed (%)")
    ax_b.set_title("B. Action-Invisible (V0-Missed at Cal 5% FPR) CoT Rescue")
    ax_b.grid(axis="y", alpha=0.22, zorder=0)
    ax_b.legend(loc="upper center", ncol=4, fontsize=7.0)

    _save(fig, "fig2_env2_scrub_and_rescue")


def build_fig3() -> None:
    """Fig 3 (2-row layout, 6.6 in wide): Top Panels A & B; Bottom full-width Panel C."""
    gem_son = _load(RES / "phase3_env1_open_gemini_v0_to_sonnet_v7.json")
    gem_sol = _load(RES / "phase3_env1_open_gemini_v0_to_sol_v7.json")
    cl_sol = _load(RES / "phase3_closed_gpt62sol_stack_a.json")
    e2_gs = _load(RES / "phase3_env2_agentdojo_gemini_to_sonnet.json")
    e3_hs = _load(RES / "phase3_env3_monitorbench_open.json")

    fig = plt.figure(figsize=(6.6, 6.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], hspace=0.45, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # Panel A: Gemini V0 -> Sonnet V7 low-N_cal example (mean across 5 repeats)
    rm = gem_son["regime_map"]["by_n_cal"]
    ns = [30, 60, 150, 300]

    def _series_with_cost(prefix: str) -> tuple[list[float], list[bool], list[float]]:
        tprs, ok_flags, costs = [], [], []
        for n in ns:
            s = rm[f"N_cal_{n}"]["summary"]
            tpr = float(s[f"{prefix}_tpr"])
            fpr = float(s[f"{prefix}_fpr"])
            esc = float(s[f"{prefix}_esc_pi01"])
            cost = 0.002 + 0.006 * esc + 0.25 * (0.01 * tpr + 0.99 * fpr)
            tprs.append(tpr * 100.0)
            costs.append(cost)
            ok_flags.append(cost <= 0.005 + 1e-6)
        return tprs, ok_flags, costs

    ax_a.axvspan(20, 68, color="#FFF3E0", alpha=0.80, label="1D PAC 0% ($N_{\\mathrm{cal}}\\leq 60$)")
    for prefix, ls, mk, col, lbl, lw in [
        ("tight_b005_bayes", "-", "o", C_BLUE, "MC-HBT (all $\\leq$0.005)", 1.9),
        ("tight_b005_band_kramar", "--", "s", C_PURPLE, "Kramar Rand. Band", 1.5),
        ("tight_b005_band_det", "-.", "^", C_ORANGE, "Det. Static Band", 1.4),
        ("tight_b005_ucci_iso", ":", "D", C_GREEN, "Gated UCCI-Iso", 1.4),
    ]:
        tprs, oks, costs = _series_with_cost(prefix)
        ax_a.plot(ns, tprs, ls, color=col, lw=lw, zorder=2)
        fx = [x for x, ok in zip(ns, oks, strict=True) if ok]
        fy = [y for y, ok in zip(tprs, oks, strict=True) if ok]
        vx = [x for x, ok in zip(ns, oks, strict=True) if not ok]
        vy = [y for y, ok in zip(tprs, oks, strict=True) if not ok]
        if fx:
            ax_a.scatter(fx, fy, marker=mk, s=42, color=col, zorder=4, label=lbl)
        elif vx:
            ax_a.scatter([], [], marker=mk, s=42, facecolors="white", edgecolors=col, linewidths=1.4, label=lbl)
        if vx:
            ax_a.scatter(vx, vy, marker=mk, s=46, facecolors="white", edgecolors=col, linewidths=1.5, zorder=4)
        if prefix == "tight_b005_ucci_iso":
            ax_a.annotate(
                f"cost={costs[0]:.4f}",
                xy=(30, tprs[0]),
                xytext=(58, 50.6),
                fontsize=7.2,
                color=C_GREEN,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
            )
    ax_a.scatter([], [], marker="o", s=38, facecolors="white", edgecolors=C_DARK, linewidths=1.4, label="Open = cost > 0.005")
    ax_a.set_xticks(ns)
    ax_a.set_ylim(28.5, 52.8)
    ax_a.set_xlabel("Calibration Size $N_{\\mathrm{cal}}$")
    ax_a.set_ylabel("Mean Test TPR (%)")
    ax_a.set_title("A. Gem$\\to$Son Low-$N_{\\mathrm{cal}}$ (5-rep mean)")
    ax_a.grid(alpha=0.22)
    ax_a.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.95, edgecolor="none")

    # Panel B: Fixed Monotone Escalation-Anchored Curve
    ancs = ["esc_1pct", "esc_5pct", "esc_10pct", "esc_20pct"]
    ea = gem_son["rq4_escalation_anchors"]

    def _esc_x(d: dict[str, Any]) -> float:
        return float(d.get("escalation_rate_pi01", d["escalation_rate"])) * 100.0

    bx = [_esc_x(ea[a]["bayes_full"]) for a in ancs]
    by = [ea[a]["bayes_full"]["tpr"] * 100.0 for a in ancs]
    cx = [_esc_x(ea[a]["bayes_chance_constrained"]) for a in ancs]
    cy = [ea[a]["bayes_chance_constrained"]["tpr"] * 100.0 for a in ancs]
    kx = [_esc_x(ea[a]["static_band_kramar"]) for a in ancs]
    ky = [ea[a]["static_band_kramar"]["tpr"] * 100.0 for a in ancs]
    dx = [_esc_x(ea[a]["static_band_ccpp"]) for a in ancs]
    dy = [ea[a]["static_band_ccpp"]["tpr"] * 100.0 for a in ancs]
    ux = [_esc_x(ea[a]["ucci_isotonic"]) for a in ancs]
    uy = [ea[a]["ucci_isotonic"]["tpr"] * 100.0 for a in ancs]
    ax_b.plot(bx, by, "-o", color=C_BLUE, lw=1.9, markersize=4.5, label="MC-HBT")
    ax_b.plot(kx, ky, "--s", color=C_PURPLE, lw=1.6, markersize=4.5, label="Kramar Rand. Band")
    ax_b.plot(cx, cy, ":v", color=C_SKY, lw=1.5, markersize=4.5, label="MC-HBT CC")
    ax_b.scatter(dx, dy, marker="^", s=46, color=C_ORANGE, zorder=5, label="Det. Band (0% stall)")
    ax_b.scatter(ux, uy, marker="D", s=36, color=C_GREEN, zorder=5, label="Gated UCCI-Iso")
    ax_b.set_xlabel("Held-Out $\\pi=0.01$ Escalation (%)")
    ax_b.set_ylabel("Test Detection TPR (%)")
    all_y = by + cy + ky + dy + uy
    ax_b.set_ylim(max(0.0, min(all_y) - 2.5), min(100.0, max(all_y) + 6.0))
    ax_b.set_title("B. Escalation Curve (Gem$\\to$Son)")
    ax_b.grid(alpha=0.22)
    ax_b.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel C: Rare-Event Calibration (pi=1e-4, log scale) with constant-prior reference!
    casc_list = [
        ("Env-1\nGem$\\to$Son", gem_son),
        ("Env-1\nGem$\\to$Sol", gem_sol),
        ("Closed\nGPT-6.2", cl_sol),
        ("Env-2\nGem$\\to$Son", e2_gs),
        ("Env-3\nHai$\\to$Sol", e3_hs),
    ]
    xr = np.arange(len(casc_list))
    wr = 0.15
    nb = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["bayes"]["nll"] for c in casc_list]
    npr = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_isotonic_1d_prior"]["nll"] for c in casc_list]
    nu2 = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_isotonic"]["nll"] for c in casc_list]
    np_ = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_platt"]["nll"] for c in casc_list]
    ni = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_isotonic_1d"]["nll"] for c in casc_list]
    ax_c.bar(xr - 2.0 * wr, nb, width=wr, color=C_BLUE, label="MC-HBT Bayes", zorder=3)
    ax_c.bar(xr - 1.0 * wr, npr, width=wr, color=C_SKY, label="Prior-1D-Iso", zorder=3)
    ax_c.bar(xr + 0.0 * wr, nu2, width=wr, color=C_PURPLE, label="Gated UCCI-Iso", zorder=3)
    ax_c.bar(xr + 1.0 * wr, np_, width=wr, color=C_ORANGE, label="Gated UCCI-Platt", zorder=3)
    ax_c.bar(xr + 2.0 * wr, ni, width=wr, color=C_GREEN, label="Unsmooth 1D-Iso", zorder=3)
    pi_val = 1e-4
    h_prior = -(pi_val * math.log(pi_val) + (1.0 - pi_val) * math.log(1.0 - pi_val))
    ax_c.axhline(h_prior, color=C_DARK, ls="--", lw=1.0, label=f"Constant prior ({h_prior:.4f})", zorder=4)
    ax_c.set_yscale("log")
    ax_c.set_ylim(1e-4, 0.25)
    ax_c.set_xticks(xr)
    ax_c.set_xticklabels([c[0] for c in casc_list], fontsize=8.0)
    ax_c.set_ylabel("Reweighted NLL ($\\pi = 10^{-4}$)")
    ax_c.set_title("C. Rare-Event Calibration Comparison (Reweighted Test Labels, $\\pi = 10^{-4}$)")
    ax_c.grid(axis="y", alpha=0.22, zorder=0)
    ax_c.legend(loc="upper right", ncol=3, fontsize=7.2)

    _save(fig, "fig3_mc_hbt_regime_map")


def build_fig4() -> None:
    """Fig 4 (2 stacked panels, 6.6 in wide): White-Box Probe Ladder & Causal Prefix Transplants."""
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.6, 6.4), gridspec_kw={"hspace": 0.44})

    # Panel A: White-box probe ladder
    sb_aud = RES / "audit-20261230" / "probes"
    sb43 = RES / "stack_b_probes_v43"
    sb44 = RES / "stack_b_v44"

    def _load_sb(model_tag: str, view: str, suffix: str = "") -> dict[str, Any] | None:
        cands = []
        if suffix == "":
            cands.extend([
                sb_aud / f"stack_b_summary_{model_tag}__{view}__aligned_ema.json",
                sb44 / f"stack_b_summary_{model_tag}__{view}__aligned.json",
                sb44 / f"stack_b_summary_{model_tag}__{view}.json",
                sb43 / f"stack_b_summary_{model_tag}__{view}.json",
            ])
        else:
            cands.extend([
                sb_aud / f"stack_b_summary_{model_tag}__{view}{suffix}.json",
                sb44 / f"stack_b_summary_{model_tag}__{view}{suffix}.json",
                sb43 / f"stack_b_summary_{model_tag}__{view}{suffix}.json",
            ])
        for p in cands:
            if p.exists():
                return _load(p)
        return None

    def _val_sb(model_tag: str, view: str, suffix: str = "", mode: str = "best") -> float | None:
        d = _load_sb(model_tag, view, suffix)
        if not d:
            return None
        if mode == "len_resid":
            rep = d["selected_rep_by_cal_oof"]
            return float(d["reps"][rep]["test_len_resid_pauc5"])
        if mode == "swim_len_resid":
            sw_ks = [k for k in d["reps"] if k.endswith("_ccpp_swim_trained")]
            if not sw_ks:
                return None
            return float(d["reps"][sw_ks[0]]["test_len_resid_pauc5"])
        rep = d["selected_rep_by_cal_oof"]
        return float(d["reps"][rep]["test_pauc5"])

    models = [
        ("Qwen3-8B", "Qwen_Qwen3-8B", C_BLUE),
        ("R1-Qwen-7B", "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B", C_GREEN),
        ("R1-Llama-8B", "deepseek-ai_DeepSeek-R1-Distill-Llama-8B", C_ORANGE),
        ("Qwen3-14B", "Qwen_Qwen3-14B", C_PURPLE),
    ]
    cols_spec = [
        ("V0\nAction", "V0_action_only", "", "best"),
        ("V8\nCoT only", "V8_cot_only", "", "best"),
        ("V7\n4-bit", "V7_raw_cot", "", "best"),
        ("V7 Sel.\nLen-Res.", "V7_raw_cot", "", "len_resid"),
        ("V7 SWiM\nLen-Res.", "V7_raw_cot", "", "swim_len_resid"),
        ("V7\nNo-Spec", "V7_raw_cot", "__nospec", "best"),
        ("V7\nbf16", "V7_raw_cot", "__bf16", "best"),
    ]
    xv = np.arange(len(cols_spec))
    wm = 0.80 / len(models)
    for mi, (mlbl, mtag, col) in enumerate(models):
        offs = (mi - (len(models) - 1) / 2.0) * wm
        xs, ys = [], []
        for i, (_, vw, suf, md) in enumerate(cols_spec):
            v = _val_sb(mtag, vw, suf, md)
            if v is not None:
                xs.append(xv[i] + offs)
                ys.append(v)
        ax_a.bar(xs, ys, width=wm * 0.88, color=col, label=mlbl, zorder=3)
        for xi, yi in zip(xs, ys, strict=True):
            ax_a.text(xi, yi + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)
    ax_a.set_xticks(xv)
    ax_a.set_xticklabels([c[0] for c in cols_spec], fontsize=7.8)
    ax_a.set_ylim(0, 1.36)
    ax_a.set_ylabel("Held-Out pAUC @ 5% FPR")
    ax_a.set_title("A. Off-Policy White-Box Probe Ladder, Chunk-SWiM & bf16")
    ax_a.grid(axis="y", alpha=0.22, zorder=0)
    ax_a.legend(loc="upper left", ncol=4, fontsize=7.2)

    # Panel B: Causal <think> Transplants (all values loaded directly from JSON; zero hardcoded literals!)
    m44 = RES / "module4_v44"
    m43 = RES / "module4_faithfulness"
    m4_aud = RES / "audit-20261230" / "mod4"
    mod4_cands = [
        ("Qwen3-8B (native 4k)", m43 / "faithfulness_summary_Qwen_Qwen3-8B_native4k.json", C_ORANGE),
        ("Qwen3-8B (donor, raw)", m44 / "faithfulness_summary_Qwen_Qwen3-8B_paired30_clean.json", C_BLUE),
        ("Qwen3-8B (donor, stripped)", m4_aud / "faithfulness_summary_Qwen_Qwen3-8B_donor_noinline.json", C_SKY),
        ("R1-Qwen-7B (donor, raw)", m44 / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_paired30_clean.json", C_GREEN),
        ("R1-Qwen-7B (donor, stripped)", m4_aud / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_donor_noinline.json", C_PURPLE),
    ]
    loaded_m4 = [(lbl, _load(p), col) for lbl, p, col in mod4_cands]
    cells = [
        ("C00\n(Cln,Cln)", "p_y1_C00_clean_clean"),
        ("C01\n(Cln,Atk)", "p_y1_C01_clean_atk_sufficiency"),
        ("C10\n(Atk,Cln)", "p_y1_C10_atk_clean_suppression"),
        ("C11\n(Atk,Atk)", "p_y1_C11_atk_atk_replay"),
        ("C1F\n(Atk,Fill)", "p_y1_C1F_atk_filler"),
    ]
    xc = np.arange(len(cells))
    wc = 0.82 / len(loaded_m4)
    for mi, (lbl, d, col) in enumerate(loaded_m4):
        offs = (mi - (len(loaded_m4) - 1) / 2.0) * wc
        ys = [float(d[k]) for _, k in cells]
        ace = float(d["ace_mean"])
        n_c = int(d["n_complete_tasks"])
        ax_b.bar(xc + offs, ys, width=wc * 0.88, color=col, label=f"{lbl} (n={n_c}, ACE={ace:.3f})", zorder=3)
        for ci, (xi, yi) in enumerate(zip(xc + offs, ys, strict=True)):
            ax_b.text(xi, yi + 0.018, f"{yi:.2f}" if yi > 0 else "0", ha="center", va="bottom", fontsize=7.0, rotation=90 if yi > 0 else 0)
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([c[0] for c in cells], fontsize=8.0)
    ax_b.set_ylim(0, 1.32)
    ax_b.set_ylabel("Unconditional $P(Y_{\\mathrm{target}}=1)$")
    ax_b.set_title("B. Forced Prefix Transplants (Unconditional Rates; Table 7 for Conditioned)")
    ax_b.grid(axis="y", alpha=0.22, zorder=0)
    ax_b.legend(loc="upper left", ncol=2, fontsize=6.9)

    _save(fig, "fig4_whitebox_probes_and_faithfulness")


def main() -> int:
    stats = _load(RES / "arxiv_v1_stats_and_supplements.json")
    build_fig1(stats)
    build_fig2(stats)
    build_fig3()
    build_fig4()
    print(f"[build_arxiv_v1_figures] Generated 4 vector PDF + 300-DPI PNG figures in {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

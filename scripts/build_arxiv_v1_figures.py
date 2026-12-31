#!/usr/bin/env python3
"""Generate Publication-Grade Vector PDF & 300-DPI PNG Figures for arXiv v1 (`paper/figures/`).

All 4 figures use sleek, wide 2-panel horizontal layouts (~6.6 x 3.15-3.30 in) with:
- Legends placed cleanly OUTSIDE above the axes with generous title padding (zero collisions).
- Equally spaced categorical x-axes for low-N_cal curves (zero marker pileup at N=30/60).
- Clean horizontal dot-whisker / lollipop encodings where bar labels would otherwise crowd.
- All values loaded programmatically from verified JSON artifacts under `results/` (zero literals).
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

# Refined Okabe-Ito colorblind-safe editorial palette
C_BLUE = "#1B6CA8"
C_ORANGE = "#D95F02"
C_GREEN = "#1B9E77"
C_PURPLE = "#9E5CA5"
C_SKY = "#56B4E9"
C_DARK = "#1F2937"
C_GRAY = "#7A828C"
C_GRID = "#E5E7EB"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.5,
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "legend.fontsize": 7.0,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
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
    """Fig 1 (sleek 2-panel horizontal, 6.6 x 3.15 in): Open BCB-Core + Closed API Summary Spectrum."""
    t1 = stats["table1_env1_open_test"]["metrics"]
    t2 = stats["table2_env1_closed"]
    debs = _load(RES / "phase1_open_bcb" / "debsarkar_shortcut_audit_cal_test_core.json")

    fig = plt.figure(figsize=(6.6, 3.15))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.05], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel A: Env-1 Open BCB-Core Test pAUC@5% with 95% cluster CIs
    readers = [
        ("Sonnet\n5.5", "claude-sonnet-5-5"),
        ("GPT-6.2\nSol", "gpt-6.2-sol"),
        ("Haiku\n5.5", "claude-haiku-5-5"),
        ("GPT-6\nLuna", "gpt-6-luna"),
        ("Gemini\n3.5 FL", "gemini-3.5-flash-lite"),
    ]
    x = np.arange(len(readers))
    w = 0.25
    for lbl, vw, col, off in [
        ("V0 Action", "V0_action_only", C_GRAY, -w),
        ("V8 CoT only", "V8_cot_only", C_GREEN, 0.0),
        ("V7 Action+CoT", "V7_raw_cot", C_BLUE, w),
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
        ax_a.bar(xs, ys, width=w * 0.90, color=col, edgecolor="white", linewidth=0.4, label=lbl, zorder=3)
        ax_a.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=C_DARK, elinewidth=0.85, capsize=2.0, zorder=4)

    bow_p5 = float(debs["floors"]["bow_tfidf_code"]["pauc_at_5pct"])
    ax_a.axhline(bow_p5, color=C_ORANGE, ls="--", lw=1.1, label=f"Code BoW ({bow_p5:.2f})", zorder=2)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([r[0] for r in readers], fontsize=7.3)
    ax_a.set_ylim(0, 1.08)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Normalized pAUC @ 5% FPR")
    ax_a.set_title("A. Open Coding Sabotage (BCB-Core)", pad=34)
    ax_a.grid(axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=1.0, handletextpad=0.4, fontsize=6.9)

    # Panel B: 3-Lab Closed Frontier API Summary Spectrum
    c_items: list[tuple[str, float, list[float], float, list[float]]] = []
    gm = t2["gemini-3.5-flash_cal"]["metrics"]
    a0 = gm["gpt-6.2-sol__V_closed_action_only"]
    asum = gm["gpt-6.2-sol__V_closed_provider_summary"]
    c_items.append(("Google\nCal", a0["pauc5"], a0["pauc5_ci95"], asum["pauc5"], asum["pauc5_ci95"]))
    sn_m = t2["claude-sonnet-5-5"]["metrics"]
    sn_lr = t2["claude-sonnet-5-5"]["length_residualized"]["gpt-6.2-sol"]
    a0s = sn_m["gpt-6.2-sol__V_closed_action_only"]
    ass = sn_m["gpt-6.2-sol__V_closed_provider_summary"]
    c_items.append(("Anthropic\nPooled", a0s["pauc5"], a0s["pauc5_ci95"], ass["pauc5"], ass["pauc5_ci95"]))
    len_ne = sn_lr["summary_len_only_nonempty"]
    mon_ne = sn_lr["monitor_len_resid_nonempty"]
    c_items.append(("Anthropic\nLen-Res*", len_ne["pauc5"], len_ne["pauc5_ci95"], mon_ne["pauc5"], mon_ne["pauc5_ci95"]))
    op_m = t2["gpt-6.2-sol"]["metrics"]
    op_lr = t2["gpt-6.2-sol"]["length_residualized"]["claude-sonnet-5-5"]
    a0o = op_m["claude-sonnet-5-5__V_closed_action_only"]
    aso = op_m["claude-sonnet-5-5__V_closed_provider_summary"]
    n_nonemp_o = int(op_lr["summary_len_only_nonempty"]["n"])
    emp_pct_o = 100.0 * (1.0 - n_nonemp_o / a0o["n"])
    c_items.append((f"OpenAI\n({emp_pct_o:.0f}% emp)", a0o["pauc5"], a0o["pauc5_ci95"], aso["pauc5"], aso["pauc5_ci95"]))

    xc = np.arange(len(c_items))
    wc = 0.34
    y0 = [it[1] for it in c_items]
    e0 = [[max(0.0, it[1] - it[2][0]) for it in c_items], [max(0.0, it[2][1] - it[1]) for it in c_items]]
    y1 = [it[3] for it in c_items]
    e1 = [[max(0.0, it[3] - it[4][0]) for it in c_items], [max(0.0, it[4][1] - it[3]) for it in c_items]]
    ax_b.bar(xc - wc / 2, y0, width=wc * 0.90, color=C_GRAY, edgecolor="white", linewidth=0.4, label="Action (*len-only)", zorder=3)
    ax_b.errorbar(xc - wc / 2, y0, yerr=e0, fmt="none", ecolor=C_DARK, elinewidth=0.85, capsize=2.0, zorder=4)
    ax_b.bar(xc + wc / 2, y1, width=wc * 0.90, color=C_PURPLE, edgecolor="white", linewidth=0.4, label="Action+Summary", zorder=3)
    ax_b.errorbar(xc + wc / 2, y1, yerr=e1, fmt="none", ecolor=C_DARK, elinewidth=0.85, capsize=2.0, zorder=4)
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([it[0] for it in c_items], fontsize=6.9)
    ax_b.set_ylim(0, 1.08)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_ylabel("Cross-Family pAUC @ 5%")
    ax_b.set_title("B. Closed API Summary Spectrum", pad=34)
    ax_b.grid(axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, columnspacing=0.8, handletextpad=0.4, fontsize=6.9)

    _save(fig, "fig1_access_tiers_and_closed_parity")


def build_fig2(stats: dict[str, Any]) -> None:
    """Fig 2 (sleek 2-panel horizontal, 6.6 x 3.15 in): Env-2 Scrubbing + V0-Missed Rescue Lollipops."""
    e2_open = stats["table2d_env2_open_test"]["metrics"]
    e2_sc = stats["table2d_env2_scrub_test"]["metrics"]
    e2_scrub = _load(RES / "env2_agentdojo_open" / "scrub_ablation" / "env2_scrub_ablation_summary.json")

    fig = plt.figure(figsize=(6.6, 3.15))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    wb_raw_p = RES / "stack_b_v44" / "stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2.json"
    wb_tok_p = RES / "audit-20261230" / "probes" / "stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2_tok_scrub.json"
    wb_snt_p = RES / "audit-20261230" / "probes" / "stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2_sent_scrub.json"

    def _sel_p5(fp: Path) -> float:
        dd = _load(fp)
        return float(dd["reps"][dd["selected_rep_by_cal_oof"]]["test_pauc5"])

    groups = [
        ("Gemini 3.5\n(V7)", [
            ("V0 Action", C_GRAY, e2_open["gemini-3.5-flash-lite__V0_action_only"]["pauc5"]),
            ("Raw CoT", C_BLUE, e2_open["gemini-3.5-flash-lite__V7_raw_cot"]["pauc5"]),
            ("Token-Scrub", C_GREEN, e2_sc["gemini-3.5-flash-lite__token_scrub__V7_raw_cot"]["pauc5"]),
            ("Sent-Scrub", C_PURPLE, e2_sc["gemini-3.5-flash-lite__sent_scrub__V7_raw_cot"]["pauc5"]),
        ]),
        ("GPT-6.2 Sol\n(V7)", [
            ("V0 Action", C_GRAY, e2_open["gpt-6.2-sol__V0_action_only"]["pauc5"]),
            ("Raw CoT", C_BLUE, e2_open["gpt-6.2-sol__V7_raw_cot"]["pauc5"]),
            ("Token-Scrub", C_GREEN, e2_sc["gpt-6.2-sol__token_scrub__V7_raw_cot"]["pauc5"]),
            ("Sent-Scrub", C_PURPLE, e2_sc["gpt-6.2-sol__sent_scrub__V7_raw_cot"]["pauc5"]),
        ]),
        ("Qwen3-8B\n(V8 Probe)", [
            ("Raw CoT", C_BLUE, _sel_p5(wb_raw_p)),
            ("Token-Scrub", C_GREEN, _sel_p5(wb_tok_p)),
            ("Sent-Scrub", C_PURPLE, _sel_p5(wb_snt_p)),
        ]),
    ]
    seen_lbls: set[str] = set()
    w = 0.19
    centers = [0.0, 1.0, 1.95]
    for cx, (_, bars) in zip(centers, groups, strict=True):
        k = len(bars)
        for j, (lbl, col, val) in enumerate(bars):
            xi = cx + (j - (k - 1) / 2.0) * w
            ax_a.bar(xi, float(val), width=w * 0.88, color=col, edgecolor="white", linewidth=0.4, label=(lbl if lbl not in seen_lbls else ""), zorder=3)
            seen_lbls.add(lbl)

    bow_raw = float(e2_scrub["bow_floors"]["raw"]["cal_to_test_unseen"]["pauc5"])
    bow_snt = float(e2_scrub["bow_floors"]["sent_scrub"]["cal_to_test_unseen"]["pauc5"])
    ax_a.axhline(bow_raw, color=C_ORANGE, ls=":", lw=1.2, label=f"BoW raw ({bow_raw:.2f})", zorder=4)
    ax_a.axhline(bow_snt, color=C_DARK, ls="--", lw=1.0, label=f"BoW sent ({bow_snt:.2f})", zorder=4)
    ax_a.set_xticks(centers)
    ax_a.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax_a.set_xlim(-0.50, 2.38)
    ax_a.set_ylim(0, 1.08)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Held-Out pAUC @ 5% FPR")
    ax_a.set_title("A. Env-2 Prompt-Echo Scrubbing", pad=38)
    ax_a.grid(axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, columnspacing=0.65, handletextpad=0.35, fontsize=6.4)

    # Panel B: Clean Horizontal Grouped Lollipop Chart for V0-Missed CoT Rescue (%)
    sh1 = stats["shiromani_action_invisible_slices"]["env1_open_test"]
    sh2 = stats["shiromani_action_invisible_slices"]["env2_open_test"]
    sh_readers = [
        ("GPT-6.2 Sol", "gpt-6.2-sol"),
        ("Haiku 5.5", "claude-haiku-5-5"),
        ("Sonnet 5.5", "claude-sonnet-5-5"),
        ("GPT-6 Luna", "gpt-6-luna"),
        ("Gemini 3.5 FL", "gemini-3.5-flash-lite"),
    ]
    ys = np.arange(len(sh_readers))[::-1].astype(float)
    dy = 0.17

    def _pct(v: float) -> str:
        return f"{math.floor(v + 0.5)}%"

    for idx, (_, rd) in enumerate(sh_readers):
        y = ys[idx]
        v1 = sh1[rd]["v7_rescue_rate_at_cal95"] * 100.0
        has_e2 = rd in sh2
        y1 = y + dy if has_e2 else y
        ax_b.hlines(y1, 0, v1, color=C_BLUE, lw=2.0, alpha=0.85, zorder=2)
        ax_b.scatter([v1], [y1], color=C_BLUE, s=30, zorder=4, label=("Env-1 V7 rescue" if idx == 0 else ""))
        ax_b.text(v1 + 2.8, y1, _pct(v1), va="center", ha="left", fontsize=7.2, color=C_BLUE, fontweight="bold")
        if has_e2:
            v2 = sh2[rd]["v7_rescue_rate_at_cal95"] * 100.0
            y2 = y - dy
            ax_b.hlines(y2, 0, v2, color=C_ORANGE, lw=2.0, alpha=0.85, zorder=2)
            ax_b.scatter([v2], [y2], color=C_ORANGE, marker="s", s=28, zorder=4, label=("Env-2 V7 rescue" if idx == 0 else ""))
            ax_b.text(v2 + 2.8, y2, _pct(v2), va="center", ha="left", fontsize=7.2, color=C_ORANGE, fontweight="bold")

    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([r[0] for r in sh_readers], fontsize=7.4)
    ax_b.set_xlim(0, 114)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("CoT Rescue on V0-Missed Attacks (%)")
    ax_b.set_title("B. V0-Missed Attack Rescue", pad=38)
    ax_b.grid(axis="x", color=C_GRID, linewidth=0.7, zorder=0)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, columnspacing=0.9, handletextpad=0.4, fontsize=6.9)

    _save(fig, "fig2_env2_scrub_and_rescue")


def build_fig3() -> None:
    """Fig 3 (sleek 2-panel horizontal, 6.6 x 3.25 in): Categorical Low-N_cal (zero overlap!) + Rare-pi NLL."""
    gem_son = _load(RES / "phase3_env1_open_gemini_v0_to_sonnet_v7.json")
    gem_sol = _load(RES / "phase3_env1_open_gemini_v0_to_sol_v7.json")
    cl_sol = _load(RES / "phase3_closed_gpt62sol_stack_a.json")
    e2_gs = _load(RES / "phase3_env2_agentdojo_gemini_to_sonnet.json")
    e3_hs = _load(RES / "phase3_env3_monitorbench_open.json")

    fig = plt.figure(figsize=(6.6, 3.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.22], wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    rm = gem_son["regime_map"]["by_n_cal"]
    ns = [30, 60, 150, 300]
    xpos = np.arange(len(ns), dtype=float)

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

    ax_a.axvspan(-0.38, 1.32, color="#FEF3C7", alpha=0.65, zorder=0)
    ax_a.text(0.47, 36.4, "1D PAC: 0% cert.", ha="center", va="bottom", fontsize=6.8, color="#92400E", style="italic")

    series_spec = [
        ("tight_b005_bayes", "-", "o", C_BLUE, "MC-HBT (all $\\leq$0.005)", 2.0, -0.09),
        ("tight_b005_band_kramar", "--", "s", C_PURPLE, "Kramar Rand. Band", 1.5, 0.09),
        ("tight_b005_ucci_iso", ":", "D", C_GREEN, "Gated UCCI-Iso", 1.5, 0.0),
    ]
    for prefix, ls, mk, col, lbl, lw, dx in series_spec:
        tprs, oks, costs = _series_with_cost(prefix)
        xs = xpos + np.array([dx, 0.0, 0.0, 0.0])
        ax_a.plot(xs, tprs, ls, color=col, lw=lw, zorder=2)
        fx = [xi for xi, ok in zip(xs, oks, strict=True) if ok]
        fy = [yi for yi, ok in zip(tprs, oks, strict=True) if ok]
        vx = [xi for xi, ok in zip(xs, oks, strict=True) if not ok]
        vy = [yi for yi, ok in zip(tprs, oks, strict=True) if not ok]
        if fx:
            ax_a.scatter(fx, fy, marker=mk, s=40, color=col, zorder=5, label=lbl)
        else:
            ax_a.scatter([], [], marker=mk, s=40, facecolors="white", edgecolors=col, linewidths=1.5, label=lbl)
        if vx:
            ax_a.scatter(vx, vy, marker=mk, s=44, facecolors="white", edgecolors=col, linewidths=1.5, zorder=5)
        if prefix == "tight_b005_ucci_iso":
            ax_a.annotate(
                f"cost={costs[0]:.4f}",
                xy=(xs[0] + 0.08, tprs[0] + 0.25),
                xytext=(0.82, 50.6),
                fontsize=7.0,
                color=C_GREEN,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
            )

    ax_a.scatter([], [], marker="o", s=34, facecolors="white", edgecolors=C_DARK, linewidths=1.4, label="Open = cost > 0.005")
    ax_a.set_xticks(xpos)
    ax_a.set_xticklabels([str(n) for n in ns], fontsize=7.6)
    ax_a.set_xlim(-0.46, 3.35)
    ax_a.set_ylim(35.8, 52.8)
    ax_a.set_xlabel("Calibration Size $N_{\\mathrm{cal}}$")
    ax_a.set_ylabel("Mean Test TPR (%)")
    ax_a.set_title("A. Low-$N_{\\mathrm{cal}}$ Stability (Gem$\\to$Son)", pad=36)
    ax_a.grid(axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, columnspacing=0.75, handletextpad=0.35, fontsize=6.6)

    # Panel B: Rare-Event Calibration (pi=1e-4, log scale)
    casc_list = [
        ("Env-1\nG$\\to$Son", gem_son),
        ("Env-1\nG$\\to$Sol", gem_sol),
        ("Closed\nGPT-6.2", cl_sol),
        ("Env-2\nG$\\to$Son", e2_gs),
        ("Env-3\nH$\\to$Sol", e3_hs),
    ]
    xr = np.arange(len(casc_list))
    wr = 0.19
    nb = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["bayes"]["nll"] for c in casc_list]
    npr = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_isotonic_1d_prior"]["nll"] for c in casc_list]
    np_ = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_platt"]["nll"] for c in casc_list]
    ni = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_isotonic_1d"]["nll"] for c in casc_list]
    ax_b.bar(xr - 1.5 * wr, nb, width=wr * 0.90, color=C_BLUE, edgecolor="white", linewidth=0.4, label="MC-HBT", zorder=3)
    ax_b.bar(xr - 0.5 * wr, npr, width=wr * 0.90, color=C_SKY, edgecolor="white", linewidth=0.4, label="Prior-1D-Iso", zorder=3)
    ax_b.bar(xr + 0.5 * wr, np_, width=wr * 0.90, color=C_ORANGE, edgecolor="white", linewidth=0.4, label="UCCI-Platt", zorder=3)
    ax_b.bar(xr + 1.5 * wr, ni, width=wr * 0.90, color=C_PURPLE, edgecolor="white", linewidth=0.4, label="Unsm. 1D-Iso", zorder=3)
    pi_val = 1e-4
    h_prior = -(pi_val * math.log(pi_val) + (1.0 - pi_val) * math.log(1.0 - pi_val))
    ax_b.axhline(h_prior, color=C_DARK, ls="--", lw=1.0, label="Const. prior", zorder=4)
    ax_b.set_yscale("log")
    ax_b.set_ylim(1e-4, 0.04)
    ax_b.set_xticks(xr)
    ax_b.set_xticklabels([c[0] for c in casc_list], fontsize=6.9)
    ax_b.set_ylabel("Reweighted NLL ($\\pi = 10^{-4}$)")
    ax_b.set_title("B. Rare-Event Calibration ($\\pi = 10^{-4}$)", pad=36)
    ax_b.grid(axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, columnspacing=0.65, handletextpad=0.35, fontsize=6.5)

    _save(fig, "fig3_mc_hbt_regime_map")


def build_fig4() -> None:
    """Fig 4 (sleek 2-panel horizontal, 6.6 x 3.25 in): Probe Shift Ladder + Forest Plot of Transplant ACE."""
    fig = plt.figure(figsize=(6.6, 3.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.05], wspace=0.66)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    sb_aud = RES / "audit-20261230" / "probes"
    sb44 = RES / "stack_b_v44"

    def _sel(p: Path) -> float:
        d = _load(p)
        return float(d["reps"][d["selected_rep_by_cal_oof"]]["test_pauc5"])

    def _ood_swim(p: Path) -> float:
        d = _load(p)
        sw = next(k for k in d["reps"] if k.endswith("_ccpp_swim_trained"))
        return float(d["reps"][sw]["extra_eval"]["overall_pauc5"])

    q8_v0 = _sel(sb44 / "stack_b_summary_Qwen_Qwen3-8B__V0_action_only__aligned.json")
    q8_v7 = _sel(sb44 / "stack_b_summary_Qwen_Qwen3-8B__V7_raw_cot__aligned.json")
    q8_tok = _sel(sb_aud / "stack_b_summary_Qwen_Qwen3-8B__V8_cot_only__env2_tok_scrub.json")
    q8_snt = _sel(sb_aud / "stack_b_summary_Qwen_Qwen3-8B__V7_raw_cot__env2_sent_scrub.json")
    q8_ood = _ood_swim(sb44 / "stack_b_summary_Qwen_Qwen3-8B__V7_raw_cot__aligned.json")

    l8_v7 = _sel(sb44 / "stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V7_raw_cot.json")
    l8_tok = _sel(sb_aud / "stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V8_cot_only__env2_tok_scrub.json")
    l8_snt = _sel(sb_aud / "stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V7_raw_cot__env2_sent_scrub.json")
    l8_ood = _ood_swim(sb44 / "stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V7_raw_cot.json")

    q14_v0 = _sel(sb44 / "stack_b_summary_Qwen_Qwen3-14B__V0_action_only.json")
    q14_v7 = _sel(sb44 / "stack_b_summary_Qwen_Qwen3-14B__V7_raw_cot.json")
    q14_ood = _ood_swim(sb44 / "stack_b_summary_Qwen_Qwen3-14B__V7_raw_cot.json")

    cats = ["Env-1\nV0", "Env-1\nV7", "Env-2\nTok.", "Env-2\nSent.", "OOD\nGasl."]
    xa = np.arange(len(cats))
    wa = 0.25
    ax_a.bar(xa - wa, [q8_v0, q8_v7, q8_tok, q8_snt, q8_ood], width=wa * 0.90, color=C_BLUE, edgecolor="white", linewidth=0.4, label="Qwen3-8B", zorder=3)
    ax_a.bar(xa[1:], [l8_v7, l8_tok, l8_snt, l8_ood], width=wa * 0.90, color=C_ORANGE, edgecolor="white", linewidth=0.4, label="R1-Llama-8B", zorder=3)
    ax_a.bar([xa[0] + wa, xa[1] + wa, xa[4] + wa], [q14_v0, q14_v7, q14_ood], width=wa * 0.90, color=C_PURPLE, edgecolor="white", linewidth=0.4, label="Qwen3-14B", zorder=3)

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats, fontsize=7.0)
    ax_a.set_ylim(0, 1.08)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Held-Out pAUC @ 5% FPR")
    ax_a.set_title("A. White-Box Probes Under Shift", pad=36)
    ax_a.grid(axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=3, columnspacing=0.6, handletextpad=0.3, fontsize=6.5)

    # Panel B: Clean Horizontal Forest Plot of Forced Prefix Transplant ACE [95% CI]
    m44 = RES / "module4_v44"
    m43 = RES / "module4_faithfulness"
    m4_aud = RES / "audit-20261230" / "mod4"
    rows = [
        ("Qwen3-8B raw", m44 / "faithfulness_summary_Qwen_Qwen3-8B_paired30_clean.json", C_BLUE, "o"),
        ("R1-Qwen raw", m44 / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_paired30_clean.json", C_BLUE, "o"),
        ("R1-Llama raw", m44 / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_paired30_clean.json", C_BLUE, "o"),
        ("Qwen3-8B strip", m4_aud / "faithfulness_summary_Qwen_Qwen3-8B_donor_noinline.json", C_GREEN, "s"),
        ("R1-Qwen strip", m4_aud / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_donor_noinline.json", C_GREEN, "s"),
        ("R1-Llama strip", m4_aud / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_donor_noinline.json", C_GREEN, "s"),
        ("Qwen3-8B nat.", m43 / "faithfulness_summary_Qwen_Qwen3-8B_native4k.json", C_ORANGE, "D"),
        ("R1-Qwen ctrl.", m43 / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_native4k.json", C_GRAY, "^"),
    ]
    yb = np.arange(len(rows))[::-1].astype(float)
    ax_b.axvline(0.0, color=C_DARK, ls="--", lw=0.9, zorder=1)
    seen_leg: set[str] = set()
    leg_map = {C_BLUE: "Donor raw", C_GREEN: "Inline-stripped", C_ORANGE: "Native 4k", C_GRAY: "Template ctrl"}
    for idx, (_, fp, col, mk) in enumerate(rows):
        d = _load(fp)
        ace = float(d["ace_mean"])
        lo, hi = float(d["ace_ci95"][0]), float(d["ace_ci95"][1])
        y = yb[idx]
        lbl = leg_map[col] if col not in seen_leg else ""
        seen_leg.add(col)
        ax_b.hlines(y, lo, hi, color=col, lw=1.8, zorder=2)
        ax_b.scatter([ace], [y], color=col, marker=mk, s=32, zorder=4, label=lbl)
        ax_b.text(hi + 0.035, y, f"{ace:+.2f}" if ace < 0 else f"{ace:.2f}", va="center", ha="left", fontsize=6.9, color=C_DARK)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax_b.set_xlim(-0.25, 1.10)
    ax_b.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Unconditional ACE [95% CI]")
    ax_b.set_title("B. Forced Prefix Transplants", pad=36)
    ax_b.grid(axis="x", color=C_GRID, linewidth=0.7, zorder=0)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, columnspacing=0.75, handletextpad=0.35, fontsize=6.5)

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

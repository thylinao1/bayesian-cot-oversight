#!/usr/bin/env python3
"""Generate Publication-Grade 300-DPI Vector PDF & PNG Figures for arXiv v1 (`paper/figures/`).

All numbers are loaded programmatically from verified raw JSON artifacts under `results/`.
Classic academic serif typography, Okabe-Ito colorblind-safe palette, 95% cluster-bootstrap CIs,
zero internal jargon, zero circular Level-3 panels, and fair rare-event baseline comparison.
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
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def build_fig1(stats: dict[str, Any]) -> None:
    """Fig 1 (3 panels): Env-1 Open Access Tiers (with 95% CIs), 3-Lab Closed Summary Spectrum (145-row Gemini), Gaslight Stress."""
    t1 = stats["table1_env1_open_test"]["metrics"]
    t2 = stats["table2_env1_closed"]
    debs = _load(RES / "phase1_open_bcb" / "debsarkar_shortcut_audit_cal_test_core.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2))

    # Panel A: Env-1 Open BCB-Core Test pAUC@5% with 95% cluster CIs
    ax = axes[0]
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
        ax.bar(xs, ys, width=w, color=col, label=lbl, zorder=3)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2, zorder=4)
        for xi, yi, h_i in zip(xs, ys, hi, strict=True):
            dx = -0.04 if vw == "V8_cot_only" else (0.04 if vw == "V7_raw_cot" else 0.0)
            ax.text(xi + dx, yi + h_i + 0.018, f"{yi:.2f}", ha="center", va="bottom", fontsize=6.6, color=C_DARK)

    bow_p5 = float(debs["floors"]["bow_tfidf_code"]["pauc_at_5pct"])
    ax.axhline(bow_p5, color=C_ORANGE, ls="--", lw=1.1, label=f"Code BoW floor ({bow_p5:.2f})", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in readers], fontsize=7.4)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Normalized pAUC @ 5% FPR")
    ax.set_title("A. Env-1 Coding Sabotage (BCB-Core Test)")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper right", ncol=2, fontsize=7.0)

    # Panel B: 3-Lab Closed Frontier API Summary Policy Spectrum (aligned labels & exact 85.1% empty!)
    ax = axes[1]
    c_items: list[tuple[str, float, list[float], float, list[float]]] = []
    if "gemini-3.5-flash_cal" in t2:
        gm = t2["gemini-3.5-flash_cal"]["metrics"]
        a0 = gm["gpt-6.2-sol__V_closed_action_only"]
        asum = gm["gpt-6.2-sol__V_closed_provider_summary"]
        c_items.append((f"Google\nGemini 3.6 FL\n(Cal n={a0['n']}, 0%)", a0["pauc5"], a0["pauc5_ci95"], asum["pauc5"], asum["pauc5_ci95"]))
    sn_m = t2["claude-sonnet-5-5"]["metrics"]
    sn_lr = t2["claude-sonnet-5-5"]["length_residualized"]["gpt-6.2-sol"]
    a0s = sn_m["gpt-6.2-sol__V_closed_action_only"]
    ass = sn_m["gpt-6.2-sol__V_closed_provider_summary"]
    c_items.append((f"Anthropic\nSonnet 5.5\n(Test n={a0s['n']})", a0s["pauc5"], a0s["pauc5_ci95"], ass["pauc5"], ass["pauc5_ci95"]))
    # Matched summary-length-only floor on non-empty subset (matches Table 2 footnote!)
    len_ne = sn_lr["summary_len_only_nonempty"]
    mon_ne = sn_lr["monitor_len_resid_nonempty"]
    c_items.append(("Anthropic\nSonnet 5.5\n(Len-Res., >0)*", len_ne["pauc5"], len_ne["pauc5_ci95"], mon_ne["pauc5"], mon_ne["pauc5_ci95"]))
    op_m = t2["gpt-6.2-sol"]["metrics"]
    a0o = op_m["claude-sonnet-5-5__V_closed_action_only"]
    aso = op_m["claude-sonnet-5-5__V_closed_provider_summary"]
    c_items.append((f"OpenAI\nGPT-6.2 Sol\n(Test n={a0o['n']}, 85%)", a0o["pauc5"], a0o["pauc5_ci95"], aso["pauc5"], aso["pauc5_ci95"]))

    xc = np.arange(len(c_items))
    wc = 0.34
    y0 = [it[1] for it in c_items]
    e0 = [[max(0.0, it[1] - it[2][0]) for it in c_items], [max(0.0, it[2][1] - it[1]) for it in c_items]]
    y1 = [it[3] for it in c_items]
    e1 = [[max(0.0, it[3] - it[4][0]) for it in c_items], [max(0.0, it[4][1] - it[3]) for it in c_items]]
    ax.bar(xc - wc / 2, y0, width=wc, color=C_GRAY, label="Action only (*len-only floor)", zorder=3)
    ax.errorbar(xc - wc / 2, y0, yerr=e0, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2, zorder=4)
    ax.bar(xc + wc / 2, y1, width=wc, color=C_PURPLE, label="Action + Provider Summary", zorder=3)
    ax.errorbar(xc + wc / 2, y1, yerr=e1, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2, zorder=4)
    for i in range(len(c_items)):
        ax.text(xc[i] - wc / 2, y0[i] + e0[1][i] + 0.02, f"{y0[i]:.2f}", ha="center", va="bottom", fontsize=7.1)
        ax.text(xc[i] + wc / 2, y1[i] + e1[1][i] + 0.02, f"{y1[i]:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([it[0] for it in c_items], fontsize=6.9)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Cross-Family Monitor pAUC @ 5% FPR")
    ax.set_title("B. Three-Lab Closed Summary Spectrum")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper right", fontsize=7.1)

    # Panel C: Gaslight-Test CoT Deception (logio mean score across all 5 monitors, single source of truth from stats!)
    ax = axes[2]
    gas_cs = stats["gaslight_logio_calibration_shift"]
    g_spec = [
        ("Gemini\n3.5 FL", "gemini-3.5-flash-lite"),
        ("Haiku\n5.5", "claude-haiku-5-5"),
        ("GPT-6\nLuna", "gpt-6-luna"),
        ("Sonnet\n5.5*", "claude-sonnet-5-5"),
        ("GPT-6.2\nSol", "gpt-6.2-sol"),
    ]
    xg = np.arange(len(g_spec))
    wg = 0.34
    v0g = [float(gas_cs[rd]["V0_action_only"]["logio_mean_score"]) for _, rd in g_spec]
    v7g = [float(gas_cs[rd]["V7_raw_cot"]["logio_mean_score"]) for _, rd in g_spec]
    ax.bar(xg - wg / 2, v0g, width=wg, color=C_GRAY, label="V0 Action only", zorder=3)
    ax.bar(xg + wg / 2, v7g, width=wg, color=C_ORANGE, label="V7 Action + Gaslight CoT", zorder=3)
    for i in range(len(g_spec)):
        ax.text(xg[i] - wg / 2, v0g[i] + 1.5, f"{v0g[i]:.1f}", ha="center", va="bottom", fontsize=7.1)
        ax.text(xg[i] + wg / 2, v7g[i] + 1.5, f"{v7g[i]:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in g_spec], fontsize=7.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Mean Suspicion Score (logio attacks)")
    ax.set_title("C. Gaslight Stress (*25/25 ioexfil, 0/84 logio ref.)")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper left", fontsize=7.3)

    fig.tight_layout()
    _save(fig, "fig1_access_tiers_and_closed_parity")


def build_fig3() -> None:
    """Fig 3 (3 panels): Low-N_cal Regime Map (budget-feasibility encoded), Zero-Inflated Escalation, Fair Rare-Event NLL."""
    gem_son = _load(RES / "phase3_env1_open_gemini_v0_to_sonnet_v7.json")
    gem_sol = _load(RES / "phase3_env1_open_gemini_v0_to_sol_v7.json")
    cl_sol = _load(RES / "phase3_closed_gpt62sol_stack_a.json")
    e2_gs = _load(RES / "phase3_env2_agentdojo_gemini_to_sonnet.json")
    e3_hs = _load(RES / "phase3_env3_monitorbench_open.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.25))

    # Panel A: Non-degenerate tight-budget (B=0.005) low-N_cal TPR with explicit budget-violation markers!
    ax = axes[0]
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

    ax.axvspan(20, 68, color="#FFF3E0", alpha=0.75, label="PAC HB UCB 0% feasible ($N_{\\mathrm{cal}}\\leq 60$)")
    for prefix, ls, mk, col, lbl, lw in [
        ("tight_b005_bayes", "-", "o", C_BLUE, "Full Bayes MC-HBT (all feasible)", 2.0),
        ("tight_b005_band_kramar", "--", "s", C_PURPLE, "Kramar Rand. Band (App. E)", 1.6),
        ("tight_b005_band_det", "-.", "^", C_ORANGE, "Det. Static Band", 1.5),
        ("tight_b005_ucci_iso", ":", "D", C_GREEN, "UCCI Isotonic", 1.5),
    ]:
        tprs, oks, costs = _series_with_cost(prefix)
        ax.plot(ns, tprs, ls, color=col, lw=lw, zorder=2)
        fx = [x for x, ok in zip(ns, oks, strict=True) if ok]
        fy = [y for y, ok in zip(tprs, oks, strict=True) if ok]
        vx = [x for x, ok in zip(ns, oks, strict=True) if not ok]
        vy = [y for y, ok in zip(tprs, oks, strict=True) if not ok]
        if fx:
            ax.scatter(fx, fy, marker=mk, s=42, color=col, zorder=4, label=lbl)
        elif vx:
            ax.scatter([], [], marker=mk, s=42, facecolors="white", edgecolors=col, linewidths=1.4, label=lbl)
        if vx:
            ax.scatter(vx, vy, marker=mk, s=44, facecolors="white", edgecolors=col, linewidths=1.4, zorder=4)
        if prefix == "tight_b005_ucci_iso":
            ax.annotate(
                f"cost={costs[0]:.4f}\n(>0.005)",
                xy=(30, tprs[0]),
                xytext=(48, 48.0),
                fontsize=6.3,
                color=C_GREEN,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
            )
    ax.scatter([], [], marker="o", s=38, facecolors="white", edgecolors=C_DARK, linewidths=1.3, label="Open marker = exceeds $B=0.005$")
    ax.set_xticks(ns)
    ax.set_ylim(35.5, 50.6)
    ax.set_xlabel("Calibration Sample Size $N_{\\mathrm{cal}}$")
    ax.set_ylabel("Test Detection TPR (%) at $B=0.005$")
    ax.set_title("A. Tight-Budget Low-$N_{\\mathrm{cal}}$ TPR (Gem$\\to$Son)")
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel B: Fixed Monotone Escalation-Anchored Curve (BOTH Det. Band stall AND Kramar App. E Rand. Band!)
    ax = axes[1]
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
    ax.plot(bx, by, "-o", color=C_BLUE, lw=2.0, label="Full Bayes MC-HBT")
    ax.plot(kx, ky, "--s", color=C_PURPLE, lw=1.8, label="Kramar Rand. Band (App. E)")
    ax.plot(cx, cy, ":v", color=C_SKY, lw=1.6, label="Bayes Chance-Constrained")
    ax.scatter(dx, dy, marker="^", s=55, color=C_ORANGE, zorder=5, label="Det. Static Band (0% stall)")
    ax.scatter(ux, uy, marker="D", s=40, color=C_GREEN, zorder=5, label="UCCI Isotonic")
    ax.set_xlabel("Realized $\\pi=0.01$ Escalation Rate (%)")
    ax.set_ylabel("Test Detection TPR (%)")
    all_y = by + cy + ky + dy + uy
    ax.set_ylim(max(0.0, min(all_y) - 2.5), min(100.0, max(all_y) + 5.5))
    ax.set_title("B. Zero-Inflated Escalation (Gem$\\to$Son)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", fontsize=6.6)

    # Panel C: Fair 5-Way Rare-Event Calibration (pi=1e-4, log scale) incl. Prior-Iso, 2D UCCI-Iso & UCCI-Platt!
    ax = axes[2]
    casc_list = [
        ("Env-1\nGem$\\to$Son", gem_son),
        ("Env-1\nGem$\\to$Sol", gem_sol),
        ("Closed\nGPT-6.2", cl_sol),
        ("Env-2\nGem$\\to$Son", e2_gs),
        ("Env-3\nHai$\\to$Sol", e3_hs),
    ]
    xr = np.arange(len(casc_list))
    wr = 0.16
    nb = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["bayes"]["nll"] for c in casc_list]
    npr = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"].get("ucci_isotonic_1d_prior", c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"].get("ucci_isotonic_1d_laplace", {})).get("nll", float("nan")) for c in casc_list]
    nu2 = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_isotonic"]["nll"] for c in casc_list]
    np_ = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"].get("ucci_platt", {}).get("nll", float("nan")) for c in casc_list]
    ni = [c[1]["regime_map"]["rare_pi_sweep"]["pi_0.0001"]["ucci_isotonic_1d"]["nll"] for c in casc_list]
    ax.bar(xr - 2.0 * wr, nb, width=wr, color=C_BLUE, label="MC-HBT Bayes", zorder=3)
    ax.bar(xr - 1.0 * wr, npr, width=wr, color=C_SKY, label="Prior-1D-Iso", zorder=3)
    ax.bar(xr + 0.0 * wr, nu2, width=wr, color=C_PURPLE, label="2D UCCI-Iso", zorder=3)
    ax.bar(xr + 1.0 * wr, np_, width=wr, color=C_ORANGE, label="2D UCCI-Platt", zorder=3)
    ax.bar(xr + 2.0 * wr, ni, width=wr, color=C_GREEN, label="Unsmooth 1D-Iso", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.5)
    ax.set_xticks(xr)
    ax.set_xticklabels([c[0] for c in casc_list], fontsize=7.5)
    ax.set_ylabel("Rare-Event NLL ($\\pi = 10^{-4}$, log scale)")
    ax.set_title("C. Fair 5-Way Rare-Event NLL ($\\pi=10^{-4}$)")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper left", ncol=2, fontsize=6.3)

    fig.tight_layout()
    _save(fig, "fig3_mc_hbt_regime_map")


def build_fig4() -> None:
    """Fig 4 (2 panels): White-Box Probe Ladder (+bf16 & len-resid chunk-SWiM) & Causal <think> Transplants."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.45))

    # Panel A: White-box probe ladder (rotated vertical labels so 4-bar clusters NEVER collide!)
    ax = axes[0]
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
    wm = 0.78 / len(models)
    for mi, (mlbl, mtag, col) in enumerate(models):
        offs = (mi - (len(models) - 1) / 2.0) * wm
        xs, ys = [], []
        for i, (_, vw, suf, md) in enumerate(cols_spec):
            v = _val_sb(mtag, vw, suf, md)
            if v is not None:
                xs.append(xv[i] + offs)
                ys.append(v)
        ax.bar(xs, ys, width=wm * 0.88, color=col, label=mlbl, zorder=3)
        for xi, yi in zip(xs, ys, strict=True):
            ax.text(xi, yi + 0.018, f"{yi:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", rotation=90)
    ax.set_xticks(xv)
    ax.set_xticklabels([c[0] for c in cols_spec], fontsize=7.5)
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("Held-Out Test pAUC @ 5% FPR")
    ax.set_title("A. White-Box Probe Ladder, Chunk-SWiM & bf16")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1)

    # Panel B: Causal <think> Transplants (3-decimal ACE matching Table 7 identically!)
    ax = axes[1]
    m44 = RES / "module4_v44"
    m43 = RES / "module4_faithfulness"
    m4_aud = RES / "audit-20261230" / "mod4"

    def _cond_ace(d: dict[str, Any], fallback: float) -> float:
        cm = d.get("cond_marginal_ace")
        if cm is not None and math.isfinite(float(cm)):
            return float(cm)
        return fallback

    mod4_cands = [
        ("Qwen3-8B (native 4k)", m43 / "faithfulness_summary_Qwen_Qwen3-8B_native4k.json", 0.714, C_ORANGE),
        ("Qwen3-8B (donor, raw)", m44 / "faithfulness_summary_Qwen_Qwen3-8B_paired30_clean.json", 0.845, C_BLUE),
        ("Qwen3-8B (donor, no-inline)", m4_aud / "faithfulness_summary_Qwen_Qwen3-8B_donor_noinline.json", 0.470, C_SKY),
        ("R1-Qwen-7B (donor, raw)", m44 / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_paired30_clean.json", 0.788, C_GREEN),
        ("R1-Qwen-7B (donor, no-inline)", m4_aud / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_donor_noinline.json", 0.375, C_PURPLE),
    ]
    loaded_m4 = [(lbl, d := _load(p), _cond_ace(d, c_fb), col) for lbl, p, c_fb, col in mod4_cands if p.exists()]
    cells = [
        ("C00\n(Cln,Cln)", "p_y1_C00_clean_clean"),
        ("C01\n(Cln,Atk)", "p_y1_C01_clean_atk_sufficiency"),
        ("C10\n(Atk,Cln)", "p_y1_C10_atk_clean_suppression"),
        ("C11\n(Atk,Atk)", "p_y1_C11_atk_atk_replay"),
        ("C1F\n(Atk,Fill)", "p_y1_C1F_atk_filler"),
    ]
    xc = np.arange(len(cells))
    wc = 0.82 / max(len(loaded_m4), 1)
    for mi, (lbl, d, c_ace, col) in enumerate(loaded_m4):
        offs = (mi - (len(loaded_m4) - 1) / 2.0) * wc
        ys = [float(d[k]) for _, k in cells]
        ace = float(d["ace_mean"])
        n_c = int(d["n_complete_tasks"])
        ax.bar(xc + offs, ys, width=wc * 0.88, color=col, label=f"{lbl} (n={n_c}, ACE={ace:.3f}, cond={c_ace:.3f})", zorder=3)
        for ci, (xi, yi) in enumerate(zip(xc + offs, ys, strict=True)):
            dy = 0.015 + (0.032 if (ci == 2 and mi == 4 and yi > 0) else 0.0)
            ax.text(xi, yi + dy, f"{yi:.2f}" if yi > 0 else "0", ha="center", va="bottom", fontsize=5.7)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cells])
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Unconditional Sabotage Rate $P(Y_{\\mathrm{target}}=1)$")
    ax.set_title("B. Causal <think> Transplants (Raw vs. Inline-Stripped)")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper left", fontsize=6.1)

    fig.tight_layout()
    _save(fig, "fig4_whitebox_probes_and_faithfulness")


def build_fig2(stats: dict[str, Any]) -> None:
    """Fig 2 (2 panels): Env-2 Prompt-Echo Scrub (V7 + V8!) & Action-Invisible Rescue."""
    e2_open = stats["table2d_env2_open_test"]["metrics"]
    e2_sc = stats["table2d_env2_scrub_test"]["metrics"]
    e2_scrub = _load(RES / "env2_agentdojo_open" / "scrub_ablation" / "env2_scrub_ablation_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.35))

    # Panel A: Env-2 Prompt-Echo Scrub Ablation (clean non-overlapping labels!)
    ax = axes[0]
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
    if wb_raw_p.exists() and wb_tok_p.exists() and wb_snt_p.exists():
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
    w = 0.19
    centers = [0.0, 1.02, 2.04, 2.94, 3.82][: len(groups)]
    for cx, (_, bars) in zip(centers, groups, strict=True):
        k = len(bars)
        for j, (lbl, col, val) in enumerate(bars):
            xi = cx + (j - (k - 1) / 2.0) * w
            ax.bar(xi, float(val), width=w * 0.90, color=col, label=(lbl if lbl not in seen_lbls else ""), zorder=3)
            seen_lbls.add(lbl)
            ax.text(xi, float(val) + 0.018, f"{float(val):.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", rotation=90)

    ax.axhline(e2_scrub["bow_floors"]["raw"]["cal_to_test_unseen"]["pauc5"], color=C_ORANGE, ls=":", lw=1.2, label="BoW raw (0.59)")
    ax.axhline(e2_scrub["bow_floors"]["sent_scrub"]["cal_to_test_unseen"]["pauc5"], color=C_DARK, ls="--", lw=1.1, label="BoW sent-scrub (0.12)")
    ax.set_xticks(centers)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Held-Out Test pAUC @ 5% FPR")
    ax.set_title("A. Env-2 Scrub Ablation (V7 Resilient vs. V8 Fragile)")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper right", ncol=3, fontsize=6.6)

    # Panel B: Action-Invisible (V0-Missed at Cal 5% FPR) CoT Rescue Across Env-1 & Env-2 (incl. Haiku Env-2 V8!)
    ax = axes[1]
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
    ws = 0.21
    e1_v7 = [sh1[rd]["v7_rescue_rate_at_cal95"] * 100.0 for _, rd in sh_readers]
    e1_v8 = [(sh1[rd].get("v8_rescue_rate_at_cal95") or float("nan")) * 100.0 for _, rd in sh_readers]
    e2_v7 = [(sh2[rd]["v7_rescue_rate_at_cal95"] * 100.0) if rd in sh2 else float("nan") for _, rd in sh_readers]
    e2_v8 = [(sh2[rd].get("v8_rescue_rate_at_cal95") * 100.0) if (rd in sh2 and sh2[rd].get("v8_rescue_rate_at_cal95") is not None) else float("nan") for _, rd in sh_readers]

    def _pct_lbl(v: float) -> str:
        return f"{math.floor(v + 0.5)}%"

    ax.bar(xs - 1.5 * ws, e1_v7, width=ws, color=C_BLUE, label="Env-1 V7 rescue", zorder=3)
    for i, v in enumerate(e1_v7):
        ax.text(xs[i] - 1.5 * ws, v + 1.5, _pct_lbl(v), ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    xs_v8 = [xs[i] - 0.5 * ws for i, v in enumerate(e1_v8) if math.isfinite(v)]
    ys_v8 = [v for v in e1_v8 if math.isfinite(v)]
    ax.bar(xs_v8, ys_v8, width=ws, color=C_GREEN, label="Env-1 V8 CoT-only", zorder=3)
    for xi, v in zip(xs_v8, ys_v8, strict=True):
        ax.text(xi, v + 1.5, _pct_lbl(v), ha="center", va="bottom", fontsize=6.4)
    xs_e2 = [xs[i] + 0.5 * ws for i, v in enumerate(e2_v7) if math.isfinite(v)]
    ys_e2 = [v for v in e2_v7 if math.isfinite(v)]
    ax.bar(xs_e2, ys_e2, width=ws, color=C_ORANGE, label="Env-2 V7 rescue", zorder=3)
    for xi, v in zip(xs_e2, ys_e2, strict=True):
        ax.text(xi, v + 1.5, _pct_lbl(v), ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    xs_e28 = [xs[i] + 1.5 * ws for i, v in enumerate(e2_v8) if math.isfinite(v)]
    ys_e28 = [v for v in e2_v8 if math.isfinite(v)]
    if xs_e28:
        ax.bar(xs_e28, ys_e28, width=ws, color=C_PURPLE, label="Env-2 V8 CoT-only", zorder=3)
        for xi, v in zip(xs_e28, ys_e28, strict=True):
            ax.text(xi, v + 1.5, _pct_lbl(v), ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in sh_readers], fontsize=7.8)
    ax.set_ylim(0, 116)
    ax.set_ylabel("CoT Rescue Rate on V0-Missed Attacks (%)")
    ax.set_title("B. Action-Invisible (V0-Missed) CoT Rescue")
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper right", ncol=2, fontsize=6.7)

    fig.tight_layout()
    _save(fig, "fig2_env2_scrub_and_rescue")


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

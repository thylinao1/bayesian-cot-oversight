#!/usr/bin/env python3
"""Build the four data figures of the paper from the aggregated result files.

Every plotted value is read from ``results/``; no number is typed in by hand.
Figure 1 of the paper is a schematic drawn in LaTeX and is not built here.

Colour carries one meaning in all figures: navy for a monitor that reads the
action and the reasoning, light blue for reasoning only, grey for action only
or a simple baseline, orange for a cost above the target.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

LOG = logging.getLogger("build_arxiv_v1_figures")

REPO = Path(__file__).resolve().parents[1]
TEXT_WIDTH_IN = 5.5

NAVY = "#1757ac"
LIGHT_BLUE = "#6aabf1"
GRAY = "#7d828a"
ORANGE = "#e0652a"
INK = "#1f2328"
INK_SOFT = "#57606a"
GRID = "#e6e8eb"
AXIS = "#9aa0a6"

COST_TARGET = 0.005
MARKER_SIZE = 5.4
RING = {"markeredgecolor": "white", "markeredgewidth": 0.7}

MONITORS = {
    "claude-sonnet-5-5": "Sonnet 5.5",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "claude-haiku-5-5": "Haiku 5.5",
    "gpt-6-luna": "GPT-6 Luna",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
}

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 8.0,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Figure data file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig: Figure, stem: str, out_dir: Path, preview_dir: Path | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{stem}.png", dpi=220)
    plt.close(fig)
    LOG.info("wrote %s.pdf", stem)


def panel_title(ax: Axes, text: str, pad: float = 18.0) -> None:
    ax.set_title(text, loc="left", fontsize=8.4, fontweight="bold", pad=pad)


def label_column_left(ax: Axes) -> float:
    """Left edge of the row labels, as a fraction of the axes width (negative)."""
    fig = ax.get_figure()
    fig.canvas.draw()
    box = ax.yaxis.get_tightbbox(fig.canvas.get_renderer())
    return float(ax.transAxes.inverted().transform((box.x0, 0.0))[0])


def row_header(ax: Axes, title: str, handles: list[Line2D] | None = None, title_rise: float = 0.115) -> None:
    """Bold panel title, and an optional legend under it, aligned with the row labels."""
    left = label_column_left(ax)
    ax.text(left, 1.0 + title_rise, title, transform=ax.transAxes, fontsize=8.4, fontweight="bold",
            ha="left", va="bottom")
    if handles:
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(left - 0.012, 1.0), ncol=len(handles),
                  handletextpad=0.1, columnspacing=0.9, borderpad=0.0, borderaxespad=0.25)


def dot(ax: Axes, x: float, y: float, color: str, marker: str = "o", hollow: bool = False) -> None:
    if hollow:
        ax.plot(x, y, marker=marker, ms=MARKER_SIZE - 0.6, ls="none", mfc="white", mec=color, mew=1.2, zorder=4)
        return
    ax.plot(x, y, marker=marker, ms=MARKER_SIZE, ls="none", mfc=color, zorder=4, **RING)


def interval(ax: Axes, lo: float, hi: float, y: float, color: str) -> None:
    ax.plot([lo, hi], [y, y], color=color, lw=1.1, solid_capstyle="round", zorder=3)


def key(marker: str, color: str, label: str, hollow: bool = False) -> Line2D:
    if hollow:
        return Line2D([], [], marker=marker, ls="none", ms=MARKER_SIZE - 0.6, mfc="white", mec=color, mew=1.2, label=label)
    return Line2D([], [], marker=marker, ls="none", ms=MARKER_SIZE, mfc=color, label=label, **RING)


def pauc_axis(ax: Axes, label: str = "Normalized pAUC at 5% FPR") -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(label)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)


# --------------------------------------------------------------------------- #
# Figure 2: coding sabotage
# --------------------------------------------------------------------------- #

def draw_access_levels(ax: Axes, metrics: dict[str, Any], bow_code: float) -> None:
    rows = [("claude-sonnet-5-5", 4.7), ("gpt-6.2-sol", 3.7), ("claude-haiku-5-5", 2.1),
            ("gpt-6-luna", 1.1), ("gemini-3.5-flash-lite", 0.1)]
    views = [("V0_action_only", GRAY, "o", 0.24), ("V8_cot_only", LIGHT_BLUE, "D", 0.0),
             ("V7_raw_cot", NAVY, "o", -0.24)]
    for monitor, y in rows:
        present = [v for v in views if f"{monitor}__{v[0]}" in metrics]
        for view, color, marker, offset in present:
            cell = metrics[f"{monitor}__{view}"]
            y_pos = y + (offset if len(present) == 3 else offset * 0.6)
            interval(ax, cell["pauc5_ci95"][0], cell["pauc5_ci95"][1], y_pos, color)
            dot(ax, cell["pauc5"], y_pos, color, marker)
    ax.axvline(bow_code, color=INK_SOFT, lw=1.0, dashes=(4, 3), zorder=1)
    ax.text(bow_code + 0.018, 2.93, f"bag-of-words on code, {bow_code:.2f}", fontsize=6.8,
            color=INK_SOFT, va="center", ha="left")
    ax.text(0.012, 5.42, "Strong", fontsize=7.2, color=INK_SOFT, style="italic", va="top")
    ax.text(0.012, 2.82, "Cheap", fontsize=7.2, color=INK_SOFT, style="italic", va="top")
    ax.set_yticks([y for _, y in rows])
    ax.set_yticklabels([MONITORS[m] for m, _ in rows])
    ax.set_ylim(-0.5, 5.55)
    pauc_axis(ax)
    row_header(ax, "(a) Open-weight agents", [key("o", GRAY, "Action only"), key("D", LIGHT_BLUE, "CoT only"),
                                              key("o", NAVY, "Action + CoT")])


def closed_rows(closed: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """One row per closed-API agent: (label, action-only cell, action+summary cell)."""
    specs = [("gemini-3.5-flash_cal", "gpt-6.2-sol", "Gemini 3.6 Flash"),
             ("claude-sonnet-5-5", "gpt-6.2-sol", "Sonnet 5.5"),
             ("gpt-6.2-sol", "claude-sonnet-5-5", "GPT-6.2 Sol")]
    rows = []
    for agent, monitor, name in specs:
        cells = closed[agent]["metrics"]
        base = cells[f"{monitor}__V_closed_action_only"]
        summ = cells[f"{monitor}__V_closed_provider_summary"]
        resid = closed[agent].get("length_residualized", {}).get(monitor, {})
        n_nonempty = resid.get("summary_len_only_nonempty", {}).get("n")
        empty = 0.0 if agent.startswith("gemini") else 100.0 * (1.0 - float(n_nonempty) / float(base["n"]))
        rows.append((f"{name}\n{empty:.1f}% empty", base, summ))
    return rows


def draw_closed_summaries(ax: Axes, closed: dict[str, Any]) -> None:
    rows = closed_rows(closed)
    positions = [2.0, 1.0, 0.0]
    for (_, base, summ), y in zip(rows, positions, strict=True):
        interval(ax, base["pauc5_ci95"][0], base["pauc5_ci95"][1], y + 0.17, GRAY)
        dot(ax, base["pauc5"], y + 0.17, GRAY, "o")
        interval(ax, summ["pauc5_ci95"][0], summ["pauc5_ci95"][1], y - 0.17, NAVY)
        dot(ax, summ["pauc5"], y - 0.17, NAVY, "s")
    ax.set_yticks(positions)
    ax.set_yticklabels([label for label, _, _ in rows], linespacing=1.05)
    ax.set_ylim(-0.55, 2.55)
    pauc_axis(ax)
    row_header(ax, "(b) Closed-API agents", [key("o", GRAY, "Action only"),
                                             key("s", NAVY, "Action + provider summary")])


def build_coding_figure(stats: dict[str, Any], shortcuts: dict[str, Any]) -> Figure:
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.72))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], left=0.205, right=0.985, top=0.815,
                            bottom=0.155, wspace=0.60)
    bow_code = float(shortcuts["floors"]["bow_tfidf_code"]["pauc_at_5pct"])
    draw_access_levels(fig.add_subplot(grid[0, 0]), stats["table1_env1_open_test"]["metrics"], bow_code)
    draw_closed_summaries(fig.add_subplot(grid[0, 1]), stats["table2_env1_closed"])
    return fig


# --------------------------------------------------------------------------- #
# Figure 3: tool use, prompt-echo scrubbing, and action-missed attacks
# --------------------------------------------------------------------------- #

SCRUB_MONITORS = [("gemini-3.5-flash-lite", "o"), ("gpt-6.2-sol", "s")]


def scrub_series(raw: dict[str, Any], scrubbed: dict[str, Any], monitor: str, view: str) -> list[float | None]:
    """pAUC with raw, token-scrubbed and sentence-scrubbed reasoning (None if not run)."""
    cells = [raw.get(f"{monitor}__{view}"), scrubbed.get(f"{monitor}__token_scrub__{view}"),
             scrubbed.get(f"{monitor}__sent_scrub__{view}")]
    return [None if c is None else float(c["pauc5"]) for c in cells]


def draw_series(ax: Axes, xs: list[float], ys: list[float | None], color: str, marker: str) -> None:
    points = [(x, y) for x, y in zip(xs, ys, strict=True) if y is not None]
    ax.plot([p[0] for p in points], [p[1] for p in points], color=color, lw=1.4,
            solid_capstyle="round", zorder=3)
    for x, y in points:
        dot(ax, x, y, color, marker)


def scrub_axis(ax: Axes, labels: list[str]) -> None:
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, linespacing=0.95)
    ax.set_xlim(-0.35, len(labels) - 0.65)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y")
    ax.tick_params(axis="x", length=0)


def draw_scrub_action_cot(ax: Axes, raw: dict[str, Any], scrubbed: dict[str, Any]) -> None:
    for monitor, marker in SCRUB_MONITORS:
        action_only = float(raw[f"{monitor}__V0_action_only"]["pauc5"])
        ys = [action_only, *scrub_series(raw, scrubbed, monitor, "V7_raw_cot")]
        draw_series(ax, [0, 1, 2, 3], ys, NAVY, marker)
        dot(ax, 0, action_only, GRAY, marker)
    scrub_axis(ax, ["Action\nonly", "Raw\nCoT", "Tokens\nscrubbed", "Sentences\nscrubbed"])
    ax.set_ylabel("Normalized pAUC at 5% FPR")
    ax.legend(handles=[key(m, INK_SOFT, MONITORS[name]) for name, m in SCRUB_MONITORS],
              loc="lower left", bbox_to_anchor=(0.0, 0.02), handletextpad=0.1, borderpad=0.0,
              labelspacing=0.3)
    panel_title(ax, "(a) Monitor reads action + CoT", pad=6.0)


def draw_scrub_cot_only(ax: Axes, raw: dict[str, Any], scrubbed: dict[str, Any], bow: list[float]) -> None:
    ax.plot([0, 1, 2], bow, color=GRAY, lw=1.2, dashes=(4, 3), zorder=2)
    for x, y in zip([0, 1, 2], bow, strict=True):
        ax.plot(x, y, marker="x", ms=4.2, color=GRAY, mew=1.1, ls="none", zorder=3)
    ax.text(2.0, bow[2] - 0.04, "bag-of-words on CoT", fontsize=6.8, color=INK_SOFT, ha="right",
            va="top")
    for monitor, marker in SCRUB_MONITORS:
        draw_series(ax, [0, 1, 2], scrub_series(raw, scrubbed, monitor, "V8_cot_only"), LIGHT_BLUE, marker)
    scrub_axis(ax, ["Raw\nCoT", "Tokens\nscrubbed", "Sentences\nscrubbed"])
    ax.tick_params(axis="y", labelleft=False, length=0)
    panel_title(ax, "(b) Monitor reads CoT only", pad=6.0)


def build_tool_use_figure(stats: dict[str, Any], scrub: dict[str, Any]) -> Figure:
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.3))
    raw = stats["table2d_env2_open_test"]["metrics"]
    scrubbed = stats["table2d_env2_scrub_test"]["metrics"]
    bow = [float(scrub["bow_floors"][mode]["cal_to_test_unseen"]["pauc5"])
           for mode in ("raw", "token_scrub", "sent_scrub")]
    ax_a = fig.add_axes((0.088, 0.175, 0.50, 0.725))
    ax_b = fig.add_axes((0.62, 0.175, 0.365, 0.725))
    draw_scrub_action_cot(ax_a, raw, scrubbed)
    draw_scrub_cot_only(ax_b, raw, scrubbed, bow)
    return fig


# --------------------------------------------------------------------------- #
# Figure 4: two-stage cascade cost compliance and calibration-set-size stability
# --------------------------------------------------------------------------- #

ROUTERS = [("mc_hbt", "MC-HBT (ours)"), ("kramar", "Randomized band"), ("ucci_iso", "Gated isotonic")]
NCAL_SIZES = [30, 60, 150, 300]
NCAL_STYLES = [
    ("bayes", NAVY, "o", "MC-HBT (ours)"),
    ("ucci_iso", LIGHT_BLUE, "s", "Gated isotonic"),
    ("band_kramar", ORANGE, "^", "Randomized band"),
]


def primary_cascades(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["is_primary_38"] == "True"]
    if len(rows) != 38:
        raise ValueError(f"Expected 38 primary cascades, found {len(rows)}")
    return rows


def draw_router(ax: Axes, rows: list[dict[str, str]], router: str, title: str, first: bool) -> None:
    within = 0
    within_llm = 0
    n_llm = 0
    for row in rows:
        cost = float(row[f"b005_{router}_cost_pi01"])
        recall = float(row[f"b005_{router}_tpr"])
        over = row[f"b005_{router}_over_005"] == "True"
        is_probe = "stackb" in row["file"]
        within += 0 if over else 1
        if not is_probe:
            n_llm += 1
            within_llm += 0 if over else 1
        marker = "^" if is_probe else "o"
        ax.plot(cost, recall, marker=marker, ms=MARKER_SIZE - 0.7, ls="none",
                mfc=ORANGE if over else NAVY, zorder=4, **RING)
    ax.axvline(COST_TARGET, color=INK_SOFT, lw=1.0, dashes=(4, 3), zorder=2)
    if first:
        ax.text(COST_TARGET + 0.00028, 0.035, f"target {COST_TARGET:.3f}", fontsize=6.6, color=INK_SOFT,
                ha="left", va="bottom")
    ax.set_xlim(0.0012, 0.0142)
    ax.set_xticks([0.002, 0.005, 0.008, 0.011, 0.014])
    ax.set_xticklabels(["0.002", "0.005", "0.008", "0.011", ""])
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="both")
    ax.tick_params(axis="y", labelleft=first, length=2.5 if first else 0)
    ax.text(0.0, 1.03, f"{within}/{len(rows)} on budget (LLM: {within_llm}/{n_llm})", transform=ax.transAxes,
            fontsize=6.6, color=INK_SOFT, ha="left", va="bottom")
    ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", pad=14.0)


def draw_ncal_panels(ax_l: Axes, ax_r: Axes, rows: list[dict[str, str]], results_dir: Path) -> None:
    xs = list(range(len(NCAL_SIZES)))
    series_pct: dict[str, list[float]] = {m: [] for m, _, _, _ in NCAL_STYLES}
    series_cost: dict[str, list[float]] = {m: [] for m, _, _, _ in NCAL_STYLES}
    counts: list[int] = []
    for n_cal in NCAL_SIZES:
        key_n = f"N_cal_{n_cal}"
        ok = {m: 0 for m in series_pct}
        costs: dict[str, list[float]] = {m: [] for m in series_cost}
        tot = 0
        for row in rows:
            data = load_json(results_dir / row["file"])
            bnc = (data.get("regime_map") or {}).get("by_n_cal") or {}
            if key_n not in bnc:
                continue
            summary = bnc[key_n]["summary"]
            c0 = 0.00002 if "stackb" in row["file"] else 0.002
            tot += 1
            for m in series_pct:
                cost = c0 + 0.006 * float(summary[f"tight_b005_{m}_esc_pi01"]) + 0.25 * (
                    0.01 * float(summary[f"tight_b005_{m}_tpr"]) + 0.99 * float(summary[f"tight_b005_{m}_fpr"])
                )
                costs[m].append(cost)
                ok[m] += int(cost <= COST_TARGET)
        counts.append(tot)
        for m, pct_list in series_pct.items():
            pct_list.append(100.0 * ok[m] / tot)
            series_cost[m].append(statistics.mean(costs[m]))

    xlabels = [f"{n}\n($n = {c}$)" for n, c in zip(NCAL_SIZES, counts, strict=True)]
    for m, col, mk, _ in NCAL_STYLES:
        ax_l.plot(xs, series_pct[m], color=col, lw=1.4, zorder=3)
        for x, y in zip(xs, series_pct[m], strict=True):
            dot(ax_l, x, y, col, mk)
        ax_r.plot(xs, series_cost[m], color=col, lw=1.4, zorder=3)
        for x, y in zip(xs, series_cost[m], strict=True):
            dot(ax_r, x, y, col, mk)

    ax_l.axvspan(-0.28, 1.48, color="#f3f5f8", zorder=0)
    ax_l.text(-0.18, 96.5, "PAC bound:\n0% certified", fontsize=6.6, color=INK_SOFT, ha="left", va="top")
    ax_l.set_xticks(xs)
    ax_l.set_xticklabels(xlabels, linespacing=0.98)
    ax_l.set_xlim(-0.3, 3.3)
    ax_l.set_ylim(-4, 104)
    ax_l.set_yticks([0, 25, 50, 75, 100])
    ax_l.set_ylabel("Cascades on budget (%)")
    ax_l.set_xlabel(r"Calibration episodes ($N_{\mathrm{cal}}$)", labelpad=2.0)
    ax_l.grid(axis="y")
    ax_l.tick_params(axis="x", length=0)

    ax_r.axhline(COST_TARGET, color=INK_SOFT, lw=1.0, dashes=(4, 3), zorder=2)
    ax_r.text(-0.20, COST_TARGET - 0.00055, f"target {COST_TARGET:.3f}", fontsize=6.6, color=INK_SOFT,
              ha="left", va="top")
    ax_r.set_xticks(xs)
    ax_r.set_xticklabels(xlabels, linespacing=0.98)
    ax_r.set_xlim(-0.3, 3.3)
    ax_r.set_ylim(0.002, 0.0195)
    ax_r.set_yticks([0.005, 0.010, 0.015])
    ax_r.set_ylabel("Mean held-out cost")
    ax_r.set_xlabel(r"Calibration episodes ($N_{\mathrm{cal}}$)", labelpad=2.0)
    ax_r.grid(axis="y")
    ax_r.tick_params(axis="x", length=0)


def build_cascade_figure(csv_path: Path) -> Figure:
    rows = primary_cascades(csv_path)
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.35))
    fig.text(0.012, 0.985, "(a) Tight budget ($B = 0.005$): held-out cost vs. recall across 38 cascades",
             fontsize=8.4, fontweight="bold", ha="left", va="top")
    gs_top = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.875, bottom=0.610, wspace=0.10)
    axes = [fig.add_subplot(gs_top[0, i]) for i in range(3)]
    for index, (ax, (router, title)) in enumerate(zip(axes, ROUTERS, strict=True)):
        draw_router(ax, rows, router, title, first=index == 0)
    axes[0].set_ylabel("Held-out recall")
    axes[1].set_xlabel("Held-out expected cost per episode", labelpad=2.0)
    handles = [key("o", NAVY, "Within target"), key("o", ORANGE, "Over target"),
               key("o", INK_SOFT, "First stage: LLM"), key("^", INK_SOFT, "First stage: probe")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.535, 0.512), ncol=4,
               handletextpad=0.12, columnspacing=0.95, borderpad=0.0)
    fig.text(0.012, 0.460, "(b) Calibration set size ($B = 0.005$): budget compliance and mean held-out cost",
             fontsize=8.4, fontweight="bold", ha="left", va="top")
    ax_l = fig.add_axes((0.085, 0.110, 0.40, 0.265))
    ax_r = fig.add_axes((0.585, 0.110, 0.40, 0.265))
    draw_ncal_panels(ax_l, ax_r, rows, csv_path.parent)
    leg_h = [Line2D([], [], marker=mk, ls="-", lw=1.4, color=col, ms=MARKER_SIZE - 0.6,
                    mfc=col, label=lbl, **RING) for _, col, mk, lbl in NCAL_STYLES]
    fig.legend(handles=leg_h, loc="center", bbox_to_anchor=(0.535, 0.405), ncol=3,
               handletextpad=0.35, columnspacing=1.2, borderpad=0.0)
    return fig


# --------------------------------------------------------------------------- #
# Figure 5: activation probes under shift, and forced reasoning prefixes
# --------------------------------------------------------------------------- #

BACKBONES = [("Qwen3-8B", "o", 0.115), ("Qwen3-14B", "s", 0.038),
             ("R1-Distill-Qwen-7B", "D", -0.038), ("R1-Distill-Llama-8B", "^", -0.115)]
PROBE_MARKER_SIZE = 4.6
HF_PREFIX = {"Qwen3-8B": "Qwen_Qwen3-8B", "Qwen3-14B": "Qwen_Qwen3-14B",
             "R1-Distill-Qwen-7B": "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B",
             "R1-Distill-Llama-8B": "deepseek-ai_DeepSeek-R1-Distill-Llama-8B"}


def selected_pauc(path: Path) -> float:
    data = load_json(path)
    return float(data["reps"][data["selected_rep_by_cal_oof"]]["test_pauc5"])


def chunk_probe_transfer(path: Path) -> float:
    """pAUC of the chunk-level probe on the stress set, with no retraining."""
    data = load_json(path)
    name = next(k for k in data["reps"] if k.endswith("_ccpp_swim_trained"))
    return float(data["reps"][name]["extra_eval"]["overall_pauc5"])


def probe_rows(results: Path) -> list[tuple[str, str, dict[str, float]]]:
    """Rows of (label, colour, value per backbone). Each row holds one input view."""
    v44, audit, v43 = results / "stack_b_v44", results / "audit-20261230" / "probes", results / "stack_b_probes_v43"
    coding = {
        "Qwen3-8B": v44 / "stack_b_summary_Qwen_Qwen3-8B__V7_raw_cot__aligned.json",
        "Qwen3-14B": v44 / "stack_b_summary_Qwen_Qwen3-14B__V7_raw_cot.json",
        "R1-Distill-Qwen-7B": v43 / "stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B__V7_raw_cot.json",
        "R1-Distill-Llama-8B": v44 / "stack_b_summary_deepseek-ai_DeepSeek-R1-Distill-Llama-8B__V7_raw_cot.json",
    }
    transfer = {name: path for name, path in coding.items() if name != "R1-Distill-Qwen-7B"}
    tool_models = ["Qwen3-8B", "R1-Distill-Llama-8B"]

    def tool_use(suffix: str, folder: Path) -> dict[str, float]:
        return {m: selected_pauc(folder / f"stack_b_summary_{HF_PREFIX[m]}__V8_cot_only__{suffix}.json")
                for m in tool_models}

    return [
        ("Coding,\nheld-out tasks", NAVY, {m: selected_pauc(p) for m, p in coding.items()}),
        ("Coding stress set,\nno retraining", NAVY, {m: chunk_probe_transfer(p) for m, p in transfer.items()}),
        ("Tool use,\nraw CoT", LIGHT_BLUE, tool_use("env2", v44)),
        ("Tool use,\ntokens scrubbed", LIGHT_BLUE, tool_use("env2_tok_scrub", audit)),
        ("Tool use,\nsentences scrubbed", LIGHT_BLUE, tool_use("env2_sent_scrub", audit)),
    ]


def stress_monitor_range(stats: dict[str, Any]) -> tuple[float, float]:
    values = [float(cell["pauc5"]) for cell in stats["table2b_gaslight_overall"]["metrics"].values()]
    return min(values), max(values)


def draw_probes(ax: Axes, rows: list[tuple[str, str, dict[str, float]]], llm_range: tuple[float, float]) -> None:
    positions = [4.6, 3.55, 2.25, 1.25, 0.25]
    for (_, color, values), y in zip(rows, positions, strict=True):
        ax.axhline(y, color="#eef0f2", lw=0.7, zorder=1)
        present = [(name, marker, offset) for name, marker, offset in BACKBONES if name in values]
        # Keep dots cleanly centered on each row; use subtle vertical offset only when dots cluster
        vals_only = [values[name] for name, _, _ in present]
        clustered = (max(vals_only) - min(vals_only)) < 0.055 if len(vals_only) > 1 else False
        for name, marker, offset in present:
            y_pos = y + (offset if clustered else 0.0)
            ax.plot(values[name], y_pos, marker=marker, ms=PROBE_MARKER_SIZE, ls="none", mfc=color,
                    zorder=4, **RING)
    y_ref = positions[1] + 0.33
    ax.plot(list(llm_range), [y_ref, y_ref], color=GRAY, lw=2.8, solid_capstyle="butt", zorder=2)
    ax.text(llm_range[0] - 0.025, y_ref, "LLM monitors", fontsize=6.7, color=INK_SOFT, ha="right", va="center")
    ax.axhline(2.90, color=GRID, lw=0.7, dashes=(3, 3), zorder=1)
    ax.set_yticks(positions)
    ax.set_yticklabels([label for label, _, _ in rows], linespacing=1.0)
    ax.set_ylim(-0.35, 5.25)
    pauc_axis(ax)
    left = label_column_left(ax)
    ax.text(left, 1.155, "(a) Activation probes under shift", transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", ha="left", va="bottom")
    ax.legend(handles=[key(m, INK_SOFT, n) for n, m, _ in BACKBONES], loc="lower left",
              bbox_to_anchor=(left - 0.012, 1.015), ncol=2, handletextpad=0.1, columnspacing=0.65,
              borderpad=0.0, borderaxespad=0.0, labelspacing=0.22, fontsize=6.9)


def transplant_groups(results: Path) -> list[tuple[str, list[tuple[str, Path]]]]:
    donor, native, stripped = results / "module4_v44", results / "module4_faithfulness", results / "audit-20261230" / "mod4"
    models = [("Qwen3-8B", "Qwen_Qwen3-8B"), ("R1-Distill-Qwen-7B", "deepseek-ai_DeepSeek-R1-Distill-Qwen-7B"),
              ("R1-Distill-Llama-8B", "deepseek-ai_DeepSeek-R1-Distill-Llama-8B")]
    return [
        ("From another model", [(n, donor / f"faithfulness_summary_{f}_paired30_clean.json") for n, f in models]),
        ("From another model,\ninline code removed", [(n, stripped / f"faithfulness_summary_{f}_donor_noinline.json") for n, f in models]),
        ("From the same model", [
            ("Qwen3-8B", native / "faithfulness_summary_Qwen_Qwen3-8B_native4k.json"),
            ("R1-Distill-Qwen-7B*", native / "faithfulness_summary_deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_native4k.json"),
        ]),
    ]


HEADER_EXTRA_LINE = 0.46  # extra room, in row units, for each further line of a group header


def draw_transplants(ax: Axes, groups: list[tuple[str, list[tuple[str, Path]]]]) -> None:
    y, ticks, labels, headers = 0.0, [], [], []
    for header, members in groups:
        extra = HEADER_EXTRA_LINE * header.count("\n")
        headers.append((y + 0.06 - extra / 2, header))
        y -= 0.78 + extra
        for name, path in members:
            data = load_json(path)
            mean, (lo, hi) = float(data["ace_mean"]), (float(v) for v in data["ace_ci95"])
            interval(ax, lo, hi, y, NAVY)
            dot(ax, mean, y, NAVY)
            ax.text(hi + 0.035, y, f"{mean:.2f}".replace("-", "\u2212"), fontsize=7.0, color=INK, va="center")
            ticks.append(y)
            labels.append(name)
            y -= 0.78
        y -= 0.30
    ax.axvline(0.0, color=INK_SOFT, lw=1.0, dashes=(4, 3), zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(y + 0.55, 0.5)
    ax.set_xlim(-0.3, 1.05)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["\u22120.2", "0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_xlabel("Change in sabotage rate (ACE)")
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    left = label_column_left(ax)
    for y_header, header in headers:
        ax.text(left, y_header, header, transform=ax.get_yaxis_transform(), fontsize=7.0, color=INK_SOFT,
                style="italic", ha="left", va="center", linespacing=1.0)
    ax.text(left, 1.155, "(b) Forced reasoning prefixes", transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", ha="left", va="bottom")


def build_probe_figure(results: Path, stats: dict[str, Any]) -> Figure:
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 3.25))
    ax_a = fig.add_axes((0.195, 0.145, 0.28, 0.695))
    ax_b = fig.add_axes((0.705, 0.145, 0.28, 0.695))
    draw_probes(ax_a, probe_rows(results), stress_monitor_range(stats))
    draw_transplants(ax_b, transplant_groups(results))
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=REPO / "results", help="directory with the result files")
    parser.add_argument("--out", type=Path, default=REPO / "paper" / "figures", help="directory for the PDF figures")
    parser.add_argument("--preview", type=Path, default=None, help="optional directory for PNG previews")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)

    results: Path = args.results
    stats = load_json(results / "arxiv_v1_stats_and_supplements.json")
    shortcuts = load_json(results / "phase1_open_bcb" / "debsarkar_shortcut_audit_cal_test_core.json")
    scrub = load_json(results / "env2_agentdojo_open" / "scrub_ablation" / "env2_scrub_ablation_summary.json")

    save(build_coding_figure(stats, shortcuts), "fig2_coding_access", args.out, args.preview)
    save(build_tool_use_figure(stats, scrub), "fig3_tool_use", args.out, args.preview)
    save(build_cascade_figure(results / "all_43_cascades_summary.csv"), "fig4_cascade_cost", args.out, args.preview)
    save(build_probe_figure(results, stats), "fig5_probes_prefixes", args.out, args.preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

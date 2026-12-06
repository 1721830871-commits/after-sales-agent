"""Render project results as standalone PNG and SVG, without external data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, PercentFormatter


METHODS = {
    "model_contract": ("原状态约束", "#475569", "D", (0, (1, 2))),
    "always_ask": ("询问优先", "#B84724", "^", (0, (3, 2))),
    "lookup_first": ("查单优先", "#315F9C", "s", (0, (7, 2))),
    "voi": ("VoI 信息价值", "#08766B", "o", "-"),
}
INK = "#102235"
MUTED = "#4D6171"
GRID = "#DCE6EC"


def figure_font() -> str:
    """Select a local font containing the chart's Chinese labels."""
    for family in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    mac_font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    if mac_font.exists():
        font_manager.fontManager.addfont(mac_font)
        return font_manager.FontProperties(fname=mac_font).get_name()
    raise RuntimeError("Render the chart on a system with a CJK font such as Noto Sans CJK SC.")


def measured_data(path: Path) -> tuple[dict, list]:
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = report["summary"]
    present = [key for key in METHODS if key in summary]
    if not present or "voi" not in present:
        raise ValueError("summary must contain the VoI result")
    for key in present:
        row = summary[key]
        if type(row["n"]) is not int or type(row["strict"]) is not int:
            raise ValueError(f"{key}: n and strict must be integer counts")
        if row["n"] < 1 or not 0 <= row["strict"] <= row["n"]:
            raise ValueError(f"{key}: invalid strict success numerator/denominator")
    sweep = sorted(report["sweep"], key=lambda row: row["ask_cost"])
    costs = [row["ask_cost"] for row in sweep]
    if not costs or any(not math.isfinite(cost) or cost < 0 for cost in costs):
        raise ValueError("sweep requires finite, non-negative ask costs")
    if len(set(costs)) != len(costs):
        raise ValueError("each ask cost may occur once")
    for point in sweep:
        if "voi" not in point["modes"]:
            raise ValueError(f"VoI sweep point missing at ask cost {point['ask_cost']}")
        for key, metrics in point["modes"].items():
            if key in METHODS and not math.isfinite(metrics["mean_utility"]):
                raise ValueError(f"{key}: invalid mean utility at ask cost {point['ask_cost']}")
    return summary, sweep


def style_axes(axis) -> None:
    axis.tick_params(axis="both", which="major", length=0, color=MUTED, labelcolor=MUTED, pad=8)
    for spine in ("top", "right", "left"):
        axis.spines[spine].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_axisbelow(True)


def plot_strict(axis, summary: dict) -> None:
    methods = [key for key in METHODS if key in summary]
    labels = [METHODS[key][0] for key in methods]
    ratios = [summary[key]["strict"] / summary[key]["n"] for key in methods]
    axis.barh(labels, ratios, height=0.57, color=[METHODS[key][1] for key in methods])
    for y, (key, value) in enumerate(zip(methods, ratios)):
        row = summary[key]
        axis.text(value + 0.026, y, f"{row['strict']}/{row['n']}", va="center", color=INK, fontsize=12)
    axis.set_xlim(0, 1.17)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.set_xlabel("严格成功率", labelpad=11, color=MUTED)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.invert_yaxis()
    style_axes(axis)


def plot_utility(axis, sweep: list) -> None:
    for key, (label, color, marker, dash) in METHODS.items():
        observed = [row for row in sweep if key in row["modes"]]
        if not observed:
            continue
        axis.plot(
            [row["ask_cost"] for row in observed],
            [row["modes"][key]["mean_utility"] for row in observed],
            label=label,
            color=color,
            linestyle=dash,
            marker=marker,
            markeredgewidth=1.2,
            markerfacecolor="#FFFFFF",
            markersize=6,
            linewidth=2.1 if key == "voi" else 1.5,
        )
    axis.set_xlabel("每次询问的成本（效用分）", labelpad=11, color=MUTED)
    axis.set_ylabel("平均净效用", labelpad=9, color=MUTED)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.legend(loc="upper left", bbox_to_anchor=(0, -0.22), fontsize=10, frameon=False, ncol=2)
    style_axes(axis)


def render(source: Path) -> tuple[Path, Path]:
    summary, sweep = measured_data(source)
    plt.rcParams.update({
        "font.family": figure_font(),
        "font.size": 11,
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
    })
    figure, (strict, utility) = plt.subplots(1, 2, figsize=(12.8, 6.5), width_ratios=(1, 1.23))
    figure.subplots_adjust(left=0.15, right=0.96, bottom=0.32, top=0.73, wspace=0.45)
    figure.text(0.065, 0.922, "VoI-AfterSales 策略对照", color=INK, fontsize=24, weight="bold")
    figure.text(0.065, 0.855, "从完整对话的成功率与不同询问成本下的净效用观察策略表现", color=MUTED, fontsize=12)
    cost = json.loads(source.read_text())["settings"]["ask_cost"]
    strict.set_title(f"A  严格成功（询问成本 {cost:g}）", loc="left", color=INK, fontsize=15, pad=15)
    utility.set_title("B  询问成本变化下的平均净效用", loc="left", color=INK, fontsize=15, pad=15)
    plot_strict(strict, summary)
    plot_utility(utility, sweep)
    figure.add_artist(plt.Line2D([0.065, 0.95], [0.10, 0.10], color=GRID, linewidth=1, transform=figure.transFigure))
    figure.text(0.065, 0.06, "数据来自本项目仿真。成本与效用的对照设计参考 Dong 等，ACL 2026，图 2。", color=MUTED, fontsize=10)
    png = source.with_name("voi_results.png")
    svg = source.with_name("voi_results.svg")
    figure.savefig(png, dpi=190, metadata={"Title": "VoI-AfterSales 策略对照"})
    figure.savefig(svg, metadata={
        "Title": "VoI-AfterSales 策略对照",
        "Description": "项目实测数据。实验呈现设计参考 https://aclanthology.org/2026.acl-long.1987/。",
    })
    plt.close(figure)
    return png, svg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="measured comparison.json")
    args = parser.parse_args()
    for path in render(args.comparison):
        print(path)


if __name__ == "__main__":
    main()

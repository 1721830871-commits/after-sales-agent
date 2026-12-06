"""Plot the architecture's own cost sensitivity from archived local measurements."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from render_results import figure_font, plt

RESULTS = HERE/"results"

def main():
    data = json.loads((RESULTS/"comparison.json").read_text())
    rows = data["sweep"]
    methods = [("paper", "论文驱动架构", "#00796b", "o", "-"),
               ("fixed_read", "固定查库优先", "#31578a", "s", "--"),
               ("prototype", "旧 VoI 原型", "#a95021", "^", ":")]
    plt.rcParams.update({"font.family": figure_font(), "font.size": 11,
                         "axes.unicode_minus": False, "svg.fonttype": "path"})
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 5.7))
    figure.subplots_adjust(left=.085, right=.95, bottom=.25, top=.76, wspace=.35)
    for key, label, color, marker, style in methods:
        costs = [r["ask_cost"] for r in rows]
        scores = [r["modes"][key] for r in rows]
        for axis, values in zip(axes, [[r["mean_utility"] for r in scores], [r["strict"] for r in scores]], strict=True):
            axis.plot(costs, values, marker=marker, color=color, linestyle=style,
                      markerfacecolor="white", markeredgewidth=1.2, linewidth=2,
                      markersize={"paper": 8, "fixed_read": 6, "prototype": 4}[key], label=label)
    axes[0].set_title("平均净效用")
    axes[1].set_title("严格成功数 / 12 条")
    axes[1].set_yticks([8, 9, 10, 11, 12])
    for axis in axes:
        axis.set_xlabel("每次询问的成本（效用分）")
        axis.set_xticks([.02, .12, .30, .55, .90], ["0.02", "0.12", "0.30", "0.55", "0.90"])
        axis.grid(axis="y", color="#e8ebef")
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.text(.085, .92, "VoI-Desk 在新售后案例中的成本对照", size=23, color="#122a3a", weight="bold")
    figure.text(.085, .846, "同一批 12 条完整合成对话，三个策略分别重新执行", size=12, color="#556979")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .094), frameon=False, ncols=3)
    figure.text(.085, .05, "图中为项目实测。成本与效用的呈现参考 Dong 等，ACL 2026，图 2。", size=10, color="#556979")
    for suffix in ("png", "svg"):
        figure.savefig(RESULTS/f"voi_desk_comparison.{suffix}", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()

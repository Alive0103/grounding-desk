"""Draw both views of the bundled benchmark with the optional matplotlib dependency."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "src/grounding_desk/reports/benchmark.json").read_text())
out = ROOT / "docs/reports"
ink, muted = "#142c40", "#53687c"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelcolor": muted,
    "xtick.color": muted, "ytick.color": muted, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#dce3e9", "svg.fonttype": "none", "svg.hashsalt": "grounding-desk",
})
fig, (chart, rounds) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1, 1.7]})
fig.subplots_adjust(left=.065, right=.976, top=.695, bottom=.234, wspace=.23)
fig.text(.065, .89, "Grounding Desk    /    Reliability on scripted dialogues", size=18, weight="bold")
fig.text(.065, .815, "105 scenarios    ·    8 replays per scenario and agent    ·    Seed 42", color=muted, size=11)
for ax, title in [(chart, "All k trials passed"), (rounds, "One-trial pass rate by round")]:
    ax.set_title(title, loc="left", pad=14)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6edf1")
    ax.set(ylim=(0, 115), yticks=[0, 25, 50, 75, 100], yticklabels=[f"{v}%" for v in range(0, 101, 25)])
for key, label, color, pos in [("grounded", "Grounding Desk · rules", "#008472", -.19),
                                ("baseline", "Naive ReAct · simulated", "#6987ac", .19)]:
    report = data[key]
    values = [100 * v for v in report["pass_power_k"].values()]
    chart.plot([1, 4, 8], values, "o-", color=color, lw=2.4, ms=6, label=label)
    for x, y in zip([1, 4, 8], values):
        chart.text(x, y + (5 if pos < 0 or x != 1 else -11), f"{y:.1f}", ha="center", color=color)
    bars = rounds.bar([i + pos for i in range(5)],
                      [100 * r["pass_power_k"]["1"] for r in report["per_round"].values()], .35, color=color)
    rounds.bar_label(bars, fmt="%.1f", padding=3, color=color, fontsize=9)
chart.set(xlim=(.4, 8.6), xticks=[1, 4, 8], xticklabels=["k = 1", "k = 4", "k = 8"])
rounds.set_xticks(range(5), ["Access", "Context", "Interruptions", "Repair", "Handoff"])
fig.legend(loc="upper right", bbox_to_anchor=(.985, .874), ncol=2, frameon=False, handlelength=1.7)
fig.text(.065, .065, "The rule-based agent repeats the same outcomes. In 38 scenarios the script ended before an expected write.", color=muted)
for ext in ["svg", "png"]:
    fig.savefig(out / f"benchmark.{ext}", dpi=130, metadata={"Date": None} if ext == "svg" else {})
svg = out / "benchmark.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")

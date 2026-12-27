"""Compare command accuracy with strict business outcomes on the matched cohort."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

run = Path(sys.argv[1])
out = Path(__file__).resolve().parents[1] / "docs/reports"
models = ("base", "v1", "v2")


def scores(name):
    data = json.loads((run / name / "summary.json").read_text())
    if "paired" in data:
        return data["paired_cases"], [data["paired"][m]["strict_pass"] for m in ("base", "previous", "lora")]
    n = data["base"]["n"]
    return n, [round(n * data[m]["ast_exact"]) for m in models]


measures = [
    ("Original prompts", "comparison/original"), ("Multi-turn prompts", "comparison/multi-turn"),
    ("Adversarial cases", "model-edd"), ("Transaction scripts", "journeys"),
]
ink, grey = "#152d42", "#506478"
palette = ["#8193a7", "#325caa", "#057b66"]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "xtick.color": grey,
                     "ytick.color": grey, "svg.fonttype": "none", "svg.hashsalt": "grounding-du"})
fig, axes = plt.subplots(1, 4, figsize=(14, 4.65))
fig.subplots_adjust(left=.05, right=.986, wspace=.25, top=.67, bottom=.22)
fig.text(.05, .88, "Grounding Desk    /    Commands and completed cases", size=19, weight="bold")
for x, label in [(.05, "Exact command and slot match"), (.527, "Strict business pass")]:
    fig.text(x, .775, label, fontsize=12, color=grey, weight="semibold")
for i, (ax, (title, key)) in enumerate(zip(axes, measures)):
    total, counts = scores(key)
    values = [n * 100 / total for n in counts]
    bars = ax.bar(range(3), values, width=.66, color=palette)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+3, f"{count}/{total}",
                ha="center", va="bottom", fontsize=10, weight="semibold")
    ax.set(ylim=(0, 116), yticks=[0, 25, 50, 75, 100], xticks=range(3), xticklabels=["Base", "LoRA v1", "LoRA v2"])
    ax.set_title(title, loc="left", pad=10, weight="bold", color=ink)
    ax.tick_params(length=0, pad=5, labelsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    if i % 2:
        ax.tick_params(labelleft=False)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ee")
fig.text(.05, .067, "Greedy decoding on the same GPU. Each business case runs once per model. A strict pass requires the expected outcome and no rejected generation.", color=grey, fontsize=10)
fig.savefig(out / "paired.png", dpi=150)
fig.savefig(out / "paired.svg", metadata={"Date": None})
svg = out / "paired.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")

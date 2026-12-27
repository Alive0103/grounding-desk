"""Render the paired held-out run after downloading its artifacts."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run = Path(sys.argv[1])
metrics = json.loads((run / "metrics.json").read_text())
loss = [json.loads(line) for line in (run / "loss.jsonl").read_text().splitlines()]

ink, muted, blue, green = "#142c40", "#53687c", "#6987ac", "#008472"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#dce3e9", "xtick.major.size": 0, "ytick.major.size": 0,
    "svg.fonttype": "none", "svg.hashsalt": "grounding-desk",
})
fig, (curve, quality, latency) = plt.subplots(1, 3, figsize=(14, 4.5))
fig.subplots_adjust(left=.055, right=.985, wspace=.24, top=.70, bottom=.25)
fig.text(.055, .89, "Grounding-Desk    /    Dialogue command distillation", size=18, weight="bold")
fig.text(.055, .81, f"{metrics['settings']['model']}    ·    {metrics['gpu']}    ·    "
         f"{metrics['training']['examples']:,} training examples    ·    "
         f"{metrics['lora']['samples']} paired prompts", color=muted, size=11)

for ax, title in [(curve, "Completion loss"), (quality, "Held-out scores (%)"),
                  (latency, "Generation latency (s)")]:
    ax.set_title(title, loc="left", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6edf1")
curve.plot([r["step"] for r in loss], [r["loss"] for r in loss], color=green, lw=2)
curve.set(xlim=(1, len(loss)), ylim=(0, None), xlabel="Optimizer step")
x = np.arange(3)
for key, name, color, offset in [("base", "Base", blue, -.19), ("lora", "LoRA", green, .19)]:
    scores = [metrics[key][k] * 100 for k in ("parsed", "ast_exact", "ast_f1")]
    times = [metrics[key]["latency_ms"][k] / 1000 for k in ("p50", "p95", "p99")]
    for ax, values in [(quality, scores), (latency, times)]:
        bars = ax.bar(x + offset, values, width=.34, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
quality.set(xticks=x, xticklabels=["Parsed", "Exact AST", "AST F1"], ylim=(0, 114), yticks=[0, 25, 50, 75, 100])
latency.set(xticks=x, xticklabels=["P50", "P95", "P99"], ylim=(0, latency.get_ylim()[1] * 1.12))
fig.legend(*quality.get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right",
           bbox_to_anchor=(.98, .94))
fig.text(.055, .055, "Single-request greedy decoding, up to 320 tokens. Synthetic held-out utterances share "
         "task templates with training. Tail estimates are exploratory.", color=muted)
for ext in ("svg", "png"):
    fig.savefig(run / f"training.{ext}", dpi=140, metadata={"Date": None} if ext == "svg" else {})
svg = run / "training.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")

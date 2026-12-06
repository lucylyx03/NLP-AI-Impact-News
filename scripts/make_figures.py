"""Draw the README figures. Numbers come from the notebook outputs (hard-coded below) and outputs/*.csv.

    python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT, IMG = ROOT / "outputs", ROOT / "docs" / "img"
GREEN, RED, BLUE, GREY = "#2e9d5b", "#d64545", "#2f6fb5", "#9aa3ad"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1) Cleaning funnel (notebook 02 outputs)
stages = ["Raw articles", "After title dedupe", "After quality filter", "After text dedupe\n(clean corpus)", "In 7 kept\nindustry topics"]
vals = [200469, 166827, 127880, 126363, 85496]
fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.barh(stages[::-1], vals[::-1], color=[GREEN, BLUE, BLUE, BLUE, GREY], height=0.62)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 2500, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontweight="bold")
ax.set_xlim(0, 235000)
ax.set_xlabel("Articles")
ax.set_title("Data funnel: 200K raw articles to 85K topic-labelled ones", fontweight="bold", loc="left")
save(fig, "funnel.png")

# 2) Topic sizes (topic_summary.csv)
ts = pd.read_csv(OUT / "topic_summary.csv").sort_values("doc_count")
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(ts["topic_label"], ts["doc_count"], color=[BLUE if k else GREY for k in ts["topic_keep"]])
for y, v in enumerate(ts["doc_count"]):
    ax.text(v + 250, y, f"{v:,}", va="center", fontsize=9)
ax.set_xlim(0, 25000)
ax.set_title("LDA topics (blue = kept as industry topic, grey = scraping noise)", fontweight="bold", loc="left")
ax.set_xlabel("Articles")
save(fig, "topics.png")

# 3) RoBERTa confusion matrix (notebook 05, test set of 300)
labels = ["negative", "uncertain/\nmixed", "positive"]
cm = np.array([[24, 11, 1], [11, 85, 24], [0, 8, 136]])
fig, ax = plt.subplots(figsize=(5.6, 4.6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels, ax=ax, linewidths=1)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("RoBERTa test set (300 sentences)\naccuracy 0.8167, macro F1 0.7756", fontweight="bold", loc="left")
save(fig, "confusion_matrix.png")

# 4) Net sentiment by industry (notebook 05, section 11)
ind = pd.DataFrame({
    "topic": ["Industry Automation & Robotics", "Enterprise AI & Cloud Services", "Consumer Tech & AI Applications",
              "Healthcare & Education Research", "AI Investment & Financial Markets", "Generative AI & Big Tech", "AI Policy & Regulation"],
    "pos": [0.759669, 0.678225, 0.555240, 0.473317, 0.428552, 0.330570, 0.205078],
    "neg": [0.039409, 0.072234, 0.079369, 0.139316, 0.097278, 0.233883, 0.310378],
    "unc": [0.200922, 0.249541, 0.365391, 0.387367, 0.474169, 0.435547, 0.484544]}).iloc[::-1]
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.barh(ind["topic"], ind["pos"], color=GREEN, label="Positive")
ax.barh(ind["topic"], ind["unc"], left=ind["pos"], color="#d5dae0", label="Uncertain / mixed")
ax.barh(ind["topic"], -ind["neg"], color=RED, label="Negative")
for y, (p, n) in enumerate(zip(ind["pos"], ind["neg"])):
    ax.text(1.02, y, f"net {p - n:+.2f}", va="center", fontweight="bold", color=GREEN if p > n else RED)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-0.4, 1.17)
ax.set_title("How AI is covered, by industry (share of sentences)", fontweight="bold", loc="left")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False)
save(fig, "industry_sentiment.png")

# 5) Mechanism x industry heatmap (outputs/results_topic_mechanism.csv)
m = pd.read_csv(OUT / "results_topic_mechanism.csv")
piv = m.pivot(index="topic_label", columns="tech", values="sentiment_gap").reindex(ind["topic"][::-1])
fig, ax = plt.subplots(figsize=(10, 4.8))
sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdYlGn", center=0, vmin=-0.4, vmax=0.9, linewidths=0.6, ax=ax,
            cbar_kws={"label": "Sentiment gap (positive - negative)"})
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_title("Industry x AI mechanism: sentiment gap", fontweight="bold", loc="left")
plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
save(fig, "mechanism_heatmap.png")

# 6) Quarterly trend (outputs/results_quarterly_sentiment.csv)
q = pd.read_csv(OUT / "results_quarterly_sentiment.csv")
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(q["quarter"], q["avg_positive"], color=GREEN, lw=2.2, marker="o", ms=4, label="Positive")
ax.plot(q["quarter"], q["avg_negative"], color=RED, lw=2.2, marker="o", ms=4, label="Negative")
ax.plot(q["quarter"], q["net_sentiment"], color=BLUE, lw=2.2, ls="--", label="Net (positive - negative)")
for lab, off in [("2023Q1", (0, -0.06)), ("2024Q4", (0, -0.07))]:
    r = q[q["quarter"] == lab].iloc[0]
    ax.annotate(f"{lab}: net {r['net_sentiment']:+.2f}", (lab, r["net_sentiment"]), xytext=(lab, r["net_sentiment"] + off[1]),
                ha="center", fontsize=9, color=BLUE, fontweight="bold")
ax.set_xticks(range(len(q)))
ax.set_xticklabels([x.replace("Q", "\nQ") for x in q["quarter"]], fontsize=8)
ax.set_ylim(0, 0.72)
ax.set_title("AI news sentiment by quarter (2026 Q2 is a partial quarter)", fontweight="bold", loc="left")
ax.legend(frameon=False, ncol=3, loc="upper left")
save(fig, "quarterly_trend.png")

# 7) Success / failure signals (outputs/results_adoption_factors.csv)
a = pd.read_csv(OUT / "results_adoption_factors.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
for ax, kind, col, ttl in [(axs[0], "success", GREEN, "Success signals\n(in positive sentences)"),
                           (axs[1], "failure", RED, "Failure signals\n(in negative sentences)")]:
    d = a[a["kind"] == kind].sort_values("rate")
    ax.barh(d["factor"], d["rate"] * 100, color=col)
    for y, v in enumerate(d["rate"] * 100):
        ax.text(v + 0.2, y, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_title(ttl, fontweight="bold", loc="left")
    ax.set_xlabel("Share of sentences with the keyword signal (%)")
axs[0].set_xlim(0, 19)
save(fig, "adoption_factors.png")
print("figures written to", IMG)

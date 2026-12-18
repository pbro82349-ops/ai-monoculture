"""Column-width figures for the IEEE paper. Usage: python3 -I paper_figs.py RESULTS_DIR OUT_DIR"""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, O = sys.argv[1], sys.argv[2]
INK, INK2 = "#191919", "#555555"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
COL = {"Strong Sell": "#b0292a", "Sell": "#ec4647", "Hold": "#d4d4d4", "Buy": "#6aabf1", "Strong Buy": "#1b64be"}
labels = list(COL)
dist = pd.read_csv(f"{R}/rating_distribution.csv", index_col=0)
dist["pos"] = dist["Buy"] + dist["Strong Buy"]
dist = dist.sort_values("pos")
fig, ax = plt.subplots(figsize=(3.45, 2.35))
left = np.zeros(len(dist))
for l in labels:
    v = dist[l].values
    ax.barh(range(len(dist)), v, left=left, color=COL[l], edgecolor="white", linewidth=1, height=0.72, label=l)
    for i, (x0, w) in enumerate(zip(left, v)):
        if w >= 0.1:
            ax.text(x0 + w / 2, i, f"{w*100:.0f}", ha="center", va="center", fontsize=6.5, color="#0b0b0b" if l == "Hold" else "white")
    left += v
names = [("Analysts (2,420 ratings)" if n == "Wall Street analysts" else n) for n in dist.index]
ax.set_yticks(range(len(dist)), names)
for t in ax.get_yticklabels():
    if t.get_text().startswith("Analysts"): t.set_fontweight("bold")
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Share of ratings (bar labels in %)")
ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.38, 1.0), frameon=False, fontsize=6.3, handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
fig.tight_layout(pad=0.3); fig.savefig(f"{O}/fig_rating_mix.pdf"); fig.savefig(f"{O}/fig_rating_mix.png", dpi=300); plt.close(fig)

T = pd.read_csv(f"{R}/top5_overlap.csv", index_col=0)
keep = [c for c in T.columns if T[c].notna().any()]
T = T.loc[keep, keep]
M = T.values[1:, :-1].copy(); rows, cols = keep[1:], keep[:-1]
M[np.triu_indices(len(rows), 1)] = np.nan
fig, ax = plt.subplots(figsize=(3.45, 2.75))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=5, aspect="auto")
ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right"); ax.set_yticks(range(len(rows)), rows)
for i in range(len(rows)):
    for j in range(len(cols)):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 2.6 else INK)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02); cb.set_label("Shared top-5 picks (chance = 1.25)", color=INK2); cb.outline.set_linewidth(0.4)
cb.ax.axhline(1.25, color=INK, lw=0.8)
fig.tight_layout(pad=0.3); fig.savefig(f"{O}/fig_top5.pdf"); fig.savefig(f"{O}/fig_top5.png", dpi=300); plt.close(fig)
print("ok")

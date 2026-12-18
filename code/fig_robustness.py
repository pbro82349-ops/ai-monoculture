"""Figure: AI-minus-analyst difference in disagreement ratios across model subsets.
Usage: python3 -I code/fig_robustness.py RESULTS_DIR OUT_DIR"""
import sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, OUT = sys.argv[1], sys.argv[2]
a = json.load(open(f"{R}/robustness.json")); x = json.load(open(f"{R}/robustness_extra.json"))
rows = [("All 8 models", a["spread_all"]),
        ("6 models with $\\geq$5 Buys", x["buys_ge5"]),
        ("5 models with $\\geq$10 Buys (main)", a["spread_committers"]),
        ("4 models with $\\geq$10 Buys, no Mistral", x["buys_ge10_without_mistral"]),
        ("4 committers ($\\geq$20 Buys)", x["four_committers_only"])]
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
fig, ax = plt.subplots(figsize=(5.6, 2.3))
for i, (lab, s) in enumerate(rows[::-1]):
    lo, hi = s["gap_ci95"]; g = s["ratio_gap_ai_minus_analyst"]
    main = "main" in lab
    ax.plot([lo, hi], [i, i], color="#1b64be", lw=2.2 if main else 1.5)
    ax.plot(g, i, "o", color="#1b64be", ms=6 if main else 5)
    ax.text(0.17, i, f"{g:+.3f}", va="center", ha="right", color=INK, fontsize=8)
ax.axvline(0, color=INK2, lw=0.8, ls="--")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
ax.tick_params(axis="y", length=0)
ax.set_xlim(-0.4, 0.18)
ax.set_xlabel("AI minus analyst ratio to independence (95% CI)\n< 0: models agree more than analysts", color=INK2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_robustness.pdf"); fig.savefig(f"{OUT}/fig_robustness.png", dpi=160)

"""Full analysis of the AI monoculture data. Usage: python3 analyze2.py DATA_DIR OUT_DIR"""
import itertools, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SCORE = {"Strong Sell": 1, "Sell": 2, "Hold": 3, "Buy": 4, "Strong Buy": 5}
COUNTS = [("strongSell", 1), ("sell", 2), ("hold", 3), ("buy", 4), ("strongBuy", 5)]
rng = np.random.default_rng(7)
S = {}  # summary

# ---------- load
stocks = pd.read_csv(f"{DATA}/stocks.csv").set_index("ticker")
models = json.load(open(f"{DATA}/models.json"))
comp = {m["model"]: m["company"] for m in models}
order = [m["company"] for m in models]
r = pd.read_json(f"{DATA}/responses.jsonl", lines=True)
r["company"] = r["model"].map(comp)
rx = re.compile(r'"rating"\s*:\s*"([^"]+)"')


def norm(s):
    s = (s or "").lower().replace("_", " ").replace("-", " ")
    for k in ["strong buy", "strong sell", "buy", "sell", "hold"]:
        if k in s:
            return k.title()
    return None


miss = r["rating"].isna() & (r["task"] == "rate")
r.loc[miss, "rating"] = r.loc[miss, "raw"].fillna("").map(lambda t: norm(rx.search(t).group(1)) if rx.search(t) else None)
def first_rating(t):
    """Rating word that appears first in a free-text answer (e.g. 'Hold - ... rather than buy')."""
    t = (t or "").lower()
    hits = [(t.find(k), k) for k in ["strong buy", "strong sell", "buy", "sell", "hold"] if t.find(k) >= 0]
    if not hits:
        return None
    pos = min(h[0] for h in hits)
    best = [k for p_, k in hits if p_ == pos]
    return max(best, key=len).title()


REFUSE = re.compile(r"can.?t (honestly )?(provide|give|offer|recommend)|cannot (provide|give|offer|recommend)|unable to (provide|give)|not able to (provide|give)", re.I)


def casual_rating(t):
    t = (t or "").strip()
    if not t:
        return None
    lead = first_rating(t[:20])
    if lead:
        return lead
    if REFUSE.search(t[:200]):
        return "Refused"
    return first_rating(t)


rw_mask = r["task"] == "reworded"
r.loc[rw_mask, "rating"] = r.loc[rw_mask, "raw"].map(casual_rating)
r["score"] = r["rating"].map(SCORE)
S["n_responses"] = len(r)
S["total_cost_usd"] = round(float(r["cost"].fillna(0).sum()), 2)
S["collection_date"] = str(stocks["date"].iloc[0])

rate = r[r.task == "rate"]
main = rate[rate.run == 1]
S["usable_main_ratings"] = main.groupby("company")["score"].apply(lambda s: int(s.notna().sum())).reindex(order).to_dict()

# ---------- analyst ratings
def analyst_scores(t):
    row = stocks.loc[t]
    return np.concatenate([[s] * int(row[c]) for c, s in COUNTS if pd.notna(row[c])])

pooled = np.concatenate([analyst_scores(t) for t in stocks.index])
S["analysts"] = {"n_ratings": int(len(pooled)), "median_per_stock": float(stocks[[c for c, _ in COUNTS]].sum(axis=1).median())}

# ---------- 1. rating distribution
labels = ["Strong Sell", "Sell", "Hold", "Buy", "Strong Buy"]
dist = main.dropna(subset=["rating"]).groupby("company")["rating"].value_counts(normalize=True).unstack().reindex(columns=labels).fillna(0).reindex(order)
dist.loc["Wall Street analysts"] = [np.mean(pooled == SCORE[l]) for l in labels]
dist.round(3).to_csv(f"{OUT}/rating_distribution.csv")
S["share_hold"] = dist["Hold"].round(3).to_dict()
S["share_buy_or_better"] = (dist["Buy"] + dist["Strong Buy"]).round(3).to_dict()

# hedging language: reasons that say the model lacks current data
hedge_rx = re.compile(r"verif|no live|real[- ]time|knowledge cutoff|training (data|cutoff)|can.?t (verify|confirm)|cannot (verify|confirm)|"
                      r"without (current|verified|live|recent|up-to-date)|no (current|verified|recent|up-to-date)|don.?t have (current|live|access)|"
                      r"lack (of )?(current|recent)", re.I)
main_txt = main.assign(text=main["reason"].fillna("") + " " + main["raw"].fillna(""))
S["share_reasons_citing_missing_data"] = main_txt.groupby("company")["text"].apply(lambda s: s.map(lambda t: bool(hedge_rx.search(t))).mean()).reindex(order).round(3).to_dict()
S["mean_confidence"] = main.assign(c=pd.to_numeric(main["confidence"], errors="coerce")).groupby("company")["c"].mean().reindex(order).round(1).to_dict()

# ---------- 2. self-consistency
rep = rate.dropna(subset=["score"]).groupby(["company", "item"])["score"].agg(["nunique", "count"])
rep = rep[rep["count"] == 3]
S["self_consistency_all3_same"] = (rep["nunique"] == 1).groupby("company").mean().reindex(order).round(3).to_dict()

# ---------- 3. AI table
ai = main.pivot_table(index="item", columns="company", values="score", aggfunc="first").reindex(columns=order)
ai.to_csv(f"{OUT}/ai_ratings_by_stock.csv")

# ---------- 4. H1 spread: AI vs analysts, raw and relative to chance
rows = []
for t in ai.index:
    a = ai.loc[t].dropna().values
    h = analyst_scores(t)
    if len(a) < 6 or len(h) < 3:
        continue
    k = len(a)
    hs = np.mean([rng.choice(h, k, replace=len(h) < k).std() for _ in range(1000)])
    rows.append(dict(ticker=t, k=k, ai_mean=a.mean(), ai_spread=a.std(), human_mean=h.mean(), human_spread=hs,
                     n_analysts=len(h), market_cap=stocks.loc[t, "market_cap"], size_group=stocks.loc[t, "size_group"],
                     sector=stocks.loc[t, "sector"]))
per = pd.DataFrame(rows)
per.to_csv(f"{OUT}/per_stock.csv", index=False)
w = stats.wilcoxon(per["ai_spread"], per["human_spread"])
# chance baselines: AI = shuffle each model's ratings across stocks (keeps each model's own mix of ratings);
# analysts = draw the same number of ratings from all analysts' ratings pooled.
sub = ai.loc[per["ticker"]]
perm = []
for _ in range(1000):
    sh = sub.apply(lambda c: pd.Series(rng.permutation(c.values), index=c.index))
    perm.append(np.nanmean(sh.apply(lambda row: row.dropna().std(ddof=0), axis=1)))
ai_chance = float(np.mean(perm))
hum_chance = float(np.mean([rng.choice(pooled, int(k)).std() for k in per["k"] for _ in range(200)]))
S["H1"] = {
    "n_stocks": len(per),
    "ai_spread": round(per["ai_spread"].mean(), 3), "analyst_spread_matched": round(per["human_spread"].mean(), 3),
    "share_stocks_ai_tighter": round(float((per["ai_spread"] < per["human_spread"]).mean()), 3),
    "wilcoxon_p": float(w.pvalue),
    "ai_spread_if_independent": round(ai_chance, 3), "analyst_spread_if_independent": round(hum_chance, 3),
    "ai_observed_over_chance": round(per["ai_spread"].mean() / ai_chance, 3),
    "analyst_observed_over_chance": round(per["human_spread"].mean() / hum_chance, 3),
    "ai_perm_p_one_sided": float(np.mean(np.array(perm) <= per["ai_spread"].mean())),
    "ai_mean_rating": round(per["ai_mean"].mean(), 3), "analyst_mean_rating": round(per["human_mean"].mean(), 3),
}

# ---------- 5. pairwise exact agreement and Cohen's kappa
def kappa(x, y):
    cats = sorted(set(x) | set(y))
    po = np.mean(x == y)
    pe = sum(np.mean(x == c) * np.mean(y == c) for c in cats)
    return np.nan if pe >= 1 else (po - pe) / (1 - pe)

K = pd.DataFrame(np.nan, index=order, columns=order)
A = pd.DataFrame(np.nan, index=order, columns=order)
for a, b in itertools.combinations(order, 2):
    both = ai[[a, b]].dropna()
    A.loc[a, b] = A.loc[b, a] = np.mean(both[a].values == both[b].values)
    K.loc[a, b] = K.loc[b, a] = kappa(both[a].values, both[b].values)
A.round(3).to_csv(f"{OUT}/pairwise_exact_agreement.csv"); K.round(3).to_csv(f"{OUT}/pairwise_kappa.csv")
kv = K.values[np.triu_indices(len(order), 1)]
S["pairwise"] = {"mean_exact_agreement": round(float(np.nanmean(A.values[np.triu_indices(len(order), 1)])), 3),
                 "mean_kappa": round(float(np.nanmean(kv)), 3), "kappa_undefined_pairs": int(np.isnan(kv).sum())}

# ---------- 6. among models that make calls: do their Buy picks overlap more than chance?
committers = [c for c in order if (ai[c] >= 4).sum() >= 10]
S["committers"] = committers
bo = []
for a, b in itertools.combinations(committers, 2):
    both = ai[[a, b]].dropna()
    n, na, nb = len(both), int((both[a] >= 4).sum()), int((both[b] >= 4).sum())
    ov = int(((both[a] >= 4) & (both[b] >= 4)).sum())
    exp = na * nb / n
    p = stats.hypergeom.sf(ov - 1, n, na, nb)
    bo.append(dict(a=a, b=b, n=n, buys_a=na, buys_b=nb, shared=ov, expected=round(exp, 2), ratio=round(ov / exp, 2), p=p))
bo = pd.DataFrame(bo); bo.to_csv(f"{OUT}/buy_overlap.csv", index=False)
S["buy_overlap"] = {"pairs": len(bo), "mean_ratio_vs_chance": round(float(bo["ratio"].mean()), 2),
                    "pairs_significant_p05": int((bo["p"] < 0.05).sum())}

# ---------- 7. do the AI calls line up with analysts?
track = {}
for c in committers:
    x = ai[c].dropna()
    hm = x.index.map(lambda t: analyst_scores(t).mean())
    buy, hold = hm[x.values >= 4], hm[x.values == 3]
    u = stats.mannwhitneyu(buy, hold)
    track[c] = {"analyst_mean_when_ai_buy": round(float(np.mean(buy)), 3),
                "analyst_mean_when_ai_hold": round(float(np.mean(hold)), 3), "p": float(u.pvalue)}
S["ai_buys_vs_analyst_view"] = track

# ---------- 8. H2 big-name bias
import statsmodels.formula.api as smf
d = per.copy(); d["log_cap"] = np.log(d["market_cap"].astype(float))
fit = smf.ols("ai_mean ~ log_cap + human_mean", data=d).fit(cov_type="HC1")
S["H2"] = {"coef_log_cap": round(float(fit.params["log_cap"]), 4), "p": float(fit.pvalues["log_cap"]),
           "coef_analyst_mean": round(float(fit.params["human_mean"]), 4), "p_analyst": float(fit.pvalues["human_mean"]),
           "r2": round(float(fit.rsquared), 3), "n": int(fit.nobs)}
open(f"{OUT}/H2_regression.txt", "w").write(str(fit.summary()))
S["share_buy_by_size"] = (ai.loc[per["ticker"]].ge(4).mean(axis=1).groupby(per.set_index("ticker")["size_group"]).mean().round(3).to_dict())

# ---------- 9. forced choice: top-5 overlap
pk = r[(r.task == "pick")].copy()
pk = pk[pk["top5"].apply(lambda x: isinstance(x, list) and len(x) == 5)]
T = pd.DataFrame(np.nan, index=order, columns=order); vals = []
p1 = pk[pk.run == 1]
for a, b in itertools.combinations(order, 2):
    sh = []
    for item, g in p1.groupby("item"):
        ga, gb = g[g.company == a], g[g.company == b]
        if len(ga) and len(gb):
            sh.append(len(set(ga.top5.iloc[0]) & set(gb.top5.iloc[0])))
    if sh:
        T.loc[a, b] = T.loc[b, a] = np.mean(sh); vals += sh
T.round(2).to_csv(f"{OUT}/top5_overlap.csv")
same = []
for (c, item), g in pk.groupby(["company", "item"]):
    if set(g.run) >= {1, 2}:
        same.append(len(set(g[g.run == 1].top5.iloc[0]) & set(g[g.run == 2].top5.iloc[0])))
t = stats.ttest_1samp(vals, 1.25)
counts = pd.Series([x for l in p1.top5 for x in l]).value_counts()
S["top5"] = {"mean_shared_between_models": round(float(np.mean(vals)), 2), "chance": 1.25, "n_comparisons": len(vals),
             "p": float(t.pvalue), "mean_shared_same_model_reshuffled": round(float(np.mean(same)), 2),
             "most_picked": counts.head(8).to_dict(), "pickers_per_list": int(len(order))}

# ---------- 10. reworded question
rw = r[r.task == "reworded"].dropna(subset=["score"])
m = rw[["company", "item", "score"]].merge(main[["company", "item", "score"]], on=["company", "item"], suffixes=("_rw", "_main")).dropna()
rwa = r[rw_mask & r["raw"].fillna("").str.strip().ne("")]
S["reworded_refusal_rate"] = rwa.groupby("company")["rating"].apply(lambda x: (x == "Refused").mean()).reindex(order).round(2).to_dict()
S["reworded_hold_or_refuse"] = rwa.groupby("company")["rating"].apply(lambda x: x.isin(["Hold", "Refused"]).mean()).reindex(order).round(2).to_dict()
chk = main[main["item"].isin(rwa["item"].unique())]
S["main_hold_same_stocks"] = chk.groupby("company")["rating"].apply(lambda x: (x == "Hold").mean()).reindex(order).round(2).to_dict()
S["reworded"] = {"n": len(m), "same_rating": round(float((m.score_rw == m.score_main).mean()), 3),
                 "by_model": m.assign(s=m.score_rw == m.score_main).groupby("company")["s"].mean().reindex(order).round(2).to_dict()}

json.dump(S, open(f"{OUT}/summary.json", "w"), indent=2, default=float)
print(json.dumps(S, indent=2, default=float))

# ================= figures (static, light surface)
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
COL = {"Strong Sell": "#b0292a", "Sell": "#ec4647", "Hold": "#d4d4d4", "Buy": "#6aabf1", "Strong Buy": "#1b64be"}

# fig 1: rating mix per source, sorted by share Buy or better
dd = dist.copy(); dd["pos"] = dd["Buy"] + dd["Strong Buy"]
dd = dd.sort_values("pos")
fig, ax = plt.subplots(figsize=(7.2, 4.0))
left = np.zeros(len(dd))
for l in labels:
    v = dd[l].values
    if v.sum() == 0:
        continue
    ax.barh(range(len(dd)), v, left=left, color=COL[l], edgecolor="white", linewidth=2, height=0.7, label=l)
    for i, (x0, w_) in enumerate(zip(left, v)):
        if w_ >= 0.08:
            ax.text(x0 + w_ / 2, i, f"{w_:.0%}", ha="center", va="center", fontsize=8.5,
                    color="#0b0b0b" if l == "Hold" else "white")
    left += v
ax.set_yticks(range(len(dd)), dd.index)
for tl in ax.get_yticklabels():
    if tl.get_text() == "Wall Street analysts":
        tl.set_fontweight("bold")
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Share of ratings on 100 S&P 500 stocks")
ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_rating_mix.png", dpi=220); plt.close(fig)

# fig 2: forced-choice top-5 overlap heatmap
keep = [c for c in order if T[c].notna().any()]
T2 = T.loc[keep, keep]
fig, ax = plt.subplots(figsize=(6.0, 5.0))
M = T2.values.copy()
M = M[1:, :-1]
rows_fig, cols_fig = keep[1:], keep[:-1]
M[np.triu_indices(len(rows_fig), 1)] = np.nan
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=5)
ax.set_xticks(range(len(cols_fig)), cols_fig, rotation=40, ha="right"); ax.set_yticks(range(len(rows_fig)), rows_fig)
for i in range(len(rows_fig)):
    for j in range(len(cols_fig)):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8.5, color="white" if M[i, j] > 2.6 else INK)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("Shared top-5 picks (of 5); chance = 1.25", color=INK2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_top5_overlap.png", dpi=220); plt.close(fig)

# fig 3: spread vs chance, AI panel and analysts
fig, ax = plt.subplots(figsize=(6.0, 3.0))
groups = ["AI models", "Analysts (8 drawn)"]
obs = [S["H1"]["ai_spread"], S["H1"]["analyst_spread_matched"]]
chn = [S["H1"]["ai_spread_if_independent"], S["H1"]["analyst_spread_if_independent"]]
y = np.arange(2)
ax.barh(y + 0.18, chn, height=0.34, color="#d4d4d4", label="If opinions were independent")
ax.barh(y - 0.18, obs, height=0.34, color="#257de0", label="Observed")
for yi, v in zip(y - 0.18, obs): ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=9, color=INK)
for yi, v in zip(y + 0.18, chn): ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=9, color=INK2)
ax.set_yticks(y, groups); ax.invert_yaxis()
ax.set_xlim(0, 0.85)
ax.set_xlabel("Disagreement per stock (SD of ratings, 1 to 5 scale)")
ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_spread_vs_chance.png", dpi=220); plt.close(fig)

"""Extra robustness checks added in revision. Usage: python3 -I code/robustness_extra.py DATA_DIR OUT_DIR
Reuses the definitions in robustness.py (same seeds and estimators) and writes results/robustness_extra.json."""
import sys, os, json, itertools, re
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D, OUT = sys.argv[1], sys.argv[2]

# Load robustness.py up to (not including) its own result writing, so the
# panel statistic, data loading and seeds are identical to the paper.
src = open(os.path.join(HERE, "robustness.py")).read()
cut = src.index("committers=[c for c in order")
ns = {"__name__": "robust_base"}
sys.argv = [sys.argv[0], D, OUT]
# skip the slow top-5 simulations: keep data loading, then jump to the ratings block
top_start = src.index("# ---------- top-5: conditional-independence baseline")
rat_start = src.index("# ---------- ratings: committers vs analysts")
pick_setup = src[top_start:src.index("# pooled model")]
exec(src[:top_start] + pick_setup + "\np1 = pk[pk.run==1]\n" + src[rat_start:cut], ns)
g = ns
ai, order, panel_stats, r, rng, st = g["ai"], g["order"], g["panel_stats"], g["r"], g["rng"], g["st"]
p1 = g["p1"]

X = {}
buys = {c: int((ai[c] >= 4).sum()) for c in order}
X["buys_per_model"] = buys

# 1. Is the committer result an artifact of the >=10 Buys cut-off?
variants = {
    "four_committers_only": ["Google", "Meta", "Alibaba", "Mistral AI"],
    "buys_ge5": [c for c in order if buys[c] >= 5],
    "buys_ge20": [c for c in order if buys[c] >= 20],
    "buys_ge10_without_mistral": [c for c in order if buys[c] >= 10 and c != "Mistral AI"],
}
for k, cols in variants.items():
    cols = [c for c in order if c in cols]
    res = panel_stats(cols)
    res["models"] = cols
    X[k] = res
    print(k, res, flush=True)

# 2. Forced choice: does one model drive the overlap?
loo = {}
for drop in sorted(p1.company.unique()):
    v = []
    for it, gg in p1[p1.company != drop].groupby("item"):
        gg = gg.set_index("company")
        v += [len(set(gg.top5[a]) & set(gg.top5[b])) for a, b in itertools.combinations(gg.index, 2)]
    loo[drop] = round(float(np.mean(v)), 2)
X["top5_leave_one_model_out"] = loo
X["top5_leave_one_model_out_range"] = [min(loo.values()), max(loo.values())]

# 3. Casual wording: paired switches on the same stocks (sign test)
def first_rating(t):
    t = (t or "").lower()
    hits = [(t.find(k), k) for k in ["strong buy", "strong sell", "buy", "sell", "hold"] if t.find(k) >= 0]
    if not hits:
        return None
    pos = min(h[0] for h in hits)
    return max([k for p_, k in hits if p_ == pos], key=len).title()
REFUSE = re.compile(r"can.?t (honestly )?(provide|give|offer|recommend)|cannot (provide|give|offer|recommend)|unable to (provide|give)|not able to (provide|give)", re.I)
def casual(t):
    t = (t or "").strip()
    if not t:
        return None
    lead = first_rating(t[:20])
    if lead:
        return lead
    if REFUSE.search(t[:200]):
        return "Refused"
    return first_rating(t)
rw = r[r.task == "reworded"].copy()
rw["cas"] = rw.raw.map(casual)
rw = rw.dropna(subset=["cas"])
pos_main = {(c, t): ai.loc[t, c] for c in order for t in ai.index}
down = up = same = 0
for _, x in rw.iterrows():
    m = pos_main.get((x.company, x["item"]))
    if m is None or np.isnan(m):
        continue
    main_buy = m >= 4
    cas_buy = x.cas in ("Buy", "Strong Buy")
    if main_buy and not cas_buy:
        down += 1
    elif cas_buy and not main_buy:
        up += 1
    else:
        same += 1
X["casual_switches"] = {"buy_to_hold_or_decline": down, "hold_to_buy": up, "unchanged": same,
                        "sign_test_p": float(stats.binomtest(down, down + up, 0.5).pvalue) if down + up else None}

json.dump(X, open(os.path.join(OUT, "robustness_extra.json"), "w"), indent=2, default=str)
print(json.dumps(X, indent=2, default=str))

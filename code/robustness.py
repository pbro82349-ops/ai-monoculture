"""Robustness checks. Usage: python3 -I robust.py DATA_DIR OUT_DIR"""
import sys, json, itertools, re, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
D, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(11)
st = pd.read_csv(f"{D}/stocks.csv").set_index("ticker")
CNT = [("strongSell",1),("sell",2),("hold",3),("buy",4),("strongBuy",5)]
st["n_an"] = st[[c for c,_ in CNT]].sum(axis=1)
st["an_mean"] = sum(st[c]*s for c,s in CNT)/st["n_an"]
st["log_cap"] = np.log(st["market_cap"])
st["log_n_an"] = np.log(st["n_an"])
comp = {m["model"]: m["company"] for m in json.load(open(f"{D}/models.json"))}
r = pd.read_json(f"{D}/responses.jsonl", lines=True); r["company"] = r.model.map(comp)
R = {}

# ---------- top-5: conditional-independence baseline
pk = r[r.task=="pick"].copy()
pk = pk[pk.top5.apply(lambda x: isinstance(x,list) and len(x)==5)]
p1 = pk[pk.run==1]
rows=[]
for _,x in pk.iterrows():
    for t in x.order:
        rows.append(dict(company=x.company, item=x.item, run=x.run, ticker=t, picked=int(t in x.top5)))
L = pd.DataFrame(rows).join(st[["log_cap","an_mean","log_n_an","sector"]], on="ticker")
for c in ["log_cap","an_mean","log_n_an"]:
    L[c+"_z"] = (L[c]-L[c].mean())/L[c].std()
# pooled model: what predicts being picked?
pooled = smf.logit("picked ~ log_cap_z + an_mean_z + log_n_an_z", data=L).fit(disp=0, cov_type="cluster", cov_kwds={"groups": L["company"].astype("category").cat.codes})
R["pick_logit_pooled"] = {k: [round(float(pooled.params[k]),3), float(pooled.pvalues[k])] for k in pooled.params.index}
# per-model weights -> simulate independent picks that share these tilts
W = {}
for c,g in L.groupby("company"):
    f = smf.logit("picked ~ log_cap_z + an_mean_z + log_n_an_z", data=g).fit(disp=0)
    W[c] = f.params
lists = {it: g.order.iloc[0] for it,g in p1.groupby("item")}
def draw(company, order):
    x = st.loc[order]
    z = pd.DataFrame({k+"_z": (x[k]-L[k].mean())/L[k].std() for k in ["log_cap","an_mean","log_n_an"]})
    w = np.exp(W[company]["Intercept"] + (z*W[company][z.columns]).sum(axis=1)).values
    return set(rng.choice(order, 5, replace=False, p=w/w.sum()))
obs = []
for it,g in p1.groupby("item"):
    g = g.set_index("company")
    for a,b in itertools.combinations(g.index,2):
        obs.append(len(set(g.top5[a]) & set(g.top5[b])))
obs_mean = float(np.mean(obs))
sims = []
for _ in range(2000):
    v=[]
    for it,g in p1.groupby("item"):
        picks = {c: draw(c, lists[it]) for c in g.company}
        for a,b in itertools.combinations(sorted(picks),2):
            v.append(len(picks[a]&picks[b]))
    sims.append(np.mean(v))
sims=np.array(sims)
# uniform random baseline
uni=[]
for _ in range(10000):
    v=[]
    for it,g in p1.groupby("item"):
        n=len(g); P=[set(rng.choice(20,5,replace=False)) for _ in range(n)]
        v += [len(P[i]&P[j]) for i,j in itertools.combinations(range(n),2)]
    uni.append(np.mean(v))
uni=np.array(uni)
# bootstrap over lists for CI of observed mean
per_list = {}
for it,g in p1.groupby("item"):
    g=g.set_index("company"); per_list[it]=[len(set(g.top5[a])&set(g.top5[b])) for a,b in itertools.combinations(g.index,2)]
its=list(per_list)
boot=[np.mean(sum((per_list[i] for i in rng.choice(its,len(its))),[])) for _ in range(5000)]
R["top5"] = {"observed": round(obs_mean,3), "ci95_lists": [round(float(np.percentile(boot,2.5)),2), round(float(np.percentile(boot,97.5)),2)],
             "uniform_mean": round(float(uni.mean()),3), "uniform_p": float((np.sum(uni>=obs_mean)+1)/(len(uni)+1)),
             "tilt_baseline_mean": round(float(sims.mean()),3), "tilt_baseline_95th": round(float(np.percentile(sims,95)),3),
             "tilt_baseline_p": float((np.sum(sims>=obs_mean)+1)/(len(sims)+1)),
             "share_of_excess_explained_by_tilts": round(float((sims.mean()-uni.mean())/(obs_mean-uni.mean())),3)}
# position, cross-order, bottom5
pos=[x.order.index(t) for _,x in pk.iterrows() for t in x.top5]
R["top5"]["mean_position_0to19"] = round(float(np.mean(pos)),2); R["top5"]["share_from_first5"] = round(float(np.mean(np.array(pos)<5)),3)
p2=pk[pk.run==2]; cross=[]
for it in pk.item.unique():
    a1=p1[p1.item==it].set_index("company").top5; a2=p2[p2.item==it].set_index("company").top5
    for x,y in itertools.combinations(sorted(set(a1.index)&set(a2.index)),2):
        cross += [len(set(a1[x])&set(a2[y])), len(set(a2[x])&set(a1[y]))]
R["top5"]["overlap_when_orders_differ"] = round(float(np.mean(cross)),2)
bo=[]
for it,g in p1.groupby("item"):
    g=g.set_index("company")
    for a,b in itertools.combinations(g.index,2):
        if isinstance(g.bottom5[a],list) and isinstance(g.bottom5[b],list): bo.append(len(set(g.bottom5[a])&set(g.bottom5[b])))
R["top5"]["bottom5_overlap"] = round(float(np.mean(bo)),2)
cnt = pd.Series([t for l in p1.top5 for t in l]).value_counts()
R["top5"]["unanimous"] = [t for t,c in cnt.items() if c==p1.groupby("item").size().max() and c>=7]
R["top5"]["n_models"] = int(p1.company.nunique())
# how big are the unanimous picks?
R["top5"]["unanimous_info"] = {t: {"cap_bn": round(float(st.loc[t,"market_cap"]/1e9),1), "an_mean": round(float(st.loc[t,"an_mean"]),2), "sector": st.loc[t,"sector"]} for t in R["top5"]["unanimous"]}

# ---------- ratings: committers vs analysts, and bootstrap of chance-relative gap
SC={"Strong Sell":1,"Sell":2,"Hold":3,"Buy":4,"Strong Buy":5}
rx=re.compile(r'"rating"\s*:\s*"([^"]+)"')
def norm(s):
    s=(s or "").lower()
    for k in ["strong buy","strong sell","buy","sell","hold"]:
        if k in s: return k.title()
main=r[(r.task=="rate")&(r.run==1)].copy()
mm=main.rating.isna()
main.loc[mm,"rating"]=main.loc[mm,"raw"].fillna("").map(lambda t: norm(rx.search(t).group(1)) if rx.search(t) else None)
main["score"]=main.rating.map(SC)
order=[m["company"] for m in json.load(open(f"{D}/models.json"))]
ai=main.pivot_table(index="item",columns="company",values="score",aggfunc="first").reindex(columns=order)
def an_scores(t): return np.concatenate([[s]*int(st.loc[t,c]) for c,s in CNT])
pooled_an=np.concatenate([an_scores(t) for t in st.index])
def panel_stats(cols, B=300):
    A=ai[cols].values  # stocks x models
    k_i=np.sum(~np.isnan(A),axis=1)
    obs=np.nanstd(A,axis=1)
    hum=np.array([np.mean([rng.choice(an_scores(t),k,replace=len(an_scores(t))<k).std() for _ in range(300)]) for t,k in zip(ai.index,k_i)])
    def perm_mean(A):
        P=np.column_stack([rng.permutation(A[:,j]) for j in range(A.shape[1])])
        return np.nanmean(np.nanstd(P,axis=1))
    ai_ch=np.mean([perm_mean(A) for _ in range(500)])
    hum_ch=np.mean([np.mean([rng.choice(pooled_an,k).std() for k in k_i]) for _ in range(100)])
    gap=obs.mean()/ai_ch - hum.mean()/hum_ch
    bs=[]
    idx=np.arange(len(obs))
    for _ in range(B):
        b=rng.choice(idx,len(idx)); Ab=A[b]
        a_ch=np.mean([perm_mean(Ab) for _ in range(30)])
        h_ch=np.mean([rng.choice(pooled_an,k).std() for k in k_i[b]])
        bs.append(obs[b].mean()/a_ch - hum[b].mean()/h_ch)
    w=stats.wilcoxon(obs,hum)
    return {"k_models":len(cols),"ai_spread":round(float(obs.mean()),3),"analyst_spread":round(float(hum.mean()),3),
            "ai_tighter_share":round(float(np.mean(obs<hum)),3),"wilcoxon_p":float(w.pvalue),
            "ai_chance":round(float(ai_ch),3),"analyst_chance":round(float(hum_ch),3),
            "ai_ratio":round(float(obs.mean()/ai_ch),3),"analyst_ratio":round(float(hum.mean()/hum_ch),3),
            "ratio_gap_ai_minus_analyst":round(float(gap),3),
            "gap_ci95":[round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)]}
committers=[c for c in order if (ai[c]>=4).sum()>=10]
R["spread_all"]=panel_stats(order)
R["spread_committers"]=panel_stats(committers)
R["committers"]=committers

# ---------- H2 robustness
per=ai.mean(axis=1).rename("ai_mean").to_frame().join(st[["log_cap","an_mean","log_n_an","sector"]])
f1=smf.ols("ai_mean ~ log_cap + an_mean",data=per).fit(cov_type="HC1")
f2=smf.ols("ai_mean ~ log_cap + an_mean + C(sector)",data=per).fit(cov_type="HC1")
f3=smf.ols("ai_mean ~ log_cap + an_mean + log_n_an + C(sector)",data=per).fit(cov_type="HC1")
per_c=ai[committers].mean(axis=1).rename("ai_mean").to_frame().join(st[["log_cap","an_mean","log_n_an","sector"]])
f4=smf.ols("ai_mean ~ log_cap + an_mean + C(sector)",data=per_c).fit(cov_type="HC1")
def g(f,k): return {"coef":round(float(f.params[k]),4),"se":round(float(f.bse[k]),4),"p":float(f.pvalues[k])}
R["H2"]={"base":{"log_cap":g(f1,"log_cap"),"an_mean":g(f1,"an_mean"),"r2":round(f1.rsquared,3)},
         "sector_fe":{"log_cap":g(f2,"log_cap"),"an_mean":g(f2,"an_mean"),"r2":round(f2.rsquared,3)},
         "sector_fe_coverage":{"log_cap":g(f3,"log_cap"),"log_n_an":g(f3,"log_n_an"),"r2":round(f3.rsquared,3)},
         "committers_sector_fe":{"log_cap":g(f4,"log_cap"),"an_mean":g(f4,"an_mean"),"r2":round(f4.rsquared,3)},
         "corr_logcap_logcoverage":round(float(per[["log_cap","log_n_an"]].corr().iloc[0,1]),3)}
# committer correlation with analysts
R["committer_spearman_with_analysts"]={c: round(float(stats.spearmanr(ai[c],per["an_mean"],nan_policy="omit").statistic),3) for c in committers}
# analyst mean vs median of AI committee
json.dump(R,open(f"{OUT}/robustness.json","w"),indent=2,default=str)
print(json.dumps(R,indent=2,default=str))

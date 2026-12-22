"""Paper A statistics: repeated evaluation, learning curves, label-noise injection and noise ceiling.

All on the cleaned piezo data (select_records(..., clean=True)); LightGBM-Magpie and kNN-composition.

1. Split protocol (record level, 5 repeats x 5 folds): record-random | DOI-grouped | formula-grouped,
   plus the fixed time split (5 model seeds). Corrected resampled t-tests (Nadeau & Bengio) for paired fold differences.
2. Learning curves (formula level): 10..100 % of each training fold, 5 repeats x 5 folds.
3. Label-noise injection (formula level): a fraction r of TRAINING labels replaced by a random draw from the
   training-label distribution (mimics a value attached to the wrong compound); test labels untouched.
4. Noise ceiling: R2_max = 1 - (within-formula variance between independent papers) / (total variance).

Out: results/statsA_*.csv, results/statsA_summary.txt
"""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from baselines import load, select_records, featurize, frac_vectors, lgb, OUT, corrected_ttest
from deep import metrics

LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)

REPS = 5


def lgbm(seed):
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=5,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                             random_state=seed, verbose=-1)


def fit_pred(model, Xtr, ytr, Xte, Ftr=None, Fte=None, seed=0):
    if model == "LightGBM":
        return lgbm(seed).fit(Xtr, ytr).predict(Xte)
    return KNeighborsRegressor(5, weights="distance").fit(Ftr, ytr).predict(Fte)


def group_folds(groups, seed, k=5):
    """random assignment of whole groups to k folds (GroupKFold is deterministic; this is shuffled)"""
    u = pd.unique(groups)
    rng = np.random.default_rng(seed); rng.shuffle(u)
    f = {g: i % k for i, g in enumerate(u)}
    fold = np.array([f[g] for g in groups])
    return [(np.where(fold != i)[0], np.where(fold == i)[0]) for i in range(k)]


d = load()
res_split, res_lc, res_noise, res_ceiling, res_spread = [], [], [], [], []
for t in ["d33", "TC"]:
    r = select_records(d, t, clean=True, verbose=False).reset_index(drop=True)
    X = featurize(r.formula).values
    F = frac_vectors(r.formula); F = F.values
    y = r.y.values

    # ---------------- 1. split protocols (record level)
    for rep in range(REPS):
        schemes = {
            "record-random": list(KFold(5, shuffle=True, random_state=rep).split(r)),
            "DOI-grouped": group_folds(r.doi.values, rep),
            "formula-grouped": group_folds(r.formula.values, rep),
        }
        for sname, folds in schemes.items():
            for m in ["LightGBM", "kNN"]:
                yt, pt = [], []
                for tr, te in folds:
                    pt.append(fit_pred(m, X[tr], y[tr], X[te], F[tr], F[te], rep)); yt.append(y[te])
                res_split.append(dict(target=t, rep=rep, split=sname, model=m,
                                      **metrics(np.concatenate(yt), np.concatenate(pt))))
        # time split on records: train on papers <= 2018, test on papers >= 2020 about formulas not seen before
        first = r.groupby("formula").year.transform("min")
        tr = np.where(r.year <= 2018)[0]
        te = np.where((r.year >= 2020) & (first >= 2020))[0]
        for m in ["LightGBM", "kNN"]:
            p = fit_pred(m, X[tr], y[tr], X[te], F[tr], F[te], rep)
            res_split.append(dict(target=t, rep=rep, split="time (new formulas)", model=m, **metrics(y[te], p)))

    # spread of the TEST targets, which sets the denominator of R2: the time-split test records versus the
    # pooled test records of the composition-grouped folds (every record is tested once, so all records)
    first = r.groupby("formula").year.transform("min")
    tr_t = r.year <= 2018; te_t = (r.year >= 2020) & (first >= 2020)
    res_spread.append(dict(target=t, sd_time_train=y[tr_t].std(ddof=1), sd_time_test=y[te_t].std(ddof=1),
                           sd_grouped_test=y.std(ddof=1), n_time_train=int(tr_t.sum()), n_time_test=int(te_t.sum()),
                           n_grouped_test=len(y)))

    # ---------------- formula level for 2-3
    a = r.groupby("formula").y.median()
    Xa = featurize(a.index).values; ya = a.values

    # ---------------- 2. learning curves
    for rep in range(REPS):
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(Xa)):
            rng = np.random.default_rng(100 * rep + k)
            perm = rng.permutation(tr)
            for frac in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
                sub = perm[:max(10, int(frac * len(tr)))]
                p = lgbm(rep).fit(Xa[sub], ya[sub]).predict(Xa[te])
                res_lc.append(dict(target=t, rep=rep, fold=k, frac=frac, n_train=len(sub), **metrics(ya[te], p)))

    # ---------------- 3. label-noise injection
    for rep in range(REPS):
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(Xa)):
            rng = np.random.default_rng(1000 + 100 * rep + k)
            for rate in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
                ytr = ya[tr].copy()
                bad = rng.random(len(tr)) < rate
                ytr[bad] = rng.choice(ya[tr], bad.sum())          # value of some other compound
                p = lgbm(rep).fit(Xa[tr], ytr).predict(Xa[te])
                res_noise.append(dict(target=t, rep=rep, fold=k, rate=rate, **metrics(ya[te], p)))

    # ---------------- 4. noise ceiling from independent reports
    g = r.groupby("formula")
    multi = r[g.doi.transform("nunique") >= 2]
    # one value per (formula, doi) so that each paper counts once
    pd_ = multi.groupby(["formula", "doi"]).y.median().reset_index()
    within = pd_.groupby("formula").y.var(ddof=1).mean()
    total = a.var(ddof=1)
    # bootstrap over formulas
    fl = pd_.formula.unique(); bs = []
    vv = pd_.groupby("formula").y.var(ddof=1)
    for i in range(2000):
        s = np.random.default_rng(i).choice(fl, len(fl))
        bs.append(1 - vv[s].mean() / total)
    res_ceiling.append(dict(target=t, n_formulas_multi=len(fl), within_var=within, total_var_formula=total,
                            R2_ceiling=1 - within / total, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5),
                            within_sd=np.sqrt(within)))

S = pd.DataFrame(res_split); S.to_csv(OUT / "statsA_splits.csv", index=False)
L = pd.DataFrame(res_lc); L.to_csv(OUT / "statsA_learning_curves.csv", index=False)
N = pd.DataFrame(res_noise); N.to_csv(OUT / "statsA_noise_injection.csv", index=False)
C = pd.DataFrame(res_ceiling); C.to_csv(OUT / "statsA_noise_ceiling.csv", index=False)
SP = pd.DataFrame(res_spread); SP.to_csv(OUT / "statsA_target_spread.csv", index=False)

pd.set_option("display.width", 200)
say("1. split protocols (record level), mean ± sd over 5 repeats")
say(S.groupby(["target", "model", "split"])[["R2", "MAE", "Spearman"]].agg(["mean", "std"]).round(3).to_string())
for t in ["d33", "TC"]:
    for m in ["LightGBM", "kNN"]:
        s = S[(S.target == t) & (S.model == m)].set_index(["split", "rep"]).R2
        for other in ["DOI-grouped", "formula-grouped"]:
            dd = s["record-random"].values - s[other].values
            say(f"  {t} {m}: R2(record-random) - R2({other}) = {dd.mean():+.3f} (all 5 repeats positive: {(dd > 0).all()})")
say("\n   standard deviation of the targets (test sets set the denominator of R2)")
say(SP.round(3).to_string(index=False))
say("\n2. learning curves (R2 mean over 25 folds)")
say(L.groupby(["target", "frac"])[["n_train", "R2", "MAE"]].mean().round(3).to_string())
say("\n3. label-noise injection (R2 mean ± sd over 25 folds)")
say(N.groupby(["target", "rate"]).R2.agg(["mean", "std"]).round(3).to_string())
for t in ["d33", "TC"]:
    b = N[(N.target == t) & (N.rate == 0)].sort_values(["rep", "fold"]).R2.values
    for rate in [0.1, 0.2]:
        o = N[(N.target == t) & (N.rate == rate)].sort_values(["rep", "fold"]).R2.values
        say(f"  {t}: rate {rate}: ΔR2 = {(o - b).mean():+.3f}, corrected t-test p = {corrected_ttest(o - b):.2g}")
say("\n4. noise ceiling from independent reports")
say(C.round(3).to_string(index=False))
(OUT / "statsA_summary.txt").write_text("\n".join(LOG))

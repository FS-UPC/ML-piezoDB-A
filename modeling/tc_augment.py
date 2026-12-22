"""Does adding ferroelectric T_C data from the Curie/Néel databases improve T_C prediction?

The test set is always the same: piezo-database formulas (cleaned, as in baselines.py), in repeated
formula-grouped 5-fold CV (5 repeats) and leave-one-family-out. Extra formulas from the Curie databases
are only ever added to the training folds, never tested, and a formula in the test fold is removed from
the extra data too.

Variants
  piezo only                        baseline
  + Curie FE-confirmed              extra formulas whose sentence says ferroelectric (curie2025 only:
                                    curie2018 stores no sentences), oxide, chemistry-filter clean
  + Curie FE-likely (all)           also the chemistry-only 'ferroelectric_likely' records
Model: LightGBM on Magpie descriptors (the best T_C model so far).

Out: results/tc_augment_metrics.csv, results/tc_augment_summary.txt
"""
import numpy as np, pandas as pd
from pathlib import Path
from pymatgen.core import Composition
from sklearn.model_selection import KFold
from baselines import load, select_records, featurize, lgb, OUT, chem_filter, family, corrected_ttest
from deep import metrics

ROOT = Path(__file__).resolve().parent.parent
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def lgbm(seed):
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=5,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                             random_state=seed, verbose=-1)


# ---------------------------------------------------------------- data
d = load()
r = select_records(d, "TC", clean=True, verbose=False)
P = r.groupby("formula").agg(y=("y", "median"), family=("family", "first"))
say(f"piezo T_C formulas (test universe): {len(P)}")

T = pd.read_csv(ROOT / "other_dbs/output/tc_all.csv", low_memory=False)
T["flags"] = T["flags"].fillna("")
C = T[T.db.isin(["curie2018", "curie2025"]) & (T.property == "TC") & T.formula.notna()
      & ~T.duplicate.astype(bool) & ~T["flags"].str.contains("implausible") & T.value.between(1, 2500)].copy()
C["formula"] = C.formula.map(lambda f: Composition(f).alphabetical_formula)
oxide = C.formula.map(lambda f: "O" in {str(e) for e in Composition(f).elements})
clean = C.formula.map(lambda f: chem_filter(Composition(f)) == "")
EXTRA = {
    "+ Curie FE-confirmed": C[(C.kind == "ferroelectric") & oxide & clean],
    "+ Curie FE-likely (all)": C[C.kind.isin(["ferroelectric", "ferroelectric_likely"]) & clean],
}
EXTRA = {k: v.groupby("formula").value.median().rename("y") for k, v in EXTRA.items()}
for k, v in EXTRA.items():
    say(f"{k}: {len(v)} formulas, {len(set(v.index) - set(P.index))} not in the piezo set")

allf = sorted(set(P.index).union(*[set(v.index) for v in EXTRA.values()]))
X = featurize(allf)


def train_set(tr_formulas, test_formulas, variant, drop_family=None):
    y = P.loc[tr_formulas, "y"]
    if variant != "piezo only":
        e = EXTRA[variant]
        e = e[~e.index.isin(test_formulas) & ~e.index.isin(y.index)]   # no leakage; piezo label wins
        if drop_family:   # leave-family-out: the held-out family must be unseen in the extra data too
            e = e[[family(Composition(f)) != drop_family for f in e.index]]
        y = pd.concat([y, e])
    return X.loc[y.index].values, y.values


VARIANTS = ["piezo only", *EXTRA]
rows = []
formulas = P.index.values
for rep in range(5):
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(formulas)):
        trf, tef = formulas[tr], formulas[te]
        for v in VARIANTS:
            Xtr, ytr = train_set(trf, tef, v)
            p = lgbm(rep).fit(Xtr, ytr).predict(X.loc[tef].values)
            rows.append(dict(split="formula-grouped", rep=rep, fold=k, variant=v, n_train=len(ytr),
                             **metrics(P.loc[tef, "y"].values, p)))
fams = [f for f, n in P.family.value_counts().items() if n >= 10 and f != "other"]
for fam in fams:
    tef = P.index[P.family == fam].values; trf = P.index[P.family != fam].values
    for v in VARIANTS:
        Xtr, ytr = train_set(trf, tef, v, drop_family=fam)
        p = lgbm(0).fit(Xtr, ytr).predict(X.loc[tef].values)
        rows.append(dict(split=f"LOFO:{fam}", rep=0, fold=0, variant=v, n_train=len(ytr),
                         **metrics(P.loc[tef, "y"].values, p)))
M = pd.DataFrame(rows)
M.to_csv(OUT / "tc_augment_metrics.csv", index=False)

fg = M[M.split == "formula-grouped"]
say("\nformula-grouped CV, 5 repeats x 5 folds (mean ± sd over the 25 folds):")
say(fg.groupby("variant")[["R2", "MAE", "Spearman", "n_train"]].agg(["mean", "std"]).round(3).to_string())
base = fg[fg.variant == "piezo only"].sort_values(["rep", "fold"])
for v in VARIANTS[1:]:
    o = fg[fg.variant == v].sort_values(["rep", "fold"])
    dm = o.MAE.values - base.MAE.values
    say(f"  {v}: ΔMAE = {dm.mean():+.1f} K (corrected resampled t-test p = {corrected_ttest(dm):.3g}; "
        f"lower MAE in {(dm < 0).sum()}/25 folds, repeat means {np.round(dm.reshape(5, 5).mean(1), 1).tolist()}); "
        f"ΔR2 = {(o.R2.values - base.R2.values).mean():+.3f}")
lo = M[M.split.str.startswith("LOFO")]
say("\nleave-one-family-out R2:")
say(lo.pivot_table(index="split", columns="variant", values="R2").round(3).to_string())
say(lo.groupby("variant").R2.median().round(3).to_string())
(OUT / "tc_augment_summary.txt").write_text("\n".join(LOG))

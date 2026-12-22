"""Workflow ablation: how much does each stage of the curation workflow improve ML models?

Training data are built in five cumulative stages from the same piezoelectric database:
  S0 as released   compound name parsed directly by pymatgen; all records, no flags or filters
  S0b (d33 only)   S0 restricted to bulk samples with the same morphology tags as S1: a control that
                   separates the gain of the rule resolver from that of the bulk-only restriction
  S1 + rules       name-to-formula rule resolver; bulk-only d33 (morphology tags)
  S2 + local LLM   extractive language-model step for names the rules cannot resolve
  S3 + flags       exact duplicates and severely flagged records removed (ml_ready)
  S4 + filters     chemistry / charge-balance filter, literature echoes collapsed, per-composition outliers

All stages are evaluated on the SAME held-out compositions: per-composition medians of the S4 data,
5-fold grouped by composition, 5 repeats; stages are compared with the corrected resampled
t-test of Nadeau & Bengio over the 25 folds. A test composition is removed from the training data of
every stage (matched on its normalised fractional composition), so no stage sees it.
Model: LightGBM on Magpie descriptors with the default setting of baselines.py.

Run:  ../.venv/bin/python ablation.py
Out:  results/ablation_folds.csv, results/ablation_summary.csv, results/ablation_summary.txt
"""
import warnings
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score

import baselines as B

warnings.filterwarnings("ignore")
MASTER = B.HERE.parent / "curation" / "output" / "master_curated.csv"
ML = B.HERE.parent / "curation" / "output" / "ml_ready.csv"
STAGES = ["S0", "S0b", "S1", "S2", "S3", "S4"]
LABEL = {"S0": "As released (direct parsing)", "S0b": "As released, bulk samples only (control)",
         "S1": "+ rule-based resolver",
         "S2": "+ extractive local LLM", "S3": "+ duplicate and flag removal",
         "S4": "+ chemistry, echo and outlier filters"}
REPEATS = 5


def comp_key(c):
    try:
        f = c.fractional_composition
        return " ".join(f"{e}{f[e]:.3f}" for e in sorted(str(x) for x in f.elements))
    except Exception:
        return None


def safe_comp(s):
    try:
        c = Composition(str(s))
        if len(c.elements) == 0 or c.num_atoms <= 0:
            return None
        return c
    except Exception:
        return None


def build_stages(tname):
    prop, spec, tf, _, _ = B.TARGETS[tname]
    m = pd.read_csv(MASTER, low_memory=False)
    m = m[(m.property == prop) & (pd.to_numeric(m.value, errors="coerce") > 0)].copy()
    m["value"] = m.value.astype(float)
    recovered = m["flags"].fillna("").str.contains("specifier_from_sentence")
    out = {}

    # S0: what a user gets by parsing the released compound names directly
    s0 = m[(m.specifier == spec) & ~recovered].copy()
    s0["comp"] = s0.name_raw.map(safe_comp)
    out["S0"] = s0[s0.comp.notna()]
    if tname == "d33":  # control: same bulk-only restriction as S1, without the resolver
        out["S0b"] = out["S0"][~out["S0"].morphology.isin(["film", "composite"])]

    # S1/S2: rule resolver (+ LLM); morphology tags allow a bulk-only d33
    s = m[m.specifier == spec].copy()
    if tname == "d33":
        s = s[~s.morphology.isin(["film", "composite"])]
    s1 = s[s.source == "rules"].copy()
    s2 = s[s.source.isin(["rules", "llm_span"])].copy()
    for x in (s1, s2):
        x["comp"] = x.formula_final.map(safe_comp)
    out["S1"], out["S2"] = s1[s1.comp.notna()], s2[s2.comp.notna()]

    # S3/S4: the modelling set of the workflow, before and after the filters
    d = B.load()
    out["S3"] = B.select_records(d, tname, clean=False, verbose=False)
    out["S4"] = B.select_records(d, tname, clean=True, verbose=False)

    agg = {}
    for k, r in out.items():
        r = r.copy()
        r["y"] = tf(r.value.astype(float))
        r["key"] = r.comp.map(comp_key)
        r["formula"] = r.comp.map(lambda c: c.alphabetical_formula)
        r = r[r.key.notna() & np.isfinite(r.y)]
        a = r.groupby("key").agg(y=("y", "median"), formula=("formula", "first"), n=("y", "size")).reset_index()
        agg[k] = (a, len(r))
    return agg


def run(tname):
    agg = build_stages(tname)
    test_pool = agg["S4"][0]
    feats = B.featurize(sorted(set().union(*[set(a.formula) for a, _ in agg.values()])))
    rows = []
    for rep in range(REPEATS):
        kf = KFold(5, shuffle=True, random_state=rep)
        for fold, (_, te) in enumerate(kf.split(test_pool)):
            test = test_pool.iloc[te]
            tkeys = set(test.key)
            Xte = feats.loc[test.formula].values
            for st in [s for s in STAGES if s in agg]:
                a = agg[st][0]
                tr = a[~a.key.isin(tkeys)]
                p = B.fit_predict("lgb", feats.loc[tr.formula].values, tr.y.values, Xte, None, None)
                rows.append(dict(target=tname, stage=st, rep=rep, fold=fold, n_train=len(tr),
                                 MAE=mean_absolute_error(test.y, p), R2=r2_score(test.y, p),
                                 y=list(test.y), p=list(p)))
    return pd.DataFrame(rows), {k: (len(a), n) for k, (a, n) in agg.items()}


def main():
    allf, lines, summ = [], [], []
    for t in B.TARGETS:
        f, sizes = run(t)
        allf.append(f.drop(columns=["y", "p"]))
        lines.append(f"\n== {t}  (test: {sizes['S4'][0]} compositions, 5-fold x {REPEATS} repeats)")
        base = f[f.stage == "S0"].sort_values(["rep", "fold"])
        prev = base
        for st in [s for s in STAGES if s in sizes]:
            g = f[f.stage == st].sort_values(["rep", "fold"])
            # pooled R2 per repeat (as in the paper), then mean +- sd over repeats
            r2 = [r2_score(np.concatenate(x.y.values), np.concatenate(x.p.values)) for _, x in g.groupby("rep")]
            p0 = B.corrected_ttest(g.MAE.values - base.MAE.values) if st != "S0" else np.nan
            pp = B.corrected_ttest(g.MAE.values - prev.MAE.values) if st != "S0" else np.nan
            rec = dict(target=t, stage=st, label=LABEL[st], train_records=sizes[st][1],
                       train_compositions=sizes[st][0], R2=np.mean(r2), R2_sd=np.std(r2),
                       MAE=g.MAE.mean(), dMAE_vs_S0=g.MAE.mean() - base.MAE.mean(), p_vs_S0=p0,
                       dMAE_vs_prev=g.MAE.mean() - prev.MAE.mean(), p_vs_prev=pp,
                       folds_better_than_S0=int((g.MAE.values < base.MAE.values).sum()))
            summ.append(rec)
            lines.append(f"  {st} {LABEL[st]:40s} rec={sizes[st][1]:5d} comp={sizes[st][0]:5d}  "
                         f"R2={np.mean(r2):.3f}±{np.std(r2):.3f}  MAE={g.MAE.mean():.4g}  "
                         f"dMAE vs S0={rec['dMAE_vs_S0']:+.4g} (p={p0:.2g}, {rec['folds_better_than_S0']}/25)  "
                         f"vs prev={rec['dMAE_vs_prev']:+.4g} (p={pp:.2g})")
            prev = g
    pd.concat(allf).to_csv(B.OUT / "ablation_folds.csv", index=False)
    pd.DataFrame(summ).to_csv(B.OUT / "ablation_summary.csv", index=False)
    txt = "\n".join(lines)
    (B.OUT / "ablation_summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

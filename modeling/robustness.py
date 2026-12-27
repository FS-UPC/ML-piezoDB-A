"""Robustness of the workflow ablation: a filtered baseline and test labels that do not come from stage S4.

Extra training set
  S0c  careful user without the name resolver (M2): released names parsed directly by pymatgen, then the same
       bulk-only restriction, duplicate/flag removal (M1) and chemistry, echo and outlier filters (M3) as S4
Test label sets (a test composition is always removed from the training data of every stage)
  S4         per-composition medians of S4 (the choice of ablation.py)
  S1         per-composition medians of S1: resolved names, no value filtering (favours earlier stages)
  explicit   S4 medians of compositions whose records never use a nominal acronym default
  validated  records of the 300-record validation sample judged correct for compound, value and property
  expert     the subset of 'validated' checked by the human expert
  external   (T_C only) ferroelectric T_C of the Curie/Neel databases labelled by sentence keywords, oxides that
             pass the chemistry filter, from papers that are not in the piezoelectric database
Same folds, model and corrected resampled t-test as ablation.py.

Run:  ../.venv/bin/python robustness.py
Out:  results/robustness_summary.csv, results/robustness_folds.csv, results/robustness_summary.txt
"""
import warnings
import numpy as np, pandas as pd
from pymatgen.core import Composition
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
import ablation as A, baselines as B

warnings.filterwarnings("ignore")
CUR = B.HERE.parent / "curation" / "output"
STAGES = ["S0", "S0c", "S1", "S2", "S3", "S4"]
SEVERE = "implausible_high|zero_or_negative|no_value|TC_K_suspicious_maybe_C"   # as in step3_merge.py
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def alpha(c):
    return c.alphabetical_formula


def med(r):
    r = r[r.key.notna() & np.isfinite(r.y)]
    return r.groupby("key").agg(y=("y", "median"), formula=("formula", "first")).reset_index()


def careful(t):
    """S0c: S4 without module M2."""
    prop, spec, tf, _, _ = B.TARGETS[t]
    m = pd.read_csv(A.MASTER, low_memory=False)
    fl = m["flags"].fillna("")
    m = m[(m.property == prop) & (m.specifier == spec) & ~fl.str.contains("specifier_from_sentence|" + SEVERE)
          & ~m.duplicate.astype(str).eq("True")].copy()
    m["comp"] = m.name_raw.map(A.safe_comp)
    m = m[m.comp.notna()]
    m = m[m.comp.map(lambda c: c.valid)]              # real elements only (PZT is read with a dummy species)
    m["formula"] = m.comp.map(alpha)
    m["value"] = m.value.astype(float); m["family"] = ""
    r = B.select_records(m, t, clean=True, verbose=False)
    r["key"] = r.comp.map(A.comp_key)
    return med(r), len(r)


def label_sets(t, agg):
    prop, spec, tf, _, _ = B.TARGETS[t]
    out = {"S4": agg["S4"][0], "S1": agg["S1"][0]}
    d = B.load(); r = B.select_records(d, t, clean=True, verbose=False)
    r["key"] = r.comp.map(A.comp_key)
    nominal = set(r[r.nominal_assumed.astype(str).eq("True")].key)
    out["explicit"] = med(r[~r.key.isin(nominal)])
    # validated records
    import re
    yn = lambda s: s.fillna("").astype(str).str.strip().str.upper().str[:1]
    S = pd.read_csv(CUR / "validation_sample_filled_all.csv", dtype=str, keep_default_na=False)
    H = pd.read_csv(CUR / "human_check_subset.csv", dtype=str, keep_default_na=False).set_index("record_id")
    ok = pd.Series(True, index=S.index)
    for q in ["compound", "value", "property"]:
        lab = yn(S[f"CHECK_{q}_ok(Y/N)"]); h = S.record_id.map(yn(H[f"HUMAN_{q}_ok(Y/N)"])).fillna("")
        ok &= lab.where(h == "", h).eq("Y")
    good = S[ok]
    v = d[d.record_id.isin(good.record_id) & (d.property == prop) & (d.specifier == spec) & (d.value > 0)].copy()
    if t == "d33":
        v = v[~v.morphology.isin(["film", "composite"])]
    v["y"] = tf(v.value.astype(float)); v["key"] = v.comp.map(A.comp_key)
    out["validated"] = med(v); out["expert"] = med(v[v.record_id.isin(H.index)])
    if t == "TC":
        T = pd.read_csv(B.HERE.parent / "other_dbs/output/tc_all.csv", low_memory=False)
        T["flags"] = T["flags"].fillna("")
        pdoi = set(T[T.db == "piezo2026"].doi)
        m = pd.read_csv(A.MASTER, usecols=["doi"]); pdoi |= set(m.doi.astype(str).str.lower().str.strip())
        C = T[T.db.isin(["curie2018", "curie2025"]) & (T.property == "TC") & (T.kind == "ferroelectric") & T.formula.notna()
              & ~T.duplicate.astype(bool) & ~T["flags"].str.contains("implausible") & T.value.between(1, 2500)
              & ~T.doi.isin(pdoi)].copy()
        C["comp"] = C.formula.map(Composition)
        C = C[C.comp.map(lambda c: "O" in {str(e) for e in c.elements} and B.chem_filter(c) == "")]
        C["y"] = C.value.astype(float); C["formula"] = C.comp.map(alpha); C["key"] = C.comp.map(A.comp_key)
        out["external"] = med(C)
    return out


def main():
    rows, summ = [], []
    for t in ["d33", "TC"]:
        agg = A.build_stages(t); agg["S0c"] = careful(t)
        sets = label_sets(t, agg)
        feats = B.featurize(sorted(set().union(*[set(a.formula) for a, _ in agg.values()], *[set(s.formula) for s in sets.values()])))
        say(f"\n== {t}  S0c: {agg['S0c'][1]} records, {len(agg['S0c'][0])} compositions")
        for name, pool in sets.items():
            say(f"  test labels '{name}': {len(pool)} compositions")
            if len(pool) < 25:
                say("    too few, skipped"); continue
            f = []
            for rep in range(5):
                for k, (_, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(pool)):
                    test = pool.iloc[te]; Xte = feats.loc[test.formula].values
                    for st in STAGES:
                        a = agg[st][0]; tr = a[~a.key.isin(set(test.key))]
                        p = B.fit_predict("lgb", feats.loc[tr.formula].values, tr.y.values, Xte, None, None)
                        f.append(dict(target=t, labels=name, stage=st, rep=rep, fold=k,
                                      MAE=mean_absolute_error(test.y, p), y=list(test.y), p=list(p)))
            f = pd.DataFrame(f); rows.append(f.drop(columns=["y", "p"]))
            g = {st: f[f.stage == st].sort_values(["rep", "fold"]) for st in STAGES}
            for st in STAGES:
                r2 = [r2_score(np.concatenate(x.y.values), np.concatenate(x.p.values)) for _, x in g[st].groupby("rep")]
                rec = dict(target=t, labels=name, n_test=len(pool), stage=st, R2=np.mean(r2), R2_sd=np.std(r2), MAE=g[st].MAE.mean())
                for ref in ["S0", "S0c"]:
                    dm = g[st].MAE.values - g[ref].MAE.values
                    rec[f"dMAE%_vs_{ref}"] = 100 * dm.mean() / g[ref].MAE.mean()
                    rec[f"p_vs_{ref}"] = B.corrected_ttest(dm); rec[f"better_{ref}"] = int((dm < 0).sum())
                summ.append(rec)
                say(f"    {st:4s} R2={rec['R2']:+.3f}±{rec['R2_sd']:.3f} MAE={rec['MAE']:.4g}  vs S0 {rec['dMAE%_vs_S0']:+.1f}% "
                    f"(p={rec['p_vs_S0']:.2g}, {rec['better_S0']}/25)  vs S0c {rec['dMAE%_vs_S0c']:+.1f}% (p={rec['p_vs_S0c']:.2g}, {rec['better_S0c']}/25)")
    # what direct parsing really recovers
    m = pd.read_csv(A.MASTER, low_memory=False); u = m[~m.duplicate.astype(str).eq("True")]
    k0 = u.name_raw.map(A.safe_comp).map(lambda c: A.comp_key(c) if c is not None else None)
    k1 = u.formula_final.map(lambda x: A.comp_key(Composition(x)) if isinstance(x, str) else None)
    say(f"\ndirect parsing: a formula for {k0.notna().mean():.1%} of {len(u)} unique records; "
        f"the same composition as the resolver for {((k0 == k1) & k0.notna()).mean():.1%}")
    pd.concat(rows).to_csv(B.OUT / "robustness_folds.csv", index=False)
    pd.DataFrame(summ).to_csv(B.OUT / "robustness_summary.csv", index=False)
    (B.OUT / "robustness_summary.txt").write_text("\n".join(LOG) + "\n")


def table():
    """Rows of the robustness table of Paper A, from the saved summary."""
    import os
    from pathlib import Path
    s = pd.read_csv(B.OUT / "robustness_summary.csv").set_index(["target", "labels", "stage"])
    name = {"S4": "S4 medians (main)", "S1": "S1 medians, unfiltered", "explicit": "Explicit compositions",
            "validated": "Validated records", "external": "Independent papers"}
    num = lambda v: f"{v:.2f}".replace("-", "$-$")
    chg = lambda r, ref: (f"{r['dMAE%_vs_' + ref]:+.0f}".replace("-", "$-$") + "\\%"
                          + ("$^{*}$" if r["p_vs_" + ref] < 0.05 else ""))
    out = []
    for t, lab in [("d33", "$\\log_{10} d_{33}$"), ("TC", "$T_C$")]:
        if out:
            out.append("\\midrule")
        for k, nm in name.items():
            if (t, k, "S4") in s.index:
                r = s.loc[(t, k, "S4")]
                out.append(" & ".join([lab, nm, f"{int(r.n_test)}", *[num(s.loc[(t, k, st), "R2"]) for st in ("S0", "S0c", "S4")],
                                       chg(r, "S0"), chg(r, "S0c")]) + " \\\\"); lab = ""
    d = Path(os.environ.get("PAPER_A_DIR", B.HERE.parent / "article-A/latex/article")) / "tables"
    d.mkdir(parents=True, exist_ok=True); (d / "robustness_rows.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    import sys
    if "--table" not in sys.argv:   # --table: only rewrite the table rows from the saved summary
        main()
    table()

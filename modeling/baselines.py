"""Article 1 baselines: composition -> property on the curated ChemDataExtractor dataset.

Models : mean predictor, kNN on element fractions, LightGBM on Magpie descriptors.
Splits : record-random (leaky), DOI-grouped, formula-grouped, leave-family-out, time split.
Targets: log10 d33 (bulk: ceramic/crystal/unspecified), TC (K), plus kp, Pr, Ec, Qm (formula-grouped only).

Run:  ../.venv/bin/python baselines.py
Out:  results/baselines_metrics.csv, results/noise_floor.csv, results/*.png, features cache
"""
import warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.model_selection import KFold, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr
import lightgbm as lgb

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
DATA = HERE.parent / "curation" / "output" / "ml_ready.csv"
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
SEED = 0

# ---------------------------------------------------------------- targets
TARGETS = {
    # name: (property, specifier, transform, inverse, label)
    "d33": ("dij", "d33", np.log10, lambda y: 10 ** y, "log10 d33 (pC/N)"),
    "TC":  ("TC", "TC", lambda y: y, lambda y: y, "TC (K)"),
    "kp":  ("k", "kp", lambda y: y, lambda y: y, "kp"),
    "Pr":  ("P", "Pr", lambda y: y, lambda y: y, "Pr (uC/cm2)"),
    "Ec":  ("Ec", "Ec", np.log10, lambda y: 10 ** y, "log10 Ec (kV/cm)"),
    "Qm":  ("Qm", "Qm", np.log10, lambda y: 10 ** y, "log10 Qm"),
}
MAIN = ["d33", "TC"]


def family(comp: Composition) -> str:
    el = {str(e): comp.get_atomic_fraction(e) for e in comp.elements}
    has = lambda *xs: all(x in el for x in xs)
    if "Pb" in el:
        if has("Zr", "Ti") and not any(x in el for x in ("Mg", "Zn", "Ni", "In", "Sc", "Yb")):
            return "PZT"
        if any(x in el for x in ("Mg", "Zn", "Ni", "In", "Sc", "Yb")) or has("Pb", "Nb"):
            return "Pb-relaxor-PT"
        return "Pb-other"
    if has("K", "Na", "Nb") or has("K", "Nb") or has("Na", "Nb") and "Bi" not in el:
        return "KNN/alkali-niobate"
    if has("Bi", "Na", "Ti") or has("Bi", "K", "Ti"):
        return "BNT/BKT"
    if has("Bi", "Fe"):
        return "BiFeO3"
    if "Bi" in el and "O" in el and comp["Bi"] >= 2:
        return "Bi-layered"
    if has("Ba", "Ti"):
        return "BaTiO3-based"
    if any(set(el) <= s for s in ({"Zn", "O", "Mg", "Cd", "Co", "Mn", "Al", "Ga", "V"},
                                  {"Al", "N", "Sc", "Ga", "B", "Y", "Mg", "Hf", "Zr"})):
        return "wurtzite"
    if "Li" in el and ("Nb" in el or "Ta" in el):
        return "LiNbO3/LiTaO3"
    return "other"


def load():
    d = pd.read_csv(DATA)
    d = d[d.formula_final.notna()]
    d["comp"] = d.formula_final.map(lambda f: Composition(f))
    d["formula"] = d.comp.map(lambda c: c.alphabetical_formula)
    d["family"] = d.comp.map(family)
    return d


def featurize(formulas):
    cache = OUT / "magpie_features.parquet"
    have = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()
    need = sorted(set(formulas) - set(have.index))
    if need:
        from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital
        from matminer.featurizers.base import MultipleFeaturizer
        mf = MultipleFeaturizer([ElementProperty.from_preset("magpie"), Stoichiometry(),
                                 ValenceOrbital(props=["frac"])])
        df = pd.DataFrame({"composition": [Composition(f) for f in need]}, index=need)
        df = mf.featurize_dataframe(df, "composition", ignore_errors=True, pbar=False)
        new = df.drop(columns="composition").astype(float)
        have = pd.concat([have, new])
        have.to_parquet(cache)
    return have.loc[list(formulas)]


def frac_vectors(formulas):
    rows = []
    for f in formulas:
        c = Composition(f)
        rows.append({str(e): c.get_atomic_fraction(e) for e in c.elements})
    return pd.DataFrame(rows, index=list(formulas)).fillna(0.0)


# ---------------------------------------------------------------- models
def models():
    return {
        "mean": None,
        "kNN-composition": "knn",
        "LightGBM-Magpie": "lgb",
    }


def fit_predict(kind, Xtr, ytr, Xte, Ftr, Fte):
    if kind is None:
        return np.full(len(Xte), np.mean(ytr))
    if kind == "knn":
        cols = sorted(set(Ftr.columns) | set(Fte.columns))
        a = Ftr.reindex(columns=cols, fill_value=0).values
        b = Fte.reindex(columns=cols, fill_value=0).values
        k = min(5, len(a))
        return KNeighborsRegressor(n_neighbors=k, weights="distance").fit(a, ytr).predict(b)
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=5,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                          random_state=SEED, verbose=-1)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), R2=r2_score(y, p),
                Spearman=spearmanr(y, p).statistic, n_test=len(y))


# ---------------------------------------------------------------- split schemes
def run_scheme(name, frame, X, F, splits, rows, tname, store_pred=False):
    for mname, kind in models().items():
        ys, ps, idx = [], [], []
        for tr, te in splits:
            p = fit_predict(kind, X.iloc[tr].values, frame.y.values[tr], X.iloc[te].values,
                            F.iloc[tr], F.iloc[te])
            ys.append(frame.y.values[te]); ps.append(p); idx.append(te)
        y, p = np.concatenate(ys), np.concatenate(ps)
        rows.append(dict(target=tname, split=name, model=mname, **metrics(y, p)))
        if store_pred and mname == "LightGBM-Magpie":
            pr = frame.iloc[np.concatenate(idx)].copy(); pr["pred"] = p
            pr.to_csv(OUT / f"pred_{tname}_{name.split(':')[0].replace(' ','_')}_{frame.attrs.get('variant','')}.csv", index=False)


ANIONS = {"O", "N", "F", "S", "Se", "Te", "Cl", "Br", "I", "P", "As"}
MAGNETIC = {"Mn", "Fe", "Co", "Ni", "Cr", "Gd", "Tb", "Dy", "Sm", "Nd", "Er", "Ho", "Cu", "V"}
OUTLIER_FLOOR = {"d33": 0.3, "TC": 150.0, "kp": 0.15, "Pr": 15.0, "Ec": 0.3, "Qm": 0.4}


from itertools import product
from pymatgen.core import Element


def corrected_ttest(diff, n_test_over_n_train=0.25):
    """Two-sided corrected resampled t-test (Nadeau & Bengio 2003) for paired differences over the
    folds of repeated k-fold CV; the variance is inflated by n_test/n_train to account for overlapping
    training sets (0.25 for 5-fold)."""
    from scipy import stats
    d = np.asarray(diff, float); J = len(d); v = d.var(ddof=1)
    if v == 0:
        return np.nan
    t = d.mean() / np.sqrt((1 / J + n_test_over_n_train) * v)
    return float(2 * stats.t.sf(abs(t), J - 1))


def charge_balanced(c: Composition, tol=0.08):
    """Can common oxidation states make the formula (nearly) neutral? Catches truncated parses
    such as Ba0.6Ti0.4O3 (BST with Sr lost) or O-deficient garbage."""
    amt = c.get_el_amt_dict()
    opts = []
    for e in amt:
        el = Element(e)
        ox = el.common_oxidation_states or el.oxidation_states or (0,)
        if e in ("Mn", "Fe", "Co", "Cr", "Ce", "Pr", "Tb", "Eu", "Cu", "V", "Ni", "Bi", "Sb", "Nb", "Ti", "W", "Mo"):
            ox = tuple(sorted(set(ox) | set(el.oxidation_states) & set(range(-3, 8))))
        opts.append([(o * amt[e]) for o in ox])
    if len(opts) > 9:
        return True
    scale = sum(abs(v) for v in amt.values())
    pos = sum(amt[e] for e in amt if e not in ANIONS)
    for combo in product(*opts):
        if abs(sum(combo)) <= tol * max(pos, 1) * 2:
            return True
    return False


def chem_filter(c: Composition):
    """Return a reason string if the compound cannot be a piezo/ferroelectric host, else ''."""
    el = {str(e) for e in c.elements}
    if len(el) == 1:
        return "element"
    if not el & ANIONS and "C" not in el:
        return "no_anion"          # intermetallics: magnetic Curie points, alloys
    cations = el - ANIONS - {"H", "C"}
    if cations and cations <= MAGNETIC:
        return "magnetic_only"     # Mn3O4, Cr2O3, ...: magnetic ordering temperatures
    if el & ANIONS and not el & {"C", "H"} and not charge_balanced(c):
        return "not_charge_balanced"
    return ""


def robust_outliers(r, tname):
    """Records far from the median of independent reports of the same formula (>=3 DOIs)."""
    out = pd.Series(False, index=r.index)
    for f, g in r.groupby("formula"):
        if g.doi.nunique() < 3:
            continue
        med = g.y.median(); mad = 1.4826 * np.median(np.abs(g.y - med))
        thr = max(3 * mad, OUTLIER_FLOOR[tname])
        out[g.index] = np.abs(g.y - med) > thr
    return out


def select_records(d, tname, clean=False, verbose=True):
    prop, spec, tf, inv, label = TARGETS[tname]
    r = d[(d.property == prop) & (d.specifier == spec) & (d.value > 0)].copy()
    if tname == "d33":  # bulk only: films / composites have clamped or different physics
        r = r[~r.morphology.isin(["film", "composite"])]
    r["y"] = tf(r.value.astype(float))
    if clean:
        n0 = len(r)
        r["chem"] = r.comp.map(chem_filter)
        drop_chem = r.chem != ""
        if verbose:
            print(f"  [{tname} clean] chem reasons:", r.chem[drop_chem].value_counts().to_dict())
        r = r[~drop_chem]
        # literature echo: the same value for the same formula quoted by many papers -> keep one copy
        r = r.sort_values("year").drop_duplicates(["formula", "value"], keep="first")
        n1 = len(r)
        ol = robust_outliers(r, tname)
        r = r[~ol]
        if verbose:
            print(f"  [{tname} clean] {n0} -> chem {int(drop_chem.sum())} dropped, echo {n0-int(drop_chem.sum())-n1} dropped, "
                  f"outliers {int(ol.sum())} dropped -> {len(r)}")
    return r


def per_target(d, tname, rows, noise_rows, full=True, clean=False):
    prop, spec, tf, inv, label = TARGETS[tname]
    r = select_records(d, tname, clean)

    # noise floor: spread of independent reports (different DOIs) for the same formula
    g = r.groupby("formula")
    multi = g.filter(lambda x: x.doi.nunique() >= 2)
    if len(multi):
        dev = multi.groupby("formula").y.transform(lambda v: np.abs(v - v.median()))
        noise_rows.append(dict(target=tname, n_formulas_multi=multi.formula.nunique(),
                               n_records=len(multi), MAD_to_formula_median=float(dev.mean()),
                               label=label))

    # ---- record level (leaky vs DOI-grouped)
    Xr = featurize(r.formula); Fr = frac_vectors(r.formula)
    Xr.index = Fr.index = range(len(r)); r = r.reset_index(drop=True)
    if full:
        kf = list(KFold(5, shuffle=True, random_state=SEED).split(r))
        run_scheme("record-random (leaky)", r, Xr, Fr, kf, rows, tname)
        gk = list(GroupKFold(5).split(r, groups=r.doi))
        run_scheme("record DOI-grouped", r, Xr, Fr, gk, rows, tname)

    # ---- formula level (median over records)
    a = r.groupby("formula").agg(y=("y", "median"), n=("y", "size"), family=("family", "first"),
                                 first_year=("year", "min"), n_doi=("doi", "nunique")).reset_index()
    Xa = featurize(a.formula); Fa = frac_vectors(a.formula)
    Xa.index = Fa.index = range(len(a))
    a.attrs["variant"] = "clean" if clean else "raw"
    kf = list(KFold(5, shuffle=True, random_state=SEED).split(a))
    run_scheme("formula-grouped", a, Xa, Fa, kf, rows, tname, store_pred=True)
    if not full:
        return a

    # leave-one-family-out
    fams = [f for f, n in a.family.value_counts().items() if n >= 10 and f != "other"]
    for fam in fams:
        te = np.where(a.family == fam)[0]; tr = np.where(a.family != fam)[0]
        run_scheme(f"LOFO:{fam}", a, Xa, Fa, [(tr, te)], rows, tname)

    # time split: formulas first reported <=2018 -> predict formulas first reported >=2020
    ok = a.first_year.notna()
    tr = np.where(ok & (a.first_year <= 2018))[0]; te = np.where(ok & (a.first_year >= 2020))[0]
    if len(te) > 10:
        run_scheme("time: <=2018 -> >=2020", a, Xa, Fa, [(tr, te)], rows, tname, store_pred=True)
    return a


def main():
    d = load()
    allrows, allnoise, summ = [], [], {}
    for variant in ("raw", "clean"):
        for t in TARGETS:
            rows, noise = [], []
            a = per_target(d, t, rows, noise, full=t in MAIN, clean=variant == "clean")
            for x in rows + noise:
                x["data"] = variant
            allrows += rows; allnoise += noise
            summ[f"{t}_{variant}"] = dict(n_formulas=len(a), families=a.family.value_counts().to_dict())
            print(f"{t} [{variant}]: {len(a)} formulas")
    rows, noise = allrows, allnoise
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "baselines_metrics.csv", index=False)
    pd.DataFrame(noise).to_csv(OUT / "noise_floor.csv", index=False)
    (OUT / "target_summary.json").write_text(json.dumps(summ, indent=1))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(m.round(3).to_string(index=False))
    print(pd.DataFrame(noise).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Compare an LLM-generated database (NEMAD; Itani, Zhang & Zang, Nat. Commun. 16, 9415, 2025)
with the rule-based ChemDataExtractor (CDE) Curie/Neel databases and the piezo database.

NEMAD is released per composition: each formula has a mean T_C (FM_with_curie.csv) or T_N
(AFM_with_Neel.csv). There are no DOIs or sentences, so only per-formula comparisons are possible.

Outputs (other_dbs/output/):
    nemad_summary.txt             coverage, agreement, ferroelectric contamination
    nemad_agreement.csv           one row per (pair, property, formula)
    nemad_fe_contamination.csv    NEMAD "ferromagnetic" T_C that match a ferroelectric T_C
Run from other_dbs/:  ../.venv/bin/python nemad_compare.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from pymatgen.core import Composition

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
NEMAD = next((HERE.parent / "data_external").glob("nemad_zip/*/Dataset"))
rng = np.random.default_rng(0)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def key(f):
    """composition key insensitive to formula-unit scaling and element order"""
    try:
        c = Composition(str(f).replace(" ", ""))
        if not c.is_element and len(c) == 0:
            return None
        fr = c.fractional_composition
        return " ".join(f"{el}{fr[el]:.3f}" for el in sorted(fr.elements, key=lambda e: e.symbol))
    except Exception:
        return None


def boot_ci(x, n=2000):
    x = np.asarray(x)
    m = [np.median(rng.choice(x, len(x))) for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


# ---------------------------------------------------------------- load
fm = pd.read_csv(NEMAD / "FM_with_curie.csv", usecols=["Normalized_Composition", "Mean_TC_K"])
afm = pd.read_csv(NEMAD / "AFM_with_Neel.csv", usecols=["Normalized_Composition", "Mean_TN_K"])
fm["key"] = fm.Normalized_Composition.map(key)
afm["key"] = afm.Normalized_Composition.map(key)
nem = {"TC": fm.dropna(subset=["key"]).groupby("key").Mean_TC_K.mean(),
       "TN": afm.dropna(subset=["key"]).groupby("key").Mean_TN_K.mean()}
say(f"NEMAD: {len(fm)} FM rows -> {len(nem['TC'])} compositions with T_C; "
    f"{len(afm)} AFM rows -> {len(nem['TN'])} compositions with T_N")

T = pd.read_csv(OUT / "tc_all.csv", low_memory=False)
T["flags"] = T["flags"].fillna("")
T = T[T.formula.notna() & ~T.duplicate.astype(bool)
      & ~T["flags"].str.contains("implausible|zero_or_negative|no_value")
      & T.value.between(1, 2500)].copy()
kmap = {f: key(f) for f in T.formula.unique()}
T["key"] = T.formula.map(kmap)
T = T.dropna(subset=["key"])
FE = {"ferroelectric", "ferroelectric_likely"}
MAG = {"magnetic", "magnetic_likely"}

# ---------------------------------------------------------------- agreement
rows = []
say("\n[per-composition agreement with NEMAD]  (|difference| of medians, K)")
say(f"{'database':10s} {'prop':4s} {'scope':8s} {'n':>5s} {'median':>7s} {'ci95':>9s} {'<=25K':>6s} {'<=100K':>6s}")
for db in ["curie2018", "curie2025", "piezo2026"]:
    for prop in ["TC", "TN"]:
        for scope, kinds in [("magnetic", MAG), ("all", None)]:
            d = T[(T.db == db) & (T.property == prop)]
            if kinds is not None:
                d = d[d.kind.isin(kinds)]
            med = d.groupby("key").value.median()
            common = med.index.intersection(nem[prop].index)
            if len(common) < 10:
                continue
            diff = (med[common] - nem[prop][common]).abs()
            lo, hi = boot_ci(diff)
            say(f"{db:10s} {prop:4s} {scope:8s} {len(common):5d} {diff.median():7.1f} {lo:4.0f}-{hi:<4.0f} "
                f"{(diff <= 25).mean():6.2f} {(diff <= 100).mean():6.2f}")
            rows += [dict(pair=f"{db}~nemad", property=prop, scope=scope, key=k, cde=med[k],
                          nemad=nem[prop][k], absdiff=diff[k]) for k in common]
A = pd.DataFrame(rows)
A.to_csv(OUT / "nemad_agreement.csv", index=False)

# reference: the two CDE Curie databases against each other, same key definition
c18 = T[(T.db == "curie2018") & (T.property == "TC") & T.kind.isin(MAG)].groupby("key").value.median()
c25 = T[(T.db == "curie2025") & (T.property == "TC") & T.kind.isin(MAG)].groupby("key").value.median()
cc = c18.index.intersection(c25.index)
d = (c18[cc] - c25[cc]).abs()
say(f"reference curie2018~curie2025 TC magnetic: n={len(cc)} median {d.median():.1f} K, "
    f"<=25K {(d <= 25).mean():.2f}, <=100K {(d <= 100).mean():.2f}")

# three-way: where all three agree / where NEMAD is the outlier
tri = pd.concat([c18.rename("c18"), c25.rename("c25"), nem["TC"].rename("nemad")], axis=1).dropna()
if len(tri):
    cde_agree = (tri.c18 - tri.c25).abs() <= 25
    nem_off = ((tri.nemad - tri[["c18", "c25"]].mean(axis=1)).abs() > 100)
    say(f"three-way TC overlap: {len(tri)} compositions; CDE pair agree within 25 K: {cde_agree.mean():.2f}; "
        f"of those, NEMAD differs by >100 K: {(nem_off & cde_agree).sum()} ({(nem_off & cde_agree).sum() / max(cde_agree.sum(), 1):.2%})")

# coverage
say("\n[coverage] compositions with T_C (magnetic kinds for CDE)")
cov = {"nemad": set(nem["TC"].index), "curie2018": set(c18.index), "curie2025": set(c25.index)}
for k, s in cov.items():
    say(f"  {k:10s} {len(s):6d}")
union_cde = cov["curie2018"] | cov["curie2025"]
say(f"  NEMAD-only {len(cov['nemad'] - union_cde)}; CDE-only {len(union_cde - cov['nemad'])}; "
    f"shared {len(cov['nemad'] & union_cde)}")

# ---------------------------------------------------------------- ferroelectric contamination
fe = T[(T.property == "TC") & T.kind.isin({"ferroelectric"})].groupby("key").value.median()
fe_proto = ["BaTiO3", "PbTiO3", "KNbO3", "LiNbO3", "LiTaO3", "NaNbO3", "SrBi2Ta2O9", "Bi4Ti3O12",
            "PbZr0.52Ti0.48O3", "Bi0.5Na0.5TiO3", "BaZrO3", "K0.5Na0.5NbO3", "PbZrO3", "BiScO3", "SrTiO3"]
pk = {p: key(p) for p in fe_proto}
hits = [dict(formula=p, nemad_TC=nem["TC"][k], cde_ferroelectric_TC=fe.get(k, np.nan))
        for p, k in pk.items() if k in nem["TC"].index]
say(f"\n[ferroelectric contamination] textbook ferroelectric/dielectric prototypes listed as FM in NEMAD: "
    f"{len(hits)}/{len(fe_proto)}")
for h in hits:
    say(f"  {h['formula']:18s} NEMAD T_C {h['nemad_TC']:7.1f} K   CDE ferroelectric T_C {h['cde_ferroelectric_TC']:7.1f} K")
# systematic: compositions without any magnetic ion whose NEMAD T_C matches a ferroelectric T_C within 25 K
MAGNETIC_IONS = set("Cr Mn Fe Co Ni Cu V Ti Ru Rh Mo Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb U Np Pu".split()) - {"Ti"}
common = fe.index.intersection(nem["TC"].index)
C = pd.DataFrame({"nemad_TC": nem["TC"][common], "fe_TC": fe[common]})
C["absdiff"] = (C.nemad_TC - C.fe_TC).abs()
C["has_magnetic_ion"] = [bool({t.rstrip("0123456789.") for t in k.split()} & MAGNETIC_IONS)
                         for k in C.index]
C.sort_values("absdiff").to_csv(OUT / "nemad_fe_contamination.csv")
say(f"compositions in NEMAD-FM that also carry a ferroelectric T_C in the CDE databases: {len(C)}; "
    f"NEMAD value within 25 K of the ferroelectric one: {(C.absdiff <= 25).sum()}; "
    f"of those without any magnetic ion: {((C.absdiff <= 25) & ~C.has_magnetic_ion).sum()}")
nonmag = [k for k in nem["TC"].index if not ({t.rstrip("0123456789.") for t in k.split()} & MAGNETIC_IONS)]
say(f"NEMAD-FM compositions with no magnetic ion at all (Cr..Cu, 4f, actinides): {len(nonmag)} "
    f"({len(nonmag) / len(nem['TC']):.1%})")

(OUT / "nemad_summary.txt").write_text("\n".join(LOG) + "\n")

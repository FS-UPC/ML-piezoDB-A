"""Feasibility check of three more ChemDataExtractor databases for the audit (Paper A) and for Paper B.

For each database:
- size;
- how many compound names our resolver turns into exact formulas;
- overlap with the piezo database's compositions;
- cross-database agreement for shared (composition, property) pairs.

Run: ../.venv/bin/python -I feasibility.py   (writes feasibility_report.txt and overlap_*.csv)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from pymatgen.core import Composition

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "curation"), str(ROOT / "modeling")]
from resolver import resolve          # noqa: E402
from baselines import chem_filter    # noqa: E402

OUT = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)


def alpha(f):
    try:
        return Composition(f).alphabetical_formula
    except Exception:
        return None


def resolve_names(names):
    """names: iterable of str -> DataFrame(name, level, formula)"""
    rows = []
    for n in pd.unique(pd.Series(list(names)).dropna().astype(str)):
        try:
            r = resolve(n)
            rows.append((n, r["level"], alpha(r["formula"]) if r["level"] == "exact" and r["formula"] else None))
        except Exception:
            rows.append((n, "error", None))
    return pd.DataFrame(rows, columns=["name", "level", "formula"]).set_index("name")


def first_name(x):
    try:
        v = json.loads(x)
        return v[0] if isinstance(v, list) and v else x
    except Exception:
        return x


def summarise(tag, d, name_col, R):
    d = d.join(R, on=name_col)
    say(f"\n===== {tag}: {len(d)} records, {d[name_col].nunique()} unique names, {d.doi.nunique()} DOIs")
    say("  resolution levels (records):", d.level.value_counts(normalize=True).round(3).to_dict())
    ex = d[d.level == "exact"]
    say(f"  exact: {len(ex)} records ({len(ex)/len(d):.1%}), {ex.formula.nunique()} unique formulas")
    return d


# ---------------------------------------------------------------- piezo reference
P = pd.read_csv(ROOT / "curation" / "output" / "ml_ready.csv")
P["formula"] = P.formula_final.map(alpha)
P = P[P.formula.notna()]
piezo_formulas = set(P.formula)
ptc = P[P.specifier == "TC"].groupby("formula").value.median()
say(f"piezo ml_ready: {len(P)} records, {len(piezo_formulas)} formulas, TC for {len(ptc)} formulas")


# ---------------------------------------------------------------- dielectric / refractive index 2022
D = pd.read_csv(HERE / "dielectric2022" / "dielectric_db.csv", low_memory=False)
D = D.rename(columns={"DOI": "doi"})
say("\n[dielectric2022] property_type:", D.property_type.value_counts().to_dict())
D["v"] = pd.to_numeric(D.extracted_value, errors="coerce")
R = resolve_names(D.compound)
D = summarise("dielectric2022", D, "compound", R)
eps = D[(D.property_type.astype(str).str.contains("dielectric", case=False)) & (D.level == "exact")]
eps = eps[eps.formula.isin(piezo_formulas)]
say(f"  dielectric-constant records on piezo compositions: {len(eps)} records, {eps.formula.nunique()} formulas")
say("  frequency field filled:", f"{D.measurement_frequency.notna().mean():.1%}",
    "| loss field filled:", f"{D.dielectric_loss.notna().mean():.1%}")
top = eps.groupby("formula").v.agg(["count", "median", "min", "max"]).sort_values("count", ascending=False).head(15)
say(top.round(1).to_string())
eps.to_csv(HERE / "overlap_dielectric_on_piezo.csv", index=False)


# ---------------------------------------------------------------- Curie/Néel 2018
C18 = pd.read_csv(HERE / "curie2018/magneticmaterialsdatabase/database/csv/phase_transitions.csv", low_memory=False)
C18 = C18.rename(columns={"DOI": "doi"})
C18["name"] = C18.Names.map(first_name)
C18["v"] = pd.to_numeric(C18["Normalised Value"], errors="coerce")
say("\n[curie2018] Type:", C18.Type.value_counts().to_dict(), "| units:", C18["Normalised Units"].value_counts().head(3).to_dict())
R = resolve_names(C18.name)
C18 = summarise("curie2018", C18, "name", R)
C18["kind"] = C18.Type.astype(str)


# ---------------------------------------------------------------- Curie/Néel 2025
C25 = pd.read_csv(HERE / "curie2025" / "curie_neel_2025.csv", low_memory=False)
C25["name"] = C25.names.map(first_name)
C25["v"] = pd.to_numeric(C25.value.astype(str).str.strip("[]").str.split(",").str[0], errors="coerce")
u = C25.units.astype(str)
C25.loc[u.str.startswith("Celsius"), "v"] += 273.15          # the 2025 file keeps degC values as degC
C25.loc[u.str.startswith("(10^-3.0)"), "v"] *= 1e-3
C25.loc[u.str.startswith("(10^-9.0)"), "v"] *= 1e-9
say("\n[curie2025] specifier (top):", C25.specifier.astype(str).value_counts().head(8).to_dict(),
    "| units:", C25.units.astype(str).value_counts().head(4).to_dict())
R = resolve_names(C25.name)
C25 = summarise("curie2025", C25, "name", R)
spec = C25.specifier.astype(str).str.lower()
C25["kind"] = np.where(spec.str.contains("n[eé]el|t_?n\\b|tn\\b", regex=True), "Neel", "Curie")


# ---------------------------------------------------------------- cross-database T_C agreement
def tc_compare(tag, C):
    c = C[(C.level == "exact") & (C.kind.str.startswith("Curie")) & C.v.between(1, 3000)]
    m = c.groupby("formula").v.median()
    shared = sorted(set(m.index) & set(ptc.index))
    say(f"\n[{tag} vs piezo] Curie-type formulas: {len(m)}; shared with piezo TC: {len(shared)}")
    if not shared:
        return
    cmp = pd.DataFrame({"piezo_TC": ptc[shared], f"{tag}_TC": m[shared]})
    cmp["absdiff"] = (cmp.iloc[:, 0] - cmp.iloc[:, 1]).abs()
    cmp["chem"] = [chem_filter(Composition(f)) for f in cmp.index]
    for lab, sub in (("all", cmp), ("ferroic-plausible", cmp[cmp.chem == ""])):
        say(f"  {lab}: n={len(sub)}, median |diff| {sub.absdiff.median():.0f} K, "
            f"within 25 K {np.mean(sub.absdiff <= 25):.0%}, within 100 K {np.mean(sub.absdiff <= 100):.0%}")
    say(cmp.sort_values("absdiff", ascending=False).head(10).round(0).to_string())
    cmp.to_csv(HERE / f"overlap_TC_{tag}_vs_piezo.csv")
    # well-known ferroelectrics: is the ferroelectric T_C even present?
    for f in [alpha(x) for x in ["BaTiO3", "PbTiO3", "KNbO3", "BiFeO3", "LiNbO3", "K0.5Na0.5NbO3", "Na0.5Bi0.5TiO3"]]:
        if f in m.index or f in ptc.index:
            say(f"    {f}: piezo {ptc.get(f, np.nan):.0f} K | {tag} {m.get(f, np.nan):.0f} K "
                f"(n={int((c.formula == f).sum())})")


tc_compare("curie2018", C18)
tc_compare("curie2025", C25)

# overlap 2018 vs 2025 (same property, different tool versions)
a = C18[(C18.level == "exact") & C18.kind.str.startswith("Curie")].groupby("formula").v.median()
b = C25[(C25.level == "exact") & (C25.kind == "Curie")].groupby("formula").v.median()
s = sorted(set(a.index) & set(b.index))
if s:
    dd = (a[s] - b[s]).abs()
    say(f"\n[curie2018 vs curie2025] shared Curie formulas {len(s)}: median |diff| {dd.median():.0f} K, within 25 K {np.mean(dd <= 25):.0%}")

(HERE / "feasibility_report.txt").write_text("\n".join(OUT))


# ---------------------------------------------------------------- independence and added value
def norm_doi(x):
    return str(x).lower().replace("https://doi.org/", "").strip()

pdois = set(P.doi.map(norm_doi))
from baselines import MAGNETIC  # noqa: E402
for tag, C in (("curie2018", C18), ("curie2025", C25)):
    C = C.assign(doi_n=C.doi.map(norm_doi))
    say(f"\n[{tag}] records whose DOI is also in the piezo DB: {C.doi_n.isin(pdois).mean():.1%}")
    c = C[(C.level == "exact") & C.kind.str.startswith("Curie") & C.v.between(1, 3000) & ~C.doi_n.isin(pdois)]
    m = c.groupby("formula").v.median()
    shared = sorted(set(m.index) & set(ptc.index))
    cmp = pd.DataFrame({"p": ptc[shared], "c": m[shared]})
    cmp = cmp[[chem_filter(Composition(f)) == "" for f in cmp.index]]
    dd = (cmp.p - cmp.c).abs()
    say(f"  independent papers only (no shared DOI), ferroic-plausible: n={len(cmp)}, median |diff| {dd.median():.0f} K, "
        f"within 25 K {np.mean(dd <= 25):.0%}, within 100 K {np.mean(dd <= 100):.0%}")
    # new compositions with a Curie temperature and no magnetic element (likely ferroelectric T_C)
    allc = C[(C.level == "exact") & C.kind.str.startswith("Curie") & C.v.between(1, 3000)]
    nonmag = {f for f in allc.formula.unique()
              if f and not ({str(e) for e in Composition(f).elements} & MAGNETIC)
              and "O" in {str(e) for e in Composition(f).elements} and chem_filter(Composition(f)) == ""}
    say(f"  non-magnetic oxide formulas with a Curie T: {len(nonmag)}; not in piezo DB: {len(nonmag - set(ptc.index))}")

(HERE / "feasibility_report.txt").write_text("\n".join(OUT))

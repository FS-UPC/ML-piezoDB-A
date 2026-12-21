"""Clean the three other ChemDataExtractor databases with the same rules as the piezo database.

Inputs : dielectric2022/dielectric_db.csv, curie2018/.../phase_transitions.csv, curie2025/curie_neel_2025.csv
         ../curation/output/master_curated.csv  (piezo, for the unified T_C table)
Outputs: output/dielectric_clean.csv, output/curie2018_clean.csv, output/curie2025_clean.csv,
         output/tc_all.csv  (every T_C-type record of all databases in one schema),
         output/clean_summary.txt

Common schema: db, record_id, property, value (K or dimensionless), name_raw, level, formula,
               formula_source, doi, sentence, kind, flags, duplicate, echo_multi_doi, chem
"""
import ast, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from pymatgen.core import Composition

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "curation"), str(ROOT / "modeling")]
from resolver import resolve                 # noqa: E402
from baselines import chem_filter, MAGNETIC  # noqa: E402

OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)

FE_WORDS = re.compile(r"ferroelectric|paraelectric|piezoelectric|dielectric|polari[sz]ation|antiferroelectric|"
                      r"relaxor|perovskite.*phase transition|tetragonal|rhombohedral", re.I)
MAG_WORDS = re.compile(r"magnet|ferromagn|antiferromagn|ferrimagn|spin|emu|\bOe\b|susceptib|"
                       r"paramagn|exchange|Mössbauer|Mossbauer", re.I)
SC_WORDS = re.compile(r"supercond|Meissner|Cooper", re.I)


def alpha(f):
    try:
        return Composition(f).alphabetical_formula
    except Exception:
        return None


def norm_doi(x):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", str(x).strip().lower())


_cache = {}
def res(name):
    if name not in _cache:
        try:
            r = resolve(str(name))
            f = alpha(r["formula"]) if r["level"] == "exact" and r["formula"] else None
            _cache[name] = (r["level"], f) if (f or r["level"] != "exact") else ("unresolved", None)
        except Exception:
            _cache[name] = ("error", None)
    return _cache[name]


def chem(f):
    try:
        return chem_filter(Composition(f)) if f else ""
    except Exception:
        return "parse_error"


def tc_kind(formula, sentence, specifier=""):
    """Which transition is this 'Curie temperature' most likely to be?"""
    s = "" if not isinstance(sentence, str) or sentence in ("0", "nan") else sentence
    if re.search(r"n[ée]el|^t_?n$", str(specifier), re.I):
        return "neel"
    if SC_WORDS.search(s):
        return "superconducting"
    fe, mag = bool(FE_WORDS.search(s)), bool(MAG_WORDS.search(s))
    els = {str(e) for e in Composition(formula).elements} if formula else set()
    magnetic_el = bool(els & MAGNETIC)
    if fe and not mag:
        return "ferroelectric"
    if mag and not fe:
        return "magnetic"
    if fe and mag:
        return "ambiguous_text"
    if formula:  # no keywords (or no sentence): chemistry only
        return "magnetic_likely" if magnetic_el else "ferroelectric_likely"
    return "unknown"


def common_flags(d, group_cols):
    d["duplicate"] = d.duplicated(group_cols, keep="first")
    key = d.formula.fillna(d.name_raw.astype(str)) + "|" + d.value.round(3).astype(str)
    ndoi = d.groupby(key).doi.transform("nunique")
    d["echo_multi_doi"] = ndoi >= 3
    return d


def add_flag(d, mask, flag):
    d.loc[mask, "flags"] = (d.loc[mask, "flags"] + ";" + flag).str.strip(";")


# ================================================================ Curie/Néel 2018
def curie2018():
    c = pd.read_csv(HERE / "curie2018/magneticmaterialsdatabase/database/csv/phase_transitions.csv", low_memory=False)
    names = c.Names.map(lambda x: json.loads(x) if str(x).startswith("[") else [x])
    d = pd.DataFrame({"db": "curie2018", "record_id": [f"C18_{i:05d}" for i in range(len(c))],
                      "property": np.where(c.Type.astype(str).str.startswith("N"), "TN", "TC"),
                      "value": pd.to_numeric(c["Normalised Value"], errors="coerce"),
                      "name_raw": names.map(lambda v: v[0] if v else ""),
                      "names_all": names.map(lambda v: " | ".join(map(str, v))),
                      "doi": c.DOI.map(norm_doi), "sentence": "", "confidence": c["Confidence "]})
    lv = [next((res(n) for n in v if res(n)[1]), res(v[0]) if v else ("unresolved", None)) for v in names]
    d["level"] = [x[0] for x in lv]; d["formula"] = [x[1] for x in lv]
    d["formula_source"] = np.where(d.formula.notna(), "rules", "")
    d["flags"] = ""
    add_flag(d, ~d.value.between(0.5, 2500), "implausible_T")
    d = common_flags(d, ["doi", "name_raw", "property", "value"])
    return d


# ================================================================ Curie/Néel 2025
def curie2025():
    c = pd.read_csv(HERE / "curie2025/curie_neel_2025.csv", low_memory=False)
    v = pd.to_numeric(c.value.astype(str).str.strip("[]").str.split(",").str[0], errors="coerce")
    u = c.units.astype(str)
    names = c.names.astype(str).str.split(r"\s*,\s*")
    d = pd.DataFrame({"db": "curie2025", "record_id": [f"C25_{i:05d}" for i in range(len(c))],
                      "property": np.where(c.specifier.astype(str).str.contains(r"N[ée]el|^T_?N$", case=False, regex=True), "TN", "TC"),
                      "value": v, "name_raw": names.str[0], "names_all": c.names.astype(str),
                      "doi": c.doi.map(norm_doi), "sentence": c.sentence.astype(str),
                      "specifier_raw": c.specifier, "confidence": c.confidence})
    d["flags"] = ""
    cel = u.str.startswith("Celsius")
    d.loc[cel, "value"] = d.loc[cel, "value"] + 273.15
    add_flag(d, cel, "unit_C_converted")      # the released 'value' field is still in degC for these
    milli = u.str.startswith("(10^-3.0)"); d.loc[milli, "value"] *= 1e-3
    nano = u.str.startswith("(10^-9.0)"); d.loc[nano, "value"] *= 1e-9
    lv = [next((res(n) for n in ns if res(n)[1]), res(ns[0])) for ns in names]
    d["level"] = [x[0] for x in lv]; d["formula"] = [x[1] for x in lv]
    d["formula_source"] = np.where(d.formula.notna(), "rules", "")
    add_flag(d, ~d.value.between(0.5, 2500), "implausible_T")
    d = common_flags(d, ["doi", "name_raw", "property", "value"])
    return d


# ================================================================ dielectric / refractive 2022
def parse_db_norm(x):
    """The 2022 database's own normalisation: [['B', 40.0], ['Bi', 60.0]] or a SMILES string."""
    s = str(x)
    if not s.startswith("[["):
        return None
    try:
        pairs = ast.literal_eval(s)
        return alpha("".join(f"{e}{n:g}" for e, n in pairs))
    except Exception:
        return None


def dielectric():
    c = pd.read_csv(HERE / "dielectric2022/dielectric_db.csv", low_memory=False)
    prop = np.where(c.property_type.astype(str).str.startswith("Diel"), "eps_r", "n")
    d = pd.DataFrame({"db": "dielectric2022", "record_id": [f"D22_{i:06d}" for i in range(len(c))],
                      "property": prop, "value": pd.to_numeric(c.extracted_value, errors="coerce"),
                      "name_raw": c.compound.astype(str), "doi": c.DOI.map(norm_doi),
                      "sentence": c.original_sentence.astype(str).replace({"0": ""}),
                      "year": pd.to_numeric(c.Date.astype(str).str[-4:], errors="coerce"),
                      "frequency": c.measurement_frequency, "wavelength": c.measurement_wavelength,
                      "db_warning": c.warning, "db_normalised": c.normalised_name})
    lv = d.name_raw.map(res)
    d["level"] = lv.str[0]; d["formula"] = lv.str[1]
    dbf = c.normalised_name.map(parse_db_norm)
    d["formula_db"] = dbf
    d["formula_source"] = np.where(d.formula.notna(), "rules", "")
    use_db = d.formula.isna() & dbf.notna()
    d.loc[use_db, "formula"] = dbf[use_db]; d.loc[use_db, "formula_source"] = "db_normalised"
    d.loc[use_db, "level"] = "exact"
    d.loc[c.normalised_name.astype(str).str.match(r"^[A-Za-z0-9@+\-\[\]()=#/\\.%]+$") & ~c.normalised_name.astype(str).str.startswith("[[")
          & d.formula.isna(), "level"] = "molecular"
    d["flags"] = ""
    add_flag(d, (d.property == "eps_r") & (d.value < 1), "eps_below_1")
    add_flag(d, (d.property == "eps_r") & (d.value > 1e5), "eps_above_1e5")
    add_flag(d, (d.property == "n") & ~d.value.between(1, 6), "n_out_of_range")
    add_flag(d, d.frequency.isna() & (d.property == "eps_r"), "no_frequency")
    add_flag(d, d.sentence.eq(""), "no_sentence")
    # morphology from the name (films, nanoparticles and composites have very different eps)
    morph = d.name_raw.str.extract(r"(?i)\b(thin[- ]?films?|films?|nanoparticles?|nanorods?|nanowires?|"
                                   r"ceramics?|single crystals?|crystals?|composites?|glass(?:es)?)\b")[0].str.lower()
    d["morphology"] = morph
    d = common_flags(d, ["doi", "name_raw", "property", "value"])
    return d


# ================================================================ run
def report(tag, d):
    u = d[~d.duplicate]
    say(f"\n===== {tag}: {len(d)} records, unique (non-duplicate) {len(u)}")
    say("  by property:", u.property.value_counts().to_dict())
    say("  levels:", u.level.value_counts().to_dict())
    say("  formula source:", u.formula_source.value_counts().to_dict())
    say(f"  exact formulas: {u.formula.nunique()}")
    fl = u["flags"].str.split(";").explode()
    say("  flags:", fl[fl != ""].value_counts().to_dict())
    say(f"  echo_multi_doi: {u.echo_multi_doi.mean():.1%}")


def main():
    C18, C25, D = curie2018(), curie2025(), dielectric()
    for tag, d in (("curie2018", C18), ("curie2025", C25)):
        d["chem"] = d.formula.map(chem)
        d["kind"] = [tc_kind(f, s, sp) for f, s, sp in
                     zip(d.formula, d.sentence, d.get("specifier_raw", pd.Series([""] * len(d))))]
        d.loc[d.property == "TN", "kind"] = "neel"
        report(tag, d)
        say("  T_C kind (TC records, unique):", d[(d.property == "TC") & ~d.duplicate].kind.value_counts().to_dict())
        d.to_csv(OUT / f"{tag}_clean.csv", index=False)
    D["chem"] = D.formula.map(chem)
    report("dielectric2022", D)
    ag = D[(D.formula_source == "rules") & D.formula_db.notna()]
    say(f"  our formula vs the database's own normalisation, where both exist: "
        f"agree {np.mean(ag.formula == ag.formula_db):.1%} (n={len(ag)})")
    D.to_csv(OUT / "dielectric_clean.csv", index=False)

    # piezo T_C in the same schema
    P = pd.read_csv(ROOT / "curation/output/master_curated.csv", low_memory=False)
    P = P[P.property == "TC"]
    p = pd.DataFrame({"db": "piezo2026", "record_id": P.record_id, "property": "TC", "value": P.value,
                      "name_raw": P.name_raw, "doi": P.doi.map(norm_doi), "sentence": P.sentence,
                      "level": P.level_final, "formula": P.formula_final.map(lambda f: alpha(f) if isinstance(f, str) and f else None),
                      "formula_source": P.source, "flags": P["flags"].fillna(""),
                      "duplicate": P.duplicate.astype(str).eq("True"), "echo_multi_doi": P.echo_multi_doi.astype(str).eq("True")})
    p["chem"] = p.formula.map(chem)
    p["kind"] = [tc_kind(f, s) for f, s in zip(p.formula, p.sentence)]
    say("\n===== piezo2026 T_C records (unique): kind", p[~p.duplicate].kind.value_counts().to_dict())
    cols = ["db", "record_id", "property", "value", "name_raw", "level", "formula", "formula_source", "doi",
            "sentence", "kind", "flags", "duplicate", "echo_multi_doi", "chem"]
    T = pd.concat([x[cols] for x in (p, C18, C25)], ignore_index=True)
    T.to_csv(OUT / "tc_all.csv", index=False)
    say(f"\nunified T_C/T_N table: {len(T)} records -> output/tc_all.csv")
    (OUT / "clean_summary.txt").write_text("\n".join(LOG))


if __name__ == "__main__":
    main()

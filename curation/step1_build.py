"""Step 1: rule-based curation of the ChemDataExtractor piezoelectric database.

Inputs : ../master_database.jsonl, ../subsidiary_database.jsonl
Outputs: output/master_step1.csv      one row per extracted record, normalised + resolved
         output/llm_queue.csv         unique names still needing context (for Step 2, Ollama)
         output/subsidiary_step1.csv  subsidiary groups flattened, linked to master records
         output/step1_summary.txt
Run    : ../.venv/bin/python step1_build.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from resolver import resolve

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

PROP_SHORT = {"PiezoStrainCoeff": "dij", "CurieTemperature": "TC", "Polarisation": "P",
              "CoericiveElectricField": "Ec", "PiezoCoupling": "k", "PiezoCouplingPercent": "k",
              "MechanicalQualityFactor": "Qm"}
QUOTED_RE = re.compile(r"et al|\[\s*\d|\bref(?:s|erence)?\b|previously reported|has been reported|"
                       r"were reported|was reported|reported by|literature", re.I)
SENT_MORPH = [("crystal", r"single crystal|crystals?\b"), ("film", r"\bfilms?\b"),
              ("ceramic", r"ceramics?\b"), ("composite", r"composite|PVDF|polymer")]


def exp10(units):
    m = re.search(r"\(10\^(-?\d+(?:\.\d+)?)\)", units or "")
    return float(m[1]) if m else 0.0


def canon_spec(prop, spec):
    s = (spec or "").strip()
    if prop == "dij":
        m = re.fullmatch(r"[dD]\s*(\d\d)\*?", s)
        return f"d{m[1]}" if m else "d_unspecified"
    if prop == "k":
        m = re.fullmatch(r"k\s*(p|t|33|31|15|24|12|eff)", s, re.I)
        return f"k{m[1].lower()}" if m else "k_unspecified"
    if prop == "P":
        if s.lower() in ("pr", "remanent polarization", "remanent ferroelectric polarization"):
            return "Pr"
        if s == "2Pr":
            return "2Pr"
        if s in ("Ps", "saturation polarization"):
            return "Ps"
        return "Pmax"
    return {"TC": "TC", "Ec": "Ec", "Qm": "Qm"}[prop]


def normalise(prop_long, v):
    """Return (prop, spec, value, unit, flags)."""
    prop = PROP_SHORT[prop_long]
    vals = v.get("value") or []
    flags = []
    if not vals:
        return prop, canon_spec(prop, v.get("specifier")), None, "", ["no_value"]
    val = sum(vals) / len(vals)
    if len(vals) > 1:
        flags.append("range_mean")
    units = v.get("units") or ""
    spec = canon_spec(prop, v.get("specifier"))
    if prop == "dij":
        val = val * 10 ** (exp10(units) + 12)  # -> pC/N
        unit = "pC/N"
        if val > 3000:
            flags.append("implausible_high")
    elif prop == "TC":
        if "Celsius" in units:
            val = val + 273.15
        elif "Kelvin" in units:
            val = val * 10 ** exp10(units)
            if val < 200:
                flags.append("TC_K_suspicious_maybe_C")
        unit = "K"
        if val > 2000:
            flags.append("implausible_high")
    elif prop == "P":
        val = val * 10 ** exp10(units) * 100  # C/m2 -> uC/cm2
        unit = "uC/cm2"
        if spec == "2Pr":
            val, spec = val / 2, "Pr"
            flags.append("from_2Pr")
        if val > 150:
            flags.append("implausible_high")
    elif prop == "Ec":
        val = val * 10 ** exp10(units) / 1e5  # V/m -> kV/cm
        unit = "kV/cm"
        if val > 1000:
            flags.append("implausible_high")
    elif prop == "k":
        unit = "fraction"
        if prop_long == "PiezoCouplingPercent":
            if val <= 1.0:
                flags.append("k_percent_but_fraction")
            else:
                val = val / 100
        if val > 1:
            flags.append("implausible_high")
    else:  # Qm
        unit = "-"
        if val > 20000:
            flags.append("implausible_high")
    if val is not None and val <= 0:
        flags.append("zero_or_negative")
    return prop, spec, val, unit, flags


def doi_year(doi):
    m = re.search(r"\.((?:19|20)\d\d)\.", doi or "")
    return int(m[1]) if m else None


def sent_morph(sentence, name):
    t = f"{name} {sentence}"
    for tag, pat in SENT_MORPH:
        if re.search(pat, t, re.I):
            return tag
    return ""


def main():
    rows = []
    with open(ROOT / "master_database.jsonl") as fh:
        for line_no, line in enumerate(fh):
            r = json.loads(line)
            for prop_long, v in r.items():
                if prop_long == "DOI":
                    continue
                comp = v.get("compound", {}).get("Compound", {})
                names = comp.get("names") or [""]
                labels = tuple(comp.get("labels") or ())
                prop, spec, val, unit, flags = normalise(prop_long, v)
                res = resolve(names[0], labels)
                sentence = v.get("sentence", "")
                rows.append(dict(
                    record_id=f"M{line_no:05d}", property=prop, specifier=spec, value=val, unit=unit,
                    raw_value=v.get("raw_value"), raw_units=v.get("raw_units"),
                    specifier_raw=v.get("specifier"), name_raw=names[0],
                    names_all=" | ".join(names), labels=" | ".join(labels),
                    level=res["level"], formula=res["formula"], system=res["system"],
                    nominal_assumed=res["nominal"], dopants=",".join(res["dopants"]),
                    name_tags=",".join(res["tags"]), resolve_note=res["note"],
                    morphology=("crystal" if "crystal" in res["tags"] else
                                "film" if "film" in res["tags"] else
                                "ceramic" if "ceramic" in res["tags"] else
                                sent_morph(sentence, names[0])),
                    textured="textured" in res["tags"] or bool(re.search(r"textur", sentence, re.I)),
                    possibly_quoted=bool(QUOTED_RE.search(sentence)),
                    flags=",".join(flags), confidence=v.get("confidence"),
                    doi=r.get("DOI"), year=doi_year(r.get("DOI")), sentence=sentence))
    df = pd.DataFrame(rows)

    # duplicates: same property/specifier/value/name/DOI -> keep first, mark the rest
    key = ["property", "specifier", "value", "name_raw", "doi"]
    df["duplicate"] = df.duplicated(key, keep="first")
    # same (formula, property, value) reported in >=2 different DOIs -> literature echo
    ex = df[(df.level == "exact") & ~df.duplicate]
    echo = ex.groupby(["formula", "specifier", "value"]).doi.nunique()
    echo_keys = set(echo[echo > 1].index)
    df["echo_multi_doi"] = [
        (f, s, v) in echo_keys for f, s, v in zip(df.formula, df.specifier, df.value)]
    df.to_csv(OUT / "master_step1.csv", index=False)

    # ---------- LLM queue: unique names not exact (except junk/polymer) ----------
    need = df[~df.duplicate & df.level.isin(["unresolved", "family", "ambiguous", "doped_unquantified"])]
    # composition is paper-specific ("BNT-BT" differs between papers) -> one queue item per (name, DOI)
    q = (need.groupby(["name_raw", "labels", "doi"])
         .agg(n_records=("record_id", "size"), level=("level", "first"), system=("system", "first"),
              note=("resolve_note", "first"), record_ids=("record_id", lambda s: " ".join(s)),
              sentences=("sentence", lambda s: " ||| ".join(list(dict.fromkeys(s))[:3])))
         .reset_index().sort_values("n_records", ascending=False))
    q.insert(0, "queue_id", [f"Q{i:05d}" for i in range(len(q))])
    q.to_csv(OUT / "llm_queue.csv", index=False)

    # ---------- subsidiary ----------
    sub_rows = []
    sent_index = defaultdict(list)
    for rid, s in zip(df.record_id, df.sentence):
        sent_index[re.sub(r"\s+", "", s)].append(rid)
    with open(ROOT / "subsidiary_database.jsonl") as fh:
        for gi, line in enumerate(fh):
            g = json.loads(line)
            try:
                cnames = json.loads(g.get("compound") or "[]")
            except json.JSONDecodeError:
                cnames = [g.get("compound")]
            name = (cnames or [""])[0]
            res = resolve(name, ())
            base = dict(group_id=f"S{gi:04d}", doi=g.get("doi"), name_raw=name, level=res["level"],
                        formula=res["formula"], system=res["system"],
                        master_matches=" ".join(sent_index.get(re.sub(r"\s+", "", g.get("sentence") or ""), [])),
                        sentence=g.get("sentence"))
            for key_, plong in [("dij", "PiezoStrainCoeff"), ("TC", "CurieTemperature"),
                                ("polarisation", "Polarisation"), ("Ec", "CoericiveElectricField"),
                                ("kp", "PiezoCoupling"), ("Qm", "MechanicalQualityFactor")]:
                for v in g.get(key_) or []:
                    prop, spec, val, unit, flags = normalise(plong, v)
                    sub_rows.append({**base, "property": prop, "specifier": spec, "value": val,
                                     "unit": unit, "flags": ",".join(flags),
                                     "confidence": v.get("confidence")})
    sdf = pd.DataFrame(sub_rows)
    sdf.to_csv(OUT / "subsidiary_step1.csv", index=False)

    # ---------- summary ----------
    d = df[~df.duplicate]
    lines = [f"master records: {len(df)}  (duplicates marked: {df.duplicate.sum()})",
             f"unique records: {len(d)}", "", "resolution level (unique records):"]
    for lev, n in d.level.value_counts().items():
        lines.append(f"  {lev:20s} {n:6d}  {100*n/len(d):5.1f}%")
    lines += ["", "exact-resolved records per property / specifier:"]
    e = d[d.level == "exact"]
    for (p, s), n in e.groupby(["property", "specifier"]).size().sort_values(ascending=False).head(15).items():
        lines.append(f"  {p:4s} {s:14s} {n:6d}  unique formulas {e[(e.property==p)&(e.specifier==s)].formula.nunique()}")
    lines += ["", f"unique exact formulas: {e.formula.nunique()}",
              f"exact with nominal default assumed: {e.nominal_assumed.sum()}",
              f"exact flagged possibly_quoted: {e.possibly_quoted.sum()}",
              f"exact in multi-DOI echo groups: {e.echo_multi_doi.sum()}", "",
              "flags (unique records):"]
    for f, n in Counter(x for fl in d["flags"] for x in fl.split(",") if x).most_common():
        lines.append(f"  {f:28s} {n}")
    lines += ["", f"LLM queue: {len(q)} unique (name, labels, DOI) covering {q.n_records.sum()} records",
              "  by level: " + ", ".join(f"{k}={v}" for k, v in q.groupby('level').n_records.sum().items()),
              "", "top systems among exact records:"]
    for s_, n in e.system.value_counts().head(20).items():
        lines.append(f"  {s_:40s} {n}")
    g = sdf.groupby("group_id")
    lines += ["", f"subsidiary: {sdf.group_id.nunique()} groups, {len(sdf)} property values",
              f"  groups whose sentence matches a master record: {(g["master_matches"].first() != '').sum()}",
              "  resolution level (groups): " + ", ".join(
                  f"{k}={v}" for k, v in g["level"].first().value_counts().items())]
    text = "\n".join(lines)
    (OUT / "step1_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

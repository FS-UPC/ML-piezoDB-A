"""Step 3: merge LLM span results into the master table and draw a validation sample.

Inputs : output/master_step1.csv, output/llm_queue.csv, output/llm_results.jsonl
Outputs: output/master_curated.csv     all records, with final composition columns
         output/ml_ready.csv           exact-composition, non-duplicate, unflagged records
         output/validation_sample.csv  stratified random sample for manual checking
         output/step3_summary.txt
Run    : ../.venv/bin/python step3_merge.py [--sample 300] [--seed 42]
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from pymatgen.core import Composition

from resolver import resolve
from step2_llm import squash

OUT = Path(__file__).resolve().parent / "output"
DASH = dict.fromkeys(map(ord, "\u2212\u2013\u2014"), "-")
SEVERE_FLAGS = ("implausible_high", "zero_or_negative", "no_value", "TC_K_suspicious_maybe_C")


def var_in_text(k, v, text):
    """Accept an LLM variable value only if the text states it (x = 0.06, x=0.060, ...)."""
    for m in re.finditer(rf"\b{k}\s*[=~≈]\s*(\d*\.?\d+)", text):
        if abs(float(m[1]) - float(v)) < 1e-9:
            return True
    return False


def name_elements(name):
    """Elements that the material name itself guarantees (from known acronyms / explicit formulas)."""
    from resolver import preclean, resolve_token, split_top
    s, _ = preclean(name)
    els = set()
    for part in split_top(re.sub(r"\s+", "", s)):
        tok = re.sub(r"^[\d.x()\-]+", "", part)
        try:
            comp, lev, _ = resolve_token(tok, {}, {})
        except Exception:
            continue
        if lev == "exact" and comp is not None:
            els |= {e.symbol for e in comp}
    return els


def check_span(name, span, formula, name_level, name_dopants):
    """Return (accepted_level, reason). Guards against partial or off-target spans."""
    sq_n, sq_s = squash(name).translate(DASH), squash(span).translate(DASH)
    if sq_s != sq_n and sq_s in sq_n:
        rem = re.sub(r"\([^()]*\)?", "", sq_n.replace(sq_s, "|", 1))
        if re.search(r"[A-Za-z0-9]-\||\|-[A-Za-z0-9(]", rem):  # another component joined by '-'
            return "rejected", "span is only part of the name"
    els = {e.symbol for e in Composition(formula)}
    missing = name_elements(name) - els
    if missing:
        return "rejected", f"name elements missing: {','.join(sorted(missing))}"
    if name_dopants and not set(name_dopants) <= els:
        return "doped_unquantified", "dopant of the name not in span"
    if re.search(r"doped|substituted|modified", name, re.I) and not re.search(r"mol|%|doped", span, re.I) \
            and not re.search(r"doped|substituted|modified", span, re.I):
        return "doped_unquantified", "name says doped/modified, span does not"
    if re.search(r"based", name, re.I) and not re.search(r"based", span, re.I):
        return "family", "name says '-based'"
    return "exact", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(OUT / "master_step1.csv", keep_default_na=False, low_memory=False)
    q = pd.read_csv(OUT / "llm_queue_run1.csv", keep_default_na=False)  # queue the LLM run used
    res = {}
    for line in (OUT / "llm_results.jsonl").open():
        r = json.loads(line)
        res[r["queue_id"]] = r
    q_sent = dict(zip(q.queue_id, q.sentences))

    # map record -> LLM outcome (re-resolve the span with the current resolver)
    rec_llm = {}
    for qid, rids, qname, qlabels in zip(q.queue_id, q.record_ids, q.name_raw, q.labels):
        r = res.get(qid)
        if not r:
            continue
        ans = r.get("answer") or {}
        span = ans.get("composition_text") or ""
        status, formula, system = r["status"], "", ""
        if span and squash(span) in squash(q_sent[qid]):
            labels = tuple(f"{k} = {v}" for k, v in (ans.get("variables") or {}).items()
                           if k in "xyz" and var_in_text(k, v, q_sent[qid]))
            rr = resolve(span, labels)
            status, formula, system = rr["level"], rr["formula"], rr["system"]
        reason = ""
        if status == "exact":
            nr = resolve(qname, tuple(x for x in qlabels.split(" | ") if x))
            status, reason = check_span(qname, span, formula, nr["level"], nr["dopants"])
            if status == "rejected":
                formula = ""
        for rid in rids.split():
            rec_llm[rid] = (status, formula, system, span, json.dumps(ans.get("variables") or {}),
                            bool(ans.get("is_material", True)), reason)

    cols = ["llm_status", "llm_formula", "llm_system", "llm_span", "llm_variables", "llm_is_material",
            "llm_check"]
    llm = pd.DataFrame([rec_llm.get(rid, ("", "", "", "", "", True, "")) for rid in df.record_id], columns=cols)
    df = pd.concat([df, llm], axis=1)

    df["formula_final"] = df.formula.where(df.level == "exact", "")
    df["source"] = df.level.where(df.level == "exact", "").replace("exact", "rules")
    upgrade = (df.level != "exact") & (df.llm_status == "exact")
    df.loc[upgrade, "formula_final"] = df.loc[upgrade, "llm_formula"]
    df.loc[upgrade, "source"] = "llm_span"
    df["level_final"] = df.level.where(~upgrade, "exact")
    df.loc[(df.level_final != "exact") & (df.llm_status == "family"), "level_final"] = "family"
    df["llm_says_not_material"] = ~df.llm_is_material.astype(bool)  # 7B model: only a hint, not a filter

    # specifier recovery: validation showed 12/13 'd_unspecified' records name the coefficient in the
    # sentence; assign it when exactly one dij is mentioned
    def dspec(sent):
        found = {x.replace(" ", "") for x in re.findall(r"d\s*_?\s*(3\s*3|3\s*1|1\s*5|1\s*1|2\s*2|1\s*4|2\s*6|3\s*6)\b", str(sent))}
        return f"d{found.pop()}" if len(found) == 1 else ""
    rec = (df.specifier == "d_unspecified") & df.property.eq("dij")
    newspec = df.loc[rec, "sentence"].map(dspec)
    hit = newspec[newspec != ""]
    df.loc[hit.index, "specifier"] = hit
    df.loc[hit.index, "flags"] = (df.loc[hit.index, "flags"].fillna("") + ";specifier_from_sentence").str.strip(";")
    print(f"specifier recovered from sentence: {len(hit)} of {int(rec.sum())} d_unspecified")
    df.to_csv(OUT / "master_curated.csv", index=False)

    severe = df["flags"].str.contains("|".join(SEVERE_FLAGS))
    ml = df[(df.level_final == "exact") & ~df.duplicate.astype(str).eq("True") & ~severe]
    ml.to_csv(OUT / "ml_ready.csv", index=False)

    # stratified validation sample: rules-exact, llm-exact, and non-exact (to estimate what is missed)
    uniq = df[~df.duplicate.astype(str).eq("True")]
    strata = [("rules", uniq[uniq.source == "rules"], 0.5),
              ("llm_span", uniq[uniq.source == "llm_span"], 0.3),
              ("not_exact", uniq[uniq.level_final != "exact"], 0.2)]
    parts = []
    for name, sub, frac in strata:
        n = min(len(sub), round(a.sample * frac))
        if n:
            parts.append(sub.sample(n, random_state=a.seed).assign(stratum=name))
    val = pd.concat(parts)[["stratum", "record_id", "property", "specifier", "value", "unit", "name_raw",
                            "labels", "level_final", "formula_final", "llm_span", "doi", "sentence"]]
    for c in ["CHECK_compound_ok(Y/N)", "CHECK_value_ok(Y/N)", "CHECK_property_ok(Y/N)",
              "CHECK_correct_formula_if_wrong", "CHECK_comment"]:
        val[c] = ""
    if (OUT / "validation_sample.csv").exists():   # never overwrite: the user's manual check is tied to it
        print("validation_sample.csv exists - not regenerated")
    else:
        val.to_csv(OUT / "validation_sample.csv", index=False)

    u = uniq
    lines = [f"unique records: {len(u)}",
             f"exact before LLM: {(u.level == 'exact').sum()}",
             f"exact after LLM : {(u.level_final == 'exact').sum()}  (+{(u.source == 'llm_span').sum()} from LLM spans)",
             f"unique exact formulas: {u[u.level_final == 'exact'].formula_final.nunique()}",
             f"ML-ready records (exact, non-duplicate, no severe flag): {len(ml)}", "",
             "ML-ready by property/specifier:"]
    for (p, s), n in ml.groupby(["property", "specifier"]).size().sort_values(ascending=False).head(12).items():
        lines.append(f"  {p:4s} {s:14s} {n:6d}  formulas {ml[(ml.property == p) & (ml.specifier == s)].formula_final.nunique()}")
    lines += ["", "LLM outcomes (queue items): " + ", ".join(
        f"{k}={v}" for k, v in pd.Series([r['status'].split(':')[0] for r in res.values()]).value_counts().items()),
        f"validation sample: output/validation_sample.csv (kept fixed once created)"]
    text = "\n".join(lines)
    (OUT / "step3_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

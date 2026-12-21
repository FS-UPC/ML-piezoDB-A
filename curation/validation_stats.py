"""Validation statistics for Paper A (Table 2).

Inputs (curation/output/):
  validation_sample_filled_all.csv            consolidated LLM-judge labels (ChatGPT + Claude + Gemini), 300 records
  validation_sample_filled_{chatgpt,claude,gemini}.csv   individual judges
  human_check_subset.csv                      expert labels (HUMAN_* columns) for 115 records; may be partly empty
  ml_ready.csv                                to know which sample records enter the modelling set
Final label of a record = expert label if present, else consolidated LLM label.
Out: validation_stats.csv, validation_stats_rows.tex (rows of Table 2), judge_agreement.csv (Cohen's kappa vs expert)
Run: ../.venv/bin/python validation_stats.py
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from pymatgen.core import Composition
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
sys.path.insert(0, str(HERE.parent / "modeling"))
from baselines import chem_filter          # noqa: E402

Q = ["compound", "value", "property"]
COL = {q: f"CHECK_{q}_ok(Y/N)" for q in Q}
HCOL = {q: f"HUMAN_{q}_ok(Y/N)" for q in Q}


def yn(s):
    s = s.fillna("").astype(str).str.strip().str.upper().str[:1]
    return s.where(s.isin(["Y", "N"]), "")


def wilson(k, n, z=norm.ppf(0.975)):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(a, b):
    m = (a != "") & (b != "")
    a, b = a[m], b[m]
    if len(a) == 0:
        return np.nan, 0
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in ["Y", "N"])
    return (po - pe) / (1 - pe) if pe < 1 else np.nan, len(a)


def chem_ok(f):
    try:
        return chem_filter(Composition(f)) == ""
    except Exception:
        return False


S = pd.read_csv(OUT / "validation_sample_filled_all.csv", dtype=str, keep_default_na=False)
for q in Q:
    S[q] = yn(S[COL[q]])
S["source_of_label"] = "llm_consensus"

H = None
hp = OUT / "human_check_subset.csv"
if hp.exists():
    H = pd.read_csv(hp, dtype=str, keep_default_na=False).set_index("record_id")
    for q in Q:
        H[q] = yn(H[HCOL[q]])
    filled = H[[*Q]].ne("").any(axis=1)
    print(f"expert labels present for {filled.sum()}/{len(H)} records of the human-check subset")
    for q in Q:
        hv = S.record_id.map(H[q]).fillna("")
        S.loc[hv != "", q] = hv[hv != ""]
    S.loc[S.record_id.isin(H.index[filled]), "source_of_label"] = "expert"

M = pd.read_csv(OUT / "ml_ready.csv", usecols=["record_id"], dtype=str)
S["in_ml_ready"] = S.record_id.isin(set(M.record_id))
S["chem_ok"] = S.formula_final.map(chem_ok)
exact = S.level_final.eq("exact")

rows = []
def add(label, mask, q="compound", all3=False):
    sub = S[mask]
    if all3:
        lab = sub[Q]; ok = lab.ne("").all(axis=1)
        k, n = int(lab[ok].eq("Y").all(axis=1).sum()), int(ok.sum())
    else:
        v = sub[q]; k, n = int(v.eq("Y").sum()), int(v.ne("").sum())
    lo, hi = wilson(k, n)
    rows.append(dict(quantity=label, k=k, n=n, rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi))

add("Compound, rule-resolved formulas", exact & S.stratum.eq("rules"))
add("Compound, language-model-resolved formulas", exact & S.stratum.eq("llm_span"))
add("Compound, model-ready records", S.in_ml_ready)
add("Compound, model-ready + chemistry filter", S.in_ml_ready & S.chem_ok)
add("Value (all records)", S.index == S.index, "value")
add("Property and specifier (all records)", S.index == S.index, "property")
add("All three correct, modelling set", S.in_ml_ready & S.chem_ok, all3=True)
R = pd.DataFrame(rows)

rej = S[S.in_ml_ready & ~S.chem_ok & S.compound.ne("")]
print(f"chemistry filter rejects {len(rej)} sample records, of which {int(rej.compound.eq('N').sum())} wrong")
R.to_csv(OUT / "validation_stats.csv", index=False)

tex = [f"{r.quantity} & {r.k}/{r.n} ({100 * r.rate:.0f}\\%) & {100 * r.ci_lo:.0f}--{100 * r.ci_hi:.0f}\\% \\\\"
       for r in R.itertuples()]

# agreement of each LLM judge with the expert, on the records the expert labelled
if H is not None and H[[*Q]].ne("").any().any():
    ag = []
    for judge in ["chatgpt", "claude", "gemini", "all"]:
        J = pd.read_csv(OUT / f"validation_sample_filled_{judge}.csv", dtype=str, keep_default_na=False).set_index("record_id")
        for q in Q:
            a = H[q]; b = yn(J[COL[q]]).reindex(H.index).fillna("")
            k, n = kappa(a, b)
            ag.append(dict(judge=judge, question=q, kappa=k, n=n, agreement=float((a[(a != "") & (b != "")] == b[(a != "") & (b != "")]).mean()) if n else np.nan))
    A = pd.DataFrame(ag); A.to_csv(OUT / "judge_agreement.csv", index=False)
    print(A.round(3).to_string(index=False))
    a = A[A.judge == "all"].set_index("question")
    tex.append("\\midrule")
    tex.append("\\multicolumn{3}{l}{Expert vs.\\ consolidated LLM judgement (Cohen's $\\kappa$):} \\\\")
    tex.append("\\multicolumn{3}{l}{\\quad " + ", ".join(f"{q} {a.kappa[q]:.2f} ($n={int(a.n[q])}$)" for q in Q) + "} \\\\")
else:
    tex += ["\\midrule", "Expert vs.\\ language-model agreement (Cohen's $\\kappa$) & \\multicolumn{2}{c}{\\pending{awaiting expert labels}} \\\\"]
(OUT / "validation_stats_rows.tex").write_text("\n".join(tex) + "\n")
import os
PA = Path(os.environ.get("PAPER_A_DIR", HERE.parent / "article-A/latex/article")) / "tables"
PA.mkdir(parents=True, exist_ok=True); (PA / "validation_stats_rows.tex").write_text("\n".join(tex) + "\n")
print(R.round(3).to_string(index=False))

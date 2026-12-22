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

# ---- database-level estimates: post-stratified to the population of each stratum, and two-phase:
# records not checked by the expert (all of them unanimous LLM "Y") get the rate the expert confirmed
# on the 40 random unanimous records, so residual LLM errors propagate into the estimate.
CUR = pd.read_csv(OUT / "master_curated.csv", low_memory=False)
UNIQ = CUR[~CUR.duplicate.astype(str).eq("True")]
MLR = pd.read_csv(OUT / "ml_ready.csv", low_memory=False, usecols=["record_id", "source", "formula_final"])
MLR["chem_ok"] = MLR.formula_final.map(chem_ok)
POP_ALL = {"rules": int((UNIQ.source == "rules").sum()), "llm_span": int((UNIQ.source == "llm_span").sum()),
           "not_exact": int((UNIQ.level_final != "exact").sum())}
POP = {"exact": {k: POP_ALL[k] for k in ("rules", "llm_span")},
       "ml": {k: int((MLR.source == k).sum()) for k in ("rules", "llm_span")},
       "mlchem": {k: int(((MLR.source == k) & MLR.chem_ok).sum()) for k in ("rules", "llm_span")},
       "all": POP_ALL}
S["checked"] = False; S["rnd"] = False
if H is not None:
    S["checked"] = S.record_id.isin(H.index[filled])
    S["rnd"] = S.record_id.isin(H.index[H.why_selected.str.contains("random")]) & S.checked


def weighted(Sx, mask, q, pop, all3=False):
    R0 = Sx[Sx.rnd]
    tot = 0.0
    for st, w in pop.items():
        sub = Sx[mask(Sx) & Sx.stratum.eq(st)]
        if all3:
            ok = sub[Q].ne("").all(axis=1); y = sub[ok][Q].eq("Y").all(axis=1).astype(float); sub = sub[ok]
            r0 = R0[R0[Q].ne("").all(axis=1)][Q].eq("Y").all(axis=1).mean() if len(R0) else 1.0
        else:
            sub = sub[sub[q].ne("")]; y = sub[q].eq("Y").astype(float)
            r0 = R0[R0[q].ne("")][q].eq("Y").mean() if len(R0) else 1.0
        y = y.where(sub.checked, r0)
        tot += w * (y.mean() if len(y) else 0.0)
    return tot / sum(pop.values())


def weighted_ci(mask, q, pop, all3=False, B=2000):
    g = np.random.default_rng(0); bs = []
    for _ in range(B):
        Sb = pd.concat([s.iloc[g.integers(0, len(s), len(s))] for _, s in S.groupby("stratum")])
        bs.append(weighted(Sb, mask, q, pop, all3))
    return weighted(S, mask, q, pop, all3), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


rows = []
def add(label, mask, q="compound", all3=False, fmask=None, pop=None):
    sub = S[mask]
    if all3:
        lab = sub[Q]; ok = lab.ne("").all(axis=1)
        k, n = int(lab[ok].eq("Y").all(axis=1).sum()), int(ok.sum())
    else:
        v = sub[q]; k, n = int(v.eq("Y").sum()), int(v.ne("").sum())
    lo, hi = wilson(k, n)
    w, wlo, whi = weighted_ci(fmask, q, POP[pop], all3) if fmask is not None else (np.nan, np.nan, np.nan)
    rows.append(dict(quantity=label, k=k, n=n, rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi,
                     db_estimate=w, db_lo=wlo, db_hi=whi))

add("Compound, rule-resolved formulas", exact & S.stratum.eq("rules"))
add("Compound, language-model-resolved formulas", exact & S.stratum.eq("llm_span"))
add("Compound, all exact formulas", exact, fmask=lambda d: d.level_final.eq("exact"), pop="exact")
add("Compound, model-ready records", S.in_ml_ready, fmask=lambda d: d.in_ml_ready, pop="ml")
add("Compound, modelling set (+ chemistry filter)", S.in_ml_ready & S.chem_ok,
    fmask=lambda d: d.in_ml_ready & d.chem_ok, pop="mlchem")
add("Value (all records)", S.index == S.index, "value", fmask=lambda d: d.index == d.index, pop="all")
add("Property and specifier (all records)", S.index == S.index, "property", fmask=lambda d: d.index == d.index, pop="all")
add("All three correct, modelling set", S.in_ml_ready & S.chem_ok, all3=True,
    fmask=lambda d: d.in_ml_ready & d.chem_ok, pop="mlchem")
R = pd.DataFrame(rows)

rej = S[S.in_ml_ready & ~S.chem_ok & S.compound.ne("")]
print(f"chemistry filter rejects {len(rej)} sample records, of which {int(rej.compound.eq('N').sum())} wrong")
R.to_csv(OUT / "validation_stats.csv", index=False)

def _db(r):
    return "--" if np.isnan(r.db_estimate) else f"{100 * r.db_estimate:.0f}\\% ({100 * r.db_lo:.0f}--{100 * r.db_hi:.0f}\\%)"
tex = [f"{r.quantity} & {r.k}/{r.n} ({100 * r.rate:.0f}\\%) & {100 * r.ci_lo:.0f}--{100 * r.ci_hi:.0f}\\% & {_db(r)} \\\\"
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
    tex.append("\\multicolumn{4}{l}{Expert vs.\\ consolidated LLM judgement (Cohen's $\\kappa$, records checked by the expert):} \\\\")
    tex.append("\\multicolumn{4}{l}{\\quad " + ", ".join(f"{q} {a.kappa[q]:.2f} ($n={int(a.n[q])}$)" for q in Q) + "} \\\\")
else:
    tex += ["\\midrule", "Expert vs.\\ language-model agreement (Cohen's $\\kappa$) & \\multicolumn{2}{c}{\\pending{awaiting expert labels}} \\\\"]
(OUT / "validation_stats_rows.tex").write_text("\n".join(tex) + "\n")
import os
PA = Path(os.environ.get("PAPER_A_DIR", HERE.parent / "article-A/latex/article")) / "tables"
PA.mkdir(parents=True, exist_ok=True); (PA / "validation_stats_rows.tex").write_text("\n".join(tex) + "\n")
print(R.round(3).to_string(index=False))

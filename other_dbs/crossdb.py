"""Cross-database consistency of transition temperatures (Paper A) and a merged ferroelectric T_C table (Paper B).

Input : output/tc_all.csv (from clean_other.py)
Output: output/crossdb_summary.txt
        output/crossdb_same_doi.csv        same paper + same formula extracted by two databases
        output/crossdb_disagreements.csv   independent-paper disagreements > 100 K (candidates for human check)
        output/tc_ferroelectric_merged.csv per-formula ferroelectric T_C from all databases (Paper B)
"""
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)

FE = {"ferroelectric", "ferroelectric_likely"}
T = pd.read_csv(OUT / "tc_all.csv", low_memory=False)
T["flags"] = T["flags"].fillna("")
base = T[(T.property == "TC") & T.formula.notna() & ~T.duplicate.astype(bool)
         & ~T["flags"].str.contains("implausible|implausible_T|zero_or_negative|no_value")
         & T.value.between(1, 2500)].copy()
say(f"T_C records usable for comparison: {len(base)}  by db: {base.db.value_counts().to_dict()}")
DBS = ["piezo2026", "curie2018", "curie2025"]

# ------------------------------------------------ 1. same paper, same formula, two databases
same = []
for a, b in combinations(DBS, 2):
    A = base[base.db == a].groupby(["doi", "formula"]).value.apply(sorted)
    B = base[base.db == b].groupby(["doi", "formula"]).value.apply(sorted)
    k = A.index.intersection(B.index)
    for key in k:
        va, vb = A[key], B[key]
        # does any value of one match any value of the other (within 1 K)?
        match = any(abs(x - y) <= 1 for x in va for y in vb)
        same.append(dict(pair=f"{a}~{b}", doi=key[0], formula=key[1], values_a=va, values_b=vb, match=match))
S = pd.DataFrame(same)
S.to_csv(OUT / "crossdb_same_doi.csv", index=False)
say("\n[same paper, same formula] share of pairs where the two databases extracted a common value:")
for p, g in S.groupby("pair"):
    say(f"  {p}: n={len(g)}, common value {g.match.mean():.1%}")

# ------------------------------------------------ 2. independent papers: per-formula medians
def med_excluding(dfa, dfb):
    """median of A and of B for each shared formula, using only DOIs that are not in the other database"""
    da, db_ = set(dfa.doi), set(dfb.doi)
    A = dfa[~dfa.doi.isin(db_)].groupby("formula").value.median()
    B = dfb[~dfb.doi.isin(da)].groupby("formula").value.median()
    k = A.index.intersection(B.index)
    return pd.DataFrame({"a": A[k], "b": B[k]})

rows, dis = [], []
for a, b in combinations(DBS, 2):
    for scope, sel in (("all kinds", lambda x: x), ("ferroelectric kinds", lambda x: x[x.kind.isin(FE)])):
        m = med_excluding(sel(base[base.db == a]), sel(base[base.db == b]))
        m.to_csv(OUT / f"crossdb_independent_{a}~{b}_{scope.split()[0]}.csv")
        d = (m.a - m.b).abs()
        bs = [np.median(np.random.default_rng(i).choice(d.values, len(d))) for i in range(1000)] if len(d) else [np.nan]
        rows.append(dict(pair=f"{a}~{b}", scope=scope, n_formulas=len(d), median_absdiff_K=d.median(),
                         ci95=f"{np.percentile(bs, 2.5):.0f}-{np.percentile(bs, 97.5):.0f}",
                         within_25K=np.mean(d <= 25), within_100K=np.mean(d <= 100)))
        if scope == "ferroelectric kinds":
            big = m[d > 100].assign(pair=f"{a}~{b}", absdiff=d[d > 100])
            dis.append(big)
R = pd.DataFrame(rows)
say("\n[independent papers] agreement of per-formula median T_C:")
say(R.round(3).to_string(index=False))

# attach example sentences so a human can decide which database is right
D = pd.concat(dis).reset_index().rename(columns={"index": "formula"})
ex = base.groupby(["db", "formula"])[["value", "doi", "sentence"]].apply(lambda g: " || ".join(
    f"[{v:.0f} K, {doi}] {str(s)[:200]}" for v, doi, s in zip(g.value.head(2), g.doi.head(2), g.sentence.head(2))))
D["examples_a"] = [ex.get((p.split("~")[0], f), "") for p, f in zip(D.pair, D.formula)]
D["examples_b"] = [ex.get((p.split("~")[1], f), "") for p, f in zip(D.pair, D.formula)]
D.sort_values("absdiff", ascending=False).to_csv(OUT / "crossdb_disagreements.csv", index=False)
say(f"\nindependent disagreements > 100 K (ferroelectric kinds): {len(D)} formula-pairs -> crossdb_disagreements.csv")

# ------------------------------------------------ 3. how the databases label the same physics
kinds = base.groupby("db").kind.value_counts(normalize=True).unstack().round(3)
say("\nT_C 'kind' by database (share of usable records):"); say(kinds.to_string())

# ------------------------------------------------ 4. merged ferroelectric T_C (Paper B)
fe = base[base.kind.isin(FE) & (base.chem.fillna("") == "")]
M = fe.groupby("formula").agg(TC_median=("value", "median"), n_records=("value", "size"),
                              n_doi=("doi", "nunique"), dbs=("db", lambda s: ",".join(sorted(set(s)))),
                              spread_IQR=("value", lambda v: np.subtract(*np.percentile(v, [75, 25]))))
M.to_csv(OUT / "tc_ferroelectric_merged.csv")
only_piezo = M.dbs.eq("piezo2026").sum()
say(f"\nmerged ferroelectric T_C: {len(M)} formulas ({only_piezo} only in piezo; "
    f"{(~M.dbs.str.contains('piezo2026')).sum()} added by the Curie databases)")
(OUT / "crossdb_summary.txt").write_text("\n".join(LOG))

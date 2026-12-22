"""Figures for Paper A (database audit). Writes PDF+PNG into article-A/latex/article/figures/.

Run after run_all.sh and modeling/stats_repeats.py:  ../.venv/bin/python figures_A.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
import os, sys
FIG = Path(os.environ.get("PAPER_A_DIR", ROOT / "article-A/latex/article")) / "figures"; FIG.mkdir(parents=True, exist_ok=True)
CUR = ROOT / "curation/output"; OTH = ROOT / "other_dbs/output"; RES = ROOT / "modeling/results"

# fixed categorical order (dataviz reference palette, light mode); one colour per database, always
DBC = {"piezo2026": "#257de0", "curie2018": "#f47230", "curie2025": "#00b894", "dielectric2022": "#f2a600"}
DBN = {"piezo2026": "Piezo (2026)", "curie2018": "Curie/Néel (2018)", "curie2025": "Curie/Néel (2025)",
       "dielectric2022": "Dielectric (2022)"}
GRAY, INK = "#8a8f98", "#1f2328"
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.grid": True, "grid.color": "#e6e8eb", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- Fig. 2: what a record resolves to
def fig_resolution():
    P = pd.read_csv(CUR / "master_curated.csv", low_memory=False)
    P = P[~P.duplicate.astype(str).eq("True")]
    lv = {"piezo2026": P.level_final}
    for db in ["curie2018", "curie2025"]:
        d = pd.read_csv(OTH / f"{db}_clean.csv", low_memory=False); lv[db] = d[~d.duplicate].level
    d = pd.read_csv(OTH / "dielectric_clean.csv", low_memory=False); lv["dielectric2022"] = d[~d.duplicate].level
    cats = [("exact", "exact formula"), ("family", "family / doped, unquantified"),
            ("molecular", "molecule / polymer"), ("unresolved", "unresolved"), ("other", "ambiguous / junk")]
    shade = ["#257de0", "#8fbcef", "#c9ccd1", "#f47230", "#6b7079"]
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    for i, (db, s) in enumerate(lv.items()):
        s = s.replace({"doped_unquantified": "family", "polymer": "molecular", "ambiguous": "other", "junk": "other",
                       "error": "other"})
        frac = s.value_counts(normalize=True)
        left = 0
        for (c, lab), col in zip(cats, shade):
            w = frac.get(c, 0)
            ax.barh(i, w, left=left, color=col, height=0.62, edgecolor="white", linewidth=1.5,
                    label=lab if i == 0 else None)
            if w > 0.06:
                ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if c in ("exact", "unresolved") else INK)
            left += w
        ax.text(1.01, i, f"n = {len(s):,}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(lv)), [DBN[k] for k in lv]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.grid(False)
    ax.set_xlabel("share of unique records, by what the compound name resolves to")
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=7.5, handlelength=1)
    save(fig, "fig3_resolution")


# ---------------------------------------------------------------- Fig. 4: cross-database T_C
def fig_crossdb():
    T = pd.read_csv(OTH / "tc_all.csv", low_memory=False)
    T["flags"] = T["flags"].fillna("")
    b = T[(T.property == "TC") & T.formula.notna() & ~T.duplicate.astype(bool) & T.value.between(1, 2500)
          & ~T["flags"].str.contains("implausible") & T.kind.isin(["ferroelectric", "ferroelectric_likely"])]
    S = pd.read_csv(OTH / "crossdb_same_doi.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    for ax, other in zip(axs[:2], ["curie2018", "curie2025"]):
        m = pd.read_csv(OTH / f"crossdb_independent_piezo2026~{other}_ferroelectric.csv", index_col=0)
        k = m.index; ma, mb = m.a, m.b   # same numbers as crossdb.py (independent papers, ferroelectric kinds)
        x, y = ma[k].values, mb[k].values
        ax.plot([0, 1900], [0, 1900], color=GRAY, lw=1)
        ax.fill_between([0, 1900], [-100, 1800], [100, 2000], color=GRAY, alpha=0.12, lw=0)
        ax.scatter(x, y, s=12, color=DBC[other], alpha=0.75, edgecolor="white", linewidth=0.4)
        d = np.abs(x - y)
        ax.set(xlim=(0, 1900), ylim=(0, 1900), xlabel="$T_C$, piezo database (K)", ylabel=f"$T_C$, {DBN[other]} (K)")
        ax.text(0.03, 0.97, f"{len(k)} compositions\nmedian |Δ| = {np.median(d):.0f} K\n≤100 K: {np.mean(d <= 100):.0%}",
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
        ax.set_aspect("equal")
    ax = axs[2]
    g = S.groupby("pair").match.agg(["mean", "size"]).reindex(
        ["piezo2026~curie2018", "piezo2026~curie2025", "curie2018~curie2025"])
    lab = ["Piezo vs Curie 2018", "Piezo vs Curie 2025", "Curie 2018 vs 2025"]
    ax.barh(range(3), g["mean"], color=["#f47230", "#00b894", GRAY], height=0.6)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(m - 0.02, i, f"{m:.0%}", ha="right", va="center", fontsize=7.5, color="white")
        ax.text(0.02, i + 0.42, f"{lab[i]} (n={n:,})", va="center", fontsize=7, color=INK)
    ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(2.75, -0.45); ax.grid(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("same paper and compound:\ncommon value extracted")
    for a, t in zip(axs, "abc"):
        a.text(-0.2, 1.04, f"({t})", transform=a.transAxes, fontweight="bold")
    fig.tight_layout(); save(fig, "fig4_crossdb_tc")


# ---------------------------------------------------------------- Fig. 5: what the T_C records really are
def fig_kinds():
    T = pd.read_csv(OTH / "tc_all.csv", low_memory=False)
    T = T[(T.property == "TC") & ~T.duplicate.astype(bool)]
    order = [("ferroelectric", "ferroelectric (text)"), ("ferroelectric_likely", "ferroelectric (chemistry)"),
             ("ambiguous_text", "ambiguous text"), ("magnetic", "magnetic (text)"),
             ("magnetic_likely", "magnetic (chemistry)"), ("superconducting", "superconducting"), ("unknown", "no formula")]
    col = ["#257de0", "#8fbcef", "#6b7079", "#f47230", "#f9b48f", "#00b894", "#e6e8eb"]
    hatch = {"ferroelectric_likely": "////", "magnetic_likely": "////"}   # chemistry-based: hatched
    plt.rcParams["hatch.color"] = "white"; plt.rcParams["hatch.linewidth"] = 0.8
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    for i, db in enumerate(["piezo2026", "curie2018", "curie2025"]):
        f = T[T.db == db].kind.value_counts(normalize=True); left = 0
        for (k, lab), c in zip(order, col):
            w = f.get(k, 0)
            ax.barh(i, w, left=left, color=c, height=0.62, edgecolor="white", linewidth=1.5, hatch=hatch.get(k),
                    label=lab if i == 0 else None)
            if w > 0.06:
                ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if k in ("ferroelectric", "magnetic", "ambiguous_text") else INK,
                        bbox=dict(fc=c, ec="none", pad=0.6) if k in hatch else None)
            left += w
    ax.set_yticks(range(3), [DBN[k] for k in ["piezo2026", "curie2018", "curie2025"]]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.grid(False); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel('share of unique "Curie temperature" records, by transition type (keyword + chemistry classifier)')
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=7, handlelength=1)
    save(fig, "fig5_transition_kinds")


# ---------------------------------------------------------------- Fig. 6: consequences for ML
def fig_ml():
    S = pd.read_csv(RES / "statsA_splits.csv"); N = pd.read_csv(RES / "statsA_noise_injection.csv")
    L = pd.read_csv(RES / "statsA_learning_curves.csv"); C = pd.read_csv(RES / "statsA_noise_ceiling.csv").set_index("target")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    splits = ["record-random", "DOI-grouped", "formula-grouped", "time (new formulas)"]
    for row, t in enumerate(["d33", "TC"]):
        ax = axs[row, 0]
        s = S[(S.target == t) & (S.model == "LightGBM")].groupby("split").R2.agg(["mean", "std"]).reindex(splits)
        ax.barh(range(4), s["mean"], xerr=s["std"], color=[GRAY, "#8fbcef", "#257de0", "#257de0"], height=0.6,
                error_kw={"lw": 1, "capsize": 2})
        ax.set_yticks(range(4), ["random records", "by paper (DOI)", "by composition", "time split"], fontsize=7.5)
        ax.invert_yaxis(); ax.set_xlim(0, 0.85); ax.set_xticks([0, 0.25, 0.5, 0.75]); ax.set_xlabel("record-level $R^2$ (LightGBM)")
        ax = axs[row, 1]
        n = N[N.target == t].groupby("rate").R2.agg(["mean", "std"])
        ax.errorbar(n.index * 100, n["mean"], yerr=n["std"], color="#257de0", marker="o", ms=4, lw=2, capsize=2)
        ax.axhline(C.loc[t, "R2_ceiling"], color="#f47230", lw=1.5, ls="--")
        ax.text(48, C.loc[t, "R2_ceiling"] + 0.02, "reproducibility ceiling", ha="right", fontsize=7, color=INK)
        ax.set(xlabel="training labels replaced (%)", ylabel="per-composition $R^2$\n(unmodified test folds)", ylim=(0, 1))
        ax = axs[row, 2]
        l = L[L.target == t].groupby("n_train").R2.agg(["mean", "std"])
        ax.errorbar(l.index, l["mean"], yerr=l["std"], color="#257de0", marker="o", ms=4, lw=2, capsize=2)
        ax.axhline(C.loc[t, "R2_ceiling"], color="#f47230", lw=1.5, ls="--")
        ax.set(xlabel="training compositions", ylabel="per-composition $R^2$", ylim=(0, 1))
        axs[row, 0].set_title(("$d_{33}$" if t == "d33" else "$T_C$") + ": evaluation protocol (records)", fontsize=9, loc="left")
        axs[row, 1].set_title("label-noise injection", fontsize=9, loc="left")
        axs[row, 2].set_title("learning curve", fontsize=9, loc="left")
    fig.tight_layout(); save(fig, "fig7_ml_evaluation")


# ---------------------------------------------------------------- Fig. 7: clean data beats more data
def fig_augment():
    """Paired change in MAE versus 'piezo only' over the same 25 folds (mean ± 95% CI of the paired differences)."""
    from scipy.stats import t as tdist
    sys.path.insert(0, str(ROOT / "modeling")); from baselines import corrected_ttest
    M = pd.read_csv(RES / "tc_augment_metrics.csv")
    fg = M[M.split == "formula-grouped"].sort_values(["rep", "fold"])
    base = fg[fg.variant == "piezo only"].MAE.values
    rows = [("+ Curie FE-confirmed", "+146 text-confirmed\nferroelectric $T_C$", "#257de0"),
            ("+ Curie FE-likely (all)", "+736 text- or chemistry-\nlabelled ferroelectric $T_C$", "#8fbcef")]
    fig, ax = plt.subplots(figsize=(3.6, 1.7))
    ax.axvline(0, color=GRAY, lw=1)
    for i, (v, lab, c) in enumerate(rows):
        dlt = fg[fg.variant == v].MAE.values - base
        # corrected (Nadeau-Bengio) 95% CI: variance inflated for overlapping training sets of repeated CV
        ci = tdist.ppf(0.975, len(dlt) - 1) * np.sqrt((1 / len(dlt) + 0.25) * dlt.var(ddof=1))
        ax.errorbar(dlt.mean(), i, xerr=ci, fmt="o", ms=6, color=c, lw=2, capsize=3)
        ax.text(dlt.mean(), i - 0.22, f"{dlt.mean():+.1f} K  (p = {corrected_ttest(dlt):.2g})".replace("-", "\u2212"),
                va="bottom", ha="center", fontsize=7.5, color=INK, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_yticks(range(2), [r[1] for r in rows], fontsize=7.5); ax.set_ylim(1.5, -0.7)
    ax.set_xlim(-18, 14); ax.set_xlabel("$\\Delta$MAE vs piezo only (K), paired over 25 folds")
    save(fig, "fig8_augmentation")



# ---------------------------------------------------------------- Fig. 8: rule-based (CDE) vs LLM-extracted (NEMAD)
def fig_nemad():
    A = pd.read_csv(OTH / "nemad_agreement.csv")
    A = A[(A.property == "TC") & (A.scope == "magnetic")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    for ax, db in zip(axs[:2], ["curie2018", "curie2025"]):
        a = A[A.pair == f"{db}~nemad"]
        ax.plot([0, 1500], [0, 1500], color=GRAY, lw=1)
        ax.fill_between([0, 1500], [-100, 1400], [100, 1600], color=GRAY, alpha=0.12, lw=0)
        ax.scatter(a.cde, a.nemad, s=6, color=DBC[db], alpha=0.5, edgecolor="none")
        d = a.absdiff
        ax.set(xlim=(0, 1500), ylim=(0, 1500), xlabel=f"$T_C$, {DBN[db]} (K)", ylabel="$T_C$, NEMAD (K)")
        ax.text(0.03, 0.97, f"{len(a):,} compositions\nmedian |Δ| = {np.median(d):.1f} K\n≤100 K: {np.mean(d <= 100):.0%}",
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
        ax.set_aspect("equal")
    ax = axs[2]
    txt = (OTH / "nemad_summary.txt").read_text()
    import re
    ref = re.search(r"reference curie2018~curie2025 TC magnetic: n=(\d+) median ([\d.]+) K, <=25K ([\d.]+), <=100K ([\d.]+)", txt)
    rows = [("Curie 2018 vs NEMAD", A[A.pair == "curie2018~nemad"].absdiff, "#f47230"),
            ("Curie 2025 vs NEMAD", A[A.pair == "curie2025~nemad"].absdiff, "#00b894")]
    vals = [((d <= 25).mean(), (d <= 100).mean(), len(d), c, l) for l, d, c in rows]
    vals.append((float(ref.group(3)), float(ref.group(4)), int(ref.group(1)), GRAY, "Curie 2018 vs 2025"))
    for i, (w25, w100, n, c, l) in enumerate(vals):
        ax.barh(i, w100, color=c, alpha=0.35, height=0.6)
        ax.barh(i, w25, color=c, height=0.6)
        ax.text(w25 - 0.02, i, f"{w25:.0%}", ha="right", va="center", fontsize=7.5, color="white")
        ax.text(0.02, i + 0.42, f"{l} (n={n:,})", va="center", fontsize=7, color=INK)
    ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(2.75, -0.45); ax.grid(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("compositions agreeing\nwithin 25 K (dark) / 100 K (light)")
    for a, t in zip(axs, "abc"):
        a.text(-0.32 if t != "c" else -0.2, 1.06, f"({t})", transform=a.transAxes, fontweight="bold")
    fig.tight_layout(); save(fig, "fig6_nemad")



# ---------------------------------------------------------------- Fig. 3: workflow ablation (boost)
def fig_ablation():
    A = pd.read_csv(RES / "ablation_summary.csv")
    C = pd.read_csv(RES / "statsA_noise_ceiling.csv").set_index("target")
    stages = ["S0", "S0b", "S1", "S2", "S3", "S4"]
    NAME = {"S0": "As\nreleased", "S0b": "As rel.,\nbulk only", "S1": "+ rule\nresolver", "S2": "+ local\nLLM",
            "S3": "+ flags", "S4": "+ filters"}
    COL = {"S0": GRAY, "S0b": "#c9ccd1", "S1": "#b9d4f5", "S2": "#8fbcef", "S3": "#5a9be6", "S4": "#257de0"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [6, 5]})
    for ax, t, lab, tag in zip(axs, ["d33", "TC"], ["$\\log_{10} d_{33}$", "$T_C$"], "ab"):
        a = A[A.target == t].set_index("stage")
        st_t = [s for s in stages if s in a.index]; a = a.loc[st_t]
        names = [NAME[s] for s in st_t]; x = np.arange(len(st_t))
        ax.bar(x, a.R2, yerr=a.R2_sd, color=[COL[s] for s in st_t], width=0.62, capsize=2,
               hatch=["////" if s == "S0b" else None for s in st_t], edgecolor="white", lw=0,
               error_kw=dict(ecolor=INK, lw=0.8))
        for i, v in enumerate(a.R2):
            ax.text(i, v + a.R2_sd.iloc[i] + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        if t in C.index:
            c = float(C.loc[t, "R2_ceiling"]); ax.axhline(c, ls="--", color=INK, lw=1)
            ax.text(len(st_t) - 0.55, c + 0.01, f"ceiling {c:.2f}", ha="right", va="bottom", fontsize=7.5, color=INK)
        mae0, mae4 = a.loc["S0", "MAE"], a.loc["S4", "MAE"]
        ax.set_title(f"{lab}: MAE {100*(mae4-mae0)/mae0:+.0f}% (S0$\\to$S4)".replace("-", "\u2212"), fontsize=9, color=INK)
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.5); ax.set_ylim(0, 0.9)
        ax.set_ylabel("$R^2$ (held-out compositions)")
        ax.grid(axis="x", visible=False)
        ax.text(-0.22 if t == "TC" else -0.19, 1.04, f"({tag})", transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout(); save(fig, "fig2_ablation")
    # table rows: R2 per stage and property, and relative MAE change S0 -> S4
    props = ["d33", "TC", "kp", "Ec", "Pr", "Qm"]
    lab = {"S0": "S0 As released", "S0b": "S0b As released, bulk $d_{33}$ (control)",
           "S1": "S1 + rule resolver, bulk $d_{33}$ (M2)", "S2": "S2 + local LLM (M2)",
           "S3": "S3 + flags (M1)", "S4": "S4 + filters (M3)"}
    rows = []
    for st in stages:
        cells = []
        for t in props:
            r = A[(A.target == t) & (A.stage == st)]
            cells.append(f"{r.iloc[0].R2:.2f}".replace("-", "$-$") if len(r) else "--")
        rows.append(lab[st] + " & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    cells = []
    for t in props:
        a = A[A.target == t].set_index("stage")
        d = 100 * (a.loc["S4", "MAE"] - a.loc["S0", "MAE"]) / a.loc["S0", "MAE"]; p = a.loc["S4", "p_vs_S0"]
        cells.append(f"{d:+.0f}\\%".replace("-", "$-$") + ("$^{*}$" if p < 0.05 else ""))
    rows.append("MAE change S0$\\to$S4 & " + " & ".join(cells) + " \\\\")
    out = FIG.parent / "tables"; out.mkdir(exist_ok=True)
    (out / "ablation_rows.tex").write_text("\n".join(rows) + "\n"); print("wrote tables/ablation_rows.tex")

if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["resolution", "ablation", "crossdb", "kinds", "ml", "augment", "nemad"]
    for t in todo:
        globals()[f"fig_{t}"]()

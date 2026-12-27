# An open workflow for turning auto-generated materials databases into machine-learning-ready data (code and data)

Code for: F. Suñol, C. Cazorla, J. E. García, *An open workflow for turning auto-generated materials databases into machine-learning-ready data: text-mined piezoelectrics and ferroics* (submitted).

The code curates four ChemDataExtractor databases: piezoelectric (2026), dielectric (2022) and Curie/Néel (2018 and 2025).
It also compares the Curie/Néel databases with NEMAD, a magnetic database extracted with large language models (Itani, Zhang & Zang, Nat. Commun. 16, 9415, 2025; data: Zenodo 10.5281/zenodo.17042814, CC-BY 4.0).
The workflow resolves compound names to formulas (rules plus an extractive local LLM), normalises units and labels, checks consistency between databases without human labels, and evaluates and improves machine-learning models; `modeling/ablation.py` measures the gain of each stage.

Archived version: [doi:10.5281/zenodo.25487628](https://doi.org/10.5281/zenodo.25487628)

## Curated data

The curated databases are in `curated_data/` as CSV files, ready to use without running the workflow; `curated_data/README.md` describes every column.
For machine learning on piezoelectric properties, start with `curated_data/ml_ready.csv`.

## Reproduce the paper

```bash
git clone https://github.com/FS-UPC/ML-piezoDB-A.git && cd ML-piezoDB-A
./run_all.sh            # about 2-3.5 h on a desktop CPU; writes figures and table rows to paper_output/
./run_all.sh --llm      # also re-run the local LLM (needs Ollama + qwen2.5:7b, digest 845dbda0ea48)
```

| Paper item | Produced by | File |
|---|---|---|
| Table 1 (databases) | `other_dbs/clean_other.py`, `curation/step3_merge.py` | `other_dbs/output/clean_summary.txt`, `curation/output/step3_summary.txt` |
| Table 2, Fig. 2 (workflow ablation) | `modeling/ablation.py`, `figures_A.py` | `modeling/results/ablation_summary.txt`, `fig2_ablation.pdf` |
| Table 3 (robustness: filtered baseline, other test labels) | `modeling/robustness.py` | `modeling/results/robustness_summary.txt` |
| Table 4 (validation) | `curation/validation_stats.py` | `curation/output/validation_stats.csv` |
| Table 5 (protocols, ceiling) | `modeling/stats_repeats.py` | `modeling/results/statsA_*.csv` |
| Fig. 3 (name resolution) | `paper_figs/figures_A.py` | `fig3_resolution.pdf` |
| Fig. 4 (cross-database T_C) | `other_dbs/crossdb.py`, `figures_A.py` | `fig4_crossdb_tc.pdf` |
| Fig. 5 (transition types) | `other_dbs/clean_other.py`, `figures_A.py` | `fig5_transition_kinds.pdf` |
| Fig. 6 (rule-based vs LLM, NEMAD) | `other_dbs/nemad_compare.py`, `figures_A.py` | `fig6_nemad.pdf`, `other_dbs/output/nemad_summary.txt` |
| Fig. 7 (ML-aware evaluation) | `modeling/stats_repeats.py`, `figures_A.py` | `fig7_ml_evaluation.pdf` |
| Fig. 8 (quality-aware augmentation) | `modeling/tc_augment.py`, `figures_A.py` | `fig8_augmentation.pdf` |
| Graphical abstract | `paper_figs/graphical_abstract_A.py` | `graphical-abstract.pdf` |

## The local LLM step

Names that the rules cannot resolve are sent to Qwen2.5-7B-Instruct, run locally with Ollama at temperature 0.
The model may only copy the span of the sentence that states the composition. The span is accepted only if:
- it occurs verbatim in the sentence;
- every variable in it is defined in the text;
- it contains every element of the name.

Accepted spans are then resolved by the same rules.
The outputs used in the paper are cached in `curation/output/llm_results.jsonl`.
Re-running the LLM can give slightly different outputs on other hardware.

## Installation

Tested on Debian 13, Python 3.13.5; the GPU steps were run on an NVIDIA RTX 5060 Ti (CUDA 12.8). See `environment_info.txt`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock     # exact versions used in the paper
./download_data.sh                              # public databases, checked against md5 sums
```

## Repository layout

| Folder | Content |
|---|---|
| `curation/` | Curation of the piezoelectric database. `resolver.py` and `acronyms.py` turn compound names into formulas; `step1_build.py` normalises units, sets flags and runs the rule-based resolver; `step2_llm.py` runs the local LLM in extractive mode; `step3_merge.py` merges the results and builds `ml_ready.csv`; `validation_stats.py` computes the validation table. `test_resolver.py` holds the unit tests. |
| `curation/output/` | **Cached inputs that cannot be regenerated deterministically**: LLM outputs (`llm_results.jsonl`, `llm_queue_run1.csv`, the two LLM trials), the validation sample and its annotations (LLM judges and expert). Everything else in this folder is regenerated. |
| `other_dbs/` | Cleaning of the dielectric and Curie/Néel databases into one schema (`clean_other.py`), cross-database consistency (`crossdb.py`), and the feasibility check (`feasibility.py`). |
| `modeling/` | ML: Magpie features and LightGBM (`baselines.py`); Roost- and CrabNet-type networks (`deep.py`); JARVIS pretraining and transfer (`pretrain.py`); T_C augmentation (`tc_augment.py`); repeated protocols, noise ceiling, label noise and learning curves (`stats_repeats.py`). |
| `paper_figs/` | Figure and table scripts of the paper. |

## Determinism

With the cached LLM outputs, the curation is deterministic: two complete runs give byte-identical `master_curated.csv`, `ml_ready.csv` and baseline metrics.
All random splits and model seeds are fixed. GPU training of the neural networks can differ in the last digit between hardware and driver versions.

## Data licences and citation

The four source databases are published under CC-BY 4.0. Please cite them:
- Z. Tang and J. M. Cole, *Sci. Data* (2026), doi:10.1038/s41597-026-08987-2 (piezoelectric)
- J. Zhao and J. M. Cole, *Sci. Data* 9, 192 (2022), doi:10.1038/s41597-022-01295-5 (dielectric / refractive index)
- C. J. Court and J. M. Cole, *Sci. Data* 5, 180111 (2018), doi:10.1038/sdata.2018.111 (Curie/Néel)
- C. R. Kelly and J. M. Cole, *Sci. Data* 12, 2000 (2025), doi:10.1038/s41597-025-06244-6 (Curie/Néel)

JARVIS-DFT: K. Choudhary et al., *npj Comput. Mater.* 6, 173 (2020), doi:10.1038/s41524-020-00440-1.

The code is released under the MIT licence (`LICENSE`). Curated data derived from the databases above are released under CC-BY 4.0.

# Curation pipeline for the CDE piezoelectric database (Tang & Cole, Sci. Data 2026)

Python env: `../.venv` (see `../requirements.lock`). Run everything from this folder.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `step1_build.py` | Unit normalisation (pC/N, K, µC/cm², kV/cm, k as fraction), quality flags, duplicate/echo marking, rule-based name → composition (`resolver.py` + `acronyms.py`), subsidiary linking | `output/master_step1.csv`, `output/llm_queue.csv`, `output/subsidiary_step1.csv`, `output/step1_summary.txt` |
| 2 | `step2_llm.py` | Local LLM (Ollama, qwen2.5:7b, temperature 0) in **extractive** mode: for each unresolved (name, DOI) it may only copy the span of the sentence that states the composition and the values of its variables. The span is accepted if it occurs verbatim, its variables are stated and it contains every element of the name; it is then resolved by `resolver.py`. A first, generative mode (the model writes the formula) was abandoned: it invented stoichiometries (`output/llm_trial_v1_generative.jsonl`). | `output/llm_results.jsonl` (resumable, cached) |
| 3 | `step3_merge.py` | Merge rules + LLM, recover unspecified d_ij from the sentence, build the model-ready set and the stratified validation sample (never overwritten) | `output/master_curated.csv`, `output/ml_ready.csv`, `output/validation_sample.csv`, `output/step3_summary.txt` |
| 4 | `validation_stats.py` | Accuracy with Wilson CIs from the annotated sample (expert labels override LLM-judge labels); Cohen's kappa of each LLM judge vs the expert | `output/validation_stats.csv`, `output/judge_agreement.csv` |

Tests: `../.venv/bin/python test_resolver.py`

## Resolution levels
- `exact`: full stoichiometry (`nominal_assumed=True` if a conventional default was used, e.g. KNN = K0.5Na0.5NbO3)
- `doped_unquantified`: host known, dopant amount not given
- `family`: chemical system known, fractions unknown (PZT, PMN-PT, "KNN-based")
- `ambiguous`: acronym with several meanings (BZT, SBN, CBN …)
- `polymer`: polymers / organics / cements (kept separately)
- `junk`: not a material (space group, device, technique)
- `unresolved`: needs context (LLM or full text)

## Key record flags (`flags` column)
`TC_K_suspicious_maybe_C`, `from_2Pr`, `implausible_high`, `k_percent_but_fraction`, `range_mean`, `zero_or_negative`;
plus boolean columns `duplicate`, `possibly_quoted`, `echo_multi_doi`, `textured`.

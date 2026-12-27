# Curated databases

These files are the curated databases described in the paper. They are ready to use: you do not need to run the workflow.
They are copies of what the workflow writes to `curation/output/` and `other_dbs/output/`.
Licence: CC-BY 4.0. Please also cite the source databases listed in the main `README.md`.

| File | Records | Content |
|---|---|---|
| `ml_ready.csv` | 7,619 | Piezoelectric database, model-ready records only: exact formula, no duplicates, no severe flag. **Start here for machine learning.** |
| `master_curated.csv` | 21,771 | Piezoelectric database, all records with their resolution level and flags |
| `curie2018_clean.csv` | 39,822 | Curie/Néel temperatures, 2018 database |
| `curie2025_clean.csv` | 56,037 | Curie/Néel temperatures, 2025 database |
| `dielectric_clean.csv` | 109,880 | Relative permittivity and refractive index, 2022 database |

All files are UTF-8 CSV with one record per row. Empty cells mean "not available". Except in `ml_ready.csv`, exact duplicates are kept and marked, so filter on `duplicate == False` to get unique records.
The chemistry, identical-value and outlier filters of module M3 are not applied to `ml_ready.csv`; `modeling/baselines.py` applies them for each target property.

## Columns in all files

| Column | Meaning |
|---|---|
| `record_id` | Identifier of the record |
| `property` | Piezoelectric files: `dij`, `TC`, `P` (polarisation), `Ec`, `k` (coupling factor), `Qm`. Curie/Néel: `TC`, `TN`. Dielectric: `eps_r`, `n` |
| `value` | Value in common units: pC/N, K, uC/cm2, kV/cm; coupling factors as fractions; `Qm`, `eps_r` and `n` without units |
| `name_raw` | Compound name as released in the source database |
| `level` | Resolution level given by the rules: `exact`, `family`, `doped_unquantified`, `ambiguous`, `polymer` or `molecular`, `junk`, `unresolved` |
| `formula` | Formula given by the rules |
| `flags` | Flags raised during unit conversion and checks, such as implausible values or recovered components |
| `duplicate` | True if DOI, name, property and value repeat an earlier record |
| `echo_multi_doi` | Same value for the same compound in several papers. **The threshold differs:** three or more papers in the Curie/Néel and dielectric files, as in the paper; two or more papers, for formulas resolved by the rules, in the piezoelectric files |
| `doi` | DOI of the source paper |
| `sentence` | Source sentence, where the source database has it: none in `curie2018_clean.csv`, about 15% of the records in `dielectric_clean.csv` |

## Additional columns in the piezoelectric files

| Column | Meaning |
|---|---|
| `formula_final`, `level_final` | **Final formula and resolution level, after the language-model step. Use these.** |
| `source` | Origin of the final formula: `rules` or `llm_span` |
| `specifier` | Component or type, such as `d33`, `Pr`, `kp` |
| `unit` | Unit of `value` |
| `raw_value`, `raw_units`, `specifier_raw` | Value, unit and specifier as released |
| `names_all`, `labels` | All names and sample labels stored for the record |
| `system` | Normalised name of the compound or solid solution |
| `nominal_assumed` | True if an acronym was given its nominal composition (such as K0.5Na0.5NbO3 for KNN). Filter on False to keep only explicit compositions |
| `dopants`, `name_tags`, `resolve_note` | Additives, descriptors and notes from the resolver |
| `morphology`, `textured` | Sample form (`ceramic`, `film`, `crystal`, `composite`) and whether it is textured |
| `possibly_quoted` | True if the sentence suggests that the value is quoted from earlier work |
| `confidence` | Extraction confidence given by the source database |
| `year` | Publication year read from the DOI, where possible |
| `llm_status`, `llm_formula`, `llm_system`, `llm_span`, `llm_variables`, `llm_check` | Output of the language-model step and result of its verification |
| `llm_is_material`, `llm_says_not_material` | Language-model opinion on whether the name is a material. It is only a hint and is not used as a filter |

## Additional columns in the other files

| Column | Meaning |
|---|---|
| `db` | Source database |
| `formula_source` | `rules`, or `db_normalised` if taken from the normalised name of the source database |
| `chem` | Reason why the formula fails the chemistry rules for ferroelectrics (`element`, `no_anion`, `magnetic_only`, `not_charge_balanced`, `parse_error`); empty if it passes or there is no formula |
| `kind` | Curie/Néel files: transition type. `_likely` means that it was inferred from chemistry, not from the sentence |
| `names_all`, `specifier_raw`, `confidence` | As in the piezoelectric files (Curie/Néel files, where available) |
| `frequency`, `wavelength`, `db_warning`, `db_normalised`, `formula_db`, `year`, `morphology` | Dielectric file: measurement conditions, warning and normalised name of the source database, the formula parsed from that name, year and sample form |

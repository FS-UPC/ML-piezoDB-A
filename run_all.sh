#!/usr/bin/env bash
# Paper A (open curation workflow): rebuild every number, table and figure from the raw databases.
#   ./run_all.sh          about 2-3.5 h on a desktop CPU (most of it in modeling/stats_repeats.py, ablation.py and robustness.py)
#   ./run_all.sh --llm    also re-run the local LLM step (Ollama + qwen2.5:7b, digest 845dbda0ea48; about 1 h on a GPU)
# Figures and table rows are written to paper_output/ (override with PAPER_A_DIR).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$PWD/.venv/bin/python}"
export PAPER_A_DIR="${PAPER_A_DIR:-$PWD/paper_output}"
LLM=0; for a in "$@"; do case $a in --llm) LLM=1 ;; *) echo "unknown option $a"; exit 1 ;; esac; done

echo "== curation: unit tests";  (cd curation && $PY test_resolver.py)
echo "== curation: step 1, units, flags, rule-based resolver"; (cd curation && $PY step1_build.py)
if [ $LLM = 1 ]; then
  echo "== curation: step 2, local LLM (extractive)"
  (cd curation && cp output/llm_queue.csv output/llm_queue_run1.csv && mv -f output/llm_results.jsonl output/llm_results.prev.jsonl 2>/dev/null; $PY step2_llm.py --model qwen2.5:7b)
else
  echo "== curation: step 2 skipped, using the cached LLM outputs (output/llm_results.jsonl)"
fi
echo "== curation: step 3, merge";             (cd curation && $PY step3_merge.py)
echo "== validation statistics (Table 4)";     (cd curation && $PY validation_stats.py)
echo "== other databases: clean, cross-database consistency"; (cd other_dbs && $PY clean_other.py && $PY crossdb.py && $PY nemad_compare.py)
echo "== ML: baselines";                        (cd modeling && $PY baselines.py)
echo "== ML: workflow ablation (stage by stage)"; (cd modeling && $PY ablation.py)
echo "== ML: robustness of the ablation (filtered baseline, other test labels)"; (cd modeling && $PY robustness.py)
echo "== ML: protocols, noise ceiling, label noise, learning curves"; (cd modeling && $PY stats_repeats.py)
echo "== ML: T_C augmentation (clean vs more)"; (cd modeling && $PY tc_augment.py)
echo "== figures";                              (cd paper_figs && $PY figures_A.py && PAPER_A_GA_DIR="$PAPER_A_DIR" $PY graphical_abstract_A.py)
echo "done: see $PAPER_A_DIR"

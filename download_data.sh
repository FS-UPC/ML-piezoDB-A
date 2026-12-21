#!/usr/bin/env bash
# Download the four public ChemDataExtractor databases, the LLM-generated NEMAD database (and, with --jarvis, JARVIS-DFT dft_3d) and check them.
# All are CC-BY 4.0. Run from the repository root:  ./download_data.sh [--jarvis]
set -euo pipefail
cd "$(dirname "$0")"
get() {  # url  dest  md5
  if [ -f "$2" ] && [ "$(md5sum "$2" | cut -d' ' -f1)" = "$3" ]; then echo "ok   $2"; return; fi
  mkdir -p "$(dirname "$2")"; echo "get  $2"; curl -sSL --fail -o "$2" "$1"
  [ "$(md5sum "$2" | cut -d' ' -f1)" = "$3" ] || { echo "MD5 mismatch for $2 (the deposit may have changed)"; exit 1; }
}
# 1. Piezoelectric database, Tang & Cole, Sci. Data (2026), doi:10.6084/m9.figshare.32290920
get https://ndownloader.figshare.com/files/71119773 raw/piezo_database.zip e5c4de90268df3b09c765a3abc4d7ff7
unzip -o -q -j raw/piezo_database.zip "piezo_database/piezo_database/*_database.jsonl" -d .
md5sum -c <<'SUMS'
04bb66ae98b5ca370458f285d4ebf1fb  master_database.jsonl
eb217be0c2284dee33d5032444425a3f  subsidiary_database.jsonl
SUMS
# 2. Dielectric constants and refractive indices, Zhao & Cole, Sci. Data 9, 192 (2022), figshare 12781142
get https://ndownloader.figshare.com/files/33982973 other_dbs/dielectric2022/dielectric_db.csv ff76382ab5f31d0d1e8db2c73806a739
# 3. Curie and Neel temperatures, Court & Cole, Sci. Data 5, 180111 (2018), figshare 5702740
get https://ndownloader.figshare.com/files/9996205 other_dbs/curie2018/magdb.zip 7addd14371b90f42847dd8035e3b928c
unzip -o -q other_dbs/curie2018/magdb.zip -d other_dbs/curie2018
# 4. Curie and Neel temperatures, Kelly & Cole, Sci. Data 12, 2000 (2025), figshare 29559686
get https://ndownloader.figshare.com/files/58482613 other_dbs/curie2025/curie_neel_2025.csv b6f1a56570d12dab0c96e2e4e5f43e97
# 5. NEMAD (LLM-generated magnetic database), Itani, Zhang & Zang, Nat. Commun. 16, 9415 (2025); Zenodo 10.5281/zenodo.17042814 (v1.0)
get "https://zenodo.org/api/records/17042814/files/sumanitani/NEMAD-MagneticML-v1.0.zip/content" data_external/nemad_zip/nemad.zip cc630376e5c7684794d1777fe4e91207
unzip -o -q data_external/nemad_zip/nemad.zip "*/Dataset/*" -d data_external/nemad_zip
# 6. JARVIS-DFT dft_3d (release 2025-09-24). Optional: the 11-target table (modeling/data/jarvis_targets.parquet)
#    and the pretrained checkpoint are included; delete them and use --jarvis to rebuild from scratch.
if [ "${1:-}" = "--jarvis" ]; then
  .venv/bin/python - <<'PY'
import pandas as pd
from jarvis.db.figshare import data
pd.DataFrame(data("dft_3d", store_dir="modeling/data")).to_pickle("modeling/data/jarvis_dft_3d.pkl")
PY
  echo "JARVIS: modeling/data/jarvis_dft_3d.pkl (the study used jdft_3d-9-24-2025.json.zip, md5 c3179161ef0d029cf1fa70da463aac6e)"
fi
echo "all data in place"

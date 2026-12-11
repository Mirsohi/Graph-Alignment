#!/usr/bin/env bash
# Regenerate every new output of this package.  CPU only, about 1 minute in total.
# Usage: bash scripts/run_all.sh <supplement code_and_data root> [python]
#   <root> is the extracted supplement (contains code/, data/, v3/); it is only READ.
#   python defaults to `python`; use the pinned environment of the supplement's requirements.txt.
set -euo pipefail
ROOT=$(cd "$1" && pwd); PY=${2:-python}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HERE/outputs/E1" "$HERE/outputs/E2" "$HERE/outputs/E3" "$HERE/figures" "$HERE/tables"
$PY -I "$HERE/scripts/e1_toy.py" "$HERE/outputs/E1" | tee "$HERE/outputs/E1/run.log"
$PY -I "$HERE/scripts/e1_figure.py" "$HERE/outputs/E1" "$HERE/figures"
$PY -I "$HERE/scripts/e1_tables.py" "$HERE/outputs/E1" "$HERE/tables"
$PY -I "$HERE/scripts/e2_witness_quality.py" "$ROOT" "$HERE/outputs/E2" | tee "$HERE/outputs/E2/run.log"
$PY -I "$HERE/scripts/e2_tables.py" "$HERE/outputs/E2" "$HERE/tables"
$PY -I "$HERE/scripts/e3_existing_evidence.py" "$ROOT" "$HERE/outputs/E3" | tee "$HERE/outputs/E3/run.log"
cp "$HERE/outputs/E3/e3_silent_graph_cells.csv" "$HERE/tables/" 2>/dev/null || true
$PY -I "$HERE/scripts/validate_values.py" "$HERE/outputs"

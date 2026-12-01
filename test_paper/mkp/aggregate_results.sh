#!/bin/bash
# test_paper/mkp/aggregate_results.sh — Concatenates the per-instance CSVs (one line each,
# written by parse_result.py) of a results folder into a single CSV with a header.
#
# Usage (from the repository root):
#   bash test_paper/mkp/aggregate_results.sh test_paper/mkp/sld/results > sld_results.csv
#   bash test_paper/mkp/aggregate_results.sh test_paper/mkp/sld/results ref_ > ref_results.csv

set -euo pipefail
TD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${1:?dossier de résultats}"
PREFIX="${2:-}"

python3 "$TD/parse_result.py" --header
cat "$DIR"/"$PREFIX"*.csv
echo "$(ls "$DIR"/"$PREFIX"*.csv | wc -l) lignes depuis $DIR/${PREFIX}*.csv" >&2

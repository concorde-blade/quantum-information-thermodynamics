#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD; py=${PYTHON:-python3}; mode=${1:-all}
case "$mode" in check|paper|all) ;; *) echo 'Usage: bash reproduce.sh [check|paper|all]' >&2; exit 2;; esac
if [[ -d "$root/../../work/一般性定理-区域功损" && "$(basename "$(dirname "$root")")" == outputs ]]; then
  scratch="$root/../../work/一般性定理-区域功损/tmp"
else
  scratch="$root/work/reproduction"
fi
mkdir -p "$scratch/pdfs"; scratch=$(cd "$scratch" && pwd)
export TMPDIR="$scratch" MPLCONFIGDIR="$scratch/mpl" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$mode" != paper ]]; then
  "$py" -B -c 'import sys; sys.exit("Please enable Python assertions") if not __debug__ else None'
  "$py" -B src/verify.py
  "$py" -B src/plot.py
fi
if [[ "$mode" != check ]]; then
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir="$scratch/pdfs" main.tex
  cp "$scratch/pdfs/main.pdf" '从量子链到任意守能演化-区域功损的一般判据与反例.pdf'
fi
echo "Completed: $mode"

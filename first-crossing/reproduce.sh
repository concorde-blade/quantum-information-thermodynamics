#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; root=$PWD; py=${PYTHON:-python3}; mode=${1:-all}
case "$mode" in check|paper|all|audit) ;; *) echo 'usage: bash reproduce.sh [audit|check|paper|all]' >&2; exit 2;; esac
if [[ -d "$root/../../work/第十轮研究" && "$(basename "$(dirname "$root")")" == outputs ]]; then
  tmp="$root/../../work/第十轮研究/tmp"
else
  tmp="$root/work/reproduction"
fi
mkdir -p "$tmp/pdfs";tmp=$(cd "$tmp" && pwd)
export TMPDIR="$tmp" MPLCONFIGDIR="$tmp/mpl" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B - <<'PY'
import hashlib,pathlib
if not __debug__:raise SystemExit('Do not disable Python assertions')
p=pathlib.Path('研究记录.md');assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha256').read_text().split()[0]
PY
if [[ "$mode" != paper ]]; then
  "$py" -B src/audit.py
  "$py" -B src/sharp.py
  if [[ "$mode" != audit ]]; then
    "$py" -B src/check.py
    "$py" -B src/bath.py
  fi
  "$py" -B src/figures.py
fi
if [[ "$mode" == paper || "$mode" == all ]]; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$tmp/pdfs" main.tex
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir="$tmp/pdfs" guide.tex
  cp "$tmp/pdfs/main.pdf" 'First-crossing-ergotropy-and-mutual-information.pdf'
  cp "$tmp/pdfs/guide.pdf" '第十轮研究-首次跨界双侧界的参数分类与证明导读.pdf'
fi
echo "Completed: $mode"

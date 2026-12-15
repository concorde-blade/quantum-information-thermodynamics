#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; root="$PWD"; py=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ -d "$root/../../work/第九轮研究" && "$(basename "$(dirname "$root")")" == outputs ]]; then
  scratch="$root/../../work/第九轮研究/tmp/reproduction"
else
  scratch="$root/work/reproduction"
fi
mkdir -p "$scratch"; scratch="$(cd "$scratch" && pwd)"; export MPLCONFIGDIR="$scratch/mpl" TMPDIR="$scratch"
mode=${1:-full}
case "$mode" in lesson|check|full|paper|all) ;; *) echo 'Usage: bash reproduce.sh [lesson|check|full|paper|all]' >&2; exit 2;; esac
"$py" -B - <<'PY'
import hashlib,pathlib
f=pathlib.Path('计算前约定.md'); h=hashlib.sha256(f.read_bytes()).hexdigest()
if h!=pathlib.Path('计算前约定.sha256').read_text().split()[0] or not __debug__:raise RuntimeError('check design file and enable assertions')
print('Design file SHA-256:',h)
PY
if [[ "$mode" != paper ]]; then "$py" -B src/lesson.py; fi
if [[ "$mode" == full || "$mode" == all ]]; then
  "$py" -B src/thermal.py full
elif [[ "$mode" == check ]]; then
  "$py" -B src/thermal.py
fi
if [[ "$mode" == full || "$mode" == all || "$mode" == check ]]; then
  for job in bounds witness check figures; do echo "Running $job"; "$py" -B "src/$job.py"; done
fi
if [[ "$mode" == paper || "$mode" == all ]]; then
  mkdir -p "$scratch/pdf"
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir="$scratch/pdf" main.tex
  cp "$scratch/pdf/main.pdf" '零净能流下环境关联与固定区域的最大平均可提取功-第九轮研究报告.pdf'
fi
echo "Completed: $mode"

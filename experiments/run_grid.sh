#!/usr/bin/env bash
# 1단계: 활성화별 학습률 그리드(검증 세트만 사용). 6개 병렬, 각 2스레드.
cd "$(dirname "$0")/.."; PY=experiments/.venv/Scripts/python.exe
for act in square poly3 poly3a poly5 poly5a; do for lr in 3e-4 1e-3 3e-3; do echo "$act $lr"; done; done |
  xargs -P 6 -L 1 bash -c '$0 experiments/train_act.py --mode grid --act $1 --lr $2 --epochs 30 --seed 0 --threads 2 > experiments/logs/grid_$1_$2.log 2>&1' $PY
echo grid-done

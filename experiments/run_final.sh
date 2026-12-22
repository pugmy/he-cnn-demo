#!/usr/bin/env bash
# 2단계: 고른 (lr, epochs)로 활성화마다 시드 0~4, 학습 60,000장 전체, 테스트는 끝에서 1번만. 6개 병렬.
cd "$(dirname "$0")/.."; PY=experiments/.venv/Scripts/python.exe
rm -f experiments/results/final.jsonl
$PY - <<'PYEOF' | xargs -P 6 -L 1 bash -c '$0 experiments/train_act.py --mode final --act $1 --lr $2 --epochs $3 --seed $4 --threads 2 > experiments/logs/final_$1_s$4.log 2>&1' $PY
import json
b = json.load(open("experiments/results/best_hparams.json"))
for act, h in b.items():
    for s in range(5): print(act, h["lr"], h["epochs"], s)
PYEOF
echo final-done

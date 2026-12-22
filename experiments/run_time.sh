#!/usr/bin/env bash
# 시간만 다시 재기: 실험 1의 대표 모델 5개를 다른 작업 없이 연달아 200장씩 (같은 시스템 상태에서 비교하려고)
cd "$(dirname "$0")"; mkdir -p results
B="node he_bench.mjs --test test1000.json --images 200 --label exp1-time"
$B --model square_rep --n 8192  --bits 50,35,35,35,60       --scale 35 --out results/exp1.jsonl > /dev/null
$B --model poly3_rep  --n 8192  --bits 50,35,35,35,60       --scale 35 --out results/exp1.jsonl > /dev/null
$B --model poly3a_rep --n 8192  --bits 40,30,30,30,30,40    --scale 30 --out results/exp1.jsonl > /dev/null
$B --model poly5_rep  --n 16384 --bits 60,40,40,40,40,40,60 --scale 40 --out results/exp1.jsonl > /dev/null
$B --model poly5a_rep --n 16384 --bits 60,40,40,40,40,40,60 --scale 40 --out results/exp1.jsonl > /dev/null
$B --model square_rep --n 8192  --bits 50,35,35,35,60       --scale 35 --out results/exp1.jsonl > /dev/null  # 처음과 같은 설정을 마지막에 한 번 더(시스템 상태 변화 확인)
echo done > logs/run_time.log

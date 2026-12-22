#!/usr/bin/env bash
# 3단계: 암호문 평가. 학습 등 다른 무거운 작업을 모두 멈춘 뒤 혼자 돌릴 것(시간 측정 때문).
# 실험 1: 활성화마다 대표 모델, 무작위 1,000장(고정 시드). 실험 2: x² 대표 모델, 200장.
cd "$(dirname "$0")"; mkdir -p results
B="node he_bench.mjs --test test1000.json"
$B --label exp1 --model square_rep --n 8192  --bits 50,35,35,35,60       --scale 35 --images 1000 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly3_rep  --n 8192  --bits 50,35,35,35,60       --scale 35 --images 1000 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly3a_rep --n 8192  --bits 40,30,30,30,30,40    --scale 30 --images 1000 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly5_rep  --n 16384 --bits 60,40,40,40,40,40,60 --scale 40 --images 1000 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly5a_rep --n 16384 --bits 60,40,40,40,40,40,60 --scale 40 --images 1000 --out results/exp1.jsonl > /dev/null
# 보충: 3차(진짜 3차)를 16384에서도 (scale을 키우면 오차가 얼마나 줄어드나) - 200장
$B --label exp1-extra --model poly3a_rep --n 16384 --bits 60,40,40,40,40,60 --scale 40 --images 200 --out results/exp1.jsonl > /dev/null
for cfg in "8192 60,30,30,30,60 30" "8192 50,35,35,35,60 35" "8192 60,40,40,40,38 40" "8192 60,40,40,40,60 40" \
           "16384 60,30,30,30,60 30" "16384 60,35,35,35,60 35" "16384 60,40,40,40,60 40"; do
  set -- $cfg; $B --label exp2 --model square_rep --n $1 --bits $2 --scale $3 --images 200 --out results/exp2.jsonl > /dev/null
done
# 5차(진짜 5차)가 8192에 들어가는지, 3차도 확인
for cfg in "8192 50,35,35,35,35,35,60 35" "8192 40,30,30,30,30,30,40 30" "8192 36,26,26,26,26,26,36 26" "8192 35,25,25,25,25,25,35 25"; do
  set -- $cfg; $B --label exp2-quintic --model poly5a_rep --n $1 --bits $2 --scale $3 --images 200 --out results/exp2.jsonl > /dev/null
done
$B --label exp2-cubic --model poly3a_rep --n 8192 --bits 50,35,35,35,35,60 --scale 35 --images 200 --out results/exp2.jsonl > /dev/null
echo done

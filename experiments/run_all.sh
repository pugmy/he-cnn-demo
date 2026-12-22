#!/usr/bin/env bash
# 실험 1·2 암호화 추론 벤치 전체 실행 (학습은 train_act.py로 먼저). 결과는 results/*.jsonl 에 한 줄씩 쌓임.
# 시간 측정이 왜곡되지 않게 학습·다른 무거운 작업을 멈춘 상태에서 돌릴 것.
cd "$(dirname "$0")"; mkdir -p results
B="node he_bench.mjs"
# ---- 실험 1: 활성화 함수별 (이미지 300장) ----
$B --label exp1 --model square --n 8192  --bits 50,35,35,35,60     --scale 35 --images 300 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly3  --n 8192  --bits 50,35,35,35,60     --scale 35 --images 300 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly3a --n 8192  --bits 40,30,30,30,30,40  --scale 30 --images 300 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly3a --n 16384 --bits 60,40,40,40,40,60  --scale 40 --images 50  --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly5  --n 16384 --bits 60,40,40,40,40,40,60 --scale 40 --images 300 --out results/exp1.jsonl > /dev/null
$B --label exp1 --model poly5a --n 16384 --bits 60,40,40,40,40,40,60 --scale 40 --images 300 --out results/exp1.jsonl > /dev/null
# ---- 실험 2: x^2 모델로 polyModulusDegree x scale (이미지 20장) ----
for cfg in "8192 60,30,30,30,60 30" "8192 50,35,35,35,60 35" "8192 60,40,40,40,38 40" "8192 60,40,40,40,60 40" \
           "16384 60,30,30,30,60 30" "16384 60,35,35,35,60 35" "16384 60,40,40,40,60 40"; do
  set -- $cfg; $B --label exp2 --model square --n $1 --bits $2 --scale $3 --images 20 --out results/exp2.jsonl > /dev/null
done
# ---- 실험 2 보충: 5차(진짜 5차 poly5a)가 8192에 들어가는지 ----
for cfg in "8192 50,35,35,35,35,35,60 35" "8192 40,30,30,30,30,30,40 30" "8192 36,26,26,26,26,26,36 26" "8192 35,25,25,25,25,25,35 25"; do
  set -- $cfg; $B --label exp2-quintic --model poly5a --n $1 --bits $2 --scale $3 --images 20 --out results/exp2.jsonl > /dev/null
done
# 3차도 같이: 8192에서 scale 2^35는 안 들어가고 2^30은 들어가는지
$B --label exp2-cubic --model poly3a --n 8192 --bits 50,35,35,35,35,60 --scale 35 --images 20 --out results/exp2.jsonl > /dev/null
echo done

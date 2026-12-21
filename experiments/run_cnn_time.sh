#!/bin/bash
# 시간만 다시 재기: MLP/CNN을 교대로 3번(200장씩), 평균·표준편차에 더해 중앙값·최솟값도 기록(다른 프로그램이 끼어든 순간에 덜 흔들리는 값). label cnn-time-c. (cnn-time, cnn-time-b는 평균만 기록한 이전 시도)
cd "$(dirname "$0")"
REP=$(python -c "import json;print(json.load(open('results/cnn_seeds.json'))['repSeed'])")
for i in 1 2 3; do
  MODEL=mlp node cnn_bench.mjs --model models/square_rep.json --images 200 --label cnn-time-c --out results/cnn_he.jsonl > /dev/null
  MODEL=cnn node cnn_bench.mjs --model models/cnn_s$REP.json --images 200 --label cnn-time-c --out results/cnn_he.jsonl > /dev/null
done
echo done

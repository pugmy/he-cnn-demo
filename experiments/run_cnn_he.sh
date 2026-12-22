#!/bin/bash
# CNN 대 MLP 암호문 비교: (1) 무작위 1,000장 정확도·일치율·오차·크기, (2) 조용한 상태에서 200장 시간(MLP/CNN 교대 2번). 다른 작업 없이 혼자 돌릴 것.
cd "$(dirname "$0")"
REP=$(python -c "import json;print(json.load(open('results/cnn_seeds.json'))['repSeed'])")
CNN=models/cnn_s$REP.json; MLP=models/square_rep.json
OUT=results/cnn_he.jsonl
MODEL=mlp node cnn_bench.mjs --model $MLP --images 1000 --label cnn-exp --out $OUT > /dev/null
MODEL=cnn node cnn_bench.mjs --model $CNN --images 1000 --label cnn-exp --out $OUT > /dev/null
for i in 1 2; do
  MODEL=mlp node cnn_bench.mjs --model $MLP --images 200 --label cnn-time --out $OUT > /dev/null
  MODEL=cnn node cnn_bench.mjs --model $CNN --images 200 --label cnn-time --out $OUT > /dev/null
done
echo done

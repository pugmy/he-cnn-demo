"""results/grid.jsonl(검증 정확도)에서 활성화별 (lr, epochs) 선택 -> results/best_hparams.json
기준: 검증 정확도 최고. 동률이면 epoch가 짧은 쪽. 테스트 세트는 쓰지 않는다."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(f"{HERE}/results/grid.jsonl", encoding="utf-8")]
best = {}
for r in rows:
    if r["diverged"] and not r["valAccByEpoch"]: continue
    k = r["act"]
    cand = (r["bestValAcc"], -r["bestEpoch"])
    if k not in best or cand > best[k][0]:
        best[k] = (cand, {"lr": r["lr"], "epochs": r["bestEpoch"], "valAcc": r["bestValAcc"]})
out = {k: v[1] for k, v in best.items()}
json.dump(out, open(f"{HERE}/results/best_hparams.json", "w"), indent=2)
print(json.dumps(out, indent=2))

"""results/final.jsonl에서 활성화별 평균·표준편차(시드 5개)를 내고, 테스트 정확도가 중앙값인 시드를 대표 모델로 고른다.
(대표 모델 선택은 결과를 좋게 보이려는 선택이 아니라 '가운데' 모델을 쓰기 위한 것) -> models/<act>_rep.json, results/rep.json, results/seeds.json"""
import json, os, shutil, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(f"{HERE}/results/final.jsonl", encoding="utf-8")]
by = {}
for r in rows: by.setdefault(r["act"], []).append(r)
summary, rep = {}, {}
for act, rs in by.items():
    rs.sort(key=lambda r: r["testAccuracy"])
    accs = [r["testAccuracy"] for r in rs]
    mid = rs[len(rs) // 2]
    summary[act] = {"n": len(rs), "mean": st.mean(accs), "std": st.stdev(accs) if len(rs) > 1 else 0.0, "min": min(accs), "max": max(accs),
                    "lr": rs[0]["lr"], "epochs": rs[0]["epochs"], "seeds": {r["seed"]: r["testAccuracy"] for r in rs},
                    "coef": rs[0]["coef"], "fitInterval": rs[0]["fitInterval"],
                    "z1_fraction_inside_fit_interval_mean": st.mean(r["z1_fraction_inside_fit_interval"] for r in rs)}
    rep[act] = {"seed": mid["seed"], "testAccuracy": mid["testAccuracy"], "z1_min": mid["z1_min"], "z1_max": mid["z1_max"], "logits_abs_max": mid["logits_abs_max"]}
    shutil.copyfile(f"{HERE}/models/{act}_s{mid['seed']}.json", f"{HERE}/models/{act}_rep.json")
json.dump(summary, open(f"{HERE}/results/seeds.json", "w"), indent=2)
json.dump(rep, open(f"{HERE}/results/rep.json", "w"), indent=2)
print(json.dumps({k: (round(v["mean"] * 100, 2), round(v["std"] * 100, 2), rep[k]["seed"]) for k, v in summary.items()}))

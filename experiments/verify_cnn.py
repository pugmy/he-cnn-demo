"""CNN 절의 숫자를 results/*.jsonl에서 다시 계산해 대조한다. 실행: experiments/.venv/Scripts/python experiments/verify_cnn.py (실패하면 AssertionError)"""
import json, math, os, statistics as st
import numpy as np
from torchvision import datasets
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); R = f"{HERE}/results"
J = lambda f: [json.loads(l) for l in open(f"{R}/{f}", encoding="utf-8")]
grid, final, he = J("cnn_grid.jsonl"), J("cnn_final.jsonl"), J("cnn_he.jsonl")
best, seeds, mlp = (json.load(open(f"{R}/{f}")) for f in ("cnn_best.json", "cnn_seeds.json", "seeds.json")); mlp = mlp["square"]
ok = lambda c, m: print(("OK   " if c else "FAIL ") + m) or (c or (_ for _ in ()).throw(AssertionError(m)))

ok(all("testAccuracy" not in r for r in grid) and all(r["mode"] == "grid" for r in grid), "그리드 기록에 테스트 정확도 필드 없음")
src = open(f"{HERE}/train_cnn.py", encoding="utf-8").read()
ok(src.index("te = datasets.MNIST") > src.index("else:\n    Xtr, ytr = Xall, yall"), "train_cnn.py: 테스트 데이터는 final 분기에서만 로드")
b = max(grid, key=lambda r: (r["bestValAcc"], -r["bestEpoch"]))
ok((b["k"], b["stride"], b["channels"], b["lr"], b["bestEpoch"]) == (best["k"], best["stride"], best["channels"], best["lr"], best["epochs"]), f"선택 = 그리드 검증 최고 (k{b['k']} s{b['stride']} c{b['channels']} lr {b['lr']} @{b['bestEpoch']})")
rs = [r for r in final if (r["k"], r["stride"], r["channels"], r["lr"], r["epochs"]) == (best["k"], best["stride"], best["channels"], best["lr"], best["epochs"])]
ok(sorted(r["seed"] for r in rs) == [0, 1, 2, 3, 4], "최종 학습: 선택한 설정으로 시드 0~4 각 1회")
accs = [r["testAccuracy"] for r in sorted(rs, key=lambda r: r["seed"])]
ok(abs(st.mean(accs) - seeds["mean"]) < 1e-12 and abs(st.stdev(accs) - seeds["std"]) < 1e-12, f"평균 {st.mean(accs)*100:.2f}% 표준편차(n-1) {st.stdev(accs)*100:.3f}%p 재계산 일치")
rep = sorted(rs, key=lambda r: r["testAccuracy"])[2]; ok(rep["seed"] == seeds["repSeed"], f"대표 시드 = 중앙값 시드 s{rep['seed']}")
ok(open(f"{ROOT}/model/weights_cnn.json", "rb").read() == open(f"{HERE}/models/cnn_s{rep['seed']}.json", "rb").read(), "model/weights_cnn.json = 대표 시드 모델")
ok(abs(json.load(open(f"{ROOT}/model/stats_cnn.json"))["plaintextAccuracy"] - rep["testAccuracy"]) < 1e-12, "model/stats_cnn.json 정확도 = 대표 시드 테스트 정확도")

# float64 numpy로 합성곱 전체 테스트 정확도를 다시 계산 (학습의 float32와 비교) + 1,000장 평문 정확도
W = json.load(open(f"{ROOT}/model/weights_cnn.json")); c = W["conv"]; k, s, C, O = c["k"], c["stride"], c["channels"], c["outSize"]
cw, cb, W2, b2 = np.array(c["W"]), np.array(c["b"]), np.array(W["W2"]), np.array(W["b2"])
def plain(X):
    X = X.reshape(-1, 28, 28); f = np.zeros((len(X), C, O, O))
    for ky in range(k):
        for kx in range(k):
            patch = X[:, ky:ky + s * (O - 1) + 1:s, kx:kx + s * (O - 1) + 1:s]
            f += cw[None, :, ky, kx, None, None] * patch[:, None]
    f += cb[None, :, None, None]
    return (f * f).reshape(len(X), -1) @ W2.T + b2
te = datasets.MNIST(f"{ROOT}/data", train=False, download=True)
Xte, yte = te.data.numpy() / 255.0, te.targets.numpy()
a_full = (plain(Xte).argmax(1) == yte).mean()
ok(abs(a_full - rep["testAccuracy"]) <= 2e-4, f"float64 재계산 전체 정확도 {a_full*100:.2f}% vs 학습 기록 {rep['testAccuracy']*100:.2f}%")
T = json.load(open(f"{HERE}/models/test1000.json"))
r_cnn = next(r for r in he if r["label"] == "cnn-exp" and r["kind"] == "cnn"); r_mlp = next(r for r in he if r["label"] == "cnn-exp" and r["kind"] == "mlp")
a_sub = (plain(np.array(T["pixels"])).argmax(1) == np.array(T["labels"])).mean()
ok(abs(a_sub - r_cnn["plainAccuracyOnSubset"]) < 1e-12, f"1,000장 평문 정확도 재계산 {a_sub*100:.1f}% = cnn_bench 기록")
ok(r_cnn["images"] == 1000 and r_mlp["images"] == 1000 and r_cnn["predictionAgree"] == 1.0 and r_mlp["predictionAgree"] == 1.0, "두 모델 모두 1,000장, 예측 일치율 100%")
ok(r_cnn["maxLogitError"] < 5e-3, f"CNN logits 최대 오차 {r_cnn['maxLogitError']:.1e} < 5e-3")
# 같은 MLP를 예전 he_bench(별도 구현)로 잰 값과 비교: 정확도·오차가 같은 규모여야 서버 구현이 맞다는 교차 확인
old = next(r for r in J("exp1.jsonl") if r["label"] == "exp1" and r["model"] == "square_rep")
ok(abs(old["encAccuracyOnSubset"] - r_mlp["encAccuracyOnSubset"]) < 1e-12, "MLP 1,000장 암호문 정확도 = 예전 he_bench 결과")
ok(0.5 < r_mlp["maxLogitError"] / old["maxLogitError"] < 2, f"MLP 최대 오차 서버 구현 {r_mlp['maxLogitError']:.1e} vs he_bench {old['maxLogitError']:.1e} (같은 규모)")
tc = {kd: [t for t in he if t["label"] == "cnn-time-c" and t["kind"] == kd] for kd in ("mlp", "cnn")}
ok(all(len(v) == 3 for v in tc.values()), "시간 재측정: MLP/CNN 각 3회")
rat = [c["medianComputeMs"] / m["medianComputeMs"] for m, c in zip(tc["mlp"], tc["cnn"])]
ok(all(r < 1 for r in rat), f"회차마다 CNN이 MLP보다 빠름(중앙값 비 {[round(r, 2) for r in rat]})")
tables = open(f"{R}/tables_cnn.md", encoding="utf-8").read()
ok(f"{seeds['mean']*100:.2f}% ± {seeds['std']*100:.2f}%p" in tables, "tables_cnn.md의 CNN 평균±표준편차 문자열")
print("verify_cnn 통과")

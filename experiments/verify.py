"""보고한 숫자를 results/*.jsonl에서 다시 계산해 RESULTS.md·tables.md와 대조하고, 모델 내보내기/데이터 분리를 점검한다.
사용법: experiments/.venv/Scripts/python experiments/verify.py   (실패하면 AssertionError)"""
import json, math, os, re, statistics as st
import numpy as np
from torchvision import datasets
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
J = lambda f: [json.loads(l) for l in open(f"{HERE}/results/{f}", encoding="utf-8")]
final, grid, exp1, exp2 = J("final.jsonl"), J("grid.jsonl"), J("exp1.jsonl"), J("exp2.jsonl")
seeds, rep, best = (json.load(open(f"{HERE}/results/{f}")) for f in ("seeds.json", "rep.json", "best_hparams.json"))
tables, results_md = open(f"{HERE}/results/tables.md", encoding="utf-8").read(), open(f"{HERE}/RESULTS.md", encoding="utf-8").read()
ok = lambda c, m: print(("OK   " if c else "FAIL ") + m) or (c or (_ for _ in ()).throw(AssertionError(m)))

# 1) 시드 5개: 활성화마다 시드 0~4가 한 번씩, 고른 lr·epoch로 학습됐는지
for act in ["square", "poly3", "poly3a", "poly5", "poly5a"]:
    rs = [r for r in final if r["act"] == act]
    ok(sorted(r["seed"] for r in rs) == [0, 1, 2, 3, 4], f"{act}: 최종 학습 시드 0~4 각 1회")
    ok(all(r["lr"] == best[act]["lr"] and r["epochs"] == best[act]["epochs"] for r in rs), f"{act}: lr={best[act]['lr']} epochs={best[act]['epochs']} 로 학습")
    accs = [r["testAccuracy"] for r in rs]
    ok(abs(st.mean(accs) - seeds[act]["mean"]) < 1e-12 and abs(st.stdev(accs) - seeds[act]["std"]) < 1e-12, f"{act}: 평균 {st.mean(accs)*100:.2f}% 표준편차(n-1) {st.stdev(accs)*100:.3f}%p 재계산 일치")
    srt = sorted(rs, key=lambda r: r["testAccuracy"]); ok(rep[act]["seed"] == srt[2]["seed"], f"{act}: 대표 시드 = 중앙값 시드 s{srt[2]['seed']}")
# 2) 검증/테스트 분리: grid 레코드는 모두 val 기준, 코드에서 grid 모드는 테스트 세트를 읽지 않음
ok(all(r["mode"] == "grid" and "testAccuracy" not in r for r in grid), "grid.jsonl에 테스트 정확도 필드 없음")
src = open(f"{HERE}/train_act.py", encoding="utf-8").read()
ok(src.index("te = datasets.MNIST") > src.index('else:\n    Xtr, ytr = Xall, yall'), "train_act.py: 테스트 데이터는 final 분기에서만 로드")
sel = {}
for r in grid: sel.setdefault(r["act"], []).append(r)
for act, rs in sel.items():
    b = max(rs, key=lambda r: (r["bestValAcc"], -r["bestEpoch"]))
    ok(b["lr"] == best[act]["lr"] and b["bestEpoch"] == best[act]["epochs"], f"{act}: best_hparams = 그리드 검증 최고(lr {b['lr']}, epoch {b['bestEpoch']})")
# 3) 평가 샘플: 10,000장 중 무작위 1,000장, 중복 없음, 라벨·픽셀이 실제 MNIST 테스트와 일치
te = datasets.MNIST(f"{ROOT}/data", train=False, download=True)
T = json.load(open(f"{HERE}/models/test1000.json")); idx = np.array(T["idx"])
ok(len(set(T["idx"])) == 1000 and idx.max() < 10000, "test1000: 서로 다른 1,000장")
ok((te.targets.numpy()[idx] == np.array(T["labels"])).all() and np.allclose(te.data.numpy().reshape(-1, 784)[idx] / 255.0, np.array(T["pixels"])), "test1000: 라벨·픽셀이 MNIST 테스트와 일치")
ok(abs((idx < 300).sum() - 30) < 22, f"test1000: 앞쪽 300장 안의 장수 {(idx<300).sum()} (무작위 기댓값 30, 4 표준편차 이내)")
# 4) 모델 내보내기: float64 numpy로 전체 테스트 정확도를 다시 계산해 학습 시 float32 값과 비교, 1,000장 평문 정확도도 비교
Xte = te.data.numpy().reshape(-1, 784) / 255.0; yte = te.targets.numpy()
def plain(m, X):
    W = json.load(open(f"{HERE}/models/{m}_rep.json")); c = W["act"]["coef"]
    z = X @ np.array(W["W1"]).T + np.array(W["b1"]); a = sum(ci * z ** i for i, ci in enumerate(c))
    return a @ np.array(W["W2"]).T + np.array(W["b2"])
for act in rep:
    a_full = (plain(act, Xte).argmax(1) == yte).mean()
    ok(abs(a_full - rep[act]["testAccuracy"]) <= 2e-4, f"{act}: float64 재계산 전체 정확도 {a_full*100:.2f}% vs 학습 기록 {rep[act]['testAccuracy']*100:.2f}%")
    r = next(r for r in exp1 if r["label"] == "exp1" and r["model"] == act + "_rep")
    a_sub = (plain(act, np.array(T["pixels"])).argmax(1) == np.array(T["labels"])).mean()
    ok(abs(a_sub - r["plainAccuracyOnSubset"]) < 1e-12, f"{act}: 1,000장 평문 정확도 재계산 {a_sub*100:.1f}% = he_bench 기록")
    ok(abs(r["encAccuracyOnSubset"] * 1000 - round(r["encAccuracyOnSubset"] * 1000)) < 1e-9 and r["images"] == 1000, f"{act}: 암호문 평가 1,000장")
# 5) 파라미터 한도: 거부된 조합은 정말 SEAL 한도(218/438)를 넘고, 통과한 조합은 안 넘는가
LIM = {8192: 218, 16384: 438}
for r in exp1 + exp2:
    over = r["bitsTotal"] > LIM[r["polyModulusDegree"]]
    ok((r["status"] == "rejected") == over, f"N={r['polyModulusDegree']} 합계 {r['bitsTotal']}비트 {'초과 -> 거부' if over else '이내 -> 실행'}({r['status']})")
    ok(r["bitsTotal"] == sum(r["coeffModulusBits"]), "  합계 비트 = coeffModulus 합")
# 6) 보고서에 적은 비율·차이 재계산
q = {}
for r in exp1:
    if r["label"] == "exp1-time": q.setdefault(r["model"].replace("_rep", ""), r)  # 모델별 첫 행(표와 같은 기준)
anchors = [r["meanComputeMsExact"] for r in exp1 if r["label"] == "exp1-time" and r["model"] == "square_rep"]
ok(len(anchors) == 2 and abs(anchors[0] - anchors[1]) / anchors[0] < 0.02, f"x² 시간 앵커(처음/마지막) {anchors[0]:.0f}/{anchors[1]:.0f}ms, 드리프트 2% 이내")
x2 = {r["polyModulusDegree"]: r for r in exp2 if r["model"] == "square_rep" and r["scaleBits"] == 35 and r["status"] == "ok"}
m1 = {r["model"].replace("_rep", ""): r for r in exp1 if r["label"] == "exp1"}
cl = lambda a, b, lo, hi, name: ok(lo <= a / b <= hi, f"{name}: {a/b:.2f} (보고 {lo}~{hi})")
for an in anchors: cl(q["poly5a"]["meanComputeMsExact"], an, 3.6, 3.66, "5차(비대칭)/x² 시간")
for an in anchors: cl(q["poly5"]["meanComputeMsExact"], an, 3.48, 3.53, "5차(대칭)/x² 시간")
for an in anchors: cl(q["poly3a"]["meanComputeMsExact"], an, 1.07, 1.09, "3차(비대칭)/x² 시간")
cl(m1["poly5a"]["galoisKeyBytesB64"], m1["square"]["galoisKeyBytesB64"], 4.4, 4.5, "Galois키 5차/x²")
cl(m1["poly5a"]["inputCiphertextBytesB64"], m1["square"]["inputCiphertextBytesB64"], 3.2, 3.3, "입력 암호문 5차/x²")
cl(x2[16384]["meanComputeMsExact"], x2[8192]["meanComputeMsExact"], 2.05, 2.1, "N 16384/8192 시간")
cl(x2[16384]["galoisKeyBytesB64"], x2[8192]["galoisKeyBytesB64"], 2.0, 2.1, "N 16384/8192 Galois키")
e = {(r["polyModulusDegree"], r["scaleBits"]): r["maxLogitError"] for r in exp2 if r["model"] == "square_rep" and r["status"] == "ok" and r["bitsTotal"] != 218}
cl(e[(8192, 30)], e[(8192, 35)], 13, 14, "오차 2^30/2^35 (N=8192)"); cl(e[(16384, 30)], e[(16384, 35)], 11.5, 12, "오차 2^30/2^35 (N=16384)"); cl(e[(16384, 35)], e[(16384, 40)], 8, 9, "오차 2^35/2^40 (N=16384)")
d = seeds["square"]["mean"] - seeds["poly5a"]["mean"]; se = math.sqrt(seeds["square"]["std"] ** 2 / 5 + seeds["poly5a"]["std"] ** 2 / 5)
ok(0.0005 < d < 0.0007 and 0.0005 < se < 0.00055, f"x² − 5차(비대칭) = {d*100:.3f}%p, 표준오차 {se*100:.3f}%p (보고 0.06 / 0.05)")
for a in ["poly3", "poly3a", "poly5"]: ok((seeds["square"]["mean"] - seeds[a]["mean"]) / seeds[a]["std"] > 3.5, f"x² − {a} = {(seeds['square']['mean']-seeds[a]['mean'])*100:.2f}%p = {(seeds['square']['mean']-seeds[a]['mean'])/seeds[a]['std']:.1f} 표준편차 (보고: 3.5배 이상)")
ok(all(r["predictionAgree"] == 1.0 for r in m1.values()), "실험 1: 5개 모두 예측 일치율 100%")
# 7) 표에 찍힌 숫자가 결과 파일과 같은가: 시드 평균, 정확도, 시간
for act, s in seeds.items(): ok(f"{s['mean']*100:.2f}% ± {s['std']*100:.2f}%p" in tables, f"tables.md의 {act} 평균±표준편차 문자열")
for act, r in q.items(): ok(f"**{r['meanComputeMsExact']:.0f} ± {r['stdComputeMs']:.0f}ms**" in tables, f"tables.md의 {act} 조용한 시간 {r['meanComputeMsExact']:.0f}ms")
print("verify 통과")

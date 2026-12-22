"""CNN 절의 표를 results/tables_cnn.md로 만든다. 입력: results/cnn_grid.jsonl, cnn_best.json, cnn_final.jsonl, cnn_seeds.json, seeds.json(MLP), cnn_he.jsonl"""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = f"{HERE}/results"
J = lambda f: [json.loads(l) for l in open(f"{R}/{f}", encoding="utf-8")]
grid, best, seeds, mlp = J("cnn_grid.jsonl"), json.load(open(f"{R}/cnn_best.json")), json.load(open(f"{R}/cnn_seeds.json")), json.load(open(f"{R}/seeds.json"))["square"]
he = J("cnn_he.jsonl"); MB = lambda b: f"{b/1e6:.1f}MB"; KB = lambda b: f"{b/1e3:.0f}KB"
L = []
L.append("### 표 C1. CNN 구조 × 학습률 그리드 (검증 5,000장 최고 정확도 @ epoch, 시드 0 한 번, 최대 40 epoch)\n")
L.append("| 필터 k | stride | 채널 | 출력 | 암호문 수 | lr 3e-4 | lr 1e-3 | lr 3e-3 |\n|---|---|---|---|---|---|---|---|")
for k, s, c in sorted({(r["k"], r["stride"], r["channels"]) for r in grid}):
    cells = []
    for lr in (3e-4, 1e-3, 3e-3):
        r = next(r for r in grid if (r["k"], r["stride"], r["channels"], r["lr"]) == (k, s, c, lr))
        mark = "**" if (k, s, c, lr) == (best["k"], best["stride"], best["channels"], best["lr"]) else ""
        cells.append(f"{mark}{r['bestValAcc']*100:.2f}% @{r['bestEpoch']}{mark}")
    o = (28 - k) // s + 1
    L.append(f"| {k} | {s} | {c} | {o}×{o} | {c//4} | " + " | ".join(cells) + " |")
L.append(f"\n선택(검증 정확도 최고): 필터 {best['k']}×{best['k']}, stride {best['stride']}, 채널 {best['channels']}, lr {best['lr']}, {best['epochs']} epoch")
d = seeds["mean"] - mlp["mean"]; se = math.sqrt(seeds["std"]**2/5 + mlp["std"]**2/5)
L.append("\n### 표 C2. 평문 테스트 정확도 (시드 5개, MNIST 10,000장)\n")
L.append("| 모델 | 평균 ± 표준편차 | 시드별 | 대표(중앙값) 시드 |\n|---|---|---|---|")
mlp_seeds = " / ".join("%.2f" % (mlp["seeds"][str(i)] * 100) for i in range(5))
L.append(f"| MLP 784-128-x²-10 (표 1의 x²) | {mlp['mean']*100:.2f}% ± {mlp['std']*100:.2f}%p | {mlp_seeds} | s2 |")
L.append(f"| **CNN {best['k']}×{best['k']} ×{best['channels']}ch → x² → fc** | **{seeds['mean']*100:.2f}% ± {seeds['std']*100:.2f}%p** | {' / '.join(f'{a*100:.2f}' for a in seeds['perSeed'])} | s{seeds['repSeed']} |")
L.append(f"\nCNN − MLP = {d*100:+.2f}%p (표준오차 {se*100:.2f}%p, 시드 편차의 약 {d/se:.0f}배)")
L.append("\n### 표 C3. 암호문 추론: MLP 대 CNN (무작위 1,000장 정확도·오차·크기, 시간은 200장씩 3회 교대 측정)\n")
L.append("| 모델 | 곱셈 깊이 | 회전 키 | 암호문 정확도 [95% 신뢰구간] | 같은 1,000장 평문 정확도 | 예측 일치율 | logits 오차 최대(이미지별 평균 ± 표준편차) | 서버 계산, 200장씩 3회 교대 측정: 중앙값 / 평균 ± 표준편차 | Galois 키 | relin 키 | 입력 암호문 | 결과 암호문 | 키 생성 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for kind, name in (("mlp", "MLP x² (대표 s2)"), ("cnn", "CNN (대표 s%d)" % seeds["repSeed"])):
    r = next(r for r in he if r["label"] == "cnn-exp" and r["kind"] == kind)
    ts = [t for t in he if t["label"] == "cnn-time-c" and t["kind"] == kind]
    tm = " / ".join(f"{t['medianComputeMs']:.0f}" for t in ts) + "ms ; " + " / ".join(f"{t['meanComputeMsExact']:.0f} ± {t['stdComputeMs']:.0f}" for t in ts) + "ms"
    ci = r["encAccuracyCI95"]
    L.append(f"| {name} | 3 | {r['galoisKeyCount']} | {r['encAccuracy' + 'OnSubset']*100:.1f}% [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%] | {r['plainAccuracyOnSubset']*100:.1f}% | {r['predictionAgree']*100:.1f}% | {r['maxLogitError']:.1e} ({r['meanMaxLogitError']:.1e} ± {r['stdMaxLogitError']:.1e}) | **{tm}** | {MB(r['galoisKeyBytesB64'])} | {MB(r['relinKeyBytesB64'])} | {KB(r['inputCiphertextBytesB64'])} | {KB(r['outputCiphertextBytesB64'])} | {r['keygenMs']:.0f}ms |")
tm = {k: [t for t in he if t["label"] == "cnn-time-c" and t["kind"] == k] for k in ("mlp", "cnn")}
ratios = [c["medianComputeMs"] / m["medianComputeMs"] for m, c in zip(tm["mlp"], tm["cnn"])]
L.append("\n시간은 MLP와 CNN을 번갈아 3회 잰 값이에요(다른 프로그램이 끼어들어 회차마다 흔들려서 중앙값과 회차별 값을 모두 적었어요). 같은 회차 안에서 CNN/MLP 시간 비(중앙값 기준): " + " / ".join(f"{r:.2f}" for r in ratios) + ".")
open(f"{R}/tables_cnn.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

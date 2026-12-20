"""results/*.jsonl + models/*.json -> results/tables.md, results/accuracy_vs_time.png
사용법: experiments/.venv/Scripts/python experiments/make_report.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: [json.loads(l) for l in open(f"{HERE}/results/{f}", encoding="utf-8")] if os.path.exists(f"{HERE}/results/{f}") else []
exp1, exp2 = rd("exp1.jsonl"), rd("exp2.jsonl")
stats = {m: json.load(open(f"{HERE}/models/{m}.json"))["stats"] for m in ["square", "poly3", "poly3a", "poly5", "poly5a"] if os.path.exists(f"{HERE}/models/{m}.json")}
NAME = {"square": "x²", "poly3": "ReLU 3차 근사(대칭 구간)", "poly3a": "ReLU 3차 근사(비대칭 구간)",
        "poly5": "ReLU 5차 근사(대칭 구간)", "poly5a": "ReLU 5차 근사(비대칭 구간)"}
MB = lambda b: f"{b/1e6:.1f}MB" if b >= 1e6 else f"{b/1e3:.0f}KB"
bits = lambda r: "[" + ",".join(map(str, r["coeffModulusBits"])) + "]"
pct = lambda x: f"{x*100:.2f}%"
sci = lambda x: f"{x:.1e}"

L = []
L.append("### 실험 1: 활성화 함수별 (MNIST 테스트 전체 평문 정확도 + 암호문 추론)\n")
L.append("| 활성화 | 맞춘 차수 → 실제 차수 | 계수 c0..c5 | 평문 정확도(10,000장) | 곱셈 깊이 | N | coeffModulus(합) | scale | 암호문 평가 장수 | 암호문 정확도 | 같은 장수 평문 정확도 | 예측 일치 | logits 최대 오차 | 이미지당 서버 계산 | Galois키 | 입력 암호문 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in exp1:
    s = stats[r["model"]]
    co = ", ".join(f"{c:.3g}" for c in s["coef"])
    if r["status"] != "ok":
        L.append(f"| {NAME[r['model']]} | {r['fittedDegree']}→{r['activationDegree']} | {co} | {pct(s['plaintextAccuracy'])} | {r['multiplicativeDepth']} | {r['polyModulusDegree']} | {bits(r)} ({r['bitsTotal']}) | 2^{r['scaleBits']} | - | {r['status']}: {r.get('reason','')} | | | | | | |")
        continue
    L.append(f"| {NAME[r['model']]} | {r['fittedDegree']}→{r['activationDegree']} | {co} | {pct(s['plaintextAccuracy'])} | {r['multiplicativeDepth']} | {r['polyModulusDegree']} | {bits(r)} ({r['bitsTotal']}) | 2^{r['scaleBits']} | {r['images']} | {pct(r['encAccuracyOnSubset'])} | {pct(r['plainAccuracyOnSubset'])} | {pct(r['predictionAgree'])} | {sci(r['maxLogitError'])} | {r['meanComputeMs']}ms | {MB(r['galoisKeyBytesB64'])} | {MB(r['inputCiphertextBytesB64'])} |")
L.append("\n학습 통계(활성화 입력 z1이 근사 구간 안에 있는 비율):\n")
L.append("| 모델 | 근사 구간 | z1 범위 | 구간 안 비율 | logits 절댓값 최대 |")
L.append("|---|---|---|---|---|")
for m, s in stats.items():
    iv = s.get("fitInterval") or [-s.get("R", 0), s.get("R", 0)] if m != "square" else ["-", "-"]
    frac = s.get("z1_fraction_inside_fit_interval", s.get("z1_fraction_inside_R"))
    L.append(f"| {NAME[m]} | {iv} | {s['z1_min']:.2f} ~ {s['z1_max']:.2f} | {pct(frac)} | {s['logits_abs_max']:.2f} |")

L.append("\n### 실험 1 보충 / 실험 2: polyModulusDegree × scale (x² 모델, 이미지 20장)\n")
L.append("| 활성화 | N | coeffModulus(합) | scale | 결과 | logits 최대 오차 | 예측 일치 | 이미지당 서버 계산 | Galois키 | relin키 | 입력 암호문 | 결과 암호문 | 키 생성 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows = exp2 + [r for r in exp1 if r["label"] == "exp1" and r["polyModulusDegree"] == 16384 and r["model"] == "poly3a"]
for r in rows:
    head = f"| {NAME[r['model']]} | {r['polyModulusDegree']} | {bits(r)} ({r['bitsTotal']}) | 2^{r['scaleBits']} |"
    if r["status"] != "ok":
        L.append(f"{head} **{r['status']}** ({r.get('reason','')}) | | | | | | | | |")
    else:
        L.append(f"{head} 성공 | {sci(r['maxLogitError'])} | {pct(r['predictionAgree'])} | {r['meanComputeMs']}ms | {MB(r['galoisKeyBytesB64'])} | {MB(r['relinKeyBytesB64'])} | {MB(r['inputCiphertextBytesB64'])} | {MB(r['outputCiphertextBytesB64'])} | {r['keygenMs']}ms |")
open(f"{HERE}/results/tables.md", "w", encoding="utf-8").write("\n".join(L) + "\n")

# ---- 그래프: 정확도 대 시간 / 오차 대 시간 ----
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for r in exp1:
    if r["status"] != "ok" or r["images"] < 300: continue
    s = stats[r["model"]]
    ax[0].scatter(r["meanComputeMs"], s["plaintextAccuracy"] * 100, s=60 + r["galoisKeyBytesB64"] / 4e5, alpha=.8)
    ax[0].annotate(f"{NAME[r['model']].replace(' 근사', '').replace('ReLU ', '')}\nN={r['polyModulusDegree']}, 2^{r['scaleBits']}", (r["meanComputeMs"], s["plaintextAccuracy"] * 100), textcoords="offset points", xytext=(7, 5), fontsize=8)
ax[0].set_xlabel("이미지당 서버 암호문 계산 시간 (ms)"); ax[0].set_ylabel("평문 테스트 정확도 (%, MNIST 10,000장)")
ax[0].set_title("실험 1: 활성화 함수별 정확도 대 시간\n(점 크기 = Galois키 크기)"); ax[0].grid(alpha=.3)
for r in exp2:
    if r["status"] != "ok" or r["model"] != "square": continue
    c = "tab:blue" if r["polyModulusDegree"] == 8192 else "tab:red"
    ax[1].scatter(r["meanComputeMs"], r["maxLogitError"], color=c, s=50)
    ax[1].annotate(f"2^{r['scaleBits']}", (r["meanComputeMs"], r["maxLogitError"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
ax[1].scatter([], [], color="tab:blue", label="N=8192"); ax[1].scatter([], [], color="tab:red", label="N=16384"); ax[1].legend()
ax[1].set_yscale("log"); ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax[1].yaxis.set_minor_formatter(NullFormatter()); ax[0].margins(y=0.12); ax[1].set_xlabel("이미지당 서버 암호문 계산 시간 (ms)"); ax[1].set_ylabel("logits 최대 오차 (log)")
ax[1].set_title("실험 2: x² 모델, N × scale별 오차 대 시간"); ax[1].grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig(f"{HERE}/results/accuracy_vs_time.png", dpi=150)
print("ok")

"""results/*.json(l) -> results/tables.md, results/accuracy_vs_time.png  (v2: 시드 5개 평균±표준편차, 오차 막대)
사용법: experiments/.venv/Scripts/python experiments/make_report.py"""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: [json.loads(l) for l in open(f"{HERE}/results/{f}", encoding="utf-8")] if os.path.exists(f"{HERE}/results/{f}") else []
exp1, exp2, grid = rd("exp1.jsonl"), rd("exp2.jsonl"), rd("grid.jsonl")
seeds = json.load(open(f"{HERE}/results/seeds.json")); rep = json.load(open(f"{HERE}/results/rep.json")); best = json.load(open(f"{HERE}/results/best_hparams.json"))
ORDER = ["square", "poly3", "poly3a", "poly5", "poly5a"]
NAME = {"square": "x²", "poly3": "ReLU 3차 근사(대칭 구간)", "poly3a": "ReLU 3차 근사(비대칭 구간)",
        "poly5": "ReLU 5차 근사(대칭 구간)", "poly5a": "ReLU 5차 근사(비대칭 구간)"}
SHORT = {"square": "x²", "poly3": "3차(대칭→실제 2차)", "poly3a": "3차(비대칭)", "poly5": "5차(대칭→실제 4차)", "poly5a": "5차(비대칭)"}
MB = lambda b: f"{b/1e6:.1f}MB" if b >= 1e6 else f"{b/1e3:.0f}KB"
bits = lambda r: "[" + ",".join(map(str, r["coeffModulusBits"])) + "]"
pct = lambda x, d=2: f"{x*100:.{d}f}%"
sci = lambda x: f"{x:.1e}"
base = lambda r: r["model"].replace("_rep", "")
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

L = []
L.append("### 표 1. 학습 설정(검증 세트로 고름)과 시드 5개 평문 정확도 (MNIST 테스트 10,000장)\n")
L.append("| 활성화 | 맞춘 차수 → 실제 차수 | 계수 c0..c5 | 고른 lr | 고른 epoch | 검증 정확도(고를 때) | 테스트 정확도 평균 ± 표준편차 | 최소 ~ 최대 | 시드별 | 대표 시드 |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for m in ORDER:
    s, b = seeds[m], best[m]
    deg = {"square": (2, 2), "poly3": (3, 2), "poly3a": (3, 3), "poly5": (5, 4), "poly5a": (5, 5)}[m]
    co = ", ".join(f"{c:.3g}" for c in s["coef"])
    per = " / ".join(f"{v*100:.2f}" for k, v in sorted(s["seeds"].items(), key=lambda kv: int(kv[0])))
    L.append(f"| {NAME[m]} | {deg[0]}→{deg[1]} | {co} | {b['lr']:g} | {b['epochs']} | {pct(b['valAcc'])} | **{pct(s['mean'])} ± {s['std']*100:.2f}%p** | {pct(s['min'])} ~ {pct(s['max'])} | {per} | s{rep[m]['seed']} |")

L.append("\n### 표 2. 학습률 그리드 (검증 5,000장 최고 정확도 / 그때 epoch, 시드 0 한 번)\n")
L.append("| 활성화 | lr 3e-4 | lr 1e-3 | lr 3e-3 |")
L.append("|---|---|---|---|")
for m in ORDER:
    cells = []
    for lr in (3e-4, 1e-3, 3e-3):
        rs = [r for r in grid if r["act"] == m and abs(r["lr"] - lr) < 1e-12]
        r = max(rs, key=lambda r: r["bestValAcc"]) if rs else None
        cells.append(f"{pct(r['bestValAcc'])} @{r['bestEpoch']}" if r else "-")
    L.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")

L.append("\n### 표 3. 실험 1: 암호문 평가 (활성화마다 대표 모델 1개, 테스트에서 고정 시드로 뽑은 무작위 1,000장)\n")
L.append("| 활성화(대표 시드) | 곱셈 깊이 | N | coeffModulus(합) | scale | 암호문 정확도 [95% 신뢰구간] | 같은 1,000장 평문 정확도 | 예측 일치율 | logits 오차 최대(이미지별 평균 ± 표준편차) | **이미지당 서버 계산(조용한 상태 200장, 평균 ± 표준편차)** | (참고) 1,000장 평가 중 측정 시간 | Galois키 | 입력 암호문 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
main = [r for r in exp1 if r["label"] == "exp1"]
time_q = {}  # 조용한 상태 재측정(200장): 모델별 첫 번째 행
for r in exp1:
    if r["label"] == "exp1-time": time_q.setdefault(base(r), r)
anchor = [r for r in exp1 if r["label"] == "exp1-time" and base(r) == "square"]
for r in main:
    m = base(r)
    if r["status"] != "ok":
        L.append(f"| {NAME[m]} | {r['multiplicativeDepth']} | {r['polyModulusDegree']} | {bits(r)} ({r['bitsTotal']}) | 2^{r['scaleBits']} | {r['status']}: {r.get('reason','')} | | | | | | |"); continue
    n = r["images"]; lo, hi = wilson(round(r["encAccuracyOnSubset"] * n), n)
    L.append(f"| {NAME[m]} (s{rep[m]['seed']}) | {r['multiplicativeDepth']} | {r['polyModulusDegree']} | {bits(r)} ({r['bitsTotal']}) | 2^{r['scaleBits']} | {pct(r['encAccuracyOnSubset'],1)} [{pct(lo,1)}, {pct(hi,1)}] | {pct(r['plainAccuracyOnSubset'],1)} | {pct(r['predictionAgree'],1)} | {sci(r['maxLogitError'])} ({sci(r['meanMaxLogitError'])} ± {sci(r['stdMaxLogitError'])}) | **{time_q[m]['meanComputeMsExact']:.0f} ± {time_q[m]['stdComputeMs']:.0f}ms** | {r['meanComputeMsExact']:.0f} ± {r['stdComputeMs']:.0f}ms | {MB(r['galoisKeyBytesB64'])} | {MB(r['inputCiphertextBytesB64'])} |")
extra = [r for r in exp1 if r["label"] == "exp1-extra"]
for r in extra:
    if r["status"] == "ok":
        L.append(f"| (보충) {NAME[base(r)]} | {r['multiplicativeDepth']} | {r['polyModulusDegree']} | {bits(r)} ({r['bitsTotal']}) | 2^{r['scaleBits']} | {pct(r['encAccuracyOnSubset'],1)} ({r['images']}장) | {pct(r['plainAccuracyOnSubset'],1)} | {pct(r['predictionAgree'],1)} | {sci(r['maxLogitError'])} ({sci(r['meanMaxLogitError'])} ± {sci(r['stdMaxLogitError'])}) | {r['meanComputeMsExact']:.0f} ± {r['stdComputeMs']:.0f}ms | - | {MB(r['galoisKeyBytesB64'])} | {MB(r['inputCiphertextBytesB64'])} |")

L.append("\n### 표 4. 실험 2: polyModulusDegree × scale (x² 대표 모델, 200장)\n")
L.append("| 활성화 | N | coeffModulus(합) | scale | 결과 | logits 오차 최대(이미지별 평균 ± 표준편차) | 예측 일치율 | 이미지당 서버 계산(평균 ± 표준편차) | Galois키 | relin키 | 입력 암호문 | 결과 암호문 | 키 생성 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in exp2:
    head = f"| {NAME[base(r)]} | {r['polyModulusDegree']} | {bits(r)} ({r['bitsTotal']}) | 2^{r['scaleBits']} |"
    if r["status"] != "ok":
        L.append(f"{head} **{r['status']}** ({r.get('reason','')}) | | | | | | | | |")
    else:
        L.append(f"{head} 성공 | {sci(r['maxLogitError'])} ({sci(r['meanMaxLogitError'])} ± {sci(r['stdMaxLogitError'])}) | {pct(r['predictionAgree'],1)} | {r['meanComputeMsExact']:.0f} ± {r['stdComputeMs']:.0f}ms | {MB(r['galoisKeyBytesB64'])} | {MB(r['relinKeyBytesB64'])} | {MB(r['inputCiphertextBytesB64'])} | {MB(r['outputCiphertextBytesB64'])} | {r['keygenMs']}ms |")
open(f"{HERE}/results/tables.md", "w", encoding="utf-8").write("\n".join(L) + "\n")

# ---- 그래프 ----
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
for r in main:
    if r["status"] != "ok": continue
    m = base(r); s = seeds[m]
    tq = time_q[m]; ax[0].errorbar(tq["meanComputeMsExact"], s["mean"] * 100, xerr=tq["stdComputeMs"], yerr=s["std"] * 100, fmt="o", ms=6 + r["galoisKeyBytesB64"] / 3e7, capsize=3, alpha=.85)
    ax[0].annotate(f"{SHORT[m]}\nN={r['polyModulusDegree']}, 2^{r['scaleBits']}", (tq["meanComputeMsExact"], s["mean"] * 100), textcoords="offset points", xytext=(9, 6), fontsize=8)
ax[0].set_xlabel("이미지당 서버 암호문 계산 시간 (ms, 평균 ± 표준편차)"); ax[0].set_ylabel("평문 테스트 정확도 (%, 시드 5개 평균 ± 표준편차)")
ax[0].set_title("실험 1: 활성화 함수별 정확도 대 시간\n(점 크기 = Galois키 크기, MNIST 10,000장)"); ax[0].grid(alpha=.3); ax[0].margins(x=0.2, y=0.15)
xs = range(len(main)); w = 0.38
for i, r in enumerate(main):
    if r["status"] != "ok": continue
    n = r["images"]
    for j, (key, col, lab) in enumerate([("plainAccuracyOnSubset", "#9aa5b8", "평문"), ("encAccuracyOnSubset", "#2f5bea", "암호문")]):
        k = round(r[key] * n); lo, hi = wilson(k, n)
        ax[1].bar(i + (j - .5) * w, r[key] * 100, w, color=col, label=lab if i == 0 else None, yerr=[[r[key] * 100 - lo * 100], [hi * 100 - r[key] * 100]], capsize=3)
ax[1].set_xticks(list(xs)); ax[1].set_xticklabels([SHORT[base(r)].replace("(", "\n(") for r in main], fontsize=8)
ax[1].set_ylim(90, 100); ax[1].set_ylabel("같은 무작위 1,000장 정확도 (%, 95% 신뢰구간)"); ax[1].legend(); ax[1].grid(alpha=.3, axis="y")
ax[1].set_title("평문 대 암호문 정확도 (무작위 1,000장)")
for r in exp2:
    if r["status"] != "ok" or base(r) != "square": continue
    c = "tab:blue" if r["polyModulusDegree"] == 8192 else "tab:red"
    ax[2].errorbar(r["meanComputeMsExact"], r["meanMaxLogitError"], xerr=r["stdComputeMs"], yerr=r["stdMaxLogitError"], fmt="o", color=c, capsize=3)
    ax[2].annotate(f"2^{r['scaleBits']}", (r["meanComputeMsExact"], r["meanMaxLogitError"]), textcoords="offset points", xytext=(6, 5), fontsize=8)
ax[2].errorbar([], [], fmt="o", color="tab:blue", label="N=8192"); ax[2].errorbar([], [], fmt="o", color="tab:red", label="N=16384"); ax[2].legend()
ax[2].set_yscale("log"); ax[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax[2].yaxis.set_minor_formatter(NullFormatter())
ax[2].set_xlabel("이미지당 서버 암호문 계산 시간 (ms, 평균 ± 표준편차)"); ax[2].set_ylabel("이미지별 logits 최대 오차 (평균 ± 표준편차, log)")
ax[2].set_title("실험 2: x² 모델, N × scale별 오차 대 시간 (200장)"); ax[2].grid(alpha=.3, which="both"); ax[2].margins(x=0.12)
plt.tight_layout(); plt.savefig(f"{HERE}/results/accuracy_vs_time.png", dpi=150)
print("ok")

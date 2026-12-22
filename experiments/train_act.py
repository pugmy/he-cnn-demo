"""실험 1용 학습 (v2): MNIST 784 -> 128 -> act -> 10, softmax 없음. model/train.py의 복사본(원본은 그대로).

활성화 act:
  square : x^2                                  (지금 데모)
  poly3 / poly5   : ReLU를 [-3, 3]에서 3·5차로 최소제곱 근사 (대칭 구간이라 홀수 계수가 0 -> 실제 2차·4차)
  poly3a / poly5a : ReLU를 [-2.5, 4]에서 3·5차로 근사 (진짜 3차·5차)
다항식 계수는 고정(학습 안 함).

모드:
  --mode grid  : 학습 60,000장에서 검증 5,000장(고정 분할 시드)을 떼어 나머지 55,000장으로 학습, 매 epoch 검증 정확도 기록.
                 테스트 세트는 읽기만 하고 절대 평가에 쓰지 않는다. 결과: results/grid.jsonl
  --mode final : 60,000장 전체로 --epochs 만큼 학습, 끝에서 테스트 10,000장을 한 번 평가. 결과: results/final.jsonl,
                 models/<act>_s<seed>.json
사용법: experiments/.venv/Scripts/python experiments/train_act.py --mode grid --act poly3a --lr 1e-3 --epochs 30
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.polynomial import Polynomial

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["grid", "final"])
ap.add_argument("--act", required=True, choices=["square", "poly3", "poly5", "poly3a", "poly5a"])
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--R", type=float, default=3.0)
ap.add_argument("--lo", type=float, default=-2.5)
ap.add_argument("--hi", type=float, default=4.0)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--logit-reg", type=float, default=0.02)
ap.add_argument("--z1-reg", type=float, default=0.002)
ap.add_argument("--clip", type=float, default=5.0)
ap.add_argument("--val-size", type=int, default=5000)
ap.add_argument("--split-seed", type=int, default=123)   # 검증 분할은 모든 학습 시드가 같은 것을 쓴다
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.makedirs(f"{HERE}/models", exist_ok=True); os.makedirs(f"{HERE}/results", exist_ok=True)
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed); np.random.seed(a.seed)

from torchvision import datasets
tr = datasets.MNIST(f"{ROOT}/data", train=True, download=True)
Xall = torch.tensor(tr.data.numpy().reshape(-1, 784), dtype=torch.float32) / 255.0
yall = torch.tensor(tr.targets.numpy(), dtype=torch.long)
if a.mode == "grid":
    perm = np.random.RandomState(a.split_seed).permutation(len(Xall))
    vi, ti = torch.tensor(perm[:a.val_size]), torch.tensor(perm[a.val_size:])
    Xtr, ytr, Xev, yev = Xall[ti], yall[ti], Xall[vi], yall[vi]     # 평가용 = 검증 세트
else:
    Xtr, ytr = Xall, yall
    te = datasets.MNIST(f"{ROOT}/data", train=False, download=True)  # final에서만 읽는다
    Xev = torch.tensor(te.data.numpy().reshape(-1, 784), dtype=torch.float32) / 255.0
    yev = torch.tensor(te.targets.numpy(), dtype=torch.long)

lo, hi = -a.R, a.R
if a.act == "square":
    coef = [0.0, 0.0, 1.0]
else:
    deg = int(a.act[4])
    if a.act.endswith("a"): lo, hi = a.lo, a.hi
    xs = np.linspace(lo, hi, 4001)
    coef = Polynomial.fit(xs, np.maximum(xs, 0), deg, domain=[lo, hi], window=[lo, hi]).convert(domain=[-1, 1], window=[-1, 1]).coef.tolist()
COEF = list(coef)

def act(z):  # Horner
    y = torch.zeros_like(z)
    for c in reversed(COEF):
        y = y * z + c
    return y

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128); self.fc2 = nn.Linear(128, 10)
        for m in (self.fc1, self.fc2):
            nn.init.normal_(m.weight, 0, 0.05); nn.init.zeros_(m.bias)
    def forward(self, x):
        z1 = self.fc1(x)
        return z1, self.fc2(act(z1))

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
curve, t0, diverged = [], time.time(), False
for ep in range(a.epochs):
    perm = torch.randperm(len(Xtr)); tot = 0.0
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i + 128]; x, y = Xtr[idx], ytr[idx]
        z1, z2 = net(x)
        loss = F.cross_entropy(z2, y) + a.logit_reg * (z2 ** 2).sum(1).mean() + a.z1_reg * (z1 ** 2).sum(1).mean()
        loss = loss + a.wd * (net.fc1.weight.pow(2).sum() + net.fc2.weight.pow(2).sum()) / 2
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), a.clip); opt.step()
        tot += loss.item() * len(idx)
    if not math.isfinite(tot):
        diverged = True; print(f"epoch {ep+1} diverged (loss nan/inf)", flush=True); break
    if a.mode == "grid":  # 검증 정확도만 기록(테스트는 안 봄)
        with torch.no_grad():
            curve.append((net(Xev)[1].argmax(1) == yev).float().mean().item())
        print(f"epoch {ep+1:2d} loss {tot/len(Xtr):.4f} val_acc {curve[-1]:.4f}", flush=True)
    else:
        print(f"epoch {ep+1:2d} loss {tot/len(Xtr):.4f}", flush=True)

tag = {"act": a.act, "lr": a.lr, "seed": a.seed, "coef": COEF, "fitInterval": [lo, hi], "wd": a.wd,
       "logit_reg": a.logit_reg, "z1_reg": a.z1_reg, "seconds": round(time.time() - t0)}
if a.mode == "grid":
    best = int(np.argmax(curve)) + 1 if curve else 0
    rec = {**tag, "mode": "grid", "epochs": a.epochs, "valAccByEpoch": curve, "bestEpoch": best,
           "bestValAcc": max(curve) if curve else 0.0, "diverged": diverged}
    open(f"{HERE}/results/grid.jsonl", "a", encoding="utf-8").write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ["act", "lr", "bestEpoch", "bestValAcc", "diverged"]}))
else:
    if diverged: raise SystemExit("diverged")
    net.eval()
    with torch.no_grad():
        z1, z2 = net(Xev)
    acc = (z2.argmax(1) == yev).float().mean().item()
    inside = (((z1 >= lo) & (z1 <= hi)).float().mean().item())
    rec = {**tag, "mode": "final", "epochs": a.epochs, "testAccuracy": acc, "testImages": len(yev),
           "z1_min": z1.min().item(), "z1_max": z1.max().item(), "z1_fraction_inside_fit_interval": inside,
           "logits_abs_max": z2.abs().max().item()}
    open(f"{HERE}/results/final.jsonl", "a", encoding="utf-8").write(json.dumps(rec) + "\n")
    sd = {k: v.double().numpy() for k, v in net.state_dict().items()}
    json.dump({"W1": sd["fc1.weight"].tolist(), "b1": sd["fc1.bias"].tolist(), "W2": sd["fc2.weight"].tolist(),
               "b2": sd["fc2.bias"].tolist(), "act": {"name": a.act, "coef": COEF}, "stats": rec},
              open(f"{HERE}/models/{a.act}_s{a.seed}.json", "w"))
    print(json.dumps(rec))

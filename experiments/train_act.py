"""실험 1용 학습: MNIST 784 -> 128 -> act -> 10, softmax 없음. model/train.py의 복사본(원본은 그대로).

활성화 act:
  square : x^2                                  (지금 데모)
  poly3  : ReLU를 [-R, R]에서 3차 다항식으로 최소제곱 근사
  poly5  : 같은 방식의 5차 근사
  poly3a, poly5a : 비대칭 구간 [lo, hi]에서 근사한 진짜 3차·5차
    (대칭 구간 최소제곱 근사는 ReLU의 홀수 부분이 x/2뿐이라 홀수 차수 계수가 0이 된다: 3차는 2차, 5차는 4차)
다항식 계수는 학습하지 않고 고정한다(암호문에서 계산할 수 있는 형태 그대로).
결과: experiments/models/<act>.json (가중치 + 활성화 계수 + 통계),
      experiments/models/test.json (평가용 테스트 이미지 앞 N장, 첫 실행 때만)
사용법: experiments/.venv/Scripts/python experiments/train_act.py --act poly3
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.polynomial import Polynomial

ap = argparse.ArgumentParser()
ap.add_argument("--act", required=True, choices=["square", "poly3", "poly5", "poly3a", "poly5a"])
ap.add_argument("--R", type=float, default=3.0)          # 대칭 근사 구간 [-R, R]
ap.add_argument("--lo", type=float, default=-2.5)        # poly3a/poly5a 근사 구간 [lo, hi]
ap.add_argument("--hi", type=float, default=4.0)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--logit-reg", type=float, default=0.02)
ap.add_argument("--z1-reg", type=float, default=0.002)
ap.add_argument("--clip", type=float, default=5.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dump-test", type=int, default=500)
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.makedirs(f"{HERE}/models", exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)

from torchvision import datasets
tr = datasets.MNIST(f"{ROOT}/data", train=True, download=True)
te = datasets.MNIST(f"{ROOT}/data", train=False, download=True)
Xtr = torch.tensor(tr.data.numpy().reshape(-1, 784), dtype=torch.float32) / 255.0
Xte = torch.tensor(te.data.numpy().reshape(-1, 784), dtype=torch.float32) / 255.0
ytr = torch.tensor(tr.targets.numpy(), dtype=torch.long); yte = torch.tensor(te.targets.numpy(), dtype=torch.long)

lo, hi = -a.R, a.R
if a.act == "square":
    coef = [0.0, 0.0, 1.0]
else:
    asym = a.act.endswith("a")
    deg = int(a.act[4])
    lo, hi = (a.lo, a.hi) if asym else (-a.R, a.R)
    xs = np.linspace(lo, hi, 4001)
    coef = Polynomial.fit(xs, np.maximum(xs, 0), deg, domain=[lo, hi], window=[lo, hi]).convert(domain=[-1, 1], window=[-1, 1]).coef.tolist()
print("act", a.act, "coef(c0..)", coef)
C = torch.tensor(coef, dtype=torch.float32)

def act(z):  # Horner
    y = torch.zeros_like(z)
    for c in reversed(C.tolist()):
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
    with torch.no_grad():
        acc = (net(Xte)[1].argmax(1) == yte).float().mean().item()
    print(f"epoch {ep+1:2d} loss {tot/len(Xtr):.4f} test_acc {acc:.4f}", flush=True)

net.eval()
with torch.no_grad():
    z1, z2 = net(Xte)
acc = (z2.argmax(1) == yte).float().mean().item()
inside = (((z1 >= lo) & (z1 <= hi)).float().mean().item())
stats = {"act": a.act, "fitInterval": [lo, hi], "coef": coef, "plaintextAccuracy": acc, "testImages": len(yte),
         "z1_min": z1.min().item(), "z1_max": z1.max().item(), "z1_fraction_inside_fit_interval": inside,
         "logits_abs_max": z2.abs().max().item(), "epochs": a.epochs}
print(json.dumps(stats, indent=2))
sd = {k: v.double().numpy() for k, v in net.state_dict().items()}
json.dump({"W1": sd["fc1.weight"].tolist(), "b1": sd["fc1.bias"].tolist(), "W2": sd["fc2.weight"].tolist(),
           "b2": sd["fc2.bias"].tolist(), "act": {"name": a.act, "coef": coef}, "stats": stats},
          open(f"{HERE}/models/{a.act}.json", "w"))
tp = f"{HERE}/models/test.json"
if not os.path.exists(tp):
    n = a.dump_test
    json.dump({"labels": yte[:n].tolist(), "pixels": Xte[:n].double().tolist()}, open(tp, "w"))

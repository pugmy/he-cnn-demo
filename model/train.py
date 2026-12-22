"""MNIST 784 -> 128 -> 10, 활성화 x^2, softmax 없음 (동형암호 데모용).

- 입력: 28x28 -> 784로 펴고 픽셀/255 (0~1). 다른 정규화 없음.
- 마지막에 softmax 없음 (출력 10개 logits).
- x^2 는 값이 커지면 학습이 튀므로 (1) 작은 초기값, (2) 낮은 lr, (3) grad clip,
  (4) 암호문용으로 logits / 첫 층 출력 크기를 줄이는 정규화 항을 쓴다.

사용법:
  python model/train.py                  # torchvision으로 MNIST 다운로드(./data)
  python model/train.py --data DIR       # DIR 안의 *-idx*-ubyte.gz 4개 사용
결과: model/weights.json, model/stats.json, tests/samples.json
"""
import argparse, gzip, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--logit-reg", type=float, default=0.02)  # logits 제곱합(배치 평균)에 곱하는 계수
ap.add_argument("--z1-reg", type=float, default=0.002)    # 첫 층 출력(제곱 전) 제곱합(배치 평균)에 곱하는 계수
ap.add_argument("--clip", type=float, default=5.0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(a.seed); np.random.seed(a.seed)

def read_gz(p, off):
    with gzip.open(p) as f:
        return np.frombuffer(f.read(), np.uint8, offset=off)

if a.data:
    Xtr = read_gz(f"{a.data}/train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    ytr = read_gz(f"{a.data}/train-labels-idx1-ubyte.gz", 8)
    Xte = read_gz(f"{a.data}/t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    yte = read_gz(f"{a.data}/t10k-labels-idx1-ubyte.gz", 8)
else:
    from torchvision import datasets
    tr = datasets.MNIST("data", train=True, download=True); te = datasets.MNIST("data", train=False, download=True)
    Xtr, ytr, Xte, yte = tr.data.numpy().reshape(-1, 784), tr.targets.numpy(), te.data.numpy().reshape(-1, 784), te.targets.numpy()

Xtr = torch.tensor(Xtr, dtype=torch.float32) / 255.0   # 0~1 만
Xte = torch.tensor(Xte, dtype=torch.float32) / 255.0
ytr = torch.tensor(ytr, dtype=torch.long); yte = torch.tensor(yte, dtype=torch.long)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128); self.fc2 = nn.Linear(128, 10)
        for m in (self.fc1, self.fc2):          # 작은 초기값
            nn.init.normal_(m.weight, 0, 0.05); nn.init.zeros_(m.bias)
    def forward(self, x):
        z1 = self.fc1(x)
        z2 = self.fc2(z1 * z1)                   # 활성화 x^2
        return z1, z2

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
for ep in range(a.epochs):
    perm = torch.randperm(len(Xtr)); tot = 0.0
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i + 128]; x, y = Xtr[idx], ytr[idx]
        z1, z2 = net(x)
        loss = F.cross_entropy(z2, y) + a.logit_reg * (z2 ** 2).sum(1).mean() \
               + a.z1_reg * (z1 ** 2).sum(1).mean()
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
stats = {"plaintextAccuracy": acc,
         "layer1_pre_square_max": z1.max().item(), "layer1_pre_square_min": z1.min().item(),
         "logits_max": z2.max().item(), "logits_min": z2.min().item(), "logits_abs_max": z2.abs().max().item()}
print(json.dumps(stats, indent=2))

sd = {k: v.double().numpy() for k, v in net.state_dict().items()}
W = {"W1": sd["fc1.weight"].tolist(), "b1": sd["fc1.bias"].tolist(),
     "W2": sd["fc2.weight"].tolist(), "b2": sd["fc2.bias"].tolist()}
json.dump(W, open(f"{ROOT}/model/weights.json", "w"))
json.dump(stats, open(f"{ROOT}/model/stats.json", "w"), indent=2)

samples = []
yn = yte.numpy()
for d in range(10):
    for i in np.where(yn == d)[0][:2]:
        samples.append({"label": int(d), "pixels": Xte[i].double().tolist(), "logits": z2[i].double().tolist()})
json.dump(samples, open(f"{ROOT}/tests/samples.json", "w"))
print("saved weights.json, stats.json, samples.json (", len(samples), "samples )")

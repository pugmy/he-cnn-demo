"""CNN 학습: 합성곱(valid, 패딩 없음) -> x^2 -> 완전연결(-> 10), softmax 없음. train_act.py와 같은 방식.

  --mode grid  : 학습 60,000장에서 검증 5,000장(고정 분할 시드 123)을 떼어 나머지로 학습, 매 epoch 검증 정확도만 기록(테스트 안 봄).
                 결과: results/cnn_grid.jsonl
  --mode final : 60,000장 전체로 학습, 끝에서 테스트 10,000장을 한 번 평가. 결과: results/cnn_final.jsonl, models/cnn_s<seed>.json

구조(암호문 칸 배치에 맞춘 제약): 필터 k x k, stride s, 채널 C. 출력 위치 (y', x')는 입력 칸 (s*y', s*x')에 놓이므로
슬롯 번호 p = s*(28*y' + x') 가 1024칸 안에 들어와야 한다. 채널 4개가 4096칸(1024 x 4블록) 암호문 하나를 채운다.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["grid", "final"])
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--channels", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--logit-reg", type=float, default=0.002)
ap.add_argument("--z1-reg", type=float, default=0.0002)
ap.add_argument("--clip", type=float, default=5.0)
ap.add_argument("--val-size", type=int, default=5000)
ap.add_argument("--split-seed", type=int, default=123)
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.makedirs(f"{HERE}/models", exist_ok=True); os.makedirs(f"{HERE}/results", exist_ok=True)
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)

OUT = (28 - a.k) // a.stride + 1
maxslot = a.stride * (28 * (OUT - 1) + (OUT - 1))
assert maxslot < 1024, f"슬롯 {maxslot}이 1024칸을 넘어요"
assert a.channels % 4 == 0, "채널은 4의 배수(암호문 하나 = 채널 4개)"

from torchvision import datasets
tr = datasets.MNIST(f"{ROOT}/data", train=True, download=True)
Xall = torch.tensor(tr.data.numpy().reshape(-1, 784), dtype=torch.float32) / 255.0
yall = torch.tensor(tr.targets.numpy(), dtype=torch.long)
if a.mode == "grid":
    perm = np.random.RandomState(a.split_seed).permutation(len(Xall))
    vi, ti = torch.tensor(perm[:a.val_size]), torch.tensor(perm[a.val_size:])
    Xtr, ytr, Xev, yev = Xall[ti], yall[ti], Xall[vi], yall[vi]
else:
    Xtr, ytr = Xall, yall
    te = datasets.MNIST(f"{ROOT}/data", train=False, download=True)  # final에서만 읽는다
    Xev = torch.tensor(te.data.numpy().reshape(-1, 784), dtype=torch.float32) / 255.0
    yev = torch.tensor(te.targets.numpy(), dtype=torch.long)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, a.channels, a.k, stride=a.stride)
        self.fc = nn.Linear(a.channels * OUT * OUT, 10)
        nn.init.normal_(self.conv.weight, 0, 0.5 / a.k); nn.init.zeros_(self.conv.bias)
        nn.init.normal_(self.fc.weight, 0, 0.02); nn.init.zeros_(self.fc.bias)
    def forward(self, x):
        z1 = self.conv(x.view(-1, 1, 28, 28))
        return z1, self.fc((z1 * z1).flatten(1))     # 활성화 x^2, 펴는 순서 (채널, y', x')

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
curve, t0, diverged = [], time.time(), False
for ep in range(a.epochs):
    perm = torch.randperm(len(Xtr)); tot = 0.0
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i + 128]; x, y = Xtr[idx], ytr[idx]
        z1, z2 = net(x)
        loss = F.cross_entropy(z2, y) + a.logit_reg * (z2 ** 2).sum(1).mean() + a.z1_reg * (z1 ** 2).flatten(1).sum(1).mean()
        loss = loss + a.wd * (net.conv.weight.pow(2).sum() + net.fc.weight.pow(2).sum()) / 2
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), a.clip); opt.step()
        tot += loss.item() * len(idx)
    if not math.isfinite(tot):
        diverged = True; print(f"epoch {ep+1} diverged", flush=True); break
    if a.mode == "grid":
        with torch.no_grad():
            curve.append((net(Xev)[1].argmax(1) == yev).float().mean().item())
        print(f"epoch {ep+1:2d} loss {tot/len(Xtr):.4f} val_acc {curve[-1]:.4f}", flush=True)
    else:
        print(f"epoch {ep+1:2d} loss {tot/len(Xtr):.4f}", flush=True)

tag = {"k": a.k, "stride": a.stride, "channels": a.channels, "outSize": OUT, "lr": a.lr, "seed": a.seed,
       "wd": a.wd, "logit_reg": a.logit_reg, "z1_reg": a.z1_reg, "seconds": round(time.time() - t0)}
if a.mode == "grid":
    best = int(np.argmax(curve)) + 1 if curve else 0
    rec = {**tag, "mode": "grid", "epochs": a.epochs, "valAccByEpoch": curve, "bestEpoch": best,
           "bestValAcc": max(curve) if curve else 0.0, "diverged": diverged}
    open(f"{HERE}/results/cnn_grid.jsonl", "a", encoding="utf-8").write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ["k", "stride", "channels", "lr", "bestEpoch", "bestValAcc", "diverged"]}))
else:
    if diverged: raise SystemExit("diverged")
    net.eval()
    with torch.no_grad():
        z1, z2 = net(Xev)
    acc = (z2.argmax(1) == yev).float().mean().item()
    rec = {**tag, "mode": "final", "epochs": a.epochs, "testAccuracy": acc, "testImages": len(yev),
           "z1_abs_max": z1.abs().max().item(), "logits_abs_max": z2.abs().max().item()}
    open(f"{HERE}/results/cnn_final.jsonl", "a", encoding="utf-8").write(json.dumps(rec) + "\n")
    sd = {k: v.double().numpy() for k, v in net.state_dict().items()}
    json.dump({"type": "cnn",
               "conv": {"k": a.k, "stride": a.stride, "channels": a.channels, "outSize": OUT,
                        "W": sd["conv.weight"][:, 0].tolist(), "b": sd["conv.bias"].tolist()},
               "W2": sd["fc.weight"].tolist(), "b2": sd["fc.bias"].tolist(), "stats": rec},
              open(f"{HERE}/models/cnn_s{a.seed}.json", "w"))
    print(json.dumps(rec))

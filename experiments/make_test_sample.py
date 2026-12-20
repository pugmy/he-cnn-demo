"""암호문 평가용 테스트 샘플: MNIST 테스트 10,000장에서 고정 시드로 무작위 1,000장 (앞쪽 N장이 아님).
결과: experiments/models/test1000.json (idx, labels, pixels). 사용법: python experiments/make_test_sample.py"""
import json, os
import numpy as np
from torchvision import datasets
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
te = datasets.MNIST(f"{ROOT}/data", train=False, download=True)
idx = np.random.RandomState(20261220).choice(len(te), 1000, replace=False)
X = te.data.numpy().reshape(-1, 784)[idx] / 255.0
os.makedirs(f"{HERE}/models", exist_ok=True)
json.dump({"seed": 20261220, "idx": idx.tolist(), "labels": te.targets.numpy()[idx].tolist(), "pixels": X.tolist()},
          open(f"{HERE}/models/test1000.json", "w"))
print("labels per digit:", np.bincount(te.targets.numpy()[idx]).tolist())

"""CNN 전체 학습 파이프라인: (구조 x 학습률) 그리드(검증 세트) -> 선택 -> 시드 5개 최종 학습 -> 대표(중앙값) 모델을 데모 가중치로 내보내기.
사용법: experiments/.venv/Scripts/python experiments/run_cnn.py [grid|final]   (이미 끝난 단계는 --force 없이는 건너뜀)
"""
import json, os, shutil, statistics as st, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PY = sys.executable; R = f"{HERE}/results"; os.makedirs(f"{HERE}/logs", exist_ok=True)
ARCHS = [(3, 1, 4), (3, 1, 8), (5, 1, 4), (5, 1, 8), (5, 2, 4), (5, 2, 8)]   # (필터 k, stride, 채널)
LRS = [3e-4, 1e-3, 3e-3]; GRID_EPOCHS = 40; SEEDS = [0, 1, 2, 3, 4]

def run(args, log):
    with open(f"{HERE}/logs/{log}", "w", encoding="utf-8") as f:
        subprocess.run([PY, f"{HERE}/train_cnn.py", *map(str, args)], stdout=f, stderr=subprocess.STDOUT, check=True)

def grid():
    jobs = [(["--mode", "grid", "--k", k, "--stride", s, "--channels", c, "--lr", lr, "--epochs", GRID_EPOCHS, "--seed", 0, "--threads", 2],
             f"cnn_grid_k{k}s{s}c{c}_lr{lr}.log") for k, s, c in ARCHS for lr in LRS]
    with ThreadPoolExecutor(6) as ex: list(ex.map(lambda j: run(*j), jobs))

def select():
    rs = [json.loads(l) for l in open(f"{R}/cnn_grid.jsonl", encoding="utf-8")]
    b = max(rs, key=lambda r: (r["bestValAcc"], -r["bestEpoch"]))
    best = {"k": b["k"], "stride": b["stride"], "channels": b["channels"], "lr": b["lr"], "epochs": b["bestEpoch"], "valAcc": b["bestValAcc"]}
    json.dump(best, open(f"{R}/cnn_best.json", "w"), indent=1); print("선택:", best); return best

def final(best):
    jobs = [(["--mode", "final", "--k", best["k"], "--stride", best["stride"], "--channels", best["channels"], "--lr", best["lr"],
              "--epochs", best["epochs"], "--seed", s, "--threads", 2], f"cnn_final_s{s}.log") for s in SEEDS]
    with ThreadPoolExecutor(5) as ex: list(ex.map(lambda j: run(*j), jobs))
    rs = sorted([json.loads(l) for l in open(f"{R}/cnn_final.jsonl", encoding="utf-8")], key=lambda r: r["seed"])
    rs = [r for r in rs if (r["k"], r["stride"], r["channels"], r["lr"], r["epochs"]) == (best["k"], best["stride"], best["channels"], best["lr"], best["epochs"])]
    accs = [r["testAccuracy"] for r in rs]; assert sorted(r["seed"] for r in rs) == SEEDS, "시드 5개가 한 번씩이어야 해요"
    rep = sorted(rs, key=lambda r: r["testAccuracy"])[2]
    summ = {"mean": st.mean(accs), "std": st.stdev(accs), "perSeed": accs, "repSeed": rep["seed"]}
    json.dump(summ, open(f"{R}/cnn_seeds.json", "w"), indent=1); print(summ)
    m = f"{HERE}/models/cnn_s{rep['seed']}.json"
    shutil.copy(m, f"{ROOT}/model/weights_cnn.json")
    json.dump({"plaintextAccuracy": rep["testAccuracy"], "seed": rep["seed"], "logits_abs_max": rep["logits_abs_max"], "z1_abs_max": rep["z1_abs_max"]},
              open(f"{ROOT}/model/stats_cnn.json", "w"), indent=1)

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("grid", "all"): grid()
    best = select() if what in ("grid", "all") else json.load(open(f"{R}/cnn_best.json"))
    if what in ("final", "all"): final(best)

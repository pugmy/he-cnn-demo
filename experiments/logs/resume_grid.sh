cd C:/개인파일/동아리/he-cnn-demo; PY=experiments/.venv/Scripts/python.exe
for lr in 3e-4 1e-3 3e-3; do $PY experiments/train_act.py --mode grid --act poly5a --lr $lr --epochs 30 --seed 0 --threads 4 > experiments/logs/grid_poly5a_$lr.log 2>&1 & done
wait; echo grid-done > experiments/logs/run_grid.log

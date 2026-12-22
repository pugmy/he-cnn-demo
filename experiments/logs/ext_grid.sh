cd C:/개인파일/동아리/he-cnn-demo; PY=experiments/.venv/Scripts/python.exe
for act in poly3 poly3a poly5a; do $PY experiments/train_act.py --mode grid --act $act --lr 1e-3 --epochs 50 --seed 0 --threads 4 > experiments/logs/gridext_${act}_1e-3.log 2>&1 & done
wait; echo ext-done > experiments/logs/run_ext.log

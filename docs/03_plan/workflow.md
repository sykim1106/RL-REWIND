# Workflow — 실행 순서와 명령

모든 명령은 `workspace/rlrewind` 에서, 인터프리터 `../.venv/bin/python -B`, 환경변수 `TMPDIR=../tmp`.
GPU는 `CUDA_VISIBLE_DEVICES`로 지정.

```
# 1) 캐시
python -B build_cache.py --set pool --n 2400 --K 8  --out ../cache/pool.npz
python -B build_cache.py --set dev  --n 200  --K 8  --out ../cache/dev.npz
python -B build_cache.py --set test --n 500  --K 32 --out ../cache/test.npz --seed 1
# 2) 검사
python -B _test_scorer.py ; python -B _test_env.py
# 3) 학습 (E1, E4)
python -B train.py --algo ppo --name e1_ppo --steps 600000
python -B train.py --algo ppo --name a1_sparse --steps 600000 --cfg shaped=false
# 4) 평가 (E2–E6)
python -B evaluate.py --runs e1_ppo e1_sac ... --out ../runs/eval_test.json
# 5) TensorBoard
tensorboard --logdir ../runs --port 6106
```

흐름: 01_research → 02_spec → 03_plan(판정 규칙 고정) → 학습·평가 → 04_analysis(diagnosis → improve_plan → improve_result → improvement_report) → 05_report → 06_future_works → 발표 자료.

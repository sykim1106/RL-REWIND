# RL-REWIND: 강화학습으로 팀 교전 포지셔닝 추천

League of Legends를 사례 분석으로 한 강화학습 텀프로젝트입니다.
REWIND가 만든 diffusion 동선 후보를 출발점으로 두고, 아군 다섯 명의 위치를 1.28초마다 조금씩 고치는 정책(residual policy)을 강화학습으로 학습합니다.
과제 순서(문제 설정 → ① 환경 구성 → ② 알고리즘 적용 → ③ 성능 및 결과 분석)에 맞춰 정리했습니다.

- 발표 자료: https://dnclab.dev/deepreview/projects/rl-rewind/slides
- 프로젝트 페이지: https://dnclab.dev/rebuttal_final/rl_rewind/
- 데이터 (Hugging Face): https://huggingface.co/datasets/maknee/league-of-legends-decoded-replay-packets
- REWIND (본인 연구, KDD 2027): https://github.com/sykim1106/REWIND

분산지능및시스템 연구실 / 석박사통합과정 김성윤

## 0. 문제 설정

![REWIND](site/figs/rewind.png)

- 배경: 최근 0.1초 단위 교전 데이터가 Hugging Face에 추가 공개됨 → 본인 연구 REWIND에 강화학습을 추가 적용
- REWIND의 한계
  - 생성한 후보 중에서 고르기만 함 → 후보에 없는 미세 조정(150 u 후퇴, 2초 늦은 진입)은 불가
  - 더 좋은 동선을 찾으려면 후보 수 K를 늘려야 함 → 비용도 K에 비례 (후보당 약 70 ms)
- 목표: REWIND 후보 1개를 base로 두고, 아군 5명의 위치를 1.28초마다 고치는 residual policy를 RL로 학습

## 1. 환경 구성 (Custom Environment)

![MDP](site/figs/mdp.png)

직접 만든 Gymnasium 환경 `TeamfightRefineEnv(gymnasium.Env)` (`check_env` 통과)와, 환경 256개를 GPU에서 함께 돌리는 `RefineVecEnv`(SB3 VecEnv)입니다. 코드는 [`rlrewind/env.py`](rlrewind/env.py).

| 항목 | 정의 |
|---|---|
| 에피소드 | 교전 하나 + 그 교전의 REWIND 후보 하나 (80프레임, 프레임 0.128초) |
| 시간 단계 | 10프레임(1.28초) 묶음 하나. 교전의 첫 사망 시점에서 끝남 (평균 5.7 step) |
| 상태 (182차원) | 선수 10명 × 15 특징(위치, 기준 동선의 다음 변위, 현재 오프셋, 지형 SDF, 체력, 사거리, 속도, 사망 확률 등) + 전역 5 + 지시 one-hot 5 + action gradient 22 |
| 행동 (연속 10차원) | 아군 5명의 (x, y) 오프셋, step당 최대 150 u, 누적 600 u 이내. 행동 0 = REWIND 후보 그대로 |
| 전이 | 정책은 목표 오프셋만, 물리 계층이 벽 밀어내기와 속도 제한 처리 |
| 보상 | 매 step의 U 증가분 (potential-based shaping) − 이동 penalty − 지시 위반 증가분, ×10 |

U(Utility) = 상대 기대 사망 수 − 아군 기대 사망 수 (단위 명). 기대 사망 수 = TFGN이 예측한 팀 5명의 사망 확률 합. 평가 표의 Utility 이득은 base 후보 대비 증가량이고, 동선 그림의 값은 실제 경기 동선 대비 변화입니다.

| Reward 설계 | 이유 | 확인 (500k step, 해당 요소만 바꿈) |
|---|---|---|
| 매 step의 U 증가분 (shaping) | 끝에서 한 번만 주면 어느 행동이 좋았는지 알기 어려움 | 끝에서 한 번만 지급 → 최종 이득은 같고, val 이득 0.25 도달이 100k → 175k step으로 늦어짐 |
| 크기 ×10 | step당 변화가 기대 사망 0.005명 수준 → 탐색 noise에 묻힘 | ×1 → 최종 이득은 같고, SAC의 val 이득 0.25 도달이 125k → 250k step으로 늦어짐 |
| 이동 penalty λ_trust 0.02 | REWIND 후보에서 멀어지면 TFGN 예측 신뢰 하락 | 제거 → 이득과 평균 이동(213 u) 모두 변화 없음 (이 크기에서는 효과 미확인) |
| 학습용 TFGN seed 42·1, 채점용 seed 2 | reward 모델의 빈틈만 파고드는지 확인 | seed 2로 채점해도 이득의 90 % 유지 (학습 없는 방법도 85 ~ 91 %) |

### 데이터 분리

| 묶음 | 교전 수 | 경기 수 | 쓰임 |
|---|---|---|---|
| 학습 | 10,400 | 2,802 | 정책 학습 |
| val (코드·파일 이름은 dev) | 200 | 148 | 25k step마다 평가, checkpoint 선택 |
| test | 500 | 500 | 최종 채점 (개발 중 쓰지 않음) |

세 묶음은 경기가 겹치지 않습니다. 2026-12-08 점검에서 예전 val이 학습과 같은 경기를 공유했고 예전 test의 수치를 보며 설계를 정한 것을 확인해, val과 test를 새로 뽑고 전부 다시 학습했습니다. 아래 수치는 모두 새 절차의 결과입니다. 예전 결과는 개발 기록으로 남겼습니다 ([`docs/05_report/report.md`](docs/05_report/report.md) 부록 A, `runs_v1/`).

## 2. 강화학습 알고리즘 적용

- 알고리즘 5종 (Stable-Baselines3 2.8.0)
  - On-policy: PPO, A2C (지금 정책으로 모은 경험만 사용)
  - Off-policy: SAC, TD3, DDPG (지난 경험을 replay buffer에 모아 다시 사용)
  - 행동이 연속값이라 연속 행동용 알고리즘만 선택 (DQN 제외)
- 공통 조건: 환경 256개, 500k step, 같은 관측과 reward, 네트워크 [256, 256], 학습률 3e-4 (A2C 7e-4), γ 0.99, 학습 시드 3개 (0·1·2)
- gradient update 횟수는 알고리즘 기본 설정대로 다름: PPO 2,480회, A2C 245회, SAC·TD3·DDPG 약 30,640회
- PPO 하이퍼파라미터 비교: 학습률 1e-4·1e-3, 할인율 γ 0.9, 네트워크 64×64
- 실험 목록: [`jobs/jobs_final.txt`](jobs/jobs_final.txt) (33개), 기록: `runs/*/` (`run.json`, `dev_log.jsonl`)

## 3. 성능 및 결과 분석

지표
- 에피소드 보상 합계, 에피소드 길이, 성공률: 학습 중 TensorBoard 기록 (`episode/return`, `episode/len`, `episode/success`, SB3 `rollout/*`)
- 성공률 = 고친 동선의 Utility가 고치기 전 후보(base)보다 오른 교전 비율
- 최종 평가: test 교전 500개를 reward에 쓰지 않은 TFGN seed 2로 채점. 구간은 교전 부트스트랩 95 %

### 3.1 학습 곡선 (알고리즘 5종)

![학습 곡선](site/figs/course_algos.png)

선은 학습 시드 3개의 평균, 띠는 시드 최소 ~ 최대입니다. 보상 합계와 성공률은 다섯 알고리즘 모두 오른 뒤 수렴합니다. 같은 step 수에서는 TD3와 DDPG가 가장 빨리 오르고 A2C가 가장 느립니다 (gradient update 횟수가 다릅니다). 에피소드 길이는 교전의 첫 사망 시점까지라 데이터가 정하고, 정책이 바꿀 수 없어 학습 내내 5.7 step으로 일정합니다. (a)·(b)·(c)는 학습 중 교전(최근 2,000개 평균), (d)는 학습과 다른 경기의 val 교전 200개입니다.

### 3.2 알고리즘 비교 (test 교전 500개, 학습 시드 3개)

| 알고리즘 | 종류 | test Utility 이득 (시드 0 / 1 / 2) | 평균 ± 표준편차 | 성공률 | 최종 보상 합계 | gradient update 횟수 |
|---|---|---|---|---|---|---|
| PPO | On-policy | +0.258 / +0.256 / +0.260 | +0.258 ± 0.002 | 89.1 % | 2.59 | 2,480 |
| A2C | On-policy | +0.247 / +0.250 / +0.249 | +0.249 ± 0.002 | 88.6 % | 2.20 | 245 |
| **SAC** | Off-policy | +0.268 / +0.267 / +0.261 | **+0.265 ± 0.004** | 89.6 % | 2.87 | 30,640 |
| TD3 | Off-policy | +0.254 / +0.248 / +0.243 | +0.249 ± 0.006 | 87.1 % | 2.58 | 30,640 |
| DDPG | Off-policy | +0.230 / +0.240 / +0.252 | +0.241 ± 0.011 | 86.2 % | 2.50 | 30,640 |
| REWIND best-of-8 (학습 없음) | – | +0.247 | | 77.2 % (동률 포함 89.2 %) | – | – |

- 다섯 알고리즘의 test 이득은 +0.241 ~ +0.265로 비슷합니다. SAC와 PPO가 높고 DDPG가 가장 낮지만, 차이가 최대 0.025라 시드 3개로 순위를 확정하기는 어렵습니다.
- 학습 중 보상 합계와 test 이득 모두 SAC가 가장 높습니다. A2C는 보상 합계가 가장 낮지만 test 이득은 TD3와 같습니다.
- best-of-8의 성공률이 낮은 것은 base 후보를 그대로 고른 교전 12 %가 동률이기 때문입니다. 성공률만으로 RL이 낫다고 할 수 없습니다.

### 3.3 하이퍼파라미터 (PPO)

![하이퍼파라미터](site/figs/course_hparams.png)

| 설정 | test Utility 이득 | 성공률 | 기본과의 차이 [95 % CI] |
|---|---|---|---|
| 기본 (lr 3e-4, γ 0.99, 256×256) | +0.258 | 89.8 % | 기준 |
| lr 1e-4 | +0.259 | 88.6 % | +0.001 [−0.011, +0.013] |
| lr 1e-3 | +0.262 | 89.0 % | +0.004 [−0.009, +0.017] |
| γ 0.9 | +0.257 | 88.4 % | −0.001 [−0.013, +0.010] |
| 네트워크 64×64 | +0.245 | 88.2 % | −0.013 [−0.026, +0.000] |

학습률 1e-4와 64×64 네트워크는 초반에 느리게 배우지만, 500k step에서는 다섯 설정 모두 비슷한 수준에 도달합니다. 교전이 평균 5.7 step으로 짧아 γ의 영향이 작습니다. 같은 설정에서 시드만 바꾼 실행의 차이는 ±0.002입니다.

### 3.4 관측 설계와 Ablation

![관측 설계](site/figs/course_obs.png)

action gradient는 'Utility가 오르는 방향'을 TFGN 미분으로 계산한 값입니다. 다른 조건은 그대로 두고 이 값만 관측에서 빼면(a) 다섯 알고리즘 모두 val ΔU가 0.07 ~ 0.11에 머물고, 넣으면(b) 모두 0.26 ~ 0.29로 오릅니다. test 이득은 없음 +0.06 ~ +0.10, 있음 +0.23 ~ +0.27입니다.

| 뺀 것 (PPO 500k, 시드 0, 이득 +0.258 대비) | test 이득 차이 [95 % CI] | 변화율 | 다른 효과 |
|---|---|---|---|
| action gradient 관측 | −0.180 [−0.204, −0.156] | ▼70 % | |
| shaping (끝에서 한 번만 reward) | +0.007 [−0.006, +0.019] | 유의하지 않음 | 초반 학습이 느려짐 |
| reward ×10 | +0.004 [−0.008, +0.016] | 유의하지 않음 | SAC의 초반 학습이 느려짐 |
| 학습 데이터 (2,400개로 축소) | +0.002 [−0.012, +0.016] | 유의하지 않음 | |
| 이동 penalty | +0.001 [−0.010, +0.011] | 유의하지 않음 | 평균 이동 213 u로 같음 |
| 물리 보정 | +0.015 [+0.004, +0.026] | ▲6 % | 벽 침범 2.8 % → 5.6 % |
| opponent randomization | +0.011 [−0.002, +0.024] | 유의하지 않음 | |

이득에 뚜렷하게 기여한 것은 action gradient 관측 하나입니다. shaping과 reward ×10은 최종 이득이 아니라 학습 속도에 기여했습니다. 물리 보정은 이득을 조금 낮추는 대신 벽 침범을 절반으로 줄입니다.

### 3.5 REWIND와 비교

| 방법 | 생성 후보 수 | Utility 이득 (base 대비) | REWIND best-of-8 대비 | 상대 재생성 시 성공률 |
|---|---|---|---|---|
| REWIND best-of-8 | 8 | +0.247 | 기준 | 58.2 % |
| REWIND best-of-32 | 32 | +0.368 | ▲49 % | 61.5 % |
| Gradient rule (학습 없음) | 1 | +0.256 | ▲4 % | 64.4 % |
| CEM (교전마다 탐색 256회) | 1 | +0.353 | ▲43 % | 66.2 % |
| RL (PPO) | 1 | +0.258 | ▲5 % | 64.1 % |
| Gradient rule + 후보 8개 | 8 | **+0.482** | **▲96 %** | 68.0 % |
| **REWIND best-of-8 + RL** | 8 | +0.478 | ▲94 % | **68.9 %** |

- RL 미세 조정이 필요한 이유: best-of-8에서 후보를 32개로 늘리면 +0.121 [+0.102, +0.140], 같은 후보 8개를 RL로 고치면 +0.232 [+0.207, +0.257] 오릅니다. 고르기만 해서는 후보에 없는 동선에 닿지 못합니다.
- 선택과 미세 조정의 이득은 거의 그대로 더해집니다 (+0.247, +0.258 → +0.478, 합의 95 %).
- REWIND best-of-8 + RL은 best-of-32보다 약 30 % 큽니다 (+0.111 [+0.087, +0.135]). 상대 동선을 다시 생성해도 +0.093 [+0.064, +0.123]입니다.
- RL과 학습 없는 Gradient rule은 차이가 없습니다 (후보 1개 +0.002 [−0.010, +0.014], 후보 8개 −0.004 [−0.016, +0.009]).
- CEM은 RL보다 높지만 교전당 192 ms로 RL(13 ms)의 약 15배입니다.

![동선 예시](site/figs/traj_examples.png)

동선 비교 애니메이션: [RL 이득 최대](site/figs/traj_anim_1.gif) · [중앙값](site/figs/traj_anim_2.gif) · [하위 5 %](site/figs/traj_anim_3.gif)

### 3.6 정리와 한계

- 결과
  - 알고리즘 5종 모두 학습 성공 (보상 합계·성공률 수렴), test Utility 이득 +0.241 ~ +0.265 (시드 3개 평균)
  - 알고리즘 간 차이는 최대 0.025로 작음: SAC·PPO가 높고 DDPG가 가장 낮음
  - 하이퍼파라미터(학습률·γ·네트워크 크기)를 바꿔도 test 이득 차이 0.013 이내
  - 효과의 핵심: action gradient 관측 (제거 시 이득 70 % 소실, 다섯 알고리즘 공통)
  - RL 미세 조정이 필요한 이유: 후보를 4배로 늘리면 +0.121, 같은 후보를 RL로 고치면 +0.232
  - REWIND 후보 8개 + RL → 후보 32개 중 선택보다 Utility 이득 약 30 % 증가 (후보 수 1/4)
- 한계
  - 학습 없는 Gradient rule과 RL의 이득이 같음 → RL만의 이점은 아직 확인되지 않음
  - 점수 = TFGN 예측값 (실제 경기 아님) → XGBoost로 평가하면 이득이 46 %로 감소
  - 상대 = 기록된 동선만 재생, 위치를 바꿔도 체력 변화 미반영
  - 학습 시드 3개, 알고리즘별 튜닝 없음, gradient update 횟수가 다름
- Future work: LLM 코치 지시 연동 (예비 구현, rally·range 준수율 +11.6 %p·+9.4 %p). 자세한 내용은 [`docs/05_report/report.md`](docs/05_report/report.md) §4.5

## 4. 데이터

- 공개 데이터: [maknee/league-of-legends-decoded-replay-packets](https://huggingface.co/datasets/maknee/league-of-legends-decoded-replay-packets) (Hugging Face, Apache 2.0)
- 이 레포에는 데이터, 교전 텐서, 에피소드 캐시, 모델 체크포인트를 넣지 않았습니다 (Riot 정책상 리플레이 파생 데이터 재배포를 하지 않음).
- 실험 규모: 277,767경기에서 뽑은 교전, 학습 교전 10,400개(2,802경기), val 200개(148경기), test 500개(500경기). 세 묶음은 경기가 겹치지 않음.

## 5. 설치와 실행

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

코드는 REWIND의 확산 생성기(DTG)와 위험 모델(TFGN) 코드·체크포인트를 읽기 전용으로 씁니다. 경로는 환경 변수로 지정합니다.

| 변수 | 내용 |
|---|---|
| `RLREWIND_KBS_GEN` | 생성기·TFGN 코드(`vendor/tgl`), 교전 데이터, 체크포인트, LLM 지시 캐시가 있는 폴더 |
| `RLREWIND_SDF` | 지형 signed distance field (`terrain_sdf_edited.npz`) |
| `RLREWIND_WS` | 출력 위치 (기본값: 레포 루트, `cache/`·`runs/`·`tmp/` 생성) |

```bash
cd rlrewind
# 에피소드 캐시 (확산 후보 + 채점 입력). pool_all = pool + pool2 를 합친 학습 교전 10,400개
python -B build_cache.py --set pool  --n 2400 --K 8  --out ../cache/pool.npz
python -B build_cache.py --set dev2  --n 200  --K 8  --out ../cache/dev_clean.npz   # 학습과 경기가 겹치지 않는 val
python -B build_cache.py --set test2 --n 500  --K 32 --out ../cache/test2.npz --seed 1   # 개발 중 쓰지 않은 test
# 실험 33개 (알고리즘 5종 × 시드 3, action gradient 없는 실행 5, PPO 하이퍼파라미터 4, ablation 9), GPU 슬롯 지정
python -B runner.py ../jobs/jobs_final.txt --slots 0 0 1
# 한 개만 학습
python -B train.py --algo ppo --name my_run --steps 500000 --lr 3e-4 --gamma 0.99 --net 256 256 \
    --pool ../cache/pool_all.npz --cfg grad_obs=true grad_inst=true grad_unit=true rew_scale=10 inst_norm=scale
# test 평가 (학습 없는 방법 → 정책), 표, 그림
bash final_pipeline.sh baselines && bash final_pipeline.sh policies
python -B final_tables.py
python -B fig_course.py table && python -B fig_course.py algos && python -B fig_course.py hparams && python -B fig_course.py obs
# TensorBoard
python -m tensorboard.main --logdir ../runs
```

## 6. 구성

| 경로 | 내용 |
|---|---|
| `rlrewind/` | `env.py`(gymnasium Env + SB3 VecEnv), `scorer.py`(배치 TFGN 채점), `build_cache.py`, `train.py`, `runner.py`(GPU 작업 큐), `evaluate.py`, `final_pipeline.sh`(평가 순서), `fig_course.py`(학습 곡선·알고리즘 표), `react.py`(상대 반응 재생성), `paired.py`, `final_tables.py`, `fig.py`, `fig_deck.py`, `build_site.py`, `_test_*.py` |
| `docs/` | 01 research → 02 spec → 03 plan → 04 analysis → 05 report → 06 future works |
| `runs/` | 최종 절차의 실행 33개: `run.json`(설정), `dev_log.jsonl`(val 학습 곡선), 알고리즘 시드 0과 PPO 하이퍼파라미터 실행의 `tb/`(TensorBoard: `python -m tensorboard.main --logdir runs`), `eval/*/` 평가 요약 JSON, `eval/course_results.json`(알고리즘 표) |
| `runs_v1/` | 예전 절차(예전 val·test)의 실행 기록. 개발 과정 기록용 |
| `jobs/` | 실험 목록 (`jobs_final.txt` = 최종 실험 33개, `v1/` = 예전 절차의 목록) |
| `site/` | 프로젝트 페이지와 그림 |
| `deck/` | 발표 자료 원본(`deck_content.py`), 다이어그램 HTML(`diagrams/`), Deep Review 등록 스크립트 |

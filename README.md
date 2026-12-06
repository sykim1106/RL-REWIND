# RL-REWIND: 강화학습으로 팀 교전 포지셔닝 추천하기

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
| 보상 | 매 step의 U 증가분 (potential-based shaping) − 이동 벌점 − 지시 위반 증가분, ×10 |

U = 상대 기대 사망 수 − 아군 기대 사망 수 (TFGN 예측). 학습 교전 10,400개, dev 200개, test 500개 (277,767경기 데이터).

| Reward 설계 | 이유 | 확인 (PPO 300k, 해당 요소만 바꿈) |
|---|---|---|
| 매 step의 U 증가분 (shaping) | 끝에서 한 번만 주면 어느 행동이 좋았는지 알기 어려움 | 끝에서 한 번만 지급 → 이득 ▼6 % |
| 크기 ×10 | step당 변화가 기대 사망 0.005명 수준 → 탐색 noise에 묻힘 | ×1 → ▼4 % (유의하지 않음) |
| 이동 벌점 λ_trust 0.02 | REWIND 후보에서 멀어지면 TFGN 예측 신뢰 하락 | 제거 → 평균 이동 185 u → 202 u |
| 학습용 TFGN seed 42·1, 채점용 seed 2 | reward 모델의 빈틈만 파고드는지 확인 | seed 2로 채점해도 이득의 92 % 유지 |

## 2. 강화학습 알고리즘 적용

- 알고리즘 5종 (Stable-Baselines3 2.8.0)
  - On-policy: PPO, A2C (지금 정책으로 모은 경험만 사용)
  - Off-policy: SAC, TD3, DDPG (지난 경험을 replay buffer에 모아 다시 사용)
  - 행동이 연속값이라 연속 행동용 알고리즘만 선택 (DQN 제외)
- 같은 조건: 500k step, 환경 256개, seed 0, 같은 관측과 reward, 네트워크 [256, 256], 학습률 3e-4 (A2C 7e-4), γ 0.99
- PPO 하이퍼파라미터 비교: 학습률 1e-4·1e-3, 할인율 γ 0.9, 네트워크 64×64
- 실험 목록: [`jobs/jobs_course.txt`](jobs/jobs_course.txt), 기록: `runs/c_*/` (`run.json`, `dev_log.jsonl`)

## 3. 성능 및 결과 분석

지표
- 에피소드 보상 합계, 에피소드 길이, 성공률: 학습 중 TensorBoard 기록 (`episode/return`, `episode/len`, `episode/success`, SB3 `rollout/*`)
- 성공률 = 고친 동선의 Utility가 고치기 전 후보(base)보다 오른 교전 비율
- 최종 평가: test 교전 500개를 reward에 쓰지 않은 TFGN seed 2로 채점

### 3.1 학습 곡선 (알고리즘 5종)

![학습 곡선](site/figs/course_algos.png)

보상 합계와 성공률은 다섯 알고리즘 모두 오른 뒤 수렴합니다. TD3와 DDPG가 가장 빨리 오르고(약 0.1M step), SAC가 최종 보상 합계가 가장 높으며, A2C가 가장 느립니다. 에피소드 길이는 교전의 첫 사망 시점까지라 데이터가 정하고, 정책이 바꿀 수 없어 학습 내내 5.7 step으로 일정합니다. (a)·(b)·(c)는 학습 중 교전(최근 2,000개 평균), (d)는 학습에 쓰지 않은 dev 교전 200개입니다. 성공률은 reward 모델 기준입니다.

### 3.2 알고리즘 비교 (test 교전 500개)

| 알고리즘 | 종류 | test Utility 이득 [95 % CI] | PPO와의 차이 [95 % CI] | test 성공률 | 최종 보상 합계 | 학습 시간 |
|---|---|---|---|---|---|---|
| **PPO** | On-policy | +0.284 [+0.257, +0.311] | 기준 | 86.2 % | 2.60 | 15분 |
| A2C | On-policy | +0.247 [+0.222, +0.273] | -0.037 [-0.053, -0.021] | 84.4 % | 2.21 | 26분 |
| SAC | Off-policy | +0.273 [+0.248, +0.299] | -0.010 [-0.024, +0.003] | 86.4 % | 2.88 | 20분 |
| TD3 | Off-policy | +0.266 [+0.239, +0.292] | -0.018 [-0.034, -0.002] | 84.6 % | 2.61 | 17분 |
| DDPG | Off-policy | +0.257 [+0.232, +0.282] | -0.027 [-0.045, -0.009] | 86.6 % | 2.56 | 51분 |
| REWIND best-of-8 (학습 없음) | – | +0.234 | | 76.4 % | – | – |

- test Utility 이득은 PPO가 가장 높고, SAC와의 차이는 유의하지 않습니다. A2C, TD3, DDPG는 PPO보다 유의하게 낮습니다.
- 학습 중 보상 합계는 SAC가 가장 높지만 test 이득은 PPO가 가장 높습니다. reward 모델(seed 42·1)과 채점 모델(seed 2)의 점수가 다를 수 있습니다.
- test 성공률은 84.4–86.6 %로, 모든 알고리즘이 REWIND best-of-8(76.4 %)보다 높습니다.
- DDPG와 A2C는 다른 사용자와 같이 쓰는 GPU에서 학습해 시간이 길게 측정됐습니다.

### 3.3 하이퍼파라미터 (PPO)

![하이퍼파라미터](site/figs/course_hparams.png)

| 설정 | test Utility 이득 | 성공률 | 기본과의 차이 [95 % CI] |
|---|---|---|---|
| 기본 (lr 3e-4, γ 0.99, 256×256) | +0.284 | 86.2 % | 기준 |
| lr 1e-4 | +0.284 | 88.0 % | +0.001 [-0.011, +0.013] |
| lr 1e-3 | +0.270 | 87.6 % | -0.014 [-0.027, -0.000] |
| γ 0.9 | +0.283 | 86.6 % | -0.000 [-0.011, +0.011] |
| 네트워크 64×64 | +0.274 | 86.2 % | -0.010 [-0.024, +0.005] |

학습률 1e-4와 64×64 네트워크는 초반에 느리게 배우지만, 500k step에서는 다섯 설정 모두 비슷한 수준에 도달합니다. 교전이 평균 5.7 step으로 짧아 γ의 영향이 작습니다. lr 1e-3만 기본보다 0.014 낮고, 95 % 구간 상한이 0에 걸쳐 경계선입니다.

### 3.4 관측 설계와 Ablation

![관측 설계](site/figs/learning_curves.png)

action gradient('Utility가 오르는 방향'을 TFGN 미분으로 계산한 값)를 관측에 넣기 전(a)에는 다섯 알고리즘 모두 ΔU ≈ 0이고, 넣은 뒤(b)에는 모두 0.26–0.31로 오릅니다.

| 뺀 것 (v2 PPO 300k 대비) | Utility 이득 변화 | 다른 효과 |
|---|---|---|
| action gradient 관측 | ▼77 % | |
| shaping (끝에서 한 번만 reward) | ▼6 % | |
| reward ×10 | ▼4 % | 유의하지 않음 |
| 학습 데이터 (2,400개로 축소) | ▼2 % | 유의하지 않음 |
| trust-region penalty | ≈ 0 % | 평균 이동 185 u → 202 u |
| 물리 보정 | ▲2 % | 벽 침범 3.2 % → 6.2 % |
| opponent randomization | ≈ 0 % | |

### 3.5 REWIND와 비교

| 방법 | 생성 후보 수 | Utility 이득 (base 대비) | REWIND best-of-8 대비 | 상대 재생성 시 성공률 |
|---|---|---|---|---|
| REWIND best-of-8 | 8 | +0.234 | 기준 | 59.0 % |
| REWIND best-of-32 | 32 | +0.364 | ▲56 % | 63.9 % |
| Gradient rule (학습 없음) | 1 | +0.263 | ▲12 % | 61.5 % |
| RL (v4 PPO) | 1 | +0.278 | ▲19 % | 60.9 % |
| **REWIND best-of-8 + RL** | 8 | **+0.503** | **▲115 %** | **67.5 %** |

REWIND best-of-8 + RL은 best-of-32보다 Utility 이득이 약 38 % 큽니다 (+0.139 [+0.116, +0.163]). 상대 동선을 다시 생성해도 약 41 % 큽니다.

![동선 예시](site/figs/traj_examples.png)

동선 비교 애니메이션: [RL 이득 최대](site/figs/traj_anim_1.gif) · [중앙값](site/figs/traj_anim_2.gif) · [하위](site/figs/traj_anim_3.gif)

### 3.6 정리와 한계

- 결과
  - 알고리즘 5종 모두 학습 성공 (보상 합계·성공률 수렴), test 성공률 84.4–86.6 % (REWIND best-of-8 76.4 %)
  - test Utility 이득은 PPO 최고(+0.284), SAC와 차이 없음, A2C·TD3·DDPG는 유의하게 낮음
  - TD3·DDPG는 가장 빨리 배우지만 최종 이득은 낮음 → 빠른 학습이 곧 좋은 결과는 아님
  - 하이퍼파라미터(학습률·γ·네트워크 크기)를 바꿔도 test 이득 차이 0.015 이내 → 설정에 강건
  - REWIND 후보 8개 + RL → 후보 32개 중 선택보다 Utility 이득 약 38 % 증가 (후보 수 1/4)
  - 효과의 핵심: action gradient 관측 (제거 시 이득 77 % 소실). 단, gradient만 따르는 규칙보다 RL이 나은지는 아직 불확실

- 한계
  - 점수 = TFGN 예측값 (실제 경기 아님) → XGBoost로 평가하면 이득이 37 %로 감소
  - 에피소드 길이는 데이터가 정함 → 길이로는 학습 진행을 볼 수 없음
  - 상대 = 기록된 동선만 재생, 위치를 바꿔도 체력 변화 미반영
- Future work: LLM 코치 지시 연동 (예비 구현, rally·range 준수율 +11.7 %p·+9.4 %p). 자세한 내용은 [`docs/05_report/report.md`](docs/05_report/report.md) §4.5

## 4. 데이터

- 공개 데이터: [maknee/league-of-legends-decoded-replay-packets](https://huggingface.co/datasets/maknee/league-of-legends-decoded-replay-packets) (Hugging Face, Apache 2.0)
- 이 레포에는 데이터, 교전 텐서, 에피소드 캐시, 모델 체크포인트를 넣지 않았습니다 (Riot 정책상 리플레이 파생 데이터 재배포를 하지 않음).
- 실험 규모: 277,767경기에서 뽑은 교전, 학습 교전 10,400개, dev 200개, test 500개.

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
# 에피소드 캐시 (확산 후보 + 채점 입력)
python -B build_cache.py --set pool --n 2400 --K 8  --out ../cache/pool.npz
python -B build_cache.py --set dev  --n 200  --K 8  --out ../cache/dev.npz
python -B build_cache.py --set test --n 500  --K 32 --out ../cache/test.npz --seed 1
# 과제 실험 9개 (알고리즘 5종 + PPO 하이퍼파라미터 4종), GPU 슬롯 지정
python -B runner.py ../jobs/jobs_course.txt --slots 0 0 1
# 한 개만 학습
python -B train.py --algo ppo --name my_run --steps 500000 --lr 3e-4 --gamma 0.99 --net 256 256 \
    --pool ../cache/pool_all.npz --cfg grad_obs=true grad_inst=true grad_unit=true rew_scale=10 inst_norm=scale
# test 평가, 그림, 표
python -B evaluate.py --runs c_ppo c_a2c c_sac c_td3 c_ddpg --out ../runs/eval/test_main
python -B fig_course.py table && python -B fig_course.py algos && python -B fig_course.py hparams
# TensorBoard
python -m tensorboard.main --logdir ../runs
```

## 6. 구성

| 경로 | 내용 |
|---|---|
| `rlrewind/` | `env.py`(gymnasium Env + SB3 VecEnv), `scorer.py`(배치 TFGN 채점), `build_cache.py`, `train.py`, `runner.py`(GPU 작업 큐), `evaluate.py`, `fig_course.py`(과제 그림·표), `react.py`(상대 반응 재생성), `paired.py`, `final_tables.py`, `fig.py`, `fig_deck.py`, `build_site.py`, `_test_*.py` |
| `docs/` | 01 research → 02 spec → 03 plan → 04 analysis → 05 report → 06 future works |
| `runs/` | 실행별 `run.json`(설정), `dev_log.jsonl`(dev 학습 곡선), 과제 실험 `c_*/tb/`(TensorBoard: `python -m tensorboard.main --logdir runs`), `eval/*/` 평가 요약 JSON, `eval/course_results.json`(과제 표) |
| `jobs/` | 실험 목록 (`jobs_course.txt` = 과제 실험) |
| `site/` | 프로젝트 페이지와 그림 |
| `deck/` | 발표 자료 원본(`deck_content.py`), 다이어그램 HTML(`diagrams/`), Deep Review 등록 스크립트 |

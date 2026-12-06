# 02 Spec — RL-REWIND: 확산 후보 위의 잔차 강화학습

작성 2026-11-30. 코드 `workspace/rlrewind/`. 모든 출력은 `workspace/` 아래.

## 1. 문제
REWIND는 확산 생성기가 만든 후보 K개 가운데 효용이 가장 높은 것을 고른다(best-of-K). 고를 수만 있고 고칠 수는 없다.
이 프로젝트는 후보 하나를 **출발점(기준 동선)** 으로 두고, 코칭 대상 팀(블루, 진영 100) 다섯 명의 위치를
1.28초(10프레임) 단위로 조금씩 옮기는 정책을 강화학습으로 학습한다. 정책은 새 교전에 한 번의 전방 계산으로 적용된다(상각 최적화).

## 2. MDP (캡스톤의 "Formalize the problem" 항목 순서)

| 요소 | 정의 |
|---|---|
| 에피소드 | 교전 창 하나 + 그 창의 기준 후보 하나. 생성 구간 80프레임 = [t0−32, t0+48), 프레임 0.128 s |
| 시간 단계 | j = 0…7, 단계마다 10프레임 묶음 하나 |
| 상태(관측) 160차원 | 선수 10명(아군 5 먼저) × 15: 현재 위치(아군 중심 기준, /3000), 기준 동선의 다음 10프레임 변위(/1000), 현재 오프셋(/omax), 지형 SDF 값·기울기 방향, 체력 비율, 생존, 교전 로스터 여부, 평타 사거리, 챔피언 q99 속도, 현재 선수별 사망 확률 / 전역 5: 진행도, 첫 사망까지 남은 프레임, 현재 Φ, 누적 효용 변화, 지시 비용 비율 / 지시 one-hot 5(없음·rally·range·front·adc_back) |
| 행동 10차원 | a ∈ [−1,1]^{5×2}: 아군 다섯 명의 "기준 동선 대비 오프셋"을 묶음 끝에서 dmax·a 만큼 바꿈(dmax 150 u), ‖o‖ ≤ omax(600 u), 묶음 안은 선형 보간 |
| 전이(중간 계층) | 캡스톤의 "Target pose + Motion planner"와 같은 분업: 정책은 목표 오프셋만, 물리 계층이 ① 벽 안 점을 SDF 기울기로 밀어냄(기준 동선이 걷는 곳이었던 프레임만) ② 프레임당 이동을 max(챔피언 q99, 기준 동선 속도)로 제한. **행동 0 = 기준 후보 그대로**(검증: 위치 오차 0) |
| 상대 팀 | 학습: 같은 창의 다른 후보에서 상대 동선을 가져옴(opp_rand, 반응 분포 근사) / 평가: 고정(같은 후보) + **시간 인과 생성기로 다시 생성한 반응 8개** |
| 보상 | 잠재 기반 shaping r_j = Φ(s_{j+1}) − Φ(s_j) − λ_trust·mean(‖o‖/omax)² − λ_inst·(c_{j+1} − c_j)/c_0 |
| Φ | R_opp − w·R_ally, R = TFGN(v3_all_g32hstt_h4) 예측 사망 확률의 팀 합(기대 사망 수), Platt 보정, **보상 시드 42·1**(미러 TTA 없음, fp16). w = 1 |
| 지시 비용 c | LLM(claude-opus-5-5)이 문장을 컴파일한 `cost_torch`(lang_v3 캐시, 검증·인과 탐침 통과본), c_0 = 기준 후보의 비용 |
| 종료 | terminated: 묶음 끝이 첫 사망 프레임(앵커, G 창의 끝)을 넘을 때. 길이 4–8단계. TFGN은 G의 마지막 32프레임만 읽음 |
| 할인 | γ = 0.99 (길이 ≤ 8이라 영향 작음). shaping 합 = Φ_final − Φ_0 (γ=1 기준 telescoping) |

희소 보상 변형: 같은 합을 마지막 단계에 한 번에 준다(`shaped=False`).

## 3. 데이터와 모델 자산 (읽기 전용)

| 자산 | 경로 | 비고 |
|---|---|---|
| 창 데이터 | `lol_research/kbs_gen/data1m_v3/windows/{val,test}` | 3,223,395창 데이터셋(277,767경기, 16.20)의 data1m_v3 뿌리 |
| 생성기 | `kbs_gen/runs/v3_all_s42/best_ema.pt` | 시간 인과 확산(DDIM 50), 2,579,944 학습 창, test-5% minJADE 457.0 |
| 위험 모델 | `kbs_gen/judge_v3_full/runs_tfgn/v3_all_g32hstt_h4_s{42,1,2}.pt` | 1,588,043 교전 학습, test F1 0.827, AUC 0.952 |
| 독립 모델 | `anchor_judge/runs/indep_anchor_xgb.json` | XGBoost, 체력·챔피언 미사용 (보고 전용) |
| LLM 지시 캐시 | `kbs_gen/lang_v3/cache_code/*.py` | 4문장: rally 231100d5, range 15856fc5, front d4868fcf, adc_back 26b1c1cd |
| 지형 | `KDD2028_claude/modules/assets/terrain_sdf_edited.npz` | 1500² 격자, 10 u |

에피소드 캐시(`workspace/rlrewind/build_cache.py`):
- pool: val 분할 사망 창 2,400개 × 후보 8 (학습)
- dev: val 분할의 다른 사망 창 200개 × 후보 8 (모델 선택·조기 판단)
- test: `subsets_v3/test_holdout_2000_death.json`(평가 세트의 사망 창 1,235개) 순서 앞 500개 × 후보 32 (보고 전용)

검증(2026-11-30 02:2x): 배치 GPU 재구성이 `anchor_common.rebuild`의 X를 오차 0으로 재현, 확률은 전체 T 입력 기준 최대 3.2e−7 차이(`_test_scorer.py`).

## 4. 인터페이스
- `TeamfightRefineEnv(gymnasium.Env)`: `reset(seed) -> (obs, info)`, `step(a) -> (obs, r, terminated, truncated, info)`, `render()`(rgb_array). `stable_baselines3.common.env_checker.check_env` 통과.
- `RefineVecEnv(stable_baselines3 VecEnv)`: 같은 엔진, 256 에피소드를 GPU에서 한꺼번에 진행(자동 리셋, `terminal_observation`).
- 학습 `train.py --algo {ppo,a2c,sac,td3,ddpg}`; TensorBoard `workspace/runs/<name>/tb`.

## 5. 평가 지표 (test 500창, 블루 = 코칭 대상)
1. **U_held** (주 지표): 선택·보상에 쓰지 않은 **시드 2** 모델(미러 TTA, fp32)로 다시 계산한 U = (R_opp − R_opp^GT) − (R_ally − R_ally^GT). 관측 경기 대비 기대 사망 수 변화.
2. U_rew: 보상 시드(42·1)로 계산한 같은 값. **U_rew − U_held = 보상 해킹 지표**.
3. U_indep: 구조가 다른 XGBoost 모델(체력·챔피언 미사용)로 계산.
4. ΔR_ally, ΔR_opp 각각(시드 2).
5. 반응 성공 비율: 아군 동선을 고정하고 상대를 시간 인과 생성기로 8번 다시 생성했을 때 U_held ≥ 0인 비율, 반응 평균 U.
6. 기준 후보와의 거리(평균 오프셋 u), 물리: 아군 벽 안 비율, 과속 비율(q99).
7. 지시 준수: LLM 비용 비율 c/c_0, 독립 측정기(`rigor/lang_meters.py`, 사람이 쓴 규칙) 준수율.
8. 계산 비용: 창당 추론 시간.
통계: 창 단위 부트스트랩 2,000회 95 % CI.

## 6. 개정 (04_analysis 결과로 바뀐 것, 최종 주 모델 = v4)
| 항목 | v1 (위 §2) | 최종 v4 |
|---|---|---|
| 보상 눈금 | ×1 | ×10 (`rew_scale=10`) |
| 지시 항 | λ·(c − c_prev)/(c_0 + 0.001) | λ·clip((c − c_prev)/max(c_0, s_i), ±1), s_i = dev 기준 후보 비용 p75 (`inst_norm=scale`) |
| 관측 | 160차원 | 182차원 = 160 + ∂Φ/∂a(아군 5×2, 단위 방향) + ∂c/∂a(5×2, 단위 방향) + 두 기울기의 log10 크기 2개 (`grad_obs, grad_inst, grad_unit`) |
| 기울기 계산 | — | a = 0 에서 bound[j+1] = bound[j] + dmax·δ 로 두고 δ 에 대해 자동 미분: 물리 계층·X 재구성·TFGN(시드 42, fp16)·LLM 비용 함수를 통과. 64창 단위로 나눠 계산 |
| 학습 창 | pool 2,400 × 후보 8 | pool_all 10,400 × 후보 4 (pool + pool2, 서로 겹치지 않음) |
| 학습 길이 | 600k | PPO·SAC·TD3 1M, A2C·DDPG·v4 500k, 절제 300k |

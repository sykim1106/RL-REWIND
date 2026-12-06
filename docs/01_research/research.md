# 01 Research — 강화학습 텀프로젝트 조사

작성 2026-11-30. 근거 파일은 모두 경로를 붙였다.

## 1. 과제 요구 (수업 자료)

출처: 수업 자료 13장 Capstone.

| 캡스톤이 요구하는 것 | 이 프로젝트에서 대응 |
|---|---|
| 문제를 MDP로 정식화: State(관측) / Action / Reward / Episode end(terminated, truncated) | 교전 한 창 = 에피소드. 상태 = 열 명의 현재 위치·체력·지형·기준 동선, 행동 = 코칭 팀 5명의 잔차 이동, 보상 = 사망 위험 효용 변화 + 규칙·지시 비용 (§02_spec) |
| Gymnasium `gym.Env` 인터페이스(`reset`, `step`, `render`, `close`) | `TeamfightRefineEnv(gym.Env)` + 배치 GPU `VecEnv` |
| Action 설계: 너무 많은 일을 에이전트에게 맡기지 않기 (Target pose + Motion planner 예시) | 에이전트는 "구간 끝 웨이포인트의 잔차"만 고르고, 프레임 보간·속도 상한·벽 밀어내기는 중간 계층(물리 투영)이 처리 — 캡스톤의 "Target pose + Motion Planner" 구조와 같음 |
| Sparse vs Dense reward, reward shaping | 종단 효용(희소) vs 잠재 기반 shaping(조밀, Ng et al. 1999) 비교 절제 |
| On-policy(A2C, PPO) vs Off-policy(DDPG, TD3, SAC) 비교 | 다섯 알고리즘 모두 SB3로 같은 환경에서 비교 (Ablation 필수 항목) |
| 평가: success rate, sample efficiency, computation cost, robustness | 성공 비율(U≥0), 학습 곡선(TensorBoard), 처리량, 독립 위험 모델·새 상대 반응에서의 강건성 |
| 실행 환경: Python 3.10, gymnasium 1.2.1, stable-baselines3 2.8.0, torch | 동일 버전 (`workspace/.venv`, torch 2.4.1+cu121) |
| 결과 출력: TensorBoard 권장(필수 아님) | SB3 `tensorboard_log` + 커스텀 스칼라 |

## 2. 선행 작업

### 2.1 REWIND (KDD 2027)
- 교전 정의: 기본 공격 사거리 안의 상대, 400 u 안의 아군을 이은 묶음 ≥4명(팀마다 ≥2명).
- DTG: 확산 생성기가 열 명의 동선 + 체력·자원을 함께 생성, 지형(SDF)·챔피언 임베딩·이동기 프로파일 조건, 벽·속도·겹침 물리 가이던스.
- TFGN: 사망 위험 모델(F1 76.4).
- 효용: U = ΔR_opp − ΔR_ally (가중 w, η 항은 선택). 후보 1,024개 중 효용 최대를 추천 → 아군 위험 −24.8%p, 상대 +31.8%p.
- **한계(이 프로젝트의 출발점)**: 추천은 "생성된 후보 중 하나 고르기(best-of-K)"뿐이다. 후보 풀에 없는 미세한 위치 조정(예: 한 선수가 2초 늦게 진입, 150 u 뒤로 빠지기)은 K를 아무리 늘려도 우연에 기대야 한다. K를 키우면 비용이 선형으로 늘고(K=1,024에 교전당 약 30초) 이득은 로그적으로만 오른다(REWIND Fig. 5).

### 2.2 LLM 지시 가이던스 (REWIND 후속 작업)
- LLM이 코치 지시 문장을 비용 함수로 컴파일해 재학습 없이 확산 가이던스로 반영하고, 준수는 별도 판정 규칙으로 확인한다. 상대 반응은 시간 인과적으로 여러 개 생성해 "성공 비율"(U≥0 반응 비율)로 본다.
- 데이터: 277,767경기(다이아~챌린저, 16.20.824.8524), 창 3,223,395개(학습 2,579,944 / 검증 325,283 / 테스트 318,168), 경기 해시 8:1:1.
- 남은 문제: 가이던스는 샘플링 중 비용 기울기를 따를 뿐 "어떤 수정이 사망 위험을 얼마나 줄이는가"를 순차 의사결정으로 학습하지 않는다. 선택은 여전히 후보 풀 안에서 고른다.

### 2.3 TacticGen (Xu et al., arXiv:2604.18210, https://shengxu.net/TacticGen/)
- 축구 다중 에이전트 확산 트랜스포머 + 추론 시점 가이던스(규칙 함수, LLM이 작성한 함수, 가치 모델). 동선 생성·시각화 페이지 구성의 참고 대상.

## 3. 강화학습으로 생성 동선을 고치는 선행연구

| 연구 | 하는 일 | 이 프로젝트에 가져오는 것 |
|---|---|---|
| Residual Policy Learning (Silver et al., arXiv:1812.06298, 2018); Residual RL for Robot Control (Johannink et al., ICRA 2019) | 기존 제어기 출력에 정책이 잔차만 더해 학습 | **확산 기준 동선 + RL 잔차** 구조. 잔차 0 = REWIND 후보 그대로라 시작부터 성능 하한 보장 |
| DDPO (Black et al., ICLR 2024), DPPO (Ren et al., ICLR 2025) | 확산 모델의 디노이징 과정을 MDP로 보고 정책경사로 미세조정 | 대안으로 검토, 채택하지 않음: 생성기 재학습 비용(18.9M 파라미터, 3.2M 창)이 텀프로젝트 범위를 넘고, 생성기를 고정해야 REWIND와 공정 비교 가능 |
| Groom 등 (MLSA 2026, arXiv:2606.06353) | 축구 코너킥에서 그래프 RL이 위치·속도를 조정, 슛 확률 모델이 보상 | 예측 모델을 보상으로 쓰는 RL의 직접 선행. 한계: 상대 고정, 보상 모델과 평가 모델이 같음 → 우리는 **독립 모델로 재채점** |
| Potential-based shaping (Ng, Harada, Russell, ICML 1999) | F = γΦ(s′) − Φ(s)는 최적 정책을 바꾸지 않음 | 조밀 보상 설계 근거 (Φ = 부분 수정 동선의 효용) |
| Reward model overoptimization (Gao, Schulman, Hilton, ICML 2023) | 학습된 보상 모델을 세게 최적화하면 실제 목표와 벌어짐 | 신뢰 영역(잔차 크기 벌점, 기준 동선 근방) + 다른 시드 위험 모델로 재채점해 해킹 측정 |
| PPO (Schulman et al. 2017), A2C (Mnih et al. 2016), DDPG (Lillicrap et al. 2016), TD3 (Fujimoto et al. 2018), SAC (Haarnoja et al. 2018) | 수업 11–13장의 연속 제어 알고리즘 | 비교 대상 다섯 개 (Ablation) |
| CEM / 무작위 탐색 (교전별 직접 최적화) | 학습 없이 창마다 행동을 탐색 | RL이 "상각된(amortized) 정책"으로서 갖는 이점(새 교전에 즉시 적용, 비용)을 보이는 비교 기준 |

## 4. 결론 — 연구 질문
REWIND의 "후보 중 고르기"를 **"후보를 출발점으로 순차적으로 고치기"** 로 바꾼다.
1. RQ1: 확산 기준 동선 위의 잔차 RL 정책이 같은 계산 예산의 best-of-K 선택보다 효용(ΔR_opp − ΔR_ally)을 더 올리는가?
2. RQ2: 그 이득이 보상에 쓰지 않은 위험 모델·새 상대 반응에서도 남는가(보상 해킹 여부)?
3. RQ3: 어떤 RL 기법(PPO/A2C/SAC/TD3/DDPG)이 이 MDP에 맞는가, 보상 설계(희소/조밀, 신뢰 영역, LLM 지시 항)는 각각 얼마나 기여하는가?
4. RQ4: LLM이 컴파일한 코치 지시를 보상 항으로 넣으면 재학습 없이(지시 조건부 정책) 준수율이 오르는가?

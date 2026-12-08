# 문서 지도와 작업 순서 (workflow)

텀프로젝트: **REWIND 동선 위의 잔차 강화학습 — 교전 동선의 세밀한 조정 (RL-REWIND)**.
작업 위치는 `workspace/` 안으로 한정한다(venv `workspace/.venv`, 캐시·체크포인트·로그 모두 `workspace/` 아래).

| 순서 | 폴더 | 파일 | 내용 |
|---|---|---|---|
| 1 | `01_research/` | `research.md` | 과제 요구, 선행 작업(REWIND, LLM 지시 가이던스, TacticGen), RL 선행연구, 연구 질문 |
| 2 | `02_spec/` | `spec.md` | MDP 정식화(상태·행동·보상·종료), 환경 인터페이스, 데이터·모델 자산, 평가 지표 |
| 3 | `03_plan/` | `plan.md`, `workflow.md` | 구현 단계, 실험 목록(주 비교 + Ablation), 계산 예산, 판정 규칙(결과 보기 전에 고정) |
| 4 | `04_analysis/` | `diagnosis.md` → `improve_plan.md` → `improve_result.md` → `improvement_report.md` | 첫 결과의 문제 진단 → 개선 계획 → 개선 실험 결과 → 종합 (예전 dev·test에서 진행한 개발 기록) |
| 5 | `05_report/` | `report.md`, `tables.md`, `tables_v1.md` | 최종 결과 보고. 2026-12-08에 dev·test를 새로 뽑고 다시 실험한 결과가 본문, 예전 결과는 부록 A와 `tables_v1.md` |
| 6 | `06_future_works/` | `future_works.md` | 한계와 다음 단계 |

규칙
1. 순서대로 진행한다. 앞 단계 문서가 확정되기 전에 다음 단계 실험을 돌리지 않는다.
2. 판정 기준(무엇이면 "개선"인가)은 결과를 보기 전에 `03_plan/plan.md` 에 적는다.
3. 수치는 원천 파일(`workspace/runs/...json`, TensorBoard 로그) 경로와 함께 적는다.
4. 보상에 쓴 위험 모델과 보고에 쓰는 위험 모델은 다른 시드로 둔다(보상 해킹 방지).
5. 학습, dev, test는 서로 다른 경기로 나눈다. test는 설계를 정하는 데 쓰지 않고 마지막에 한 번 채점한다(2026-12-08 점검 뒤 추가).

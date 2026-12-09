"""Deck content for the RL-REWIND term project (revision 4, 2026-12-09): ordered by the course steps
(① environment, ② algorithms, ③ training and result analysis).
Final protocol: runs of jobs_final.txt (three training seeds per algorithm), dev = cache/dev_clean.npz (no match shared
with training), test = cache/test2.npz (500 fights never used during development).
Proper nouns stay in English. Numbers are the verified values in docs/05_report/tables.md and
runs/eval/course_results.json (source: workspace/runs/eval/test_main/*.json, *.npz).
Hub limits: <= 9 bullets per text slide, <= 8 table rows, <= 6 columns. Body lines end in nominal forms (개조식).
"""

TITLE = "강화학습으로 팀 교전 포지셔닝 추천하기: 리그 오브 레전드를 사례 분석으로"
SUBTITLE = ""  # no cover subtitle
# Cover only: a line break after ":" (deck.css .cover-title keeps typed line breaks, white-space: pre-line).
COVER_TITLE = TITLE.replace(": ", ":\n", 1)
DESCRIPTION = ("강화학습 텀프로젝트. League of Legends 교전에서 REWIND가 만든 동선 후보를 출발점으로, 아군 5명의 위치를 "
               "1.28초마다 조금씩 고치는 정책을 강화학습(PPO, A2C, SAC, TD3, DDPG)으로 학습함. Gymnasium 환경을 직접 만들고, "
               "보상 합계, 에피소드 길이, 성공률로 학습 과정을 분석함.")
FIG = "/rebuttal_final/rl_rewind/figs/"


def b(text, level=1):
    return {"text": text, "level": level}


def text(title, blocks, footnote=""):
    return {"kind": "text", "title": title, "footnote": footnote,
            "blocks": [{"heading": h, "bullets": bs} for h, bs in blocks]}


def table(title, columns, rows, footnote="", rules=(), notes=()):
    """rules: body-row indexes drawn with a thick line above them (Deep Review table field `rules`).
    notes: explanation bullets under the table (Deep Review table field `notes`)."""
    out = {"kind": "table", "title": title, "columns": columns, "rows": rows, "footnote": footnote}
    if rules:
        out["rules"] = list(rules)
    if notes:
        out["notes"] = list(notes)
    return out


def best(text):
    return {"text": text, "mark": "best"}


def second(text):
    return {"text": text, "mark": "second"}


def figure(title, image, caption, footnote=""):
    return {"kind": "figure", "title": title, "image": image, "caption": caption, "footnote": footnote}


SLIDES = [
    {"kind": "cover", "title": COVER_TITLE, "subtitle": SUBTITLE,
     "tags": ["Reinforcement Learning", "Gymnasium", "Stable-Baselines3", "League of Legends", "REWIND", "Diffusion"]},

    figure("개인 연구 현황: REWIND (KDD 2027 Cycle 1)", FIG + "rewind.png",
           "리플레이 분석은 '무슨 일이 있었나'를 보여 주고, REWIND는 '어떻게 움직였어야 했나'를 동선으로 제시함",
           "REWIND: Team Trajectory Generation and Risk-Aware Recommendation for Teamfights in League of Legends (본인 연구)"),

    text("문제와 목표", [
        ("배경", [
            b("최근 0.1초 단위 교전 데이터가 Hugging Face에 추가 공개됨 → 본인 연구 REWIND에 강화학습을 추가 적용"),
        ]),
        ("REWIND의 한계", [
            b("생성한 후보 중에서 고르기만 함 → 후보에 없는 미세 조정(150 u 후퇴, 2초 늦은 진입)은 불가"),
            b("더 좋은 동선을 찾으려면 후보 수 K를 늘려야 함 → 비용도 K에 비례 (후보당 약 70 ms)"),
        ]),
        ("목표", [
            b("REWIND 후보 1개를 base로 두고, 아군 5명의 위치를 1.28초마다 고치는 residual policy를 RL로 학습"),
            b("진행 순서: ① 환경 구성 → ② 알고리즘 적용 → ③ 성능·결과 분석"),
        ]),
    ]),

    figure("① 환경 구성: MDP와 Gymnasium 환경", FIG + "mdp.png", "",
           "직접 만든 Custom Environment: TeamfightRefineEnv(gymnasium.Env, check_env 통과) + GPU 병렬 VecEnv(환경 256개). "
           "U = 상대 기대 사망 수 − 아군 기대 사망 수 (TFGN 예측). 학습 교전 10,400개, dev 200개, test 500개 "
           "(277,767경기 데이터, 세 묶음은 서로 다른 경기)"),

    text("① 환경 구성: Reward 설계", [
        ("Reward 지급 = 매 step의 U 증가분 (potential-based shaping)", [
            b("이유: 끝에서 한 번만 주면 어느 행동이 좋았는지 알기 어려움 (나눠 줘도 합계는 같음)"),
            b("확인: 끝에서 한 번만 지급 → 최종 이득은 같고, dev 이득 0.25 도달이 100k → 175k step으로 늦어짐"),
        ]),
        ("Reward 크기 = ×10", [
            b("이유: step당 변화가 기대 사망 0.005명 수준 → SAC·TD3의 탐색 noise에 묻힘"),
            b("확인: ×1로 되돌림 → 최종 이득은 같고, SAC의 dev 이득 0.25 도달이 125k → 250k step으로 늦어짐"),
        ]),
        ("이동 벌점 λ_trust = 0.02 (base에서 600 u 벗어날 때 step당)", [
            b("이유: REWIND 후보에서 멀어지면 TFGN이 본 적 없는 동선이 됨 → 예측 신뢰 하락"),
            b("확인: 벌점 제거 → 이득과 평균 이동(213 u) 모두 변화 없음 → 이 크기에서는 효과 미확인"),
        ]),
    ], "확인 = 500k step 학습에서 해당 설정만 바꿈 (shaping·이동 벌점은 PPO, reward 크기는 SAC). "
       "최종 이득 = test 교전 500개의 Utility 이득, 차이는 모두 95 % 구간이 0을 포함"),

    text("② 알고리즘 적용: 알고리즘과 실험 설계", [
        ("알고리즘 5종 (Stable-Baselines3)", [
            b("On-policy: PPO, A2C → 지금 정책으로 모은 경험만 사용"),
            b("Off-policy: SAC, TD3, DDPG → 지난 경험을 replay buffer에 모아 다시 사용"),
            b("행동이 연속값(아군 5명의 x·y 이동량 10개)이라 연속 행동용 알고리즘만 선택 (DQN 제외)"),
        ]),
        ("비교 조건", [
            b("공통: 환경 256개, 500k step, 같은 관측과 reward, 학습 시드 3개(0·1·2)"),
            b("gradient update 횟수는 기본 설정대로 다름 (PPO 2,480 / A2C 245 / 나머지 약 30,600)"),
            b("PPO 하이퍼파라미터: 학습률 1e-4·3e-4·1e-3, 할인율 γ 0.9·0.99, 네트워크 64×64·256×256"),
        ]),
        ("데이터 분리와 지표", [
            b("dev 200개(학습과 다른 경기)로 checkpoint 선택, test 500개(개발 중 쓰지 않은 교전)로 최종 채점"),
            b("학습 중: 에피소드 보상 합계, 에피소드 길이, 성공률 (TensorBoard 기록)"),
            b("최종: test 교전을 reward에 쓰지 않은 TFGN seed 2로 채점"),
        ]),
    ], "성공률 = 고친 동선의 Utility가 고치기 전 후보(base)보다 오른 교전 비율"),

    text("② 알고리즘 적용: 학습 설정 값과 이유", [
        ("할인율 γ = 0.99", [
            b("이유: 교전이 평균 5.7 step으로 짧아 할인 영향이 작음 (0.99⁸ ≈ 0.92)"),
            b("확인: γ 0.9로 바꿔도 test 이득 같음 (+0.257 vs +0.258)"),
        ]),
        ("Reward용 TFGN = seed 42·1 평균, 평가는 seed 2", [
            b("이유: 정책이 reward 모델의 빈틈만 파고드는지 보려고 채점 모델 분리"),
            b("확인: seed 2로 채점해도 이득의 90 % 유지 (학습 없는 방법도 85–91 %로 비슷한 수준)"),
        ]),
        ("학습률 3e-4 (A2C 7e-4), 네트워크 [256, 256], 환경 256개", [
            b("이유: 흔히 쓰는 기본값에서 출발 → 알고리즘마다 따로 튜닝하지 않음"),
            b("확인: PPO 학습률·네트워크 크기를 바꿔도 test 이득 차이 0.013 이내"),
        ]),
    ], "90 % = PPO의 seed 2 이득 0.258 / reward 모델 이득 0.287. 지시 가중 λ_inst는 Future work 참고"),

    figure("③ 결과 분석: 학습 곡선 (알고리즘 5종)", FIG + "course_algos.png",
           "보상 합계와 성공률은 다섯 알고리즘 모두 오른 뒤 수렴. 같은 step 수에서는 TD3·DDPG가 가장 빨리 오르고 A2C가 가장 느림 (gradient update 횟수가 다름). 에피소드 길이는 5.7 step으로 일정",
           "500k step, 선 = 학습 시드 3개 평균, 띠 = 시드 최소–최대. (a)·(b)·(c) = 학습 중 교전(최근 2,000개 평균), "
           "성공률 = 고친 동선의 Utility가 base보다 오른 교전 비율 (reward 모델 기준). (d) = 학습과 다른 경기의 dev 교전 200개"),

    table("③ 결과 분석: 알고리즘 비교 (test 교전 500개)",
          ["알고리즘", "종류", "Utility 이득 (평균 ± 표준편차)", "성공률", "최종 보상 합계", "gradient update 횟수"], [
        ["PPO", "On-policy", second("+0.258 ± 0.002"), second("89.1 %"), second("2.59"), "2,480"],
        ["A2C", "On-policy", "+0.249 ± 0.002", "88.6 %", "2.20", "245"],
        ["SAC", "Off-policy", best("+0.265 ± 0.004"), best("89.6 %"), best("2.87"), "30,640"],
        ["TD3", "Off-policy", "+0.249 ± 0.006", "87.1 %", "2.58", "30,640"],
        ["DDPG", "Off-policy", "+0.241 ± 0.011", "86.2 %", "2.50", "30,640"],
        ["REWIND best-of-8 (학습 없음)", "–", "+0.247", "77.2 %", "–", "–"],
    ],
          "reward에 쓰지 않은 TFGN seed 2로 채점. Utility 이득 = base 후보 대비, 학습 시드 3개의 평균 ± 표준편차. 성공률 = base보다 Utility가 오른 test 교전 비율. "
          "최종 보상 합계 = 학습 마지막 구간 평균 (×10 눈금). 굵게 = RL 중 최고, 밑줄 = 두 번째", rules=[5], notes=[
        "다섯 알고리즘의 test 이득은 +0.241 ~ +0.265로 비슷함, 시드 간 표준편차는 0.002–0.011",
        "SAC·PPO가 높고 DDPG가 가장 낮음. 차이는 최대 0.025라 시드 3개로 순위를 확정하기는 어려움",
        "학습 중 보상 합계와 test 이득 모두 SAC 최고. A2C는 보상 합계가 가장 낮지만 test 이득은 TD3와 같음",
        "best-of-8의 성공률이 낮은 이유: base 후보를 그대로 고른 교전 12 %가 동률 (동률 포함 시 89.2 %) → 성공률로는 우열을 말할 수 없음",
    ]),

    figure("③ 결과 분석: 하이퍼파라미터 (PPO)", FIG + "course_hparams.png",
           "학습률 1e-4와 64×64 네트워크는 초반에 느리게 배우지만, 500k step에서는 다섯 설정 모두 비슷한 수준에 도달",
           "test Utility 이득 (base 대비): 기본 +0.258, lr 1e-4 +0.259, lr 1e-3 +0.262, γ 0.9 +0.257, 64×64 +0.245. "
           "기본과의 차이는 −0.013 ~ +0.004 (95 % 구간이 0을 포함하거나 경계). 시드만 바꾼 실행의 차이는 ±0.002"),

    figure("③ 결과 분석: 관측 설계 비교 (action gradient)", FIG + "course_obs.png",
           "action gradient를 관측에서 빼면(a) 다섯 알고리즘 모두 ΔU 0.07–0.11에 머물고, 넣으면(b) 모두 0.26–0.29로 상승",
           "관측의 action gradient만 다르고 reward, 데이터, step 수는 같음. dev 교전 200개에서 deterministic policy로 측정한 ΔU. "
           "점선 = 학습 없는 방법의 dev 값. action gradient = 'Utility가 오르는 방향'을 TFGN 미분으로 계산해 관측에 넣은 값. "
           "test 이득: 없음 +0.06–0.10, 있음 +0.23–0.27"),

    table("③ 결과 분석: Ablation (설계 요소)", ["뺀 것", "Utility 이득 변화", "다른 효과"], [
        ["action gradient 관측", "▼70 %", ""],
        ["shaping (끝에서 한 번만 reward)", "▲3 % (유의하지 않음)", "초반 학습이 느려짐"],
        ["reward ×10", "▲2 % (유의하지 않음)", "SAC의 초반 학습이 느려짐"],
        ["학습 데이터 (2,400개로 축소)", "≈ 0 %", ""],
        ["trust-region penalty", "≈ 0 %", "평균 이동 213 u로 같음"],
        ["물리 보정", "▲6 %", "벽 침범 2.8 % → 5.6 %"],
        ["opponent randomization", "▲4 % (유의하지 않음)", ""],
    ], "모든 요소를 넣은 PPO(500k step, 시드 0, 이득 +0.258) 대비 test 이득 변화율. ▲ 상승, ▼ 하락, ≈ 0 % = 1 % 미만. "
       "같은 설정에서 시드만 바꾼 실행의 차이는 ±1 %", notes=[
        "이득에 뚜렷하게 기여한 것은 action gradient 관측 하나 (다섯 알고리즘 모두 같은 결과)",
        "shaping과 reward ×10은 최종 이득이 아니라 학습 속도에 기여",
        "물리 보정은 이득을 조금 낮추는 대신 벽 침범을 절반으로 줄임 → 동선의 현실성을 지킴",
    ]),

    table("③ 결과 분석: REWIND와 비교",
          ["방법", "생성 후보 수", "Utility 이득 (base 대비)", "REWIND best-of-8 대비", "상대 재생성 시 성공률"], [
        ["REWIND best-of-8", "8", "+0.247", "기준", "58.2 %"],
        ["REWIND best-of-32", "32", "+0.368", "▲49 %", "61.5 %"],
        ["Gradient rule (학습 없음)", "1", "+0.256", "▲4 %", "64.4 %"],
        ["CEM (교전마다 탐색 256회)", "1", "+0.353", "▲43 %", "66.2 %"],
        ["RL (PPO)", "1", "+0.258", "▲5 %", "64.1 %"],
        ["Gradient rule + 후보 8개", "8", best("+0.482"), best("▲96 %"), second("68.0 %")],
        ["REWIND best-of-8 + RL", "8", second("+0.478"), second("▲94 %"), best("68.9 %")],
    ], "Utility = 상대 기대 사망 − 아군 기대 사망 (TFGN seed 2 예측, 단위 명). 굵게 = 최고, 밑줄 = 두 번째. "
       "성공률 = 상대 동선을 8번 다시 생성했을 때 Utility ≥ 0인 비율 (test 앞 300개). "
       "CEM은 교전당 192 ms, RL은 13 ms", rules=[5], notes=[
        "RL 미세 조정이 필요한 이유: best-of-8에서 후보를 32개로 늘리면 +0.121, 같은 후보 8개를 RL로 고치면 +0.232 [+0.207, +0.257]",
        "선택과 미세 조정은 서로 다른 부분을 개선 → 두 이득(+0.247, +0.258)이 거의 그대로 더해짐 (합의 95 %)",
        "REWIND best-of-8 + RL은 best-of-32보다 약 30 % 큼 (+0.111 [+0.087, +0.135]), 상대를 다시 생성해도 +0.093 [+0.064, +0.123]",
        "RL과 Gradient rule은 차이 없음 (후보 1개 +0.002 [−0.010, +0.014], 후보 8개 −0.004 [−0.016, +0.009])",
    ]),

    figure("③ 결과 분석: 동선 예시 (base, REWIND, RL)", FIG + "traj_examples.png",
           "RL로 미세 조정하는 이유: REWIND는 후보 안에서만 고름 → RL이 후보에 없는 위치로 동선을 옮김 → 세 교전 모두 오른쪽 끝이 최고",
           "같은 교전의 아군 5명(파랑) 동선. 왼쪽부터 base 후보, REWIND가 8개 중 고른 동선, base를 RL로 고친 동선, 후보 8개를 RL로 고친 뒤 고른 동선. "
           "행 = test 교전 중 RL 이득 최대·중앙값·하위 5 %. U = 상대 기대 사망 − 아군 기대 사망. RL이 base보다 낮아진 교전은 10 %. "
           "배경: ifplay.gg/alpha 3D 지형 (시각화 전용)"),

    figure("동선 비교 1: RL 이득이 가장 큰 교전", FIG + "traj_anim_1.gif",
           "U: base −0.05 → REWIND best-of-8 +1.05, RL +1.40, REWIND 후보 8개 + RL +1.40. base 후보 하나를 RL로 고친 동선이 8개 중 가장 좋은 후보보다 높음 → 후보에 없던 동선을 RL이 만듦", "실제 시간 기준 재생, 끝 = 첫 사망 시점"),
    figure("동선 비교 2: RL 이득이 중앙값인 교전", FIG + "traj_anim_2.gif",
           "U: base +0.04 → REWIND best-of-8 +0.39, RL +0.24, REWIND 후보 8개 + RL +0.48. RL만 쓰면 best-of-8보다 낮지만, 후보 8개를 RL로 고친 뒤 고르면 가장 높음 → 선택과 미세 조정을 함께 써야 함", "실제 시간 기준 재생, 끝 = 첫 사망 시점"),
    figure("동선 비교 3: RL 이득이 하위 5 %인 교전", FIG + "traj_anim_3.gif",
           "U: base +0.03 → REWIND best-of-8 +0.43, RL −0.02 (base보다 낮음), REWIND 후보 8개 + RL +0.99. RL이 실패한 교전도 REWIND 선택이 받쳐 주고, 고른 동선을 RL이 다시 끌어올림 (+0.43 → +0.99)", "실제 시간 기준 재생, 끝 = 첫 사망 시점"),

    text("정리", [
        ("결과", [
            b("알고리즘 5종 모두 학습 성공 (보상 합계·성공률 수렴), test 이득 +0.241 ~ +0.265 (시드 3개 평균)"),
            b("알고리즘 간 차이는 최대 0.025로 작음: SAC·PPO가 높고 DDPG가 가장 낮음"),
            b("하이퍼파라미터(학습률·γ·네트워크 크기)를 바꿔도 test 이득 차이 0.013 이내 → 설정에 강건"),
            b("효과의 핵심: action gradient 관측 (제거 시 이득 70 % 소실, 다섯 알고리즘 공통)"),
            b("RL 미세 조정이 필요한 이유: 후보를 4배로 늘리면 +0.121, 같은 후보를 RL로 고치면 +0.232"),
            b("REWIND 후보 8개 + RL → 후보 32개 중 선택보다 Utility 이득 약 30 % 증가 (후보 수 1/4)"),
        ]),
        ("한계", [
            b("학습 없는 Gradient rule과 RL의 이득이 같음 → RL만의 이점은 아직 확인되지 않음"),
            b("점수 = TFGN 예측값 (실제 경기 아님) → XGBoost로 평가하면 이득이 46 %로 감소"),
            b("상대 = 기록된 동선만 재생, 위치를 바꿔도 체력 변화 미반영"),
        ]),
    ]),

    text("Future work: LLM 코치 지시 연동", [
        ("방법 (예비 구현)", [
            b("코치 지시 문장 → LLM이 비용 함수 코드로 변환 → 지시 위반이 늘어난 만큼 reward에서 차감"),
            b("지시 4종: rally(뭉치기), range(상대 사거리 밖 유지), front(탱커가 앞), adc_back(원딜이 뒤)"),
        ]),
        ("예비 결과 (test 교전 500개, 준수 여부는 사람이 만든 규칙으로 판정)", [
            b("rally·range 지시 → 준수율 +11.6 %p·+9.4 %p, 이득은 rally 그대로·range 13 % 감소"),
            b("단, rally는 base 후보가 이미 60.3 % → RL이 48.1 %로 낮춘 것을 지시가 59.7 %로 되돌린 것"),
            b("front 지시 → 준수율 변화 없음 (−0.1 %p), adc_back 지시 → +2.2 %p"),
            b("지시 없이 학습한 정책 → 평가 때 지시를 줘도 준수율 변화 없음 (−0.7 ~ +0.4 %p)"),
            b("지시 가중 λ를 0.5에서 2로 높임 → 준수율은 더 오르지만 Utility 손실도 커짐 (trade-off)"),
        ]),
        ("다음 단계", [
            b("LLM이 만든 비용 함수가 실제 지시 의도와 맞는지 검증하는 절차 마련"),
            b("새 지시 문장이 들어올 때마다 LLM 변환·검증을 자동으로 처리"),
        ]),
    ], "준수율 = 지시를 따른 교전의 비율 (LLM 함수가 아니라 사람이 만든 규칙으로 판정), 변화는 같은 정책에 지시를 주지 않았을 때 대비. "
       "Utility 감소율 = 줄어든 양(range 0.034) ÷ RL 이득(+0.258). 모두 PPO 500k step. "
       "λ = 2: rally +22.1 %p·range +17.9 %p, Utility −0.046·−0.116"),

    {"kind": "closing", "title": "감사합니다", "contact": ["분산지능및시스템 연구실", "석박사통합과정 김성윤"]},
]

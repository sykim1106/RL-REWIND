"""Deck content for the RL-REWIND term project (revision 3, 2026-12-06): ordered by the course steps
(① environment, ② algorithms, ③ training and result analysis) with the c_* runs (jobs_course.txt, fig_course.py,
runs/eval/course_results.json). Optional local extras are appended from deck_extra.py when that file exists.
Proper nouns stay in English. Numbers are the verified values in docs/05_report/report.md and tables.md
(source: workspace/runs/eval/test_main/*.json, *.npz).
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
           "U = 상대 기대 사망 수 − 아군 기대 사망 수 (TFGN 예측). 학습 교전 10,400개, 평가용 test 교전 500개 (277,767경기 데이터)"),

    text("① 환경 구성: Reward 설계", [
        ("Reward 지급 = 매 step의 U 증가분 (potential-based shaping)", [
            b("이유: 끝에서 한 번만 주면 어느 행동이 좋았는지 알기 어려움 (나눠 줘도 합계는 같음)"),
            b("확인: 끝에서 한 번만 지급 → 이득 ▼6 %"),
        ]),
        ("Reward 크기 = ×10", [
            b("이유: step당 변화가 기대 사망 0.005명 수준 → SAC·TD3의 탐색 noise에 묻힘"),
            b("확인: ×1로 되돌림 → 이득 ▼4 % (유의하지 않음)"),
        ]),
        ("이동 벌점 λ_trust = 0.02 (base에서 600 u 벗어날 때 step당)", [
            b("이유: REWIND 후보에서 멀어지면 TFGN이 본 적 없는 동선이 됨 → 예측 신뢰 하락"),
            b("확인: 벌점 제거 → 평균 이동 185 u에서 202 u로 증가, 이득 변화 ≈ 0 %"),
        ]),
    ], "확인 = PPO 300k step에서 해당 설정만 바꿨을 때 모든 요소를 넣은 모델 대비 Utility 이득 변화율. ≈ 0 % = 1 % 미만"),

    text("② 알고리즘 적용: 알고리즘과 실험 설계", [
        ("알고리즘 5종 (Stable-Baselines3)", [
            b("On-policy: PPO, A2C → 지금 정책으로 모은 경험만 사용"),
            b("Off-policy: SAC, TD3, DDPG → 지난 경험을 replay buffer에 모아 다시 사용"),
            b("행동이 연속값(아군 5명의 x·y 이동량 10개)이라 연속 행동용 알고리즘만 선택 (DQN 제외)"),
        ]),
        ("같은 조건에서 비교", [
            b("500k step, 환경 256개, seed 0, 같은 관측과 reward"),
            b("PPO 하이퍼파라미터: 학습률 1e-4·3e-4·1e-3, 할인율 γ 0.9·0.99, 네트워크 64×64·256×256"),
        ]),
        ("지표", [
            b("학습 중: 에피소드 보상 합계, 에피소드 길이, 성공률 (TensorBoard 기록)"),
            b("최종: test 교전 500개를 reward에 쓰지 않은 TFGN seed 2로 채점"),
        ]),
    ], "성공률 = 고친 동선의 Utility가 고치기 전 후보(base)보다 오른 교전 비율"),

    text("② 알고리즘 적용: 학습 설정 값과 이유", [
        ("할인율 γ = 0.99", [
            b("이유: 교전이 평균 5.7 step으로 짧아 할인 영향이 작음 (0.99⁸ ≈ 0.92)"),
            b("확인: γ 0.9로 바꿔도 test 이득 같음 (+0.283 vs +0.284)"),
        ]),
        ("Reward용 TFGN = seed 42·1 평균, 평가는 seed 2", [
            b("이유: 정책이 reward 모델의 빈틈만 파고드는지 보려고 채점 모델 분리"),
            b("확인: seed 2로 채점해도 이득의 92 % 유지"),
        ]),
        ("학습률 3e-4 (A2C 7e-4), 네트워크 [256, 256], 환경 256개", [
            b("이유: 흔히 쓰는 기본값 사용 → 다섯 알고리즘을 같은 조건에서 비교"),
            b("확인: PPO 학습률·네트워크 크기를 바꿔도 test 이득 차이 0.015 이내"),
        ]),
    ], "92 % = 주 모델(v4 PPO)의 seed 2 이득 0.278 / reward 이득 0.303. 지시 가중 λ_inst는 Future work 참고"),

    figure("③ 결과 분석: 학습 곡선 (알고리즘 5종)", FIG + "course_algos.png",
           "보상 합계와 성공률은 다섯 알고리즘 모두 오른 뒤 수렴. TD3·DDPG가 가장 빨리 오르고(약 0.1M step), SAC가 최종 보상 합계 최고, A2C가 가장 느림. 에피소드 길이는 5.7 step으로 일정",
           "500k step, seed 0, 같은 관측과 reward. (a)·(b)·(c) = 학습 중 교전(최근 2,000개 평균), "
           "성공률 = 고친 동선의 Utility가 base보다 오른 교전 비율 (reward 모델 기준). (d) = 학습에 쓰지 않은 dev 교전 200개"),

    table("③ 결과 분석: 알고리즘 비교 (test 교전 500개)",
          ["알고리즘", "종류", "Utility 이득 (base 대비)", "성공률", "최종 보상 합계", "학습 시간"], [
        ["PPO", "On-policy", best("+0.284"), "86.2 %", "2.60", "15분"],
        ["A2C", "On-policy", "+0.247", "84.4 %", "2.21", "26분"],
        ["SAC", "Off-policy", second("+0.273"), second("86.4 %"), best("2.88"), "20분"],
        ["TD3", "Off-policy", "+0.266", "84.6 %", second("2.61"), "17분"],
        ["DDPG", "Off-policy", "+0.257", best("86.6 %"), "2.56", "51분"],
        ["REWIND best-of-8 (학습 없음)", "–", "+0.234", "76.4 %", "–", "–"],
    ],
          "reward에 쓰지 않은 TFGN seed 2로 채점. 성공률 = base 후보보다 Utility가 오른 test 교전 비율. "
          "최종 보상 합계 = 학습 마지막 구간 평균 (×10 눈금). 굵게 = 최고, 밑줄 = 두 번째. "
          "DDPG는 다른 사용자와 같이 쓰는 GPU에서 학습해 시간이 길게 측정됨", rules=[5], notes=[
        "test Utility 이득은 PPO 최고 / PPO와의 차이: A2C −0.037 [−0.053, −0.021], SAC −0.010 [−0.024, +0.003], TD3 −0.018 [−0.034, −0.002], DDPG −0.027 [−0.045, −0.009]",
        "SAC는 PPO와 차이가 유의하지 않음, A2C, TD3, DDPG는 PPO보다 유의하게 낮음",
        "학습 중 보상 합계는 SAC 최고, test 이득은 PPO 최고 → reward 모델(seed 42·1) 점수와 채점 모델(seed 2) 점수가 다를 수 있음",
        "test 성공률 84.4–86.6 %로 모든 알고리즘이 REWIND best-of-8(76.4 %)보다 높음",
    ]),

    figure("③ 결과 분석: 하이퍼파라미터 (PPO)", FIG + "course_hparams.png",
           "학습률 1e-4와 64×64 네트워크는 초반에 느리게 배우지만, 500k step에서는 다섯 설정 모두 비슷한 수준에 도달",
           "test Utility 이득 (base 대비): 기본 +0.284, lr 1e-4 +0.284, lr 1e-3 +0.270, γ 0.9 +0.283, 64×64 +0.274. "
           "기본과의 차이는 −0.014 ~ +0.001 (95 % 구간이 0을 포함하거나 경계). 교전이 평균 5.7 step으로 짧아 γ의 영향이 작음"),

    figure("③ 결과 분석: 관측 설계 비교 (action gradient)", FIG + "learning_curves.png",
           "action gradient를 관측에 넣기 전(a)에는 다섯 알고리즘 모두 ΔU ≈ 0이고, 넣은 뒤(b)에는 모두 0.26–0.31로 상승",
           "dev 교전 200개에서 deterministic policy로 측정한 ΔU (TensorBoard에 함께 기록). "
           "action gradient = 'Utility가 오르는 방향'을 TFGN 미분으로 계산해 관측에 넣은 값"),

    table("③ 결과 분석: Ablation (설계 요소)", ["뺀 것", "Utility 이득 변화", "다른 효과"], [
        ["action gradient 관측", "▼77 %", ""],
        ["shaping (끝에서 한 번만 reward)", "▼6 %", ""],
        ["reward ×10", "▼4 %", "유의하지 않음"],
        ["학습 데이터 (2,400개로 축소)", "▼2 %", "유의하지 않음"],
        ["trust-region penalty", "≈ 0 %", "평균 이동 185 u → 202 u"],
        ["물리 보정", "▲2 %", "벽 침범 3.2 % → 6.2 %"],
        ["opponent randomization", "≈ 0 %", ""],
    ], "모든 요소를 넣은 v2(PPO 300k step, 이득 +0.250) 대비 변화율. ▲ 상승, ▼ 하락, ≈ 0 % = 1 % 미만", notes=[
        "이득의 대부분은 action gradient 관측에서 나옴",
        "shaping은 이득에 기여, 이동 벌점과 물리 보정은 이득 대신 동선의 현실성(이동 거리, 벽 침범)을 지킴",
    ]),

    table("③ 결과 분석: REWIND와 비교",
          ["방법", "생성 후보 수", "Utility 이득 (base 대비)", "REWIND best-of-8 대비", "상대 재생성 시 성공률"], [
        ["REWIND best-of-8", "8", "+0.234", "기준", "59.0 %"],
        ["REWIND best-of-32", "32", second("+0.364"), second("▲56 %"), second("63.9 %")],
        ["Gradient rule (학습 없음)", "1", "+0.263", "▲12 %", "61.5 %"],
        ["RL (v4 PPO)", "1", "+0.278", "▲19 %", "60.9 %"],
        ["REWIND best-of-8 + RL", "8", best("+0.503"), best("▲115 %"), best("67.5 %")],
    ], "Utility = 상대 기대 사망 − 아군 기대 사망 (TFGN 예측, 단위 명). 굵게 = 최고, 밑줄 = 두 번째. "
       "REWIND best-of-8 + RL은 best-of-32보다 Utility 이득이 약 38 % 크고 (+0.139 [+0.116, +0.163]), 상대 동선을 다시 생성해도 약 41 % 큼. "
       "성공률 = 상대 동선을 다시 생성했을 때 Utility ≥ 0인 비율. reward에 쓰지 않은 TFGN seed 2로 채점", rules=[4]),

    figure("③ 결과 분석: 동선 예시 (base, REWIND, RL)", FIG + "traj_examples.png",
           "",
           "각 행 = test 교전 500개 중 RL 이득이 최대·중앙값·하위인 교전. 왼쪽 위 U = 상대 기대 사망 − 아군 기대 사망. "
           "배경: ifplay.gg/alpha의 Summoner's Rift 3D 지형을 위에서 렌더링 (시각화 전용)"),

    figure("동선 비교 1: RL 이득이 가장 큰 교전", FIG + "traj_anim_1.gif",
           "U: base +0.04 → REWIND best-of-8 +0.28, RL +1.53, REWIND 후보 8개 + RL +1.49", "실제 시간 기준 재생, 끝 = 첫 사망 시점"),
    figure("동선 비교 2: RL 이득이 중앙값인 교전", FIG + "traj_anim_2.gif",
           "U: base −0.41 → REWIND best-of-8 +0.12, RL −0.18, REWIND 후보 8개 + RL +0.47", "실제 시간 기준 재생, 끝 = 첫 사망 시점"),
    figure("동선 비교 3: RL 이득이 작은 교전", FIG + "traj_anim_3.gif",
           "U: base +1.24 → REWIND best-of-8 +1.78, RL +1.04 (base보다 낮음), REWIND 후보 8개 + RL +2.05", "실제 시간 기준 재생, 끝 = 첫 사망 시점"),

    text("정리", [
        ("결과", [
            b("알고리즘 5종 모두 학습 성공 (보상 합계·성공률 수렴), test 성공률 84.4–86.6 % (best-of-8 76.4 %)"),
            b("test Utility 이득은 PPO 최고(+0.284), SAC와 차이 없음, A2C·TD3·DDPG는 유의하게 낮음"),
            b("TD3·DDPG는 가장 빨리 배우지만 최종 이득은 낮음 → 빠른 학습이 곧 좋은 결과는 아님"),
            b("하이퍼파라미터(학습률·γ·네트워크 크기)를 바꿔도 test 이득 차이 0.015 이내 → 설정에 강건"),
            b("REWIND 후보 8개 + RL → 후보 32개 중 선택보다 Utility 이득 약 38 % 증가 (후보 수 1/4)"),
            b("효과의 핵심: action gradient 관측 (제거 시 이득 77 % 소실)"),
        ]),
        ("한계", [
            b("점수 = TFGN 예측값 (실제 경기 아님) → XGBoost로 평가하면 이득이 37 %로 감소"),
            b("에피소드 길이는 데이터가 정함 → 길이로는 학습 진행을 볼 수 없음"),
            b("상대 = 기록된 동선만 재생, 위치를 바꿔도 체력 변화 미반영"),
        ]),
    ]),

    text("Future work: LLM 코치 지시 연동", [
        ("방법 (예비 구현)", [
            b("코치 지시 문장 → LLM이 비용 함수 코드로 변환 → 지시 위반이 늘어난 만큼 reward에서 차감"),
            b("지시 4종: rally(뭉치기), range(상대 사거리 밖 유지), front(탱커가 앞), adc_back(원딜이 뒤)"),
        ]),
        ("예비 결과 (test 교전 500개, 준수 여부는 사람이 만든 규칙으로 판정)", [
            b("rally·range 지시 → 준수율 각각 +11.7 %p·+9.4 %p 상승, 대신 Utility 이득은 약 6 %·14 % 감소"),
            b("front 지시 → LLM 비용 함수 값은 줄었지만, 실제 준수율은 오히려 1.9 %p 하락"),
            b("지시 없이 학습한 정책 → 평가 때 지시를 줘도 준수율 변화 미미 (+0.1 ~ +1.1 %p)"),
            b("지시 가중 λ를 0.5에서 2로 높임 → 준수율은 더 오르지만 Utility 손실도 커짐 (trade-off)"),
        ]),
        ("다음 단계", [
            b("LLM이 만든 비용 함수가 실제 지시 의도와 맞는지 검증하는 절차 마련"),
            b("새 지시 문장이 들어올 때마다 LLM 변환·검증을 자동으로 처리"),
        ]),
    ], "준수율 = 지시를 따른 교전의 비율 (LLM 함수가 아니라 사람이 만든 규칙으로 판정). "
       "Utility 감소율 = 같은 정책에 지시를 주지 않았을 때보다 줄어든 양(0.016·0.039) ÷ RL 이득(+0.278). "
       "rally·range·front 결과는 v4 PPO, '지시 없이 학습'과 λ 비교는 PPO 300k step ablation"),

    {"kind": "closing", "title": "감사합니다", "contact": ["분산지능및시스템 연구실", "석박사통합과정 김성윤"]},
]



try:  # optional local extras (deck_extra.py)
    from deck_extra import EXTRA_SLIDES, EXTRA_DESCRIPTION
    SLIDES = SLIDES + EXTRA_SLIDES
    DESCRIPTION = DESCRIPTION + EXTRA_DESCRIPTION
except ImportError:
    pass

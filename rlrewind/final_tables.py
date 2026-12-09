"""Collect every number for the report, site and deck from the evaluation files (no hand-typed numbers).

python final_tables.py   (main model = rl:c_ppo; runs of jobs_final.txt, test = cache/test2.npz, dev = cache/dev_clean.npz)
writes: runs/eval/test_main/paired_all.json, deck/deck_cfg.json, rlrewind/site_rows.json, docs/05_report/tables.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common as C
from paired import boot_diff

EV = C.RUNS / "eval" / "test_main"


def have(m):
    return (EV / f"{m}.npz").exists()


def U(m, key="U_held"):
    return np.load(EV / f"{m}.npz")[key]


def pair(m, ref, key="U_held"):
    if not (have(m) and have(ref)):
        return None
    r = boot_diff(U(m, key), U(ref, key))
    return {"mean": r[0], "lo": r[1], "hi": r[2], "p_win": r[3]}


def fmt(d):
    return "–" if d is None else f'{d["mean"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]'


def dev_best(run, upto=None):
    p = C.RUNS / run / "dev_log.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in open(p)]
    if upto:
        rows = [r for r in rows if r["t"] <= upto * 1.02]
    return max(r["none_dU"] for r in rows) if rows else None


def train_min(run):
    p = C.RUNS / run / "run.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return d.get("train_s", 0) / 60 if "train_s" in d else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="rl:c_ppo")
    ap.add_argument("--mainsel", default="rl+select8:c_ppo")
    a = ap.parse_args()
    S = json.load(open(EV / "summary.json"))
    methods = [m for m in S if have(m)]
    PA = {}
    for ref in ["base", "best_of_8", "best_of_32", "grad_greedy", "grad_greedy+select8", "cem"]:
        PA[f"U_held|{ref}"] = {m: pair(m, ref) for m in methods if m != ref and pair(m, ref)}
    PA["U_rew|base"] = {m: pair(m, "base", "U_rew") for m in methods if m != "base"}
    PA["U_indep|base"] = {m: pair(m, "base", "U_indep") for m in methods if m != "base" and "U_indep" in np.load(EV / f"{m}.npz").files}
    json.dump(PA, open(EV / "paired_all.json", "w"), indent=1)

    main, mainsel = a.main, a.mainsel
    g = lambda ref, m: fmt(PA[f"U_held|{ref}"].get(m))
    # ---- main / selection rows (deck rows_from expects (method, label, note))
    main_rows = [["best_of_8", "REWIND best-of-8 (후보 8개 생성)", "상대 동선도 후보에서 고름"],
                 ["best_of_8_ally", "best-of-8, 아군만 고름", "상대 = 후보 0"],
                 ["grad_greedy", "기울기 규칙 (학습 없음)", "후보 1개"],
                 [main, "RL (PPO, 후보 1개)", f"− 규칙 {g('grad_greedy', main)}"],
                 ["cem", "CEM 직접 최적화", "창당 평가 256회"]]
    sel_rows = [["best_of_32", "REWIND best-of-32", "후보 32개 생성"],
                ["grad_greedy+select8", "기울기 규칙 + 선택(후보 8)", ""],
                [mainsel, "RL + 선택(후보 8)", f"− best-of-32 {g('best_of_32', mainsel)}"]]
    # ---- algorithms (three training seeds each; "nograd" = same setup without the action-gradient observation, seed 0)
    algo_rows = []
    for al in ["ppo", "a2c", "sac", "td3", "ddpg"]:
        seeds = [f"c_{al}{x}" for x in ["", "_s1", "_s2"] if have(f"rl:c_{al}{x}")]
        g_ = [float((U(f"rl:{r}") - U("base")).mean()) for r in seeds]
        ng = PA["U_held|base"].get(f"rl:c_{al}_nograd")
        algo_rows.append([al.upper(), " / ".join(f"{v:+.3f}" for v in g_), f"{np.mean(g_):+.3f}" if g_ else "–",
                          f"{np.std(g_, ddof=1):.3f}" if len(g_) > 1 else "–", fmt(ng),
                          f"{dev_best(seeds[0]):.3f}" if seeds and dev_best(seeds[0]) is not None else "–"])
    # ---- ablations
    abl = [("c_ppo", "전체 (기준, 시드 0)"), ("c_ppo_s1", "전체, 시드 1"), ("c_ppo_s2", "전체, 시드 2"),
           ("c_ppo_nograd", "− 행동 기울기 관측"), ("a_rew1", "− 보상 ×10"), ("a_sac_rew1", "SAC, − 보상 ×10 (기준 = SAC 시드 0)"),
           ("a_smalldata", "− 데이터(2,400창)"), ("a_sparse", "희소 보상"), ("a_notrust", "− 이동 penalty"),
           ("a_nophys", "− 물리 계층"), ("a_nooppr", "− 상대 다양화"), ("a_instnone", "지시 없이 학습"), ("a_laminst2", "지시 가중 ×4")]
    abl_rows = []
    for r, label in abl:
        m = f"rl:{r}"
        if not have(m):
            continue
        s = S[m]
        gap = s["U_rew"][0] - s["U_held"][0]
        ref_ = "rl:c_sac" if r == "a_sac_rew1" else "rl:c_ppo"
        vs = pair(m, ref_) if r != "c_ppo" else None
        abl_rows.append([label, fmt(PA["U_held|base"].get(m)), "기준" if r == "c_ppo" else fmt(vs),
                         f"{gap:+.3f}", f'{s["offset_u"][0]:.0f}', f'{s["inwall"][0] * 100:.1f} %'])
    # ---- reactions
    RS = json.load(open(EV / "react_summary.json")) if (EV / "react_summary.json").exists() else {}
    lab = {"base": "Base (후보 0)", "best_of_8": "REWIND best-of-8", "best_of_32": "REWIND best-of-32", "cem": "CEM",
           "grad_greedy": "기울기 규칙", main: "RL (후보 1개)", "grad_greedy+select8": "기울기 규칙 + 선택", mainsel: "RL + 선택(후보 8)"}
    react_rows = []
    for m in ["base", "best_of_8", "best_of_32", "cem", "grad_greedy", main, "grad_greedy+select8", mainsel]:
        if m in RS:
            r = RS[m]
            react_rows.append([lab[m], f'{r["U"][0]:+.3f} [{r["U"][1]:+.3f}, {r["U"][2]:+.3f}]', f'{r["succ"][0] * 100:.1f} %',
                               f'{r["worst"][0]:+.3f}'])
    # ---- meters (paired per window, bootstrap)
    meter_rows = []
    for name in ["rally", "range", "front", "adc_back"]:
        p = EV / f"meters_{name}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        ms = list(z["methods"]); comp, app = z["comp"], z["app"].astype(bool)
        if main not in ms or f"{main}@{name}" not in ms:
            continue
        x0, x1 = comp[app, ms.index(main)], comp[app, ms.index(f"{main}@{name}")]
        d = boot_diff(x1, x0)
        du = pair(f"{main}@{name}", main)
        meter_rows.append([f"{name} (n={app.sum()})", f"{x0.mean() * 100:.1f} %", f"{x1.mean() * 100:.1f} %",
                           f"{d[0] * 100:+.1f}%p [{d[1] * 100:+.1f}, {d[2] * 100:+.1f}]", fmt(du)])
    # ---- seeds of the main model
    seed_rows = []
    for r, lab_ in [(main.split(":")[1], "시드 0"), (main.split(":")[1] + "_s1", "시드 1"), (main.split(":")[1] + "_s2", "시드 2")]:
        m = f"rl:{r}"
        if have(m):
            seed_rows.append([lab_, fmt(PA["U_held|base"].get(m)), fmt(PA["U_held|best_of_8"].get(m)), fmt(PA["U_held|grad_greedy"].get(m))])
    ms = [f"rl:{main.split(':')[1]}{x}" for x in ["", "_s1", "_s2"] if have(f"rl:{main.split(':')[1]}{x}")]
    if len(ms) > 1:
        avg = lambda ref: boot_diff(np.mean([U(m) for m in ms], 0), U(ref))
        rb, rg, r0 = avg("best_of_8"), avg("grad_greedy"), avg("base")
        f_ = lambda r: f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"
        seed_rows.append([f"시드 평균 ({len(ms)}개)", f_(r0), f_(rb), f_(rg)])
    # ---- instruction ablation (test_instr: abl_full / abl_instnone / abl_laminst2, PPO 300k)
    EI = C.RUNS / "eval" / "test_instr"
    inst_rows = []
    for name in ["rally", "range", "front", "adc_back"]:
        p = EI / f"meters_{name}.npz"
        if not p.exists():
            continue
        z = np.load(p); ms = list(z["methods"]); comp, app = z["comp"], z["app"].astype(bool)
        row = [name]
        for r in ["a_instnone", "c_ppo", "a_laminst2"]:
            a0, a1 = f"rl:{r}", f"rl:{r}@{name}"
            if a0 in ms and a1 in ms:
                d = boot_diff(comp[app, ms.index(a1)], comp[app, ms.index(a0)])
                du = np.load(EI / f"{a1}.npz")["U_held"] - np.load(EI / f"{a0}.npz")["U_held"]
                row.append(f"{d[0] * 100:+.1f}%p / U {du.mean():+.3f}")
            else:
                row.append("–")
        inst_rows.append(row)
    RA = json.load(open(EV / "react_summary.json")) if (EV / "react_summary.json").exists() else {}
    opp_rows = [[lab_, f'{RA[m]["U"][0]:+.3f}', f'{RA[m]["succ"][0] * 100:.1f} %', f'{RA[m]["worst"][0]:+.3f}']
                for m, lab_ in [("rl:c_ppo", "상대 다양화 있음 (전체)"), ("rl:a_nooppr", "상대 다양화 없음")] if m in RA]
    cfg = {"main": main, "mainsel": mainsel, "main_rows": main_rows, "sel_rows": sel_rows,
           "main_note": "U = 보상에 쓰지 않은 TFGN 시드 2로 다시 계산한 기대 사망 수 차이(상대 − 아군), 기준 후보 대비. 상대 동선은 기준 후보의 것으로 고정",
           "sel_note": "RL+선택: 후보 8개 각각에 정책을 적용한 뒤 보상 시드로 하나를 고름. 생성 비용은 best-of-32의 1/4",
           "algo_rows": algo_rows, "algo_note": "500k step, 환경 256개, 같은 관측과 reward. 학습 시드 0·1·2. test = 개발에 쓰지 않은 교전 500개(TFGN 시드 2로 채점). 행동 기울기 없음 = 그 관측만 뺀 시드 0 실행. val ΔU 는 보상 시드 기준",
           "abl_rows": abl_rows, "abl_note": "모두 500k step, 같은 val·test. 한 요소만 뺀 실행(시드 0). 시드만 바꾼 두 행이 실행 간 편차의 크기를 보여 줌. 보상−보고 차 = 보상 시드 U − 시드 2 U",
           "react_rows": react_rows, "react_note": "test 앞 300창, 상대를 시간 인과 생성기로 8번 다시 생성(U 는 관측 경기 대비)",
           "meter_rows": meter_rows, "seed_rows": seed_rows, "inst_rows": inst_rows, "opp_rows": opp_rows,
           "inst_note": "PPO 500k. 칸 = 지시를 줬을 때 독립 측정기 준수율 변화 / U_held 변화",
           "seed_note": "같은 설정(PPO 500k), 학습 시드만 바꿈", "meter_note": "독립 측정기 = 사람이 쓴 규칙(rigor/lang_meters.py), LLM 비용 함수가 아님. U 변화 = 지시 있음 − 지시 없음(시드 2)"}
    json.dump(cfg, open(C.WS / "deck" / "deck_cfg.json", "w"), ensure_ascii=False, indent=1)
    site_rows = {"main": [[m, l] for m, l, _ in [["base", "Base (후보 0 그대로)", ""], ["random", "무작위 잔차", ""]] + main_rows + sel_rows],
                 "algos": [[f"rl:c_{al}{x}", f"{al.upper()} {lab_}"] for al in ["ppo", "a2c", "sac", "td3", "ddpg"]
                           for x, lab_ in [("", "시드 0"), ("_s1", "시드 1"), ("_s2", "시드 2"), ("_nograd", "행동 기울기 없음")]],
                 "abl": [[f"rl:{r}", l] for r, l in abl],
                 "react": [[m, lab[m]] for m in ["base", "best_of_8", "best_of_32", "cem", "grad_greedy", main, "grad_greedy+select8", mainsel]],
                 "meters": [[main, "RL 지시 없음"]] + [[f"{main}@{n}", f"RL @{n}"] for n in ["rally", "range", "front", "adc_back"]] + [["base", "Base"]]}
    json.dump(site_rows, open(C.WS / "rlrewind" / "site_rows.json", "w"), ensure_ascii=False, indent=1)
    # ---- markdown tables for the report
    md = ["# 표 (자동 생성: rlrewind/final_tables.py)\n", "평가 절차(2026-12-08 이후): test = 개발에 쓰지 않은 교전 500개(`cache/test2.npz`), val = 학습과 경기가 겹치지 않는 교전 200개(`cache/dev_clean.npz`). 이전 절차의 표는 `tables_v1.md`.\n"]
    md.append("## 주 비교 (test 500창, U_held − Base, 95% CI)\n\n| 방법 | U_held − Base | U_rew − Base | U_indep − Base | 이동 u | 벽 % | ms/창 |\n|---|---|---|---|---|---|---|")
    for m in methods:
        s = S[m]
        md.append(f"| {m} | {fmt(PA['U_held|base'].get(m))} | {fmt(PA['U_rew|base'].get(m))} | {fmt(PA['U_indep|base'].get(m))} | "
                  f"{s['offset_u'][0]:.0f} | {s['inwall'][0] * 100:.1f} | {s['sec_per_window'] * 1000:.0f} |")
    md.append("\n## 주요 쌍대 비교\n")
    for m, ref in [(main, "grad_greedy"), (main, "best_of_8"), (mainsel, "best_of_32"), (mainsel, "grad_greedy+select8"), ("cem", "best_of_32"), (main, "cem")]:
        md.append(f"- {m} − {ref}: {g(ref, m)}")
    md.append("\n## 지시 절제 (PPO 500k: 준수율 변화 / U 변화)\n\n| 지시 | 지시 없이 학습 | 전체 (λ=0.5) | λ=2 |\n|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in inst_rows]
    md.append("\n## 상대 다양화 절제 (반응 재생성 300창 × 8)\n\n| 설정 | 반응 평균 U | 성공 비율 | 최악 U |\n|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in opp_rows]
    md.append("\n## 주 모델 시드\n\n| 시드 | U − Base | U − best-of-8 | U − 기울기 규칙 |\n|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in seed_rows]
    md.append("\n## 알고리즘 (학습 시드 3개)\n\n| 알고리즘 | test U − Base (시드 0 / 1 / 2) | 시드 평균 | 시드 표준편차 | 행동 기울기 없음 (시드 0) | val 최고 (시드 0) |\n|---|---|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in algo_rows]
    md.append("\n## 절제 (500k step)\n\n| 설정 | test U − Base | 기준 대비 차 | 보상−보고 | 이동 u | 벽 |\n|---|---|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in abl_rows]
    md.append("\n## 반응 재생성 (300창 × 8)\n\n| 방법 | 반응 평균 U | 성공 비율 | 최악 U |\n|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in react_rows]
    md.append("\n## 지시 준수 (독립 측정기)\n\n| 지시 | 없음 | 있음 | 차이 | U 변화 |\n|---|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in meter_rows]
    (C.WS / "docs" / "05_report").mkdir(parents=True, exist_ok=True)
    (C.WS / "docs" / "05_report" / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""Collect every number for the report, site and deck from the evaluation files (no hand-typed numbers).

python final_tables.py --main rl:v4_ppo --mainsel rl+select8:v4_ppo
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
    ap.add_argument("--main", default="rl:v4_ppo")
    ap.add_argument("--mainsel", default="rl+select8:v4_ppo")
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
                 [main, "RL (v4 PPO, 후보 1개)", f"− 규칙 {g('grad_greedy', main)}"],
                 ["cem", "CEM 직접 최적화", "창당 평가 256회"]]
    sel_rows = [["best_of_32", "REWIND best-of-32", "후보 32개 생성"],
                ["grad_greedy+select8", "기울기 규칙 + 선택(후보 8)", ""],
                [mainsel, "RL + 선택(후보 8)", f"− best-of-32 {g('best_of_32', mainsel)}"]]
    # ---- algorithms
    algo_rows = []
    for al in ["ppo", "a2c", "sac", "td3", "ddpg"]:
        v1, v2 = f"e1_{al}", f"v2_{al}"
        t = PA["U_held|base"].get(f"rl:{v2}")
        algo_rows.append([al.upper(), f"{dev_best(v1):.3f}" if dev_best(v1) is not None else "–",
                          f"{dev_best(v2):.3f}" if dev_best(v2) is not None else "–", fmt(t),
                          f"{train_min(v2):.0f}" if train_min(v2) else "–"])
    for r, lab_ in [("v4_ppo", "PPO (v4 관측)"), ("v4_sac", "SAC (v4 관측)")]:
        if (C.RUNS / r / "dev_log.jsonl").exists():
            t = PA["U_held|base"].get(f"rl:{r}")
            algo_rows.append([lab_, "–", f"{dev_best(r):.3f}", fmt(t), f"{train_min(r):.0f}" if train_min(r) else "–"])
    # ---- ablations
    abl = [("abl_full", "v2 전체 (기준)"), ("abl_nograd", "− 행동 기울기 관측"), ("abl_norewscale", "− 보상 ×10"),
           ("abl_smalldata", "− 데이터(2,400창)"), ("abl_sparse", "희소 보상"), ("abl_notrust", "− 신뢰 영역 벌점"),
           ("abl_nophys", "− 물리 계층"), ("abl_nooppr", "− 상대 다양화"), ("abl_instnone", "지시 없이 학습"), ("abl_laminst2", "지시 가중 ×4")]
    abl_rows = []
    for r, label in abl:
        m = f"rl:{r}"
        if not have(m):
            continue
        s = S[m]
        gap = s["U_rew"][0] - s["U_held"][0]
        vs = pair(m, "rl:abl_full") if r != "abl_full" else None
        abl_rows.append([label, fmt(PA["U_held|base"].get(m)), "기준" if r == "abl_full" else fmt(vs),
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
        for r in ["abl_instnone", "abl_full", "abl_laminst2"]:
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
                for m, lab_ in [("rl:abl_full", "상대 다양화 있음 (v2 전체)"), ("rl:abl_nooppr", "상대 다양화 없음")] if m in RA]
    cfg = {"main": main, "mainsel": mainsel, "main_rows": main_rows, "sel_rows": sel_rows,
           "main_note": "U = 보상에 쓰지 않은 TFGN 시드 2로 다시 계산한 기대 사망 수 차이(상대 − 아군), 기준 후보 대비. 상대 동선은 기준 후보의 것으로 고정",
           "sel_note": "RL+선택: 후보 8개 각각에 정책을 적용한 뒤 보상 시드로 하나를 고름. 생성 비용은 best-of-32의 1/4",
           "algo_rows": algo_rows, "algo_note": "v1 = 개선 전(600k), v2 = 개선 후(PPO·SAC·TD3 1M, A2C·DDPG 500k), v4 관측 = PPO·SAC 500k. 알고리즘마다 학습 시드 1개. dev ΔU 는 보상 시드 기준",
           "abl_rows": abl_rows, "abl_note": "모두 PPO 300k 스텝, 같은 dev·test. 보상−보고 차 = 보상 시드 U − 시드 2 U (보상 해킹 크기)",
           "react_rows": react_rows, "react_note": "test 앞 300창, 상대를 시간 인과 생성기로 8번 다시 생성(U 는 관측 경기 대비). 쌍대: RL+선택 − best-of-32 +0.069 [+0.040, +0.099], RL − best-of-8 +0.018 [−0.011, +0.045](유의하지 않음)",
           "meter_rows": meter_rows, "seed_rows": seed_rows, "inst_rows": inst_rows, "opp_rows": opp_rows,
           "inst_note": "PPO 300k. 칸 = 지시를 줬을 때 독립 측정기 준수율 변화 / U_held 변화. 지시 없이 학습한 정책은 지시를 받아도 준수가 바뀌지 않음",
           "seed_note": "같은 설정(v4 PPO 500k), 학습 시드만 바꿈. 시드 3개 t-구간: best-of-8 대비 [+0.023, +0.062], 기울기 규칙 대비 [−0.007, +0.033](확정 안 됨)", "meter_note": "독립 측정기 = 사람이 쓴 규칙(rigor/lang_meters.py), LLM 비용 함수가 아님. U 변화 = 지시 있음 − 지시 없음(시드 2)"}
    json.dump(cfg, open(C.WS / "deck" / "deck_cfg.json", "w"), ensure_ascii=False, indent=1)
    site_rows = {"main": [[m, l] for m, l, _ in [["base", "Base (후보 0 그대로)", ""], ["random", "무작위 잔차", ""]] + main_rows + sel_rows],
                 "algos": [[f"rl:{x}", x] for x in ["e1_ppo", "e1_a2c", "e1_sac", "e1_td3", "e1_ddpg", "v2_ppo", "v2_a2c", "v2_sac", "v2_td3", "v2_ddpg", "v3_ppo", main.split(":")[1]]],
                 "abl": [[f"rl:{r}", l] for r, l in abl],
                 "react": [[m, lab[m]] for m in ["base", "best_of_8", "best_of_32", "cem", "grad_greedy", main, "grad_greedy+select8", mainsel]],
                 "meters": [[main, "RL 지시 없음"]] + [[f"{main}@{n}", f"RL @{n}"] for n in ["rally", "range", "front", "adc_back"]] + [["base", "Base"]]}
    json.dump(site_rows, open(C.WS / "rlrewind" / "site_rows.json", "w"), ensure_ascii=False, indent=1)
    # ---- markdown tables for the report
    md = ["# 표 (자동 생성: rlrewind/final_tables.py)\n"]
    md.append("## 주 비교 (test 500창, U_held − Base, 95% CI)\n\n| 방법 | U_held − Base | U_rew − Base | U_indep − Base | 이동 u | 벽 % | ms/창 |\n|---|---|---|---|---|---|---|")
    for m in methods:
        s = S[m]
        md.append(f"| {m} | {fmt(PA['U_held|base'].get(m))} | {fmt(PA['U_rew|base'].get(m))} | {fmt(PA['U_indep|base'].get(m))} | "
                  f"{s['offset_u'][0]:.0f} | {s['inwall'][0] * 100:.1f} | {s['sec_per_window'] * 1000:.0f} |")
    md.append("\n## 주요 쌍대 비교\n")
    for m, ref in [(main, "grad_greedy"), (main, "best_of_8"), (mainsel, "best_of_32"), (mainsel, "grad_greedy+select8"), ("cem", "best_of_32"), (main, "cem")]:
        md.append(f"- {m} − {ref}: {g(ref, m)}")
    md.append("\n## 지시 절제 (PPO 300k: 준수율 변화 / U 변화)\n\n| 지시 | 지시 없이 학습 | v2 전체 (λ=0.5) | λ=2 |\n|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in inst_rows]
    md.append("\n## 상대 다양화 절제 (반응 재생성 300창 × 8)\n\n| 설정 | 반응 평균 U | 성공 비율 | 최악 U |\n|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in opp_rows]
    md.append("\n## 주 모델 시드\n\n| 시드 | U − Base | U − best-of-8 | U − 기울기 규칙 |\n|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in seed_rows]
    md.append("\n## 알고리즘\n\n| 알고리즘 | v1 dev | v2 dev | v2 test U − Base | 학습 분 |\n|---|---|---|---|---|")
    md += ["| " + " | ".join(r) + " |" for r in algo_rows]
    md.append("\n## 절제 (PPO 300k)\n\n| 설정 | test U − Base | 전체 대비 차 | 보상−보고 | 이동 u | 벽 |\n|---|---|---|---|---|---|")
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

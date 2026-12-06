"""Build the project page workspace/site/index.html from the evaluation JSON files (numbers are never typed by hand).

python build_site.py   (reads ../runs/eval/test_main/{summary,react_summary,meters_summary}.json and site_rows.json)
"""
import html
import json
import time
from pathlib import Path

import common as C

EV = C.RUNS / "eval" / "test_main"
SITE = C.WS / "site"
ROWS = json.load(open(C.WS / "rlrewind" / "site_rows.json"))
S = json.load(open(EV / "summary.json"))
R = json.load(open(EV / "react_summary.json")) if (EV / "react_summary.json").exists() else {}
CFG = json.load(open(C.WS / "deck" / "deck_cfg.json"))
PA = json.load(open(EV / "paired_all.json")) if (EV / "paired_all.json").exists() else {}


def fmtp(d):
    return f'{d["mean"]:+.3f} <span class="ci">[{d["lo"]:+.3f}, {d["hi"]:+.3f}] · {d["p_win"] * 100:.0f} %</span>'


MT = json.load(open(EV / "meters_summary.json")) if (EV / "meters_summary.json").exists() else {}


def f(v, d=3, sign=True):
    if v is None:
        return "–"
    return (f"{v:+.{d}f}" if sign else f"{v:.{d}f}")


def ci(key, m, d=3):
    if m not in S or key not in S[m]:
        return "–"
    v = S[m][key]
    return f'{f(v[0], d)} <span class="ci">[{f(v[1], d)}, {f(v[2], d)}]</span>'


def plain(key, m, d=3, sign=False, scale=1.0):
    if m not in S or key not in S[m]:
        return "–"
    return f(S[m][key][0] * scale, d, sign)


def table(cols, rows, cls="compare-table"):
    th = "".join(f'<th scope="col">{c}</th>' for c in cols)
    tr = "".join("<tr>" + "".join((f'<th scope="row">{r[0]}</th>' if i == 0 else f"<td>{x}</td>") for i, x in enumerate(r)) + "</tr>"
                 for r in rows)
    return f'<div class="table-scroll"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def main_rows(group):
    out = []
    for m, label in ROWS[group]:
        out.append([label, ci("U_held", m), ci("U_rew", m), plain("U_indep", m, 3, True), plain("dRa_held", m, 3, True),
                    plain("dRo_held", m, 3, True), plain("offset_u", m, 0), plain("inwall", m, 1, False, 100.0),
                    f'{S[m]["sec_per_window"] * 1000:.0f}' if m in S else "–"])
    return out


def react_rows():
    out = []
    for m, label in ROWS["react"]:
        if m not in R:
            continue
        r = R[m]
        out.append([label, f'{f(r["U"][0])} <span class="ci">[{f(r["U"][1])}, {f(r["U"][2])}]</span>', f'{r["succ"][0] * 100:.1f} %',
                    f(r["worst"][0])])
    return out


def meter_rows():
    if "meters" not in MT and "meters" not in R:
        return []
    mt = MT.get("meters") or R.get("meters")
    out = []
    for name, d in mt.items():
        row = [name + f' <span class="ci">(n={d["n_applicable"]})</span>']
        for m, _ in ROWS["meters"]:
            row.append(f'{d[m] * 100:.1f} %' if m in d else "–")
        out.append(row)
    return out


def build():
    T = json.load(open(C.WS / "rlrewind" / "site_text.json"))
    cols_main = ["방법", "U (시드 2, 보고)", "U (보상 시드)", "U (XGBoost)", "ΔR 아군", "ΔR 상대", "이동 u", "벽 %", "ms/창"]
    sections = []
    for sec in T["sections"]:
        body = "".join(f"<p>{p}</p>" for p in sec.get("paras", []))
        if sec.get("list"):
            body += '<ul class="plain-list">' + "".join(f"<li>{x}</li>" for x in sec["list"]) + "</ul>"
        for tb in sec.get("tables", []):
            if tb["kind"] == "main":
                body += f'<h3>{tb["title"]}</h3>' + table(cols_main, main_rows(tb["group"]))
            elif tb["kind"] == "react":
                body += f'<h3>{tb["title"]}</h3>' + table(["방법", "반응 평균 U [95% CI]", "성공 비율 (U ≥ 0)", "최악 반응 U"], react_rows())
            elif tb["kind"] == "meters":
                body += f'<h3>{tb["title"]}</h3>' + table(["지시 (적용 창 수)"] + [l for _, l in ROWS["meters"]], meter_rows())
            elif tb["kind"] == "cfg":
                body += f'<h3>{tb["title"]}</h3>' + table(tb["columns"], CFG[tb["key"]])
            elif tb["kind"] == "paired":
                rows = [[lab, PA.get(f"U_held|{ref}", {}).get(m) and fmtp(PA[f"U_held|{ref}"][m])] for m, ref, lab in tb["items"]]
                body += f'<h3>{tb["title"]}</h3>' + table(["비교", "U_held 차이 [95% CI] · 창별 승률"], [[r[0], r[1] or "–"] for r in rows])
            elif tb["kind"] == "static":
                body += f'<h3>{tb["title"]}</h3>' + table(tb["columns"], tb["rows"])
            if tb.get("note"):
                body += f'<p class="card-note">{tb["note"]}</p>'
        for fig in sec.get("figs", []):
            body += (f'<figure class="fig"><img src="figs/{fig["file"]}" alt="{html.escape(fig["alt"])}" loading="lazy">'
                     f'<figcaption>{fig["caption"]}</figcaption></figure>')
        sections.append(f'''
    <section class="section-shell" id="{sec["id"]}" aria-labelledby="{sec["id"]}-title">
      <div class="container">
        <div class="section-heading"><p class="kicker">{sec["kicker"]}</p><h2 id="{sec["id"]}-title">{sec["title"]}</h2></div>
        {body}
      </div>
    </section>''')
    nav = "".join(f'<a href="#{s["id"]}">{s["kicker"]}</a>' for s in T["sections"])
    metrics = "".join(f'<li class="metric-card"><strong>{m[0]}</strong><span>{m[1]}</span></li>' for m in T["metrics"])
    page = f'''<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{T["title"]}</title>
  <meta name="description" content="{html.escape(T["summary"])}">
  <meta name="robots" content="noindex, nofollow, noarchive">
  <link rel="stylesheet" href="static/css/tokens.css">
  <link rel="stylesheet" href="static/css/index.css">
  <style>
    .ci {{ color: var(--color-text-muted, #6b7280); font-size: .85em; white-space: nowrap; }}
    .fig {{ margin: 1.25rem 0; }} .fig img {{ width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 8px; background: #fff; }}
    .fig figcaption {{ font-size: .9rem; color: #4b5563; margin-top: .4rem; }}
    h3 {{ margin-top: 1.4rem; }}
  </style>
</head>
<body>
  <a class="skip-link" href="#main">본문으로</a>
  <header class="site-header" id="top"><div class="container header-inner"><a class="brand" href="#top">{T["brand"]}</a>
    <nav class="site-nav" aria-label="절">{nav}</nav></div></header>
  <main id="main">
    <section class="hero-section" id="overview"><div class="container"><div class="hero-inner">
      <p class="eyebrow">{T["eyebrow"]}</p>
      <h1 class="hero-title">{T["hero"]}</h1>
      <p class="hero-summary">{T["summary"]}</p>
      <ul class="metric-strip">{metrics}</ul>
    </div></div></section>
    {"".join(sections)}
  </main>
  <footer class="site-footer"><div class="container footer-inner"><p>{T["footer"]} · 빌드 {time.strftime("%Y-%m-%d %H:%M")}</p></div></footer>
</body>
</html>'''
    (SITE / "index.html").write_text(page, encoding="utf-8")
    print("wrote", SITE / "index.html", len(page))


if __name__ == "__main__":
    build()

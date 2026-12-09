#!/usr/bin/env python3
"""Register the RL-REWIND term project as a Deep Review project and store its hand-written report deck.

Pattern: reach/scripts/register_deepreview.py. Run with Deep Review's interpreter from its root, so it writes the same
database as the running service:
    cd /mnt/ssd_7t_1/sykim1106/deep_review && .venv/bin/python /mnt/ssd_7t_1/sykim1106/reinforcement_termproject/workspace/deck/register_deepreview.py
Touches only the project whose slug is "rl-rewind" and its deck row. The deck goes through deck.normalize_deck and
deck.repair_deck (same checks as a deck saved from the page). Running again replaces the stored deck.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from backend import db, deck  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_content import SLIDES, TITLE, SUBTITLE, DESCRIPTION  # noqa: E402

SLUG = "rl-rewind"
URL = "/rebuttal_final/rl_rewind/"
SETTINGS = {"frame": "report", "minutes": 4, "presenter": "석박사통합과정 김성윤", "affiliation": "충남대학교 분산지능및시스템 연구실",
            "emblem": True}
MODEL = "hand-written (numbers from docs/05_report/tables.md and report.md)"


def split_tables(slides, limit=8):
    out = []
    for sl in slides:
        if sl["kind"] == "table" and len(sl["rows"]) > limit:
            parts = [sl["rows"][i:i + limit] for i in range(0, len(sl["rows"]), limit)]
            for k, rows in enumerate(parts, 1):
                out.append({**sl, "title": f'{sl["title"]} ({k}/{len(parts)})', "rows": rows})
        else:
            out.append(sl)
    return out


DR_SLIDES = split_tables(SLIDES)
OUTLINE = {"title": TITLE, "subtitle": SUBTITLE,
           "sections": [{"title": "결과 보고", "slides": [{"kind": s["kind"], "title": s["title"], "points": []} for s in DR_SLIDES]}]}
# minutes = 4 (3–4 minute talk); the API's 5-minute floor applies only to LLM generation requests, not to stored decks.


def main():
    project = db.get_project_by_slug(SLUG)
    if project is None:
        project = db.create_project(slug=SLUG, title=TITLE, url=URL, description=DESCRIPTION)
        print("created project", project["id"])
    else:
        project = db.update_project(project["id"], title=TITLE, url=URL, description=DESCRIPTION)
        print("updated project", project["id"])
    pid = project["id"]
    normalized = deck.normalize_deck({"title": TITLE, "subtitle": SUBTITLE, "slides": DR_SLIDES}, SETTINGS)
    repaired, repairs = deck.repair_deck(normalized)
    for note in repairs:
        print("repair:", note)
    repaired["page_numbers"] = True   # page number at the bottom centre (cover = 1); read by web/deck/render.js
    outline = deck.validate_outline(OUTLINE)
    row = db.get_deck(pid)
    if row is not None and row["deck"] is not None:
        print("save_outline", db.save_outline(pid, outline), "save_deck", db.save_deck(pid, repaired))
    else:
        source = {"page_text": "", "notes": "Hand-written from reinforcement_termproject/workspace/docs and runs/eval JSON."}
        print("claim outline", db.claim_deck_step(pid, "outline", settings=SETTINGS, source=source, daily_limit=10**6)[0])
        db.finish_outline(pid, outline, MODEL)
        print("claim slides", db.claim_deck_step(pid, "slides", daily_limit=10**6)[0])
        db.finish_slides(pid, repaired, MODEL)
    row = db.get_deck(pid)
    print("deck status", row["status"], "slides", len(row["deck"]["slides"]))
    print("project", {k: project[k] for k in ("id", "slug", "title", "url")})


if __name__ == "__main__":
    main()

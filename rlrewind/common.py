"""Shared paths and imports for RL-REWIND.

Everything we write lives under WS (workspace on /mnt). External assets are read-only:
  KG  = lol_research/kbs_gen   (v3 data, generator v3_all_s42, TFGN judge v3_all_g32hstt_h4, LLM caches)
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

# Paths can be overridden with environment variables; the defaults are the original server layout.
WS = Path(os.environ.get("RLREWIND_WS", Path(__file__).resolve().parents[1]))
KG = Path(os.environ.get("RLREWIND_KBS_GEN", "/mnt/ssd_7t_1/sykim1106/lol_research/kbs_gen"))
AJ = KG / "anchor_judge"
DATA = KG / "data1m_v3"
GEN_RUN = KG / "runs" / "v3_all_s42"
JUDGE_NAME = "v3_all_g32hstt_h4"
JUDGE_CALIB = AJ / "calib" / "calib_v3_all_g32hstt_h4.json"
SDF_PATH = Path(os.environ.get("RLREWIND_SDF",
                               "/home/sykim1106/dnclab/KDD2028_claude/modules/assets/terrain_sdf_edited.npz"))  # read-only
CACHE = WS / "cache"
RUNS = WS / "runs"

os.environ["KBS_SRC"] = str(KG / "vendor")
os.environ.setdefault("TMPDIR", str(WS / "tmp"))
for p in (str(KG / "vendor"), str(KG), str(KG / "judge" / "fh"), str(AJ / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

FRAMES = 80          # generated span [t0-32, t0+48)
CHUNK = 10           # frames per RL decision step
NSTEP = FRAMES // CHUNK
TW = 32              # TFGN reads the last 32 frames of G = [t0-32, anchor)

# Evaluation protocol since 2026-12-08 (docs/05_report/report.md, section 8):
# DEV  = 200 fights from the 148 validation matches that are not in the training pool (checkpoint selection, dev curves).
#        The first dev set (dev.npz) shared matches with the training pool.
# TEST = 500 fights (500 matches) of the test split that were never looked at during development (final numbers).
#        The first test set (test.npz) was looked at while the design was revised, so it is kept only as a development record.
DEV = CACHE / "dev_clean.npz"
TEST = CACHE / "test2.npz"

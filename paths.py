"""Local defaults. Environment variables can point at existing installations."""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ISO = os.environ.get("MELEE_ISO", str(ROOT / "assets/SSBM.iso"))
RUNS = os.environ.get("SMASH_RUNS", str(ROOT / "runs"))
TMP = os.environ.get("SMASH_TMP", str(Path(RUNS) / ".tmp"))
PYTHON = sys.executable
DOLPHIN = os.environ.get("DOLPHIN_BIN", shutil.which("dolphin-emu") or str(ROOT / ".deps/dolphin/squashfs-root/usr/bin/dolphin-emu"))

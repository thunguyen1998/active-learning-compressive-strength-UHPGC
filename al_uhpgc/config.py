"""
Central configuration — edit this file to change paths, seeds, or AL settings.

All experiment hyper-parameters are kept here so that every result in the
paper can be reproduced by running `python main.py` without touching any
other file.
"""

import os
import sys

# ── Paths ──────────────────────────────────────────────────────────────────────
SEC_PATH = "data/2nd_data.xlsx"
ORG_PATH = "data/Origin_data.xlsx"
OUT_DIR  = "outputs"

# ── Features / Target ─────────────────────────────────────────────────────────
FEATURES = [
    "FA", "GGBS", "SF", "Fib", "SS", "Ms-SS",
    "SH", "M-SH", "B/A", "B/L", "Agg", "CT", "Age",
]
TARGET = "CS"

# ── Experiment settings ────────────────────────────────────────────────────────
BASE_SEED  = 42
N_SEEDS    = 20
# GPR optimizer restarts — 5 gives a good balance between fit quality and
# runtime; increase to 10 for publication-quality results.
N_RESTARTS = 5

# ── AL loop settings ──────────────────────────────────────────────────────────
VAL_SIZE   = 10     # samples from Origin held out for validation
SEC_SPLIT  = 0.30   # fraction of Secondary data held out as test set
MAX_ITERS  = 30     # maximum AL iterations
BATCH_SIZE = 1      # default batch size

# ── Early stopping ─────────────────────────────────────────────────────────────
# Stop the AL loop early if mean absolute improvement in R² over the last
# EARLY_STOP_PATIENCE iterations falls below EARLY_STOP_DELTA.
EARLY_STOP_DELTA    = 1e-4
EARLY_STOP_PATIENCE = 5

# ── Batch-size sweep ───────────────────────────────────────────────────────────
BATCH_SIZES = [1, 2, 3, 5, 10]

# ── Strategies ────────────────────────────────────────────────────────────────
STRATEGIES = ["uncertainty", "greedy_x", "greedy_y", "random"]

# ── Plot aesthetics ───────────────────────────────────────────────────────────
COLORS = {
    "uncertainty": "#1f77b4",
    "greedy_x":    "#d62728",
    "greedy_y":    "#2ca02c",
    "random":      "#ff7f0e",
}
LABELS = {
    "uncertainty": "Uncertainty",
    "greedy_x":    "Greedy X",
    "greedy_y":    "Greedy Y",
    "random":      "Random",
}
MARKERS = {
    "uncertainty": "o",
    "greedy_x":    "s",
    "greedy_y":    "^",
    "random":      "D",
}

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)

# ── Origin data availability check ────────────────────────────────────────────
# The Origin dataset is NOT distributed with this repository because it
# contains unpublished experimental measurements.
# See data/README.md for the required column format.
# Contact the corresponding author to request access.
def check_origin_data():
    if not os.path.exists(ORG_PATH):
        print(
            "\n" + "=" * 65 + "\n"
            "[ERROR] Origin dataset not found.\n\n"
            f"  Expected path : {ORG_PATH}\n\n"
            "  This file contains the authors' original experimental\n"
            "  measurements and is not distributed with the repository\n"
            "  due to ongoing research restrictions.\n\n"
            "  To run the full pipeline:\n"
            "    1. See  data/README.md  for the required column format.\n"
            "    2. Prepare your own xlsx file with the same columns.\n"
            "    3. Save it as  data/Origin_data.xlsx  and re-run.\n\n"
            "  For academic collaboration or data-access requests,\n"
            "  please contact the corresponding author.\n"
            + "=" * 65 + "\n"
        )
        sys.exit(1)

"""
Configuration for the AL framework for UHPG compressive-strength modeling.
All numeric values below are taken directly from the manuscript
(Nguyen et al., "An Active Learning Framework for Modeling Compressive
Strength of Concrete: A case study on Ultra-high Performance Geopolymer").
"""
import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")
SHAP_LOCAL_DIR = os.path.join(FIG_DIR, "fig15")  # per-feature clustered-SHAP PDFs

SECONDARY_PATH = os.path.join(DATA_DIR, "secondary_data.xlsx")
EXPERIMENTAL_PATH = os.path.join(DATA_DIR, "experimental_data.xlsx")

for d in (OUT_DIR, FIG_DIR, TAB_DIR, SHAP_LOCAL_DIR):
    os.makedirs(d, exist_ok=True)

# --------------------------------------------------------------------------
# Data (Sec. 2.2, Tables 1-2)
# --------------------------------------------------------------------------
TARGET_COL = "CS"
FEATURE_COLS = ["FA", "GGBS", "SF", "Fib", "SS", "Ms-SS", "SH", "M-SH",
                "B/A", "B/L", "Agg", "CT", "Age"]

# Filenames for the per-feature clustered-SHAP PDFs saved under
# outputs/figures/fig15/ (Fig. 15). Kept as explicit, human-assigned names
# (mirroring the original manuscript project files) rather than an
# auto-generated slug, since "/" is not filesystem-safe (e.g. B/A, B/L).
FIG15_FILENAMES = {
    "FA": "SHAP-FA",
    "GGBS": "SHAP-GGBS",
    "SF": "SHAP-SF",
    "Fib": "SHAP-Fib",
    "SS": "SHAP-SS",
    "Ms-SS": "SHAP-Ms-SS",
    "SH": "SHAP-SH",
    "M-SH": "SHAP-M-SH",
    "B/A": "shap_vs_AB",
    "B/L": "SHAP-BL",
    "Agg": "SHAP-Agg",
    "CT": "SHAP-CT",
    "Age": "shap_vs_age",
}

SECONDARY_TEST_SIZE = 0.30        # 70/30 split, Sec. 2.2
EXPERIMENTAL_VAL_SIZE = 10        # fixed hold-out validation, Sec. 2.2
CANDIDATE_POOL_SIZE = 30          # remaining experimental samples

# --------------------------------------------------------------------------
# Reproducibility (Sec. 2.2: "repeated using 20 different random seeds")
# --------------------------------------------------------------------------
BASE_SEED = 42
N_SEEDS = 20

# --------------------------------------------------------------------------
# Active learning strategies & batch sizes (Sec. 2.3, Fig. 1)
# --------------------------------------------------------------------------
STRATEGIES = ["uncertainty", "greedy_x", "greedy_y", "random"]
STRAT_LABELS = {
    "uncertainty": "Uncertainty",
    "greedy_x": "Greedy X",
    "greedy_y": "Greedy Y",
    "random": "Random",
}
STRAT_COLORS = {
    "uncertainty": "#1f77b4",
    "greedy_x": "#d62728",
    "greedy_y": "#2ca02c",
    "random": "#ff7f0e",
}

DEFAULT_BATCH_K = 1
BATCH_SIZES = [1, 2, 3, 5, 10]     # Sec. 3.2.1(c), Fig. 11-12
BATCH_SENSITIVE_STRATEGIES = ["uncertainty", "greedy_y"]  # per manuscript

# Iterations at which condensed comparisons are reported (Fig. 7)
PRINT_AT = [5, 15, 30]

# --------------------------------------------------------------------------
# GPR kernel (Sec. 2.3, Eq. 3-4): Rational Quadratic + WhiteKernel
# --------------------------------------------------------------------------
RQ_LENGTH_SCALE_BOUNDS = (1e-2, 1e3)
RQ_ALPHA_BOUNDS = (1e-3, 1e3)
WHITE_NOISE_BOUNDS = (1e-10, 1e1)
N_RESTARTS_OPTIMIZER = 5

# --------------------------------------------------------------------------
# Interpretation (Sec. 2.5 / 3.3): case study = Uncertainty, k=1, iter 5
# --------------------------------------------------------------------------
CASE_STRATEGY = "uncertainty"
CASE_BATCH_K = 1
CASE_ITER = 5
CASE_SEED_IDX = 0        # first seed used as the representative case study

# --------------------------------------------------------------------------
# Experimental time / carbon (Sec. 3.2.2, Table 6, Appendix 1)
# --------------------------------------------------------------------------
EMBODIED_CARBON_PER_SAMPLE = 0.45     # kg CO2 / mixture (450 kg CO2/m3, 1 L/mixture)
CONCRETE_WASTE_PER_SAMPLE = 2.5       # kg / mixture
LAB_CAPACITY_PER_DAY = 5              # mixtures/day
CURING_DAYS = [28, 7, 3]

# Minimum samples required to reach R2 = 0.90 on the validation set (Table 6)
SAMPLES_TO_TARGET_R2 = {
    "Uncertainty": 5,
    "Greedy X": 18,
    "Random": 30,
    "Traditional ML": 225,   # external literature baseline (Guclüer et al.)
}
# Which strategies query sequentially (batch = 1, retrain-and-wait each time)
# vs. in parallel batches bounded by lab capacity
SEQUENTIAL_STRATEGIES = {"Uncertainty"}

RANDOM_STATE_MISC = 0

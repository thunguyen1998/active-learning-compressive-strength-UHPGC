"""
Table 6 (Sec. 3.2.2): experimental samples, CO2 emissions, concrete waste,
and time-to-experiment required to reach R2 = 0.90 on the validation set,
for each strategy.

Formulas (derived from and consistent with the manuscript's reported
values / Appendix 1 assumptions):
  emission (kg CO2) = EMBODIED_CARBON_PER_SAMPLE * n_samples
  waste (kg)         = CONCRETE_WASTE_PER_SAMPLE * n_samples
  time (days):
    - Sequential strategies (e.g. Uncertainty, batch=1, retrain-and-wait
      for curing before the next query): n_samples * curing_days
    - Parallel/batch strategies (Greedy X, Random, Traditional ML): casting
      is throughput-limited by lab capacity, then a single curing wait:
      ceil(n_samples / LAB_CAPACITY_PER_DAY) + curing_days
"""
import numpy as np
import pandas as pd

from . import config as cfg


def build_table6():
    rows = []
    for label, n in cfg.SAMPLES_TO_TARGET_R2.items():
        emission = cfg.EMBODIED_CARBON_PER_SAMPLE * n
        waste = cfg.CONCRETE_WASTE_PER_SAMPLE * n
        row = {"Strategies": label, "Experimental samples": n,
               "Emission (kgCO2)": round(emission, 2), "Concrete waste (kg)": round(waste, 1)}
        for curing in cfg.CURING_DAYS:
            if label in cfg.SEQUENTIAL_STRATEGIES:
                t = n * curing
            else:
                t = int(np.ceil(n / cfg.LAB_CAPACITY_PER_DAY)) + curing
            row[f"Time - {curing}-day curing (days)"] = t
        rows.append(row)
    return pd.DataFrame(rows)

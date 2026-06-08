# Data Directory

## Files

| File | Status | Description |
|------|--------|-------------|
| `2nd_data.xlsx` | ✅ Included | Secondary dataset compiled from published geopolymer literature |
| `Origin_data.xlsx` | 🔒 Not included | Authors' original experimental measurements (restricted) |

---

## Why is Origin_data.xlsx not provided?

`Origin_data.xlsx` contains unpublished experimental measurements from
ongoing laboratory work.  It will be released once the experimental
program is complete and data sharing has been formally approved.

For peer review or academic collaboration, please contact the
corresponding author.

---

## How to run the pipeline without Origin_data.xlsx

The **complete source code** is provided and is fully functional with
any dataset that meets the format below.  To use your own data:

1. Prepare an Excel file (`.xlsx`) with the columns listed in the table below.
2. Save it as `data/Origin_data.xlsx`.
3. Run `python main.py`.

### Required column format

| Column | Unit | Description |
|--------|------|-------------|
| `FA`   | kg/m³ | Fly ash content |
| `GGBS` | kg/m³ | Ground granulated blast-furnace slag |
| `SF`   | kg/m³ | Silica fume content |
| `Fib`  | % vol | Steel/polypropylene fibre volume fraction |
| `SS`   | kg/m³ | Sodium silicate (activator) mass |
| `Ms-SS`| —     | Silica modulus of sodium silicate (SiO₂/Na₂O ratio) |
| `SH`   | kg/m³ | Sodium hydroxide solution mass |
| `M-SH` | mol/L | Molarity of sodium hydroxide solution |
| `B/A`  | —     | Binder-to-activator mass ratio |
| `B/L`  | —     | Binder-to-liquid mass ratio |
| `Agg`  | kg/m³ | Total aggregate content |
| `CT`   | °C    | Curing temperature |
| `Age`  | days  | Testing age |
| `CS`   | MPa   | Compressive strength (**target variable**) |

### Minimum size

The Origin dataset must have at least **11 rows**
(`VAL_SIZE = 10` validation samples + at least 1 pool sample).

---

## Secondary dataset (2nd_data.xlsx)

Compiled from peer-reviewed literature on geopolymer concrete.
All mix proportions and compressive strength values are taken directly
from published sources; references are listed in the manuscript Appendix.
Column names match the table above exactly.

"""Recompute the per-module CPU energy tables (r1 to r7) from the raw WSL measurements.

Input: raw/cpu_wsl/<rate>/{earlier_run,pruning_run}/r1_energy_windows.csv
       (one row per measurement window: module, repeat, calls, window duration,
       joules per call integrated from the HWiNFO CPU Package Power log).
Output: a CSV with, for each rate and module, the mean per-call time and energy
        over the repeats and their Student-t 95 % confidence half-widths.
        This is the table reported in the article (Table II, column E_CPU, for r1)
        and in results/energy/cpu_wsl/tables/energie_cpu_par_module_r1_r7.csv.

Usage: python reproduce/cpu_tables_from_raw.py [raw_dir] [output_csv]
"""
import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("raw/cpu_wsl")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("cpu_tables_from_raw.csv")
RATES = ["r1", "r2", "r3", "r4", "r5", "r6", "r7"]
# Column names written by measure_pcgcv2_cpu_wsl.py at the time of the measurements.
ENERGY_COLUMNS = ("joules_per_call_estimated", "joules_per_call")


def ci95(values):
    values = values.dropna()
    n = len(values)
    if n < 2:
        return float("nan")
    return stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / math.sqrt(n)


def load_rate(rate_dir):
    """Modules measured again in pruning_run replace those of earlier_run."""
    frames = {}
    for part in ("earlier_run", "pruning_run"):
        path = rate_dir / part / "r1_energy_windows.csv"
        if path.is_file():
            frame = pd.read_csv(path)
            for module, rows in frame.groupby("module"):
                frames[module] = rows
    raw = pd.concat(frames.values(), ignore_index=True)
    energy = next(c for c in ENERGY_COLUMNS if c in raw.columns)
    return raw.rename(columns={energy: "joules_per_call"})


def main():
    tables = []
    for rate in RATES:
        raw = load_rate(RAW / rate)
        table = raw.groupby("module", sort=False).agg(
            type=("kind", "first"),
            repetitions=("repeat", "count"),
            temps_s=("seconds_per_call", "mean"),
            temps_ic95_s=("seconds_per_call", ci95),
            energie_j=("joules_per_call", "mean"),
            energie_ic95_j=("joules_per_call", ci95),
            fenetre_moyenne_s=("window_s", "mean"),
            appels_min=("calls", "min"),
            appels_max=("calls", "max"),
        ).reset_index()
        table.insert(0, "debit", rate)
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(OUT, index=False)
    print(result.round(4).to_string(index=False))
    print("\nWritten:", OUT)


if __name__ == "__main__":
    main()

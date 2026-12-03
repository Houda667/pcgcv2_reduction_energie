"""Recalculate saved PCGCv2 r1 runs using an explicitly inferred timestamp format.

Run this from the PCGCv2 directory with measure_pcgcv2_cpu_wsl.py.
The original power logs and benchmark folders are not modified.
"""
import argparse
import contextlib
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile


ASSUMPTION = (
    "The timestamp's fractional digits end in 03, and shorter fractions lost "
    "their leading zero(s). Pad the fractional digits on the left to five digits. "
    "This is an inference from the log and is not independently verified."
)
LIMITS = (
    "Energy is an estimate for the Windows host CPU package and includes "
    "background activity. Runs used different HWiNFO polling intervals. "
    "The 95% interval covers repeat variability, not the timestamp hypothesis "
    "or sensor/systematic error. Selection percentages use isolated block means."
)
FRACTION = re.compile(r"\.(\d{3,5})(?=(?:Z|[+-]\d{2}:?\d{2})$)")
REQUIRED_MATCHES = (
    "rate", "device", "cpu", "threads", "rho", "points", "ply_sha256",
    "checkpoint_sha256", "torch", "minkowski", "repeats", "power_column",
)


def load_context(directory):
    path = directory / "experiment.json"
    context = json.loads(path.read_text(encoding="utf-8"))
    if not (directory / "r1_windows.csv").is_file():
        raise ValueError("Missing captured windows in {}".format(directory))
    return context


def load_reconstructed_log(profiler, source):
    source = source.resolve()
    original_bytes = source.read_bytes()
    counters = {"matching_timestamps": 0, "zero_padded_timestamps": 0}
    normal_timestamp = profiler.timestamp

    class UnexpectedTimestamp(Exception):
        pass

    def reconstructed_timestamp(value):
        match = FRACTION.search(value)
        if not match or not match.group(1).endswith("03"):
            raise UnexpectedTimestamp("Timestamp differs from the proposed ...03 format: {!r}".format(value))
        fraction = match.group(1)
        counters["matching_timestamps"] += 1
        counters["zero_padded_timestamps"] += int(len(fraction) < 5)
        fixed = value[:match.start(1)] + fraction.zfill(5) + value[match.end(1):]
        return normal_timestamp(fixed)

    # Both parsers see the same snapshot, even if the source is still open.
    with tempfile.TemporaryDirectory(prefix="pcgcv2_log_check_") as temp:
        snapshot = Path(temp) / "source.csv"
        snapshot.write_bytes(original_bytes)
        original = profiler.read_power_log(snapshot)
        profiler.timestamp = reconstructed_timestamp
        try:
            candidate = profiler.read_power_log(snapshot)
        except UnexpectedTimestamp as error:
            raise ValueError(str(error)) from error
        finally:
            profiler.timestamp = normal_timestamp

    if not counters["zero_padded_timestamps"] or not original.break_rows:
        raise ValueError("Log does not show the expected missing-zero pattern: {}".format(source))
    if candidate.break_rows:
        raise ValueError("Timestamp breaks remain after reconstruction in {}.".format(source))
    intervals = [b - a for segment in candidate.segments
                 for a, b in zip(segment.times, segment.times[1:])]
    if not intervals:
        raise ValueError("Not enough sensor samples in {}".format(source))
    audit = {
        "status": "inferred, not independently verified",
        "assumption": ASSUMPTION,
        "original_log_path": str(source),
        "original_log_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "matching_timestamps": counters["matching_timestamps"],
        "zero_padded_timestamps": counters["zero_padded_timestamps"],
        "original_timestamp_breaks": len(original.break_rows),
        "remaining_timestamp_breaks": len(candidate.break_rows),
        "candidate_duplicate_power_rows_ignored": candidate.duplicate_rows,
        "candidate_median_interval_s": statistics.median(intervals),
    }
    return candidate, audit


def make_report_copy(profiler, source_dir, target_dir, log, audit):
    import pandas as pd

    target_dir.mkdir()
    shutil.copyfile(source_dir / "r1_windows.csv", target_dir / "r1_windows.csv")
    context = load_context(source_dir)
    context["source_run_directory"] = str(source_dir.resolve())
    context["timestamp_reconstruction"] = audit
    (target_dir / "experiment.json").write_text(json.dumps(context, indent=2), encoding="utf-8")
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            profiler.report(target_dir, log)
    except Exception:
        print(output.getvalue(), end="")
        raise
    info_path = target_dir / "energy_method.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["timestamp_reconstruction"] = audit
    info["limitations"] = LIMITS
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    # Propagate the inference through the numeric CSV when reports are combined.
    numeric_path = target_dir / "cpu_r1_table.csv"
    numeric = pd.read_csv(numeric_path, index_col="module")
    numeric["timestamp_reconstruction_status"] = audit["status"]
    numeric.to_csv(numeric_path)
    mark_formatted_table(target_dir / "cpu_r1_table_formatted.csv")


def mark_formatted_table(path):
    import pandas as pd

    table = pd.read_csv(path, index_col="module", keep_default_na=False)
    table.rename(columns={"énergie CPU estimée (J) ± IC95":
                          "énergie CPU estimée (J) ± IC95 [horodatage reconstruit]"}, inplace=True)
    table.to_csv(path, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pruning-run", required=True, type=Path)
    parser.add_argument("--pruning-log", required=True, type=Path)
    parser.add_argument("--base-run", required=True, type=Path)
    parser.add_argument("--base-log", type=Path, help="Override the earlier log path recorded in experiment.json.")
    parser.add_argument("--output", type=Path, help="A new recovery directory (must not already exist).")
    args = parser.parse_args()

    # The profiler is expected in the current PCGCv2 directory, while this
    # recovery script can stay in the Windows Downloads folder.
    sys.path.insert(0, str(Path.cwd()))
    try:
        import measure_pcgcv2_cpu_wsl as profiler
    except ImportError as error:
        raise ValueError("Run this command from ~/PCGCv2, with the existing WSL measurement script there.") from error
    if not hasattr(profiler, "merge_reports"):
        raise ValueError("The WSL measurement script needs the version with --merge-with.")

    pruning_dir = args.pruning_run.expanduser().resolve()
    base_dir = args.base_run.expanduser().resolve()
    pruning_context = load_context(pruning_dir)
    base_context = load_context(base_dir)
    mismatch = [key for key in REQUIRED_MATCHES if key not in base_context or key not in pruning_context
                or base_context[key] != pruning_context[key]]
    if mismatch:
        raise ValueError("These runs have different or missing settings: " + ", ".join(mismatch))

    pruning_path = args.pruning_log.expanduser()
    base_path = args.base_log.expanduser() if args.base_log else Path(base_context["log"])
    old_log, old_audit = load_reconstructed_log(profiler, base_path)
    new_log, new_audit = load_reconstructed_log(profiler, pruning_path)
    if old_log.column != base_context["power_column"] or new_log.column != pruning_context["power_column"]:
        raise ValueError("The selected logs do not have the original CPU package sensor column.")

    rate = pruning_context["rate"]
    output = (args.output or Path.cwd() / "results_cpu_{}_wsl".format(rate) /
            ("recovered_{}_".format(rate) + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    old_output, new_output = output / "earlier_run", output / "pruning_run"
    print("Provisional estimates: timestamps are reconstructed from the missing-zero hypothesis.")
    print("Recalculating the earlier run with reconstructed timestamps...")
    make_report_copy(profiler, base_dir, old_output, old_log, old_audit)
    print("Recalculating the pruning run with reconstructed timestamps...")
    make_report_copy(profiler, pruning_dir, new_output, new_log, new_audit)
    print("Combining the reports...")
    profiler.merge_reports(new_output, old_output)
    mark_formatted_table(new_output / "cpu_r1_merged_table_formatted.csv")
    sources_path = new_output / "merged_report_sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    sources["timestamp_reconstruction"] = {"earlier": old_audit, "pruning": new_audit}
    sources["limitations"] = LIMITS
    sources_path.write_text(json.dumps(sources, indent=2), encoding="utf-8")

    note = ("EXPLORATORY CPU ENERGY ESTIMATES\n\n" + ASSUMPTION + "\n\n" + LIMITS + "\n\n"
            "The original benchmark windows and power logs were not changed.\n"
            "Raw windows, reconstruction counts, log hashes, and methodology are retained "
            "inside the earlier_run and pruning_run folders.\n")
    (output / "READ_FIRST.txt").write_text(note, encoding="utf-8")
    print("\nRECONSTRUCTED TIMESTAMPS: provisional; independently verify the format if possible.")
    print("Earlier log: {} timestamp breaks -> {}; median {:.3f} s".format(
        old_audit["original_timestamp_breaks"], old_audit["remaining_timestamp_breaks"],
        old_audit["candidate_median_interval_s"]))
    print("Pruning log: {} timestamp breaks -> {}; median {:.3f} s".format(
        new_audit["original_timestamp_breaks"], new_audit["remaining_timestamp_breaks"],
        new_audit["candidate_median_interval_s"]))
    print("Combined table:", new_output / "cpu_r1_merged_table_formatted.csv")
    print("Details:", output / "READ_FIRST.txt")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(str(error))

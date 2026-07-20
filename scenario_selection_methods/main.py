"""
Project: Toward Standardized Benchmarking of Search-Based Scenario Selection Methods in Autonomous System Validation
Version: 1.0.0

Description:
    Benchmark entry point: iterates over pre-generated test-case spaces,
    instantiates each configured selector via the factory, runs it, computes
    the metric suite, and writes results incrementally to a timestamped XLSX
    file with both raw results and per-run summary statistics.

    - key role: Orchestrates the full evaluation loop across spaces, methods,
                dimensionalities, and repeated runs.
    - dependency: criticality_spaces (Space, functionloader), factory,
                  pandas, openpyxl, concurrent.futures
    - output: ``evaluations/evaluation_results_<timestamp>.xlsx`` with sheets
              ``raw_results`` and ``summary_stats``;
              ``evaluations/evaluation.log`` with per-run progress.

Usage:
    # Configure methods, dimensionalities, and budget via the constants at the
    # top of this file, then run:
    python main.py

    # To exactly reproduce one of the paper's tables/figures instead, pass the
    # path to one of the JSON files in experiment_configs/ as the sole
    # argument. Keys present in the file override the matching module-level
    # constant below; any key not present keeps its default. See
    # REPRODUCIBILITY.md for the full paper-artifact -> config mapping.
    python main.py experiment_configs/table4_4d_extremum.json
"""


from pathlib import Path
import sys
import json
import logging
import re
import time
import pandas as pd
from datetime import datetime

base_path = Path(__file__).parent
cs_path = (base_path.parent / "criticality_spaces").resolve()
if cs_path not in sys.path:
    sys.path.insert(0, str(cs_path))

from functionloader import load_functions_from_json
from space import Space
from factory import get_selector

log_dir = base_path.parent / "evaluations"
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / "evaluation.log"

logging.basicConfig(
    filename=str(log_file),
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
)

# ---------------------------------------------------------------------------
# Benchmark configuration — edit here to change what gets evaluated
# ---------------------------------------------------------------------------

TEST_ROOT = (
    base_path.parent
    / "criticality_spaces"
    / "Spaces"
    / "test_cases"
)

METHOD_TO_EVALUATIONS = {
    "random": ["general"],
    "lhs": ["general"],
    "sobol": ["general", "boundary_detection"],
    "nndv": ["general", "boundary_detection"],
    "gdnnas": ["general", "boundary_detection"],
    "idw": ["general", "model_reconstruction"],
    "ann": ["general", "model_reconstruction"],
    "gpr": ["general", "extremum_search"],
    "ipso": ["general", "extremum_search"]
}

DIMENSIONS   = ["2D"]            # e.g. ["2D", "3D", "4D"]
NOISE_TYPES  = ["without_noise"] # e.g. ["with_noise", "without_noise"]
N_RUNS                 = 10
N_POINTS               = 101
N_SELECT               = 100    # or: next_power_of_two(9000)
SPACE_BOUNDS           = (0, 10) # applied to every dimension
CRITICALITY_THRESHOLDS = [0.6]

# If a config path is given on the command line (see Usage above), its keys
# override the module-level constants defined above. Keys it doesn't set keep
# their default value, and running with no argument is unaffected.
if len(sys.argv) > 1:
    config_path = Path(sys.argv[1])
    with open(config_path, "r") as f:
        _overrides = json.load(f)
    if "SPACE_BOUNDS" in _overrides:
        _overrides["SPACE_BOUNDS"] = tuple(_overrides["SPACE_BOUNDS"])
    globals().update(_overrides)
    print(f"Loaded config overrides from {config_path}: {list(_overrides.keys())}")

# ---------------------------------------------------------------------------

def to_display_path(p: Path, anchor: str = "test_cases") -> str:
    """
    Return a short, portable path starting at the given anchor directory.
    Example: .../Spaces/test_cases/6D/without_noise/test_1.json
             -> test_cases/6D/without_noise/test_1.json
    Falls back to file name if the anchor is not found.
    """
    parts = p.parts
    try:
        i = parts.index(anchor)
        return Path(*parts[i:]).as_posix()  # forward slashes for consistency
    except ValueError:
        # If the anchor isn't present, try a best-effort relative path
        return p.name


def evaluate_single_config(
    space: Space,
    config_file: Path,
    n_dim: int,
    method_name: str,
    n_select: int,
    run_id: int,
    eval_metrics: list
):
    """
    Run a single selector on one space and return a flat result dict.

    Instantiates the selector via ``get_selector``, calls ``select()`` or
    ``get_model()`` depending on the selector type, measures wall-clock
    execution time, and evaluates the requested metric categories.

    Parameters
    ----------
    space : Space
        Pre-constructed criticality space (already has a meshgrid).
    config_file : Path
        Path to the JSON spec that produced the space (used for logging and
        the result record).
    n_dim : int
        Number of dimensions (stored in the result record).
    method_name : str
        Selector key understood by ``get_selector`` (e.g. ``"gpr"``).
    n_select : int
        Sample budget passed to the selector.
    run_id : int
        1-based repetition index (stored in the result record).
    eval_metrics : list of str
        Metric category keys forwarded to ``space.metrics.run_metrics_suite``.

    Returns
    -------
    dict
        Flat dictionary with keys: file, dimension, noise, method, run,
        execution_time_sec, and all metric values returned by the suite.

    Raises
    ------
    NotImplementedError
        If the selector implements neither ``select()`` nor ``get_model()``.
    """
    logging.info(f"Evaluating {config_file} with method '{method_name}' [Run {run_id}]")

    
    selector = get_selector(method_name, space, n_select)

    if hasattr(selector, "select"):
        start_time = time.perf_counter()
        selector.select()
        duration = time.perf_counter() - start_time
        metrics = space.metrics.run_metrics_suite(
            method_categories=eval_metrics
        )
    elif hasattr(selector, "get_model"):
        start_time = time.perf_counter()
        model = selector.get_model()
        duration = time.perf_counter() - start_time
        metrics = space.metrics.run_metrics_suite(
            method_categories=eval_metrics, surrogate_model=model
        )
    else:
        raise NotImplementedError(
            f"The selector class '{type(selector).__name__}' must implement either "
            f"'select()' or 'get_model()'."
        )
    
    metrics["execution_time_sec"] = duration

    result = {
        "file": to_display_path(config_file),
        "dimension": n_dim,
        "noise": "with_noise" if "with_noise" in str(config_file) else "without_noise",
        "method": method_name,
        "run": run_id,
        **metrics,
    }

    logging.info(f"Completed {config_file} [Run {run_id}]\n")
    return result


def next_power_of_two(x):
    """Return the smallest power of two that is >= x."""
    return 1 << (x - 1).bit_length()


def extract_test_number(path):
    """Extract the integer test index from a filename like ``test_3.json``."""
    match = re.search(r"test_(\d+)\.json$", path.name)
    return int(match.group(1)) if match else float("inf")

def append_to_excel(output_file: Path, df_new: pd.DataFrame, sheet_name="raw_results"):
    """
    Append ``df_new`` to the given sheet of an XLSX file, creating it if absent.

    Parameters
    ----------
    output_file : Path
        Target XLSX file path.
    df_new : pd.DataFrame
        Rows to append.
    sheet_name : str, optional
        Sheet to read from and write to (default ``"raw_results"``).
    """
    if output_file.exists():
        # Read existing data and append new rows
        df_existing = pd.read_excel(output_file, sheet_name=sheet_name)
        df_all = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        # First write — nothing to merge
        df_all = df_new

    # Rewrite the complete table
    with pd.ExcelWriter(output_file, mode="w", engine="openpyxl") as writer:
        df_all.to_excel(writer, sheet_name=sheet_name, index=False)

def summary_to_excel(
    all_results: list,
    output_file: Path,
    group_keys = ["file", "method", "dimension", "noise"],
    summary_sheet: str = "summary_stats",
    results_sheet: str = "raw_results"
):
    """
    Write raw results and per-group mean/std summary to two XLSX sheets.

    Parameters
    ----------
    all_results : list of dict
        Flat result dicts as returned by ``evaluate_single_config``.
    output_file : Path
        Target XLSX file (overwritten in full).
    group_keys : list of str, optional
        Columns used for grouping when computing mean and std.
    summary_sheet : str, optional
        Sheet name for the aggregated statistics.
    results_sheet : str, optional
        Sheet name for the raw per-run results.

    Raises
    ------
    ValueError
        If ``all_results`` is empty.
    """
    if not all_results:
        raise ValueError("No results to summarize.")

    df_all = pd.DataFrame(all_results)
    if "run" in df_all.columns:
        df_all = df_all.drop(columns=["run"])

    # Compute mean and std
    df_mean = df_all.groupby(group_keys).mean(numeric_only=True).reset_index()
    df_std = df_all.groupby(group_keys).std(numeric_only=True).reset_index()

    # Rename columns
    df_mean = df_mean.rename(
        columns={col: f"{col}_mean" for col in df_mean.columns if col not in group_keys}
    )
    df_std = df_std.rename(
        columns={col: f"{col}_std" for col in df_std.columns if col not in group_keys}
    )

    df_summary = pd.merge(df_mean, df_std, on=group_keys)

    # Write both sheets in a single pass (overwrite mode)
    with pd.ExcelWriter(output_file, mode="w", engine="openpyxl") as writer:
        df_all.to_excel(writer, sheet_name=results_sheet, index=False)
        df_summary.to_excel(writer, sheet_name=summary_sheet, index=False)



def main():
    """Run the full benchmark evaluation loop using the module-level config constants."""
    all_results = []

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_path.parent / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"evaluation_results_{timestamp}.xlsx"

    for dimension_str in DIMENSIONS:
        n_dim = int(dimension_str.replace("D", ""))
        for noise_type in NOISE_TYPES:
            config_dir = TEST_ROOT / dimension_str / noise_type
            if not config_dir.exists():
                logging.warning(f"Could not find path: {config_dir}")
                continue

            config_files = sorted((f for f in config_dir.glob("*.json"))) # if extract_test_number(f) in (1, 5)), key=extract_test_number)
            for config_file in config_files:
                functions = load_functions_from_json(config_file)
                space = Space(dimensions=[SPACE_BOUNDS] * n_dim, functions=functions, n_points=N_POINTS, criticality_thresholds=CRITICALITY_THRESHOLDS)
                # if dimension_str == "2D":
                #     # space.visualizer.plot_3d_two_varied()
                #     space.visualizer.plot_3d_two_varied(save_path="output/plot", format="png")
                #     space.visualizer.plot_top_down_2d()
                for method, eval_metrics in METHOD_TO_EVALUATIONS.items():
                    for run in range(1, N_RUNS + 1):
                        logging.info(f" Running {dimension_str} {config_file} - {method} - run: {run}")
                        print(f" Running {dimension_str} {config_file} - {method} - run: {run}")
                        space.reset_selected_points()
                        result = evaluate_single_config(
                            space, config_file, n_dim, method, N_SELECT, run, eval_metrics
                        )
                        if result:
                            all_results.append(result)

                            # Write immediately
                            df_current = pd.DataFrame([result])
                            append_to_excel(output_file, df_current, sheet_name="raw_results")

    # Post-process results
    if all_results:
        summary_to_excel(all_results, output_file)
        logging.info(f"Saved evaluation results and summary to {output_file}")
    else:
        logging.warning("No results to save.")


if __name__ == "__main__":
    main()

"""
Project: Toward Standardized Benchmarking of Search-Based Scenario Selection Methods in Autonomous System Validation
Version: 1.0.0

Description:
    Validates the predictive validity of the synthetic benchmark (R1.4-style
    argument): runs the same 9 SBSSMs, under the same protocol used in
    Section 5, on a REAL criticality surface (Example 1 / DLR head-on
    scenario, full 4-D factorial grid) and on the 10 SYNTHETIC 4-D test-case
    spaces, then compares the resulting method rankings via Kendall's tau and
    Spearman's rho. Agreement between the real-space ranking and the
    synthetic-space rankings is evidence that conclusions drawn from the
    synthetic benchmark transfer to real simulation data.

    This is a standalone, additive script: it does not modify or import
    ``main.py`` (which has import-time side effects: it truncates
    ``evaluations/evaluation.log`` via ``logging.basicConfig(filemode="w")``).
    It duck-types a real-data-backed ``Space`` by wrapping a
    ``RegularGridInterpolator`` over Example 1's CSV in an object exposing the
    same two-method interface as the primitives in ``functions.py``
    (``calculate_relevant_values`` / ``get_values_for_points``), so every
    existing selector (``factory.get_selector``) and the full ``Metrics``
    suite work on it completely unmodified.

    Design choices and known limitations:
    - Example 1 is a full factorial grid with only 8 measured levels per axis
      (8^4 = 4096 rows). Linear interpolation between those levels cannot
      recover finer structure than what was actually simulated - this is a
      property of the dataset, not an artifact of this script.
    - The real axes are rescaled into the same nominal (0, 10) box used by
      every synthetic space (``SPACE_BOUNDS`` in ``main.py``), so that
      distance-scale-sensitive defaults elsewhere in the framework (e.g.
      ``Metrics.boundary_radius = 0.2``, GPR's kernel length-scale bounds)
      behave comparably for the real and synthetic spaces. Without this, a
      difference in method ranking could simply reflect a domain-scale
      mismatch rather than a real-vs-synthetic structural difference.

    - key role: Empirical validation that the benchmark's synthetic method
                rankings transfer to real simulation data.
    - dependency: criticality_spaces (Space, functionloader), factory,
                  scipy (RegularGridInterpolator, kendalltau, spearmanr),
                  pandas, openpyxl
    - output: ``evaluations/real_vs_synthetic_<timestamp>.xlsx`` with sheets
              ``raw_results``, ``summary_stats``, ``rank_correlation``,
              ``per_method_consistency``, plus a companion
              ``real_vs_synthetic_<timestamp>.png``/``.pdf`` figure.

Usage:
    # Tune N_SELECT / N_RUNS / METHOD_TO_EVALUATIONS below for a faster first
    # pass (ANN training dominates wall-clock time), then:
    python real_vs_synthetic_ranking.py
    #
    # If an evaluations/real_vs_synthetic_*.xlsx already exists, it is reused
    # as-is (raw_results reloaded, everything downstream recomputed) instead
    # of re-running the sweep -- a warning is printed either way. Delete the
    # file, or set FORCE_RERUN = True below, to force a fresh sweep.
"""

from __future__ import annotations

import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: GPSTLSelector defaults to vis=True and would
                        # otherwise pop a figure per run during a batch sweep.

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import kendalltau, spearmanr

warnings.filterwarnings("ignore")

BASE_PATH = Path(__file__).resolve().parent
CS_PATH = (BASE_PATH.parent / "criticality_spaces").resolve()
for _p in (CS_PATH, BASE_PATH):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from space import Space  # noqa: E402
from functionloader import load_functions_from_json  # noqa: E402
from metric_categories import ALL_METRICS_BY_CATEGORY  # noqa: E402

# `factory` (and, through it, selector_ann's `import torch`) is only needed
# when actually running a fresh sweep, not when reusing a cached results
# file -- imported lazily inside evaluate_single_run() so the analysis/
# figure path works even in environments without torch installed.

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_ROOT = (BASE_PATH.parent / "data").resolve()
TEST_ROOT = (BASE_PATH.parent / "criticality_spaces" / "Spaces" / "test_cases").resolve()
EVAL_DIR = BASE_PATH / "evaluations"

DLR_4D_DIM_COLUMNS = ["os_speed", "ts_speed", "os_maneuverability", "ts_maneuverability"]
DLR_TARGET_COLUMN = "metric"
# Reuses criticality_spaces/Spaces/analysis/structural_realism.py's
# CRITICALITY_THRESHOLD["DLR_4D"] = ("above", 0.5) convention.
DLR_CRITICALITY_THRESHOLD = 0.5

SPACE_BOUNDS = (0, 10)   # nominal domain shared by the rescaled real space and every synthetic space
N_POINTS = 50             # matches Example 1's native per-axis resolution (8^4 = 4096)
N_SELECT_DEFAULT = 300   # matches Table 4: "300 samples in a 4D space" (extremum-search protocol)
# Boundary-detection methods (nndv, gdnnas) get a much larger budget, matching
# the paper's own §5.5 / Figure 10-11 protocol ("3000 selected samples") for
# that category. With the coverage values already near the noise floor at the
# coarse N_POINTS=8 grid (see the real_vs_synthetic analysis writeup), 10x more
# queries gives boundary-seeking methods far more chances to actually land
# within Metrics.boundary_radius of one of the sparse true-boundary cells.
N_SELECT_OVERRIDES = {"nndv": 3000, "gdnnas": 3000, "idw": 1000, "ann": 1000}  # matches Table 4: "3000 samples in a 4D space" (boundary-detection protocol)
# Initial LHS seed size for the two boundary_detection selectors, forwarded
# to factory.get_selector as n_initial. Values match NNDVSelector's/
# GDNNASSelector's own constructor defaults, so leaving this unchanged is a
# no-op; tune here instead of editing the selector classes directly.
N_INITIAL_OVERRIDES = {} # e.g. "nndv": 100, "gdnnas": 100
N_RUNS = 10              # matches Section 5.1: "ten independent replications"
DECIMAL_PRECISION = 6


def resolve_n_select(method_name: str) -> int:
    return N_SELECT_OVERRIDES.get(method_name, N_SELECT_DEFAULT)


def resolve_n_initial(method_name: str) -> int | None:
    return N_INITIAL_OVERRIDES.get(method_name)

# Mirrors main.py's METHOD_TO_EVALUATIONS. Must be respected exactly:
# model_approximation_error / model_r2_score / f1_coverage call
# surrogate_model.predict(...) with no None-guard, so "model_reconstruction"
# may only be requested for idw/ann (the only BaseModelSelectors).
METHOD_TO_EVALUATIONS = {
    "random": ["general"],
    "sobol": ["general"],
    "lhs": ["general"],
    "gpr": ["general", "extremum_search"],
    "ipso": ["general", "extremum_search"],
    "idw": ["general", "model_reconstruction"],
    "ann": ["general", "model_reconstruction"],
    "nndv": ["general", "boundary_detection"],
    "gdnnas": ["general", "boundary_detection"],
}


# ---------------------------------------------------------------------------
# Real-data adapter
# ---------------------------------------------------------------------------

class RealGridFunction:
    """
    Duck-typed function primitive (same interface as functions.py's classes)
    wrapping a RegularGridInterpolator over Example 1's real 8^4 grid.

    Query points arrive in the Space's nominal (0, 10) box per axis; they are
    rescaled into the real axis ranges before evaluating the interpolator, so
    that a Space built from this function is structurally identical (in
    everything every selector/metric touches) to a synthetic 4-D space.
    """

    def __init__(self, real_axes, values_nd, real_bounds):
        self.interpolator = RegularGridInterpolator(
            real_axes, values_nd, method="linear", bounds_error=False, fill_value=None
        )
        self.real_bounds = real_bounds  # [(lo, hi)] * d, actual data range per axis

    def _to_real(self, points):
        points = np.asarray(points, dtype=float)
        out = np.empty_like(points)
        lo_nom, hi_nom = SPACE_BOUNDS
        for i, (lo, hi) in enumerate(self.real_bounds):
            clipped = np.clip(points[:, i], lo_nom, hi_nom)
            out[:, i] = lo + (clipped - lo_nom) / (hi_nom - lo_nom) * (hi - lo)
        return out

    def calculate_relevant_values(self, meshgrid):
        shape = meshgrid[0].shape
        points = np.vstack([g.ravel() for g in meshgrid]).T
        values = self.interpolator(self._to_real(points))
        return np.ones(shape, dtype=bool), values

    def get_values_for_points(self, points):
        points = np.asarray(points)
        return self.interpolator(self._to_real(points))


def load_real_dlr_space() -> Space:
    """Build the real 4-D DLR ground-truth Space from Example 1's CSV."""
    csv_path = DATA_ROOT / "Example 1" / "parameters_and_results.csv"
    df = pd.read_csv(csv_path)

    real_axes = [np.sort(df[col].unique()) for col in DLR_4D_DIM_COLUMNS]
    real_bounds = [(float(axis.min()), float(axis.max())) for axis in real_axes]
    grid_shape = tuple(len(axis) for axis in real_axes)

    values_nd = (
        df.set_index(DLR_4D_DIM_COLUMNS)[DLR_TARGET_COLUMN]
        .sort_index()
        .to_numpy()
        .reshape(grid_shape)
    )

    real_function = RealGridFunction(real_axes, values_nd, real_bounds)
    return Space(
        dimensions=[SPACE_BOUNDS] * len(DLR_4D_DIM_COLUMNS),
        functions=[real_function],
        n_points=N_POINTS,
        criticality_thresholds=[DLR_CRITICALITY_THRESHOLD],
        decimal_precision=DECIMAL_PRECISION,
        show_progressbar=False,
        # The static grid cache is still built in full at construction; this
        # only stops later one-off selector queries (LHS/random/adaptive
        # candidates) from being written into it too and growing it
        # unbounded across the ~90 (method x run) evaluations on this space.
        active_point_value_dict=False,
    )


def iter_spaces():
    """
    Yield (space_name, space_type, space) one at a time -- the real DLR space
    first, then each of the 10 synthetic 4-D comparison Spaces (without_noise
    test cases) built lazily as they're reached.

    Building all 11 Spaces up front (each with its own meshgrid/values/
    point_value_dict, dominated by the point_value_dict's per-point Python
    dict overhead) would keep ~400-700 MB resident for the whole sweep even
    though the sweep only ever touches one Space at a time. Yielding them one
    by one lets the previous Space (and its point_value_dict) be garbage
    collected as soon as the loop variable is reassigned to the next one.
    """
    yield "DLR_4D", "real", load_real_dlr_space()

    directory = TEST_ROOT / "4D" / "without_noise"
    for path in sorted(directory.glob("test_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        functions = load_functions_from_json(path)
        space = Space(
            dimensions=[SPACE_BOUNDS] * 4,
            functions=functions,
            n_points=N_POINTS,
            criticality_thresholds=[DLR_CRITICALITY_THRESHOLD],
            decimal_precision=DECIMAL_PRECISION,
            show_progressbar=False,
            active_point_value_dict=False,
        )
        yield path.stem, "synthetic", space


# ---------------------------------------------------------------------------
# Evaluation loop (mirrors main.py::evaluate_single_config, duplicated locally
# to avoid importing main.py's module-level logging side effects)
# ---------------------------------------------------------------------------

def evaluate_single_run(space, space_name, space_type, method_name, eval_metrics, run_id, n_select, n_initial=None):
    from factory import get_selector  # see import-time note above

    extra_kwargs = {"n_initial": n_initial} if n_initial is not None else {}
    selector = get_selector(method_name, space, n_select, **extra_kwargs)

    if hasattr(selector, "select"):
        start_time = time.perf_counter()
        selector.select()
        duration = time.perf_counter() - start_time
        metrics = space.metrics.run_metrics_suite(method_categories=eval_metrics)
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
    return {
        "space": space_name,
        "space_type": space_type,
        "method": method_name,
        "run": run_id,
        **metrics,
    }


def run_sweep(
    method_to_evaluations: dict = None,
    n_select_override: int = None,
    n_runs: int = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run every method on the real DLR space and all 10 synthetic 4D spaces.

    n_select_override : int, optional
        If given, uses this single sample budget for every method (useful for
        a quick smoke test). If None (default), each method's budget is
        resolved per-method via resolve_n_select() -- N_SELECT_DEFAULT (300)
        for most methods, N_SELECT_OVERRIDES (3000) for nndv/gdnnas.

    nndv/gdnnas additionally get an n_initial (LHS seed size) resolved via
    resolve_n_initial() / N_INITIAL_OVERRIDES; unlike n_select this has no
    override parameter here since it's a per-method tuning knob, not part of
    the quick-smoke-test path.
    """
    method_to_evaluations = method_to_evaluations or METHOD_TO_EVALUATIONS
    n_runs = n_runs or N_RUNS

    all_results = []
    for space_name, space_type, space in iter_spaces():
        for method_name, eval_metrics in method_to_evaluations.items():
            n_select = n_select_override if n_select_override is not None else resolve_n_select(method_name)
            n_initial = resolve_n_initial(method_name)
            for run in range(1, n_runs + 1):
                if verbose:
                    print(f"[{space_name}] {method_name} (n_select={n_select}) run {run}/{n_runs}")
                space.reset_selected_points()
                result = evaluate_single_run(
                    space, space_name, space_type, method_name, eval_metrics, run, n_select, n_initial
                )
                all_results.append(result)

    return pd.DataFrame(all_results)


# ---------------------------------------------------------------------------
# Summary statistics and rank correlation
# ---------------------------------------------------------------------------

def metric_to_category(metric_name: str) -> str:
    """
    Map a metric column name back to its evaluation category (general,
    extremum_search, model_reconstruction, boundary_detection), so the
    rank-correlation / consistency tables self-document which method subset
    each row is based on. Handles the "f1_coverage@0.5"-style suffixed keys
    produced by run_metrics_suite by matching on the base name before "@".
    """
    base = metric_name.split("@")[0]
    if base == "execution_time_sec":
        return "general"  # computed for every method regardless of category
    for category, names in ALL_METRICS_BY_CATEGORY.items():
        if base in names:
            return category
    return "unknown"


def summarize(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Per-(space, method) mean/std across replications for every metric column."""
    id_cols = {"space", "space_type", "method", "run"}
    numeric_cols = [c for c in df_raw.columns if c not in id_cols]

    grouped = df_raw.groupby(["space", "space_type", "method"])[numeric_cols].agg(["mean", "std"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def compute_rank_correlation(
    df_summary: pd.DataFrame,
    metric_method_restrictions: dict = None,
) -> pd.DataFrame:
    """
    For each metric, compare the method ranking on the real DLR_4D space
    against the method ranking on each synthetic 4D space (Kendall's tau,
    Spearman's rho), plus an aggregate row across all synthetic spaces and a
    row comparing against the per-method mean-of-means over all synthetic
    spaces.

    Minimum group size is 2 methods (not 3): several metrics are, by design,
    only evaluated for exactly 2 methods (e.g. extremum_gap for gpr/ipso,
    model_r2_score for idw/ann, boundary_coverage for nndv/gdnnas -- see
    METHOD_TO_EVALUATIONS). Requiring >=3 methods silently drops every one of
    these category-specific metrics, leaving only the pooled 9-method
    "general" metrics -- exactly the opposite of what this comparison is for.
    A 2-method comparison still yields a valid (if low-power) tau/rho in
    {-1, +1}; n_methods_compared is reported alongside so readers can weigh it.


    Metrics with zero variance in the real-space ranking (e.g. the full-grid
    average/min/max_criticality, which is identical for every method on a
    given space by construction) are skipped -- no ranking exists for them.

    metric_method_restrictions : dict, optional
        Maps a metric name to the subset of methods its ranking should be
        computed over (e.g. {"average_criticality_selected": ["gpr", "ipso"]}
        to scope a general-category metric down to just the extremum-search
        methods for a specific figure). Restricting real_series.index here
        is sufficient: every downstream common-index computation (per-space
        loop, mean_across_synthetic, vs_mean_of_means) derives from it.
    """
    metric_cols = [c[: -len("_mean")] for c in df_summary.columns if c.endswith("_mean")]

    real_rows = df_summary[df_summary["space_type"] == "real"]
    synth_rows = df_summary[df_summary["space_type"] == "synthetic"]
    synthetic_space_names = sorted(synth_rows["space"].unique())

    records = []
    for metric in metric_cols:
        mean_col = f"{metric}_mean"
        real_series = real_rows.set_index("method")[mean_col].dropna()
        restrict = (metric_method_restrictions or {}).get(metric)
        if restrict:
            real_series = real_series[real_series.index.isin(restrict)]
        if len(real_series) < 2 or real_series.nunique() <= 1:
            continue  # not enough methods, or a degenerate/constant metric

        category = metric_to_category(metric)
        taus, rhos = [], []
        for space_name in synthetic_space_names:
            sub = (
                synth_rows[synth_rows["space"] == space_name]
                .set_index("method")[mean_col]
                .dropna()
            )
            common = real_series.index.intersection(sub.index)
            if len(common) < 2:
                continue

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tau, tau_p = kendalltau(real_series.loc[common], sub.loc[common])
                rho, rho_p = spearmanr(real_series.loc[common], sub.loc[common])

            records.append(
                {
                    "metric": metric,
                    "method_category": category,
                    "synthetic_space": space_name,
                    "n_methods_compared": len(common),
                    "kendall_tau": tau,
                    "kendall_p": tau_p,
                    "spearman_rho": rho,
                    "spearman_p": rho_p,
                    "kendall_tau_std": np.nan,
                    "spearman_rho_std": np.nan,
                }
            )
            if not np.isnan(tau):
                taus.append(tau)
            if not np.isnan(rho):
                rhos.append(rho)

        if taus or rhos:
            records.append(
                {
                    "metric": metric,
                    "method_category": category,
                    "synthetic_space": "mean_across_synthetic",
                    "n_methods_compared": np.nan,
                    "kendall_tau": float(np.mean(taus)) if taus else np.nan,
                    "kendall_p": np.nan,
                    "spearman_rho": float(np.mean(rhos)) if rhos else np.nan,
                    "spearman_p": np.nan,
                    "kendall_tau_std": float(np.std(taus)) if taus else np.nan,
                    "spearman_rho_std": float(np.std(rhos)) if rhos else np.nan,
                }
            )

        mean_of_means = synth_rows.groupby("method")[mean_col].mean().dropna()
        common = real_series.index.intersection(mean_of_means.index)
        if len(common) >= 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tau, tau_p = kendalltau(real_series.loc[common], mean_of_means.loc[common])
                rho, rho_p = spearmanr(real_series.loc[common], mean_of_means.loc[common])
            records.append(
                {
                    "metric": metric,
                    "method_category": category,
                    "synthetic_space": "vs_mean_of_means",
                    "n_methods_compared": len(common),
                    "kendall_tau": tau,
                    "kendall_p": tau_p,
                    "spearman_rho": rho,
                    "spearman_p": rho_p,
                    "kendall_tau_std": np.nan,
                    "spearman_rho_std": np.nan,
                }
            )

    columns = [
        "metric", "method_category", "synthetic_space", "n_methods_compared",
        "kendall_tau", "kendall_p", "spearman_rho", "spearman_p",
        "kendall_tau_std", "spearman_rho_std",
    ]
    return pd.DataFrame(records, columns=columns)


def compute_per_method_consistency(df_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Per-(method, metric) view complementing compute_rank_correlation's
    cross-method ranking view: does *this individual method* behave
    consistently between the real space and its own 10 synthetic-space
    values, regardless of how it ranks relative to other methods?

    Reports the method's real value, the mean/std of that same method's
    value across the 10 synthetic spaces, a z-score, and the percentile of
    the real value within that method's synthetic distribution.
    """
    metric_cols = [c[: -len("_mean")] for c in df_summary.columns if c.endswith("_mean")]
    real_rows = df_summary[df_summary["space_type"] == "real"].set_index("method")
    synth_rows = df_summary[df_summary["space_type"] == "synthetic"]

    records = []
    for metric in metric_cols:
        mean_col = f"{metric}_mean"
        if mean_col not in real_rows.columns:
            continue
        category = metric_to_category(metric)

        for method, group in synth_rows.groupby("method"):
            if method not in real_rows.index:
                continue
            real_value = real_rows.loc[method, mean_col]
            if pd.isna(real_value):
                continue

            synth_values = group[mean_col].dropna()
            if synth_values.empty:
                continue

            synth_mean = float(synth_values.mean())
            synth_std = float(synth_values.std(ddof=1)) if len(synth_values) > 1 else np.nan
            z_score = (
                (real_value - synth_mean) / synth_std
                if synth_std and not np.isnan(synth_std) and synth_std > 0
                else np.nan
            )
            percentile = float((synth_values <= real_value).sum() / len(synth_values) * 100.0)

            records.append(
                {
                    "method": method,
                    "metric": metric,
                    "method_category": category,
                    "real_value": float(real_value),
                    "synthetic_mean": synth_mean,
                    "synthetic_std": synth_std,
                    "synthetic_n": len(synth_values),
                    "z_score": z_score,
                    "percentile_of_real_in_synthetic": percentile,
                }
            )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Publication figure
# ---------------------------------------------------------------------------

EXTREMUM_SEARCH_METHODS = [
    m for m, evals in METHOD_TO_EVALUATIONS.items() if "extremum_search" in evals
]  # ["gpr", "ipso"] -- reused instead of re-hardcoding the method pair

# average/max_criticality_selected are general-category metrics (computed for
# every method), but for this figure they're read as an extremum-search
# fitness measure, so their ranking is scoped down to just gpr/ipso -- see
# compute_rank_correlation's metric_method_restrictions parameter.
METRIC_METHOD_RESTRICTIONS = {
    "average_criticality_selected": EXTREMUM_SEARCH_METHODS,
    "max_criticality_selected": EXTREMUM_SEARCH_METHODS,
}

# One box (subplot) per evaluation category; metrics within a category share
# one panel as adjacent x-axis columns instead of each getting their own
# subplot.
PLOT_PANELS = [
    ("general", "General", [
        ("discrepancy", "Discrepancy"),
    ]),
    ("extremum_search", "Extremum Search", [
        ("average_criticality_selected", "Avg. Criticality"),
        ("max_criticality_selected", "Avg. Max. Criticality"),
    ]),
    ("model_reconstruction", "Model Reconstruction", [
        ("model_approximation_error", "Avg. MSE"),
        ("model_r2_score", "Avg. R²"),
        ("f1_coverage@0.5", "F1 Coverage"),
    ]),
    ("boundary_detection", "Boundary Detection", [
        ("boundary_effectiveness", "Effectiveness"),
        ("boundary_precision", "Precision"),
    ]),
]

# Fixed category -> color map (validated CVD-safe categorical palette,
# light-surface values).
CATEGORY_COLORS = {
    "general": "#2a78d6",               # blue
    "extremum_search": "#4a3aa7",       # violet
    "model_reconstruction": "#1baf7a",  # aqua/teal
    "boundary_detection": "#eb6834",    # orange
}


# Set to True to overlay a mean ± std diamond marker (per metric, across
# synthetic spaces) on top of the per-space dots in the rank-agreement figure.
SHOW_MEAN_STD_MARKER = False


def plot_rank_agreement_per_space(
    df_rank_corr: pd.DataFrame, output_stem: Path, show_mean_std: bool = SHOW_MEAN_STD_MARKER
) -> None:
    """
    One box (subplot) per evaluation category (PLOT_PANELS), each holding its
    metrics as adjacent x-axis columns of dot/strip plots -- showing the
    method-ranking agreement (Kendall's tau) between the real DLR_4D space
    and EACH of the 10 individual synthetic spaces separately, rather than
    collapsing them into one averaged ("mean-of-means") comparison first.

    This matters because the mean-of-means view can look identically
    "perfect" for a metric that only holds on a handful of individual spaces
    and one that holds on nearly all of them, hiding a real difference in
    robustness. Consuming the already-computed per-space rows from
    compute_rank_correlation's output (keyed on synthetic_space values
    matching "test_N") avoids re-deriving anything.

    Each box is colored by its category (CATEGORY_COLORS) so the general /
    extremum_search / model_reconstruction / boundary_detection grouping is
    visible at a glance; box width scales with its column count so a column
    is roughly the same width across boxes.

    Saved as PNG+PDF next to the XLSX. Style follows the IEEE-ish rcParams
    convention already used in data/Example 1/generate_plots_from_csv.py
    (embedded Type-42 fonts), without touching that file.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
        }
    )

    rng = np.random.default_rng(0)  # fixed seed: reproducible horizontal jitter only

    fig, axes = plt.subplots(
        1, len(PLOT_PANELS), figsize=(14, 4.8),
        gridspec_kw={"width_ratios": [len(metrics) for _, _, metrics in PLOT_PANELS]},
    )

    for panel_idx, (ax, (category, title, metrics)) in enumerate(zip(axes, PLOT_PANELS)):
        color = CATEGORY_COLORS[category]

        for i, (metric, _) in enumerate(metrics):
            metric_rows = df_rank_corr[df_rank_corr["metric"] == metric]
            per_space = metric_rows[metric_rows["synthetic_space"].str.match(r"^test_\d+$", na=False)]
            agg_row = metric_rows[metric_rows["synthetic_space"] == "mean_across_synthetic"]

            if per_space.empty:
                continue  # leave this column's x-tick label with no marks

            taus = per_space["kendall_tau"].to_numpy(dtype=float)
            n_total = len(taus)

            jitter = rng.uniform(-0.15, 0.15, size=n_total) + i
            ax.scatter(jitter, taus, s=40, zorder=3, color=color, alpha=0.85)

            if show_mean_std and not agg_row.empty and not pd.isna(agg_row["kendall_tau"].iloc[0]):
                mean_tau = float(agg_row["kendall_tau"].iloc[0])
                std_tau = float(agg_row["kendall_tau_std"].iloc[0])
                ax.errorbar(
                    [i], [mean_tau], yerr=[std_tau],
                    fmt="D", color=color, markersize=8, capsize=5,
                    elinewidth=1.5, zorder=4, markeredgecolor="black", markeredgewidth=0.6,
                )

        ax.axhline(0, linestyle="--", color="gray", linewidth=1, zorder=1)
        ax.set_xlim(-0.5, len(metrics) - 0.5)
        ax.set_ylim(-1.15, 1.15)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels([lbl for _, lbl in metrics], rotation=10, ha="right")
        if panel_idx == 0:
            ax.set_ylabel("Kendall's τ (real vs. synthetic)")
        else:
            ax.set_yticklabels([])
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.6)

    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=7, color="#52514e",
               label="τ (one synthetic space)"),
    ]
    if show_mean_std:
        marker_handles.append(
            Line2D([0], [0], marker="D", linestyle="none", markersize=7, color="#52514e",
                   markeredgecolor="black", markeredgewidth=0.6, label="mean ± std")
        )
    fig.legend(
        handles=marker_handles, loc="lower center", ncol=len(marker_handles), frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Output / caching
# ---------------------------------------------------------------------------

# Set to True to force a fresh sweep even if a previous results file exists.
FORCE_RERUN = False


def find_latest_results_file() -> Path | None:
    """Return the most recently written real_vs_synthetic_*.xlsx, if any."""
    if not EVAL_DIR.exists():
        return None
    candidates = [
        p for p in EVAL_DIR.glob("real_vs_synthetic_*.xlsx")
        if not p.name.startswith("~$")  # ignore Excel lock files
        and "_reanalyzed" not in p.stem  # ignore our own re-analysis outputs
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def write_results(
    df_raw: pd.DataFrame,
    df_summary: pd.DataFrame,
    df_rank_corr: pd.DataFrame,
    df_consistency: pd.DataFrame,
    output_stem: Path,
) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    output_file = output_stem.with_suffix(".xlsx")

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        df_raw.to_excel(writer, sheet_name="raw_results", index=False)
        df_summary.to_excel(writer, sheet_name="summary_stats", index=False)
        df_rank_corr.to_excel(writer, sheet_name="rank_correlation", index=False)
        df_consistency.to_excel(writer, sheet_name="per_method_consistency", index=False)

    return output_file


def main():
    existing = None if FORCE_RERUN else find_latest_results_file()

    if existing is not None:
        print(
            f"WARNING: reusing cached raw results from '{existing.name}' instead of "
            f"re-running the sweep (no selectors were invoked this time).\n"
            f"Delete this file, or set FORCE_RERUN = True at the top of "
            f"real_vs_synthetic_ranking.py, if you changed N_SELECT / N_RUNS / "
            f"METHOD_TO_EVALUATIONS and want a fresh sweep.\n"
        )
        df_raw = pd.read_excel(existing, sheet_name="raw_results")
        # Write the (re-)computed analysis to a sibling file rather than
        # overwriting the cached source in place -- avoids clobbering the raw
        # sweep data and sidesteps a PermissionError if that file happens to
        # be open (e.g. in Excel).
        output_stem = existing.parent / f"{existing.stem}_reanalyzed"
    else:
        df_raw = run_sweep()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_stem = EVAL_DIR / f"real_vs_synthetic_{timestamp}"

    df_summary = summarize(df_raw)
    df_rank_corr = compute_rank_correlation(df_summary)
    df_rank_corr_plot = compute_rank_correlation(
        df_summary, metric_method_restrictions=METRIC_METHOD_RESTRICTIONS
    )
    df_consistency = compute_per_method_consistency(df_summary)

    output_file = write_results(df_raw, df_summary, df_rank_corr, df_consistency, output_stem)
    plot_rank_agreement_per_space(df_rank_corr_plot, output_stem)

    print(f"Saved real-vs-synthetic ranking comparison to {output_file}")
    print(f"Saved figure to {output_stem.with_suffix('.png')} and {output_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

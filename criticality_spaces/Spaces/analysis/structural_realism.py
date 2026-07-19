import json
import math, sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import itertools

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import griddata

base_path = Path(__file__).resolve()
repo_root = base_path.parents[3].resolve()
package_path = repo_root / "criticality_spaces"
for path in (repo_root, package_path):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from criticality_spaces.functionloader import load_functions_from_json
from criticality_spaces.space import Space

# -----------------------------------------------------------------------------
# Analysis constants
# -----------------------------------------------------------------------------
GRID_RESOLUTION = 64
PEAK_PROMINENCE_THRESHOLD = 0.1
# Default (direction, threshold) for dynamically-named synthetic surfaces (synthetic_*),
# which have no individual entry below since they're generated per test-case file.
CRITICALITY_THRESHOLD_DEFAULT: Tuple[str, float] = ("above", 0.5)
# Each entry is (direction, threshold), where direction is "above" or "below" - a grid cell
# counts as critical when z is above/below the threshold. Pick "below" for metrics where
# smaller is more critical (e.g. a distance/time-to-closest-approach style metric).
CRITICALITY_THRESHOLD: Dict[str, Tuple[str, float]] = {
    # f"DLR_{<slice_name>}_slice" - slice_name names the FIXED dim(s), see SLICE_FIXED_VALUES below
    "DLR_maneuverability@5.0_slice": ("above", 0.5),
    "DLR_maneuverability@14.375_slice": ("above", 0.5),
    "DLR_speed@15.0_slice": ("above", 0.5),
    "DLR_speed@5.0_slice": ("above", 0.5),
    "DLR_4D": ("above", 0.5),
    "TKMS_dcpa": ("below", 30),
    "TKMS_ttc": ("below", 10),
    "TKMS_overlap": ("above", 0.06)
}

# DLR 4D dims: 0=os_speed, 1=ts_speed, 2=os_maneuverability, 3=ts_maneuverability (see DLR_4D_DIM_COLUMNS below)
# Each slice name describes what's held FIXED (not what varies), e.g. "maneuverability@5.0"
# means os_speed/ts_speed vary while os_maneuverability/ts_maneuverability are pinned to 5.0.
# The 2 dims *not* listed as keys here are the ones that vary - derived automatically, no
# separate dims dict needed. Fixed values must be actual values present in the DLR CSV
# columns, or the slice comes back empty.
SLICE_FIXED_VALUES = {
    "maneuverability@5.0": {2: 5.0, 3: 5.0},
    "maneuverability@14.375": {2: 14.375, 3: 14.375},
    "speed@15.0": {0: 15.0, 1: 15.0},
    "speed@5.0": {0: 5.0, 1: 5.0},
}

DISCONTINUITY_MULTIPLIER = 5.0
RANDOM_SEED = 42
GRID_RESOLUTION_4D = 8 # Equivalent to 8^4 = 4096 points in Example 1 4D
ANISOTROPY_EPS = 1e-8
ANISOTROPY_MAX = 1e8

_MPL_VERSION = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
BOXPLOT_LABELS_KWARG = "tick_labels" if _MPL_VERSION >= (3, 9) else "labels"

OUTPUT_DIR = Path(__file__).parent
RESULTS_DIR = OUTPUT_DIR / "results"

# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------

def make_output_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def evaluate_surface_grid(
    points: np.ndarray,
    values: np.ndarray,
    *grid_axes: np.ndarray,
    method: str = "linear",
) -> np.ndarray:
    grid_z = griddata(points, values, grid_axes, method=method)
    if np.any(np.isnan(grid_z)):
        grid_z = griddata(points, values, grid_axes, method="nearest")
    return grid_z


def make_regular_grid(x: np.ndarray, y: np.ndarray, resolution: int) -> Tuple[np.ndarray, np.ndarray]:
    x_unique = np.unique(x)
    y_unique = np.unique(y)
    x_min, x_max = x_unique.min(), x_unique.max()
    y_min, y_max = y_unique.min(), y_unique.max()
    grid_x, grid_y = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
        indexing="xy",
    )
    return grid_x, grid_y


def planar_fit_residual(z: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    vp = np.vstack([x.ravel(), y.ravel(), np.ones_like(x.ravel())]).T
    coeffs, *_ = np.linalg.lstsq(vp, z.ravel(), rcond=None)
    predicted = vp.dot(coeffs)
    ss_res = np.sum((z.ravel() - predicted) ** 2)
    ss_tot = np.sum((z.ravel() - np.mean(z)) ** 2)
    if np.isclose(ss_tot, 0.0):
        return 0.0
    r2 = 1.0 - ss_res / ss_tot
    return float(max(0.0, 1.0 - r2))


def planar_fit_residual_nd(z: np.ndarray, coords: List[np.ndarray]) -> float:
    """Fit an N-D hyperplane and return non-linearity = 1 - R^2.

    coords: list of coordinate ndarrays matching z.shape, one per axis.
    """
    z_flat = z.ravel()
    pts = [c.ravel() for c in coords]
    A = np.vstack(pts + [np.ones_like(z_flat)]).T
    coeffs, *_ = np.linalg.lstsq(A, z_flat, rcond=None)
    predicted = A.dot(coeffs)
    ss_res = np.sum((z_flat - predicted) ** 2)
    ss_tot = np.sum((z_flat - np.mean(z_flat)) ** 2)
    if np.isclose(ss_tot, 0.0):
        return 0.0
    r2 = 1.0 - ss_res / ss_tot
    return float(max(0.0, 1.0 - r2))

def local_maxima_count(z: np.ndarray, prominence: float) -> int:
    """
    Count local maxima with topographic prominence >= `prominence`.

    The prominence of a peak is its height minus the level of the highest
    saddle connecting it to a higher peak; the globally highest peak is
    measured against the global minimum. Equivalent to counting
    0-dimensional persistence pairs of the superlevel-set filtration.
    Plateaus (connected cells of equal value) count as a single peak.
    """
    span = np.percentile(z, 99) - np.percentile(z, 1)
    if np.isclose(span, 0.0):
        return 0                    # constant field: no modes
    prominence = prominence * span

    flat = z.ravel()
    shape = np.array(z.shape)
    order = np.argsort(flat, kind="stable")[::-1]      # descending values

    # full Moore neighborhood (3^n - 1 offsets), matches maximum_filter
    offsets = [np.array(o) for o in
               itertools.product((-1, 0, 1), repeat=z.ndim) if any(o)]
    coords = np.array(np.unravel_index(np.arange(flat.size), z.shape)).T

    parent = np.full(flat.size, -1, dtype=np.int64)    # -1 = not yet flooded
    peak = np.empty(flat.size)                         # peak height per root

    def find(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:                       # path compression
            parent[i], i = root, int(parent[i])
        return root

    count = 0
    for idx in order:
        idx = int(idx)
        parent[idx] = idx                              # new component born
        peak[idx] = flat[idx]
        for off in offsets:
            nb = coords[idx] + off
            if np.any(nb < 0) or np.any(nb >= shape):
                continue
            j = int(np.ravel_multi_index(nb, z.shape))
            if parent[j] == -1:                        # neighbor not flooded yet
                continue
            ra, rb = find(idx), find(j)
            if ra == rb:
                continue
            if peak[ra] < peak[rb]:                    # keep higher-peak root
                ra, rb = rb, ra
            if peak[rb] - flat[idx] >= prominence:     # lower peak dies here
                count += 1
            parent[rb] = ra

    # surviving components (incl. global maximum): prominence vs. minimum
    zmin = float(flat.min())
    roots = {find(int(i)) for i in order}
    for r in roots:
        if peak[r] - zmin >= prominence:
            count += 1
    return int(count)


def anisotropy_ratio(z: np.ndarray) -> float:
    # n-D anisotropy: ratio of largest to smallest eigenvalue of gradient covariance
    grads = np.gradient(z)
    flat = [g.ravel() for g in grads]
    cov = np.cov(np.vstack(flat))
    eigvals = np.linalg.eigvalsh(cov)
    # ensure positivity and safe division
    if eigvals.size < 2:
        return 0.0
    small = float(max(eigvals[0], ANISOTROPY_EPS))
    large = float(max(eigvals[-1], 0.0))
    if small <= 0.0 or large <= 0.0:
        return 0.0
    ratio = large / small
    return float(min(ratio, ANISOTROPY_MAX))


def critical_region_fraction(z: np.ndarray, threshold: float, direction: str = "above") -> float:
    if direction == "above":
        return float(np.count_nonzero(z > threshold) / z.size)
    if direction == "below":
        return float(np.count_nonzero(z < threshold) / z.size)
    raise ValueError(f"Unknown direction {direction!r} for critical_region_fraction, expected 'above' or 'below'")

def discontinuity_fraction(z: np.ndarray, multiplier: float = 3.0) -> float:
    grads = np.gradient(z)
    if z.ndim == 1:
        grads = [grads]
    # squared gradient norm across axes
    sq = np.zeros_like(grads[0])
    for g in grads:
        sq += g ** 2
    grad = np.sqrt(sq)
    med = np.median(grad)
    if np.isclose(med, 0.0):
        # piecewise-constant field: median collapses to 0, fall back to
        # the mean so cliffs in otherwise flat landscapes are detected
        med = np.mean(grad)
        if np.isclose(med, 0.0):
            return 0.0  # truly constant field
    mask = grad > multiplier * med
    extent = np.count_nonzero(mask) / grad.size          # how widespread
    if extent == 0.0:
        return 0.0
    strength = 1.0 - np.exp(1.0 - np.mean(grad[mask]) / (multiplier * med))  # how severe
    return float(np.sqrt(extent * strength))             # geometric mean, in [0, 1]


def compute_descriptors(
    z: np.ndarray,
    x: np.ndarray = None,
    y: np.ndarray = None,
    surface: Optional[str] = None,
) -> Dict[str, float]:
    if surface is not None and surface.startswith("synthetic_"):
        direction, threshold = CRITICALITY_THRESHOLD_DEFAULT
    elif surface in CRITICALITY_THRESHOLD:
        direction, threshold = CRITICALITY_THRESHOLD[surface]
    else:
        available = ", ".join(sorted(CRITICALITY_THRESHOLD))
        raise KeyError(f"No CRITICALITY_THRESHOLD entry for surface {surface!r}. Available: {available}")
    # Backwards-compatible: accept either (z, x, y) for 2D, or (z,) for n-D
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        z_norm = z # Change if you want to normalize z for 2D surfaces, e.g., z_norm = (z - z.min()) / (z.max() - z.min())
        return {
            "non_linearity": planar_fit_residual(z_norm, x, y),
            "multimodality": local_maxima_count(z_norm, PEAK_PROMINENCE_THRESHOLD),
            "anisotropy": anisotropy_ratio(z_norm),
            "sparsity": critical_region_fraction(z_norm, threshold, direction),
            "discontinuity": discontinuity_fraction(z_norm, DISCONTINUITY_MULTIPLIER),
        }
    else:
        # assume z is an n-D array and compute general descriptors
        z_norm = z # Change if you want to normalize z for n-D arrays, e.g., z_norm = (z - z.min()) / (z.max() - z.min())
        # create nd coordinate grids in unit hypercube matching z.shape
        coords = np.meshgrid(*[np.linspace(0.0, 1.0, s) for s in z.shape], indexing="ij")
        return {
            "non_linearity": planar_fit_residual_nd(z_norm, coords),
            "multimodality": local_maxima_count(z_norm, PEAK_PROMINENCE_THRESHOLD),
            "anisotropy": anisotropy_ratio(z_norm),
            "sparsity": critical_region_fraction(z_norm, threshold, direction),
            "discontinuity": discontinuity_fraction(z_norm, DISCONTINUITY_MULTIPLIER),
        }


def read_synthetic_spaces(directory: Path) -> List[Tuple[str, Path]]:
    files = sorted(directory.glob("test_*.json"))
    return [(p.stem, p) for p in files]



# Maps the positional dims used above onto the DLR 4D example's actual CSV columns.
DLR_4D_DIM_COLUMNS = ["os_speed", "ts_speed", "os_maneuverability", "ts_maneuverability"]


def evaluate_synthetic_space(path: Path) -> np.ndarray:
    functions = load_functions_from_json(path)
    dimensions = [(0.0, 10.0)] * 2
    space = Space(dimensions=dimensions, functions=functions, n_points=GRID_RESOLUTION)
    return space.values


def evaluate_synthetic_space_nd(path: Path, dim_count: int) -> np.ndarray:
    """Evaluate a synthetic space on a reduced ND grid and return an ND array of values.

    Use a smaller resolution for 4D to limit memory usage.
    """
    functions = load_functions_from_json(path)
    dims = [(0.0, 10.0)] * dim_count
    # use a smaller grid for higher dimensions
    n_points = GRID_RESOLUTION_4D if dim_count >= 4 else GRID_RESOLUTION
    space = Space(dimensions=dims, functions=functions, n_points=n_points)
    return space.values


def synthetic_descriptors(dimension: int = 2) -> pd.DataFrame:
    pool = []
    root = OUTPUT_DIR.parent / "test_cases"
    if dimension == 2:
        for mode in ["without_noise", "with_noise"]:
            directory = root / "2D" / mode
            for name, path in read_synthetic_spaces(directory):
                values = evaluate_synthetic_space(path)
                x = np.linspace(0.0, 10.0, GRID_RESOLUTION)
                y = np.linspace(0.0, 10.0, GRID_RESOLUTION)
                x_grid, y_grid = np.meshgrid(x, y, indexing="xy")
                surface = f"synthetic_{mode}_{name}"
                desc = compute_descriptors(values, x_grid, y_grid, surface=surface)
                desc.update({
                    "surface": surface,
                    "mode": mode,
                    "dimension": 2,
                    "slice_type": "full",
                })
                pool.append(desc)
    elif dimension == 4:
        for mode in ["without_noise", "with_noise"]:
            directory = root / "4D" / mode
            for name, path in read_synthetic_spaces(directory):
                # evaluate full 4D space at reduced resolution and compute n-D descriptors
                values_nd = evaluate_synthetic_space_nd(path, 4)
                surface = f"synthetic_{mode}_{name}"
                desc = compute_descriptors(values_nd, surface=surface)
                desc.update({
                    "surface": surface,
                    "mode": mode,
                    "dimension": 4,
                    "slice_type": "full",
                })
                pool.append(desc)
    return pd.DataFrame(pool).set_index("surface")


def build_empirical_surfaces() -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    root = Path(__file__).parents[3] / "data"
    df_tkms = load_csv(root / "Example 2" / "dataframettc.csv")

    surfaces: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    # 2D slices from the 4D DLR pool at unused dims fixed to actual values
    surfaces.extend(build_dlr_4d_slices(root))

    # TKMS DCPA surface
    pts = df_tkms[["scenario_boats_1_geopos_latitude", "boats_1_safetyradius", "dcpa"]].to_numpy()
    x, y = pts[:, 0], pts[:, 1]
    z = pts[:, 2]
    grid_x, grid_y = make_regular_grid(x, y, GRID_RESOLUTION)
    grid_z = evaluate_surface_grid(np.column_stack([x, y]), z, grid_x, grid_y)
    surfaces.append(("TKMS_dcpa", grid_x, grid_y, grid_z))

    # TKMS TTC surface
    pts = df_tkms[["scenario_boats_1_geopos_latitude", "boats_1_safetyradius", "max_ttc_metric"]].to_numpy()
    x, y = pts[:, 0], pts[:, 1]
    z = pts[:, 2]
    grid_x, grid_y = make_regular_grid(x, y, GRID_RESOLUTION)
    grid_z = evaluate_surface_grid(np.column_stack([x, y]), z, grid_x, grid_y)
    surfaces.append(("TKMS_ttc", grid_x, grid_y, grid_z))

    # TKMS overlap surface
    pts = df_tkms[["scenario_boats_1_geopos_latitude", "boats_1_safetyradius", "ship_domain_overlap"]].to_numpy()
    x, y = pts[:, 0], pts[:, 1]
    z = pts[:, 2]
    grid_x, grid_y = make_regular_grid(x, y, GRID_RESOLUTION)
    grid_z = evaluate_surface_grid(np.column_stack([x, y]), z, grid_x, grid_y)
    surfaces.append(("TKMS_overlap", grid_x, grid_y, grid_z))

    return surfaces


def build_dlr_4d_slices(data_root: Path) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    df_dlr = load_csv(data_root / "Example 1" / "parameters_and_results.csv")
    all_dims = set(range(len(DLR_4D_DIM_COLUMNS)))

    slices = []

    # Actual 4D DLR slices at fixed values from the dataset grid, driven by
    # SLICE_FIXED_VALUES so a new slice is just one dict entry. The dims not
    # listed as fixed are the ones that vary (the slice's x/y axes).
    for slice_name, fixed_values in SLICE_FIXED_VALUES.items():
        dims = tuple(sorted(all_dims - set(fixed_values.keys())))
        mask = pd.Series(True, index=df_dlr.index)
        for dim, value in fixed_values.items():
            mask &= df_dlr[DLR_4D_DIM_COLUMNS[dim]] == value
        subset = df_dlr[mask]
        if subset.empty:
            continue
        x = subset[DLR_4D_DIM_COLUMNS[dims[0]]].to_numpy()
        y = subset[DLR_4D_DIM_COLUMNS[dims[1]]].to_numpy()
        z = subset["metric"].to_numpy()
        grid_x, grid_y = make_regular_grid(x, y, GRID_RESOLUTION)
        grid_z = evaluate_surface_grid(np.column_stack([x, y]), z, grid_x, grid_y)
        slices.append((f"DLR_{slice_name}_slice", grid_x, grid_y, grid_z))

    return slices


def build_dlr_4d_full(data_root: Path) -> np.ndarray:
    """Genuine 4D DLR grid: all 4 parameters varying simultaneously."""
    df_dlr = load_csv(data_root / "Example 1" / "parameters_and_results.csv")
    points = df_dlr[DLR_4D_DIM_COLUMNS].to_numpy()
    z = df_dlr["metric"].to_numpy()
    axes = [np.sort(df_dlr[col].unique()) for col in DLR_4D_DIM_COLUMNS]
    mesh = np.meshgrid(*axes, indexing="ij")
    return evaluate_surface_grid(points, z, *mesh)


def empirical_descriptors(dimension: int = 2) -> pd.DataFrame:
    if dimension == 2:
        rows = []
        for name, x_grid, y_grid, z_grid in build_empirical_surfaces():
            desc = compute_descriptors(z_grid, x_grid, y_grid, surface=name)
            desc["surface"] = name
            rows.append(desc)
        return pd.DataFrame(rows).set_index("surface")
    elif dimension == 4:
        root = Path(__file__).parents[3] / "data"
        values_nd = build_dlr_4d_full(root)
        desc = compute_descriptors(values_nd, surface="DLR_4D")
        desc["surface"] = "DLR_4D"
        return pd.DataFrame([desc]).set_index("surface")


def percentile_ranks(empirical: pd.Series, synthetic: pd.DataFrame) -> pd.Series:
    ranks = {}
    for name, value in empirical.items():
        distribution = synthetic[name].values
        rank = float(100.0 * (np.sum(distribution <= value) / len(distribution)))
        ranks[name] = rank
    return pd.Series(ranks)


def summarize_distributions(empirical: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    summary = {}
    descriptor_columns = [
        c for c in synthetic.columns if c not in {"mode", "dimension", "slice_type"}
    ]
    for descriptor in descriptor_columns:
        values = synthetic[descriptor].values.astype(float)
        summary[f"{descriptor}_min"] = [float(np.min(values))]
        summary[f"{descriptor}_25th"] = [float(np.percentile(values, 25))]
        summary[f"{descriptor}_median"] = [float(np.median(values))]
        summary[f"{descriptor}_mean"] = [float(np.mean(values))]
        summary[f"{descriptor}_std"] = [float(np.std(values, ddof=1))]
        summary[f"{descriptor}_75th"] = [float(np.percentile(values, 75))]
        summary[f"{descriptor}_max"] = [float(np.max(values))]
    return pd.DataFrame(summary)


def build_summary_table(empirical: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    descriptions = []
    for surface in empirical.index:
        ranks = percentile_ranks(empirical.loc[surface], synthetic)
        row = {}
        for descriptor in empirical.columns:
            row[f"{surface}_{descriptor}"] = float(empirical.loc[surface, descriptor])
            row[f"{surface}_{descriptor}_pct"] = float(ranks[descriptor])
        descriptions.append(row)
    summary = pd.DataFrame(descriptions, index=empirical.index)
    stats = summarize_distributions(empirical, synthetic)
    return pd.concat([summary, stats.T.T], axis=1)


def write_results(
    synthetic: pd.DataFrame,
    empirical: pd.DataFrame,
    summary: pd.DataFrame,
    suffix: str,
) -> None:
    synthetic.to_csv(RESULTS_DIR / f"descriptors_synthetic_{suffix}.csv")
    empirical.to_csv(RESULTS_DIR / f"descriptors_empirical_{suffix}.csv")
    summary.to_csv(RESULTS_DIR / f"descriptor_summary_{suffix}.csv")

    latex = ["% Descriptor summary for structural realism", "\\begin{tabular}{lrrrrrr}"]
    header = ["descriptor", "min", "median", "mean", "std", "max", "example_percentile"]
    latex.append(' & '.join(header) + ' \\\\')
    descriptor_columns = [
        c for c in synthetic.columns if c not in {"mode", "dimension", "slice_type"}
    ]
    for descriptor in descriptor_columns:
        vals = synthetic[descriptor].values.astype(float)
        latex.append(
            f'{descriptor} & {np.min(vals):.3f} & {np.median(vals):.3f} & {np.mean(vals):.3f} & {np.std(vals, ddof=1):.3f} & {np.max(vals):.3f} & - \\\\')
    latex.append("\\end{tabular}")
    (RESULTS_DIR / f"descriptor_summary_{suffix}.tex").write_text("\n".join(latex))

    lines = [f"# Structural realism descriptor summary ({suffix})", ""]
    lines.append("## Synthetic distribution statistics")
    try:
        lines.append(summary.to_markdown())
    except Exception:
        lines.append(summary.to_string())
    lines.append("")
    lines.append("## Empirical vs synthetic percentile ranks")
    try:
        lines.append(empirical.to_markdown())
    except Exception:
        lines.append(empirical.to_string())
    (RESULTS_DIR / f"summary_for_manuscript_{suffix}.md").write_text("\n".join(lines))


def plot_boxplots(empirical: pd.DataFrame, synthetic: pd.DataFrame, suffix: str) -> None:
    plot_targets = [c for c in synthetic.columns if c not in {"mode", "dimension", "slice_type"}]
    modes = sorted(synthetic["mode"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flat
    colors = plt.colormaps["tab10"]
    positions = np.arange(1, len(modes) + 1)
    x_center = positions.mean()

    for idx, descriptor in enumerate(plot_targets):
        ax = axes[idx]
        groups = [synthetic[synthetic["mode"] == mode][descriptor].values for mode in modes]
        bp = ax.boxplot(
            groups,
            positions=positions,
            widths=0.6,
            patch_artist=True,
            **{BOXPLOT_LABELS_KWARG: modes},
        )
        for patch, mode in zip(bp["boxes"], modes):
            patch.set_facecolor("#cccccc")
            patch.set_edgecolor("black")
        for jdx, surface in enumerate(empirical.index):
            value = empirical.loc[surface, descriptor]
            ax.scatter(
                x_center + 0.03 * (jdx - len(empirical) / 2),
                value,
                color=colors(jdx),
                label=surface if idx == 0 else "",
                zorder=10,
            )
        if descriptor == "anisotropy":
            ax.set_yscale("log")
        ax.set_title(descriptor.replace("_", " "))
        ax.set_xlabel("mode")

    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", frameon=False, title="Surface")

    fig.tight_layout()
    fig.text(0.5, -0.03, f"Synthetic pool: {len(synthetic)}  |  Grid resolution: {GRID_RESOLUTION}x{GRID_RESOLUTION}", ha="center")
    fig.savefig(OUTPUT_DIR / f"structural_realism_boxplots_{suffix}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"structural_realism_boxplots_{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    make_output_dirs()
    np.random.seed(RANDOM_SEED)

    synthetic_2d = synthetic_descriptors(2)
    synthetic_4d = synthetic_descriptors(4)
    empirical_2d = empirical_descriptors(2)
    empirical_4d = empirical_descriptors(4)

    summary_2d = build_summary_table(empirical_2d, synthetic_2d)
    summary_4d = build_summary_table(empirical_4d, synthetic_4d)

    write_results(synthetic_2d, empirical_2d, summary_2d, "2D")
    write_results(synthetic_4d, empirical_4d, summary_4d, "4D")

    plot_boxplots(empirical_2d, synthetic_2d, "2D")
    plot_boxplots(empirical_4d, synthetic_4d, "4D")

    print("Structural realism analysis completed.")
    print(f"2D synthetic descriptors: {synthetic_2d.shape[0]} rows")
    print(f"4D synthetic descriptors: {synthetic_4d.shape[0]} rows")
    print(f"Empirical descriptors: {empirical_2d.shape[0] + empirical_4d.shape[0]} rows")
    print(f"Results written to {RESULTS_DIR}")


if __name__ == "__main__":
    run()

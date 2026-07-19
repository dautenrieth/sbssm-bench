# scenario_selection_methods

Implements nine Search-Based Scenario Selection Methods (SBSSMs) that operate on a
`criticality_spaces.Space` instance. All methods share a common `BaseSelector`
interface, making them interchangeable within the evaluation pipeline.

> **Citation:** If you use this software or any of the reported benchmark results in academic work, please cite both the accompanying publication describing the benchmark methodology and the specific archived version of the codebase used to produce your results. Citing the exact software version ensures reproducibility.

---

## Implemented Methods

| File | Class(es) | Method |
|------|-----------|--------|
| `selector_random.py` | `RandomSelector`, `SobolSelector`, `LatinHypercubeSelector` | Uniform random, Sobol sequence, Latin Hypercube Sampling |
| `selector_idw.py` | `IDWSelector` | Inverse Distance Weighting surrogate (k-NN via KD-Tree) |
| `selector_gpr.py` | `GPSTLSelector` | Gaussian Process Regression (Torben et al., 2023) |
| `selector_ann.py` | `ANNSelector` | Artificial Neural Network surrogate (PyTorch MLP) |
| `selector_ipso.py` | `IPSOSearchSelector` | Improved Particle Swarm Optimisation |
| `selector_nndv.py` | `NNDVSelector` | Nearest-Neighbour Diversity / Voronoi |
| `selector_gdnnas.py` | `GDNNASSelector` | Global Diversity with Nearest-Neighbour Adaptive Sampling |

---

## Quick Start
see also [`GETTING_STARTED.md`](../GETTING_STARTED.md).
### Run a single selector manually

```python
from space import Space
from functionloader import load_functions_from_json
from factory import get_selector

# Load space (from criticality_spaces/)
import sys
sys.path.insert(0, "../criticality_spaces")
fns = load_functions_from_json("../criticality_spaces/Spaces/generated_spaces/2D/6_2D.json")
space = Space(dimensions=2, functions=fns, n_points=200, criticality_thresholds=[0.3, 0.9])

# Instantiate and run a selector
selector = get_selector("GPR", space=space, n_select=50)
selector.select()

# Evaluate
results = space.metrics.run_metrics_suite(method_categories=["general", "boundary_detection"])
print(results)
```

### Run the full benchmark

```bash
cd scenario_selection_methods
python main.py
```

`main.py` runs all selectors across all configured spaces, logs results, and
writes XLSX output to `evaluations/`.

To reproduce a specific paper table instead of the full sweep, pass one of the JSON
files in `experiment_configs/` as the sole argument:

```bash
python main.py experiment_configs/table4_4d_extremum.json
```

Keys present in the file override the matching module-level constant in `main.py`; any
key not present keeps its default. See [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)
for the full paper-artifact-to-config mapping.

---

## Selector Interface

Selectors implement one of two abstract base classes from `base.py`, depending on
whether the method returns a fixed point set or a surrogate model:

```python
class BaseSelector:
    def __init__(self, space: Space, n_select: int): ...
    def select(self) -> list[tuple]: ...    # runs the selection, returns the chosen points

class BaseModelSelector:
    def __init__(self, space: Space, n_select: int): ...
    def get_model(self): ...                # fits and returns the trained surrogate model
```

Point-based selectors (Random, Sobol, LHS, GPR, IPSO, NNDV, GDNNAS) implement
`select()`. Model-based selectors (ANN, IDW) extend `BaseModelSelector` and implement
`get_model()` instead.

---

## Factory

Use `factory.get_selector(name, space, n_select)` to instantiate any selector by name:

```python
from factory import get_selector
selector = get_selector("IPSO", space=space, n_select=100)
```

Valid names: `"Random"`, `"Sobol"`, `"LHS"`, `"IDW"`, `"GPR"`, `"ANN"`,
`"IPSO"`, `"NNDV"`, `"GDNNAS"`.

---

## Evaluation Output

Paper Runs are stored in `evaluations/` organised by metric category:

```
evaluations/
├── Boundary Identification/
├── Extremum Search/
├── Global Coverage/
└──  Landscape Reconstruction/
```

Each XLSX file contains one sheet per metric category with rows for each
(space, selector, run) combination.

Check out [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) for the configurations used in the paper runs.

A run will produce two files containing the results and logs:
```
evaluations/
├── evaluation.log
└── evaluation_results_<timestamp>.xlsx
```

---

## Real-vs-Synthetic Validation

`real_vs_synthetic_ranking.py` is a standalone script (does not import `main.py`) that
validates the synthetic benchmark's predictive validity: it runs all 9 selectors under
the same protocol used elsewhere, once on a real criticality surface (`data/Example 1`,
interpolated from the DLR head-on-scenario CSV) and once on the 10 synthetic 4-D test
cases, then compares the resulting method rankings via Kendall's tau and Spearman's
rho. Agreement between the real-space and synthetic-space rankings is evidence that
conclusions drawn from the synthetic benchmark transfer to real simulation data. This
produces Section 5.6 / Figure 12 of the paper.

```bash
python real_vs_synthetic_ranking.py
```

Output: `evaluations/real_vs_synthetic_<timestamp>.xlsx` (raw results, summary stats,
rank correlation, per-method consistency) plus a companion
`real_vs_synthetic_<timestamp>.png`/`.pdf` figure.

---

## Integration with criticality_spaces

Each selector receives a `Space` object and queries it via
`space.get_values_for_points(points)`. The space's internal point-value cache
makes repeated queries efficient. After `selector.select()`, the same `Space`
object holds the `selected_points` list, which is consumed directly by
`space.metrics.run_metrics_suite()`.

The `criticality_spaces/` module must be importable (add it to `sys.path` or
install it) for the selectors to function.

---

## See also

[`evaluations/README.md`](evaluations/README.md) — file naming convention and
structure of the raw benchmark output stored in `evaluations/`.

# A step-by-step walkthrough for anyone new to this codebase.
If you're looking for a reference
checklist instead (exact seeds, versions, paper-artifact mapping), see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). If you want a architectural
overview of the three components, see the [`README.md`](README.md).


# Getting Started with sbssm-bench

sbssm-bench is a benchmark framework designed for evaluating search-based scenario selection methods (SBSSMs) in autonomous system validation. It utilizes parameterizable synthetic "criticality spaces" to facilitate standardized benchmarking.

This guide provides a structured approach to setting up the environment, running the benchmark, and customizing the framework for your own algorithms and metrics.

## 1. Prerequisites and Installation

The codebase requires Python 3.9 or higher.

### Step 1: Clone the Repository
```bash
git clone https://github.com/dautenrieth/sbssm-bench.git
cd sbssm-bench
```

### Step 2: Install Dependencies
Install the required Python packages using pip.

```bash
pip install -r requirements.txt
```
---

## 2. Step-by-Step Guide

### 2.1. Run the Standalone Demo (Recommended)
The repository includes a self-contained demo script to demonstrate the interaction between spaces, sampling, and metrics.

1. Navigate to the `criticality_spaces` directory:
   ```bash
   cd criticality_spaces
   ```
2. Run the demo script:
   ```bash
   python run_demo.py
   ```

This script loads a pre-generated 2D space, samples points, evaluates metrics, and generates visualizations.

### 2.2. Run a Single Selector
To manually run a specific algorithm (e.g., Gaussian Process Regression) on a specific space, create a Python script (e.g., `test_selector.py`).

```python
import sys
sys.path.insert(0, "../criticality_spaces")

from space import Space
from functionloader import load_functions_from_json
from factory import get_selector

# 1. Load a criticality space (uses a pre-generated JSON config)
fns = load_functions_from_json("../criticality_spaces/Spaces/generated_spaces/2D/6_2D.json")

# 2. Instantiate the Space
space = Space(
    dimensions=2, 
    functions=fns, 
    n_points=200, 
    criticality_thresholds=[0.3, 0.9]
)

# 3. Select a method (e.g., "GPR", "IPSO", "Random") and run it
selector_name = "GPR"
n_samples = 50

selector = get_selector(selector_name, space=space, n_select=n_samples)
selector.select()

# 4. Evaluate the results
results = space.metrics.run_metrics_suite(
    method_categories=["general", "boundary_detection"]
)
print(f"Results for {selector_name}:")
for key, val in results.items():
    print(f"  - {key}: {val}")
```

### 2.3. Run the Full Benchmark Suite
To test all available algorithms against multiple spaces, use the main runner.

1. Navigate to the `scenario_selection_methods` directory:
   ```bash
   cd scenario_selection_methods
   ```
2. Run the execution script:
   ```bash
   python main.py
   ```

**Output:** Results are logged and saved as Excel (`.xlsx`) files in the `evaluations/` directory, organized by metric category.

---

## 3. Customizing the Framework

### 3.1. Defining Custom Parameter Spaces
You can define your own synthetic criticality environments using JSON configuration files. The framework sums primitive functions to create the final surface.

1. Create a JSON file (e.g., `my_custom_space.json`) in `criticality_spaces/Spaces/generated_spaces/` or create a new folder.
2. Define the primitives:

```json
{
  "functions": [
    {
      "type": "Gaussian",
      "mean": [5.0, 5.0],
      "std_dev": [1.5, 1.5],
      "max_amplitude": 1.0
    },
    {
      "type": "Ramp",
      "direction": [1, 0],
      "slope": 0.2
    },
    {
      "type": "Noise",
      "amplitude": 0.05,
      "seed": 42
    }
  ]
}
```

**Supported Primitives:** `Gaussian`, `Ramp`, `StaticHypercube`, `Noise`, `Sinus`.

Custom Primitives can be added by following the implemented structure and adding the new objects to the json space files.

Load your custom space in Python:
```python
from functionloader import load_functions_from_json
fns = load_functions_from_json("Spaces/generated_spaces/my_custom_space.json")
```

### 3.2. Implementing Custom Algorithms
You can implement your own selection methods by subclassing the `BaseSelector`.

1. Create a new file in `scenario_selection_methods/` (e.g., `my_selector.py`).
2. Inherit from `BaseSelector` and implement the `select()` method.

```python
import sys
sys.path.insert(0, "../criticality_spaces")
from base import BaseSelector
import numpy as np

class MyCustomSelector(BaseSelector):
    def __init__(self, space, n_select):
        super().__init__(space, n_select)

    def select(self) -> list[tuple]:
        # Example logic: Random sampling
        bounds = self.space.dimensions
        samples = np.random.uniform(
            low=[b[0] for b in bounds],
            high=[b[1] for b in bounds],
            size=(self.n_select, len(bounds)),
        )
        points = [tuple(p) for p in samples]

        # Register the points with the space so metrics can query them
        self.space.get_values_for_points(points)
        return points
```

### 3.3. Implementing Custom Metrics
To add custom evaluation metrics:

1. **Define a Metric Function:** Create a function that takes the space and selected points.
   ```python
   def my_custom_metric(space, selected_points, **kwargs):
       return {"custom_score": 0.95}
   ```
2. **Register the Metric:** Add your function to the `metric_categories.py` dictionary in the `scenario_selection_methods` directory under an existing category (e.g., `"general"`) or a new category key.
3. **Run Evaluation:** Include your category key in `method_categories` when calling `run_metrics_suite()`.

---

## 4. Reproducing Figures

The repository contains datasets and scripts to generate publication-quality plots. These scripts are standalone and do not require the main modules to be installed.

**Example 1:**
```bash
cd data/Example\ 1
python generate_plots_from_csv.py
```

**Example 2:**
```bash
cd data/Example\ 2
python generate_plots_from_runs.py
```

---

## 5. Architecture and Components

### Criticality Spaces (`criticality_spaces/`)
Implements the `Space` class representing d-dimensional scenario domains. Spaces are defined by analytic functions (Gaussian bumps, ramps, etc.) loaded from JSON.
- **Key Module:** `space.py` (Central class)
- **Key Module:** `metrics.py` (Evaluation suite)

### Scenario Selection Methods (`scenario_selection_methods/`)
Implements various Search-Based Scenario Selection Methods (SBSSMs). All methods share a common interface, making them interchangeable.
- **Implemented Methods:** Random, Sobol, LHS, IDW, GPR, ANN, IPSO, NNDV, GDNNAS.

### Data (`data/`)
Contains simulation datasets and standalone scripts for visualization.
- **Example 1:** Simulation parameter sweeps.
- **Example 2:** Maritime simulation results.

---

## 6. Disclaimer

This repository and its contents are provided strictly for informational, research, and demonstration purposes. The code is not intended for production use and must not be deployed, used, or relied upon in any live or commercial environment. The authors assume no responsibility or liability for any misuse of the code.

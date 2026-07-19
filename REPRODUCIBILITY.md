# Reproducibility Checklist

This document consolidates the information needed to reproduce the results in
*"Toward Standardized Benchmarking of Search-Based Scenario Selection Methods
in Autonomous System Validation"*: software versions, random seeds, parameter
distributions, hardware environment, execution commands, and the availability
of benchmark instances and reference implementations.

---

## 1. Software Versions

- Python: this codebase targets Python ≥ 3.9.
- Package versions: see [`requirements.txt`](requirements.txt) for pinned
  minimum-compatible versions

## 2. Random Seeds

Seeding in this codebase is per-component rather than governed by one global
seed. The table below lists every seed-related constant found in the code:

| Location | Constant | Value | Controls |
|---|---|---|---|
| `criticality_spaces/Spaces/generation_config_files/*.json` (`"seed"` key) | e.g. `config2D.json` | `42` | Synthetic space generation (`spacegenerator.py`'s `np.random.seed(seed)` / `random.seed(seed)`), per-file seed offset by file index (`base_seed + i`) |
| [`criticality_spaces/Spaces/analysis/structural_realism.py`](criticality_spaces/Spaces/analysis/structural_realism.py) | `RANDOM_SEED` | `42` | `np.random.seed(...)` at the start of `run()`, affecting the structural-descriptor analysis |
| [`scenario_selection_methods/selector_gpr.py`](scenario_selection_methods/selector_gpr.py) | `qmc.LatinHypercube(..., seed=42)` | `42` | GPR-UCB's initial LHS seed sample (hard-coded, not exposed as a constructor argument) |
| [`scenario_selection_methods/selector_ann.py`](scenario_selection_methods/selector_ann.py) | `qmc.LatinHypercube(..., seed=0)` | `0` | ANN surrogate's initial LHS candidate sample (hard-coded) |
| [`scenario_selection_methods/selector_idw.py`](scenario_selection_methods/selector_idw.py) | `qmc.LatinHypercube(..., seed=0)` | `0` | IDW's per-iteration candidate-pool LHS sample (hard-coded) |
| [`scenario_selection_methods/real_vs_synthetic_ranking.py`](scenario_selection_methods/real_vs_synthetic_ranking.py) | `np.random.default_rng(0)` | `0` | Reproducible horizontal jitter in the rank-agreement plot only — does not affect any metric value |

**Not seeded at all** (each run draws a fresh LHS/Sobol sample): the
`RandomSelector`/`SobolSelector`/`LatinHypercubeSelector` in
[`selector_random.py`](scenario_selection_methods/selector_random.py), and
the initial samples in
[`selector_nndv.py`](scenario_selection_methods/selector_nndv.py),
[`selector_gdnnas.py`](scenario_selection_methods/selector_gdnnas.py), and
[`selector_ipso.py`](scenario_selection_methods/selector_ipso.py). This is
intentional, not an oversight: Section 5.1 of the paper runs "ten
independent replications with varying random seeds" per method/space
combination specifically to characterize stochastic variability (reported as
mean ± std), so these selectors are expected to differ run-to-run.

**Practical implication**: re-running the benchmark reproduces the
*generated spaces* exactly (seeded), and reproduces the *initial LHS seed* of
GPR/ANN/IDW exactly, but reproduces the *aggregate statistics* (means/stds
across ten replications) rather than any single run's exact numbers for the
unseeded selectors.

## 3. Parameter Distributions

The synthetic criticality-space generation described in paper Sections
4.1–4.2 (Beta-distributed amplitudes, anisotropic weighting, etc.) is
implemented in
[`criticality_spaces/Spaces/spacegenerator.py`](criticality_spaces/Spaces/spacegenerator.py),
with the actual Beta(2, 5) sampling calls for hypercube width/value, ramp
length, and sinusoid length/amplitude. The *ranges* those Beta draws are
scaled into are configured per dimensionality in
[`criticality_spaces/Spaces/generation_config_files/`](criticality_spaces/Spaces/generation_config_files/)
(`config2D.json`, `config3D.json`, `config4D.json`, `config6D.json`,
`config8D.json`, `config10D.json`). These two files together are the
canonical, machine-readable source of the distributions described in the
paper.

## 4. Hardware Environment

Different components of the generation and evaluation pipeline were executed on heterogeneous hardware, depending on availability and computational requirements. In particular, certain parts of the scenario generation and preprocessing were performed on separate machines with varying CPU/GPU configurations.

However, to ensure comparability of performance metrics, all timing results reported in the accompanying Excel files were obtained on a single, consistent hardware setup: an NVIDIA RTX 2070 GPU and an AMD Ryzen 5 2600X CPU. Note that `execution_time_sec` (recorded by
every selector run, see `scenario_selection_methods/main.py`) is
machine-dependent and only meaningful as a *relative* comparison across
methods run on the same machine, not as an absolute figure.

## 5. Execution Commands

General-purpose entry points (no arguments needed):

```bash
# Minimal working example — build one space, sample, evaluate, visualize
cd criticality_spaces
python run_demo.py

# Structural realism descriptor comparison (Section 4.5, Figures X/Y)
cd criticality_spaces/Spaces/analysis
python structural_realism.py

# Real-vs-synthetic method-ranking comparison (Section 5.6, Figure 12)
cd scenario_selection_methods
python real_vs_synthetic_ranking.py
```

Full benchmark sweep, configured either by hand-editing the constants at the
top of `main.py`, or by passing one of the config files below to exactly
reproduce a specific paper table:

```bash
cd scenario_selection_methods
python main.py                                          # uses in-file constants
python main.py experiment_configs/table4_4d_extremum.json  # reproduces Table 4
```

### Paper artifact → configuration mapping

| Paper artifact | Command / config |
|---|---|
| Table 3 (2D extremum search, 100 samples) | `python main.py experiment_configs/table3_2d_extremum.json` | 
| Table 4 (4D extremum search, 300 samples) | `python main.py experiment_configs/table4_4d_extremum.json` | 
| Table 5 (2D surrogate reconstruction, 100 samples) | `python main.py experiment_configs/table5_2d_reconstruction.json` |
| Table 6 (3D surrogate reconstruction, 200 samples) | `python main.py experiment_configs/table6_3d_reconstruction.json` |
| Table 2 (6D discrepancy/entropy, 1000 samples) | `python main.py experiment_configs/table2_6d_coverage.json` |
| Figures 10/11 (boundary detection, NNDV `n_init=20` vs. GDNNAS `n_init=100`, 3000 samples, 2D/3D) | Not expressible via `main.py`'s current constants — `main.py`'s `evaluate_single_config` does not forward a per-selector `n_initial` argument. Follow the `N_INITIAL_OVERRIDES` pattern in [`real_vs_synthetic_ranking.py`](scenario_selection_methods/real_vs_synthetic_ranking.py) or change variables by hand in the files |
| Section 4.4/4.5, Figures X/Y (structural realism) | `python structural_realism.py` |
| Section 5.6, Figure 12 (real vs. synthetic ranking) | `python real_vs_synthetic_ranking.py` |

Selector name keys (case-sensitive in `factory.get_selector`, see
[`factory.py`](scenario_selection_methods/factory.py)): use the lowercase
forms `"random"`, `"sobol"`, `"lhs"`, `"idw"`, `"gpr"`, `"ipso"`, `"ann"`,
`"nndv"`, `"gdnnas"` — some of these are matched case-sensitively (`"gpr"`,
`"sobol"`, `"lhs"`, `"idw"`), so passing `"GPR"` as shown in an older README
snippet will silently fail to match and raise instead.

## 6. Availability of Benchmark Instances

- **1,230 pre-generated synthetic criticality spaces** (2D–10D, with/without
  noise): [`criticality_spaces/Spaces/generated_spaces/`](criticality_spaces/Spaces/generated_spaces/).
- **The filtered subset used in the paper's evaluation** (post
  diversity-filtering, Section 4.3): [`criticality_spaces/Spaces/test_cases/`](criticality_spaces/Spaces/test_cases/).
- **Empirical reference data** (TKMS and DLR simulation CSVs, Section 3):
  [`data/`](data/).

## 7. Availability of Reference Implementations

All nine SBSSM reference implementations
(Random/Sobol/LHS/IDW/GPR/ANN/IPSO/NNDV/GDNNAS) are in
[`scenario_selection_methods/`](scenario_selection_methods/), instantiable
via the [`factory.py`](scenario_selection_methods/factory.py) registry. The
`Space` class, criticality-function primitives, and metric suite are in
[`criticality_spaces/`](criticality_spaces/).

---

For a step-by-step walkthrough aimed at newcomers (rather than this
reference checklist), see [`GETTING_STARTED.md`](GETTING_STARTED.md).

# Spaces

Pre-generated synthetic criticality spaces used as benchmark test inputs, together
with the scripts that generate and curate them.

---

## Directory Structure

```
Spaces/
├── spacegenerator.py             — Generates and normalises criticality-space JSON files
├── space_comparison.py           — Clusters spaces and selects representative test cases
├── generation_config_files/      — JSON configuration files for each dimensionality
├── generated_spaces/             — Pre-generated spaces
├── analysis/                     — Structural-realism analysis (real vs. synthetic surfaces)
│   ├── structural_realism.py
│   └── results/                  — Generated descriptor CSVs/TeX/Markdown summaries
└── test_cases/
    └── 2D/
        ├── without_noise/        — Curated 2-D test cases (no noise primitive)
        └── with_noise/           — Same test cases with an additive Noise primitive
            └── vis.py            — Interactive 3-D surface viewer
```

The same `with_noise/`/`without_noise/` split under `test_cases/` repeats for every
generated dimensionality (`2D`, `3D`, `4D`, `6D`, `8D`, `10D`).

---

## JSON Space Format

Each file contains a single JSON object with a `"functions"` array. Every element
describes one primitive function that contributes additively to the criticality value:

```json
{
    "functions": [
        {
            "type": "Gaussian",
            "mean": [2.1, 5.4],
            "std_dev": [1.2, 0.8],
            "max_amplitude": 0.74,
            "active_dims": [0, 1]
        },
        {
            "type": "StaticHypercube",
            "dimensions": [[0.5, 3.2], [1.0, 4.5]],
            "static_value": 0.31,
            "active_dims": [0, 1]
        }
    ]
}
```

Supported primitive types: `Gaussian`, `StaticHypercube`, `Ramp`, `Sinus`, `Noise`.
The `active_dims` field lists which input dimensions each primitive acts on.
All spaces are normalised so that their maximum value equals 1.0.

---

## Generating Spaces

Edit the desired configuration file in `generation_config_files/` (e.g. `config6D.json`),
update `CONFIG_PATH` in `spacegenerator.py`, then run:

```bash
cd criticality_spaces/Spaces
python spacegenerator.py
```

Output files are written to `generated_spaces/<output_directory>/`.

---

## Curating Test Cases

After generation, `space_comparison.py` selects a diverse representative subset via
KMedoids clustering on combined spectral (FFT) and feature-distance matrices:

```bash
cd criticality_spaces/Spaces
python space_comparison.py
```

Selected medoid spaces are written to `test_cases/<dim>/without_noise/` and
`test_cases/<dim>/with_noise/` (an additive Noise primitive is appended for the
noisy variant).

---

## Visualising Test Cases

```bash
cd criticality_spaces/Spaces/test_cases/2D/with_noise
python vis.py
```

Renders an interactive 3-D surface plot for every JSON file in the current directory.
`vis.py` only has to exist in one folder — it globs `*.json` in its current working
directory, so it can be copied into any other `test_cases/<dim>/<variant>/` folder to
visualise that folder's spaces instead.

---

## Structural Realism Analysis

`analysis/structural_realism.py` computes structural descriptors (peak count,
multimodality, boundary complexity, etc.) for both real DLR-derived criticality
surfaces and the synthetic test-case spaces, then compares their distributions. This
produces the paper's structural-realism figures — quantitative
evidence that the synthetic spaces are structurally representative of real scenario
data.

```bash
cd criticality_spaces/Spaces/analysis
python structural_realism.py
```

Output: per-dimensionality (`_2D`/`_4D`) descriptor CSVs, TeX tables, and a Markdown
summary in `results/`, plus `structural_realism_boxplots_{2D,4D}.{pdf,png}` written
directly into `analysis/`.

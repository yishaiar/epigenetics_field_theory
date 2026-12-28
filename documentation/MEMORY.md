# Project Memory

- The staged workflow is implemented under `app/` and orchestrated by notebooks
  `01_cell_selection.ipynb` through `04_analysis.ipynb`.
- Current notebook workflow passes DataFrames and CSV artifacts between stages;
  preserve row and marker alignment, explicit schemas, and CSVs without an
  implicit index unless an artifact contract requires one.
- Raw inputs are local under `raw_data/`; generated outputs belong under
  `results/experiment_<ddmmyy>/`.
- `main1.ipynb` is the source reference. Do not modify or delete it.
- Research documents can describe planned methods. Confirm implementation in
  current code and tests before describing a method as implemented.

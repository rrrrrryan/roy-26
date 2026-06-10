# Customer Churn Paper Reproduction

This repository contains a reproducible pipeline for the supplied paper:

`paper/Customer_Churn_Prediction_on_Structured_Data_Using_FT-Transformer_and_Stacking_Ensembles.pdf`

The canonical dataset is `data/Churn_Modelling.csv`; `data/archive.zip` contains the same CSV and is used only as a provenance check.

## Environment

```bash
python3 -m pip install -r requirements.txt
```

## Run

Core paper protocol, including 5-fold cross-validation across seeds `42,123,456,789,1011`.
The high-cost ablation grids are reconstructed from the paper in this profile and flagged as such in the manifest:

```bash
python3 run_reproduction.py --profile standard
```

Exhaustive reproduction profile, including the full repeated-CV ablation and sensitivity grids:

```bash
python3 run_reproduction.py --profile full
```

Fast smoke test for code validation:

```bash
python3 run_reproduction.py --profile smoke --output-dir outputs/smoke
```

Outputs are written to the chosen output directory. The main files are:

- `reproduction_report.md`: headline comparison, assumptions, discrepancies, and environment.
- `tables/`: regenerated Tables 1-20 in CSV and Markdown.
- `figures/`: regenerated Figures 1-9 as PNG files.
- `computed/`: out-of-fold predictions, per-fold metrics, coefficients, and auxiliary diagnostics.
- `artifact_manifest.csv`: source type for every table and figure.

## Important Reproduction Assumptions

The paper is not fully executable as written. The pipeline logs these assumptions in the generated report:

- FT-Transformer uses native categorical embeddings for `Geography` and `Gender`; sklearn/tree baselines use the paper's one-hot representation.
- Stacked metrics are computed from out-of-fold base predictions and a logistic-regression meta-learner fit on those OOF predictions, matching the paper's described stacking procedure. This is not a strictly nested meta-learner evaluation.
- Heavy ablation tables are computed with the complete 5x5 protocol only in `--profile full`. The `standard` profile computes the headline 5x5 results and reconstructs high-cost ablation tables from the paper, clearly marking them in the manifest.
- Reported paper values are reconstructed into parallel tables so computed outputs can be compared against them directly.

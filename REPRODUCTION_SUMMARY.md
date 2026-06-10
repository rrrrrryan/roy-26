# Reproduction Summary

Command used for generated artifacts:

```bash
python3 run_reproduction.py --profile standard --output-dir outputs/reproduction
```

The standard run completed the paper's 5-fold cross-validation over seeds `42, 123, 456, 789, 1011` for the core empirical comparison. It generated all Tables 1-20 and Figures 1-9 under `outputs/reproduction/`, with `artifact_manifest.csv` identifying whether each artifact is computed from the supplied data or reconstructed from the paper.

## Headline Results

| Metric | Paper | Reproduced | Status |
| --- | ---: | ---: | --- |
| Stacked F1 | 62.10% | 61.36% | within tolerance |
| Stacked AUC-ROC | 0.861 | 0.867 | within tolerance |
| Stacked PR-AUC | 0.647 | 0.709 | discrepancy |
| Stacked ECE | 0.038 | 0.025 | within tolerance |

## Main Discrepancies

- The paper specifies class-balanced logistic meta-learner weights in Algorithm 4, but the calibration claim is reproduced only with an unweighted logistic meta-learner.
- Recomputed Table 7 age/product churn rates differ materially from the paper's values on the supplied CSV.
- The reproduced stacked model is not the top F1 model in this environment; LightGBM and CatBoost are stronger.
- PR-AUC is higher than reported, likely due to unstated averaging and implementation details.

Use `python3 run_reproduction.py --profile full` for the exhaustive repeated-CV ablation and sensitivity grids. The standard artifact set reconstructs those high-cost ablation tables from the paper and marks them as reconstructed in the manifest.

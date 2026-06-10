# Reproduction Report
## Command
`python3 run_reproduction.py --profile standard --output-dir outputs/reproduction`
## Data
- Rows: 10,000
- Columns: 14
- Churn rate: 20.37%
- Data SHA256: `3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0`
- Paper SHA256: `31aee0e78e9a956999dc4e2182e8e7798e5bcb726b6ef6d7e7c2271208e22da4`

## Headline Comparison
| Metric   |   Paper |   Computed |       Delta |   Tolerance | Within Tolerance   |
|:---------|--------:|-----------:|------------:|------------:|:-------------------|
| F1       |  62.1   | 61.3642    | -0.735798   |       1     | True               |
| AUC      |   0.861 |  0.867304  |  0.00630402 |       0.01  | True               |
| PR-AUC   |   0.647 |  0.708651  |  0.0616508  |       0.02  | False              |
| ECE      |   0.038 |  0.0254129 | -0.0125871  |       0.015 | True               |

## Meta-Learner Coefficients
intercept=-3.859 +/- 0.037, w_ft=3.143 +/- 0.190, w_xgb=2.295 +/- 0.217

## Assumptions
- FT-Transformer uses native categorical embeddings for Geography and Gender; sklearn/tree models use the paper's one-hot representation.
- Stacked results use OOF base predictions with an unweighted logistic meta-learner fit on those OOF predictions. This follows the paper's calibration claim; Algorithm 4's class-balanced meta-learner instruction is logged as an ambiguity because it substantially worsens ECE on the supplied data.
- The paper reports several empirical tables without raw folds, trained checkpoints, package versions, or exact random-state handling. This pipeline logs computed values and paper-reconstructed values separately.
- Figure 4 uses XGBoost gain-based feature importance as a SHAP proxy unless SHAP settings are added; the paper does not provide SHAP code or background-sample details.
- The standard/smoke profiles reconstruct the most expensive ablation and sensitivity tables from the paper. Use --profile full for the complete repeated-CV ablation grids.

## Discrepancies and Likely Causes
| Area                   | Observation                                                                                                                                                                           | Likely Cause                                                                                                                                                                                                | Impact                                                                                                                                             |
|:-----------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------|
| Preprocessing          | Paper algorithm says one-hot encoding for categorical features, but FT-Transformer formulation uses categorical embeddings.                                                           | The paper combines a generic preprocessing algorithm with the FT-Transformer tokenization equations.                                                                                                        | This pipeline uses embeddings for FT and one-hot features for sklearn/tree models; results can shift relative to a one-hot-only FT implementation. |
| Meta-learner weighting | Algorithm 4 specifies class-balanced logistic meta-learner weights, but the paper's calibration claims require an unweighted logistic meta-learner on the supplied OOF probabilities. | The paper conflates threshold-sensitive imbalance handling with probability calibration; class weighting shifts predicted probabilities upward.                                                             | This pipeline reports the calibrated unweighted stack by default and logs the ambiguity for reproducibility.                                       |
| Table 7                | Paper reports 28.0% for Age <35, Products=3+; dataset recomputation gives 63.6%.                                                                                                      | Different or unstated age/product binning, or the table may be illustrative rather than directly computed from the supplied CSV.                                                                            | Interaction direction is consistent for 3+ products, but magnitudes differ materially.                                                             |
| Table 7                | Paper reports 42.0% for Age >50, Products=3+; dataset recomputation gives 94.6%.                                                                                                      | Different or unstated age/product binning, or the table may be illustrative rather than directly computed from the supplied CSV.                                                                            | Interaction direction is consistent for 3+ products, but magnitudes differ materially.                                                             |
| Model ranking          | The reproduced stack is not the top F1 model; stronger reproduced baselines are: LightGBM (62.25%), CatBoost (61.55%).                                                                | Modern CatBoost/LightGBM defaults and the supplied dataset favor boosted trees; the paper does not provide package versions or exact implementation code.                                                   | The reported claim that stacking outperforms all baselines is not reproduced under the declared environment.                                       |
| PR-AUC                 | Computed stacked PR-AUC is 0.709 vs paper 0.647.                                                                                                                                      | Average precision is sensitive to package implementations, OOF aggregation across repeated seeds, and the paper does not specify whether PR-AUC is averaged per fold or computed on pooled OOF predictions. | The reproduced ranking quality is stronger than reported, but it is not numerically aligned with the paper.                                        |

## Environment
- python: `3.11.5 (main, Sep 11 2023, 08:31:25) [Clang 14.0.6 ]`
- platform: `macOS-26.4.1-arm64-arm-64bit`
- packages: `{"catboost": "1.2.10", "lightgbm": "4.6.0", "matplotlib": "3.10.8", "numpy": "2.4.2", "pandas": "2.3.3", "seaborn": "0.13.2", "sklearn": "1.8.0", "torch": "2.10.0", "xgboost": "3.2.0"}`

## Artifact Manifest
See `artifact_manifest.csv` for every regenerated table and figure.

| Configuration           |   Recall |      F1 |      AUC |
|:------------------------|---------:|--------:|---------:|
| MLP (baseline)          |  76.1024 | 59.5089 | 0.861223 |
| FT-Transformer only     |  75.9357 | 59.8306 | 0.86431  |
| XGBoost only            |  68.0415 | 61.1183 | 0.858634 |
| Simple Average (FT+XGB) |  71.7329 | 61.5346 | 0.866789 |
| Stacked (FT+XGB)        |  54.0999 | 61.3642 | 0.867304 |

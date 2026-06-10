| Component        | Parameter               | Value               |
|:-----------------|:------------------------|:--------------------|
| FT-Transformer   | Transformer layers      | 4                   |
| FT-Transformer   | Attention heads         | 8                   |
| FT-Transformer   | Embedding dimension     | 32                  |
| FT-Transformer   | FFN expansion factor    | 4                   |
| FT-Transformer   | Dropout rate            | 0.1                 |
| FT-Transformer   | Optimizer               | Adam                |
| FT-Transformer   | Learning rate           | 1e-3                |
| FT-Transformer   | Batch size              | 256                 |
| FT-Transformer   | Early stopping patience | 10 epochs           |
| XGBoost          | Number of trees         | 300                 |
| XGBoost          | Max depth               | 6                   |
| XGBoost          | Learning rate           | 0.05                |
| XGBoost          | Subsample               | 0.8                 |
| XGBoost          | Column subsample        | 0.8                 |
| XGBoost          | L2 regularization       | 1.0                 |
| XGBoost          | scale_pos_weight        | ~3.9                |
| XGBoost          | Early stopping rounds   | 50                  |
| LightGBM         | num_leaves              | 31                  |
| LightGBM         | learning_rate           | 0.05                |
| LightGBM         | feature_fraction        | 0.8                 |
| LightGBM         | scale_pos_weight        | 3.9                 |
| CatBoost         | depth                   | 6                   |
| CatBoost         | learning_rate           | 0.05                |
| CatBoost         | l2_leaf_reg             | 3.0                 |
| CatBoost         | scale_pos_weight        | 3.9                 |
| Meta-Learner     | Type                    | Logistic Regression |
| Meta-Learner     | Regularization          | L2 (C=1.0)          |
| Cross-Validation | Folds                   | 5                   |
| Cross-Validation | Random seeds            | 5                   |
| Cross-Validation | Stratification          | Yes                 |

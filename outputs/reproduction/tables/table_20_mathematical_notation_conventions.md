| Symbol   | Description                                  |
|:---------|:---------------------------------------------|
| X        | Input feature space                          |
| B        | Mini-batch of training samples               |
| N        | Number of samples                            |
| m        | Number of features                           |
| n        | Sequence length after CLS prepending (n=m+1) |
| d        | Embedding dimension                          |
| dk       | Dimension per attention head                 |
| L        | Number of transformer layers                 |
| H        | Number of attention heads                    |
| T        | Number of trees in XGBoost ensemble          |
| J        | Number of leaves per tree                    |
| K        | Number of cross-validation folds             |
| M        | Number of base models in ensemble            |
| x(i)     | Feature vector for sample i                  |
| xj(i)    | Scalar value of feature j for sample i       |
| y(i)     | Binary label for sample i                    |
| p_hat(i) | Predicted probability for sample i           |
| y_hat(i) | Predicted class label for sample i           |

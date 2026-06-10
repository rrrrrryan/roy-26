| Study                         |   Year | Method               | Domain                          | Best Metric         | Limitation           |
|:------------------------------|-------:|:---------------------|:--------------------------------|:--------------------|:---------------------|
| Neslin et al. [2]             |   2006 | Logistic Regression  | Subscription services           | AUC 0.72            | Linear assumptions   |
| Verbeke et al. [12]           |   2011 | Rule Induction       | Financial services              | AUC 0.78            | Limited interactions |
| Burez & Van den Poel [3]      |   2009 | Random Forest        | Subscription services           | AUC 0.82            | No deep learning     |
| Verbeke et al. [13]           |   2012 | SVM + Rule Induction | Telecom churn                   | AUC 0.80            | No deep learning     |
| Baesens [14]                  |   2014 | Ensemble Methods     | Financial services              | Varies              | Conceptual framework |
| Xu et al. [9]                 |   2021 | XGBoost + Stacking   | Subscription services           | Acc 98%             | Accuracy misleading  |
| Gorishniy et al. [5]          |   2021 | FT-Transformer       | Cross-domain tabular            | Varies              | No ensemble          |
| Huang et al. [7]              |   2020 | TabTransformer       | Cross-domain tabular            | Varies              | Categorical only     |
| Ahmad et al. [10]             |   2023 | Hybrid Stacking      | Customer churn                  | AUC 0.986           | Synthetic balancing  |
| Usman-Hamza et al. [11]       |   2024 | Multi-layer Stacking | Telecom churn                   | F1 0.972, AUC 0.989 | SMOTE-dependent      |
| Warnakulaarachchi et al. [15] |   2025 | Deep Ensemble        | Banking churn                   | Acc 87.95%          | Different dataset    |
| This Work                     |   2025 | FT-Trans + XGBoost   | Banking / eCommerce / Insurance | F1 62.1%, AUC 0.861 | Single dataset       |

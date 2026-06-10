| Condition                 | Recommended Approach                    |
|:--------------------------|:----------------------------------------|
| m > 100 features          | Feature selection or tree ensembles     |
| < 5% minority class       | Sampling or anomaly detection           |
| Pure categorical data     | TabTransformer [7]                      |
| n < 2,000 samples         | Gradient boosting models only           |
| Strong temporal structure | LSTM/GRU or time-series modeling        |
| < 10ms inference latency  | Gradient boosting or precomputed scores |

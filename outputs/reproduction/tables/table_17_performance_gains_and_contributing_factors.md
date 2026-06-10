| Comparison           | Delta F1   | Effect                 | Mechanism                               | Evidence                                                             |
|:---------------------|:-----------|:-----------------------|:----------------------------------------|:---------------------------------------------------------------------|
| FT-Trans vs MLP      | +2.27      | Attention interactions | Context weighting; cross-type embedding | Age x Products=0.18; 42% vs 12%; stable across 5x5 CV                |
| Ensemble vs FT-Trans | +1.10      | Independent errors     | Meta-learner on non-overlapping regions | rho=0.62; 1,023 single-correct; 89.1% corrected; wFT=0.89, wXGB=0.78 |
| Threshold Range      | F1>60      | Operating stability    | Threshold robustness                    | Works for thresholds [0.4-0.7]                                       |

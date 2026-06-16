# Model Evaluation Analysis

The Iris dataset was split with `test_size=0.2` and `random_state=42`, giving 120 training samples and 30 testing samples. The evaluation uses the held-out test set only, so the reported metrics do not reuse training data.

The selected best model is **KNN**. Its test metrics are Accuracy=1.0000, Precision=1.0000, Recall=1.0000, and F1-score=1.0000. The confusion matrix contains 30 test samples, with 30 correct predictions and 0 errors.

## Per-class Result

- setosa: 10/10 samples classified correctly.
- versicolor: 9/9 samples classified correctly.
- virginica: 11/11 samples classified correctly.

Because Iris is a small and clean teaching dataset, a perfect score on one fixed split should be interpreted carefully. Cross-validation or repeated splits would provide a stronger estimate of generalization.

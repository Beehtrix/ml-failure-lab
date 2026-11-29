from ml_failure_lab.cases import (
    different_comparison_records,
    feature_selection,
    future_period_split,
    future_rolling_feature,
    group_leakage,
    minority_recall,
    numeric_feature_order,
    resampled_test_population,
    source_image_split,
    test_scaler_refit,
    unequal_batch_metrics,
)

CASES = {
    "group-leakage": group_leakage,
    "feature-selection": feature_selection,
    "minority-recall": minority_recall,
    "source-image-split": source_image_split,
    "different-comparison-records": different_comparison_records,
    "resampled-test-population": resampled_test_population,
    "unequal-batch-metrics": unequal_batch_metrics,
    "numeric-feature-order": numeric_feature_order,
    "future-rolling-feature": future_rolling_feature,
    "test-scaler-refit": test_scaler_refit,
    "future-period-split": future_period_split,
}

from ml_failure_lab.cases import (
    different_comparison_records,
    feature_selection,
    future_period_split,
    future_rolling_feature,
    group_leakage,
    minority_recall,
    numeric_feature_order,
    source_image_split,
    test_scaler_refit,
    unequal_batch_metrics,
    validation_target_encoding,
)

CASES = {
    "group-leakage": group_leakage,
    "feature-selection": feature_selection,
    "validation-target-encoding": validation_target_encoding,
    "minority-recall": minority_recall,
    "source-image-split": source_image_split,
    "different-comparison-records": different_comparison_records,
    "unequal-batch-metrics": unequal_batch_metrics,
    "numeric-feature-order": numeric_feature_order,
    "future-rolling-feature": future_rolling_feature,
    "test-scaler-refit": test_scaler_refit,
    "future-period-split": future_period_split,
}

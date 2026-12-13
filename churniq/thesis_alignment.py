"""Describe the supplied REES46 labels without redefining the outcome."""

PROJECT_TITLE = "Explainable Customer Churn Prediction in E-Commerce Using XGBoost and SHAP"

THESIS_CHURN_DEFINITION = (
    "Chapter 4, Section 4.2 uses the supplied target_event labels. "
    "Class 1 represents churn and class 0 represents non-churn."
)
MODEL_CHURN_DEFINITION = "Legacy training metadata describes no purchase in four weeks."

CHURN_PROXY_NOTE = (
    "Higher scores mean a closer match to past records labelled as churn. "
    "A score of 80 out of 100 does not mean an 80% chance of leaving."
)
TARGET_RECONCILIATION_NOTE = (
    "The study uses target_event as supplied (1 = churn, 0 = non-churn). "
    "The training code describes a four-week purchase window. Verify the original "
    "label construction before interpreting the score as a specific period of inactivity."
)


def model_artifact_label(model_path: str) -> str:
    """Explain which locally stored research model is being shown."""
    if model_path.endswith("churniq_full_candidate.joblib"):
        return "Full candidate: tuned XGBoost (thesis experiment)"
    if model_path.endswith("churniq_rees46.joblib"):
        return "Earlier demonstration model (fast training experiment)"
    return "Unknown model artifact"

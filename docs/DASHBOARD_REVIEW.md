# CHURNIQ dashboard and Chapter 4

Section 4.2 uses the supplied target_event labels (1 churn, 0 non-churn).
Legacy four-week field names do not establish how the original labels were constructed.
Verify that window against the source before making a timed claim.

## Reproduce the five screens in Section 4.9

Use the local full candidate and the historical Chapter 4 sample. Neither file is published here.
Start a fresh session with the default 0.50 flag threshold.

| Figure | Screen | What to capture after the redesign |
| --- | --- | --- |
| 4.7 | Home | Full tuned XGBoost status and the two starting options |
| 4.8 | Predict | Choose Try the example on Home. Capture ranked results and their historical source. |
| 4.9 | Customers | Open the full list with filters at their defaults. Check 200 records. |
| 4.10 | Explain | Explain the top record. Check 99.4/100 and Needs attention. |
| 4.11 | Actions | Open the planner. Verify the selected record and suggested manual review. |

Refresh these figures together if the report describes this build. Redact identifiers consistently.
Table 4.16 describes the original demonstration. Distinguish later functional checks from the original evidence.
No participant usability study or campaign outcome was measured in this review.

## Reading the results

The full candidate test results were 85.62% accuracy, 0.7636 F1 and 0.9035 ROC-AUC.
The 200-record demonstration is separate from the test metrics. A record is a customer-period observation.
The flag uses the threshold applied at scoring. Review priorities use 40 and 70 on the 100-point scale.
SHAP explains model contributions. The sample chart uses the first 200 available rows at most.
Order history is a separate descriptive tool. It does not score ordinary transaction exports.

# CHURNIQ dashboard and Chapter 4

Section 4.2 uses the supplied target_event labels (1 churn, 0 non-churn).
Legacy four-week field names do not establish how the original labels were constructed.
Verify that window against the source before making a timed claim.

## Reproduce the five screens in Section 4.9

Use the local full candidate and the historical Chapter 4 sample. Neither file is published here.
Keep the default 0.50 flag threshold. Under Switch dataset select Chapter 4 demo · 200 before reproducing Figures 4.7–4.11.

| Figure | Screen | What to capture after the redesign |
| --- | --- | --- |
| 4.7 | Overview | Full tuned XGBoost status, historical source, risk distribution and review priorities |
| 4.8 | Predict | Open Predict and collapse Choose data. Capture ranked results and their historical source. |
| 4.9 | Customers | Open the full list with filters at their defaults. Check 200 records. |
| 4.10 | Explain | Explain the top record. Check 99.4/100 and Needs attention. |
| 4.11 | Actions | Open the planner. Verify the selected record and suggested manual review. |

## Scope of the expanded dashboard

With the full model and local archive, Overview defaults to time_step 0.
That period has one row per customer (21,605 IDs). All historical records
includes 112,610 customer-period observations across steps 0–6, with repeated IDs.
These views include training observations and cannot establish test performance.
The separate Chapter 4 demo uses the original 200 held-out records.
If the archive is missing, the dashboard can still use the installed sample or a compatible upload.

Local SHAP explains one selected observation. Global SHAP computes the mean
absolute contribution per feature across every selected row in batches.
Each row has equal weight, so customers with more periods contribute more in the archive view.
Only the top ten features are charted. The detailed table contains all selected features.

Marketing actions distinguishes a model flag from the historical target_event label.
The latter is joined after scoring and only for the known local archive.
Check later purchases, service issues and consent before acting on any record.
The system does not send messages or establish retention effectiveness.
Use the latest period for a single review per customer. Uploaded data remains session-based.

Refresh these figures together if the report describes this build. Redact identifiers consistently.
Table 4.16 describes the original demonstration. Distinguish later functional checks from the original evidence.
No participant usability study or campaign outcome was measured in this review.

## Reading the results

The full candidate test results were 85.62% accuracy, 0.7636 F1 and 0.9035 ROC-AUC.
The 200-record demonstration is separate from the test metrics. A record is a customer-period observation.
The flag uses the threshold applied at scoring. Review priorities use 40 and 70 on the 100-point scale.
SHAP explains model contributions. The sample chart uses the first 200 available rows at most.
Order history is a separate descriptive tool. It does not score ordinary transaction exports.

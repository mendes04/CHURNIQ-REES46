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

## Language and marketing tools

Language / Bahasa switches the display between English and Bahasa Melayu.
The model, feature identifiers, customer IDs and raw input remain unchanged.
The campaign planner is an interactive extension to the original demonstration.
It selects at most one record per ID before filtering, using the latest REES46
period or the highest score if there is no period. The simulated cost is the
shortlisted count multiplied by the entered RM cost per contact. This is a planning
estimate only. Neither the model threshold nor the predicted scores change.

Follow-ups and saved notes last for the active session and analysis only.
Export the list before refreshing or replacing the data. No communication is sent.
No conversion, retention uplift or usability outcome has been measured here.

## Profile and SHAP extension

Use Profile & SHAP or the Overview shortcuts. Search by ID and choose the period.
The original individual explanation remains under Local SHAP. The new views extend
the demonstration in Section 4.9. They do not change the training or evaluation workflow.

- Timeline replays available historical periods for one REES46 ID, oldest first.
  P0 is newest. No trend is inferred from a single row. The timeline uses the local
  archive only when the active data came from that archive. The demonstration and
  arbitrary uploads cannot establish the same verified time order.
- Compare aligns both records by selected model feature and, where known, period.
  The chart shows the six largest absolute differences between signed SHAP values.
  The table contains all contributions in log-odds.
- Recommendations use the strongest supported positive SHAP signal for a review
  prompt, excluding latent factors. Lower-priority customers retain monitoring advice.
  The suggested action requires verification of real behaviour and permission.
- What if uses pairs of recent monthly visit and purchase counts observed in the
  active selection and the same period where known. The first matching row supplies
  the related session, purchase, value, transaction, basket, view and click fields.
  Calendar and other inputs stay fixed. Choosing the original pair restores the
  original record. The model scores a copy using its existing fitted preprocessing.
  A hybrid record may be unrealistic. Differences describe sensitivity to a group
  of inputs, not the isolated effect of the two counts or an intervention.

Separate this extension from the original 200-row demonstration in reporting.
Record fresh functional checks before adding figures. No retraining or new
model performance, causal, campaign-effectiveness or usability claims follow.

"""CHURNIQ: readable customer-retention workspace with separate research tools.

Audience: e-commerce owners and retention teams, not only machine-learning researchers.
Predictions use the same saved, uncalibrated model as the existing research prototype.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from churniq import planner, profile
from churniq.language import MS, translate as tr, table

from churniq.business import (
    WIN_BACK, display_predictions,
    display_priority,
    churn_overview,
    recommended_actions_for_customers,
    OVERALL_RETENTION_ACTIONS,
    readable_effect,
    readable_feature,
    suggested_review_action,
    suggested_review_checks,
)
from churniq.data import load_csv
from churniq.explain import explain, global_importance, top_local
from churniq.model import load, predict
from churniq.store_orders import suggest_order_columns, summarize_orders
from churniq.order_readiness import canonical_orders, assess_prediction_readiness
from churniq.ui import CSS, hero, section, cards, guide, distribution, review_table, signal_bars
from churniq.thesis_alignment import (
    PROJECT_TITLE, CHURN_PROXY_NOTE, TARGET_RECONCILIATION_NOTE,
    THESIS_CHURN_DEFINITION, MODEL_CHURN_DEFINITION, model_artifact_label,
)


ROOT = Path(__file__).parent
FULL_MODEL_PATH = ROOT / "artifacts" / "churniq_full_candidate.joblib"
DEMO_MODEL_PATH = ROOT / "artifacts" / "churniq_rees46.joblib"
MODEL_PATH = FULL_MODEL_PATH if FULL_MODEL_PATH.exists() else DEMO_MODEL_PATH
SAMPLE_PATH = (
    ROOT / "data" / "sample" / "rees46_chapter4_holdout.csv"
    if MODEL_PATH == FULL_MODEL_PATH else
    ROOT / "data" / "sample" / "rees46_heldout_cohort.csv"
)
CALIBRATION_PATH = ROOT / "data" / "reports" / "rees46_calibration_full.json"
TEMPORAL_PATH = ROOT / "data" / "reports" / "rees46_temporal_full.json"

st.set_page_config(page_title="CHURNIQ | Explainable Customer Churn Prediction", page_icon="🛍️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown("""
<style>
[data-testid=stSidebar] [data-testid=stSidebarUserContent]{padding:0 .15rem 1rem!important}
[data-testid=stSidebar] [role=radiogroup]{padding:0;background:transparent;border:none;gap:2px;box-shadow:none}
[data-testid=stSidebar] [role=radiogroup] label{padding:5px 9px;border-radius:10px}
[data-testid=stSidebar] .cq-brand-caption{margin:2px 0 8px}
@media(max-width:1110px) and (min-width:768px){
 [data-testid=stSidebar]:not([aria-expanded=false]){max-width:264px!important;min-width:264px!important}
}
[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.55rem}
[data-testid=stSidebar] .cq-brand{padding:0 10px 10px}
[data-testid=stSidebar] .st-key-language{border-top:1px solid #bad9ff24;padding-top:.75rem}
[data-testid=stSidebar] .st-key-language [data-baseweb=select]>div,
[data-testid=stSidebar] details{background:#11213299;border:1px solid #bad9ff24;border-radius:10px}
[data-testid=stSidebar] .st-key-language [data-baseweb=select]>div:focus-within{border-color:var(--mint)}
@media(max-height:760px){
 [data-testid=stSidebar] [role=radiogroup] label{padding-block:4px}
 [data-testid=stSidebar] [data-testid=stSidebarHeader]{height:2.5rem;padding-block:0}
}
</style>
""", unsafe_allow_html=True)


def model_bundle():
    if "model_bundle" not in st.session_state:
        try:
            st.session_state.model_bundle = load(MODEL_PATH) if MODEL_PATH.exists() else None
        except Exception as error:
            st.session_state.model_bundle = None
            st.error(tr('The saved prediction model could not be opened: {0}').format(f'{error}'))
    return st.session_state.model_bundle


def session_predictions():
    return st.session_state.get("predictions"), st.session_state.get("customers")


def predictions_or_help():
    predictions, customers = session_predictions()
    if predictions is None:
        st.info(
            tr("No customers have been analysed in this session. "
            "Start with the historical example or upload a prepared activity file.")
        )
        st.button(tr("Go to Predict →"), on_click=go_to, args=("Check Customers",))
    return predictions, customers


def risk_note():
    st.caption(b(CHURN_PROXY_NOTE, "Skor tinggi menunjukkan persamaan dengan rekod kehilangan pelanggan. Skor 80 daripada 100 tidak bermakna kebarangkalian 80%."))
    with st.expander(tr("How do I read the results?")):
        cutoff = st.session_state.get("applied_threshold", 0.5)
        st.write(tr('**Flagged** means the score reached {0} out of 100 in this analysis.').format(f'{cutoff * 100:g}'))
        st.write(tr("**Priority** helps you decide where to start. Review scores from 70 first, monitor scores from 40 to below 70, and give lower scores less urgency."))
        st.write(tr("**Records** are snapshots of customer activity. One person can have several records."))


def title_block(eyebrow, title, description):
    st.html(hero(eyebrow, title, description))


def section_block(title, description=""):
    st.markdown(section(title, description), unsafe_allow_html=True)


def card_grid(items, columns=3, metric=False):
    items = [{k: tr(v) if k in ("label", "description") else v for k, v in item.items()} for item in items]
    st.markdown(cards(items, columns=columns, metric=metric), unsafe_allow_html=True)


def helpful_note(title, description):
    st.markdown(guide(title, description), unsafe_allow_html=True)


def feature_label(name):
    base, sep, suffix = name.partition(" (")
    if ms and sep:
        suffix = suffix.replace("variation", "variasi").replace("previous period", "tempoh lalu").replace("average", "purata").replace("maximum", "maksimum")
    return tr(base) + sep + suffix


def signal_labels(features):
    """Keep distinct SHAP inputs separate when plain names coincide."""
    labels = features.map(readable_feature).map(feature_label)
    repeated = labels.duplicated(keep=False)
    qualified = labels.where(~repeated, labels + " · " + features.str.rsplit("_", n=1).str[-1])
    return qualified.where(~qualified.duplicated(keep=False), features)


def show_customer_table(result, limit=None):
    view = display_predictions(result)
    view = view.sort_values("Risk score", ascending=False)
    st.dataframe(table(view.head(limit) if limit else view), use_container_width=True, hide_index=True)
    return view


def go_to(page_name, customer_index=None, profile_view="shap"):
    st.session_state["navigation_page"] = page_name
    if page_name == "Why Customers Are Flagged":
        st.session_state["profile_view"] = profile_view
    if customer_index is not None:
        st.session_state["focused_customer_idx"] = int(customer_index)


def run_customer_predictions(data, source_label, identifier=None, historical=False):
    missing = [field for field in bundle["features"] if field not in data.columns]
    if missing:
        st.error(
            tr('This file is missing {0} customer-behaviour fields required by the current model. A simple order export is not supported yet. Please use the prepared REES46 example or the same feature format used in training.').format(f'{len(missing)}')
        )
        with st.expander(tr("View missing field names (technical)")):
            st.write(missing)
        return False
    try:
        result = predict(
            bundle, data,
            threshold=float(st.session_state.get("decision_threshold", 0.5)),
            id_column=identifier,
        )
        if historical:
            result["period"] = data["time_step"].to_numpy()
            result["observed_churn"] = data["target_event"].to_numpy()
        for field in ("followups", "task_customer", "plan_limit", "plan_range", "plan_cost", "profile_view", "peer_search"):
            st.session_state.pop(field, None)
        st.session_state.pop("global_shap", None)
        st.session_state.customers = data if isinstance(data.index, pd.RangeIndex) and data.index.start == 0 else data.reset_index(drop=True)
        st.session_state.predictions = result
        st.session_state.prediction_source = source_label
        st.session_state.applied_threshold = float(st.session_state.get("decision_threshold", 0.5))
        st.session_state.focused_customer_idx = int(result["predicted_no_purchase_risk"].argmax())
        return True
    except Exception as error:
        st.error(tr('Unable to analyse this file: {0}').format(f'{error}'))
        return False


def analyse_example(open_results=True):
    try:
        sample = load_csv(SAMPLE_PATH)
        if run_customer_predictions(sample, "REES46 historical example", "user_id") and open_results:
            go_to("Check Customers")
            st.session_state.example_ready = True
    except Exception as error:
        st.error(tr('Could not read the example: {0}').format(f'{error}'))


HISTORY = ROOT / "data" / "raw" / "rees46.csv"


@st.cache_data(max_entries=1, show_spinner=False)
def historical_rows(path, modified, latest):
    # REES46 step zero is the newest period. Never infer ordering from file position.
    chunks = pd.read_csv(path, chunksize=8192)
    data = pd.concat((chunk.loc[chunk.time_step.eq(0)] if latest else chunk
                      for chunk in chunks), ignore_index=True)
    if data.empty or data.duplicated(["user_id", "time_step"]).any():
        raise ValueError("Expected a unique record per customer and period.")
    return data


def load_history(latest=True):
    try:
        with st.spinner(tr("Scoring historical customer activity…")):
            data = historical_rows(HISTORY, HISTORY.stat().st_mtime_ns, latest)
            source = "REES46 · latest historical period" if latest else "REES46 · all historical periods"
            return run_customer_predictions(data, source, "user_id", historical=True)
    except Exception as error:
        st.error(tr('Historical data unavailable: {0}').format(f'{error}'))
        return False


def record_label(result, idx):
    row = result.iloc[idx]
    period = f" · period {row['period']}" if "period" in result else f" · row {idx+1}"
    if ms:
        period = period.replace("period", "tempoh").replace("row", "baris")
    return f"{row['customer_id']}{period} · {row['predicted_no_purchase_risk_pct']:.1f}/100"


ms = st.session_state.get("language") == "Bahasa Melayu"


def b(en, malay):
    return malay if ms else en


bundle = model_bundle()
history_available = bundle is not None and MODEL_PATH == FULL_MODEL_PATH and HISTORY.exists()
if "workspace_started" not in st.session_state:
    st.session_state.workspace_started = True
    if session_predictions()[0] is None:
        if history_available:
            load_history()
        elif bundle is not None and SAMPLE_PATH.exists():
            analyse_example(open_results=False)

st.sidebar.markdown(
    '<div class="cq-brand"><div class="cq-brand-title">CHURN<span>IQ</span></div>'
    f'<div class="cq-brand-caption">{tr("CUSTOMER RETENTION")}</div></div>',
    unsafe_allow_html=True,
)
def option_label(value):
    return MS.get(value, value) if ms else value


def nav_label(label):
    icon, _, text = label.partition("  ")
    if text == "Local SHAP":
        return icon + "  " + b("Profile & SHAP", "Profil dan SHAP")
    return icon + "  " + option_label(text)


page = st.sidebar.radio(
    tr("Menu"),
    [
        "Business Home",
        "Check Customers",
        "Customer List",
        "Why Customers Are Flagged",
        "Global insights",
        "Follow-up Planner",
        "Campaign planner",
        "Store Orders (Preview)",
        "Research Lab",
        "Settings",
    ],
    key="navigation_page",
    width="stretch",
    label_visibility="collapsed",
    format_func=lambda name: nav_label({
        "Business Home": ":material/dashboard:  Overview",
        "Check Customers": ":material/upload_file:  Data & predictions",
        "Customer List": ":material/group:  Customers",
        "Why Customers Are Flagged": ":material/person_search:  Local SHAP",
        "Global insights": ":material/bar_chart:  Global SHAP",
        "Follow-up Planner": ":material/checklist:  Marketing actions",
        "Store Orders (Preview)": ":material/receipt_long:  Order history",
        "Research Lab": ":material/science:  Model results",
        "Campaign planner": ":material/tune:  Campaign planner",
        "Settings": ":material/settings:  Settings",
    }.get(name, name)),
)
st.sidebar.selectbox(
    "Language / Bahasa", ["English", "Bahasa Melayu"], key="language",
    label_visibility="collapsed",
)
if st.session_state.get("predictions") is not None:
    source = tr(st.session_state.get("prediction_source", "Current analysis"))
    summary = tr('{0} records · {1}').format(f"{len(st.session_state.predictions):,}", source)
    if history_available:
        with st.sidebar.expander(tr("Switch dataset"), icon=":material/database:"):
            st.caption(summary)
            if st.session_state.get("followups"):
                st.caption(b("Export follow-ups before changing data.", "Eksport susulan sebelum menukar data."))
            st.button(tr("All customers · latest"), on_click=load_history, args=(True,), use_container_width=True)
            st.button(tr("All historical records"), on_click=load_history, args=(False,), use_container_width=True)
            if SAMPLE_PATH.exists():
                st.button(tr("Chapter 4 demo · 200"), on_click=analyse_example, args=(False,), use_container_width=True)
    else:
        st.sidebar.caption(summary)
if bundle is None:
    st.sidebar.warning(tr("REES46 prediction model not loaded"))
elif MODEL_PATH != FULL_MODEL_PATH:
    st.sidebar.warning(tr("Earlier demo model loaded; full candidate not found"))
with st.sidebar.expander(tr("Help"), icon=":material/help_outline:"):
    if bundle is not None and MODEL_PATH == FULL_MODEL_PATH:
        st.caption(tr("●  Full tuned XGBoost model loaded"))
    st.markdown(
        tr("**Predict:** upload prepared REES46 customer data.  \n"
        "**Customers:** search churn risk results.  \n"
        "**Local SHAP** shows individual SHAP contributions. **Global SHAP** shows global SHAP importance.  \n"
        "**Actions:** plan customer follow-ups.  \n"
        "**Order history:** view past orders only.  \n"
        "**Model Results:** research metrics.")
    )
    st.caption(tr("Research prototype · No automatic customer messages"))

if page == "Business Home":
    result, _ = session_predictions()
    source = st.session_state.get("prediction_source", "Current analysis")
    title_block(tr("CUSTOMER RETENTION"), tr("Overview"),
                f"{tr(source)} · {len(result):,} {tr('records')} · {result['customer_id'].nunique():,} {b('customer IDs', 'ID pelanggan')}"
                if result is not None else b("Choose a data source to start reviewing customer activity.", "Pilih sumber data untuk menyemak aktiviti pelanggan."))
    if result is None:
        section_block(tr("Start a review"), tr("Try the historical example without uploading anything, or bring a prepared REES46 activity file."))
        left, right = st.columns(2)
        with left:
            st.button(tr("Try the example →"), type="primary", use_container_width=True,
                      disabled=bundle is None or not SAMPLE_PATH.exists(),
                      on_click=analyse_example, key="home_example")
        with right:
            st.button(tr("Upload activity data"), use_container_width=True, on_click=go_to,
                      args=("Check Customers",), key="home_start_predictions")
        card_grid([
            {"icon": "01", "label": "Find customers",
             "description": "See a ranked list. Higher scores mean closer review.", "tone": "purple"},
            {"icon": "02", "label": "Understand a score",
             "description": "See how visits and purchases influenced the result.", "tone": "amber"},
            {"icon": "03", "label": "Plan a follow-up",
             "description": "Choose a useful next step. You decide who to contact.", "tone": "teal"},
        ])
        with st.expander(tr("Only have an order history file?")):
            st.write(tr("Explore past sales and repeat buyers. This separate tool does not predict churn."))
            st.button(tr("Explore order history →"), on_click=go_to, args=("Store Orders (Preview)",))
        if bundle is None:
            st.warning(tr("Load your saved CHURNIQ model to predict churn."))
        elif not SAMPLE_PATH.exists():
            st.caption(tr("Example unavailable on this device. Use a prepared activity file."))
    else:
        if "observed_churn" in result:
            st.caption(tr("Historical review includes training data. Use Model results for independent test metrics."))
        summary = churn_overview(result)
        cutoff = st.session_state.get("applied_threshold", 0.5) * 100
        card_grid([
            {"label": "Predicted churn", "value": f"{summary['flagged_pct']:.1f}%",
             "description": f"{summary['flagged']:,} " + b("records flagged", "rekod ditandai"), "tone": "rose"},
            {"label": "Needs attention", "value": f"{summary['high']:,}",
             "description": "Scores of 70 or more"},
            {"label": "Monitor", "value": f"{summary['moderate']:,}",
             "description": "40 to below 70"},
            {"label": "Average score", "value": f"{summary['average_score']:.1f}",
             "description": "Out of 100", "tone": "teal"},
        ], columns=4, metric=True)
        st.html(distribution(result, summary))
        st.caption(tr('Predicted churn is the share of records scoring at least {0}/100. Actual churn may differ.').format(f'{cutoff:g}'))
        section_block(tr("SHAP explanations"), tr("See what influenced one score or compare patterns across the entire selection."))
        left, right = st.columns(2)
        with left:
            st.button(tr("Local SHAP · One customer"), type="primary", use_container_width=True,
                      on_click=go_to, args=("Why Customers Are Flagged",), key="home_explain_button")
        with right:
            st.button(tr("Global SHAP · All records"), key="home_global", use_container_width=True,
                      on_click=go_to, args=("Global insights",))
        with st.expander(b("Explore a customer · Timeline, comparison and simulation",
                           "Terokai pelanggan · Garis masa, perbandingan dan simulasi")):
            focus = st.session_state.get("focused_customer_idx", 0)
            if not 0 <= focus < len(result):
                focus = int(result["predicted_no_purchase_risk"].argmax())
            st.text(record_label(result, focus))
            for col, key, title in zip(st.columns(3), ["history", "compare", "simulate"],
                                       [b("Timeline", "Garis masa"), b("Compare", "Bandingkan"), b("What if?", "Simulasi")]):
                col.button(title, key="overview_" + key, use_container_width=True, on_click=go_to,
                           args=("Why Customers Are Flagged", focus, key))
        section_block(tr("Marketing priorities"), tr('{0} high-risk records · Check delivery and support issues before offering an incentive.').format(f"{summary['high']:,}"))
        if "observed_churn" in result:
            st.write(tr('**{0} records labelled as churn** in the historical data. Check for later purchases before a win-back campaign.').format(f"{int(result['observed_churn'].eq(1).sum()):,}"))
        st.button(tr("See recommended actions →"), on_click=go_to,
                  args=("Follow-up Planner",), use_container_width=True, key="home_plan_button")
        section_block(tr("Customers to review"), tr("Highest scores first. Each record represents one customer period."))
        ranked = result.sort_values("predicted_no_purchase_risk", ascending=False)
        st.html(review_table(display_predictions(ranked.head(5))))
        st.button(tr("View all customers →"), use_container_width=True,
                  on_click=go_to, args=("Customer List",), key="home_customer_list")
        st.button(b("Plan a campaign · Estimate costs", "Rancang kempen · Anggar kos"),
                  on_click=go_to, args=("Campaign planner",), use_container_width=True)
        with st.expander(tr("What does the churn percentage mean?")):
            st.write(
                tr("This is the share of analysed records flagged by the model's "
                "yes/no decision. It is not the observed percentage of customers "
                "who churned, and is not an exact probability. The research model's "
                "target definition must be confirmed against the REES46 source.")
            )
        risk_note()

    with st.expander(tr("General tips for reducing churn")):
        st.write(
            tr("**Keep service smooth:** solve delivery, payment and support problems.  \n"
            "**Stay useful:** offer relevant products and reminders where customers agree.  \n"
            "**Learn from outcomes:** monitor actual purchases and test whether follow-ups help.")
        )
    with st.expander(tr("Other tools and research notes")):
        st.markdown(
            tr("**Order history:** review actual past transactions, not AI predictions.  \n"
            "**Model Results:** show training and SHAP evidence to your supervisor.  \n"
            "**Settings:** change the yes/no classification threshold for the next analysis.")
        )
        st.caption(b(CHURN_PROXY_NOTE, "Skor tinggi menunjukkan persamaan dengan rekod kehilangan pelanggan. Skor 80 daripada 100 tidak bermakna kebarangkalian 80%."))



elif page == "Store Orders (Preview)":
    title_block(
        tr("YOUR STORE'S ORDER HISTORY"),
        tr("Understand your customers from an orders CSV"),
        tr("Upload ordinary transaction data to see repeat buyers, spending and customers "
        "who have not placed an order recently. No AI setup or feature engineering needed for this view."),
    )
    st.caption(
        tr("Upload a paid-order CSV to explore past purchases. "
        "This page does not predict churn; use Predict for AI results.")
    )
    example_csv = (
        "customer_id,order_id,order_date,order_total\n"
        "C001,O100,2026-09-04,120.50\n"
        "C001,O101,2026-10-09,74.00\n"
        "C002,O102,2026-08-23,39.90\n"
        "C003,O103,2026-10-10,54.00\n"
    )
    st.download_button(
        tr("Download sample order CSV"),
        data=example_csv,
        file_name="churniq_example_orders.csv",
        mime="text/csv",
    )
    orders_upload = st.file_uploader(
        tr("Upload orders CSV (one row per order or one row per item)"),
        type=["csv"], key="store_orders_upload",
    )
    st.caption(
        tr("Use a paid/completed order export. Cancelled, refunded or test orders "
        "are not filtered automatically. Data stays in this Streamlit session.")
    )
    if orders_upload is not None:
        try:
            orders_df = load_csv(orders_upload)
            suggestions = suggest_order_columns(orders_df.columns)
            column_names = orders_df.columns.tolist()
            st.write(tr('File: **{0}** · {1} transaction rows').format(f'{orders_upload.name}', f'{len(orders_df):,}'))
            with st.expander(tr("Preview the imported columns")):
                st.dataframe(orders_df.head(5), hide_index=True, use_container_width=True)

            def column_index(field):
                value = suggestions.get(field)
                return column_names.index(value) if value in column_names else 0

            with st.form("analyse_store_orders"):
                st.markdown(tr("#### Match the columns in your file"))
                st.caption(tr("Most fields are detected automatically. Please confirm them before analysing."))
                left, right = st.columns(2)
                with left:
                    customer_col = st.selectbox(
                        tr("Customer identifier"), column_names,
                        index=column_index("customer"),
                        help=tr("A customer ID or customer email; required to group orders by person."),
                    )
                    order_options = ["Each row is an individual order"] + column_names
                    order_guess = suggestions.get("order")
                    order_col_choice = st.selectbox(
                        tr("Order number or ID"), order_options, format_func=option_label,
                        index=order_options.index(order_guess) if order_guess in order_options else 0,
                        help=tr("Important when a single order has multiple item rows. "
                        "Without an order ID, each row is treated as a separate order."),
                    )
                with right:
                    date_col = st.selectbox(
                        tr("Date the order was placed"), column_names,
                        index=column_index("date"),
                    )
                    amount_options = ["Ignore order amounts"] + column_names
                    amount_guess = suggestions.get("amount")
                    amount_col_choice = st.selectbox(
                        tr("Order value (optional)"), amount_options, format_func=option_label,
                        index=amount_options.index(amount_guess) if amount_guess in amount_options else 0,
                    )
                amount_kind = st.radio(
                    tr("How is order value recorded?"),
                    ["Order total (may repeat for each item)", "One amount per line item (add together)"],
                    horizontal=True, format_func=option_label,
                    help=tr("For Shopify-style exports where order Total repeats across lines, "
                    "choose the first option. For line-item subtotals, choose the second."),
                )
                inactivity_days = st.slider(
                    tr("Count customers with no orders for at least this many days"),
                    7, 180, 30, step=1,
                    help=tr("This is a descriptive filter, not a prediction of future behaviour."),
                )
                try:
                    parsed_dates = pd.to_datetime(
                        orders_df[date_col], errors="coerce", utc=True, format="mixed"
                    )
                    latest_order_date = parsed_dates.max().date() if parsed_dates.notna().any() else None
                except (ValueError, TypeError):
                    latest_order_date = None
                if latest_order_date is not None:
                    as_of_date = st.date_input(
                        tr("Measure activity as of"),
                        value=latest_order_date,
                        min_value=latest_order_date,
                        help=tr("Defaults to the latest order date in your file, "
                        "so historical exports are not mistaken for current activity."),
                    )
                else:
                    as_of_date = None
                    st.warning(tr("The date column could not be interpreted. Check the column mapping."))
                submitted = st.form_submit_button(
                    tr("Analyse order history"), type="primary",
                    disabled=as_of_date is None,
                )
            if submitted:
                report_df, report_meta = summarize_orders(
                    orders_df,
                    customer_col=customer_col,
                    date_col=date_col,
                    order_col=None if order_col_choice == order_options[0] else order_col_choice,
                    amount_col=None if amount_col_choice == amount_options[0] else amount_col_choice,
                    amount_type="order_total" if amount_kind.startswith("Order total") else "line_total",
                    reference_date=as_of_date,
                    inactive_days=inactivity_days,
                )
                st.session_state.store_orders_summary = report_df
                st.session_state.store_orders_metadata = report_meta
                st.session_state.store_orders_filename = orders_upload.name
                try:
                    historical_events = canonical_orders(
                        orders_df,
                        customer_col=customer_col,
                        order_col=None if order_col_choice == order_options[0] else order_col_choice,
                        date_col=date_col,
                    )
                    readiness, historical_examples = assess_prediction_readiness(historical_events)
                    st.session_state.store_orders_readiness = readiness
                    st.session_state.store_orders_examples = historical_examples
                except (ValueError, KeyError, TypeError) as error:
                    st.session_state.store_orders_readiness = {"error": str(error)}
                    st.session_state.store_orders_examples = None
                st.success(tr("Order history analysed. These are observed facts, not AI predictions."))
        except Exception as error:
            st.error(tr('Unable to read or analyse this orders file: {0}').format(f'{error}'))

    store_summary = st.session_state.get("store_orders_summary")
    store_meta = st.session_state.get("store_orders_metadata")
    if store_summary is not None and store_meta is not None:
        st.divider()
        st.subheader(tr("Your store's buying activity"))
        st.caption(
            tr('Source: {0} · As of {1} · Recent activity means an order within {2} days').format(f"{st.session_state.get('store_orders_filename', 'Uploaded file')}", f"{store_meta['reference_date']}", f"{store_meta['inactive_days']}")
        )
        first, second, third = st.columns(3)
        first.metric(tr("Customers in file"), f"{store_meta['customers']:,}")
        second.metric(tr("Orders counted"), f"{store_meta['orders']:,}")
        third.metric(
            tr('No order in {0}+ days').format(f"{store_meta['inactive_days']}"),
            f"{store_meta['customers_without_recent_order']:,}",
        )
        if store_meta["has_amount"]:
            st.metric(
                tr("Order value in file (same currency as upload)"),
                f"{store_summary['Total order value'].sum():,.2f}",
            )
        if store_meta["no_order_id"]:
            st.warning(
                tr("No order ID was selected, so CHURNIQ counted each transaction row as a separate order. "
                "This can overcount orders when an export has multiple rows per order.")
            )
        st.caption(
            tr("The values include all uploaded rows. Remove cancelled, refunded and test orders "
            "before importing if they should not count as purchases. "
            "Use a single currency when interpreting order totals.")
        )
        plot = px.histogram(
            store_summary, x="Days since last order", nbins=20,
            title=tr("How long has it been since customers last ordered?"),
            labels={"Days since last order": "Days since latest recorded order"},
            template="plotly_dark",
        )
        plot.update_layout(yaxis_title=tr("Number of customers"))
        st.plotly_chart(plot, use_container_width=True)
        st.subheader(tr("Customers who have not ordered recently"))
        review = store_summary[
            store_summary["Days since last order"] >= store_meta["inactive_days"]
        ]
        st.dataframe(review.head(100), hide_index=True, use_container_width=True)
        st.download_button(
            tr("Download order-history summary"),
            store_summary.to_csv(index=False),
            file_name="churniq_store_order_summary.csv", mime="text/csv",
        )
        st.caption(
            tr("This identifies past ordering behaviour only. It cannot tell you "
            "whether a customer will make a purchase in the next four weeks.")
        )
        st.divider()
        st.subheader(tr("Is this order history ready for AI predictions?"))
        st.write(
            tr("A real four-week prediction model needs enough **older purchases** to learn from "
            "and **later purchases** to check its answers. We check whether your file could "
            "support that type of experiment; this page does not train or apply a model.")
        )
        readiness = st.session_state.get("store_orders_readiness")
        if readiness is None:
            st.info(tr("Run the order-history analysis above to inspect training readiness."))
        elif "error" in readiness:
            st.warning(tr('Training-readiness check could not be completed: {0}').format(f"{readiness['error']}"))
        else:
            left, middle, right = st.columns(3)
            left.metric(tr("Order history"), f"{readiness['history_days']} days")
            middle.metric(tr("Distinct buyers"), f"{readiness['unique_customers']:,}")
            right.metric(tr("Historical training records"), f"{readiness['eligible_customer_periods']:,}")
            if readiness["passes_basic_checks"]:
                st.success(
                    tr("This file passes the initial size and history checks. "
                    "A separately validated model-training procedure is still required.")
                )
            else:
                st.warning(
                    tr("Not enough evidence to train a reliable four-week prediction model from this file yet. "
                    "Use a longer paid-order export with more customers and repeat purchases.")
                )
            for criterion, passed in readiness["minimum_checks"].items():
                marker = "✓" if passed else "✗"
                st.write(tr('{0} {1}').format(f'{marker}', f'{criterion}'))
            with st.expander(tr("How future-purchase examples would be prepared")):
                st.write(
                    tr("At each historical checkpoint, CHURNIQ would calculate order counts and "
                    "how recently each customer bought using **only past orders**. "
                    "It would then inspect the next 28 days to label whether a purchase occurred. "
                    "The resulting labels are for retrospective training, not predictions.")
                )
                st.write(
                    tr('Examples with no order in the following four weeks: {0}. Examples with an order: {1}.').format(f"{readiness['examples_no_future_purchase']:,}", f"{readiness['examples_with_future_purchase']:,}")
                )
                examples = st.session_state.get("store_orders_examples")
                if examples is not None and not examples.empty:
                    st.dataframe(examples.head(10), hide_index=True, use_container_width=True)
            st.caption(
                tr("These checks are illustrative, not a validation certificate. "
                "The store must confirm that the export covers every paid order for the "
                "complete 28-day future window; the last order date alone cannot prove that. "
                "Cancelled and refunded orders must be filtered correctly. "
                "No REES46 XGBoost model or calibrated probability is applied to these rows.")
            )

elif page == "Check Customers":
    title_block(
        tr("CUSTOMER ACTIVITY"),
        tr("Predict churn"),
        tr("Upload customer data and see who may need attention."),
    )
    st.caption(
        tr("Upload a prepared REES46-style activity CSV, or try the example. "
        "Ordinary store order exports are not ready for this model.")
    )
    if bundle is None:
        st.error(tr("The prediction model has not been loaded. Check that artifacts/churniq_rees46.joblib exists."))
    else:
        if history_available:
            st.write(tr("**REES46 archive** · Use the latest period for one row per customer. All periods includes repeated customers and training records."))
            left, right = st.columns(2)
            left.button(tr("All customers · latest period"), key="data_latest", on_click=load_history)
            right.button(tr("All historical periods"), key="data_history", on_click=load_history, args=(False,))
        example_ready = st.session_state.pop("example_ready", False)
        if example_ready:
            st.success(tr("Historical example ready. These records were held out of training."))
        with st.expander(tr("Choose data"), expanded=not example_ready):
            upload_tab, sample_tab = st.tabs([tr("Upload your prepared file"), tr("Try an example")])
            with upload_tab:
                uploaded = st.file_uploader(tr("Choose customer-activity CSV"), type="csv")
                if uploaded is not None:
                    try:
                        data = load_csv(uploaded)
                        st.write(tr('File ready: **{0} customer records**.').format(f'{len(data):,}'))
                        st.dataframe(data.head(5).iloc[:, :8], hide_index=True, use_container_width=True)
                        missing = [field for field in bundle["features"] if field not in data.columns]
                        if missing:
                            st.warning(tr('{0} required activity fields are missing.').format(f'{len(missing)}'))
                            with st.expander(tr("See the technical fields required")):
                                st.write(missing)
                        else:
                            possible_ids = [col for col in ("user_id", "customer_id", "customerid", "visitorid") if col in data.columns]
                            id_options = possible_ids + ["Use automatic record numbers"]
                            chosen = st.selectbox(tr("Which column identifies your customers?"), id_options, format_func=option_label)
                            if "target_event" in data.columns:
                                st.warning(
                                    tr("This file contains historical outcome labels. They are not used by "
                                    "the model, but this is a retrospective check, not a future prediction demonstration.")
                                )
                            if st.button(tr("Check customer risk"), type="primary", key="upload_predict"):
                                if run_customer_predictions(
                                    data, uploaded.name, None if chosen == id_options[-1] else chosen
                                ):
                                    st.success(tr("Customer analysis complete. View results below or on Home."))
                    except Exception as error:
                        st.error(tr('Could not read the customer file: {0}').format(f'{error}'))
            with sample_tab:
                st.write(
                    tr("Explore CHURNIQ with prepared **historical held-out REES46 records**. "
                    "They represent past records excluded from the original grouped model's training "
                    "and are not live customers.")
                )
                if SAMPLE_PATH.exists():
                    st.button(tr("Analyse example customers"), key="sample_predict", on_click=analyse_example)
                else:
                    st.caption(
                        tr("The local example file is not available. Generate it using "
                        "python -m scripts.export_holdout_cohort, or upload a prepared file.")
                    )
        result, _ = session_predictions()
        if result is not None:
            st.divider()
            section_block(
                tr("Your customer results"),
                tr("The highest model scores appear first. "
                "Each row represents one customer period. A customer may appear more than once."),
            )
            st.caption(tr('{0} · Showing the top {1} of {2} records').format(tr(st.session_state.get("prediction_source", "Current analysis")), f'{min(len(result), 20)}', f'{len(result):,}'))
            show_customer_table(result, limit=20)
            st.button(tr("Explain the highest score →"), on_click=go_to,
                      args=("Why Customers Are Flagged", int(result["predicted_no_purchase_risk"].argmax())))
            st.button(
                tr("Review the full customer list →"),
                on_click=go_to, args=("Customer List",),
                key="check_to_customer_list", type="primary",
            )
            risk_note()


elif page == "Customer List":
    title_block(
        tr("CUSTOMER PRIORITIES"),
        tr("Your customers"),
        tr("Search, review and export churn risk results."),
    )
    result, _ = predictions_or_help()
    if result is not None:
        display = display_predictions(result)
        if "period" in result:
            display["Period"] = result["period"]
            display["Historical outcome"] = result["observed_churn"].map({1: "Churn", 0: "No churn"})
            st.caption(tr("Period 0 is the latest. A flag is a prediction. The historical outcome is the original dataset label."))
        section_block(tr("Find the customers you want to review"))
        chosen_levels = st.multiselect(
            tr("Show customers marked"),
            ["Needs attention", "Keep an eye on", "Lower priority"],
            format_func=option_label,
            default=["Needs attention", "Keep an eye on", "Lower priority"],
        )
        keyword = st.text_input(tr("Search customer ID"), placeholder=tr("Enter any part of the customer ID"))
        chosen = display[display["Priority"].isin(chosen_levels)]
        if keyword:
            chosen = chosen[chosen["Customer ID"].str.contains(keyword, case=False, regex=False)]
        if st.toggle(tr("Only show records flagged by the model")):
            chosen = chosen[chosen["Churn flag"] == "Flagged"]
        chosen = chosen.sort_values("Risk score", ascending=False)
        if chosen.empty:
            st.info(tr("No matches. Clear the search, select more priorities or turn off the flag filter."))
        st.caption(tr('{0} matching customer records').format(f'{len(chosen):,}'))
        st.dataframe(table(chosen), use_container_width=True, hide_index=True)
        with st.expander(tr("Recommended next steps")):
            if chosen.empty:
                st.write(tr("No customers match the current filters."))
            else:
                selected_rows = result.loc[chosen.index]
                st.dataframe(
                    table(recommended_actions_for_customers(selected_rows)),
                    use_container_width=True, hide_index=True,
                )
                st.caption(tr("General suggestions. Review real customer history first."))
        if not chosen.empty:
            st.subheader(tr("Explain one customer"))
            chosen_idx = st.selectbox(
                tr("Choose a record to explain"),
                options=chosen.index[:500].tolist(),
                help=tr("Choose from the first 500 matches. Search by ID above to reach any record."),
                format_func=lambda idx: record_label(result, idx),
                key="list_explain_customer",
            )
            st.button(
                tr("Explain churn score →"),
                on_click=go_to,
                args=("Why Customers Are Flagged", int(chosen_idx)),
                type="primary",
                key="list_explain_button",
            )
        st.download_button(
            tr("Download this customer list (CSV)"),
            table(chosen).to_csv(index=False),
            file_name="churniq_customer_review.csv",
            mime="text/csv",
        )
        risk_note()


elif page == "Global insights":
    title_block(tr("ALL SELECTED RECORDS"), tr("Global SHAP explanations"),
                tr("Which shopping behaviours influenced scores most across these records?"))
    result, raw = predictions_or_help()
    if bundle is not None and result is not None:
        section_block(tr("What influences churn scores most?"), tr('All {0} records · {1} customer IDs. Each record has equal weight.').format(f'{len(raw):,}', f"{result['customer_id'].nunique():,}"))
        try:
            if "global_shap" not in st.session_state:
                meter = st.progress(0.0, text=tr("Calculating SHAP across every selected record…"))
                try:
                    st.session_state.global_shap = global_importance(bundle, raw, progress=meter.progress)
                finally:
                    meter.empty()
            important = st.session_state.global_shap.copy()
            important["Shopping signal"] = signal_labels(important["feature"])
            st.info(b("Strongest signals · ", "Faktor utama · ") + " / ".join(important["Shopping signal"].head(3)))
            st.caption(tr("Top 10 by average absolute influence. Longer bars mean stronger effects in either direction."))
            st.plotly_chart(
                px.bar(
                    important.head(10).sort_values("mean_abs_shap_log_odds"), color_discrete_sequence=["#54dfc2"],
                    x="mean_abs_shap_log_odds",
                    y="Shopping signal", orientation="h", template="plotly_dark",
                    labels={
                        "mean_abs_shap_log_odds": tr("Average influence (model units)")
                    },
                    hover_data={"feature": True},
                ),
                use_container_width=True,
            )
            st.caption(
                tr("All selected records contribute to these averages. "
                "It measures influence, not whether a signal increases or decreases risk.")
            )
            with st.expander(tr("See feature names and exact values")):
                st.dataframe(table(important), hide_index=True, use_container_width=True)
                st.caption(tr("Mean absolute SHAP contributions are measured in log-odds. These associations do not prove cause and effect."))
        except Exception as error:
            st.error(tr('Could not compute global SHAP values: {0}').format(f'{error}'))
        st.button(tr("Explain one customer →"), on_click=go_to, args=("Why Customers Are Flagged",))


elif page == "Why Customers Are Flagged":
    title_block(
        tr("LOCAL SHAP  /  ONE RECORD"),
        b("Customer profile", "Profil pelanggan"),
        b("Explore a score, review activity over time or test a scenario.", "Terokai skor, semak aktiviti mengikut tempoh atau uji senario."),
    )
    result, raw = predictions_or_help()
    if bundle is not None and result is not None:
        focus = min(int(st.session_state.get("focused_customer_idx", 0)), len(result)-1)
        query = st.text_input(tr("Find any customer by ID"), placeholder=tr("Type an ID or part of it"))
        ids = result["customer_id"].astype(str)
        matches = result.index[ids.str.contains(query, regex=False, case=False)] if query else result.index
        if matches.empty:
            st.info(tr("No matching customer. Try a shorter ID."))
            st.stop()
        choices = matches[:500].tolist()
        if query:
            exact = result.index[ids.str.lower().eq(query.lower())].tolist()
            choices = list(dict.fromkeys(exact + choices))
        if focus in matches and focus not in choices:
            choices.insert(0, focus)
        selected = st.selectbox(tr("Choose a customer record"), choices,
            index=choices.index(focus) if not query and focus in choices else 0,
            format_func=lambda idx: record_label(result, idx),
            help=tr("Search by ID to narrow the first 500 results. Period 0 is the latest."))
        st.session_state["focused_customer_idx"] = int(selected)
        selected_row = result.iloc[selected]
        sections = {"shap": b("Local SHAP", "SHAP individu"),
                    "history": b("Timeline", "Garis masa"),
                    "compare": b("Compare", "Bandingkan"),
                    "simulate": b("What if?", "Simulasi")}
        mode = st.radio(b("Explore customer", "Terokai pelanggan"), list(sections),
                        format_func=sections.get, horizontal=True, key="profile_view",
                        label_visibility="collapsed")
        if mode != "shap":
            try:
                if mode == "history":
                    profile.history(bundle, raw, result, selected, HISTORY, b, signal_labels)
                elif mode == "compare":
                    profile.compare(bundle, raw, result, selected, b, signal_labels, record_label)
                else:
                    profile.simulate(bundle, raw, result, selected, b, signal_labels)
            except (ValueError, KeyError, OSError, TypeError) as error:
                st.error(b("Unable to analyse this record", "Gagal menganalisis rekod ini") + f" · {error}")
            st.stop()
        if st.button(b("Save to follow-ups", "Simpan untuk susulan"), key="save_individual"):
            saved = st.session_state.setdefault("followups", {})
            task = saved.setdefault(str(selected_row["customer_id"]), {"status": "Pending", "note": ""})
            task["idx"] = int(selected)
            st.success(b("Saved in Campaign planner for this session.", "Disimpan dalam Perancang kempen untuk sesi ini."))
        col1, col2 = st.columns(2)
        col1.metric(tr("Churn risk score"), f"{selected_row['predicted_no_purchase_risk_pct']:.1f} / 100")
        col2.metric(tr("Review priority"), tr(display_priority(selected_row["risk_band"])))
        if raw is not None and {profile.VISITS, profile.PURCHASES}.issubset(raw.columns):
            visits = raw.iloc[selected][profile.VISITS]
            purchases = raw.iloc[selected][profile.PURCHASES]
            st.caption(b("Latest month in this record", "Bulan terakhir rekod ini") +
                       f" · {visits} " + b("visits", "lawatan") + f" · {purchases} " + b("purchases", "pembelian"))
        risk_note()
        try:
            detail = explain(bundle, raw.iloc[[selected]], max_rows=1)
            local = top_local(detail, 0, limit=len(detail["feature_names"])).copy()
            local["Shopping signal"] = signal_labels(local["feature"])
            local["Effect on score"] = local["contribution_log_odds"].map(readable_effect)
            local["Strength"] = local["contribution_log_odds"].abs()
            most = local.sort_values("Strength", ascending=False).head(5)
            increased = local[local["contribution_log_odds"] > 0].sort_values(
                "contribution_log_odds", ascending=False
            )
            important_signals = list(dict.fromkeys(increased["Shopping signal"].tolist()))[:2]
            section_block(tr("Why this score?"), tr("SHAP compares this record with the model’s usual prediction. Each signal can push the score up or down."))
            if important_signals:
                st.write(
                    b("Important model signals: ", "Faktor utama model: ")
                    + ", ".join(f"**{name.lower()}**" for name in important_signals)
                    + "."
                )
            else:
                st.write(tr("No single risk-increasing signal stands out. Check the customer's history."))
            st.html(signal_bars(most))
            st.caption(tr("Longer bars have more influence. Left lowers the score. Right raises it. These are model signals, not proven causes."))
            section_block(tr("Recommended action"))
            suggestion = profile.guidance(local, selected_row["risk_band"], b)
            if suggestion:
                signal, action = suggestion
                st.write("**" + signal + "** · " + action)
                st.caption(b("Review this positive SHAP signal first. Check later purchases and consent before contacting anyone. Measure repeat purchases and opt-outs.",
                             "Semak faktor SHAP positif ini dahulu. Sahkan pembelian susulan dan izin sebelum menghubungi pelanggan. Pantau pembelian berulang dan permintaan berhenti langganan."))
            if selected_row.get("observed_churn") == 1:
                st.info(b("Historical churn label · ", "Label kehilangan pelanggan · ") + tr(WIN_BACK))
            else:
                st.info(tr(suggested_review_action(selected_row["risk_band"])))
            with st.expander(tr("What to check from SHAP signals"), expanded=True):
                review_prompts = suggested_review_checks(
                    list(zip(local["feature"], local["contribution_log_odds"]))
                )
                for prompt in review_prompts:
                    st.markdown("- " + tr(prompt))
            st.caption(
                tr("SHAP explains the model's score, not the cause of churn. "
                "Review real orders and customer needs before taking action.")
            )
            with st.expander(tr("Explore the detailed influence chart (advanced)")):
                diagram = local.nlargest(12, "Strength").sort_values("contribution_log_odds").copy()

                diagram["Impact"] = diagram["contribution_log_odds"].map(
                    lambda value: tr("Raised estimated risk") if value > 0 else tr("Lowered estimated risk")
                )
                figure = px.bar(
                    diagram, x="contribution_log_odds", y="Shopping signal", orientation="h",
                    color="Impact",
                    color_discrete_map={
                        tr("Raised estimated risk"): "#f68da0",
                        tr("Lowered estimated risk"): "#40d6ba",
                    },
                    hover_data={"feature": True, "contribution_log_odds": ":.3f"},
                    template="plotly_dark",
                    labels={
                        "contribution_log_odds": tr("Influence on model score (not probability points)")
                    },
                )
                figure.update_layout(legend_title_text=None, height=500)
                st.plotly_chart(figure, use_container_width=True)
            st.button(
                tr("Open follow-up planner →"),
                on_click=go_to, args=("Follow-up Planner",),
                key="explanation_to_planner",
                type="primary",
            )
            st.button(tr("Compare with the whole sample"), on_click=go_to, args=("Global insights",))
            with st.expander(tr("Technical explanation (for researchers)")):
                st.dataframe(table(most[["Shopping signal", "Effect on score"]]), hide_index=True)
                st.write(tr("Method: SHAP. The underlying contributions are in model log-odds, not percentage points."))
                st.dataframe(
                    local[["feature", "contribution_log_odds", "model_input_value"]],
                    use_container_width=True, hide_index=True,
                )
        except Exception as error:
            st.error(tr('Could not explain this prediction: {0}').format(f'{error}'))


elif page == "Follow-up Planner":
    title_block(
        tr("RECOMMENDED ACTIONS"),
        tr("What can your store do?"),
        tr("Simple ideas to help keep customers coming back."),
    )
    st.button(b("Build a campaign shortlist →", "Bina senarai kempen →"), type="primary",
              on_click=go_to, args=("Campaign planner",))
    section_block(tr("Overall retention plan"))
    card_grid(OVERALL_RETENTION_ACTIONS, columns=2)
    st.caption(
        tr("These are general business suggestions, not proven solutions. "
        "Use customer consent and check real outcomes before claiming success.")
    )
    result, _ = predictions_or_help()
    if result is not None:
        focus = st.session_state.get("focused_customer_idx")
        if focus is not None and 0 <= focus < len(result):
            row = result.iloc[focus]
            with st.container(border=True):
                st.text(tr('Selected record · {0} · {1}').format(f"{row['customer_id']}", tr(display_priority(row["risk_band"]))))
                st.write(tr(WIN_BACK if row.get("observed_churn") == 1 else suggested_review_action(row["risk_band"])))
                st.button(tr("Review this score"), on_click=go_to, args=("Why Customers Are Flagged", int(focus)))
        summary = churn_overview(result)
        section_block(
            tr("Recommended actions for your customers"),
            tr('{0} high-priority and {1} medium-priority records to review.').format(f"{summary['high']:,}", f"{summary['moderate']:,}"),
        )
        groups = {"Needs attention and monitor": result["risk_band"].isin(["High", "Moderate"]),
                  "High risk": result["risk_band"].eq("High"),
                  "Model flagged": result["predicted_no_purchase_next_4_weeks"].eq(1),
                  "All records": result["risk_band"].notna()}
        if "observed_churn" in result:
            groups["Historical churn"] = result["observed_churn"].eq(1)
            st.info(b("Win-back review · ", "Menarik kembali pelanggan · ") + tr(WIN_BACK))
            st.caption(tr("Historical outcomes are separate from model flags. Use the latest period to avoid repeated contacts."))
        group = st.selectbox(tr("Choose a marketing audience"), list(groups), format_func=option_label)
        shortlisted = result.loc[groups[group]]
        st.caption(tr('{0} records · {1} customer IDs').format(f'{len(shortlisted):,}', f"{shortlisted['customer_id'].nunique():,}"))
        actions = recommended_actions_for_customers(shortlisted)
        actions = actions.sort_values("Risk score", ascending=False)
        if actions.empty:
            st.info(tr("No records match this audience."))
        else:
            st.dataframe(table(actions), use_container_width=True, hide_index=True)
            st.download_button(
                tr("Download action list (CSV)"),
                table(actions).to_csv(index=False), file_name="churniq_recommended_actions.csv",
                mime="text/csv",
            )
        with st.expander(tr("What should I do for each risk level?")):
            for group, label in (
                ("High", "High risk"),
                ("Moderate", "Medium risk"),
                ("Low", "Lower risk"),
            ):
                st.markdown(tr('**{0}:** {1}').format(tr(label), tr(suggested_review_action(group))))
        st.caption(
            tr("Actions are suggestions based on risk groups, not individually validated "
            "treatments. SHAP shows model signals, not a proven cause or guaranteed fix. "
            "CHURNIQ does not send messages automatically.")
        )
        risk_note()
    st.button(
        tr("View customers →"), on_click=go_to,
        args=("Customer List",), key="planner_to_customers",
    )



elif page == "Campaign planner":
    planner.render(session_predictions()[0], go_to, b)


elif page == "Research Lab":
    title_block(
        tr("FOR RESEARCHERS AND SUPERVISORS"),
        tr("Model results"),
        tr("View model comparisons, SHAP and the training setup."),
    )
    st.info(b("Thesis focus: ", "Tajuk tesis: ") + PROJECT_TITLE)
    st.info(b(TARGET_RECONCILIATION_NOTE, "Label target_event asal dikekalkan. 1 menandakan kehilangan pelanggan dan 0 sebaliknya. Sahkan takrif asal sebelum mentafsir tempoh empat minggu dalam kod."))
    st.caption(tr("Technical evidence for your thesis. Choose a tab below."))
    evaluation_tab, calibration_tab, temporal_tab, details_tab = st.tabs(
        [tr("Model comparison"), tr("Calibration study"), tr("Future-period test"), tr("Technical details")]
    )
    with evaluation_tab:
        if bundle is None:
            st.info(tr("No saved model is currently loaded."))
        else:
            report = bundle["report"]
            st.caption(tr('Saved test results · {0} · independent of your upload').format(f'{MODEL_PATH.name}'))
            metrics = report["scores"].get(report.get("model_used"), {})
            if {"accuracy", "f1", "roc_auc"} <= metrics.keys():
                a, b, c = st.columns(3)
                a.metric(tr("Accuracy"), f"{metrics['accuracy']:.2%}")
                b.metric(tr("F1 score"), f"{metrics['f1']:.4f}")
                c.metric(tr("ROC-AUC"), f"{metrics['roc_auc']:.4f}")
                st.caption(tr("Accuracy counts correct decisions. F1 balances missed churn cases and false alarms. ROC-AUC measures how well the model ranks the two groups."))
            scores = pd.DataFrame(report["scores"]).T
            if "confusion_matrix" in scores:
                scores = scores.drop(columns=["confusion_matrix"])
            st.dataframe(scores, use_container_width=True)
            curve = px.line(template="plotly_dark")
            for name, values in report.get("roc_curves", {}).items():
                curve.add_scatter(x=values["fpr"], y=values["tpr"], mode="lines", name=name)
            curve.update_layout(
                title=tr("ROC curves for the loaded model's training experiment"),
                xaxis_title=tr("False positive rate"), yaxis_title=tr("True positive rate"),
            )
            st.plotly_chart(curve, use_container_width=True)
            st.caption(tr("Customer-group held-out evaluation is not the same as out-of-time evaluation."))

    with calibration_tab:
        st.warning(
            tr("These results come from a separate experimental model. "
            "They do NOT calibrate the predictions shown on the business pages, "
            "and they are not a future-period calibration test.")
        )
        if CALIBRATION_PATH.exists():
            try:
                study = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
                if (study.get("experiment") != "exploratory_group_disjoint_sigmoid_calibration"
                        or study.get("fast") is not False):
                    st.error(tr("The saved file is not the full customer-disjoint calibration report."))
                else:
                    raw_metrics = study["raw_test"]
                    calibrated = study["calibrated_test"]
                    a, b, c = st.columns(3)
                    a.metric(tr("Original ECE"), f"{raw_metrics['ece_10_bins']:.2%}")
                    b.metric(tr("Calibrated ECE"), f"{calibrated['ece_10_bins']:.2%}")
                    c.metric(tr("Calibrated Brier score"), f"{calibrated['brier']:.4f}")
                    st.caption(
                        tr('{0} training customers · {1} calibration customers · {2} evaluation customers (all distinct)').format(f"{study['train_customers']:,}", f"{study['calibration_customers']:,}", f"{study['test_customers']:,}")
                    )
                    chosen_metrics = [
                        ("Accuracy", "accuracy"), ("Precision", "precision"),
                        ("Recall", "recall"), ("F1-score", "f1"),
                        ("ROC-AUC", "roc_auc"), ("Brier score", "brier"),
                        ("ECE", "ece_10_bins"),
                    ]
                    comparison = pd.DataFrame([
                        {"Metric": label, "Before": raw_metrics[key], "After": calibrated[key]}
                        for label, key in chosen_metrics
                    ])
                    st.dataframe(
                        comparison.style.format({"Before": "{:.4f}", "After": "{:.4f}"}),
                        use_container_width=True, hide_index=True,
                    )
                    plot = pd.DataFrame({
                        "Stage": ["Uncalibrated", "Sigmoid-calibrated"],
                        "Calibration error (%)": [
                            raw_metrics["ece_10_bins"] * 100,
                            calibrated["ece_10_bins"] * 100,
                        ],
                    })
                    st.plotly_chart(
                        px.bar(
                            plot, x="Stage", y="Calibration error (%)",
                            title=tr("Expected Calibration Error (lower is better)"),
                            template="plotly_dark",
                        ),
                        use_container_width=True,
                    )
                    st.caption(
                        tr("This is an exploratory pooled-period experiment. "
                        "It cannot establish calibration reliability on future periods.")
                    )
            except (OSError, ValueError, KeyError, TypeError) as error:
                st.error(tr('Calibration report could not be shown: {0}').format(f'{error}'))
        else:
            st.info(
                tr("No full calibration report found. Place "
                "rees46_calibration_full.json in data/reports/ to display the experiment.")
            )

    with temporal_tab:
        st.warning(
            tr("This report is from a separately trained historical-only experiment, "
            "not the model currently serving predictions.")
        )
        if TEMPORAL_PATH.exists():
            try:
                historical = json.loads(TEMPORAL_PATH.read_text(encoding="utf-8"))
                if historical.get("experiment") != "out_of_time_rees46_period_0" or historical.get("fast") is not False:
                    st.error(tr("Expected the full out-of-time experiment report."))
                else:
                    metrics = historical["temporal_test"]
                    cols = st.columns(4)
                    for col, (label, key) in zip(
                        cols, [
                            ("F1-score", "f1"), ("Recall", "recall"),
                            ("ROC-AUC", "roc_auc"), ("Brier score", "brier"),
                        ],
                    ):
                        col.metric(label, f"{metrics[key]:.3f}")
                    st.write(
                        tr('Training pool: {0} records from earlier periods. Newer evaluation period: {1} records.').format(f"{historical['older_rows']:,}", f"{historical['test_rows']:,}")
                    )
                    st.write(
                        tr("The newest period contains a different mix of purchasing "
                        "and non-purchasing customers. This affects performance and calibration.")
                    )
                    with st.expander(tr("Full time-based evaluation details")):
                        st.json(historical)
            except (OSError, ValueError, KeyError, TypeError) as error:
                st.error(tr('Temporal report could not be shown: {0}').format(f'{error}'))
        else:
            st.info(tr("Full temporal report not found at data/reports/rees46_temporal_full.json."))

    with details_tab:
        if bundle is not None:
            report = bundle["report"]
            st.write(tr("**Loaded model:**"), report.get("model_used", "Unspecified"))
            st.write(tr("**Model file:**"), MODEL_PATH.name)
            st.write(tr("**Model experiment:**"), model_artifact_label(str(MODEL_PATH)))
            st.write(tr("**Thesis churn definition:**"), THESIS_CHURN_DEFINITION)
            st.write(tr("**Current code target definition:**"), report.get("project_target_definition", MODEL_CHURN_DEFINITION))
            st.write(tr("**Saved target column:**"), report.get("target_column", "Unavailable"))
            st.write(tr("**Source records:**"), report.get("source_rows", "Unavailable"))
            st.write(tr("**Training records:**"), report.get("train_rows", "Unavailable"))
            st.write(tr("**Test records:**"), report.get("test_rows", "Unavailable"))
            st.write(tr("**Data split:**"), report.get("split", "Not reported"))
            st.json({
                "selected_model_parameters": report.get("best_params", {}),
                "selected_input_features": report.get("selected_transformed_features", []),
                "target_column": report.get("target_column"),
            })
            st.caption(
                tr("SHAP shows model attribution, not the cause of customer behaviour. "
                "The current model's risk scores are not production-calibrated.")
            )
        st.info(
            tr("For reproducibility, train models using the offline CLI scripts. "
            "This dashboard intentionally avoids overwriting the active model from a browser.")
        )


elif page == "Settings":
    title_block(
        tr("PREFERENCES"),
        tr("Review settings"),
        tr("Control how CHURNIQ labels its predictions, or clear the current customer analysis."),
    )
    st.subheader(tr("How customer priorities are assigned"))
    st.write(
        tr("**Needs attention:** score of 70–100.  "
        "**Keep an eye on:** score of 40–69.9.  "
        "**Lower priority:** below 40.")
    )
    st.caption(tr("These are demonstration grouping rules, not calibrated probabilities or proven campaign thresholds."))
    with st.expander(tr("Advanced: model classification threshold")):
        value = st.slider(
            tr("Threshold for the model's yes/no churn-risk flag"),
            0.05, 0.95, float(st.session_state.get("decision_threshold", 0.5)), 0.05,
        )
        st.session_state.decision_threshold = value
        st.caption(
            tr("This only changes the model's yes/no classification when you NEXT run "
            "customer predictions. It does not change the three priority groups or calibrate risk scores.")
        )
    if bundle is not None:
        with st.expander(tr("Technical input requirements")):
            st.write(tr('Prepared activity features required: {0}').format(f"{len(bundle['features'])}"))
            st.dataframe(pd.DataFrame({"Feature name": bundle["features"]}), hide_index=True)
    if st.button(tr("Clear analysed customers")):
        for field in ("followups", "task_customer", "plan_limit", "plan_range", "plan_cost", "profile_view", "peer_search"):
            st.session_state.pop(field, None)
        st.session_state.pop("global_shap", None)
        st.session_state.pop("predictions", None)
        st.session_state.pop("customers", None)
        st.session_state.pop("prediction_source", None)
        st.session_state.pop("applied_threshold", None)
        st.session_state.pop("focused_customer_idx", None)
        st.rerun()
    helpful_note(
        tr("About your privacy:"),
        tr("This research prototype processes files in your running Streamlit session. "
        "Do not upload private customer information to public demos, "
        "and do not commit customer files to GitHub.")
    )


st.divider()
st.caption(
    tr("CHURNIQ · UiTM research prototype · No customer outreach is automated · "
    "Scores are uncalibrated model estimates · Results are not proof of causation")
)

"""Smoke-test Streamlit navigation even when no private model artifact is installed.

CI must remain independent of the research dataset and user's trained joblib.
"""
from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


def test_business_pages_render_without_private_model():
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    assert len(app.exception) == 0

    navigation = app.sidebar.radio[0]
    pages = [
        "Business Home", "Store Orders (Preview)", "Check Customers", "Customer List",
        "Why Customers Are Flagged", "Follow-up Planner",
        "Global insights", "Research Lab", "Settings",
    ]
    for page in pages:
        app.sidebar.radio[0].set_value(page).run()
        assert len(app.exception) == 0, f"Streamlit page failed: {page}"

def test_business_home_with_realistic_prediction_state():
    """Catch Streamlit magic-expression errors only reached after uploading data."""
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    app.session_state["model_bundle"] = {
        "report": {"model_used": "Tuned XGBoost", "source_rows": 3},
        "features": ["session_count"],
    }
    app.session_state["predictions"] = pd.DataFrame({
        "customer_id": ["A", "B", "C"],
        "predicted_no_purchase_risk": [0.85, 0.56, 0.12],
        "predicted_no_purchase_risk_pct": [85.0, 56.0, 12.0],
        "predicted_no_purchase_next_4_weeks": [1, 1, 0],
        "risk_band": ["High", "Moderate", "Low"],
    })
    app.session_state["customers"] = pd.DataFrame({"session_count": [3, 5, 10]})
    app.session_state["prediction_source"] = "Test customer cohort"
    app.sidebar.radio[0].set_value("Business Home").run()
    assert len(app.exception) == 0


def test_customer_list_with_predictions_and_drilldown_control():
    """The list page must be usable after customer predictions are loaded."""
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    app.session_state["model_bundle"] = {
        "report": {"model_used": "Tuned XGBoost", "source_rows": 3},
        "features": ["session_count"],
    }
    app.session_state["predictions"] = pd.DataFrame({
        "customer_id": ["A", "B", "C"],
        "predicted_no_purchase_risk": [0.85, 0.56, 0.12],
        "predicted_no_purchase_risk_pct": [85.0, 56.0, 12.0],
        "predicted_no_purchase_next_4_weeks": [1, 1, 0],
        "risk_band": ["High", "Moderate", "Low"],
    })
    app.session_state["customers"] = pd.DataFrame({"session_count": [3, 5, 10]})
    app.sidebar.radio[0].set_value("Customer List").run()
    assert len(app.exception) == 0
    assert any(button.label.startswith("Explain churn") for button in app.button)
    app.toggle[0].set_value(True).run()
    assert app.dataframe[0].value["Customer ID"].tolist() == ["A", "B"]
    app.selectbox(key="list_explain_customer").select(1).run()
    app.button(key="list_explain_button").click().run()
    assert not app.exception
    assert app.session_state["focused_customer_idx"] == 1
    app.sidebar.radio[0].set_value("Follow-up Planner").run()
    assert not app.exception
    assert any("Selected record · B" in item.value for item in app.text)

def test_home_displays_predicted_churn_percent_not_observed_rate():
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    app.session_state["model_bundle"] = {
        "report": {"model_used": "Tuned XGBoost", "source_rows": 3},
        "features": ["session_count"],
    }
    app.session_state["predictions"] = pd.DataFrame({
        "customer_id": ["A", "B", "C"],
        "predicted_no_purchase_risk": [0.85, 0.55, 0.12],
        "predicted_no_purchase_risk_pct": [85.0, 55.0, 12.0],
        "predicted_no_purchase_next_4_weeks": [1, 1, 0],
        "risk_band": ["High", "Moderate", "Low"],
    })
    app.session_state["customers"] = pd.DataFrame({"session_count": [3, 5, 10]})
    app.sidebar.radio[0].set_value("Business Home").run()
    assert len(app.exception) == 0
    html = "\n".join(str(element.value) for element in app.markdown)
    assert "Predicted churn" in html
    assert "66.7%" in html


def test_action_planner_has_general_and_customer_recommendations():
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    app.session_state["model_bundle"] = {
        "report": {"model_used": "Tuned XGBoost", "source_rows": 2},
        "features": ["session_count"],
    }
    app.session_state["predictions"] = pd.DataFrame({
        "customer_id": ["A", "B"],
        "predicted_no_purchase_risk": [0.9, 0.4],
        "predicted_no_purchase_risk_pct": [90.0, 40.0],
        "predicted_no_purchase_next_4_weeks": [1, 0],
        "risk_band": ["High", "Moderate"],
    })
    app.session_state["customers"] = pd.DataFrame({"session_count": [3, 5]})
    app.sidebar.radio[0].set_value("Follow-up Planner").run()
    assert len(app.exception) == 0
    html = "\n".join(str(element.value) for element in app.markdown)
    assert "Overall retention plan" in html
    assert "Recommended actions for your customers" in html
    assert len(app.dataframe) >= 1
    assert any("Suggested next step" in df.value.columns for df in app.dataframe)

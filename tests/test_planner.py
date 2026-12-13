"""Verify multilingual controls and session-only planning."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest
from churniq.planner import audience


def test_latest_record_precedes_filter_and_contact_limit():
    rows = pd.DataFrame({"customer_id": ["A", "A", "B", "C"],
                         "predicted_no_purchase_risk": [.99, .2, .9, .8],
                         "period": [1, 0, 0, 0]})
    group, count = audience(rows, (70, 100), 1)
    assert count == 2 and list(group.customer_id) == ["B"]
    assert len(rows) == 4


def test_malay_planning_preserves_analysis():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=70)
    app.session_state["workspace_started"] = True
    app.session_state["model_bundle"] = None
    app.session_state["predictions"] = pd.DataFrame({
        "customer_id": ["A", "B"], "risk_band": ["High", "Low"],
        "predicted_no_purchase_risk": [.9, .2],
        "predicted_no_purchase_risk_pct": [90., 20.],
        "predicted_no_purchase_next_4_weeks": [1, 0],
    })
    app.run()
    app.selectbox(key="language").select("Bahasa Melayu").run()
    assert not app.exception
    assert "Ramalan kehilangan" in str([m.value for m in app.markdown])
    app.sidebar.radio[0].set_value("Campaign planner").run()
    app.number_input(key="plan_cost").set_value(2.5).run()
    assert app.metric[2].value == "RM 2.50"
    next(x for x in app.button if "Tambah senarai" in x.label).click().run()
    app.text_input[0].input("Semak pesanan")
    next(x for x in app.button if x.label == "Simpan susulan").click().run()
    app.selectbox(key="language").select("English").run()
    assert not app.exception
    assert app.session_state["followups"]["A"]["note"] == "Semak pesanan"
    assert len(app.session_state["predictions"]) == 2
    assert app.sidebar.radio[0].value == "Campaign planner"


def test_malay_navigation():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=70)
    app.session_state["workspace_started"] = True
    app.session_state["model_bundle"] = None
    app.run()
    app.selectbox(key="language").select("Bahasa Melayu").run()
    for page in ["Check Customers", "Customer List", "Why Customers Are Flagged",
                 "Global insights", "Follow-up Planner", "Campaign planner",
                 "Store Orders (Preview)", "Research Lab", "Settings", "Business Home"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
        assert app.session_state["language"] == "Bahasa Melayu"

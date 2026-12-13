"""Profile safeguards and optional integration with local research artifacts."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from churniq.profile import period_rows, scenario, guidance, VISITS, PURCHASES

ROOT = Path(__file__).resolve().parents[1]


def test_period_rows_only_one_customer_oldest_first():
    data = pd.DataFrame({"user_id": [1, 2, 1], "time_step": [0, 1, 3]})
    assert period_rows(data, "1").time_step.tolist() == [3, 0]


def test_what_if_keeps_identity_time_and_labels():
    raw = pd.DataFrame({"user_id": [1, 2], "target_event": [0, 1], "time_step": [1, 0],
                        VISITS: [2, 8], PURCHASES: [1, 3], "session_recency_mean": [4., 1.]})
    original = raw.copy()
    trial, changed = scenario({"features": list(raw)}, raw, 0, 1)
    assert set(changed) == {VISITS, PURCHASES, "session_recency_mean"}
    assert trial.iloc[0][VISITS] == 8
    assert trial.iloc[0]["user_id"] == 1 and trial.iloc[0]["target_event"] == 0
    pd.testing.assert_frame_equal(raw, original)


def test_positive_actionable_signals_only():
    local = pd.DataFrame({"feature": ["num__purchase_latent_factor2", "num__cart_count_sum", "num__session_count"],
                          "Shopping signal": ["Hidden", "Basket", "Visits"],
                          "contribution_log_odds": [.9, -.7, .4]})
    assert guidance(local, "High", lambda en, ms: en)[0] == "Visits"
    assert guidance(local, "Low", lambda en, ms: en) is None
    assert guidance(local.iloc[:2], "High", lambda en, ms: en) is None


def test_local_model_views():
    from churniq.model import load, predict
    from churniq.profile import score_pair
    artifact = ROOT / "artifacts/churniq_full_candidate.joblib"
    archive = ROOT / "data/raw/rees46.csv"
    if not artifact.exists() or not archive.exists():
        pytest.skip("Requires local research files")
    model = load(artifact)
    part = pd.read_csv(archive, nrows=100)
    customer = str(part.user_id.iloc[0])
    rows = [part.loc[part.time_step.eq(0)]]
    for chunk in pd.read_csv(archive, chunksize=8192):
        selected = period_rows(chunk, customer)
        rows.append(selected.loc[selected.time_step.gt(0)])
    raw = pd.concat(rows, ignore_index=True)
    assert raw.time_step.nunique() > 1
    result = predict(model, raw, id_column="user_id")
    result["period"] = raw.time_step
    result["observed_churn"] = raw.target_event
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    for key, value in {"workspace_started": True, "model_bundle": model,
                       "predictions": result, "customers": raw, "focused_customer_idx": 0}.items():
        app.session_state[key] = value
    app.run()
    app.sidebar.radio[0].set_value("Why Customers Are Flagged").run()
    assert not app.exception and not app.error
    for lang in ("English", "Bahasa Melayu"):
        app.selectbox(key="language").select(lang).run()
        for mode in ("history", "compare", "simulate"):
            app.radio(key="profile_view").set_value(mode).run()
            assert not app.exception and not app.error, mode
            if mode == "history":
                assert len(app.dataframe[0].value) == raw.time_step.nunique()
            elif mode == "compare":
                assert len(app.metric) == 2
            else:
                assert app.metric[0].value == app.metric[1].value
                visits = app.main.selectbox[1]
                visits.set_value(int(visits.options[-1])).run()
                assert not app.exception and not app.error
                assert len(app.dataframe) > 0
                app.main.button[0].click().run()
                assert not app.exception and app.metric[0].value == app.metric[1].value
    trial, _ = scenario(model, raw, 0, 1)
    scores, vals = score_pair(model, raw.iloc[[0]], trial)
    assert scores[0] == pytest.approx(result.iloc[0]["predicted_no_purchase_risk"] * 100)
    assert scores[1] == pytest.approx(predict(model, trial).iloc[0]["predicted_no_purchase_risk"] * 100)
    assert len(vals) == len(model["selected_names"])
    pd.testing.assert_frame_equal(app.session_state["predictions"], result)

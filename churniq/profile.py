"""Customer-level tools for the bilingual CHURNIQ dashboard."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churniq.business import display_priority
from churniq.explain import explain, top_local
from churniq.language import translate as tr
from churniq.model import predict

VISITS = "session_count_month_lag0"
PURCHASES = "purchase_count_month_lag0"
SCORE = "predicted_no_purchase_risk"
ACTIVITY = ("session_", "inter_session_", "purchase_", "inter_purchase_",
            "haspurchase_", "customer_value_", "transaction_", "cart_", "view_", "click_")


def score_pair(artifact, first, second):
    """Score the two supplied copies and return signed, feature-aligned SHAP values."""
    rows = pd.concat([first, second], ignore_index=True)
    scores = predict(artifact, rows)[SCORE].to_numpy() * 100
    detail = explain(artifact, rows, max_rows=2)
    values = pd.DataFrame(detail["values"].T, columns=["A", "B"])
    values["feature"] = detail["feature_names"]
    values["difference"] = (values["A"] - values["B"]).abs()
    return scores, values.sort_values("difference", ascending=False)


def scenario(artifact, raw, selected, donor):
    """Copy a joint pattern, keeping IDs, labels, calendar and stored data intact."""
    fields = [key for key in artifact["features"] if key.startswith(ACTIVITY)]
    trial = raw.iloc[[selected]].copy()
    for field in fields:
        trial[field] = raw[field].iloc[[donor]].to_numpy()
    return trial, fields


def period_rows(data, customer):
    rows = data.loc[data["user_id"].astype(str).eq(str(customer))]
    return rows.sort_values("time_step", ascending=False).reset_index(drop=True)


@st.cache_data(max_entries=12, show_spinner=False)
def archive_customer(path, stamp, customer):
    """Read only this customer's rows into the history cache."""
    parts = []
    for chunk in pd.read_csv(path, chunksize=8192):
        match = period_rows(chunk, customer)
        if not match.empty:
            parts.append(match.copy())
    if not parts:
        return pd.DataFrame()
    return period_rows(pd.concat(parts), customer)


def history(artifact, raw, results, idx, path, b, labels):
    st.subheader(b("Risk over time", "Risiko mengikut tempoh"))
    if "period" not in results:
        st.info(b("Choose the REES46 archive for a verified period order. This selection has no verified timeline.",
                  "Pilih arkib REES46 untuk susunan tempoh yang disahkan. Pilihan ini tiada garis masa yang disahkan."))
        return
    customer = results.iloc[idx]["customer_id"]
    if results["period"].nunique() > 1:
        rows = period_rows(raw, customer)
    elif path.exists():
        with st.spinner(b("Finding earlier periods…", "Mencari tempoh terdahulu…")):
            rows = archive_customer(path, path.stat().st_mtime_ns, customer)
    else:
        rows = period_rows(raw, customer)
    if rows.empty:
        st.info(b("No history available.", "Tiada sejarah tersedia."))
        return
    st.caption(b("Historical replay with the same saved model, including training observations. P0 is newest. Missing periods are left blank.",
                 "Analisis sejarah dengan model tersimpan yang sama, termasuk rekod latihan. P0 paling terkini. Tempoh tanpa data dibiarkan kosong."))
    scores = predict(artifact, rows)[SCORE].to_numpy() * 100
    periods = rows["time_step"].astype(int)
    if len(rows) > 1:
        delta = scores[-1] - scores[-2]
        st.metric(b("Latest score vs previous observation", "Skor terkini berbanding rekod sebelumnya"),
                  f"{scores[-1]:.1f} / 100", f"{delta:+.1f} " + b("points", "mata"), delta_color="inverse")
        series = pd.Series(scores, index=periods).reindex(range(max(periods), -1, -1))
        fig = go.Figure(go.Scatter(x=[f"P{x}" for x in series.index], y=series.values,
                        mode="lines+markers", line=dict(color="#6ce3cf", width=3),
                        marker=dict(size=9), hovertemplate="%{x} · %{y:.1f}/100<extra></extra>"))
        for level in (40, 70):
            fig.add_hline(y=level, line_dash="dot", line_color="#82949e")
        fig.update_layout(height=245, margin=dict(l=8, r=10, t=10, b=8),
                          yaxis=dict(range=[-3, 103], title=tr("Risk score")))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(b("Only one observation exists. A trend requires two or more.",
                  "Hanya satu rekod tersedia. Trend memerlukan sekurang-kurangnya dua rekod."))
    detail = explain(artifact, rows, max_rows=len(rows))
    names = labels(pd.Series(detail["feature_names"]))
    leading = []
    for values in detail["values"]:
        pos = int(np.abs(values).argmax())
        leading.append(("↑ " if values[pos] > 0 else "↓ " if values[pos] < 0 else "") + names.iloc[pos])
    frame = pd.DataFrame({tr("Period"): "P" + periods.astype(str),
                          tr("Risk score"): scores.round(1),
                          b("Visits", "Lawatan"): rows[VISITS],
                          b("Purchases", "Pembelian"): rows[PURCHASES],
                          b("Strongest SHAP signal", "Faktor SHAP utama"): leading})
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.caption(b("Visits and purchases refer to the latest month in each record. Arrows show the direction of the strongest contribution, not the change over time.",
                 "Lawatan dan pembelian merujuk kepada bulan terkini setiap rekod. Anak panah menunjukkan arah sumbangan terbesar, bukan perubahan merentas masa."))


def guidance(local, band, b):
    """Map the strongest positive, actionable signal to a check and a conditional action."""
    ideas = [
        (("cart_",), b("Check for an unfinished basket or checkout errors. If items remain and contact is permitted, offer checkout help.",
                       "Semak troli yang belum selesai atau ralat bayaran. Jika masih ada item dan kebenaran diberi, tawarkan bantuan bayaran.")),
        (("purchase_", "haspurchase", "transaction_", "customer_value_"),
         b("Check the last order and any returns. If a usual reorder is overdue, offer a relevant reminder with consent.",
           "Semak pesanan terakhir dan pemulangan. Jika pembelian semula lewat, tawarkan peringatan yang berkaitan dengan izin.")),
        (("session_", "view_", "click_"),
         b("Check whether visits have slowed. If so, test a reminder about a previously viewed category with customers who opted in.",
           "Semak sama ada lawatan berkurang. Jika ya, uji peringatan kategori yang pernah dilihat bagi pelanggan yang memberi izin.")),
    ]
    if band == "Low":
        return None
    for _, row in local.sort_values("contribution_log_odds", ascending=False).iterrows():
        if row["contribution_log_odds"] <= 0:
            break
        name = row["feature"].removeprefix("num__")
        if "latent" in name:
            continue
        for prefixes, advice in ideas:
            if name.startswith(prefixes):
                return row["Shopping signal"], advice
    return None


def pair_chart(values, names, legends, b):
    top = values.head(6).iloc[::-1]
    fig = go.Figure()
    for col, title, color in zip(("A", "B"), legends, ("#61ddca", "#ffb37c")):
        fig.add_bar(x=top[col], y=names.loc[top.index], name=title,
                    orientation="h", marker_color=color, customdata=top["feature"],
                    hovertemplate="%{customdata}<br>%{x:+.3f}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", height=390, margin=dict(l=0, r=8, t=8, b=4),
                      legend=dict(orientation="h", y=1.16),
                      xaxis_title=b("SHAP contribution · log-odds", "Sumbangan SHAP · log odds"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(b("Six largest contribution differences. Left lowers the score and right raises it. Values are not percentage points.",
                 "Enam perbezaan sumbangan terbesar. Kiri menurunkan skor dan kanan menaikkannya. Nilai ini bukan mata peratusan."))


def compare(artifact, raw, result, idx, b, labels, record_label):
    st.subheader(b("Compare two customers", "Bandingkan dua pelanggan"))
    row = result.iloc[idx]
    peers = result.loc[result.customer_id.ne(row.customer_id)]
    if "period" in result:
        peers = peers.loc[peers.period.eq(row.period)]
        st.caption(b("Both customers use the same historical period.", "Kedua-dua pelanggan daripada tempoh yang sama."))
    query = st.text_input(b("Find customer B by ID", "Cari pelanggan B melalui ID"), key="peer_search")
    if query:
        peers = peers.loc[peers.customer_id.astype(str).str.contains(query, case=False, regex=False)]
    if peers.empty:
        st.info(b("No other matching customer. Try another ID.", "Tiada pelanggan lain yang sepadan. Cuba ID lain."))
        return
    peers = peers.sort_values(SCORE, ascending=row[SCORE] >= .5)
    options = peers.index[:500].tolist()
    if query:
        options = list(dict.fromkeys(peers.index[peers.customer_id.astype(str).eq(query)].tolist() + options))
    other = st.selectbox(b("Customer B · search to narrow the first 500 matches",
                           "Pelanggan B · cari untuk mengecilkan 500 padanan pertama"),
                         options, format_func=lambda i: record_label(result, i))
    scores, values = score_pair(artifact, raw.iloc[[idx]], raw.iloc[[other]])
    for col, key, i, score in zip(st.columns(2), ("A", "B"), [idx, other], scores):
        item = result.iloc[i]
        col.metric(f"{key} · {item.customer_id}", f"{score:.1f} / 100")
        col.caption(tr(display_priority(item.risk_band)))
    names = labels(values["feature"])
    pair_chart(values, names, ["A", "B"], b)
    with st.expander(b("All feature contributions", "Semua sumbangan ciri")):
        st.dataframe(values[["feature", "A", "B"]], hide_index=True, use_container_width=True)


def reset_counts(idx, visits, purchases):
    st.session_state[f"what_visits_{idx}"] = visits
    st.session_state[f"what_purchases_{idx}_{visits}"] = purchases


def simulate(artifact, raw, result, idx, b, labels):
    st.subheader(b("What if activity changed?", "Bagaimana jika aktiviti berubah?"))
    st.caption(b("Test a pattern observed in the selected data. Visit and purchase counts are for the latest month of each record. Related activity fields move together. Dates stay fixed.",
                 "Uji corak sebenar daripada data terpilih. Bilangan lawatan dan pembelian merujuk kepada bulan terakhir setiap rekod. Medan aktiviti berkaitan berubah bersama. Tarikh dikekalkan."))
    if not {VISITS, PURCHASES}.issubset(raw.columns):
        st.info(b("This file lacks the required monthly counts.", "Fail ini tiada bilangan bulanan yang diperlukan."))
        return
    pool = raw[[VISITS, PURCHASES]].apply(pd.to_numeric, errors="coerce").dropna()
    pool = pool.loc[((pool >= 0) & (pool % 1 == 0)).all(axis=1)]
    if "period" in result:
        pool = pool.loc[pool.index.intersection(result.index[result.period.eq(result.iloc[idx].period)])]
    if idx not in pool.index or len(pool) < 2:
        st.info(b("Two complete records are needed.", "Dua rekod lengkap diperlukan."))
        return
    original = pool.loc[idx]
    left, right = st.columns(2)
    visits = sorted(pool[VISITS].astype(int).unique().tolist())
    v = left.selectbox(b("Monthly visits", "Lawatan bulanan"), visits, index=visits.index(int(original[VISITS])), key=f"what_visits_{idx}")
    matching = pool.loc[pool[VISITS].eq(v)]
    purchases = sorted(matching[PURCHASES].astype(int).unique().tolist())
    q = right.selectbox(b("Monthly purchases", "Pembelian bulanan"), purchases,
                        index=min(range(len(purchases)), key=lambda i: abs(purchases[i]-original[PURCHASES])),
                        key=f"what_purchases_{idx}_{v}")
    baseline = (int(original[VISITS]), int(original[PURCHASES]))
    st.caption(b("Original visits / purchases", "Lawatan / pembelian asal") + f" · {baseline[0]} / {baseline[1]}")
    donor = idx if (v, q) == baseline else matching.index[matching[PURCHASES].eq(q)][0]
    if donor != idx:
        st.button(b("Restore original counts", "Pulihkan bilangan asal"),
                  on_click=reset_counts, args=(idx, *baseline))
    trial, fields = scenario(artifact, raw, idx, donor)
    actual = raw.iloc[[idx]]
    scores, values = score_pair(artifact, actual, trial)
    legends = [b("Original", "Asal"), b("Simulated", "Simulasi")]
    a, c = st.columns(2)
    a.metric(legends[0], f"{scores[0]:.1f} / 100")
    c.metric(legends[1], f"{scores[1]:.1f} / 100", f"{scores[1]-scores[0]:+.1f}", delta_color="inverse")
    st.warning(b("Sensitivity check only. The first matching record supplies the activity pattern. This hybrid may never occur and cannot predict a campaign’s effect. No records are edited.",
                 "Semakan sensitiviti sahaja. Rekod pertama yang sepadan membekalkan corak aktiviti. Gabungan ini mungkin tidak berlaku dan tidak meramal kesan kempen. Rekod asal tidak diubah."))
    if donor == idx:
        st.info(b("Choose a different count to see the score and SHAP changes.", "Pilih bilangan lain untuk melihat perubahan skor dan SHAP."))
    else:
        pair_chart(values, labels(values["feature"]), legends, b)
        with st.expander(b("Inspect changed inputs", "Lihat input yang berubah")):
            changes = actual[fields].T.compare(trial[fields].T)
            changes.columns = legends
            st.dataframe(changes, use_container_width=True)

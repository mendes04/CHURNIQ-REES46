"""Session-only campaign planning. A simulation never edits model decisions."""
import pandas as pd
import streamlit as st

from churniq.business import recommended_actions_for_customers
from churniq.language import table, translate as tr


def audience(result, bounds, limit):
    # Deduplicate before filtering to avoid targeting a customer on an old score.
    if "period" in result:
        ordered = result.sort_values("period", kind="stable")
    else:
        ordered = result.sort_values("predicted_no_purchase_risk", ascending=False, kind="stable")
    unique = ordered.drop_duplicates("customer_id")
    scores = unique["predicted_no_purchase_risk"] * 100
    eligible = unique.loc[scores.between(*bounds)].sort_values(
        "predicted_no_purchase_risk", ascending=False, kind="stable")
    return eligible.head(limit), len(eligible)


def render(result, go_to, b):
    st.subheader(b("Campaign planner", "Perancang kempen"))
    st.caption(b("Try a targeting rule. Scores stay unchanged and no messages are sent.",
                 "Cuba kriteria sasaran. Skor kekal sama dan tiada mesej dihantar."))
    if result is None or result.empty:
        st.button(b("Choose data", "Pilih data"), on_click=go_to, args=("Check Customers",))
        return
    state = st.session_state
    tasks = state.setdefault("followups", {})
    maximum = int(result["customer_id"].nunique())
    bounds = st.slider(b("Risk score range", "Julat skor risiko"), 0, 100, (70, 100), key="plan_range")
    left, right = st.columns(2)
    cap = left.number_input(b("Contact limit", "Had pelanggan"), 1, maximum, min(100, maximum), key="plan_limit")
    cost = right.number_input(b("Cost per contact (RM)", "Kos setiap pelanggan (RM)"),
                              min_value=0.0, step=0.10, key="plan_cost")
    chosen, count = audience(result, bounds, cap)
    a, c, d = st.columns(3)
    a.metric(b("Eligible", "Layak"), f"{count:,}")
    c.metric(b("Shortlisted", "Disenarai pendek"), f"{len(chosen):,}")
    d.metric(b("Estimated cost", "Anggaran kos"), f"RM {len(chosen)*cost:,.2f}")
    st.caption(b("One record per ID, highest scores first. With period data we use the newest record. Otherwise we use each ID’s highest score. Confirm contact permission before use.",
                 "Satu rekod setiap ID, skor tertinggi dahulu. Rekod terkini digunakan jika tempoh tersedia. Jika tiada, skor tertinggi setiap ID digunakan. Sahkan izin sebelum menghubungi pelanggan."))
    if chosen.empty:
        st.info(b("Widen the range to find customers.", "Luaskan julat untuk mencari pelanggan."))
    else:
        view = table(recommended_actions_for_customers(chosen))
        st.dataframe(view, hide_index=True, use_container_width=True, height=235)
        st.download_button(b("Download shortlist", "Muat turun senarai pendek"),
                           view.to_csv(index=False), "churniq_shortlist.csv", "text/csv")
        if st.button(b("Add shortlist to follow-ups", "Tambah senarai untuk tindakan susulan"), type="primary"):
            for idx, customer in chosen["customer_id"].items():
                tasks.setdefault(str(customer), {"idx": int(idx), "status": "Pending", "note": ""})
    st.divider()
    st.subheader(b("Follow-up tracker", "Penjejak susulan"))
    st.caption(b("Session only. Download your work before refreshing, clearing or switching data.",
                 "Sesi ini sahaja. Muat turun kerja sebelum memuat semula, mengosongkan atau menukar data."))
    if not tasks:
        st.info(b("Add a shortlist or save a record from Local SHAP.", "Tambah senarai pendek atau simpan rekod daripada SHAP individu."))
        return
    labels = {"Pending": b("Pending", "Belum mula"), "Reviewing": b("Reviewing", "Dalam semakan"),
              "Completed": b("Completed", "Selesai"), "Skip": b("Skip", "Langkau")}
    customer = st.selectbox(tr("Customer ID"), list(tasks), key="task_customer")
    item = tasks[customer]
    with st.form("task_" + str(item["idx"])):
        status = st.selectbox("Status", list(labels), index=list(labels).index(item["status"]),
                              format_func=labels.get)
        note = st.text_input(b("Next step or note", "Langkah seterusnya atau nota"), item["note"], max_chars=240)
        if st.form_submit_button(b("Save follow-up", "Simpan susulan")):
            item.update(status=status, note=note)
            st.success(b("Follow-up saved for this session.", "Susulan disimpan untuk sesi ini."))
    st.button(b("Explain this record", "Terangkan rekod ini"), on_click=go_to,
              args=("Why Customers Are Flagged", item["idx"]))
    done = sum(row["status"] == "Completed" for row in tasks.values())
    st.progress(done / len(tasks), text=f"{done} / {len(tasks)} " + b("completed", "selesai"))
    log = pd.DataFrame([{tr("Customer ID"): cid, "Status": labels[row["status"]],
                         b("Note", "Nota"): row["note"]} for cid, row in tasks.items()])
    st.dataframe(log, hide_index=True, use_container_width=True)
    st.download_button(b("Download follow-ups", "Muat turun susulan"), log.to_csv(index=False),
                       "churniq_followups.csv", "text/csv")

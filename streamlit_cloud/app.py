import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from schema import EXAMPLES, FIELDS, TIMING

st.set_page_config(page_title="Order review | Satisfaction", layout="wide")
st.html("""<style>
.block-container{max-width:1190px;padding-top:3.8rem}
.banner{background:linear-gradient(110deg,#102b39,#11565c);padding:26px 32px;border-radius:18px;color:white;margin-bottom:8px}
.banner strong{font-size:clamp(25px,3vw,38px);letter-spacing:-1px;line-height:1.5}
.tag{font-size:11px;font-weight:700;letter-spacing:2px;color:#80e8cd}
.score{border-radius:16px;padding:24px;color:#102b39;background:var(--tone)}
.score b{font-size:58px;letter-spacing:-3px;line-height:1.25}
.score small{font-size:17px;font-weight:600}
.score .tag{color:#284956}
.track{height:7px;border-radius:8px;background:#ffffffab;margin:12px 0}
.track div{height:100%;border-radius:8px;background:#126861}
</style>""")
st.html("""<div class="banner"><div class="tag">ORDER ANALYTICS &nbsp; / &nbsp; OLIST</div>
<strong>Customer satisfaction</strong><br>Estimate a review from 1 to 5 stars and explore what changes it.</div>""")

@st.cache_resource
def load_models():
    return joblib.load(Path(__file__).with_name("model.pkl"))


def fill(order, timing):
    st.session_state.update(order)
    st.session_state.known = timing is not None
    st.session_state.days, st.session_state.late = timing or (10, 0)


typical = list(EXAMPLES.values())[1]
if "known" not in st.session_state:
    fill(typical, (16, 0))

st.markdown("**Quick check** · Compare the same order with different delivery dates")
scenarios = {"Low": (40, 25), "Average": (23, 2), "Good": (16, 0), "High": (3, -10)}
for col, (label, timing) in zip(st.columns(4), scenarios.items()):
    col.button(label, on_click=fill, args=(typical, timing), width="stretch")
with st.expander("More examples · Order details only"):
    for col, (label, row) in zip(st.columns(3), EXAMPLES.items()):
        col.button(label, on_click=fill, args=(row, None), width="stretch")

left, right = st.columns([1.2, 1], gap="large")
with left:
    st.subheader("Order details")
    known = st.toggle("Include actual or hypothetical delivery", key="known")
    if known:
        a, b = st.columns(2)
        days = a.number_input("Days from purchase to arrival", 0, 365, key="days")
        late = b.number_input("Days early (−) or late (+)", -365, 365, key="late")
        st.caption("Enter 0 for on time. Use a negative number for early arrival.")
    values = {}
    for title, keys in [("Payment · BRL", list(FIELDS)[:5]),
                        ("Product listing", list(FIELDS)[5:8]),
                        ("Package", list(FIELDS)[8:])]:
        with st.expander(title, expanded=title.startswith("Payment")):
            cols = st.columns(2)
            for i, key in enumerate(keys):
                name, kind, _, hint = FIELDS[key]
                minimum = 0.0 if kind == "float" else int(key == "payment_sequential")
                values[key] = cols[i % 2].number_input(name, min_value=minimum, key=key, help=hint)
    st.button("Reset order", on_click=fill, args=(typical, (16, 0)))

with right:
    st.subheader("Review estimate")
    if known and late > days:
        st.warning("Days late cannot exceed the total time since purchase.")
        st.stop()
    if known:
        values.update(dict(zip(TIMING, (days, late))))
    mode = "delivery" if known else "order"
    model = load_models()[mode]
    reference = dict(typical)
    if known:
        reference.update(transit_days=12, days_late=0)
    rows = [values] + [dict(values, **{k: reference[k]}) for k in values]
    predictions = model.predict(pd.DataFrame(rows)).clip(1, 5)
    score = round(float(predictions[0]), 2)
    if score < 2.5:
        band, tone, note = "Low", "#ffe3da", "A poor review is a risk. Check for unresolved issues and contact the customer."
    elif score < 3.5:
        band, tone, note = "Average", "#fff0cf", "The outlook is mixed. Ask what fell short before assuming the order went well."
    elif score < 4.1:
        band, tone, note = "Good", "#e0ecff", "A positive review looks plausible. Confirm the item arrived as described."
    else:
        band, tone, note = "High", "#d2f5e9", "The outlook is positive. Invite feedback and check whether the customer would order again."
    st.html(f"""<div class="score" style="--tone:{tone}"><div class="tag">{band.upper()} · BALANCED ESTIMATE</div>
    <b>{score:.2f}</b> <small>/ 5 stars</small>
    <div class="track"><div style="width:{(score-1)*25}%"></div></div>
    <strong>Conclusion</strong><br>{note}</div>""")
    if known and late > 0:
        st.caption(f"Arrival is {late} day(s) late. Review the promised date and delivery updates.")
    elif not known:
        st.caption("Order details alone have limited predictive power. Delivery timing is excluded.")
    st.markdown("**What changes the score?**")
    st.caption("Each change below replaces one input and keeps the rest fixed. These comparisons cannot establish cause.")
    labels = {k: v[0] for k, v in FIELDS.items()}
    labels.update(transit_days="Days to arrival", days_late="Days late")
    changes = []
    for key, alternative in zip(values, predictions[1:]):
        if known and key == "transit_days" and late > reference[key]:
            continue
        delta = alternative - predictions[0]
        if abs(delta) >= .005:
            changes.append((abs(delta), f"{labels[key]}  {values[key]:g} → {reference[key]:g}  **{delta:+.2f} ★**"))
    for _, line in sorted(changes, reverse=True)[:4]:
        st.markdown(line)
    if not changes:
        st.caption("No measurable change against the example values.")
    st.divider()
    st.caption("Updates automatically · Historical Brazilian orders · Individual reviews may differ substantially.")

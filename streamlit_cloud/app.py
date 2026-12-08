"""Standalone Streamlit app: loads the exported model directly, so it needs no
ZenML, MLflow or running server and can be hosted on Streamlit Community Cloud."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.pkl"

st.set_page_config(
    page_title="Customer Satisfaction Predictor", page_icon="◼", layout="centered"
)

# ---------------------------------------------------------------- look & feel
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background: linear-gradient(180deg, #1a1a1a 0%, #0a0a0a 38%, #000000 100%); color: #e5e5e5; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 2.5rem; padding-bottom: 4rem; }

.hero { margin-bottom: 1.6rem; }
.hero h1 { font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; color: #f5f5f5; margin: 0 0 .4rem 0; }
.hero p { color: #9a9a9a; font-size: 1.02rem; line-height: 1.55; margin: 0; }

.section { margin: 1.6rem 0 .5rem 0; font-size: .78rem; font-weight: 600; letter-spacing: .12em;
           text-transform: uppercase; color: #8a8a8a; border-bottom: 1px solid #262626; padding-bottom: .4rem; }

label, [data-testid="stWidgetLabel"] p { color: #cfcfcf !important; font-weight: 500; font-size: .92rem; }
div[data-baseweb="input"], div[data-baseweb="base-input"] { background: #111111 !important; border-radius: 10px !important; }
div[data-baseweb="input"] { border: 1px solid #2c2c2c !important; }
div[data-baseweb="input"]:focus-within { border-color: #9a9a9a !important; }
input { color: #f0f0f0 !important; }
input::placeholder { color: #5f5f5f !important; }
[data-testid="stNumberInput"] button { background: #1b1b1b !important; color: #bdbdbd !important; border: none !important; }

.stButton > button { width: 100%; border-radius: 10px; border: 1px solid #333; background: #161616; color: #d6d6d6;
                     font-weight: 500; padding: .55rem 1rem; transition: all .15s ease; }
.stButton > button:hover { background: #222; border-color: #6b6b6b; color: #fff; }
.stButton > button[kind="primary"] { background: #ececec; color: #0a0a0a; border: none; font-weight: 600; }
.stButton > button[kind="primary"]:hover { background: #ffffff; color: #000; }

.result { margin-top: 1.4rem; padding: 1.8rem 1.6rem; border-radius: 16px; border: 1px solid #2c2c2c;
          background: linear-gradient(135deg, #222222 0%, #101010 100%); box-shadow: 0 10px 40px rgba(0,0,0,.55); }
.result .kicker { font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: #8a8a8a; font-weight: 600; }
.result .big { font-size: 3.2rem; font-weight: 700; letter-spacing: -0.03em; color: #fafafa; line-height: 1.1; margin: .3rem 0; }
.result .big span { font-size: 1.3rem; color: #8a8a8a; font-weight: 500; }
.result .stars { font-size: 1.5rem; letter-spacing: .15em; margin: .2rem 0 .9rem 0; }
.result .stars .on { color: #f2f2f2; } .result .stars .off { color: #3a3a3a; }
.result .words { font-size: 1.12rem; line-height: 1.6; color: #dcdcdc; }
.result .note { margin-top: 1rem; font-size: .82rem; color: #6f6f6f; }
.hint { color: #7a7a7a; font-size: .85rem; margin: .2rem 0 .6rem 0; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    # A model fitted with an older LightGBM stores `_n_classes = None`, which newer
    # LightGBM versions cannot handle when predicting. -1 is the current default.
    if hasattr(model, "_n_classes") and model._n_classes is None:
        model._n_classes = -1
    return model


# ------------------------------------------------------------------- the form
# key -> (label, kind, placeholder, help)
FIELDS = {
    "payment_value": ("Total amount paid", "float", "e.g. 150.00", "Everything the customer paid for the order."),
    "payment_installments": ("Number of installments", "int", "e.g. 2", "How many instalments the payment was split into (1 = paid at once)."),
    "payment_sequential": ("Payment methods used", "int", "e.g. 1", "How many separate payments were used (card + voucher = 2)."),
    "price": ("Item price", "float", "e.g. 120.00", "Price of the product itself."),
    "freight_value": ("Shipping cost", "float", "e.g. 25.00", "What the delivery cost."),
    "product_name_lenght": ("Product title length", "int", "e.g. 45", "Number of characters in the product title."),
    "product_description_lenght": ("Product description length", "int", "e.g. 600", "Number of characters in the product description."),
    "product_photos_qty": ("Number of photos", "int", "e.g. 2", "Photos shown on the product page."),
    "product_weight_g": ("Weight (grams)", "int", "e.g. 900", "1000 g = 1 kg."),
    "product_length_cm": ("Package length (cm)", "int", "e.g. 30", ""),
    "product_height_cm": ("Package height (cm)", "int", "e.g. 15", ""),
    "product_width_cm": ("Package width (cm)", "int", "e.g. 20", ""),
}

EXAMPLES = {
    "Small, low-cost order": dict(
        payment_value=45.0, payment_installments=1, payment_sequential=1, price=29.9,
        freight_value=12.0, product_name_lenght=38, product_description_lenght=300,
        product_photos_qty=1, product_weight_g=150, product_length_cm=16,
        product_height_cm=5, product_width_cm=11,
    ),
    "Everyday mid-range order": dict(
        payment_value=150.0, payment_installments=2, payment_sequential=1, price=120.0,
        freight_value=25.0, product_name_lenght=45, product_description_lenght=600,
        product_photos_qty=2, product_weight_g=900, product_length_cm=30,
        product_height_cm=15, product_width_cm=20,
    ),
    "Large, heavy, expensive order": dict(
        payment_value=780.0, payment_installments=8, payment_sequential=1, price=699.0,
        freight_value=81.0, product_name_lenght=55, product_description_lenght=1200,
        product_photos_qty=5, product_weight_g=14000, product_length_cm=70,
        product_height_cm=40, product_width_cm=45,
    ),
}


def fill_example(name: str) -> None:
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value
    st.session_state.pop("score", None)


def clear_form() -> None:
    for key in FIELDS:
        st.session_state[key] = None
    st.session_state.pop("score", None)


def field(key: str):
    label, kind, placeholder, help_text = FIELDS[key]
    common = dict(value=None, placeholder=placeholder, key=key, help=help_text or None)
    if kind == "float":
        return st.number_input(label, min_value=0.0, step=1.0, format="%.2f", **common)
    return st.number_input(label, min_value=0, step=1, **common)


def describe(score: float) -> str:
    if score >= 4.4:
        return "They will very likely be delighted with this order."
    if score >= 3.9:
        return "They will probably be happy with this order."
    if score >= 3.2:
        return "Their experience could go either way - a mixed rating is likely."
    if score >= 2.5:
        return "They are more likely to be disappointed than pleased."
    return "They are likely to be unhappy with this order."


st.markdown(
    """
<div class="hero">
  <h1>Will this customer be happy?</h1>
  <p>Describe an order below and get an estimate of the rating the customer is likely to leave,
  from 1 to 5 stars. No technical knowledge needed - or just tap an example to see how it works.</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="section">Try an example</div>', unsafe_allow_html=True)
cols = st.columns(len(EXAMPLES))
for col, name in zip(cols, EXAMPLES):
    col.button(name, on_click=fill_example, args=(name,), key=f"ex_{name}")

st.markdown('<div class="section">Payment</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    field("payment_value")
    field("payment_sequential")
with c2:
    field("payment_installments")
    field("price")
field("freight_value")

st.markdown('<div class="section">Product listing</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    field("product_name_lenght")
with c2:
    field("product_description_lenght")
with c3:
    field("product_photos_qty")

st.markdown('<div class="section">Package</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1:
    field("product_weight_g")
with c2:
    field("product_length_cm")
with c3:
    field("product_height_cm")
with c4:
    field("product_width_cm")

st.write("")
b1, b2 = st.columns([3, 1])
predict = b1.button("Predict customer rating", type="primary", key="predict")
b2.button("Clear", on_click=clear_form, key="clear")

if predict:
    values = {key: st.session_state.get(key) for key in FIELDS}
    missing = [FIELDS[k][0] for k, v in values.items() if v is None]
    if missing:
        st.session_state.pop("score", None)
        st.warning(
            "Please fill in every box, or tap one of the examples above. "
            f"Still empty: {', '.join(missing)}."
        )
    else:
        df = pd.DataFrame({k: [v] for k, v in values.items()})
        raw = float(load_model().predict(df)[0])
        st.session_state["score"] = min(max(raw, 1.0), 5.0)  # ratings run from 1 to 5

if "score" in st.session_state:
    score = st.session_state["score"]
    filled = int(round(score))
    stars = '<span class="on">' + "★" * filled + '</span><span class="off">' + "★" * (5 - filled) + "</span>"
    st.markdown(
        f"""
<div class="result">
  <div class="kicker">Estimated customer rating</div>
  <div class="big">{score:.1f}<span> out of 5</span></div>
  <div class="stars">{stars}</div>
  <div class="words">The customer is likely to rate this order about <b>{score:.1f} out of 5</b>.
  {describe(score)}</div>
  <div class="note">This is an estimate based on patterns in past orders, not a guarantee.</div>
</div>
""",
        unsafe_allow_html=True,
    )

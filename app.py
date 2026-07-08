# ============================================================
# Telecom Crowd Prediction System - Streamlit App
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Telecom Crowd Prediction",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Minimal CSS — works in both Light & Dark Mode
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Metric card base */
    .metric-card {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 8px;
    }
    .metric-card .label {
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        opacity: 0.65;
        margin-bottom: 6px;
    }
    .metric-card .value {
        font-size: 28px;
        font-weight: 700;
        color: #2563EB;
    }

    /* Result card */
    .result-card {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 28px 32px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-top: 16px;
    }
    .result-card h2 {
        margin: 0 0 4px 0;
        font-size: 26px;
    }
    .result-card .confidence {
        font-size: 15px;
        opacity: 0.7;
        margin-top: 6px;
    }

    /* Recommendation card */
    .rec-card {
        border-left: 4px solid #2563EB;
        border-radius: 0 10px 10px 0;
        padding: 16px 20px;
        margin-top: 16px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .rec-card h4 { margin: 0 0 8px 0; font-size: 15px; opacity: 0.7; }
    .rec-card ul { margin: 0; padding-left: 18px; }
    .rec-card li { margin-bottom: 4px; font-size: 14px; }

    /* Info card for model/about */
    .info-card {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 12px;
    }
    .info-row {
        display: flex;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid rgba(128,128,128,0.12);
        font-size: 15px;
    }
    .info-row:last-child { border-bottom: none; }
    .info-row .key   { font-weight: 600; }
    .info-row .val   { opacity: 0.8; }

    /* Page title */
    .page-title {
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .page-sub {
        font-size: 15px;
        opacity: 0.6;
        margin-bottom: 24px;
    }
    hr.divider {
        border: none;
        border-top: 1px solid rgba(128,128,128,0.2);
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load Artifacts
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    le     = joblib.load("label_encoder.pkl")
    return model, scaler, le

@st.cache_data
def load_dataset():
    df = pd.read_csv("telecom_crowd_dataset.csv")
    return df

# Check if model files exist
model_ready = (
    os.path.exists("model.pkl") and
    os.path.exists("scaler.pkl") and
    os.path.exists("label_encoder.pkl")
)

if model_ready:
    model, scaler, le = load_artifacts()
    df_raw = load_dataset()
else:
    model = scaler = le = df_raw = None

# ─────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Telecom Crowd")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠 Home", "🔮 Prediction"],
        label_visibility="collapsed",
    )


# ─────────────────────────────────────────────
# Helper: compute accuracy from saved model
# ─────────────────────────────────────────────
@st.cache_data
def compute_accuracy():
    if not model_ready:
        return None
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score
    df = pd.read_csv("telecom_crowd_dataset.csv")
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    df["Day_Type"] = df["Day_Type"].map({"Weekday": 0, "Weekend": 1})
    _le = LabelEncoder()
    df["Crowd_Level"] = _le.fit_transform(df["Crowd_Level"])
    X = df[["Current_Users", "Hour", "Day_Type", "Avg_Session_Duration", "Total_Sessions"]]
    y = df["Crowd_Level"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    return round(accuracy_score(y_test, y_pred) * 100, 2)

# ─────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown('<div class="page-title">📡 Telecom Crowd Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">An intelligent ML system that predicts network crowd levels '
        'to help telecom operators manage bandwidth and improve service quality.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Metric cards
    total_records = len(df_raw) if df_raw is not None else "—"
    accuracy_val  = f"{compute_accuracy()}%" if model_ready else "—"
    algorithm     = "Random Forest"
    classes       = "Low / Medium / High"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Total Records</div>
            <div class="value">{total_records}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Model Accuracy</div>
            <div class="value">{accuracy_val}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Algorithm</div>
            <div class="value" style="font-size:18px;">{algorithm}</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Prediction Classes</div>
            <div class="value" style="font-size:16px;">{classes}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("### How It Works")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**📥 Input Data**")
        st.markdown("Enter current network usage parameters like active users, hour, and session details.")
    with col_b:
        st.markdown("**⚙️ ML Processing**")
        st.markdown("The Random Forest model analyses the inputs and predicts the crowd level in real time.")
    with col_c:
        st.markdown("**📋 Recommendation**")
        st.markdown("Based on the prediction, actionable network management recommendations are provided.")

# ─────────────────────────────────────────────
# PAGE: PREDICTION
# ─────────────────────────────────────────────
elif page == "🔮 Prediction":
    st.markdown('<div class="page-title">🔮 Crowd Level Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Fill in the network parameters below and click Predict.</div>', unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    if not model_ready:
        st.error("⚠️ Model files not found. Please run `python train_model.py` first.")
        st.stop()

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            current_users = st.number_input(
                "👥 Current Users",
                min_value=0, max_value=1000, value=100, step=1,
                help="Number of active users currently on the network."
            )
            hour = st.slider(
                "🕐 Hour of Day",
                min_value=0, max_value=23, value=12,
                help="Hour in 24-hour format (0 = midnight, 23 = 11 PM)."
            )
            day_type = st.selectbox(
                "📅 Day Type",
                options=["Weekday", "Weekend"],
                help="Select whether today is a weekday or weekend."
            )

        with col2:
            avg_session = st.number_input(
                "⏱️ Avg Session Duration (mins)",
                min_value=0.0, max_value=300.0, value=30.0, step=0.5,
                help="Average duration of a user session in minutes."
            )
            total_sessions = st.number_input(
                "📶 Total Sessions",
                min_value=0, max_value=5000, value=200, step=1,
                help="Total number of sessions currently active."
            )

        st.markdown("")
        submitted = st.form_submit_button(
            "🔍  Predict Crowd Level",
            use_container_width=True,
            type="primary",
        )

    if submitted:
        # Prepare input
        day_encoded = 0 if day_type == "Weekday" else 1
        input_data  = np.array([[current_users, hour, day_encoded, avg_session, total_sessions]])
        input_scaled = scaler.transform(input_data)

        prediction  = model.predict(input_scaled)[0]
        proba       = model.predict_proba(input_scaled)[0]
        confidence  = round(float(proba[prediction]) * 100, 1)
        label       = le.inverse_transform([prediction])[0]

        # Visual styling per class
        crowd_config = {
            "Low":    {"icon": "🟢", "color": "#16a34a", "border": "#bbf7d0"},
            "Medium": {"icon": "🟡", "color": "#ca8a04", "border": "#fef08a"},
            "High":   {"icon": "🔴", "color": "#dc2626", "border": "#fecaca"},
        }
        cfg = crowd_config.get(label, {"icon": "⚪", "color": "#2563EB", "border": "#bfdbfe"})

        st.markdown(f"""
        <div class="result-card" style="border-color:{cfg['border']};">
            <h2>{cfg['icon']} {label} Crowd</h2>
            <div class="confidence">Confidence: <strong style="color:{cfg['color']};">{confidence}%</strong></div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bar
        st.markdown("")
        st.progress(int(confidence))

        # Recommendation
        recommendations = {
            "Low": {
                "title": "✅ Network Operating Normally",
                "items": ["Network is operating within normal parameters.",
                          "No immediate action required.",
                          "Continue routine monitoring."]
            },
            "Medium": {
                "title": "⚠️ Moderate Crowd Detected",
                "items": ["Network load is moderate.",
                          "Keep an eye on active sessions.",
                          "No immediate action needed."]
            },
            "High": {
                "title": "🚨 Immediate Action Required",
                "items": ["Increase available bandwidth immediately.",
                          "Enable nearby tower or base station.",
                          "Balance network load across nodes.",
                          "Alert the operations team."]
            },
        }

        rec = recommendations.get(label, {})
        items_html = "".join(f"<li>{i}</li>" for i in rec.get("items", []))
        st.markdown(f"""
        <div class="rec-card">
            <h4>{rec.get('title', 'Recommendation')}</h4>
            <ul>{items_html}</ul>
        </div>
        """, unsafe_allow_html=True)



import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px 

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model
MODEL_PATH = BASE_DIR / "models" / "predictive_maintenance_model.pkl"
model = joblib.load(MODEL_PATH)
THRESHOLD_PATH=BASE_DIR / "models" / "decision_threshold.pkl"
threshold =joblib.load(THRESHOLD_PATH)
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history=[]

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

# Application title
st.title("⚙️ Predictive Maintenance System by Rajatkanti Das")

st.write(
    "An ML-powered application to predict potential "
    "machine failures using operating conditions."
)

st.success("Machine learning model loaded successfully!")

# Input section
st.header("Machine Operating Conditions")

col1, col2 = st.columns(2)

with col1:
    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=290.0,
        max_value=310.0,
        value=300.0
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=300.0,
        max_value=320.0,
        value=310.0
    )

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=1000,
        max_value=3000,
        value=1500
    )

with col2:
    torque = st.number_input(
        "Torque (Nm)",
        min_value=3.0,
        max_value=80.0,
        value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=300,
        value=100
    )

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

# Prediction section
st.divider()

if st.button("Predict Machine Failure", type="primary"):

    input_data = pd.DataFrame({
        "Air temperature [K]": [air_temp],
        "Process temperature [K]": [process_temp],
        "Rotational speed [rpm]": [rotational_speed],
        "Torque [Nm]": [torque],
        "Tool wear [min]": [tool_wear],
        "Type": [machine_type]
    })

    probability = model.predict_proba(input_data)[0][1]

    prediction = int(probability >= threshold)
    st.session_state.prediction_history.append({
        "Air Temperature": air_temp,
            "Process Temperature": process_temp,
            "Rotational Speed": rotational_speed,
            "Torque": torque,
            "Tool Wear": tool_wear,
            "Machine Type": machine_type,
            "Failure Probability": round(probability * 100, 2),
            "Prediction": "Failure Risk" if prediction == 1 else "Healthy"
        })
    
    
        
    

    st.subheader("Machine Health Assessment")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        risk_level = (
            "High Risk" if prediction == 1
            else "Low Risk"
        )

        st.metric("Risk Classification", risk_level)

    st.progress(float(probability))

    if prediction == 1:
        st.error("⚠️ Potential Machine Failure Detected")
        st.warning("Maintenance inspection recommended.")
    else:
        st.success("✅ No Failure Predicted")
        st.info("Continue monitoring machine conditions.")
st.divider()

st.header("Machine Monitoring Dashboard")

# Calculate dashboard metrics
history_df = pd.DataFrame(
    st.session_state.prediction_history
)

total_predictions = len(history_df)

if total_predictions > 0:
    healthy_count = (
        history_df["Prediction"] == "Healthy"
    ).sum()

    failure_count = (
        history_df["Prediction"] == "Failure Risk"
    ).sum()
else:
    healthy_count = 0
    failure_count = 0

# Display KPI cards
col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Predictions",
    total_predictions
)

col2.metric(
    "Healthy Machines",
    healthy_count
)

col3.metric(
    "Failure Risk",
    failure_count
)

st.divider()

st.subheader("Prediction History")

if total_predictions > 0:
    st.dataframe(
        history_df,
        use_container_width=True
    )
else:
    st.info("No predictions made yet.")
if total_predictions > 0:

    st.divider()
    st.header("📊 Prediction Analytics")

    chart_col1, chart_col2 = st.columns(2)

    # Chart 1: Prediction Distribution
    with chart_col1:
        st.subheader("Prediction Distribution")

        distribution = (
            history_df["Prediction"]
            .value_counts()
            .reset_index()
        )

        distribution.columns = ["Prediction", "Count"]

        fig1 = px.bar(
            distribution,
            x="Prediction",
            y="Count",
            color="Prediction",
            title="Healthy vs Failure Risk",
            color_discrete_map={
                "Healthy": "#16A34A",
                "Failure Risk": "#DC2626"
            },
            text="Count"
        )

        fig1.update_layout(
            showlegend=False,
            template="plotly_white"
        )

        st.plotly_chart(fig1, use_container_width=True)

    # Chart 2: Failure Probability
    with chart_col2:
        st.subheader("Failure Probability")

        fig2 = px.line(
            history_df,
            y="Failure Probability",
            markers=True,
            title="Failure Probability Across Predictions"
        )

        fig2.update_layout(
            xaxis_title="Prediction Number",
            yaxis_title="Failure Probability (%)",
            template="plotly_white"
        )

        fig2.add_hline(
            y=threshold*100,
            line_dash="dash",
            line_color="red",
            annotation_text="40% Decision Threshold"
        )

        st.plotly_chart(fig2, use_container_width=True)
st.divider()
st.subheader("Export Prediction History")

if total_predictions > 0:
    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction History (CSV)",
        data=csv,
        file_name="machine_prediction_history.csv",
        mime="text/csv"
    )
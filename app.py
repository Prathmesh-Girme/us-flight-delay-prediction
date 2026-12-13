
from pathlib import Path
from datetime import date, time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Aero Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "final_2022_2024"
ARTIFACT_PATH = BASE_DIR / "models" / "preprocessing_artifacts.joblib"

PRE_THRESHOLD = 0.51
POST_THRESHOLD = 0.50


# ==========================================================
# 2. PREMIUM UI THEME
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FB;
}

[data-testid="stHeader"] {
    background: rgba(244,247,251,0.95);
}

[data-testid="stSidebar"] {
    background: #101B2E;
    border-right: 1px solid #263650;
}

[data-testid="stSidebar"] * {
    color: #DCE7F5;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 14px;
    font-weight: 500;
}

[data-testid="stSidebar"] hr {
    border-color: #34445C;
}

.main .block-container {
    max-width: 1450px;
    padding: 2rem 2.5rem 3rem 2.5rem;
}

.brand {
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #FFFFFF;
}

.brand-sub {
    font-size: 10px;
    letter-spacing: 2px;
    color: #8CA6C6;
    margin-top: 4px;
}

.sidebar-status {
    background: #192B43;
    border: 1px solid #314A69;
    border-radius: 12px;
    padding: 13px;
    margin-top: 10px;
}

.sidebar-status-title {
    color: #8FA8C8;
    font-size: 10px;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.sidebar-status-value {
    color: #7CE0B1;
    font-size: 14px;
    font-weight: 700;
    margin-top: 8px;
}

.topline {
    color: #4386C5;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 9px;
}

.page-title {
    color: #142B49;
    font-size: 31px;
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 5px;
}

.page-subtitle {
    color: #728198;
    font-size: 14px;
    margin-bottom: 24px;
}

.hero {
    background: linear-gradient(115deg, #10223D 0%, #173E69 100%);
    border: 1px solid #254D76;
    border-radius: 18px;
    padding: 25px 28px;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(16,34,61,0.10);
}

.hero-kicker {
    color: #85C5FF;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

.hero-description {
    color: #C1D2E6;
    font-size: 13px;
    margin-top: 7px;
}

.section-title {
    color: #193454;
    font-size: 18px;
    font-weight: 750;
    margin-top: 24px;
    margin-bottom: 12px;
}

.section-caption {
    color: #7D8BA0;
    font-size: 12px;
    margin-top: -7px;
    margin-bottom: 15px;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E4EAF2;
    border-radius: 14px;
    padding: 18px;
    min-height: 125px;
    box-shadow: 0 3px 12px rgba(24,48,78,0.035);
}

.kpi-label {
    color: #78879B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .4px;
}

.kpi-value {
    color: #183758;
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
}

.kpi-note {
    color: #8A98AA;
    font-size: 10px;
    margin-top: 5px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #E2E9F1;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(24,48,78,0.035);
}

.panel-title {
    color: #1C3858;
    font-size: 15px;
    font-weight: 750;
    margin-bottom: 10px;
}

.panel-description {
    color: #77869A;
    font-size: 12px;
    line-height: 1.7;
}

.status-good {
    color: #14865C;
    background: #E8F7F0;
    border-radius: 20px;
    padding: 5px 10px;
    font-size: 10px;
    font-weight: 800;
}

div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 15px;
    padding: 22px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #1769AA;
    color: white;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
    min-height: 44px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #105187;
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E9F1;
    border-radius: 12px;
    padding: 14px;
}

[data-testid="stMetricLabel"] {
    color: #74849A;
}

[data-testid="stMetricValue"] {
    color: #183758;
}

div[data-testid="stProgress"] > div > div {
    background-color: #1683CB;
}

.footer {
    border-top: 1px solid #E0E7F0;
    padding-top: 18px;
    margin-top: 35px;
    text-align: center;
    color: #8B99AA;
    font-size: 10px;
    letter-spacing: .6px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. MODEL LOADING
# ==========================================================

@st.cache_resource
def load_models():

    artifacts = joblib.load(ARTIFACT_PATH)

    models = {
        "pre_classifier": joblib.load(
            MODEL_DIR / "final_pre_departure_classifier.joblib"
        ),
        "pre_regressor": joblib.load(
            MODEL_DIR / "final_pre_departure_regressor.joblib"
        ),
        "post_classifier": joblib.load(
            MODEL_DIR / "final_post_departure_classifier.joblib"
        ),
        "post_regressor": joblib.load(
            MODEL_DIR / "final_post_departure_regressor.joblib"
        )
    }

    return artifacts, models


try:
    artifacts, models = load_models()
except Exception as error:
    st.error("Unable to load model artifacts.")
    st.exception(error)
    st.stop()


# ==========================================================
# 4. FEATURE ENGINEERING
# ==========================================================

def time_to_minutes(value):
    return value.hour * 60 + value.minute


def add_cyclical_time_features(features, name, value):

    minutes = time_to_minutes(value)
    angle = 2 * np.pi * minutes / 1440

    features[f"{name}_sin"] = np.sin(angle)
    features[f"{name}_cos"] = np.cos(angle)


def build_features(
    flight_date,
    airline,
    origin,
    destination,
    scheduled_departure,
    scheduled_arrival,
    elapsed_time,
    distance,
    post_departure=False,
    departure_delay=None,
    taxi_out=None,
    actual_departure=None,
    wheels_off=None
):

    month = flight_date.month

    # BTS weekday: Sunday=1 through Saturday=7
    weekday = ((flight_date.weekday() + 1) % 7) + 1

    numeric = {
        "CRSElapsedTime": float(elapsed_time),
        "Distance": float(distance),
        "DayofMonth": float(flight_date.day)
    }

    add_cyclical_time_features(
        numeric, "CRSDepTime", scheduled_departure
    )

    add_cyclical_time_features(
        numeric, "CRSArrTime", scheduled_arrival
    )

    month_angle = 2 * np.pi * (month - 1) / 12

    numeric["Month_sin"] = np.sin(month_angle)
    numeric["Month_cos"] = np.cos(month_angle)

    weekday_angle = 2 * np.pi * (weekday - 1) / 7

    numeric["DayOfWeek_sin"] = np.sin(weekday_angle)
    numeric["DayOfWeek_cos"] = np.cos(weekday_angle)

    if post_departure:

        numeric["DepDelay"] = float(departure_delay)
        numeric["TaxiOut"] = float(taxi_out)

        add_cyclical_time_features(
            numeric, "DepTime", actual_departure
        )

        add_cyclical_time_features(
            numeric, "WheelsOff", wheels_off
        )

    categorical = pd.DataFrame([{
        "Reporting_Airline": str(airline),
        "Origin": str(origin),
        "Dest": str(destination)
    }])

    return categorical, numeric


# ==========================================================
# 5. PREDICTION ENGINE
# ==========================================================

def generate_prediction(categorical, numeric, stage):

    encoded = artifacts["encoder"].transform(categorical)

    if stage == "pre":

        numeric_columns = artifacts["pre_numeric_features"]
        scaler = artifacts["pre_scaler"]

        classifier = models["pre_classifier"]
        regressor = models["pre_regressor"]

        threshold = PRE_THRESHOLD

    else:

        numeric_columns = artifacts["post_numeric_features"]
        scaler = artifacts["post_scaler"]

        classifier = models["post_classifier"]
        regressor = models["post_regressor"]

        threshold = POST_THRESHOLD

    numeric_df = pd.DataFrame(
        [numeric],
        columns=numeric_columns
    )

    scaled = scaler.transform(numeric_df)

    numeric_sparse = csr_matrix(
        np.asarray(scaled, dtype=np.float32)
    )

    X = hstack(
        [encoded, numeric_sparse],
        format="csr",
        dtype=np.float32
    )

    probability = float(
        classifier.predict_proba(X)[0, 1]
    )

    prediction = int(probability >= threshold)

    estimated_delay = float(
        regressor.predict(X)[0]
    )

    return probability, prediction, estimated_delay


# ==========================================================
# 6. REUSABLE UI COMPONENTS
# ==========================================================

def show_header(title, subtitle):

    st.markdown(
        f"""
        <div class="topline">AERO INTELLIGENCE / FLIGHT ANALYTICS</div>
        <div class="page-title">{title}</div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def show_hero(title, description):

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">AVIATION ANALYTICS PLATFORM</div>
            <div class="hero-title">{title}</div>
            <div class="hero-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_kpi(label, value, note):

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section(title, caption=None):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )

    if caption:
        st.markdown(
            f'<div class="section-caption">{caption}</div>',
            unsafe_allow_html=True
        )


# ==========================================================
# 7. SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">✈ AERO INTELLIGENCE</div>
        <div class="brand-sub">FLIGHT OPERATIONS PLATFORM</div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.caption("WORKSPACE NAVIGATION")

    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Flight Prediction",
            "Model Performance",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.caption("SYSTEM MONITOR")

    st.markdown(
        """
        <div class="sidebar-status">
            <div class="sidebar-status-title">MODEL STATUS</div>
            <div class="sidebar-status-value">● ALL FOUR MODELS LOADED</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.caption("TRAINING PERIOD")
    st.markdown("**2022 – 2024**")

    st.caption("INDEPENDENT TEST PERIOD")
    st.markdown("**2025**")

    st.markdown("---")

    st.caption("AERO INTELLIGENCE")
    st.caption("Machine Learning Demonstration")
    st.caption("Version 3.0")


# ==========================================================
# 8. OVERVIEW PAGE
# ==========================================================

if page == "Overview":

    show_header(
        "Flight Operations Dashboard",
        "A unified view of US domestic flight delay prediction intelligence."
    )

    show_hero(
        "Predict flight delays with machine learning.",
        "Analyze scheduled and actual departure information to estimate "
        "the probability and magnitude of arrival delays."
    )

    section(
        "Platform Performance",
        "Verified results from the independent 2025 test dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_kpi("TRAINING RECORDS", "20.24M", "2022–2024 dataset")

    with c2:
        show_kpi("TEST RECORDS", "6.88M", "Unseen 2025 dataset")

    with c3:
        show_kpi("POST ROC-AUC", "96.33%", "Classification model")

    with c4:
        show_kpi("POST REGRESSION MAE", "7.55 min", "Average absolute error")

    section("Prediction Intelligence")

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">01 / Pre-departure Intelligence</div>
                <div class="panel-description">
                    Predict arrival delay risk before departure using
                    scheduled flight details, airline and route information.
                    <br><br>
                    <span class="status-good">SCHEDULED DATA</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with right:

        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">02 / Post-departure Intelligence</div>
                <div class="panel-description">
                    Estimate arrival delay immediately after wheels-off,
                    using actual departure delay, taxi-out and departure times.
                    <br><br>
                    <span class="status-good">ACTUAL DEPARTURE DATA</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    section("Model Architecture")

    a, b, c, d = st.columns(4)

    with a:
        show_kpi("MODEL 01", "Classifier", "Pre-departure")

    with b:
        show_kpi("MODEL 02", "Regressor", "Pre-departure")

    with c:
        show_kpi("MODEL 03", "Classifier", "Post-departure")

    with d:
        show_kpi("MODEL 04", "Regressor", "Post-departure")

    st.warning(
        "The pre-departure regression model achieved an R² of -0.0279 "
        "on the 2025 test dataset. Its estimates are weak and should "
        "be interpreted cautiously."
    )

    if st.button("Open Flight Prediction Workspace", use_container_width=True):
        st.session_state["navigation"] = "Flight Prediction"
        st.rerun()


# ==========================================================
# 9. FLIGHT PREDICTION PAGE
# ==========================================================

elif page == "Flight Prediction":

    show_header(
        "Flight Prediction Workspace",
        "Configure a flight scenario and generate machine learning predictions."
    )

    stage_label = st.segmented_control(
        "SELECT PREDICTION STAGE",
        ["Pre-departure", "Post-departure"],
        default="Pre-departure"
    )

    if stage_label is None:
        stage_label = "Pre-departure"

    is_post = stage_label == "Post-departure"

    if is_post:

        st.info(
            "Post-departure mode: enter actual departure information "
            "available immediately after wheels-off."
        )

    else:

        st.info(
            "Pre-departure mode: enter scheduled flight information "
            "available before aircraft departure."
        )

    airlines = sorted(
        str(x) for x in artifacts["encoder"].categories_[0]
    )

    airports = sorted(
        str(x) for x in artifacts["encoder"].categories_[1]
    )

    with st.form("flight_prediction_form"):

        section("01 / Flight Details")

        c1, c2, c3 = st.columns(3)

        with c1:

            flight_date = st.date_input(
                "Flight date",
                value=date.today()
            )

            airline = st.selectbox(
                "Airline",
                airlines
            )

        with c2:

            origin = st.selectbox(
                "Origin airport",
                airports,
                index=airports.index("JFK") if "JFK" in airports else 0
            )

            destination = st.selectbox(
                "Destination airport",
                airports,
                index=airports.index("LAX") if "LAX" in airports else 1
            )

        with c3:

            distance = st.number_input(
                "Distance (miles)",
                min_value=1.0,
                max_value=10000.0,
                value=1000.0,
                step=10.0
            )

            elapsed_time = st.number_input(
                "Scheduled elapsed time (minutes)",
                min_value=1.0,
                max_value=1500.0,
                value=180.0,
                step=5.0
            )

        section("02 / Scheduled Timings")

        t1, t2 = st.columns(2)

        with t1:

            scheduled_departure = st.time_input(
                "Scheduled departure",
                value=time(8, 0)
            )

        with t2:

            scheduled_arrival = st.time_input(
                "Scheduled arrival",
                value=time(11, 0)
            )

        if is_post:

            section("03 / Actual Departure Information")

            p1, p2, p3 = st.columns(3)

            with p1:

                departure_delay = st.number_input(
                    "Departure delay (minutes)",
                    min_value=-120.0,
                    max_value=1500.0,
                    value=25.0,
                    step=1.0
                )

            with p2:

                taxi_out = st.number_input(
                    "Taxi-out time (minutes)",
                    min_value=0.0,
                    max_value=300.0,
                    value=20.0,
                    step=1.0
                )

            with p3:

                actual_departure = st.time_input(
                    "Actual departure time",
                    value=time(8, 25)
                )

            wheels_off = st.time_input(
                "Wheels-off time",
                value=time(8, 45)
            )

        submitted = st.form_submit_button(
            "GENERATE PREDICTION  →",
            use_container_width=True
        )

    if submitted:

        errors = []

        if origin == destination:
            errors.append("Origin and destination must differ.")

        if distance <= 0 or elapsed_time <= 0:
            errors.append("Distance and elapsed time must be positive.")

        if scheduled_departure == scheduled_arrival:
            errors.append("Scheduled times cannot be identical.")

        if is_post:

            if taxi_out <= 0:
                errors.append("Taxi-out must be greater than zero.")

            if time_to_minutes(wheels_off) <= time_to_minutes(actual_departure):
                errors.append(
                    "Wheels-off must be later than actual departure. "
                    "Overnight rollover is not supported."
                )

            if abs(
                time_to_minutes(actual_departure)
                - time_to_minutes(scheduled_departure)
                - departure_delay
            ) > 3:
                errors.append(
                    "Actual departure time and departure delay "
                    "appear inconsistent."
                )

        if errors:

            for error in errors:
                st.error(error)

        else:

            try:

                categorical, numeric = build_features(
                    flight_date=flight_date,
                    airline=airline,
                    origin=origin,
                    destination=destination,
                    scheduled_departure=scheduled_departure,
                    scheduled_arrival=scheduled_arrival,
                    elapsed_time=elapsed_time,
                    distance=distance,
                    post_departure=is_post,
                    departure_delay=departure_delay if is_post else None,
                    taxi_out=taxi_out if is_post else None,
                    actual_departure=actual_departure if is_post else None,
                    wheels_off=wheels_off if is_post else None
                )

                probability, prediction, estimated_delay = generate_prediction(
                    categorical,
                    numeric,
                    "post" if is_post else "pre"
                )

                threshold = POST_THRESHOLD if is_post else PRE_THRESHOLD

                st.divider()

                section("Prediction Output")

                r1, r2 = st.columns(2)

                with r1:
                    st.metric(
                        "Arrival Delay Probability",
                        f"{probability * 100:.2f}%"
                    )

                with r2:
                    st.metric(
                        "Estimated Arrival Delay",
                        f"{estimated_delay:.2f} minutes"
                    )

                st.markdown("#### Delay probability indicator")

                st.progress(
                    min(max(probability, 0.0), 1.0)
                )

                st.caption(
                    "Probability of arrival delay of at least 15 minutes."
                )

                if prediction == 1:

                    st.error(
                        "HIGHER DELAY RISK — The model predicts an "
                        "arrival delay of 15 minutes or more."
                    )

                else:

                    st.success(
                        "LOWER DELAY RISK — The model predicts an "
                        "arrival delay of less than 15 minutes."
                    )

                if estimated_delay < 0:

                    st.info(
                        f"Regression estimate: approximately "
                        f"{abs(estimated_delay):.2f} minutes early."
                    )

                st.caption(
                    f"Prediction stage: {stage_label} | "
                    f"Classification threshold: {threshold:.2f}"
                )

                section("Flight Scenario Summary")

                summary = pd.DataFrame({
                    "Parameter": [
                        "Airline",
                        "Origin",
                        "Destination",
                        "Flight date",
                        "Prediction stage"
                    ],
                    "Value": [
                        airline,
                        origin,
                        destination,
                        str(flight_date),
                        stage_label
                    ]
                })

                st.dataframe(
                    summary,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Classification and regression are separate model outputs. "
                    "Predictions are estimates, not guaranteed flight outcomes."
                )

            except Exception as error:

                st.error("Prediction failed.")
                st.exception(error)


# ==========================================================
# 10. MODEL PERFORMANCE PAGE
# ==========================================================

elif page == "Model Performance":

    show_header(
        "Model Performance",
        "Independent evaluation of all four models using unseen 2025 data."
    )

    section(
        "Classification Results",
        "Classification target: arrival delay of at least 15 minutes."
    )

    classification = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "Balanced accuracy",
            "ROC-AUC",
            "PR-AUC"
        ],
        "Pre-departure": [
            .583077, .299458, .648804, .409781,
            .606505, .638586, .316019
        ],
        "Post-departure": [
            .934149, .835806, .877109, .855960,
            .913818, .963331, .935028
        ]
    })

    st.dataframe(
        classification.style.format({
            "Pre-departure": "{:.4f}",
            "Post-departure": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    section("Regression Results")

    regression = pd.DataFrame({
        "Metric": ["MAE (minutes)", "RMSE (minutes)", "R²"],
        "Pre-departure": [25.129151, 60.562029, -.027862],
        "Post-departure": [7.551443, 11.252729, .964515]
    })

    st.dataframe(
        regression.style.format({
            "Pre-departure": "{:.4f}",
            "Post-departure": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    section("Classification Comparison")

    chart_data = classification[
        classification["Metric"].isin(
            ["F1-score", "ROC-AUC", "PR-AUC"]
        )
    ].set_index("Metric")

    st.bar_chart(
        chart_data,
        y=["Pre-departure", "Post-departure"],
        height=300
    )

    st.success(
        "The post-departure classifier achieved a 0.9633 ROC-AUC "
        "on the 2025 independent test dataset."
    )

    st.warning(
        "Pre-departure regression R² is negative (-0.0279). "
        "This indicates that its current predictions are weaker "
        "than a mean-based baseline on the test data."
    )

    st.caption(
        "All displayed results are from the final 2025 evaluation, "
        "not live operational monitoring."
    )


# ==========================================================
# 11. ABOUT PROJECT PAGE
# ==========================================================

elif page == "About Project":

    show_header(
        "Project Architecture",
        "Technical overview of the US Flight Delay Prediction System."
    )

    show_hero(
        "From historical flight data to predictive intelligence.",
        "An end-to-end machine learning workflow using US airline "
        "operational records."
    )

    section("Dataset Overview")

    a, b, c = st.columns(3)

    with a:
        show_kpi("DATA SOURCE", "BTS", "US flight operations data")

    with b:
        show_kpi("TRAINING PERIOD", "2022–2024", "36 monthly datasets")

    with c:
        show_kpi("TRAINING RECORDS", "20.24M", "Final training records")

    section("Technology Stack")

    st.markdown("""
    - **Python:** Main programming language.
    - **Pandas and NumPy:** Data processing and feature engineering.
    - **Scikit-learn:** Model development and preprocessing.
    - **SciPy:** Sparse feature matrix construction.
    - **Streamlit:** Interactive prediction interface.
    - **Joblib:** Saved model and preprocessing artifacts.
    """)

    section("Machine Learning Models")

    st.markdown("""
    | Task | Algorithm | Objective |
    |---|---|---|
    | Pre-departure classification | SGDClassifier | Arrival delay risk |
    | Pre-departure regression | SGDRegressor | Arrival delay minutes |
    | Post-departure classification | SGDClassifier | Arrival delay risk |
    | Post-departure regression | SGDRegressor | Arrival delay minutes |
    """)

    section("Feature Engineering")

    st.markdown("""
    **Pre-departure inputs**
    - Airline, origin and destination.
    - Scheduled departure and arrival times.
    - Scheduled elapsed time and distance.
    - Month, day of month and weekday.

    **Post-departure additional inputs**
    - Actual departure delay.
    - Taxi-out duration.
    - Actual departure time.
    - Wheels-off time.

    **Leakage prevention:** Arrival outcomes and post-arrival information
    are excluded from the prediction inputs.
    """)

    st.warning(
        "This is a machine learning demonstration using historical "
        "data. It is not connected to live airline operational systems."
    )


# ==========================================================
# 12. FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
    AERO INTELLIGENCE · FLIGHT OPERATIONS PLATFORM<br>
    US FLIGHT DELAY PREDICTION SYSTEM · TRAINING 2022–2024 · TEST 2025
</div>
""", unsafe_allow_html=True)

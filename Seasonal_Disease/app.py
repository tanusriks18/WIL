import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Seasonal Disease Dashboard",
    page_icon="🎯",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "regression_model.pkl"

# Support either datasets/Final_data.csv or Final_data.csv
DATA_CANDIDATES = [
    BASE_DIR / "datasets" / "Final_data.csv",
    BASE_DIR / "Final_data.csv"
]

# -------------------- DATA / MODEL LOADING --------------------
@st.cache_data
def load_data(csv_path):
    data = pd.read_csv(csv_path)
    data["Cases_num"] = pd.to_numeric(data["Cases"], errors="coerce")
    data = data.dropna(subset=["Cases_num"]).copy()

    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Summer"
        elif month in [6, 7, 8, 9]:
            return "Monsoon"
        return "Post-Monsoon"

    data["Season"] = data["mon"].apply(get_season)
    return data


@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


csv_path = next((p for p in DATA_CANDIDATES if p.exists()), None)

if csv_path is None:
    st.error(
        "Dataset not found. Put Final_data.csv inside a 'datasets' folder "
        "or in the same folder as app.py."
    )
    st.stop()

if not MODEL_PATH.exists():
    st.error(
        "regression_model.pkl not found. Put it in the same folder as app.py."
    )
    st.stop()

try:
    df = load_data(csv_path)
    model = load_model(MODEL_PATH)
except Exception as error:
    st.error(f"Could not load the dataset or model: {error}")
    st.stop()

required_columns = [
    "Disease", "state_ut", "district", "Cases_num", "year", "mon",
    "Latitude", "Longitude", "preci", "LAI", "Temp", "Season"
]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    st.error(f"Your CSV is missing these required columns: {missing_columns}")
    st.stop()

# -------------------- SIDEBAR --------------------
st.sidebar.title("🎯 Disease Dashboard")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Disease Analysis", "Trends", "Estimate Case Count"]
)
st.sidebar.caption("Dataset: EpiClim India Epidemic-Climate Dataset")

# -------------------- HEADER --------------------
st.title("Seasonal Disease Analysis – India")
st.caption(
    "Explore reported disease cases by disease, season, year and state. "
    "The estimate page uses your trained Random Forest regression pipeline."
)

# -------------------- OVERVIEW --------------------
if page == "Overview":
    st.subheader("Dataset Overview")

    total_cases = df["Cases_num"].sum()
    total_records = len(df)
    disease_count = df["Disease"].nunique()
    state_count = df["state_ut"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reported cases (sum)", f"{total_cases:,.0f}")
    c2.metric("Records", f"{total_records:,}")
    c3.metric("Diseases", disease_count)
    c4.metric("States / UTs", state_count)

    st.info(
        "These figures summarize the records in the supplied dataset. "
        "They should not be interpreted as current live disease statistics."
    )

    left, right = st.columns(2)

    with left:
        disease_counts = (
            df["Disease"].value_counts().head(10)
            .rename_axis("Disease").reset_index(name="Records")
        )
        fig = px.bar(
            disease_counts, x="Records", y="Disease",
            orientation="h", title="Top 10 diseases by number of records"
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    with right:
        season_cases = (
            df.groupby("Season", as_index=False)["Cases_num"].sum()
        )
        fig = px.bar(
            season_cases, x="Season", y="Cases_num",
            title="Reported cases by season"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)

# -------------------- DISEASE ANALYSIS --------------------
elif page == "Disease Analysis":
    st.subheader("Disease and Seasonal Analysis")

    disease_options = sorted(df["Disease"].dropna().unique().tolist())
    selected_disease = st.selectbox("Choose a disease", disease_options)

    filtered = df[df["Disease"] == selected_disease]

    a, b = st.columns(2)

    with a:
        seasonal = (
            filtered.groupby("Season", as_index=False)["Cases_num"].sum()
        )
        fig = px.bar(
            seasonal, x="Season", y="Cases_num",
            title=f"{selected_disease}: reported cases by season"
        )
        st.plotly_chart(fig, use_container_width=True)

    with b:
        state_summary = (
            filtered.groupby("state_ut", as_index=False)["Cases_num"]
            .sum().sort_values("Cases_num", ascending=False).head(10)
        )
        fig = px.bar(
            state_summary, x="Cases_num", y="state_ut",
            orientation="h",
            title=f"{selected_disease}: top 10 states / UTs"
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Season-wise record counts")
    st.dataframe(
        filtered.groupby("Season").size().reset_index(name="Records"),
        use_container_width=True
    )

# -------------------- TRENDS --------------------
elif page == "Trends":
    st.subheader("Year-wise and State-wise Trends")

    yearly = (
        df.groupby("year", as_index=False)["Cases_num"].sum()
        .sort_values("year")
    )
    fig = px.line(
        yearly, x="year", y="Cases_num", markers=True,
        title="Total reported cases by year"
    )
    st.plotly_chart(fig, use_container_width=True)

    state_summary = (
        df.groupby("state_ut", as_index=False)["Cases_num"]
        .sum().sort_values("Cases_num", ascending=False).head(15)
    )
    fig = px.bar(
        state_summary, x="Cases_num", y="state_ut",
        orientation="h", title="Top 15 states / UTs by reported cases"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

# -------------------- CASE COUNT ESTIMATION --------------------
elif page == "Estimate Case Count":
    st.subheader("Estimate Disease Case Count")
    st.write(
        "Enter the input details below. The trained regression model will "
        "return an estimated case count."
    )

    st.warning(
        "Experimental academic model only. The notebook's test R² score was "
        "-1.30, so this estimate has weak demonstrated predictive performance. "
        "It is not a medical forecast or an official outbreak alert."
    )

    disease_options = sorted(df["Disease"].dropna().unique().tolist())
    state_options = sorted(df["state_ut"].dropna().unique().tolist())

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            disease = st.selectbox("Disease", disease_options)
            state = st.selectbox("State / UT", state_options)

            district_options = sorted(
                df.loc[df["state_ut"] == state, "district"].dropna().unique().tolist()
            )
            if not district_options:
                district_options = sorted(df["district"].dropna().unique().tolist())
            district = st.selectbox("District", district_options)

            year = st.slider(
                "Year (model training period: 2009–2019)",
                min_value=2009, max_value=2019, value=2019
            )
            month = st.selectbox(
                "Month",
                options=list(range(1, 13)),
                format_func=lambda m: pd.Timestamp(2000, m, 1).strftime("%B")
            )

        with col2:
            location_rows = df[
                (df["state_ut"] == state) & (df["district"] == district)
            ]

            if location_rows.empty:
                location_rows = df[df["state_ut"] == state]
            if location_rows.empty:
                location_rows = df

            def median_or_default(column, default=0.0):
                value = pd.to_numeric(location_rows[column], errors="coerce").median()
                return float(value) if pd.notna(value) else default

            latitude = st.number_input(
                "Latitude", value=median_or_default("Latitude"), format="%.5f"
            )
            longitude = st.number_input(
                "Longitude", value=median_or_default("Longitude"), format="%.5f"
            )
            precipitation = st.number_input(
                "Precipitation (preci)",
                value=median_or_default("preci"), format="%.4f"
            )
            lai = st.number_input(
                "Leaf Area Index (LAI)",
                value=median_or_default("LAI"), format="%.4f"
            )
            temperature = st.number_input(
                "Temperature (Temp)",
                value=median_or_default("Temp"), format="%.4f"
            )

        if month in [12, 1, 2]:
            season = "Winter"
        elif month in [3, 4, 5]:
            season = "Summer"
        elif month in [6, 7, 8, 9]:
            season = "Monsoon"
        else:
            season = "Post-Monsoon"

        st.caption(f"Season selected automatically from month: **{season}**")
        submitted = st.form_submit_button("Estimate case count")

    if submitted:
        input_data = pd.DataFrame([{
            "Disease": disease,
            "state_ut": state,
            "district": district,
            "Season": season,
            "year": year,
            "mon": month,
            "Latitude": latitude,
            "Longitude": longitude,
            "preci": precipitation,
            "LAI": lai,
            "Temp": temperature
        }])

        try:
            estimate = float(model.predict(input_data)[0])
            estimate = max(0, estimate)
            st.success(f"Estimated case count: **{estimate:,.0f}**")
            st.caption(
                "This is a model-generated estimate based on the values entered, "
                "not an observed case count."
            )
            st.dataframe(input_data, use_container_width=True)
        except Exception as error:
            st.error(f"Prediction failed: {error}")

st.divider()
st.caption(
    "Project note: Dataset-based educational analysis. "
    "The dataset does not contain an age-group column, so this dashboard "
    "does not provide age-wise analysis."
)

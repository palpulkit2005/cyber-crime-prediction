
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Cyber Crime Intelligence",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #080e1a;
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #101b2d;
}
[data-testid="stMetric"] {
    background-color: #111e32;
    border: 1px solid #23405c;
    border-radius: 14px;
    padding: 18px;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
h1, h2, h3 {
    color: #38bdf8 !important;
}
.stButton > button {
    background-color: #0284c7;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent

@st.cache_data
def load_data():
    return pd.read_csv(BASE / "cyber_crime_data.csv")

@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.pkl")

df = load_data()
model = load_model()
metrics = joblib.load(BASE / "metrics.pkl")

COLORS = [
    "#38bdf8", "#818cf8", "#22d3ee",
    "#34d399", "#f59e0b", "#f472b6",
    "#a78bfa", "#fb7185"
]

def show_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080e1a",
        plot_bgcolor="#111e32",
        font_color="#e2e8f0",
        margin=dict(l=20, r=20, t=55, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

# Sidebar
st.sidebar.title("🛡️ CYBER INTEL")
st.sidebar.caption("Cyber Crime Intelligence System")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "📊 Crime Analysis",
        "🔮 Crime Prediction",
        "🎯 Model Performance",
        "📂 Upload Dataset",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success("● Model Ready")
st.sidebar.caption("Machine Learning Powered")
st.sidebar.caption("Academic Demonstration Project")

st.title("🛡️ Cyber Crime Intelligence System")
st.caption(
    "Cyber Crime Analytics • Machine Learning • Predictive Intelligence"
)
st.info(
    "Educational demonstration using synthetic data. "
    "Not official government crime statistics."
)

# DASHBOARD
if page == "🏠 Dashboard":

    st.header("Overview Dashboard")

    a, b = st.columns(2)

    with a:
        year = st.selectbox(
            "Select Year",
            ["All Years"] + sorted(
                df["Year"].unique().tolist(),
                reverse=True
            )
        )

    with b:
        state = st.selectbox(
            "Select State",
            ["All States"] +
            sorted(df["State"].unique().tolist())
        )

    filtered = df.copy()

    if year != "All Years":
        filtered = filtered[filtered["Year"] == year]

    if state != "All States":
        filtered = filtered[filtered["State"] == state]

    total = filtered["Reported_Cases"].sum()
    solved = filtered["Solved_Cases"].sum()
    pending = filtered["Pending_Cases"].sum()
    rate = solved / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Reported Cases", f"{total:,}")
    c2.metric("Solved Cases", f"{solved:,}")
    c3.metric("Pending Cases", f"{pending:,}")
    c4.metric("Resolution Rate", f"{rate:.1f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        trend = filtered.groupby(
            "Year", as_index=False
        )["Reported_Cases"].sum()

        fig = px.area(
            trend,
            x="Year",
            y="Reported_Cases",
            title="Cyber Crime Trend",
            markers=True,
            color_discrete_sequence=["#38bdf8"]
        )
        show_chart(fig)

    with right:
        crimes = filtered.groupby(
            "Crime_Type", as_index=False
        )["Reported_Cases"].sum()

        fig = px.pie(
            crimes,
            names="Crime_Type",
            values="Reported_Cases",
            hole=0.55,
            title="Crime Category Distribution",
            color_discrete_sequence=COLORS
        )
        show_chart(fig)

    states = filtered.groupby(
        "State", as_index=False
    )["Reported_Cases"].sum()

    states = states.sort_values(
        "Reported_Cases", ascending=False
    )

    fig = px.bar(
        states,
        x="State",
        y="Reported_Cases",
        color="Reported_Cases",
        color_continuous_scale="Blues",
        title="State-wise Cyber Crime Cases"
    )
    show_chart(fig)

    loss = filtered["Financial_Loss_INR"].sum()

    st.metric(
        "Simulated Financial Loss",
        f"₹{loss / 10000000:,.2f} Crore"
    )

# CRIME ANALYSIS
elif page == "📊 Crime Analysis":

    st.header("Advanced Crime Analysis")

    selected = st.multiselect(
        "Select States",
        sorted(df["State"].unique()),
        default=["Delhi", "Haryana", "Maharashtra"]
    )

    if not selected:
        st.warning("Select at least one state.")
        st.stop()

    data = df[df["State"].isin(selected)]

    trend = data.groupby(
        ["Year", "State"], as_index=False
    )["Reported_Cases"].sum()

    fig = px.line(
        trend,
        x="Year",
        y="Reported_Cases",
        color="State",
        markers=True,
        title="State-wise Crime Comparison",
        color_discrete_sequence=COLORS
    )
    show_chart(fig)

    heatmap = data.pivot_table(
        index="State",
        columns="Crime_Type",
        values="Reported_Cases",
        aggfunc="sum"
    )

    fig = px.imshow(
        heatmap,
        color_continuous_scale="Blues",
        aspect="auto",
        title="Cyber Crime Heatmap"
    )
    show_chart(fig)

    st.subheader("Detailed Crime Records")
    st.dataframe(data, use_container_width=True)

    st.download_button(
        "Download Analysis CSV",
        data.to_csv(index=False),
        "crime_analysis.csv",
        "text/csv"
    )

# PREDICTION
elif page == "🔮 Crime Prediction":

    st.header("AI-Powered Crime Prediction")
    st.write(
        "Select a state, crime category and future year."
    )

    a, b, c = st.columns(3)

    with a:
        state = st.selectbox(
            "State",
            sorted(df["State"].unique())
        )

    with b:
        crime = st.selectbox(
            "Crime Category",
            sorted(df["Crime_Type"].unique())
        )

    with c:
        year = st.slider(
            "Prediction Year",
            2026, 2030, 2027
        )

    if st.button("🔮 Generate Prediction"):

        input_data = pd.DataFrame({
            "Year": [year],
            "State": [state],
            "Crime_Type": [crime]
        })

        prediction = max(
            0, int(round(model.predict(input_data)[0]))
        )

        history = df[
            (df["State"] == state) &
            (df["Crime_Type"] == crime)
        ].sort_values("Year")

        last = int(
            history.iloc[-1]["Reported_Cases"]
        )

        change = (prediction - last) / last * 100

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Cases",
            f"{prediction:,}"
        )
        c2.metric(
            "2025 Simulated Cases",
            f"{last:,}"
        )
        c3.metric(
            "Estimated Change vs 2025",
            f"{change:+.1f}%"
        )

        future = pd.DataFrame({
            "Year": list(range(2026, year + 1)),
            "State": state,
            "Crime_Type": crime
        })

        future["Predicted"] = np.maximum(
            0, model.predict(future)
        ).round().astype(int)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=history["Year"],
            y=history["Reported_Cases"],
            mode="lines+markers",
            name="Synthetic Historical Data",
            line=dict(color="#38bdf8", width=3)
        ))

        fig.add_trace(go.Scatter(
            x=[2025] + future["Year"].tolist(),
            y=[last] + future["Predicted"].tolist(),
            mode="lines+markers",
            name="Predicted Cases",
            line=dict(
                color="#f59e0b",
                width=3,
                dash="dash"
            )
        ))

        fig.update_layout(
            title="Historical vs Predicted Cyber Crime",
            xaxis_title="Year",
            yaxis_title="Crime Cases"
        )

        show_chart(fig)

        st.success(
            f"Estimated {prediction:,} cases of "
            f"{crime} in {state} for {year}."
        )

        st.warning(
            "This forecast is based on simulated data "
            "and is not a real-world crime forecast."
        )

# MODEL PERFORMANCE
elif page == "🎯 Model Performance":

    st.header("Machine Learning Performance")

    a, b, c = st.columns(3)

    a.metric("R² Score", f"{metrics['r2']:.4f}")
    b.metric("MAE", f"{metrics['mae']:.2f}")
    c.metric("RMSE", f"{metrics['rmse']:.2f}")

    st.subheader("Dataset Split")

    fig = px.pie(
        names=["Training", "Testing"],
        values=[1080, 240],
        hole=0.65,
        color_discrete_sequence=[
            "#38bdf8", "#818cf8"
        ],
        title="Training and Testing Records"
    )
    show_chart(fig)

    st.write("**Algorithm:** Ridge Regression")
    st.write("**Target transformation:** Logarithmic")
    st.write("**Training period:** 2015–2023")
    st.write("**Testing period:** 2024–2025")
    st.write("**Features:** Year, State, Crime Type")
    st.write("**Target:** Reported Cases")

    st.caption(
        "Metrics were calculated on held-out synthetic "
        "records before retraining on the full dataset."
    )

# UPLOAD DATASET
elif page == "📂 Upload Dataset":

    st.header("Custom Dataset Analysis")

    st.download_button(
        "Download Sample Dataset",
        df.to_csv(index=False),
        "cyber_crime_data.csv",
        "text/csv"
    )

    uploaded = st.file_uploader(
        "Upload Cyber Crime CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:
            custom = pd.read_csv(uploaded)

            required = [
                "Year",
                "State",
                "Crime_Type",
                "Reported_Cases"
            ]

            missing = [
                col for col in required
                if col not in custom.columns
            ]

            if missing:
                st.error(
                    "Missing columns: " +
                    ", ".join(missing)
                )
            else:
                custom["Year"] = pd.to_numeric(
                    custom["Year"], errors="raise"
                )
                custom["Reported_Cases"] = pd.to_numeric(
                    custom["Reported_Cases"],
                    errors="raise"
                )

                if custom.empty:
                    raise ValueError("Dataset is empty.")

                if not np.isfinite(
                    custom[["Year", "Reported_Cases"]]
                ).all().all():
                    raise ValueError("Invalid numeric values.")

                if (custom["Reported_Cases"] < 0).any():
                    raise ValueError("Cases cannot be negative.")

                st.success("Dataset uploaded successfully!")

                a, b = st.columns(2)

                a.metric("Records", len(custom))
                b.metric(
                    "Reported Cases",
                    f"{custom['Reported_Cases'].sum():,.0f}"
                )

                st.dataframe(
                    custom, use_container_width=True
                )

                summary = custom.groupby(
                    "Year", as_index=False
                )["Reported_Cases"].sum()

                fig = px.line(
                    summary,
                    x="Year",
                    y="Reported_Cases",
                    markers=True,
                    title="Uploaded Dataset Crime Trend"
                )
                show_chart(fig)

                st.caption(
                    "Uploaded data is used for analysis only. "
                    "It does not retrain the prediction model."
                )

        except Exception as e:
            st.error(f"Unable to process dataset: {e}")

# ABOUT
else:

    st.header("About This Project")

    st.markdown("""
    ### Cyber Crime Analysis & Prediction

    This academic project demonstrates how machine
    learning and data analytics can be used to study
    simulated cyber crime patterns.

    ### Key Features

    - Interactive analytics dashboard
    - State-wise crime comparison
    - Cyber crime category analysis
    - Future case prediction
    - Machine learning performance evaluation
    - Custom CSV dataset analysis

    ### Technologies Used

    Python, Streamlit, Pandas, NumPy,
    Scikit-learn, Plotly and Joblib.

    ### Dataset

    1,320 synthetic records covering 15 states/UTs,
    eight crime categories and the years 2015–2025.

    ### Limitations

    This is an educational prototype.
    It is not trained on official NCRB statistics
    and should not be used for operational decisions.
    """)

st.divider()
st.caption(
    "🛡️ Cyber Crime Intelligence System | "
    "Machine Learning Academic Project"
)

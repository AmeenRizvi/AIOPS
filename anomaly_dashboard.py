"""
Anomaly Intelligence Dashboard
------------------------------
A Streamlit dashboard that analyzes ONLY the supplied anomaly report CSV.
It does not read or analyze the full system log file.

Install:
    pip install streamlit pandas plotly

Run:
    streamlit run anomaly_dashboard.py

By default, the app looks for:
    anomalies_report_20261218_032148.csv
in the same directory as this script. You can also upload a different CSV
using the sidebar file uploader.
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Anomaly Intelligence",
    page_icon="⚠️",
    layout="wide",
)

LEVEL_ORDER = ["WARNING", "ERROR", "CRITICAL"]
LEVEL_COLORS = {
    "WARNING": "#F6B94A",
    "ERROR": "#FA6572",
    "CRITICAL": "#AD8CFF",
}
DEFAULT_CSV = Path(__file__).with_name("anomalies_report_20261218_032148.csv")

REQUIRED_COLUMNS = {
    "timestamp", "level", "message", "level_score",
    "message_length", "severity_score", "anomaly", "is_anomaly"
}


@st.cache_data
def load_data(file_bytes: bytes) -> pd.DataFrame:
    """Load and normalize the anomaly report only."""
    from io import BytesIO

    data = pd.read_csv(BytesIO(file_bytes))
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["level"] = data["level"].astype(str).str.upper().str.strip()
    data["message"] = data["message"].fillna("").astype(str)
    for column in ["level_score", "message_length", "severity_score", "anomaly"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["is_anomaly"] = data["is_anomaly"].fillna("").astype(str)
    data = data.dropna(subset=["timestamp"])
    return data


st.title("⚠️ Anomaly Intelligence Dashboard")
st.caption("Focused analysis of anomaly records — no full-log ingestion or normal-log analytics.")

with st.sidebar:
    st.header("Anomaly report")
    uploaded = st.file_uploader("Upload anomaly CSV", type=["csv"])
    st.caption("The app reads only the anomaly CSV. It does not load system_logs.txt.")

try:
    if uploaded is not None:
        df = load_data(uploaded.getvalue())
        source_name = uploaded.name
    elif DEFAULT_CSV.exists():
        df = load_data(DEFAULT_CSV.read_bytes())
        source_name = DEFAULT_CSV.name
    else:
        st.info(
            "Upload your anomalies_report CSV in the sidebar, or place "
            f"{DEFAULT_CSV.name} beside this script."
        )
        st.stop()
except Exception as exc:
    st.error(f"Could not load anomaly report: {exc}")
    st.stop()

if df.empty:
    st.warning("The anomaly report contains no valid timestamped records.")
    st.stop()

st.caption(
    f"Source: `{source_name}` · "
    f"Time range: {df['timestamp'].min():%Y-%m-%d %H:%M:%S} to "
    f"{df['timestamp'].max():%Y-%m-%d %H:%M:%S}"
)

# Sidebar filters operate only on anomaly rows.
with st.sidebar:
    st.divider()
    selected_levels = st.multiselect(
        "Anomaly level",
        options=[x for x in LEVEL_ORDER if x in df["level"].unique()],
        default=[x for x in LEVEL_ORDER if x in df["level"].unique()],
    )
    score_values = sorted(df["severity_score"].dropna().unique().tolist())
    selected_scores = st.multiselect(
        "Severity score",
        options=score_values,
        default=score_values,
    )
    query = st.text_input("Search anomaly message")

filtered = df[
    df["level"].isin(selected_levels)
    & df["severity_score"].isin(selected_scores)
].copy()
if query.strip():
    filtered = filtered[
        filtered["message"].str.contains(query.strip(), case=False, na=False)
    ]

# KPI cards reflect the filtered anomaly set.
total = len(filtered)
critical = int((filtered["level"] == "CRITICAL").sum())
errors = int((filtered["level"] == "ERROR").sum())
warnings = int((filtered["level"] == "WARNING").sum())
avg_score = filtered["severity_score"].mean()
max_score = filtered["severity_score"].max()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Anomaly records", f"{total:,}")
k2.metric("Critical", f"{critical:,}")
k3.metric("Error", f"{errors:,}")
k4.metric("Warning", f"{warnings:,}")
k5.metric("Average severity score", "—" if pd.isna(avg_score) else f"{avg_score:.2f}")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Anomalies by log level")
    level_counts = (
        filtered["level"].value_counts()
        .reindex(LEVEL_ORDER, fill_value=0)
        .rename_axis("level").reset_index(name="count")
    )
    fig = px.pie(
        level_counts, names="level", values="count", hole=0.62,
        color="level", color_discrete_map=LEVEL_COLORS,
    )
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Anomaly volume over time")
    timeline = (
        filtered.set_index("timestamp")
        .resample("5min").size()
        .rename("anomaly_count").reset_index()
    )
    fig = px.line(
        timeline, x="timestamp", y="anomaly_count", markers=True,
        labels={"timestamp": "Time", "anomaly_count": "Anomaly records"},
    )
    fig.update_traces(line_color="#FA6572")
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Severity score distribution")
    score_counts = (
        filtered["severity_score"].value_counts().sort_index()
        .rename_axis("severity_score").reset_index(name="count")
    )
    fig = px.bar(
        score_counts, x="severity_score", y="count",
        labels={"severity_score": "Severity score", "count": "Anomaly records"},
        color_discrete_sequence=["#AD8CFF"],
    )
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Most repeated anomaly messages")
    top_messages = (
        filtered["message"].value_counts().head(10)
        .rename_axis("message").reset_index(name="count")
        .sort_values("count", ascending=True)
    )
    fig = px.bar(
        top_messages, x="count", y="message", orientation="h",
        labels={"message": "Anomaly message", "count": "Occurrences"},
        color_discrete_sequence=["#46C7E8"],
    )
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Anomaly records")
st.caption(f"Showing {len(filtered):,} anomaly records after applying filters.")
display_columns = [
    "timestamp", "level", "message", "level_score",
    "message_length", "severity_score", "anomaly", "is_anomaly",
]
st.dataframe(
    filtered[display_columns].sort_values("timestamp", ascending=False),
    use_container_width=True,
    hide_index=True,
)

csv_data = filtered[display_columns].to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered anomalies CSV",
    data=csv_data,
    file_name="filtered_anomalies.csv",
    mime="text/csv",
)

st.caption(
    "Interpretation note: scores and anomaly labels are taken directly from the supplied CSV. "
    "This dashboard visualizes the report; it does not retrain or run an anomaly-detection model."
)

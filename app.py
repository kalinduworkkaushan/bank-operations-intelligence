import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_FILE = ROOT / "reports" / "ml_predictions_v1.csv"
METRICS_FILE = ROOT / "reports" / "ml_metrics_v1.json"
LOGO_FILE = ROOT / "assets" / "images.jfif"

st.set_page_config(
    page_title="Bank Operations Intelligence",
    page_icon="none",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# DARK FINTECH THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #080E19;
    --panel: #101B2B;
    --panel2: #142238;
    --border: #263750;
    --text: #F0F5FC;
    --muted: #91A4BC;
    --cyan: #36D6C5;
    --blue: #528BFF;
    --red: #FF667D;
    --amber: #F6B94A;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
}

p, label, span {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #0D1726;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 13px !important;
}

[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stMetricDelta"] {
    font-size: 12px;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: var(--panel);
    border-color: var(--border);
}

.stTextInput input, .stDateInput input {
    background: var(--panel) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}

.stButton > button {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
}

.stButton > button:hover {
    border-color: var(--cyan);
    color: var(--cyan);
}

.stDownloadButton > button {
    background: var(--cyan);
    color: #07131B;
    border: none;
    border-radius: 8px;
    font-weight: 700;
}

.stDownloadButton > button:hover {
    background: #72E9DC;
    color: #07131B;
}

hr {
    border-color: var(--border);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

.eyebrow {
    color: var(--cyan);
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
    text-transform: uppercase;
}

.main-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 32px;
    font-weight: 700;
    color: var(--text);
    margin-top: 5px;
    margin-bottom: 5px;
}

.subtitle {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 24px;
}

.panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 12px;
}

.panel-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 16px;
    margin-bottom: 4px;
}

.panel-subtitle {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 15px;
}

.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    background: var(--cyan);
    border-radius: 50%;
    margin-right: 7px;
}

.footer {
    color: var(--muted);
    font-size: 11px;
    text-align: center;
    padding: 24px 0;
}

section[data-testid="stSidebar"] .stRadio label {
    color: var(--text);
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_FILE)

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    df["amount"] = pd.to_numeric(
        df["amount"], errors="coerce"
    )

    df["anomaly_score"] = pd.to_numeric(
        df["anomaly_score"], errors="coerce"
    )

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"], errors="coerce"
    )

    df["risk_level"] = (
        df["risk_level"].astype(str).str.title()
    )

    return df, metrics


if not DATA_FILE.exists():
    st.error(f"Missing prediction file: {DATA_FILE}")
    st.stop()

if not METRICS_FILE.exists():
    st.error(f"Missing metrics file: {METRICS_FILE}")
    st.stop()

try:
    df, metrics = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# ============================================================
# PLOTLY THEME
# ============================================================

PLOT_LAYOUT = dict(
    paper_bgcolor="#101B2B",
    plot_bgcolor="#101B2B",
    font=dict(
        family="DM Sans",
        color="#B9C8DB",
        size=12
    ),
    margin=dict(l=15, r=15, t=35, b=15),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        font=dict(color="#B9C8DB")
    ),
    xaxis=dict(
        gridcolor="#263750",
        zerolinecolor="#263750"
    ),
    yaxis=dict(
        gridcolor="#263750",
        zerolinecolor="#263750"
    )
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # PREMIUM LOGO IMAGE
    if LOGO_FILE.exists():
        st.image(str(LOGO_FILE), width=110)
    else:
        st.warning(
            "Logo not found. Check assets/dashboard-logo.jfif"
        )

    # BRAND NAME
    st.markdown(
        """
        <div style="font-family:Space Grotesk;font-size:19px;
        font-weight:700;color:#F0F5FC;">
        BANK OPERATIONS
        </div>

        <div style="font-family:Space Grotesk;font-size:19px;
        font-weight:700;color:#36D6C5;">
        INTELLIGENCE
        </div>

        <div style="font-size:10px;color:#91A4BC;
        letter-spacing:1.5px;margin-top:5px;">
        ANALYTICS PLATFORM
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # NAVIGATION
    st.markdown(
        '<div class="eyebrow">NAVIGATION</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Transaction Monitoring",
            "Analytics",
            "Model Performance"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    # FILTERS
    st.markdown(
        '<div class="eyebrow">DATA FILTERS</div>',
        unsafe_allow_html=True
    )

    all_channels = sorted(
        df["channel"].dropna().unique()
    )

    selected_channels = st.multiselect(
        "Transaction channels",
        all_channels,
        default=all_channels
    )

    risk_options = ["Low", "Medium", "High", "Critical"]

    selected_risks = st.multiselect(
        "Risk levels",
        risk_options,
        default=risk_options
    )

    valid_dates = df["transaction_date"].dropna()

    if not valid_dates.empty:

        date_min = valid_dates.min().date()
        date_max = valid_dates.max().date()

        date_range = st.date_input(
            "Transaction date range",
            value=(date_min, date_max),
            min_value=date_min,
            max_value=date_max
        )

    else:
        date_range = None

    st.divider()

    st.markdown(
        f"""
        <div style="font-size:11px;color:#91A4BC;">
        <span class="status-dot"></span>
        DATASET LOADED<br><br>
        MODEL: ISOLATION FOREST<br>
        RECORDS: {len(df):,}<br>
        ENVIRONMENT: EXPERIMENTAL
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# FILTER DATA
# ============================================================

filtered = df[
    df["channel"].isin(selected_channels)
    & df["risk_level"].isin(selected_risks)
].copy()

if (
    isinstance(date_range, (tuple, list))
    and len(date_range) == 2
):

    start_date, end_date = date_range

    filtered = filtered[
        filtered["transaction_date"].dt.date.between(
            start_date, end_date
        )
    ]


# ============================================================
# REUSABLE FUNCTIONS
# ============================================================

def page_header(section, title, description):

    st.markdown(
        f'<div class="eyebrow">{section}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )


def panel_header(title, subtitle=""):

    st.markdown(
        f"""
        <div class="panel-title">{title}</div>
        <div class="panel-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def apply_plot_style(fig, height=320):

    fig.update_layout(
        **PLOT_LAYOUT,
        height=height
    )

    return fig


def show_empty_message():

    st.info(
        "No transactions match the selected filters."
    )


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "EXECUTIVE OVERVIEW",
        "Banking Operations Dashboard",
        "Monitor transaction activity, customer behaviour and model-flagged anomalies."
    )

    if filtered.empty:
        show_empty_message()
        st.stop()

    total_transactions = len(filtered)
    total_value = filtered["amount"].sum()
    customers = filtered["customer_id"].nunique()

    anomalies = (
        filtered["model_prediction"] == "Anomaly"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    c2.metric(
        "Transaction Value",
        f"{total_value:,.0f}"
    )

    c3.metric(
        "Unique Customers",
        f"{customers:,}"
    )

    c4.metric(
        "Model-Flagged Anomalies",
        f"{anomalies:,}"
    )

    st.markdown("")

    left, right = st.columns([1.65, 1])

    # TRANSACTION ACTIVITY
    with left:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        panel_header(
            "Transaction Activity",
            "Transaction volume over time"
        )

        monthly = (
            filtered.dropna(subset=["transaction_date"])
            .assign(
                month=lambda x:
                x["transaction_date"].dt.to_period("M").astype(str)
            )
            .groupby("month")
            .size()
            .reset_index(name="transactions")
        )

        fig = px.area(
            monthly,
            x="month",
            y="transactions"
        )

        fig.update_traces(
            line=dict(color="#36D6C5", width=3),
            fillcolor="rgba(54,214,197,0.12)"
        )

        fig.update_xaxes(title=None)
        fig.update_yaxes(title="Transactions")

        st.plotly_chart(
            apply_plot_style(fig, 330),
            width="stretch"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    # CHANNEL DISTRIBUTION
    with right:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        panel_header(
            "Channel Distribution",
            "Transaction share by channel"
        )

        channel_data = (
            filtered.groupby("channel")
            .size()
            .reset_index(name="transactions")
        )

        fig = px.pie(
            channel_data,
            names="channel",
            values="transactions",
            hole=0.72,
            color_discrete_sequence=[
                "#36D6C5",
                "#528BFF",
                "#A68AFF",
                "#F6B94A",
                "#FF667D"
            ]
        )

        fig.update_traces(
            textposition="outside",
            textinfo="percent"
        )

        st.plotly_chart(
            apply_plot_style(fig, 330),
            width="stretch"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    left, right = st.columns(2)

    # RISK CLASSIFICATION
    with left:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        panel_header(
            "Risk Classification",
            "Transactions grouped by relative model risk score"
        )

        risk_data = (
            filtered["risk_level"]
            .value_counts()
            .reindex(risk_options, fill_value=0)
            .reset_index()
        )

        risk_data.columns = [
            "risk_level",
            "transactions"
        ]

        fig = px.bar(
            risk_data,
            x="risk_level",
            y="transactions",
            color="risk_level",
            color_discrete_map={
                "Low": "#36D6C5",
                "Medium": "#528BFF",
                "High": "#F6B94A",
                "Critical": "#FF667D"
            }
        )

        fig.update_layout(showlegend=False)
        fig.update_xaxes(title=None)
        fig.update_yaxes(title="Transactions")

        st.plotly_chart(
            apply_plot_style(fig, 290),
            width="stretch"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    # MERCHANT PERFORMANCE
    with right:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        panel_header(
            "Merchant Category Performance",
            "Total transaction value by merchant category"
        )

        merchant = (
            filtered.groupby("merchant_category")["amount"]
            .sum()
            .reset_index()
            .sort_values("amount", ascending=True)
        )

        fig = px.bar(
            merchant,
            x="amount",
            y="merchant_category",
            orientation="h",
            color_discrete_sequence=["#528BFF"]
        )

        fig.update_xaxes(title="Transaction Value")
        fig.update_yaxes(title=None)

        st.plotly_chart(
            apply_plot_style(fig, 290),
            width="stretch"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    # RECENT ANOMALIES
    st.markdown(
        '<div class="eyebrow">RECENT MODEL-FLAGGED TRANSACTIONS</div>',
        unsafe_allow_html=True
    )

    recent = (
        filtered[
            filtered["model_prediction"] == "Anomaly"
        ]
        .sort_values(
            "anomaly_score",
            ascending=False
        )
        .head(8)
    )

    if not recent.empty:

        st.dataframe(
            recent[
                [
                    "transaction_id",
                    "channel",
                    "merchant_category",
                    "amount",
                    "anomaly_score",
                    "risk_level"
                ]
            ],
            width="stretch",
            hide_index=True
        )

    else:
        st.info(
            "No model-flagged anomalies in this selection."
        )


# ============================================================
# PAGE 2: TRANSACTION MONITORING
# ============================================================

elif page == "Transaction Monitoring":

    page_header(
        "OPERATIONS",
        "Transaction Monitoring",
        "Explore transactions, inspect anomaly scores and investigate model-flagged records."
    )

    search = st.text_input(
        "Search transaction or customer ID",
        placeholder="Enter an ID..."
    )

    anomaly_filter = st.selectbox(
        "Prediction filter",
        [
            "All Transactions",
            "Model-Flagged Anomalies",
            "Model-Predicted Normal"
        ]
    )

    monitor = filtered.copy()

    if search.strip():

        query = search.strip()

        monitor = monitor[
            monitor["transaction_id"].astype(str).str.contains(
                query,
                case=False,
                na=False
            )
            | monitor["customer_id"].astype(str).str.contains(
                query,
                case=False,
                na=False
            )
        ]

    if anomaly_filter == "Model-Flagged Anomalies":

        monitor = monitor[
            monitor["model_prediction"] == "Anomaly"
        ]

    elif anomaly_filter == "Model-Predicted Normal":

        monitor = monitor[
            monitor["model_prediction"] == "Normal"
        ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Matching Records",
        f"{len(monitor):,}"
    )

    c2.metric(
        "Flagged Records",
        f"{(monitor['model_prediction'] == 'Anomaly').sum():,}"
    )

    c3.metric(
        "Total Value",
        f"{monitor['amount'].sum():,.0f}"
    )

    st.markdown("")

    if not monitor.empty:

        columns = [
            "transaction_id",
            "customer_id",
            "transaction_date",
            "channel",
            "merchant_category",
            "amount",
            "model_prediction",
            "anomaly_score",
            "risk_level",
            "anomaly_type"
        ]

        st.dataframe(
            monitor[columns].sort_values(
                "anomaly_score",
                ascending=False
            ),
            width="stretch",
            hide_index=True,
            height=480
        )

        st.download_button(
            "Download transaction records",
            data=monitor.to_csv(index=False).encode("utf-8"),
            file_name="bank_operations_transactions.csv",
            mime="text/csv"
        )

        st.markdown("")

        st.markdown(
            '<div class="panel-title">Transaction Inspection</div>',
            unsafe_allow_html=True
        )

        transaction_ids = (
            monitor["transaction_id"].astype(str).tolist()
        )

        selected_id = st.selectbox(
            "Select transaction",
            transaction_ids
        )

        selected = monitor[
            monitor["transaction_id"].astype(str)
            == selected_id
        ].iloc[0]

        a, b, c, d = st.columns(4)

        a.metric(
            "Amount",
            f"{selected['amount']:,.2f}"
        )

        b.metric(
            "Risk Level",
            selected["risk_level"]
        )

        c.metric(
            "Anomaly Score",
            f"{selected['anomaly_score']:.5f}"
        )

        d.metric(
            "Model Prediction",
            selected["model_prediction"]
        )

        st.caption(
            f"Customer: {selected['customer_id']} | "
            f"Channel: {selected['channel']} | "
            f"Merchant: {selected['merchant_category']}"
        )

    else:
        show_empty_message()


# ============================================================
# PAGE 3: ANALYTICS
# ============================================================

elif page == "Analytics":

    page_header(
        "BUSINESS INTELLIGENCE",
        "Transaction Analytics",
        "Understand spending patterns, channels, international activity and customer behaviour."
    )

    if filtered.empty:
        show_empty_message()
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        [
            "Channel Analysis",
            "Merchant Analysis",
            "Customer & Geography"
        ]
    )

    # CHANNEL ANALYSIS
    with tab1:

        channel_stats = (
            filtered.groupby("channel")
            .agg(
                transactions=("transaction_id", "count"),
                transaction_value=("amount", "sum"),
                average_amount=("amount", "mean")
            )
            .reset_index()
        )

        st.dataframe(
            channel_stats.style.format({
                "transaction_value": "{:,.2f}",
                "average_amount": "{:,.2f}"
            }),
            width="stretch",
            hide_index=True
        )

        fig = px.bar(
            channel_stats,
            x="channel",
            y="transaction_value",
            color="channel",
            title="Transaction Value by Channel"
        )

        st.plotly_chart(
            apply_plot_style(fig, 350),
            width="stretch"
        )

    # MERCHANT ANALYSIS
    with tab2:

        merchant_stats = (
            filtered.groupby("merchant_category")
            .agg(
                transactions=("transaction_id", "count"),
                total_value=("amount", "sum"),
                average_amount=("amount", "mean")
            )
            .reset_index()
            .sort_values(
                "total_value",
                ascending=False
            )
        )

        st.dataframe(
            merchant_stats.style.format({
                "total_value": "{:,.2f}",
                "average_amount": "{:,.2f}"
            }),
            width="stretch",
            hide_index=True
        )

        fig = px.bar(
            merchant_stats,
            x="merchant_category",
            y="transactions",
            color="total_value",
            title="Merchant Category Transaction Volume"
        )

        st.plotly_chart(
            apply_plot_style(fig, 350),
            width="stretch"
        )

    # CUSTOMER AND GEOGRAPHY
    with tab3:

        international = (
            filtered.groupby("is_international")
            .size()
            .reset_index(name="transactions")
        )

        international["type"] = international[
            "is_international"
        ].map({
            0: "Domestic",
            1: "International"
        })

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                international,
                names="type",
                values="transactions",
                title="Domestic vs International",
                hole=0.6,
                color_discrete_sequence=[
                    "#36D6C5",
                    "#528BFF"
                ]
            )

            st.plotly_chart(
                apply_plot_style(fig, 330),
                width="stretch"
            )

        with right:

            customer_stats = (
                filtered.groupby("customer_id")
                .agg(
                    transactions=("transaction_id", "count"),
                    total_spend=("amount", "sum")
                )
                .reset_index()
                .sort_values(
                    "total_spend",
                    ascending=False
                )
                .head(10)
            )

            fig = px.bar(
                customer_stats,
                x="total_spend",
                y="customer_id",
                orientation="h",
                title="Top 10 Customers by Transaction Value",
                color_discrete_sequence=["#528BFF"]
            )

            fig.update_yaxes(
                categoryorder="total ascending"
            )

            st.plotly_chart(
                apply_plot_style(fig, 330),
                width="stretch"
            )


# ============================================================
# PAGE 4: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    page_header(
        "MACHINE LEARNING",
        "Anomaly Detection Performance",
        "Isolation Forest model evaluation against artificially injected anomaly labels."
    )

    st.markdown(
        '<div class="panel-title">Isolation Forest</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Unsupervised machine learning | 300 estimators | "
        "Contamination: 3% | Random state: 42"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    c2.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    c3.metric(
        "F1 Score",
        f"{metrics['f1_score']:.2%}"
    )

    c4.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.4f}"
    )

    st.markdown("")

    matrix = metrics["confusion_matrix"]

    if (
        len(matrix) == 2
        and all(len(row) == 2 for row in matrix)
    ):

        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=[
                    "Predicted Normal",
                    "Predicted Anomaly"
                ],
                y=[
                    "Actual Normal",
                    "Actual Anomaly"
                ],
                colorscale=[
                    [0, "#142238"],
                    [0.5, "#276A83"],
                    [1, "#36D6C5"]
                ],
                text=matrix,
                texttemplate="%{text}",
                textfont=dict(
                    size=20,
                    color="white"
                ),
                showscale=False
            )
        )

        fig.update_layout(
            title="Confusion Matrix",
            **PLOT_LAYOUT,
            height=350
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    a, b = st.columns(2)

    with a:

        st.metric(
            "Dataset Records",
            f"{metrics['total_records']:,}"
        )

        st.metric(
            "Injected Synthetic Anomalies",
            f"{metrics['synthetic_anomalies']:,}"
        )

    with b:

        st.metric(
            "Model-Flagged Anomalies",
            f"{metrics['predicted_anomalies']:,}"
        )

        st.metric(
            "Model",
            metrics["model"]
        )

    st.warning(
        "IMPORTANT LIMITATION: The model was fitted and evaluated "
        "on the same synthetic dataset. The benchmark is exploratory "
        "and does not measure independent generalisation performance. "
        "Synthetic labels do not represent verified banking fraud. "
        "This is not a production fraud detection system."
    )

    with st.expander("Understanding the evaluation"):

        st.markdown("""
        **Precision:** Proportion of model-flagged transactions that
        match the synthetic anomaly labels.

        **Recall:** Proportion of injected synthetic anomalies identified
        by the model.

        **F1 Score:** Harmonic mean of precision and recall.

        **ROC-AUC:** Measures how well anomaly scores rank synthetic
        anomalies above normal transactions.

        **Next improvement:** Develop customer behaviour and transaction
        velocity features, then evaluate using an independent test set.
        """)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
    BANK OPERATIONS INTELLIGENCE &nbsp; • &nbsp;
    BUILT WITH PYTHON, SQL, SCIKIT-LEARN & STREAMLIT
    <br><br>
    EDUCATIONAL PORTFOLIO PROJECT · SYNTHETIC DATA ONLY
    </div>
    """,
    unsafe_allow_html=True
)
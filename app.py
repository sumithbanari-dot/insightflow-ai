
import streamlit as st
import pandas as pd
import plotly.express as px

from src.analysis import (
    load_analysis_data,
    get_business_summary,
    get_sales_by_month,
    get_top_products,
    get_top_states,
    get_order_status,
    get_category_report
)

from src.customer_analysis import customer_inactivity
from src.ml_models import get_forecast_report
from src.ai_agents import ask_question


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="InsightFlow AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM STYLING
# =====================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111C30;
}

/* Main headings */
h1, h2, h3 {
    color: #E2E8F0 !important;
}

/* Paragraphs and labels */
p, label, span {
    color: #CBD5E1;
}

/* KPI cards */
[data-testid="stMetric"] {
    background-color: #17243A;
    border: 1px solid #263A56;
    padding: 18px;
    border-radius: 12px;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}

/* Buttons */
.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
}

/* Input fields */
.stTextInput input {
    background-color: #17243A;
    color: white;
    border: 1px solid #334155;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #263A56;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return load_analysis_data()


try:
    full_df = load_data()

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# Separate dashboard data from full dataset
df = full_df.copy()


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 InsightFlow AI")

st.sidebar.caption(
    "Multi-Agent Business Analytics & Predictive Intelligence"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Sales Analysis",
        "Product Analysis",
        "Customer Analysis",
        "ML Forecasting",
        "AI Business Assistant"
    ]
)


# =====================================================
# 5. DATE FILTER
# =====================================================

st.sidebar.divider()
st.sidebar.subheader("Dashboard Filters")

if "order_purchase_timestamp" in df.columns:

    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"],
        errors="coerce"
    )

    min_date = df["order_purchase_timestamp"].min()
    max_date = df["order_purchase_timestamp"].max()

    if pd.notna(min_date) and pd.notna(max_date):

        with st.sidebar.expander(
            "Purchase Date",
            expanded=False
        ):

            selected_dates = st.date_input(
                "Select date range",
                value=(min_date.date(), max_date.date()),
                min_value=min_date.date(),
                max_value=max_date.date()
            )

            if (
                isinstance(selected_dates, (tuple, list))
                and len(selected_dates) == 2
            ):

                start_date, end_date = selected_dates

                df = df[
                    df["order_purchase_timestamp"].dt.date.between(
                        start_date,
                        end_date
                    )
                ].copy()


# =====================================================
# 6. COMMON HEADER
# =====================================================

st.title("📊 InsightFlow AI")

st.caption(
    "Dynamic Multi-Agent Business Analytics "
    "& Predictive Intelligence System"
)

st.divider()


# =====================================================
# 7. OVERVIEW
# =====================================================

if page == "Overview":

    st.subheader("Business Overview")

    summary = get_business_summary(df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Orders",
        f"{summary['total_orders']:,}"
    )

    col2.metric(
        "Item Price Revenue",
        f"R$ {summary['total_item_price_revenue']:,.2f}"
    )

    col3.metric(
        "Average Order Value",
        f"R$ {summary['average_order_value']:,.2f}"
    )

    col4.metric(
        "Items Sold",
        f"{summary['total_items_sold']:,}"
    )

    st.divider()

    st.subheader("Monthly Sales Performance")

    monthly = get_sales_by_month(df)

    if not monthly.empty:

        fig = px.line(
            monthly,
            x="month",
            y="revenue",
            markers=True,
            title="Monthly Revenue"
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Month",
            yaxis_title="Revenue (BRL)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Top Product Categories")

        products = get_top_products(df)

        if not products.empty:

            fig = px.bar(
                products.head(5),
                x="revenue",
                y=products.columns[0],
                orientation="h",
                title="Top 5 Categories"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        st.subheader("Order Status")

        status = get_order_status(df)

        if not status.empty:

            fig = px.pie(
                status,
                names="order_status",
                values="order_count",
                hole=0.45,
                title="Order Status Distribution"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# =====================================================
# 8. SALES ANALYSIS
# =====================================================

elif page == "Sales Analysis":

    st.subheader("Sales Analysis")

    monthly = get_sales_by_month(df)

    if monthly.empty:

        st.warning("No sales data available.")

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Item Price Revenue",
            f"R$ {monthly['revenue'].sum():,.2f}"
        )

        col2.metric(
            "Average Monthly Revenue",
            f"R$ {monthly['revenue'].mean():,.2f}"
        )

        st.divider()

        fig = px.bar(
            monthly,
            x="month",
            y="revenue",
            color="revenue",
            title="Monthly Revenue"
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Month",
            yaxis_title="Revenue (BRL)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Monthly Sales Details")

        st.dataframe(
            monthly,
            use_container_width=True
        )


# =====================================================
# 9. PRODUCT ANALYSIS
# =====================================================

elif page == "Product Analysis":

    st.subheader("Product Category Analysis")

    products = get_top_products(df)

    if not products.empty:

        fig = px.bar(
            products,
            x="revenue",
            y=products.columns[0],
            orientation="h",
            color="revenue",
            title="Top 10 Product Categories"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Category Revenue Details")

        st.dataframe(
            products,
            use_container_width=True
        )

    st.divider()

    st.subheader("Customer State Analysis")

    states = get_top_states(df)

    if not states.empty:

        fig = px.bar(
            states,
            x="customer_state",
            y="revenue",
            color="revenue",
            title="Top Customer States"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            states,
            use_container_width=True
        )

    st.divider()

    st.subheader("Category Business Metrics")

    report = get_category_report(df)
    metrics = report["category_metrics"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Top 10 Revenue",
        f"R$ {metrics['top_10_revenue']:,.2f}"
    )

    col2.metric(
        "Top 10 Share",
        f"{metrics['top_10_share_of_total_revenue_percent']}%"
    )

    col3.metric(
        "Home Category Revenue",
        f"R$ {metrics['home_categories_revenue']:,.2f}"
    )


# =====================================================
# 10. CUSTOMER ANALYSIS
# =====================================================

elif page == "Customer Analysis":

    st.subheader("Customer Analytics")

    try:

        customers = customer_inactivity(df)

        total_customers = len(customers)

        inactive_customers = customers[
            customers["risk"].isin(["high", "medium"])
        ].shape[0]

        high_risk = customers[
            customers["risk"] == "high"
        ].shape[0]

        average_spend = (
            customers["monetary"].mean()
            if not customers.empty else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

        col2.metric(
            "Inactive / At-Risk",
            f"{inactive_customers:,}"
        )

        col3.metric(
            "High Risk Customers",
            f"{high_risk:,}"
        )

        col4.metric(
            "Average Customer Spend",
            f"R$ {average_spend:,.2f}"
        )

        st.divider()

        st.subheader("Customer Risk Distribution")

        if not customers.empty:

            risk_counts = (
                customers["risk"]
                .value_counts()
                .rename_axis("Risk")
                .reset_index(name="Customers")
            )

            fig = px.pie(
                risk_counts,
                names="Risk",
                values="Customers",
                hole=0.45,
                title="Customer Segmentation"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Customer Details")

        st.dataframe(
            customers,
            use_container_width=True
        )

        st.caption(
            "Customer inactivity is based on historical purchase "
            "recency and rule-based thresholds. It is not a "
            "trained churn prediction model."
        )

    except Exception as e:

        st.error(f"Customer analysis error: {e}")


# =====================================================
# 11. ML FORECASTING - BUSINESS VIEW
# =====================================================

elif page == "ML Forecasting":

    st.subheader("Sales Forecast")

    st.write(
        "Understand expected sales performance "
        "and upcoming business trends."
    )

    try:

        # Uses full historical dataset
        report = get_forecast_report(full_df)

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Revenue",
            f"R$ {report['next_month_prediction']:,.2f}",
            report["next_month"]
        )

        col2.metric(
            "Recent Sales Trend",
            report["trend"],
            f"{report['trend_change_percent']}%"
        )

        st.divider()

        st.subheader("Historical Sales Performance")

        monthly = report["monthly_sales"]

        fig = px.line(
            monthly,
            x="month",
            y="revenue",
            markers=True,
            title="Monthly Revenue Trend"
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Month",
            yaxis_title="Revenue (BRL)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Business Insights")

        if report["trend"] == "Increasing":

            st.success(
                "Sales are showing an increasing trend. "
                "Consider preparing inventory for higher demand."
            )

        elif report["trend"] == "Decreasing":

            st.warning(
                "Sales are showing a decreasing trend. "
                "Review product demand and marketing performance."
            )

        else:

            st.info(
                "Sales are relatively stable, or there is "
                "insufficient data to identify a clear trend."
            )

        st.subheader("Recommended Actions")

        if report["trend"] == "Increasing":

            st.write(
                "1. Prepare inventory for categories with "
                "strong historical sales."
            )

            st.write(
                "2. Review delivery capacity and supplier "
                "readiness for potential demand growth."
            )

        elif report["trend"] == "Decreasing":

            st.write(
                "1. Investigate categories and regions "
                "experiencing declining sales."
            )

            st.write(
                "2. Consider targeted promotions and "
                "customer retention campaigns."
            )

        else:

            st.write(
                "1. Monitor category-level sales to identify "
                "growth opportunities."
            )

            st.write(
                "2. Maintain inventory based on historical demand."
            )

        st.caption(
            "Revenue represents product item prices excluding freight. "
            "Forecasts are estimates based on historical sales."
        )

    except Exception as e:

        st.error(
            f"Unable to generate sales forecast: {e}"
        )


# =====================================================
# 12. AI BUSINESS ASSISTANT
# =====================================================

elif page == "AI Business Assistant":

    st.subheader("🤖 AI Business Assistant")

    st.write(
        "Ask questions about revenue, sales, products, "
        "customers and future predictions."
    )

    if "chat_history" not in st.session_state:

        st.session_state.chat_history = []

    # Display conversation history
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask your business question..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "AI agents are analyzing your question..."
            ):

                try:

                    answer = ask_question(question)

                    answer = str(answer)

                    st.markdown(answer)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    error_message = (
                        f"Unable to generate insights: {e}"
                    )

                    st.error(error_message)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_message
                    })

    if st.button("Clear Chat"):

        st.session_state.chat_history = []
        st.rerun()


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "InsightFlow AI | Business Analytics & Predictive Intelligence "
    "| Python • Pandas • Scikit-learn • LangGraph • Gemini"
)

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.express as px
import plotly.graph_objects as go

# ---- Streamlit Page Config ----
st.set_page_config(page_title="Vodafone Financial Dashboard", layout="wide")
st.title("📊 Vodafone SIM Sales – Financial Dashboard")

# ---- Load Data with Caching ----
@st.cache_data
def load_data():
    df = pd.read_csv("vodafone_sim_sales_2023.csv")
    df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m')
    df.set_index('Date', inplace=True)
    return df

df = load_data()

# ---- Sidebar Filters ----
st.sidebar.header("Filters")
start_date, end_date = st.sidebar.date_input(
    "Select Date Range",
    [df.index.min(), df.index.max()]
)
df_filtered = df.loc[start_date:end_date]

sim_types = st.sidebar.multiselect(
    "Select SIM Type",
    ["Prepaid_Sales","Postpaid_Sales","DataSIM_Sales"],
    default=["Prepaid_Sales","Postpaid_Sales","DataSIM_Sales"]
)
df_sim = df_filtered[sim_types]

# ---- Tabs for Layout ----
tab1, tab2, tab3 = st.tabs(["🔑 KPIs", "📈 Revenue & Profit", "📱 SIM Sales & Forecast"])

# ---- TAB 1: KPIs ----
with tab1:
    st.subheader("Key Financial Metrics")
    col1, col2, col3 = st.columns(3)
    
    # Revenue
    latest_revenue = df_filtered['Revenue'][-1]
    prev_revenue = df_filtered['Revenue'][-2] if len(df_filtered) > 1 else latest_revenue
    revenue_change = (latest_revenue - prev_revenue) / prev_revenue * 100 if prev_revenue else 0
    col1.metric("Revenue", f"{latest_revenue:,.0f} EGP", f"{revenue_change:.2f}% vs last month")
    
    # Profit
    latest_profit = df_filtered['Profit'][-1]
    prev_profit = df_filtered['Profit'][-2] if len(df_filtered) > 1 else latest_profit
    profit_change = (latest_profit - prev_profit) / prev_profit * 100 if prev_profit else 0
    col2.metric("Profit", f"{latest_profit:,.0f} EGP", f"{profit_change:.2f}% vs last month")
    
    # Profit Margin
    latest_margin = (latest_profit / latest_revenue)*100 if latest_revenue else 0
    col3.metric("Profit Margin", f"{latest_margin:.2f}%")

# ---- TAB 2: Revenue & Profit Trend ----
with tab2:
    st.subheader("Revenue & Profit Trend")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['Revenue'],
                             mode='lines+markers', name='Revenue'))
    fig.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['Profit'],
                             mode='lines+markers', name='Profit'))
    fig.update_layout(yaxis_title="EGP", xaxis_title="Date", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

# ---- TAB 3: SIM Sales & Forecast ----
with tab3:
    st.subheader("SIM Sales Trend")
    fig2 = go.Figure()
    for sim in sim_types:
        fig2.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered[sim],
                                  mode='lines+markers', name=sim))
    fig2.update_layout(yaxis_title="Number of SIMs", xaxis_title="Date", hovermode="x unified")
    st.plotly_chart(fig2, use_container_width=True)

    # ---- Revenue Forecast ----
    st.subheader("Revenue Forecast (Next 6 Months)")
    df_filtered['Time_Index'] = np.arange(len(df_filtered))
    X = df_filtered[['Time_Index']]
    y = df_filtered['Revenue']
    model = LinearRegression()
    model.fit(X, y)
    
    future_index = np.arange(len(df_filtered), len(df_filtered)+6)
    future_df = pd.DataFrame({'Time_Index': future_index})
    forecast = model.predict(future_df)
    future_dates = pd.date_range(start=df_filtered.index[-1] + pd.DateOffset(months=1),
                                 periods=6, freq='MS')
    forecast_df = pd.DataFrame({'Forecast Revenue': forecast}, index=future_dates)
    
    # Plot Forecast
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['Revenue'],
                              mode='lines+markers', name='Actual'))
    fig3.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['Forecast Revenue'],
                              mode='lines+markers', name='Forecast',
                              line=dict(dash='dash', color='red')))
    fig3.update_layout(yaxis_title="EGP", xaxis_title="Date", hovermode="x unified")
    st.plotly_chart(fig3, use_container_width=True)

    # Forecast Table
    st.subheader("Forecasted Revenue Table")
    st.table(forecast_df.style.format("{:,.0f} EGP"))

st.success("✅ Dashboard Ready")

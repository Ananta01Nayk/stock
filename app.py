import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from datetime import date, timedelta

# Title
st.title("📈 Stock Market Prediction App")

# Sidebar inputs
st.sidebar.header("Stock Settings")
ticker = st.sidebar.text_input("Enter Stock Ticker (e.g. AAPL, TSLA, INFY.BO)", "AAPL")
start_date = st.sidebar.date_input("Start Date", date(2015, 1, 1))
end_date = st.sidebar.date_input("End Date", date.today())

# Fetch data
st.subheader(f"Stock Data for {ticker}")
data = yf.download(ticker, start=start_date, end=end_date)

if data.empty:
    st.warning("⚠️ No data found. Please check ticker or date range.")
    st.stop()

st.write(data.tail())

# Plot historical prices
st.subheader("📊 Closing Price Trend")
fig, ax = plt.subplots()
ax.plot(data['Close'], label="Close Price")
ax.legend()
st.pyplot(fig)

# Feature Engineering
data['Days'] = np.arange(len(data)).reshape(-1, 1)

# Train-Test Split
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]
test = data.iloc[train_size:]

# Model Training (Linear Regression)
model = LinearRegression()
model.fit(train['Days'].values.reshape(-1, 1), train['Close'].values)

# Predictions
test['Predictions'] = model.predict(test['Days'].values.reshape(-1, 1))

# Plot predictions
st.subheader("🔮 Predicted vs Actual Prices")
fig2, ax2 = plt.subplots()
ax2.plot(train['Close'], label="Train Data")
ax2.plot(test['Close'], label="Test Data")
ax2.plot(test['Predictions'], label="Predictions")
ax2.legend()
st.pyplot(fig2)

# Future Prediction
future_days = st.sidebar.slider("Days to Predict", 1, 30, 7)
last_day = data['Days'].iloc[-1]
future_days_arr = np.arange(last_day + 1, last_day + future_days + 1).reshape(-1, 1)
future_pred = model.predict(future_days_arr)

# Show future predictions
st.subheader(f"📌 Prediction for next {future_days} days")
future_dates = [end_date + timedelta(days=i) for i in range(1, future_days+1)]
future_df = pd.DataFrame({"Date": future_dates, "Predicted Close": future_pred})
st.write(future_df)

# Plot future forecast
fig3, ax3 = plt.subplots()
ax3.plot(data['Close'], label="Historical Price")
ax3.plot(future_df["Date"], future_df["Predicted Close"], label="Future Prediction", linestyle="--")
ax3.legend()
st.pyplot(fig3)

st.success("✅ Prediction complete!")

"""
Niva AI — Complete Streamlit App
Run locally with: streamlit run app.py
Or deploy free on Streamlit Community Cloud (no install needed on your computer).
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime
import base64
import json
import requests

st.set_page_config(page_title="Niva AI", layout="wide")

# ---------------------------------------------------------------------------
# INDICATOR ENGINE (same logic as niva_indicators.py, inlined for single-file deploy)
# ---------------------------------------------------------------------------
def supertrend(df, atr_period=10, multiplier=3.0):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / atr_period, min_periods=atr_period).mean()
    hl2 = (high + low) / 2
    upperband = hl2 + multiplier * atr
    lowerband = hl2 - multiplier * atr
    final_upper = upperband.copy()
    final_lower = lowerband.copy()
    st_line = pd.Series(index=df.index, dtype="float64")
    direction = pd.Series(index=df.index, dtype="int64")
    for i in range(1, len(df)):
        final_upper.iloc[i] = min(upperband.iloc[i], final_upper.iloc[i-1]) if close.iloc[i-1] <= final_upper.iloc[i-1] else upperband.iloc[i]
        final_lower.iloc[i] = max(lowerband.iloc[i], final_lower.iloc[i-1]) if close.iloc[i-1] >= final_lower.iloc[i-1] else lowerband.iloc[i]
    for i in range(1, len(df)):
        if close.iloc[i] <= final_upper.iloc[i]:
            direction.iloc[i] = -1
            st_line.iloc[i] = final_upper.iloc[i]
        else:
            direction.iloc[i] = 1
            st_line.iloc[i] = final_lower.iloc[i]
    df["Supertrend"] = st_line
    df["Supertrend_Direction"] = direction
    return df

def moving_averages(df, fast_len=20, slow_len=50):
    df["MA_Fast"] = df["Close"].rolling(fast_len).mean()
    df["MA_Slow"] = df["Close"].rolling(slow_len).mean()
    df["MA_Trend"] = np.where(df["MA_Fast"] > df["MA_Slow"], 1, -1)
    return df

def bollinger_bands(df, length=20, std_mult=2.0):
    mid = df["Close"].rolling(length).mean()
    std = df["Close"].rolling(length).std()
    df["BB_Mid"], df["BB_Upper"], df["BB_Lower"] = mid, mid + std_mult*std, mid - std_mult*std
    return df

def macd(df, fast=12, slow=26, signal=9):
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    return df

def build_signal(df):
    votes = pd.DataFrame(index=df.index)
    votes["st"] = df["Supertrend_Direction"]
    votes["ma"] = df["MA_Trend"]
    votes["macd"] = np.where(df["MACD"] > df["MACD_Signal"], 1, -1)
    df["Signal_Score"] = votes.sum(axis=1)
    df["Confidence_Pct"] = (votes.sum(axis=1).abs() / 3 * 100)
    df["Direction"] = np.where(df["Signal_Score"] > 0, "BULLISH", np.where(df["Signal_Score"] < 0, "BEARISH", "NEUTRAL"))
    return df

def run_pipeline(df):
    df = supertrend(df)
    df = moving_averages(df)
    df = bollinger_bands(df)
    df = macd(df)
    df = build_signal(df)
    return df

def simple_backtest(df, risk_reward=2.0, atr_sl_mult=1.5):
    """Naive backtest: enter on signal flip, SL = ATR-based, TP = risk_reward x SL distance."""
    trades = []
    position = None
    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i-1]
        if position is None and row["Signal_Score"] == 3 and prev["Signal_Score"] != 3:
            entry = row["Close"]
            sl_dist = row.get("Supertrend", entry) 
            sl = entry - abs(entry - sl_dist) if not pd.isna(sl_dist) else entry * 0.98
            tp = entry + abs(entry - sl) * risk_reward
            position = {"entry": entry, "sl": sl, "tp": tp, "entry_date": df.index[i]}
        elif position is not None:
            if row["Low"] <= position["sl"]:
                trades.append({**position, "exit": position["sl"], "exit_date": df.index[i], "result": "LOSS"})
                position = None
            elif row["High"] >= position["tp"]:
                trades.append({**position, "exit": position["tp"], "exit_date": df.index[i], "result": "WIN"})
                position = None
    return pd.DataFrame(trades)

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("Niva AI — Trading Research Platform")
tab1, tab2, tab3 = st.tabs(["📈 Live Signal & Backtest", "🖼️ Chart Screenshot Analysis", "ℹ️ About"])

with tab1:
    col1, col2, col3 = st.columns(3)
    ticker_map = {"Nifty 50": "^NSEI", "Bank Nifty": "^NSEBANK", "Custom": None}
    with col1:
        choice = st.selectbox("Instrument", list(ticker_map.keys()))
        if choice == "Custom":
            ticker = st.text_input("Enter Yahoo Finance ticker (e.g. RELIANCE.NS)", "RELIANCE.NS")
        else:
            ticker = ticker_map[choice]
    with col2:
        period = st.selectbox("History", ["3mo", "6mo", "1y", "2y"], index=2)
    with col3:
        interval = st.selectbox("Interval", ["1d", "1h", "15m"], index=0)

    if st.button("Run Analysis", type="primary"):
        with st.spinner("Fetching data and computing signals..."):
            data = yf.download(ticker, period=period, interval=interval, progress=False)
            if data.empty:
                st.error("No data returned. Check the ticker symbol.")
            else:
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                data = run_pipeline(data)
                latest = data.iloc[-1]

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Close", f"{latest['Close']:.2f}")
                m2.metric("Direction", latest["Direction"])
                m3.metric("Confidence", f"{latest['Confidence_Pct']:.0f}%")
                m4.metric("Supertrend", f"{latest['Supertrend']:.2f}")

                fig = go.Figure()
                fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"],
                                              low=data["Low"], close=data["Close"], name="Price"))
                fig.add_trace(go.Scatter(x=data.index, y=data["MA_Fast"], name="MA Fast", line=dict(color="blue")))
                fig.add_trace(go.Scatter(x=data.index, y=data["MA_Slow"], name="MA Slow", line=dict(color="orange")))
                fig.add_trace(go.Scatter(x=data.index, y=data["BB_Upper"], name="BB Upper", line=dict(color="gray", dash="dot")))
                fig.add_trace(go.Scatter(x=data.index, y=data["BB_Lower"], name="BB Lower", line=dict(color="gray", dash="dot")))
                fig.update_layout(height=600, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Backtest (naive, signal-flip entries)")
                trades = simple_backtest(data)
                if len(trades) > 0:
                    win_rate = (trades["result"] == "WIN").mean() * 100
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total Trades", len(trades))
                    c2.metric("Win Rate", f"{win_rate:.1f}%")
                    c3.metric("Wins / Losses", f"{(trades['result']=='WIN').sum()} / {(trades['result']=='LOSS').sum()}")
                    st.dataframe(trades)
                else:
                    st.info("No completed trades in this period/setup.")

                st.caption("⚠️ Paper-trading tool. Not investment advice. Backtest results are historical, not predictive.")

with tab2:
    st.write("Upload a chart screenshot for AI-based technical read (trend, S/R, Fibonacci, RSI, scenarios).")
    api_key = st.secrets.get("ANTHROPIC_API_KEY", None) if hasattr(st, "secrets") else None
    if not api_key:
        st.warning("No API key configured yet. Add ANTHROPIC_API_KEY in Streamlit Cloud 'Secrets' settings to enable this tab. (See setup guide.)")
    uploaded = st.file_uploader("Upload chart image", type=["png", "jpg", "jpeg"])
    if uploaded and api_key:
        img_b64 = base64.b64encode(uploaded.read()).decode()
        st.image(uploaded, caption="Uploaded chart", use_container_width=True)
        if st.button("Analyze Chart"):
            with st.spinner("Analyzing..."):
                prompt = """You are a technical analysis engine for Indian equity/index charts.
Analyze the attached chart screenshot and return ONLY valid JSON with keys:
trend_direction, trend_strength, support_levels, resistance_levels, fibonacci_levels,
rsi_read, momentum, bullish_scenario (description, probability_pct, entry, stop_loss, target),
bearish_scenario (same fields), confidence_score, risk_notes, disclaimer.
Base all levels only on what's visible in the image. Use null where not visible."""
                resp = requests.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                    json={
                        "model": "claude-sonnet-4-6",
                        "max_tokens": 1000,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                                {"type": "text", "text": prompt}
                            ]
                        }]
                    }
                )
                try:
                    result_text = resp.json()["content"][0]["text"]
                    result_json = json.loads(result_text.strip().strip("```json").strip("```"))
                    st.json(result_json)
                except Exception as e:
                    st.error(f"Could not parse response: {e}")
                    st.text(resp.text)

with tab3:
    st.markdown("""
    ### Niva AI
    A zero-cost research and signal platform for Nifty, Bank Nifty, and NSE stocks.

    **This is a research/paper-trading tool.** No real orders are placed by this app.
    Live execution requires connecting your own broker API (Upstox/Fyers/Angel One) — a separate,
    deliberate step covered in the setup guide, not something this app does automatically.
    """)

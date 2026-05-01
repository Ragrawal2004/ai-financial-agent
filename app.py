import streamlit as st
import requests
import os

st.set_page_config(page_title="AI Portfolio Manager", page_icon="📈", layout="wide")

st.title("📈 Multi-Agent Financial Analyst")
st.markdown("Powered by LLaMA-3.3, Tavily, YFinance, and Custom Python Agents.")

ticker = st.text_input("Enter a Stock Ticker (e.g., TSLA, AAPL, NVDA):", placeholder="TSLA")
analyze_button = st.button("Generate Professional Briefing")

if analyze_button and ticker:
    if not ticker.strip():
        st.warning("Please enter a valid ticker.")
    else:
        with st.spinner(f'🤖 Agents are analyzing {ticker.upper()}... This may take 30-60 seconds.'):
            try:
                api_url = "http://localhost:8000/analyze"
                payload = {"query": f"Provide a full professional briefing on {ticker}"}
                
                response = requests.post(api_url, json=payload)
                response.raise_for_status() 
                
                data = response.json()
                report = data.get("report", "No report generated.")
                chart_path = data.get("chart_path", "")
                
                # 1. Render the text report
                st.markdown("---")
                st.markdown(report, unsafe_allow_html=True)
                
                # 2. BULLETPROOF IMAGE RENDERING
                # Check if the file actually exists on the computer
                if os.path.exists(chart_path):
                    st.markdown("### 📊 Technical Chart")
                    st.image(chart_path, caption=f"{ticker.upper()} Price Action", use_column_width=True)
                else:
                    st.info("Chart could not be generated for this ticker.")
                
            except requests.exceptions.ConnectionError:
                st.error("❌ Connection Error: Make sure the FastAPI backend is running!")
            except Exception as e:
                st.error(f"An error occurred: {e}")

elif analyze_button:
    st.warning("Please enter a stock ticker first.")
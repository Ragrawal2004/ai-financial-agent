import os
import re
import yfinance as yf
from tavily import TavilyClient

import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

from phi.agent import Agent
from phi.model.groq import Groq

# ==========================================
# 1. SETUP API KEYS
# ==========================================
os.environ["GROQ_API_KEY"] = "your_groq_api_key_here"
os.environ["TAVILY_API_KEY"] = "your_tavily_api_key_here"

os.makedirs("charts", exist_ok=True)

# ==========================================
# 2. PURE PYTHON DATA GATHERING (No LLM Tools)
# ==========================================
def get_fundamentals(ticker: str) -> str:
    """Fetches data directly via YFinance Python library."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return f"""
        - **Current Price:** ${info.get('currentPrice', 'N/A')}
        - **Market Cap:** ${info.get('marketCap', 'N/A')}
        - **Trailing P/E:** {info.get('trailingPE', 'N/A')}
        - **Forward P/E:** {info.get('forwardPE', 'N/A')}
        - **52 Week High:** ${info.get('fiftyTwoWeekHigh', 'N/A')}
        - **52 Week Low:** ${info.get('fiftyTwoWeekLow', 'N/A')}
        - **Average Volume:** {info.get('averageVolume', 'N/A')}
        """
    except Exception as e:
        return f"Error fetching fundamentals: {e}"

def get_web_news(ticker: str) -> str:
    """Fetches news directly via Tavily Python library."""
    try:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        response = client.search(query=f"{ticker} stock news analysis today", max_results=3)
        
        articles = []
        for r in response['results']:
            articles.append(f"- **{r['title']}**: {r['content']} \n  *Source: {r['url']}*")
        return "\n\n".join(articles)
    except Exception as e:
        return f"Error fetching news: {e}"

def calculate_rsi(ticker: str) -> str:
    """Calculates RSI via Python."""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1mo")
        delta = hist['Close'].diff()
        gain = (delta.where(delta > 0, 0)).mean()
        loss = (-delta.where(delta < 0, 0)).mean()
        
        if loss == 0: return f"{ticker} RSI is 100 (Extreme upward momentum)"
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        status = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"
        return f"{ticker} RSI is {rsi:.2f} — Status: {status}"
    except Exception as e:
        return f"Error calculating RSI: {e}"

def generate_stock_chart(ticker: str) -> str:
    """Generates chart via Python."""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="3mo")
        plt.figure(figsize=(10, 5))
        plt.plot(hist.index, hist['Close'], label='Close Price', color='blue')
        plt.title(f"{ticker.upper()} - 3 Month Price Action")
        plt.grid(True); plt.legend()
        
        filename = f"charts/{ticker.lower()}_chart.png"
        plt.savefig(filename, bbox_inches='tight')
        plt.close()
        return filename
    except Exception as e:
        return None

# ==========================================
# 3. THE AGENT TEAM (ALL TOOLS REMOVED)
# ==========================================
# We only need two agents now: One to format data, one to write the final report.
# We use llama-3.3-70b-versatile for everything because there are NO tools to crash.

data_formatter = Agent(
    name='DataFormatter',
    model=Groq(id='llama-3.3-70b-versatile'),
    tools=[], 
    instructions=[
        'You are a financial data analyst.',
        'Take the raw data provided, calculate the sentiment score (1-10) based on the news, and format everything into clean markdown sections.',
        'Sections: Fundamentals, Technical Data (include RSI), News, and Sentiment Score.'
    ],
    show_tools_calls=False, 
    markdown=True,
)

lead_manager = Agent(
    name='LeadManager',
    model=Groq(id='llama-3.3-70b-versatile'),
    tools=[], 
    instructions=[
        'You are the Lead Portfolio Manager.',
        'Take the formatted data and write a highly professional stock briefing.',
        'Structure: 1. Executive Summary, 2. Fundamentals, 3. Technical Analysis, 4. News & Sentiment, 5. Risk Assessment (deduce 3 risks).'
    ],
    show_tools_calls=False, 
    markdown=True,
)

# ==========================================
# 4. MANUAL ORCHESTRATION
# ==========================================
def generate_financial_report(query: str) -> dict:
    # 1. Extract Ticker
    match = re.search(r'\b([A-Z]{2,5})\b', query)
    ticker = match.group(1) if match else query.split()[0].upper()
    
    # 2. RUN ALL PYTHON FUNCTIONS SIMULTANEOUSLY (Extremely fast)
    print(f"Fetching raw data for {ticker} via Python...")
    fund_data = get_fundamentals(ticker)
    news_data = get_web_news(ticker)
    rsi_data = calculate_rsi(ticker)
    chart_path = generate_stock_chart(ticker)
    
    # 3. Pass raw data to the first LLM to format it
    print("Formatting data with AI...")
    formatting_prompt = f"""
    TICKER: {ticker}
    FUNDAMENTALS: {fund_data}
    NEWS: {news_data}
    RSI: {rsi_data}
    
    Format this into clean markdown sections.
    """
    formatted_response = data_formatter.run(formatting_prompt)
    formatted_text = formatted_response.content if hasattr(formatted_response, 'content') else str(formatted_response)
    
    # 4. Pass formatted data to the Lead Manager for the final report
    print("Writing final briefing...")
    final_prompt = f"Write the final stock briefing based on this data:\n\n{formatted_text}"
    final_response = lead_manager.run(final_prompt)
    final_text = final_response.content if hasattr(final_response, 'content') else str(final_response)
    
    return {
        "report": final_text,
        "chart_path": chart_path
    }
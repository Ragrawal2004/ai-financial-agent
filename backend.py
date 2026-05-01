from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from main import generate_financial_report

app = FastAPI(title="Multi-Agent Financial API")

# We still keep this so FastAPI doesn't crash if accessed directly, 
# but Streamlit won't use it anymore!
app.mount("/charts", StaticFiles(directory="charts"), name="charts")

class QueryRequest(BaseModel):
    query: str

@app.post("/analyze")
def analyze_stock(request: QueryRequest):
    # main.py now returns a dictionary
    result = generate_financial_report(request.query)
    
    # Send the dictionary to Streamlit
    return result
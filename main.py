from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Load model
model = joblib.load("model.pkl")

app = FastAPI(title="Loan Approval API")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    return FileResponse("static/index.html")
# Define request schema
class LoanApplication(BaseModel):
    loan_id: int
    no_of_dependents: int
    education: int
    self_employed: int
    income_annum: int
    loan_amount: int
    loan_term: int
    cibil_score: int
    residential_assets_value: int
    commercial_assets_value: int
    luxury_assets_value: int
    bank_asset_value: int


@app.get("/")
def home():
    return {"message": "Loan Approval Model API is running"}


@app.post("/predict")
def predict(data: LoanApplication):

    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])

    # Predict
    prediction = model.predict(df)[0]

    # Convert to label
    label = "Approved" if prediction == 1 else "Rejected"

    return {
        "loan_id": data.loan_id,
        "prediction": label
    }
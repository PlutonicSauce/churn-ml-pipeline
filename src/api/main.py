"""
api for churn prediction

run: uvicorn src.api.main:app --reload
docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

# paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

app = FastAPI(
    title="churn prediction api",
    description="predict customer churn",
    version="1.0"
)

# load on startup
MODEL = None
ENCODERS = None


class CustomerData(BaseModel):
    """customer input"""
    # demographics
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    
    # account
    tenure: int
    
    # services
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    
    # contract
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    
    # charges
    MonthlyCharges: float
    TotalCharges: float
    
    class Config:
        schema_extra = {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 3,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.0,
                "TotalCharges": 210.0
            }
        }


class Prediction(BaseModel):
    """Prediction output"""
    churn_probability: float
    will_churn: bool
    risk_level: str
    timestamp: str


def load_model():
    """Load the trained model"""
    global MODEL, ENCODERS
    
    print("Loading model...")
    MODEL = joblib.load(MODELS_DIR / "best_model.pkl")
    
    # load encoders if they exist
    encoder_path = DATA_DIR / "encoders.pkl"
    if encoder_path.exists():
        ENCODERS = joblib.load(encoder_path)
    
    print("Model loaded")


def preprocess_input(data: CustomerData) -> pd.DataFrame:
    """
    turn input into features
    needs to match training exactly
    """
    df = pd.DataFrame([data.dict()])
    
    # same features as training
    # tenure
    df['is_new_customer'] = (df['tenure'] <= 6).astype(int)
    df['tenure_segment'] = pd.cut(
        df['tenure'],
        bins=[-1, 12, 36, 100],
        labels=['new', 'established', 'loyal']
    )
    df['tenure_years'] = df['tenure'] / 12
    
    # services
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['num_services'] = (df[service_cols] == 'Yes').sum(axis=1)
    df['has_add_ons'] = (df['num_services'] > 0).astype(int)
    df['has_fiber'] = (df['InternetService'] == 'Fiber optic').astype(int)
    
    # financial
    df['avg_monthly'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['high_spender'] = (df['MonthlyCharges'] > 89.85).astype(int)  # from training
    df['electronic_check'] = (df['PaymentMethod'] == 'Electronic check').astype(int)
    
    # contract
    df['month_to_month'] = (df['Contract'] == 'Month-to-month').astype(int)
    df['long_contract'] = (df['Contract'].isin(['One year', 'Two year'])).astype(int)
    
    # interactions
    df['new_and_mtm'] = df['is_new_customer'] * df['month_to_month']
    df['expensive_mtm'] = df['high_spender'] * df['month_to_month']
    
    # encode
    categorical_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod', 'tenure_segment'
    ]
    
    for col in categorical_cols:
        if col in ENCODERS:
            try:
                df[col] = ENCODERS[col].transform(df[col].astype(str))
            except:
                df[col] = -1  # unseen
    
    df = df.drop(['customerID'], axis=1, errors='ignore')
    
    return df


@app.on_event("startup")
async def startup():
    """Load model when API starts"""
    load_model()


@app.get("/")
def root():
    """Basic info"""
    return {
        "name": "Churn Prediction API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    """Health check"""
    return {
        "status": "healthy" if MODEL is not None else "model not loaded",
        "model_loaded": MODEL is not None
    }


@app.post("/predict", response_model=Prediction)
def predict(customer: CustomerData):
    """
    predict churn for a customer
    returns probability and risk level
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    
    try:
        # preprocess
        X = preprocess_input(customer)
        
        # predict
        prob = float(MODEL.predict_proba(X)[0, 1])
        will_churn = prob >= 0.5
        
        # risk buckets
        if prob >= 0.7:
            risk = "High"
        elif prob >= 0.4:
            risk = "Medium"
        else:
            risk = "Low"
        
        return Prediction(
            churn_probability=round(prob, 3),
            will_churn=will_churn,
            risk_level=risk,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

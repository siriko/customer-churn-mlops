
# ==================================================
# STEP 31: Create FastAPI Application
# ==================================================

import pandas as pd
from fastapi import FastAPI
import joblib
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Literal


app = FastAPI()


# ==================================================
# STEP 31.2: Create Home Endpoint
# ==================================================

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running!"}


# ==================================================
# STEP 31.4B: Load Saved Machine Learning Pipeline
# ==================================================

# Define the location of our saved Random Forest pipeline.
model_path = (
    Path(__file__).resolve().parent
    / "models"
    / "customer_churn_pipeline.joblib"
)

# Load the previously trained preprocessing and ML pipeline.
model = joblib.load(model_path)

# Confirm that the pipeline loaded successfully.
print("Customer Churn ML Pipeline Loaded Successfully!")


# ==================================================
# STEP 31.7D: Complete Customer Input Validation
# ==================================================

class CustomerInput(BaseModel):

    # Gender must match a category in the training dataset.
    gender: Literal["Male", "Female"]

    # SeniorCitizen must be either 0 or 1.
    SeniorCitizen: int = Field(ge=0, le=1, strict=True)

    # Customer relationship information.
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]

    # Customer tenure must be between 0 and 72 months.
    tenure: int = Field(ge=0, le=72, strict=True)

    # Phone service information.
    PhoneService: Literal["Yes", "No"]

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service"
    ]

    # Internet service information.
    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No"
    ]

    # Internet-related services.
    OnlineSecurity: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    OnlineBackup: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    DeviceProtection: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    TechSupport: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    StreamingTV: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    StreamingMovies: Literal[
        "Yes",
        "No",
        "No internet service"
    ]

    # Customer contract information.
    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year"
    ]

    PaperlessBilling: Literal["Yes", "No"]

    # Payment method information.
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    # Charges cannot be negative.
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# ==================================================
# STEP 31.6E: Predict Customer Churn and Probability
# ==================================================

@app.post("/predict")
def predict_churn(customer: CustomerInput):

    # Convert customer information into a DataFrame.
    customer_data = pd.DataFrame([customer.model_dump()])

    # Predict whether the customer will churn.
    prediction = model.predict(customer_data)[0]

    # Calculate the probability of churn (class 1).
    churn_probability = model.predict_proba(customer_data)[0][1]

    # Convert numerical prediction into a readable label.
    churn_status = "Yes" if int(prediction) == 1 else "No"

    # Return both prediction and probability.
    return {
        "churn_prediction": churn_status,
        "churn_probability": round(float(churn_probability), 4)
    }

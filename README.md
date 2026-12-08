
# Customer Churn Prediction with MLOps

## Project Overview

This project develops an end-to-end machine learning pipeline to predict customer churn using the IBM Telco Customer Churn dataset.

The dataset contains 7,043 customer records. The project includes data exploration, preprocessing, feature engineering, model training, evaluation, and hyperparameter tuning.


Three classification algorithms (Logistic Regression, Decision Tree, and Random Forest) were trained and evaluated.

The tuned Random Forest model achieved 80.34% accuracy and 83.74% ROC-AUC on the test dataset.



MLflow was used for experiment tracking, Joblib for model persistence, FastAPI for serving predictions through a REST API, and Docker for containerizing the application.


## Dataset Description

Dataset: IBM Telco Customer Churn

Source: Kaggle - IBM Telco Customer Churn

Dataset Details:
- Total records: 7,043 customers
- Original columns: 21
- Model input features: 19
- Target variable: Churn

The dataset contains customer demographic information, subscription details, service usage, and billing information.

The target variable, Churn, indicates whether a customer has discontinued their service (Yes) or remained with the company (No).

The objective is to predict customer churn using historical customer information and machine learning classification algorithms.


## Machine Learning Models and Evaluation

Three classification algorithms were trained and compared:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

The models were evaluated using classification metrics, cross-validation, and hyperparameter tuning.

### Tuned Random Forest Performance

| Evaluation Metric | Result |
|---|---|
| Accuracy | 80.34% |
| Precision | 66.44% |
| Recall | 52.41% |
| F1-Score | 58.59% |
| ROC-AUC | 83.74% |
| Cross-Validation F1-Score | 58.31% |

### Hyperparameter Tuning

GridSearchCV was used to tune the Random Forest model.

Best hyperparameters:
- n_estimators: 100
- max_depth: 10
- min_samples_split: 2

The tuned Random Forest pipeline was saved using Joblib for future predictions.

## Project Architecture and Workflow

The project follows an end-to-end machine learning and MLOps workflow.

1. Data Collection: Used the IBM Telco Customer Churn dataset containing 7,043 customer records.
2. Data Exploration: Analyzed customer information, feature distributions, and churn patterns.
3. Data Preprocessing: Handled data cleaning, categorical encoding, and numerical feature scaling.
4. Model Training: Trained Logistic Regression, Decision Tree, and Random Forest classifiers.
5. Model Evaluation: Evaluated models using accuracy, precision, recall, F1-score, ROC-AUC, and cross-validation.
6. Hyperparameter Tuning: Used GridSearchCV to optimize Random Forest parameters.
7. Experiment Tracking: Used MLflow to track machine learning experiments.
8. Model Persistence: Saved the tuned Random Forest pipeline using Joblib.
9. API Development: Built a FastAPI REST API with Pydantic input validation for customer churn predictions.
10. Containerization: Used Docker to package and run the prediction API with its dependencies.

### Prediction Workflow

Customer Input (19 Features)
    |
    v
FastAPI POST /predict
    |
    v
Pydantic Input Validation
    |
    v
Saved Machine Learning Pipeline
    |
    v
Preprocessing and Random Forest Prediction
    |
    v
Churn Prediction and Probability
    |
    v
JSON API Response


## Installation and Setup

### Prerequisites

- Python 3.13
- Git
- Docker Desktop (optional for containerized execution)

### Clone the Repository

Clone the GitHub repository and navigate into the project directory.

### Create a Virtual Environment

```powershell
python -m venv .venv
```

### Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Start the FastAPI Application

```powershell
uvicorn app:app --reload
```

### Open the API Documentation

Open the following URL in your browser:

http://127.0.0.1:8000/docs

The Swagger UI allows users to test the prediction API.


## Docker Deployment

The FastAPI prediction application is containerized using Docker.

### Build the Docker Image

Run the following command from the project directory:

```powershell
docker build -t customer-churn-api .
```

### Run the Docker Container

```powershell
docker run --rm -p 8000:8000 customer-churn-api
```

### Access the API

After the container starts, open:

http://localhost:8000/docs

The Swagger UI allows users to submit customer information and receive churn predictions.

### Stop the Container

Press Ctrl+C in the terminal running Docker.

### API Endpoint

POST /predict

The API accepts 19 customer input features and returns a JSON response containing:

- churn_prediction: Predicted churn category (Yes or No)
- churn_probability: Estimated probability of customer churn

Pydantic validates the input data before the saved Random Forest pipeline generates predictions.

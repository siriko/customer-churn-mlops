
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import joblib
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# ==================================================
# STEP 1: Load dataset
# ==================================================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(df.head())
print(df.shape)
print(df.columns)


# ==================================================
# STEP 2: Overall customer churn
# ==================================================

print(df["Churn"].value_counts())

churn_counts = df["Churn"].value_counts()
churned = churn_counts["Yes"]
total_customers = len(df)

churn_percentage = (churned / total_customers) * 100

print("Churn Percentage:", round(churn_percentage, 2))


# ==================================================
# STEP 3: Contract analysis
# ==================================================

contract_counts = df.groupby("Contract").size()
print(contract_counts)

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"]
)

contract_churn_rate = (
    contract_churn["Yes"] / contract_churn.sum(axis=1)
) * 100

print("Contract Churn Rates:")
print(contract_churn_rate.round(2))


# ==================================================
# STEP 4: Average tenure
# ==================================================

average_tenure = df.groupby("Churn")["tenure"].mean()

print("Average Tenure:")
print(average_tenure.round(2))


# ==================================================
# STEP 5: Customer tenure groups
# ==================================================

tenure_bins = [-1, 12, 24, 48, float("inf")]

tenure_labels = [
    "New",
    "Developing",
    "Established",
    "Long-term"
]

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=tenure_bins,
    labels=tenure_labels
)

print("Tenure Group Counts:")
print(df["TenureGroup"].value_counts())

tenure_churn = pd.crosstab(
    df["TenureGroup"],
    df["Churn"]
)

print("Tenure Churn Counts:")
print(tenure_churn)

tenure_churn_rate = (
    tenure_churn["Yes"] / tenure_churn.sum(axis=1)
) * 100

print("Tenure Churn Rates:")
print(tenure_churn_rate.round(2))


# ==================================================
# STEP 6: Monthly charges analysis
# ==================================================

monthly_charge_stats = df["MonthlyCharges"].describe()

print("Monthly Charges Statistics:")
print(monthly_charge_stats.round(2))


# ==================================================
# STEP 7: Convert TotalCharges to numeric
# ==================================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("TotalCharges Data Type:")
print(df["TotalCharges"].dtype)

print("Missing TotalCharges Before Cleaning:")
print(df["TotalCharges"].isna().sum())


# ==================================================
# STEP 8: Investigate missing values
# ==================================================

missing_customers = df[df["TotalCharges"].isna()]

print("Customers with Missing TotalCharges:")
print(
    missing_customers[
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges"]
    ]
)

print("Tenure Values of Missing Customers:")
print(missing_customers["tenure"].value_counts())


# ==================================================
# STEP 9: Handle missing values
# ==================================================

# Assumption:
# Customers with zero tenure have zero accumulated charges.

df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("Missing TotalCharges After Cleaning:")
print(df["TotalCharges"].isna().sum())

print("Total Customers After Cleaning:")
print(df.shape[0])


# ==================================================
# STEP 10: Check duplicates
# ==================================================

print("Total Duplicate Rows:")
print(df.duplicated().sum())

print("Duplicate Customer IDs:")
print(df["customerID"].duplicated().sum())


# ==================================================
# STEP 11: Inspect column data types
# ==================================================

print("Dataset Column Data Types:")
print(df.dtypes)


# ==================================================
# STEP 12: Separate features and target
# ==================================================

# X contains input features.
# y contains the actual churn outcome.

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

print("Input Features Shape:")
print(X.shape)

print("Target Shape:")
print(y.shape)

print("Input Feature Names:")
print(X.columns)


# ==================================================
# STEP 13: Identify numerical and categorical features
# ==================================================

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("Numerical Features:")
print(numerical_features)

print("Number of Numerical Features:")
print(len(numerical_features))

print("Categorical Features:")
print(categorical_features)

print("Number of Categorical Features:")
print(len(categorical_features))


# ==================================================
# STEP 14: Inspect unique Contract categories
# ==================================================

print("Unique Contract Categories:")
print(X["Contract"].unique())

print("Number of Contract Categories:")
print(X["Contract"].nunique())


# ==================================================
# STEP 15: Inspect all categorical feature values
# ==================================================

for column in categorical_features:
    print("\nFeature:", column)
    print("Unique Values:", X[column].unique())
    print("Number of Categories:", X[column].nunique())


# ==================================================
# STEP 16: Prepare features for machine learning
# ==================================================

# TenureGroup was created for exploratory analysis.
# Remove it because tenure already contains
# the information used to create TenureGroup.

X = X.drop(columns=["TenureGroup"])

print("Features After Removing TenureGroup:")
print(X.shape)


# ==================================================
# STEP 17: Split data into training and testing sets
# ==================================================

# 80% training and 20% testing.
# random_state makes the split reproducible.
# stratify preserves the churn distribution.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Features Shape:")
print(X_train.shape)

print("Testing Features Shape:")
print(X_test.shape)

print("Training Target Shape:")
print(y_train.shape)

print("Testing Target Shape:")
print(y_test.shape)

print("Training Churn Percentage:")
print(round((y_train == "Yes").mean() * 100, 2))

print("Testing Churn Percentage:")
print(round((y_test == "Yes").mean() * 100, 2))


# ==================================================
# STEP 19A: Identify categorical features for encoding
# ==================================================

categorical_columns = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("Categorical Columns for Encoding:")
print(categorical_columns)

print("Number of Categorical Columns:")
print(len(categorical_columns))


# ==================================================
# STEP 19B: Practice One-Hot Encoding on Contract
# ==================================================

contract_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

contract_encoded = contract_encoder.fit_transform(
    X_train[["Contract"]]
)

print("Contract Categories:")
print(contract_encoder.categories_)

print("Encoded Contract Feature Names:")
print(
    contract_encoder.get_feature_names_out(
        ["Contract"]
    )
)

print("First Five Encoded Customers:")
print(contract_encoded[:5])

print("Encoded Contract Shape:")
print(contract_encoded.shape)


# ==================================================
# STEP 19C: Encode all categorical features
# ==================================================

numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

print("Numeric Columns:")
print(numeric_columns)

# This transformer encodes categorical columns
# and preserves numerical columns unchanged.

encoding_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        ),
        (
            "numeric",
            "passthrough",
            numeric_columns
        )
    ],
    sparse_threshold=0
)

X_train_encoded = encoding_preprocessor.fit_transform(
    X_train
)

X_test_encoded = encoding_preprocessor.transform(
    X_test
)

print("Encoded Training Features Shape:")
print(X_train_encoded.shape)

print("Encoded Testing Features Shape:")
print(X_test_encoded.shape)

print("Encoded Feature Names:")
print(encoding_preprocessor.get_feature_names_out())

print("Number of Encoded Features:")
print(len(encoding_preprocessor.get_feature_names_out()))


# ==================================================
# STEP 20: Feature Scaling using StandardScaler
# ==================================================

# These numerical columns need scaling.
scaling_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

# SeniorCitizen is already represented by 0 and 1.
# Keep it unchanged.
binary_columns = [
    "SeniorCitizen"
]

# Combine three preprocessing operations:
# 1. One-Hot Encoding for categorical columns
# 2. StandardScaler for numerical columns
# 3. Passthrough for SeniorCitizen

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        ),
        (
            "scaled_numeric",
            StandardScaler(),
            scaling_columns
        ),
        (
            "binary",
            "passthrough",
            binary_columns
        )
    ],
    sparse_threshold=0
)

# Fit preprocessing only on training data.
X_train_processed = preprocessor.fit_transform(
    X_train
)

# Transform testing data using training rules.
X_test_processed = preprocessor.transform(
    X_test
)

print("Processed Training Shape:")
print(X_train_processed.shape)

print("Processed Testing Shape:")
print(X_test_processed.shape)

print("Processed Feature Names:")
print(preprocessor.get_feature_names_out())

print("Number of Processed Features:")
print(len(preprocessor.get_feature_names_out()))

# The last four columns are:
# tenure, MonthlyCharges, TotalCharges, SeniorCitizen.

print("First Five Scaled Numerical Rows:")
print(
    X_train_processed[
        :5,
        -4:-1
    ]
)

print("First Five SeniorCitizen Values:")
print(
    X_train_processed[
        :5,
        -1
    ]
)

# Check the training means of the scaled columns.
# They should be approximately zero.

print("Means of Scaled Training Columns:")
print(
    X_train_processed[
        :,
        -4:-1
    ].mean(axis=0)
)

# Check the population standard deviations.
# They should be approximately one.

print("Standard Deviations of Scaled Training Columns:")
print(
    X_train_processed[
        :,
        -4:-1
    ].std(axis=0)
)


# ==================================================
# STEP 21: Train Logistic Regression Model
# ==================================================

# Convert target labels into numerical values.
# No = 0 (customer stays)
# Yes = 1 (customer churns)

y_train_binary = y_train.map({
    "No": 0,
    "Yes": 1
})

y_test_binary = y_test.map({
    "No": 0,
    "Yes": 1
})

print("Training Target Distribution:")
print(y_train_binary.value_counts())

print("Testing Target Distribution:")
print(y_test_binary.value_counts())


# Create Logistic Regression model.

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# Train the model using processed training data.

logistic_model.fit(
    X_train_processed,
    y_train_binary
)

print("Logistic Regression Training Completed!")


# Predict customer churn on testing data.

y_pred = logistic_model.predict(
    X_test_processed
)

print("First Ten Actual Churn Values:")
print(y_test_binary.iloc[:10].to_numpy())

print("First Ten Predicted Churn Values:")
print(y_pred[:10])


# Predict churn probabilities.

y_prob = logistic_model.predict_proba(
    X_test_processed
)

print("First Five Churn Probabilities:")
print(y_prob[:5, 1])

# ==================================================
# STEP 22: Evaluate Logistic Regression Model
# ==================================================

# Measure the percentage of correct predictions.
accuracy = accuracy_score(y_test_binary, y_pred)

# Measure how many predicted churners actually churned.
precision = precision_score(y_test_binary, y_pred)

# Measure how many actual churners we detected.
recall = recall_score(y_test_binary, y_pred)

# Balance precision and recall.
f1 = f1_score(y_test_binary, y_pred)

# Select the predicted probability of churn.
churn_probabilities = y_prob[:, 1]

# Measure how well the model ranks churners
# above non-churners across different thresholds.
roc_auc = roc_auc_score(
    y_test_binary,
    churn_probabilities
)

# Count the four prediction outcomes.
cm = confusion_matrix(
    y_test_binary,
    y_pred
)

print("Logistic Regression Evaluation Results:")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("Confusion Matrix:")
print(cm)

# Extract the four confusion matrix values.
tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


# ==================================================
# STEP 23: Train Decision Tree Classifier
# ==================================================

# Create a Decision Tree model.
decision_tree_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

# Train the Decision Tree on training data.
decision_tree_model.fit(
    X_train_processed,
    y_train_binary
)

print("Decision Tree Training Completed!")


# Predict customer churn on testing data.
dt_y_pred = decision_tree_model.predict(
    X_test_processed
)

# Predict churn probabilities.
dt_y_prob = decision_tree_model.predict_proba(
    X_test_processed
)

print("First Ten Actual Churn Values:")
print(y_test_binary.iloc[:10].to_numpy())

print("First Ten Decision Tree Predictions:")
print(dt_y_pred[:10])

print("First Five Decision Tree Churn Probabilities:")
print(dt_y_prob[:5, 1])


# Evaluate the Decision Tree.
dt_accuracy = accuracy_score(
    y_test_binary,
    dt_y_pred
)

dt_precision = precision_score(
    y_test_binary,
    dt_y_pred
)

dt_recall = recall_score(
    y_test_binary,
    dt_y_pred
)

dt_f1 = f1_score(
    y_test_binary,
    dt_y_pred
)

dt_roc_auc = roc_auc_score(
    y_test_binary,
    dt_y_prob[:, 1]
)

dt_cm = confusion_matrix(
    y_test_binary,
    dt_y_pred
)

print("Decision Tree Evaluation Results:")

print("Accuracy:", round(dt_accuracy, 4))
print("Precision:", round(dt_precision, 4))
print("Recall:", round(dt_recall, 4))
print("F1-Score:", round(dt_f1, 4))
print("ROC-AUC:", round(dt_roc_auc, 4))

print("Decision Tree Confusion Matrix:")
print(dt_cm)



# ==================================================
# STEP 24: Train Random Forest Classifier
# ==================================================

# Create a Random Forest model.
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# Train the Random Forest using training data.
random_forest_model.fit(
    X_train_processed,
    y_train_binary
)

print("Random Forest Training Completed!")


# Predict customer churn on testing data.
rf_y_pred = random_forest_model.predict(
    X_test_processed
)

# Predict class probabilities.
rf_y_prob = random_forest_model.predict_proba(
    X_test_processed
)

print("First Ten Actual Churn Values:")
print(y_test_binary.iloc[:10].to_numpy())

print("First Ten Random Forest Predictions:")
print(rf_y_pred[:10])

print("First Five Random Forest Churn Probabilities:")
print(rf_y_prob[:5, 1])


# Evaluate Random Forest performance.
rf_accuracy = accuracy_score(
    y_test_binary,
    rf_y_pred
)

rf_precision = precision_score(
    y_test_binary,
    rf_y_pred
)

rf_recall = recall_score(
    y_test_binary,
    rf_y_pred
)

rf_f1 = f1_score(
    y_test_binary,
    rf_y_pred
)

rf_roc_auc = roc_auc_score(
    y_test_binary,
    rf_y_prob[:, 1]
)

rf_cm = confusion_matrix(
    y_test_binary,
    rf_y_pred
)

print("Random Forest Evaluation Results:")

print("Accuracy:", round(rf_accuracy, 4))
print("Precision:", round(rf_precision, 4))
print("Recall:", round(rf_recall, 4))
print("F1-Score:", round(rf_f1, 4))
print("ROC-AUC:", round(rf_roc_auc, 4))

print("Random Forest Confusion Matrix:")
print(rf_cm)


# ==================================================
# STEP 25: Compare Machine Learning Models
# ==================================================

# Create a table containing the evaluation
# results of all three machine learning models.

model_comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        accuracy,
        dt_accuracy,
        rf_accuracy
    ],
    "Precision": [
        precision,
        dt_precision,
        rf_precision
    ],
    "Recall": [
        recall,
        dt_recall,
        rf_recall
    ],
    "F1-Score": [
        f1,
        dt_f1,
        rf_f1
    ],
    "ROC-AUC": [
        roc_auc,
        dt_roc_auc,
        rf_roc_auc
    ]
})

print("\nModel Comparison Results:")
print(model_comparison.round(4))


# Find the model with the highest F1-Score.

best_f1_index = model_comparison["F1-Score"].idxmax()

best_f1_model = model_comparison.loc[
    best_f1_index,
    "Model"
]

print("\nBest Model Based on F1-Score:")
print(best_f1_model)


# Find the model with the highest Recall.

best_recall_index = model_comparison["Recall"].idxmax()

best_recall_model = model_comparison.loc[
    best_recall_index,
    "Model"
]

print("\nBest Model Based on Recall:")
print(best_recall_model)


# Find the model with the highest ROC-AUC.

best_auc_index = model_comparison["ROC-AUC"].idxmax()

best_auc_model = model_comparison.loc[
    best_auc_index,
    "Model"
]

print("\nBest Model Based on ROC-AUC:")
print(best_auc_model)


# Visualize model performance.

comparison_plot = model_comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
]

comparison_plot.plot(
    kind="bar",
    figsize=(12, 6),
    rot=0
)

plt.title("Machine Learning Model Performance Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Evaluation Score")
plt.ylim(0, 1)
plt.legend(title="Evaluation Metrics")
plt.tight_layout()

plt.show()


# ==================================================
# STEP 26: Hyperparameter Tuning with GridSearchCV
# ==================================================

# Create a pipeline that preprocesses data
# and trains the Random Forest model.
rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

# Define the hyperparameter combinations.
param_grid = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5]
}

# Create stratified 5-fold cross-validation.
cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Create the grid search.
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv_strategy,
    n_jobs=-1,
    verbose=1
)

# Search for the best hyperparameters.
grid_search.fit(
    X_train,
    y_train_binary
)

print("Hyperparameter Tuning Completed!")

print("Best Parameters:")
print(grid_search.best_params_)

print("Best Cross-Validation F1-Score:")
print(round(grid_search.best_score_, 4))

# Store the best trained pipeline.
best_rf_pipeline = grid_search.best_estimator_


# ==================================================
# STEP 27: Evaluate Tuned Random Forest Model
# ==================================================

# Use the best pipeline selected by GridSearchCV.
final_model = best_rf_pipeline

print("\nFinal Model Selected:")
print(final_model.named_steps["model"])


# Predict customer churn on testing data.
final_y_pred = final_model.predict(
    X_test
)

# Predict customer churn probabilities.
final_y_prob = final_model.predict_proba(
    X_test
)


# Calculate evaluation metrics.
final_accuracy = accuracy_score(
    y_test_binary,
    final_y_pred
)

final_precision = precision_score(
    y_test_binary,
    final_y_pred
)

final_recall = recall_score(
    y_test_binary,
    final_y_pred
)

final_f1 = f1_score(
    y_test_binary,
    final_y_pred
)

final_roc_auc = roc_auc_score(
    y_test_binary,
    final_y_prob[:, 1]
)


# Create confusion matrix.
final_cm = confusion_matrix(
    y_test_binary,
    final_y_pred
)


# Display results.
print("\nTuned Random Forest Evaluation Results:")

print("Accuracy:", round(final_accuracy, 4))
print("Precision:", round(final_precision, 4))
print("Recall:", round(final_recall, 4))
print("F1-Score:", round(final_f1, 4))
print("ROC-AUC:", round(final_roc_auc, 4))

print("\nFinal Model Confusion Matrix:")
print(final_cm)


# Compare original and tuned Random Forest.
rf_tuning_comparison = pd.DataFrame({
    "Model": [
        "Original Random Forest",
        "Tuned Random Forest"
    ],
    "Accuracy": [
        rf_accuracy,
        final_accuracy
    ],
    "Precision": [
        rf_precision,
        final_precision
    ],
    "Recall": [
        rf_recall,
        final_recall
    ],
    "F1-Score": [
        rf_f1,
        final_f1
    ],
    "ROC-AUC": [
        rf_roc_auc,
        final_roc_auc
    ]
})

print("\nRandom Forest Tuning Comparison:")
print(rf_tuning_comparison.round(4))


# ==================================================
# STEP 28: Feature Importance and Interpretation
# ==================================================

# Access the trained Random Forest model
# inside the final pipeline.
trained_rf = final_model.named_steps["model"]

# Access the fitted preprocessing component.
fitted_preprocessor = final_model.named_steps[
    "preprocessing"
]

# Get all feature names after preprocessing.
feature_names = fitted_preprocessor.get_feature_names_out()

# Get importance scores from the Random Forest.
importance_scores = trained_rf.feature_importances_


# Create a DataFrame with feature names
# and their corresponding importance scores.
feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_scores
})


# Sort features from highest to lowest importance.
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)


# Display the top 15 most important features.
top_15_features = feature_importance_df.head(15)

print("\nTop 15 Most Important Features:")
print(top_15_features.to_string(index=False))


# Verify the total importance score.
print("\nTotal Feature Importance:")
print(round(importance_scores.sum(), 4))


# Plot the top 15 feature importance scores.
plt.figure(figsize=(12, 7))

plt.barh(
    top_15_features["Feature"],
    top_15_features["Importance"]
)

plt.xlabel("Feature Importance Score")
plt.ylabel("Customer Features")
plt.title("Top 15 Features Influencing Churn Predictions")

# Put the highest-importance feature at the top.
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()


# ==================================================
# STEP 29: MLflow Experiment Tracking
# ==================================================

# Use a local folder to store MLflow tracking data.
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Create or select an experiment.
mlflow.set_experiment(
    "Customer_Churn_Prediction"
)


# Track Logistic Regression.
with mlflow.start_run(run_name="Logistic_Regression"):

    mlflow.log_param("model_type", "Logistic Regression")

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("roc_auc", roc_auc)

    print("Logistic Regression Logged to MLflow!")


# Track Decision Tree.
with mlflow.start_run(run_name="Decision_Tree"):

    mlflow.log_param("model_type", "Decision Tree")
    mlflow.log_param("max_depth", 5)

    mlflow.log_metric("accuracy", dt_accuracy)
    mlflow.log_metric("precision", dt_precision)
    mlflow.log_metric("recall", dt_recall)
    mlflow.log_metric("f1_score", dt_f1)
    mlflow.log_metric("roc_auc", dt_roc_auc)

    print("Decision Tree Logged to MLflow!")


# Track Random Forest.
with mlflow.start_run(run_name="Random_Forest"):

    mlflow.log_param("model_type", "Random Forest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)

    mlflow.log_metric("accuracy", rf_accuracy)
    mlflow.log_metric("precision", rf_precision)
    mlflow.log_metric("recall", rf_recall)
    mlflow.log_metric("f1_score", rf_f1)
    mlflow.log_metric("roc_auc", rf_roc_auc)

    print("Random Forest Logged to MLflow!")


# Track tuned Random Forest.
with mlflow.start_run(run_name="Tuned_Random_Forest"):

    mlflow.log_param(
        "model_type",
        "Tuned Random Forest"
    )

    mlflow.log_params(
        grid_search.best_params_
    )

    mlflow.log_metric("accuracy", final_accuracy)
    mlflow.log_metric("precision", final_precision)
    mlflow.log_metric("recall", final_recall)
    mlflow.log_metric("f1_score", final_f1)
    mlflow.log_metric("roc_auc", final_roc_auc)

    mlflow.log_metric(
        "cross_validation_f1",
        grid_search.best_score_
    )

    # Save the trained pipeline as an MLflow model.
    mlflow.sklearn.log_model(
        sk_model=final_model,
        name="customer_churn_model",
        input_example=X_train.head(3),
        serialization_format="cloudpickle"
    )

    print("Tuned Random Forest Logged to MLflow!")


print("\nMLflow Experiment Tracking Completed!")


# ==================================================
# STEP 30: Save and Load the Trained Model
# ==================================================

# Create a folder to store trained models.
model_directory = Path("models")

model_directory.mkdir(
    parents=True,
    exist_ok=True
)


# Define the path for our model file.
model_path = (
    model_directory / "customer_churn_pipeline.joblib"
)


# Save the complete trained pipeline.
joblib.dump(
    final_model,
    model_path
)

print("\nModel Saved Successfully!")
print("Model File Location:", model_path)


# ==================================================
# STEP 30A: Load the Saved Model
# ==================================================

# Load the trained pipeline from the file.
loaded_model = joblib.load(model_path)

print("\nModel Loaded Successfully!")


# ==================================================
# STEP 30B: Verify the Loaded Model
# ==================================================

# Select five customers from the testing dataset.
sample_customers = X_test.head(5)


# Make predictions using the original model.
original_predictions = final_model.predict(
    sample_customers
)


# Make predictions using the loaded model.
loaded_predictions = loaded_model.predict(
    sample_customers
)


print("\nOriginal Model Predictions:")
print(original_predictions)

print("\nLoaded Model Predictions:")
print(loaded_predictions)


# Check whether both prediction arrays match.
predictions_match = np.array_equal(
    original_predictions,
    loaded_predictions
)

print("\nDo Predictions Match?")
print(predictions_match)


# ==================================================
# STEP 30C: Verify Churn Probabilities
# ==================================================

# Get churn probabilities from the original model.
original_probabilities = final_model.predict_proba(
    sample_customers
)


# Get churn probabilities from the loaded model.
loaded_probabilities = loaded_model.predict_proba(
    sample_customers
)


# Check whether probabilities are approximately equal.
probabilities_match = np.allclose(
    original_probabilities,
    loaded_probabilities
)

print("\nDo Probabilities Match?")
print(probabilities_match)


# Confirm both verification checks passed.
assert predictions_match, (
    "Loaded model predictions do not match!"
)

assert probabilities_match, (
    "Loaded model probabilities do not match!"
)


print("\nModel Save/Load Verification Passed!")



# ==================================================
# STEP 18: Monthly charges histogram
# ==================================================

# Keep the chart at the end because plt.show()
# may pause execution until the window is closed.

plt.hist(df["MonthlyCharges"], bins=20)

plt.xlabel("Monthly Charges ($)")
plt.ylabel("Number of Customers")
plt.title("Distribution of Monthly Charges")

plt.show()

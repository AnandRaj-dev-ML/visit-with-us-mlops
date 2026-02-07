
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score
from datasets import load_dataset
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

# -----------------------------
# MLflow configuration
# -----------------------------
#mlflow.set_experiment("Wellness_Tourism_Experiment")

# -----------------------------
# Hugging Face configuration
# -----------------------------
repo_id = "Rajanan/visit-with-us-mlops"
repo_type = "model"

api = HfApi()

# -----------------------------
# Load train & test data from HF
# -----------------------------
dataset = load_dataset(
    "csv",
    data_files={
        "X_train": "https://huggingface.co/datasets/Rajanan/visit-with-us-mlops/resolve/main/Xtrain.csv",
        "X_test": "https://huggingface.co/datasets/Rajanan/visit-with-us-mlops/resolve/main/Xtest.csv",
        "y_train": "https://huggingface.co/datasets/Rajanan/visit-with-us-mlops/resolve/main/ytrain.csv",
        "y_test": "https://huggingface.co/datasets/Rajanan/visit-with-us-mlops/resolve/main/ytest.csv",
    }
)

X_train = dataset["X_train"].to_pandas()
X_test = dataset["X_test"].to_pandas()
y_train = dataset["y_train"].to_pandas().values.ravel()
y_test = dataset["y_test"].to_pandas().values.ravel()

print("Train and test data loaded from Hugging Face")

# -----------------------------
# Model training with MLflow
# -----------------------------
with mlflow.start_run():

    # Define model & hyperparameters
    rf = RandomForestClassifier(random_state=42)

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 10],
        "min_samples_split": [2, 5]
    }

    # Hyperparameter tuning
    grid = GridSearchCV(
        rf,
        param_grid,
        cv=3,
        scoring="roc_auc",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    # -----------------------------
    # Log parameters
    # -----------------------------
    mlflow.log_params(grid.best_params_)

    # -----------------------------
    # Model evaluation
    # -----------------------------
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("roc_auc", roc_auc)

    print("Best Parameters:", grid.best_params_)
    print("Test Accuracy:", accuracy)
    print("Test ROC-AUC:", roc_auc)

    # -----------------------------
    # Log model to MLflow
    # -----------------------------
    mlflow.sklearn.log_model(best_model, artifact_path="random_forest_model")

# -----------------------------
# Save best model locally
# -----------------------------
model_path = "best_prediction_model.joblib"
joblib.dump(best_model, model_path)

# -----------------------------
# Upload model to Hugging Face Model Hub
# -----------------------------
try:
    api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(f"Model repo '{repo_id}' already exists.")
except RepositoryNotFoundError:
    create_repo(repo_id=repo_id, repo_type=repo_type, private=False)
    print(f"Model repo '{repo_id}' created.")

api.upload_file(
    path_or_fileobj=model_path,
    path_in_repo=model_path,
    repo_id=repo_id,
    repo_type=repo_type,
)

print("Best model uploaded to Hugging Face Model Hub")

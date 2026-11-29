"""
Step 3 - Model training with experiment tracking (MLflow).

* loads the train/test splits produced by the data-prep job
* defines an XGBoost model + hyper-parameter grid and tunes it with GridSearchCV
* logs every tuned parameter combination and the final metrics to MLflow
* evaluates the best model on train and test data
* saves the best model to tourism_project/deployment/ so the workflow can commit it
"""
import argparse
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = (Path(__file__).resolve().parents[1] / "deployment"
              / "best_tourism_model_v1.joblib")
RANDOM_STATE = 42
CLASSIFICATION_THRESHOLD = 0.5

NUMERIC = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
           "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
           "Passport", "PitchSatisfactionScore", "OwnCar",
           "NumberOfChildrenVisiting", "MonthlyIncome"]
CATEGORICAL = ["TypeofContact", "Occupation", "Gender", "ProductPitched",
               "MaritalStatus", "Designation"]


def evaluate(model, X, y, prefix):
    """Return accuracy / precision / recall / F1 / ROC-AUC as a dict."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= CLASSIFICATION_THRESHOLD).astype(int)
    return {
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_precision": precision_score(y, pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, pred),
        f"{prefix}_f1": f1_score(y, pred),
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
    }


def main(data_dir: str) -> None:
    d = Path(data_dir)
    Xtrain = pd.read_csv(d / "Xtrain.csv")
    Xtest = pd.read_csv(d / "Xtest.csv")
    ytrain = pd.read_csv(d / "ytrain.csv").squeeze("columns")
    ytest = pd.read_csv(d / "ytest.csv").squeeze("columns")
    print(f"Loaded splits: train={Xtrain.shape}, test={Xtest.shape}")

    # --- Pre-processing: impute + scale numbers, impute + one-hot encode text ----
    preprocessor = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    )

    # The data is imbalanced (~19% buyers), so up-weight the positive class.
    class_weight = (ytrain == 0).sum() / (ytrain == 1).sum()
    xgb_model = xgb.XGBClassifier(
        scale_pos_weight=class_weight, random_state=RANDOM_STATE,
        eval_metric="logloss", n_jobs=-1,
    )
    pipeline = make_pipeline(preprocessor, xgb_model)

    # --- Hyper-parameter grid ------------------------------------------------------
    param_grid = {
        "xgbclassifier__n_estimators": [100, 200, 300],
        "xgbclassifier__max_depth": [3, 5, 7],
        "xgbclassifier__learning_rate": [0.05, 0.1, 0.2],
        "xgbclassifier__subsample": [0.8, 1.0],
        "xgbclassifier__colsample_bytree": [0.8],
        "xgbclassifier__reg_lambda": [1, 5],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1",
                        n_jobs=-1, refit=True)

    # --- Experiment tracking -------------------------------------------------------
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("tourism-wellness-package")

    with mlflow.start_run(run_name="xgboost-gridsearch"):
        n_combos = len(ParameterGrid(param_grid))
        print(f"Tuning {n_combos} parameter combinations x 5-fold CV "
              f"= {n_combos * 5} model fits ...")
        grid.fit(Xtrain, ytrain)

        # Log EVERY tuned combination as a nested run (params + CV score)
        res = grid.cv_results_
        for i, params in enumerate(res["params"]):
            with mlflow.start_run(run_name=f"trial-{i:03d}", nested=True):
                mlflow.log_params({k.split("__")[1]: v for k, v in params.items()})
                mlflow.log_metric("cv_mean_f1", res["mean_test_score"][i])
                mlflow.log_metric("cv_std_f1", res["std_test_score"][i])

        best = grid.best_estimator_
        best_params = {k.split("__")[1]: v for k, v in grid.best_params_.items()}
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_param("classification_threshold", CLASSIFICATION_THRESHOLD)
        mlflow.log_metric("best_cv_f1", grid.best_score_)

        all_metrics = {**evaluate(best, Xtrain, ytrain, "train"),
                       **evaluate(best, Xtest, ytest, "test")}
        mlflow.log_metrics(all_metrics)

        # --- Report ----------------------------------------------------------------
        print("\nBest parameters:", best_params)
        print(f"Best cross-validated F1: {grid.best_score_:.4f}")
        for name, X, y in (("TRAIN", Xtrain, ytrain), ("TEST", Xtest, ytest)):
            pred = (best.predict_proba(X)[:, 1] >= CLASSIFICATION_THRESHOLD).astype(int)
            print(f"\nClassification report - {name}")
            print(classification_report(y, pred, target_names=["No purchase", "Purchase"]))
        print("Test metrics:", {k: round(v, 4) for k, v in all_metrics.items()
                                if k.startswith("test")})

        # --- Save the best model so the workflow can commit it ----------------------
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))
        print(f"\nBest model saved to: {MODEL_PATH.relative_to(MODEL_PATH.parents[2])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="Folder holding the split CSV files")
    main(parser.parse_args().data_dir)

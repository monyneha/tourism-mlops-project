# Wellness Tourism Package - Purchase Prediction (MLOps Pipeline)

"Visit with Us" wants to know **which customers are likely to buy the new Wellness
Tourism Package before contacting them**. This repository contains an automated
MLOps pipeline (GitHub Actions) that prepares the data, tunes and tracks an XGBoost
model, commits the best model back to the repo, and a Streamlit app that serves it.

**Live app:** _add your `https://<your-app>.streamlit.app` link here_

## Repository structure

```
.
├── .github/workflows/pipeline.yml      # CI/CD pipeline (GitHub Actions)
├── README.md
└── tourism_project/
    ├── requirements.txt                # dependencies for the ML pipeline
    ├── data/
    │   └── tourism.csv                 # raw dataset
    ├── model_building/
    │   ├── data_register.py            # validate columns + print dataset summary
    │   ├── prep.py                     # clean data, train/test split
    │   └── train.py                    # tune XGBoost, track with MLflow, save model
    └── deployment/
        ├── app.py                      # Streamlit app
        ├── requirements.txt            # dependencies for the Streamlit app
        └── best_tourism_model_v1.joblib  # committed automatically by the pipeline
```

## Pipeline (`.github/workflows/pipeline.yml`)

Runs on every push to `main` (or manually via **Actions → Run workflow**):

1. **register-dataset** - validates the dataset and prints a summary
2. **data-prep** - cleans the data, creates train/test splits, hands them on as a workflow artifact
3. **model-training** - tunes XGBoost with GridSearchCV, logs every trial to MLflow, commits the best model to `main`
4. **verify-app** - smoke-tests the Streamlit app against the freshly committed model

Streamlit Community Cloud watches `main`, so the app redeploys automatically after each model update.

## Run locally

```bash
pip install -r tourism_project/requirements.txt
python tourism_project/model_building/data_register.py
python tourism_project/model_building/prep.py
python tourism_project/model_building/train.py

pip install -r tourism_project/deployment/requirements.txt
streamlit run tourism_project/deployment/app.py
```

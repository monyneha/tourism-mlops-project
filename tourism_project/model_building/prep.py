"""
Step 2 - Data preparation.

* loads the dataset from the repository data folder
* cleans it and removes unnecessary columns
* splits it into train / test sets and saves them locally as CSV files

The four CSV files (Xtrain, Xtest, ytrain, ytest) are written to --out-dir
(default: current directory). The GitHub Actions workflow uploads them as an
artifact so the next job (model training) can download them.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"
TARGET = "ProdTaken"
# 'Unnamed: 0' is a leftover row-index column; 'CustomerID' is only an identifier.
# Neither carries predictive signal, so both are removed.
DROP_COLUMNS = ["Unnamed: 0", "CustomerID"]
RANDOM_STATE = 42
TEST_SIZE = 0.20


def main(out_dir: str) -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset from repo: {DATA_PATH.name}  shape={df.shape}")

    # --- Cleaning -------------------------------------------------------------
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    print(f"Dropped unnecessary columns: {DROP_COLUMNS}")

    # Strip stray whitespace in text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # Fix the inconsistent category label ("Fe Male" -> "Female")
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate rows")

    # Missing values are NOT filled here. They are imputed inside the model
    # pipeline (train.py) so the imputation statistics are learned from the
    # training data only, which avoids data leakage.
    print(f"Missing values remaining: {int(df.isna().sum().sum())}")

    # --- Split ---------------------------------------------------------------
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Xtrain.to_csv(out / "Xtrain.csv", index=False)
    Xtest.to_csv(out / "Xtest.csv", index=False)
    ytrain.to_csv(out / "ytrain.csv", index=False)
    ytest.to_csv(out / "ytest.csv", index=False)

    print("\nSaved train/test splits:")
    print(f"  Xtrain {Xtrain.shape} | Xtest {Xtest.shape}")
    print(f"  Purchase rate  train={ytrain.mean():.1%}  test={ytest.mean():.1%}")
    print(f"  Features ({X.shape[1]}): {list(X.columns)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=".", help="Where to save the split CSV files")
    main(parser.parse_args().out_dir)

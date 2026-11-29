"""
Step 1 - Data registration.

The dataset lives inside the GitHub repository (tourism_project/data/tourism.csv),
so "registering" it means: read it from the repo, validate that the expected
columns are present, and print a short summary. The script exits with a non-zero
status if validation fails, which stops the GitHub Actions pipeline early.
"""
import sys
from pathlib import Path

import pandas as pd

# Resolve the CSV relative to this file so the script works from any directory.
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"ERROR: dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # --- Validation: every expected column must exist -----------------------
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: dataset validation failed. Missing columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]

    # --- Summary -------------------------------------------------------------
    print("=" * 60)
    print("DATASET REGISTRATION SUMMARY")
    print("=" * 60)
    print("Source file     : tourism_project/data/tourism.csv")
    print(f"Rows x Columns  : {df.shape[0]} x {df.shape[1]}")
    print(f"Validation      : PASSED - all {len(EXPECTED_COLUMNS)} expected columns present")
    if extra:
        print(f"Extra columns   : {extra}  (removed later in data preparation)")
    print(f"Duplicate rows  : {df.duplicated().sum()}")
    print(f"Missing values  : {int(df.isna().sum().sum())}")
    print("\nTarget distribution (ProdTaken):")
    print(df["ProdTaken"].value_counts().rename({0: "0 (No)", 1: "1 (Yes)"}).to_string())
    print(f"Purchase rate   : {df['ProdTaken'].mean():.1%}")
    print("\nColumn types:")
    print(df.dtypes.to_string())
    print("\nDataset registered successfully.")


if __name__ == "__main__":
    main()

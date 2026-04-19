"""
preprocessing.py
----------------
Cleans the raw dataset and encodes features for model training.
Saves processed data to data/processed_data.csv
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

def preprocess(input_path='data/employee_data.csv',
               output_path='data/processed_data.csv'):

    df = pd.read_csv(input_path)
    print(f"Raw data shape: {df.shape}")

    # ── 1. Check for missing values ────────────────────────────────────────────
    missing = df.isnull().sum()
    print(f"\nMissing values:\n{missing[missing > 0] if missing.sum() > 0 else 'None'}")

    # ── 2. Check for duplicates ────────────────────────────────────────────────
    dups = df.duplicated().sum()
    print(f"\nDuplicate rows: {dups}")
    df = df.drop_duplicates()

    # ── 3. Encode categorical columns ─────────────────────────────────────────
    cat_cols = ['gender', 'department', 'education', 'job_level']
    le = LabelEncoder()
    for col in cat_cols:
        df[col + '_encoded'] = le.fit_transform(df[col])

    # ── 4. Drop original categorical + ID (not needed for model) ──────────────
    df_processed = df.drop(['employee_id', 'gender', 'department',
                             'education', 'job_level'], axis=1)

    # ── 5. Data types check ────────────────────────────────────────────────────
    print(f"\nData types after encoding:\n{df_processed.dtypes}")

    # ── 6. Basic stats ─────────────────────────────────────────────────────────
    print(f"\nDescriptive statistics:\n{df_processed.describe().round(2)}")

    os.makedirs('data', exist_ok=True)
    df_processed.to_csv(output_path, index=False)
    print(f"\n✅  Processed data saved  →  {output_path}  shape: {df_processed.shape}")
    return df_processed


if __name__ == '__main__':
    preprocess()

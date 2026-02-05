"""
clean up the raw data

main issues:
- TotalCharges stored as string (weird)
- missing values in TotalCharges  
- need to encode target
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DATA = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
PROCESSED_DATA.mkdir(exist_ok=True)


def clean_data():
    """main cleaning stuff"""
    print("loading raw data...")
    df = pd.read_csv(RAW_DATA / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    print(f"starting with {len(df)} rows")
    
    # fix TotalCharges - its a string but should be numeric
    # empty strings for new customers apparently
    print("\nfixing TotalCharges...")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # fill missing - for new customers just use MonthlyCharges * tenure
    missing = df['TotalCharges'].isnull()
    if missing.sum() > 0:
        print(f"found {missing.sum()} missing values")
        df.loc[missing, 'TotalCharges'] = (
            df.loc[missing, 'MonthlyCharges'] * df.loc[missing, 'tenure']
        )
        print("filled them in")
    
    # any other missing data?
    print("\nchecking for other missing values...")
    missing_counts = df.isnull().sum()
    if missing_counts.sum() == 0:
        print("all good, no missing values")
    else:
        print("missing values:")
        print(missing_counts[missing_counts > 0])
    
    # encode target
    print("\nencoding target...")
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    print(f"churn rate: {df['Churn'].mean():.1%}")
    
    # save it
    output_file = PROCESSED_DATA / "cleaned_data.csv"
    df.to_csv(output_file, index=False)
    print(f"\nsaved to {output_file}")
    print(f"final shape: {df.shape}")
    
    return df


if __name__ == "__main__":
    clean_data()

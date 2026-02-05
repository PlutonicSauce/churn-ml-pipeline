"""
feature engineering

based on what i saw in the data:
- tenure is important - split into segments
- service count matters 
- contract type is huge
- payment method matters

TODO: could try some more interaction features
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import joblib

PROJECT_ROOT = Path(__file__).parent.parent.parent
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"


def create_features(df):
    """add features based on what matters"""
    
    # TENURE STUFF
    # new customers (<6 mo) churn way more
    df['is_new_customer'] = (df['tenure'] <= 6).astype(int)
    
    # split into buckets
    df['tenure_segment'] = pd.cut(
        df['tenure'],
        bins=[-1, 12, 36, 100],
        labels=['new', 'established', 'loyal']
    )
    
    df['tenure_years'] = df['tenure'] / 12
    
    # SERVICE STUFF
    # count add-ons they have
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['num_services'] = (df[service_cols] == 'Yes').sum(axis=1)
    df['has_add_ons'] = (df['num_services'] > 0).astype(int)
    
    df['has_fiber'] = (df['InternetService'] == 'Fiber optic').astype(int)
    
    # MONEY STUFF
    df['avg_monthly'] = df['TotalCharges'] / (df['tenure'] + 1)  # avoid div by 0
    
    # top 25% spenders
    df['high_spender'] = (df['MonthlyCharges'] > df['MonthlyCharges'].quantile(0.75)).astype(int)
    
    # electronic check users churn more
    df['electronic_check'] = (df['PaymentMethod'] == 'Electronic check').astype(int)
    
    # CONTRACT STUFF
    # this is the big one
    df['month_to_month'] = (df['Contract'] == 'Month-to-month').astype(int)
    df['long_contract'] = (df['Contract'].isin(['One year', 'Two year'])).astype(int)
    
    # INTERACTIONS
    # risky combos
    df['new_and_mtm'] = df['is_new_customer'] * df['month_to_month']
    df['expensive_mtm'] = df['high_spender'] * df['month_to_month']
    
    return df


def encode_categoricals(df, fit=True):
    """encode categorical stuff"""
    
    categorical_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod', 'tenure_segment'
    ]
    
    encoders = {}
    
    for col in categorical_cols:
        if col not in df.columns:
            continue
            
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    
    # save for later
    if fit:
        joblib.dump(encoders, PROCESSED_DATA / "encoders.pkl")
        print(f"saved encoders for {len(encoders)} columns")
    
    return df


def main():
    """run feature engineering"""
    print("loading cleaned data...")
    df = pd.read_csv(PROCESSED_DATA / "cleaned_data.csv")
    print(f"starting with {df.shape}")
    
    print("\ncreating features...")
    df = create_features(df)
    
    print("encoding categoricals...")
    df = encode_categoricals(df, fit=True)
    
    # save
    output_file = PROCESSED_DATA / "features.csv"
    df.to_csv(output_file, index=False)
    
    feature_cols = [col for col in df.columns if col not in ['customerID', 'Churn']]
    print(f"\ncreated {len(feature_cols)} features total")
    print(f"saved to {output_file}")
    
    return df


if __name__ == "__main__":
    main()

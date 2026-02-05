"""
downloads the telco churn dataset from kaggle
make sure you have kaggle.json in ~/.kaggle/ first
"""

import os
from pathlib import Path
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DATA = PROJECT_ROOT / "data" / "raw"
RAW_DATA.mkdir(parents=True, exist_ok=True)


def download_data():
    """grab the dataset from kaggle"""
    print("downloading from kaggle...")
    
    api = KaggleApi()
    api.authenticate()
    
    dataset = "blastchar/telco-customer-churn"
    
    print(f"getting {dataset}...")
    api.dataset_download_files(dataset, path=RAW_DATA, unzip=True)
    
    # make sure it worked
    csv_file = RAW_DATA / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if csv_file.exists():
        print(f"saved to {csv_file}")
        
        # quick look
        df = pd.read_csv(csv_file)
        print(f"\ngot {len(df)} rows, {len(df.columns)} columns")
        print(f"churn rate: {(df['Churn']=='Yes').mean():.1%}")
        return csv_file
    else:
        print("uh oh, file not found")
        return None


if __name__ == "__main__":
    download_data()

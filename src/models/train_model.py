"""
train churn models

trying a few different ones:
- random forest (baseline)
- lightgbm (usually good)
- xgboost (for comparison)

using mlflow so i dont lose track of experiments
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
import mlflow.xgboost
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# suppress warnings
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_data():
    """Load the feature-engineered data"""
    print("Loading data...")
    df = pd.read_csv(DATA_DIR / "features.csv")
    
    X = df.drop(['customerID', 'Churn'], axis=1, errors='ignore')
    y = df['Churn']
    
    print(f"Data shape: {X.shape}")
    print(f"Churn rate: {y.mean():.1%}")
    
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def evaluate(model, X_train, X_test, y_train, y_test):
    """Calculate metrics"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_pred_proba)
    }
    
    return metrics


def train_random_forest(X_train, y_train):
    """baseline"""
    print("\ntraining random forest...")
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    return model


def train_lightgbm(X_train, y_train, X_test, y_test):
    """lightgbm usually wins"""
    print("\ntraining lightgbm...")
    
    model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    
    return model


def train_xgboost(X_train, y_train, X_test, y_test):
    """xgb for comparison"""
    print("\ntraining xgboost...")
    
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    return model


def plot_feature_importance(model, feature_names, top_n=15):
    """Show which features matter most"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        return None
    
    # get top features
    indices = np.argsort(importances)[-top_n:]
    
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Features')
    plt.tight_layout()
    
    return plt.gcf()


def run_experiment(model_name, model, X_train, X_test, y_train, y_test, feature_names):
    """Train and log to MLflow"""
    
    with mlflow.start_run(run_name=model_name):
        
        # calculate metrics
        metrics = evaluate(model, X_train, X_test, y_train, y_test)
        
        print(f"\n{model_name} Results:")
        print(f"  Accuracy:  {metrics['accuracy']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  F1:        {metrics['f1']:.3f}")
        print(f"  AUC-ROC:   {metrics['auc_roc']:.3f}")
        
        # log to mlflow
        for metric_name, value in metrics.items():
            mlflow.log_metric(metric_name, value)
        
        # save feature importance plot
        fig = plot_feature_importance(model, feature_names)
        if fig:
            mlflow.log_figure(fig, "feature_importance.png")
            plt.close(fig)
        
        # log the model
        if model_name == "LightGBM":
            mlflow.lightgbm.log_model(model, "model")
        elif model_name == "XGBoost":
            mlflow.xgboost.log_model(model, "model")
        else:
            mlflow.sklearn.log_model(model, "model")
        
        return metrics


def main():
    """train models"""
    print("="*50)
    print("training churn models")
    print("="*50)
    
    mlflow.set_experiment("churn-prediction")
    
    # load
    X_train, X_test, y_train, y_test = load_data()
    feature_names = X_train.columns.tolist()
    
    print(f"\ntrain: {len(X_train)} samples")
    print(f"test:  {len(X_test)} samples")
    
    results = {}
    
    # try different models
    rf_model = train_random_forest(X_train, y_train)
    results['RandomForest'] = run_experiment(
        'RandomForest', rf_model, X_train, X_test, y_train, y_test, feature_names
    )
    
    lgb_model = train_lightgbm(X_train, y_train, X_test, y_test)
    results['LightGBM'] = run_experiment(
        'LightGBM', lgb_model, X_train, X_test, y_train, y_test, feature_names
    )
    
    xgb_model = train_xgboost(X_train, y_train, X_test, y_test)
    results['XGBoost'] = run_experiment(
        'XGBoost', xgb_model, X_train, X_test, y_train, y_test, feature_names
    )
    
    # pick best
    best_model_name = max(results, key=lambda x: results[x]['auc_roc'])
    best_model = {'RandomForest': rf_model, 'LightGBM': lgb_model, 'XGBoost': xgb_model}[best_model_name]
    
    print("\n" + "="*50)
    print(f"best: {best_model_name}")
    print(f"auc: {results[best_model_name]['auc_roc']:.3f}")
    print("="*50)
    
    # save
    model_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"\nsaved to {model_path}")
    
    print("\nto view experiments: mlflow ui")
    print("then go to http://localhost:5000")


if __name__ == "__main__":
    main()

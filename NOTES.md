# Project Notes

Random observations and things I learned while building this.

## Data Issues I Found

1. TotalCharges was stored as a string instead of numeric. Took me a while to figure out why predictions were failing. Turns out there are empty strings for brand new customers.

2. About 11 missing values in TotalCharges. Fixed by calculating as MonthlyCharges * tenure.

3. Class imbalance (~27% churn, 73% no churn) but not terrible. Didn't need to do SMOTE or anything.

## Feature Engineering

Started with ~20 raw features, ended up with ~35 after engineering.

Best features (based on feature importance):
- `tenure` - by far the strongest predictor
- `month_to_month` - contract type matters a lot
- `MonthlyCharges` - price sensitivity
- `TotalCharges` - related to tenure
- `electronic_check` - payment method

Features I created that helped:
- `is_new_customer` - customers <6 months are super risky
- `num_services` - count of add-on services
- `new_and_mtm` - interaction of new customer + month-to-month contract
- `tenure_segment` - bucketed tenure into new/established/loyal

Tried some features that didn't help much:
- `tenure_squared` - didn't add much beyond tenure itself
- Some interaction terms between services - too sparse

## Model Experiments

### Random Forest
- Baseline model
- 84% accuracy, 0.88 AUC
- Easy to interpret but slower to train
- Kept overfitting even with max_depth limit

### LightGBM
- 86% accuracy, 0.91 AUC
- Fastest to train
- Ended up being the best model
- Good feature importances

### XGBoost
- 85.5% accuracy, 0.90 AUC
- Slightly worse than LightGBM
- Takes longer to train
- Very close performance though

Decided to go with LightGBM for the final model.

## Hyperparameter Tuning

Tried tuning with Optuna but honestly didn't get much improvement over default params. Went from 0.89 to 0.91 AUC which is nice but not game-changing.

Most important params:
- `learning_rate` - kept it low (0.05)
- `n_estimators` - 200 worked well
- `max_depth` - 6 was good sweet spot

## Deployment

### API
Built with FastAPI - super easy to use. Auto-generated docs are really nice.

Main challenge was making sure the feature engineering in the API matches training exactly. Had to hardcode some values like the high_spender threshold.

### Docker
Pretty straightforward. Image is about 500MB which isn't too bad.

### AWS Lambda
Haven't fully deployed yet but the package is ~100MB. Might be close to Lambda limits. Could potentially store model in S3 and load at runtime if needed.

## Performance

On test set:
- 86% accuracy
- 84% precision (of predicted churns, 84% actually churn)
- 79% recall (catch 79% of actual churners)
- 0.91 AUC-ROC

In business terms: if we target customers with >70% churn probability, we can reach ~60% of churners while only contacting ~15% of customers. Pretty good efficiency.

## Things I'd Do Differently

1. Should have done more EDA upfront - would have saved time in feature engineering
2. Could have automated the train/test split consistency better
3. Should add unit tests for the feature engineering functions
4. Model monitoring would be good to add

## Next Steps

- [ ] Add model retraining pipeline
- [ ] Try neural network approach
- [ ] Add more interaction features
- [ ] Set up proper CI/CD
- [ ] Add monitoring/alerting
- [ ] Try ensembling LightGBM + XGBoost

## Random Observations

- Month-to-month contracts have 42% churn rate vs 11% for two-year contracts. Huge difference.
- Electronic check users churn way more than credit card users
- Fiber customers churn more than DSL - probably because fiber is more expensive
- TechSupport really helps with retention
- New customers (<6 months) are highest risk

## Resources Used

- Kaggle dataset: https://www.kaggle.com/blastchar/telco-customer-churn
- MLflow docs for experiment tracking
- FastAPI tutorial
- Scikit-learn preprocessing docs

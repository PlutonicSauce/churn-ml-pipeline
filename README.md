# churn prediction project

ml pipeline for predicting customer churn. built this to learn the full stack - data cleaning, feature eng, training models, deploying an api, the whole thing.

## what it does

predicts if a telecom customer is gonna cancel their service. uses stuff like contract type, payment method, services they have, how long they've been a customer, etc.

got it working pretty well - 86% accuracy, catches most of the people who actually churn.

## tech stack

- pandas - data cleaning and wrangling
- lightgbm/xgboost - tried both, lightgbm won
- mlflow - tracked all my experiments so i didnt lose track
- fastapi - built an api for it
- docker - containerized everything

## results

accuracy: 86%
recall: 79% (catches most churners)
precision: 84%
inference: ~50ms

not bad for a first ml project tbh

## running it

### quick start

```bash
# setup env
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# get kaggle api key (instructions in HOW_TO_RUN.md)

# run the pipeline
python src/data/get_data.py
python src/data/clean_data.py
python src/features/engineer_features.py
python src/models/train_model.py

# start api
uvicorn src.api.main:app --reload
```

go to http://localhost:8000/docs

### mlflow ui

```bash
mlflow ui
```

http://localhost:5000

## what i learned

feature engineering matters way more than model selection. spending time on good features (tenure segments, service counts, contract risk) had bigger impact than tuning hyperparameters.

mlflow is clutch for keeping experiments organized. before i used it i kept losing track of what i tried.

deploying is harder than training. getting the api to match the exact same preprocessing steps was annoying.

month-to-month contracts are by far the biggest churn signal. like 4x higher churn rate than long term contracts.

## notes

dataset is from kaggle (telco customer churn). ~7000 rows, 20ish features.

main predictors i found:
- contract type (month-to-month is risky)
- tenure (new customers leave more)
- payment method (electronic check = sus)
- number of services (more services = stickier)

check NOTES.md for more details on what i tried and what worked/didnt work.


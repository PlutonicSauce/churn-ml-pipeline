# setup guide

how to get this running

## install dependencies

```bash
python -m venv venv
source venv/bin/activate  # windows: venv\Scripts\activate
pip install -r requirements.txt
```

## kaggle api

go to kaggle.com/settings, make api token, save kaggle.json to ~/.kaggle/

mac/linux:
```bash
mkdir ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

windows:
```bash
mkdir %USERPROFILE%\.kaggle
move %USERPROFILE%\Downloads\kaggle.json %USERPROFILE%\.kaggle\
```

## run pipeline

```bash
python src/data/get_data.py
python src/data/clean_data.py
python src/features/engineer_features.py
python src/models/train_model.py  # takes like 10 min
```

## start api

```bash
uvicorn src.api.main:app --reload
```

go to http://localhost:8000/docs

## mlflow

```bash
mlflow ui
```

http://localhost:5000

## if stuff breaks

**module not found** - venv probably not activated

**kaggle creds error** - kaggle.json needs to be in ~/.kaggle/ not project folder

**model not found** - train it first

**training slow** - yeah it takes a while, thats normal

## docker (optional)

```bash
docker build -t churn-api -f deployment/Dockerfile .
docker run -p 8000:8000 churn-api
```

---

dataset has like 7000 customers. main signals for churn: contract type, tenure, payment method, services used.

gets ~86% accuracy. catches most churners without too many false positives.

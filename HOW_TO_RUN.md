# how to run this

just follow these steps and you should be good

## 1. unzip and setup

unzip the project somewhere, then:

```bash
cd churn-prediction-project

python -m venv venv
source venv/bin/activate  # windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 2. kaggle api setup

need to get data from kaggle, so:

- make account on kaggle.com
- go to settings -> API -> create token
- moves the kaggle.json file to:
  - mac/linux: `~/.kaggle/kaggle.json`
  - windows: `%USERPROFILE%\.kaggle\kaggle.json`

if on mac/linux also do: `chmod 600 ~/.kaggle/kaggle.json`

## 3. run everything

just run these in order:

```bash
python src/data/get_data.py
python src/data/clean_data.py
python src/features/engineer_features.py
python src/models/train_model.py
```

the training part takes like 10-15 min, go grab coffee or something

## 4. start the api

```bash
uvicorn src.api.main:app --reload
```

go to http://localhost:8000/docs and you can test it there

## 5. check out mlflow (optional)

open another terminal:

```bash
mlflow ui
```

go to http://localhost:5000 to see all the experiments

---

## testing it out

once api is running:
1. http://localhost:8000/docs
2. click the POST /predict thing
3. hit "try it out"
4. click execute (theres already example data filled in)
5. boom, prediction

---

## if stuff breaks

**"kaggle module not found"** - your venv probably isn't activated, do the activate command again

**"kaggle credentials error"** - kaggle.json needs to be in ~/.kaggle/ not in the project folder

**"model not found"** - you gotta train it first (step 3)

**training taking forever** - yeah it does, just wait it out. you can open mlflow ui in another window to watch progress

---

## what you end up with

```
data/
  raw/               <- downloaded csv
  processed/         <- cleaned data, features, encoders
models/
  best_model.pkl     <- the trained model
mlruns/              <- all the experiment runs
```

check NOTES.md if you wanna know more about what i did

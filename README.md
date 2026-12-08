# Fairness Through Unawareness? Income Prediction App

Live app: <LINK TO STREAMLIT APP>

MSc Machine Learning group project. The app predicts whether a person earns more than 50K a year
(UCI Adult data, 1994) with our final XGBoost pipeline from Week 3. You can switch between:

- **Aware model**: uses all features, including sex and race.
- **Unaware model**: the same pipeline with sex and race removed.

For each prediction the app shows the probability of >50K, a SHAP waterfall plot that explains it,
and the true positive rate (TPR) for >50K for men and women on the test set. Removing sex and race
lowers the TPR gap only from 10.4 to 8.7 percentage points, so about 84% of the gap stays, because
features like marital-status and relationship carry the same information.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app |
| `features.py` | Feature engineering and pipeline code from the Week 3 notebook |
| `train_and_save.py` | Trains both models, saves them and the numbers for the app |
| `model_aware.joblib`, `model_unaware.joblib` | The trained pipelines |
| `metrics.json` | Test TPR for men and women and test ROC-AUC for each model |
| `options.json` | Category values and ranges for the input form |

## Run locally

Python 3.13:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To train the models again, put `adult.data` and `adult.test` from
https://archive.ics.uci.edu/dataset/2 into a `data/` folder and run `python train_and_save.py`.

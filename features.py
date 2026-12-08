# Feature engineering and pipeline code, copied from the Week 3 notebook.
# It is in its own module so that joblib can load the saved models in app.py.
import numpy as np
import pandas as pd
import sklearn
from packaging.version import Version
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Keep column names through every Pipeline step (same as in the notebook)
sklearn.set_config(transform_output="pandas")

REGION = {
    "United-States": "United-States", "Outlying-US(Guam-USVI-etc)": "United-States",
    **dict.fromkeys(["Mexico", "Puerto-Rico", "Cuba", "Honduras", "Jamaica", "Dominican-Republic",
                     "Ecuador", "Haiti", "Columbia", "Guatemala", "Nicaragua", "El-Salvador",
                     "Trinadad&Tobago", "Peru"], "Latin-America-Caribbean"),
    **dict.fromkeys(["Canada", "England", "Germany", "Greece", "Italy", "Poland", "Portugal",
                     "Ireland", "France", "Hungary", "Scotland", "Yugoslavia",
                     "Holand-Netherlands"], "Europe-Canada"),
    **dict.fromkeys(["Cambodia", "India", "Japan", "China", "Iran", "Philippines", "Vietnam", "Laos",
                     "Taiwan", "Thailand", "Hong", "South"], "Asia"),
}
SENSITIVE = ["sex", "race"]


class AdultFeatureEngineer(BaseEstimator, TransformerMixin):
    """Dataset-specific feature engineering for UCI Adult (first step of the Pipeline)."""

    def __init__(self, drop_education=False, drop_fnlwgt=False, log_capital=False,
                 group_country=False, age_squared=False, drop_sensitive=False):
        self.drop_education = drop_education
        self.drop_fnlwgt = drop_fnlwgt
        self.log_capital = log_capital
        self.group_country = group_country
        self.age_squared = age_squared
        self.drop_sensitive = drop_sensitive

    def fit(self, X, y=None):
        self.age_mean_ = float(X["age"].mean())          # learned on the training fold only
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return self._engineer(X)

    def _engineer(self, X):
        X = X.copy()
        if self.drop_education:
            X = X.drop(columns="education")
        if self.drop_fnlwgt:
            X = X.drop(columns="fnlwgt")
        if self.log_capital:
            for col in ["capital-gain", "capital-loss"]:
                X[f"has_{col.replace('-', '_')}"] = (X[col] > 0).astype(int)
                X[col] = np.log1p(X[col])
        if self.group_country:
            X["native-country"] = X["native-country"].map(REGION).where(X["native-country"].notna())
        if self.age_squared:
            X["age_centered_sq"] = (X["age"] - self.age_mean_) ** 2
        if self.drop_sensitive:
            X = X.drop(columns=SENSITIVE)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self._engineer(pd.DataFrame(columns=self.feature_names_in_)
                                         .astype({"age": float, "capital-gain": float,
                                                  "capital-loss": float})).columns, dtype=object)


def make_preprocessor(min_frequency=None):
    """ColumnTransformer: numeric -> median imputer + scaler; categorical -> mode imputer + one-hot."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(drop="if_binary", min_frequency=min_frequency,
                                                      handle_unknown="infrequent_if_exist" if min_frequency else "ignore",
                                                      sparse_output=False))])
    return ColumnTransformer([("num", numeric, make_column_selector(dtype_include=np.number)),
                              ("cat", categorical, make_column_selector(dtype_exclude=np.number))],
                             verbose_feature_names_out=False)


def l1_logreg(C):
    if Version(sklearn.__version__) >= Version("1.8"):
        return LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, class_weight="balanced", max_iter=3000)
    return LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=3000)


# Settings chosen in Week 2
FE_FINAL = {"drop_education": True, "drop_fnlwgt": True, "log_capital": True,
            "group_country": True, "age_squared": True}
MF_FINAL = 0.01
L1_C = 0.05


def build_pipeline(model, drop_sensitive=False):
    """Week 2 preprocessing + any estimator as the last step."""
    return Pipeline([
        ("features", AdultFeatureEngineer(**FE_FINAL, drop_sensitive=drop_sensitive)),
        ("preprocess", make_preprocessor(MF_FINAL)),
        ("select", SelectFromModel(l1_logreg(L1_C), threshold=1e-6)),
        ("model", model),
    ])

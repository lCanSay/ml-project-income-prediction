# Streamlit app: income prediction with and without sex and race, explained with SHAP.
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import streamlit as st

import features  # noqa: F401  (joblib needs AdultFeatureEngineer from this module)

# Keep column names in pipeline outputs. Set here because the setting is per thread
# and Streamlit runs every rerun in a new thread.
sklearn.set_config(transform_output="pandas")


@st.cache_resource
def load_models():
    # Loaded only once per server, not on every click
    return {"aware": joblib.load("model_aware.joblib"),
            "unaware": joblib.load("model_unaware.joblib")}


models = load_models()
with open("metrics.json") as f:
    metrics = json.load(f)
with open("options.json") as f:
    options = json.load(f)
cats, ranges = options["categories"], options["ranges"]

st.title("Fairness Through Unawareness?")
st.write(
    "This app predicts whether a person earns more than 50K a year, using an XGBoost model trained on "
    "the UCI Adult census data (1994). Our research question: if we remove sex and race from the model, "
    "does the difference in how often men and women with >50K are correctly found get smaller? "
    f"Our answer: not much, about {metrics['gap_kept']:.0%} of the gap stays, because features like "
    "marital-status and relationship carry the same information."
)

# Input form with a sensible default person
with st.sidebar.form("person"):
    st.header("Person")
    age = st.slider("Age", *ranges["age"], value=40)
    workclass = st.selectbox("Workclass", cats["workclass"], index=cats["workclass"].index("Private"))
    edu_names = list(options["education_num"])  # ordered from lowest to highest
    education = st.selectbox("Education", edu_names, index=edu_names.index("Bachelors"))
    marital = st.selectbox("Marital status", cats["marital-status"],
                           index=cats["marital-status"].index("Married-civ-spouse"))
    occupation = st.selectbox("Occupation", cats["occupation"], index=cats["occupation"].index("Prof-specialty"))
    relationship = st.selectbox("Relationship", cats["relationship"], index=cats["relationship"].index("Husband"))
    race = st.selectbox("Race", cats["race"], index=cats["race"].index("White"))
    sex = st.selectbox("Sex", cats["sex"], index=cats["sex"].index("Male"))
    gain = st.number_input("Capital gain ($)", *ranges["capital-gain"], value=0)
    loss = st.number_input("Capital loss ($)", *ranges["capital-loss"], value=0)
    hours = st.slider("Hours per week", *ranges["hours-per-week"], value=40)
    country = st.selectbox("Native country", cats["native-country"],
                           index=cats["native-country"].index("United-States"))
    choice = st.radio("Model", ["Aware model (uses sex and race)", "Unaware model (sex and race removed)"])
    submitted = st.form_submit_button("Predict")

if not submitted:
    st.info("Fill in the form on the left and press Predict.")
    st.stop()

# One row with the same 14 columns as the training data
person = pd.DataFrame([{
    "age": age, "workclass": workclass, "fnlwgt": options["fnlwgt_median"],  # fnlwgt is dropped by the pipeline
    "education": education, "education-num": options["education_num"][education],
    "marital-status": marital, "occupation": occupation, "relationship": relationship,
    "race": race, "sex": sex, "capital-gain": gain, "capital-loss": loss,
    "hours-per-week": hours, "native-country": country,
}])

key = "aware" if choice.startswith("Aware") else "unaware"
pipe = models[key]
proba = pipe.predict_proba(person)[0, 1]

st.subheader("Prediction")
c1, c2 = st.columns(2)
c1.metric("Predicted income", ">50K" if proba >= 0.5 else "<=50K")
c2.metric("Probability of >50K", f"{proba:.1%}")

# SHAP for this person: explain the XGBoost step on the preprocessed row
prep = pipe[:-1]
Xt = prep.transform(person)
sv = shap.TreeExplainer(pipe.named_steps["model"])(Xt)[0]

# Show original units: undo StandardScaler, then expm1 for capital gain/loss
scaler = prep.named_steps["preprocess"].named_transformers_["num"].named_steps["scaler"]
shown = Xt.copy().astype(float)
for col, mu, sd in zip(scaler.get_feature_names_out(), scaler.mean_, scaler.scale_):
    if col in shown:
        shown[col] = shown[col] * sd + mu
for col in ["capital-gain", "capital-loss"]:
    if col in shown:
        shown[col] = np.expm1(shown[col])
sv.data = shown.round(1).to_numpy()[0]

st.subheader("Why the model decided this")
shap.plots.waterfall(sv, max_display=10, show=False)
st.pyplot(plt.gcf())
plt.close("all")

# Plain-English summary of the strongest push up and down
contrib = pd.Series(sv.values, index=sv.feature_names).sort_values()
up, down = contrib[contrib > 0].tail(2)[::-1], contrib[contrib < 0].head(2)
text = []
if len(up):
    text.append("Pushed the prediction towards >50K the most: "
                + ", ".join(f"{f} ({v:+.2f})" for f, v in up.items()) + ".")
if len(down):
    text.append("Pushed it towards <=50K the most: "
                + ", ".join(f"{f} ({v:+.2f})" for f, v in down.items()) + ".")
st.write(" ".join(text) + " Values are in log-odds of >50K.")

# Fairness numbers of the chosen model on the test set
st.subheader("Fairness of this model (test set)")
m = metrics[key]
c1, c2, c3 = st.columns(3)
c1.metric("TPR men", f"{m['tpr_men']:.1%}")
c2.metric("TPR women", f"{m['tpr_women']:.1%}")
c3.metric("Gap", f"{m['gap_pp']:.1f} pp")
st.caption("TPR (true positive rate) is the share of people who really earn >50K that the model "
           "correctly predicts as >50K. The gap is TPR men minus TPR women, in percentage points.")

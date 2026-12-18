"""
Shared preprocessing for the Loan Approval classification project
(dataset: Loan Approval Classification Data, 45,000 applications).

Both the training notebook and the Streamlit app import from here, so exactly
the same cleaning + feature engineering is applied at training and prediction time.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "loan_status"          # 1 = approved, 0 = rejected

RAW_NUMERIC = ["person_age", "person_income", "person_emp_exp", "loan_amnt", "loan_int_rate",
               "loan_percent_income", "cb_person_cred_hist_length", "credit_score"]
RAW_CATEGORICAL = ["person_gender", "person_education", "person_home_ownership",
                   "loan_intent", "previous_loan_defaults_on_file"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL

EDUCATION_ORDER = ["High School", "Associate", "Bachelor", "Master", "Doctorate"]
CATEGORY_LEVELS = {
    "person_gender": ["female", "male"],
    "person_education": EDUCATION_ORDER,
    "person_home_ownership": ["RENT", "MORTGAGE", "OWN", "OTHER"],
    "loan_intent": ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
    "previous_loan_defaults_on_file": ["No", "Yes"],
}

# columns produced by FeatureEngineer
NUM_FEATURES = ["person_age", "log_income", "person_emp_exp", "log_loan_amnt", "loan_int_rate",
                "loan_percent_income", "cb_person_cred_hist_length", "credit_score",
                "interest_burden", "credit_hist_to_age", "prev_default"]
ORD_FEATURES = ["person_education"]
NOM_FEATURES = ["person_gender", "person_home_ownership", "loan_intent"]


def load_raw(path):
    """Read the CSV; returns (X, y, df). y is None when the file has no label column."""
    df = pd.read_csv(path)
    y = df[TARGET].astype(int) if TARGET in df else None
    return df[RAW_FEATURES].copy(), y, df


def clean_impossible(df):
    """Rows with physically impossible values (age > 100, experience > age - 14) are data errors."""
    bad = (df["person_age"] > 100) | (df["person_emp_exp"] > df["person_age"] - 14)
    return df.loc[~bad].copy(), int(bad.sum())


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Type-coerces, clips impossible values (so the app never feeds garbage to a model)
    and adds domain features. Stateless, so it cannot leak information."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=RAW_FEATURES).copy()
        for c in RAW_NUMERIC:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for c in RAW_CATEGORICAL:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
            X[c] = X[c].map(lambda v: v.strip() if isinstance(v, str) else v)
        X["person_gender"] = X["person_gender"].map(lambda v: v.lower() if isinstance(v, str) else v)
        X["person_home_ownership"] = X["person_home_ownership"].map(lambda v: v.upper() if isinstance(v, str) else v)
        X["loan_intent"] = X["loan_intent"].map(lambda v: v.upper() if isinstance(v, str) else v)

        age = X["person_age"].clip(18, 100)
        exp = np.minimum(X["person_emp_exp"].clip(lower=0), age - 14)
        income = X["person_income"].clip(lower=1)
        out = pd.DataFrame(index=X.index)
        out["person_age"] = age
        out["log_income"] = np.log1p(income)
        out["person_emp_exp"] = exp
        out["log_loan_amnt"] = np.log1p(X["loan_amnt"])
        out["loan_int_rate"] = X["loan_int_rate"]
        out["loan_percent_income"] = X["loan_percent_income"]
        out["cb_person_cred_hist_length"] = X["cb_person_cred_hist_length"]
        out["credit_score"] = X["credit_score"]
        # yearly interest as a share of income
        out["interest_burden"] = X["loan_amnt"] * X["loan_int_rate"] / 100 / income
        out["credit_hist_to_age"] = X["cb_person_cred_hist_length"] / age
        out["prev_default"] = (X["previous_loan_defaults_on_file"] == "Yes").astype(float).where(
            X["previous_loan_defaults_on_file"].notna())
        for c in ORD_FEATURES + NOM_FEATURES:
            out[c] = X[c]
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(NUM_FEATURES + ORD_FEATURES + NOM_FEATURES)


def build_preprocessor():
    """FeatureEngineer -> impute -> scale numeric / ordinal-encode education / one-hot nominal."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    ordinal = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("ord", OrdinalEncoder(categories=[EDUCATION_ORDER], handle_unknown="use_encoded_value",
                                               unknown_value=-1)),
                        ("scale", StandardScaler())])
    nominal = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False))])
    ct = ColumnTransformer([("num", numeric, NUM_FEATURES), ("ord", ordinal, ORD_FEATURES),
                            ("cat", nominal, NOM_FEATURES)])
    return Pipeline([("features", FeatureEngineer()), ("encode", ct)])


def make_pipeline(model):
    """Full pipeline: raw dataframe in -> prediction out."""
    return Pipeline([("prep", build_preprocessor()), ("model", model)])

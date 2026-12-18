"""
Loan Approval Prediction — Streamlit app
Run:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA

from loan_pipeline import (CATEGORY_LEVELS, RAW_CATEGORICAL, RAW_FEATURES, RAW_NUMERIC, TARGET,  # noqa: F401
                           build_preprocessor, clean_impossible, load_raw)

ROOT = Path(__file__).parent
BLUE, RED, GREEN = "#2e86ab", "#d1495b", "#3b8b5a"
STATUS = {1: "Approved", 0: "Rejected"}
CMAP = {"Approved": BLUE, "Rejected": RED}

st.set_page_config(page_title="Loan Approval Predictor", layout="wide")


@st.cache_data
def load_data():
    _, _, df = load_raw(ROOT / "data" / "loan_data.csv")
    df, _ = clean_impossible(df)
    return df


@st.cache_resource
def load_models():
    return joblib.load(ROOT / "models" / "all_models.joblib")


@st.cache_data
def load_results():
    r = ROOT / "results"
    return (pd.read_csv(r / "val_results.csv"), pd.read_csv(r / "test_results.csv"),
            pd.read_csv(r / "feature_importance.csv"), json.load(open(r / "test_curves.json")),
            json.load(open(r / "meta.json")))


df = load_data()
models = load_models()
val_df, test_df, imp_df, curves, meta = load_results()
BEST, THR = meta["best_model"], float(meta["threshold"])

st.sidebar.title("Loan Approval Predictor")
page = st.sidebar.radio("Go to", ["Overview", "Exploratory Data Analysis", "Model Comparison",
                                  "Predict an Applicant", "Batch Prediction"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Selected model: **{BEST}**  \nDecision threshold: **{THR:.2f}**")
st.sidebar.caption(f"Dataset: Loan Approval Classification Data, {len(df):,} applications")

# ----------------------------------------------------------------------------- overview
if page == "Overview":
    st.title("Loan Approval Prediction")
    st.write("Predicts whether a loan application will be **approved** or **rejected** from the applicant's "
             "personal, financial and credit-bureau profile. Models covered: k-NN, SVM (linear / polynomial / RBF "
             "kernels), Neural Network (MLP), PCA + SVM, Logistic Regression, Naive Bayes, Decision Tree, Random "
             "Forest, Gradient Boosting, XGBoost and LightGBM, plus soft-voting and stacking ensembles.")
    bt = test_df.set_index("model").loc[BEST]
    tt = meta["test_at_tuned_threshold"]
    c = st.columns(5)
    c[0].metric("Applications", f"{len(df):,}")
    c[1].metric("Approval rate", f"{df[TARGET].mean():.1%}")
    c[2].metric("Models compared", f"{len(models)}")
    c[3].metric("Test ROC-AUC (best)", f"{bt.roc_auc:.4f}")
    c[4].metric("Test F1, approved class", f"{tt['f1']:.3f}", help=f"at threshold {THR:.2f}; accuracy {tt['accuracy']:.1%}")
    st.subheader("Workflow")
    st.markdown(f"""
1. **Data quality**: no missing values or duplicates; {meta['n_removed']} impossible rows removed (age > 100, experience > age − 14).
2. **EDA**: distributions and skew, approval rates per category (χ² test + Cramér's V), correlations, PCA / K-Means / GMM structure.
3. **Preprocessing** (scikit-learn pipeline, fit on training data only): log transforms, engineered features (interest burden, credit-history-to-age), ordinal encoding of education, one-hot encoding, scaling.
4. **Split**: stratified 60 / 20 / 20, giving {meta['n_train']:,} training, {meta['n_val']:,} validation and {meta['n_test']:,} test rows. GridSearchCV (3-fold, ROC-AUC) is run on the training set.
5. **Mixture of models**: soft voting and stacking over the best model of each family.
6. **Selection**: {meta['selection_rule']}. The decision threshold is tuned on validation, and the test set is used once.
""")
    st.subheader("Data sample")
    st.dataframe(df.head(20), width="stretch")

# ----------------------------------------------------------------------------- EDA
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    status = df[TARGET].map(STATUS)
    t1, t2, t3, t4, t5 = st.tabs(["Target", "Numeric features", "Categorical features", "Correlations", "PCA projection"])
    with t1:
        vc = status.value_counts()
        st.plotly_chart(px.pie(values=vc.values, names=vc.index, hole=.45, color=vc.index, color_discrete_map=CMAP,
                               title="Target distribution"), width="stretch")
        st.info("Only about 22% of applications are approved, so accuracy is misleading (always predicting "
                "'reject' scores 78%). Models are compared on ROC-AUC, PR-AUC and F1 of the approved class.")
    with t2:
        col = st.selectbox("Feature", RAW_NUMERIC, index=RAW_NUMERIC.index("loan_percent_income"))
        logt = st.checkbox("Apply log(1+x)", value=col in ["person_income", "loan_amnt"])
        s = np.log1p(df[col]) if logt else df[col]
        tmp = pd.DataFrame({col: s, "Status": status})
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(tmp, x=col, color="Status", barmode="overlay", nbins=60, opacity=.65,
                                    histnorm="probability density", color_discrete_map=CMAP,
                                    title=f"Distribution by status (skew = {s.skew():.2f})"), width="stretch")
        b.plotly_chart(px.box(tmp.sample(8000, random_state=0), x="Status", y=col, color="Status",
                              color_discrete_map=CMAP, title="Box plot (8,000 sample)"), width="stretch")
    with t3:
        col = st.selectbox("Feature", RAW_CATEGORICAL, index=RAW_CATEGORICAL.index("previous_loan_defaults_on_file"))
        t = pd.crosstab(df[col], df[TARGET])
        rate = pd.DataFrame({col: t.index.astype(str), "approval_rate": (t[1] / t.sum(axis=1)).values,
                             "n": t.sum(axis=1).values}).sort_values("approval_rate")
        fig = px.bar(rate, x=col, y="approval_rate", text=rate.approval_rate.map("{:.0%}".format), hover_data=["n"],
                     color_discrete_sequence=[BLUE], range_y=[0, max(.6, rate.approval_rate.max() + .1)],
                     title=f"Approval rate by {col}")
        fig.add_hline(y=df[TARGET].mean(), line_dash="dash", annotation_text="overall")
        st.plotly_chart(fig, width="stretch")
        chi2, p, *_ = chi2_contingency(t)
        v = np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))
        st.write(f"χ² = **{chi2:,.1f}**, p = **{p:.2g}**, Cramér's V = **{v:.3f}** "
                 f"({'negligible' if v < .05 else 'weak' if v < .15 else 'moderate' if v < .3 else 'strong'} effect). "
                 "With 45k rows almost every p-value is tiny, so judge the effect by V.")
    with t4:
        tmp = df[RAW_NUMERIC + [TARGET]].copy()
        tmp["prev_default"] = (df.previous_loan_defaults_on_file == "Yes").astype(int)
        st.plotly_chart(px.imshow(tmp.corr(method="spearman").round(2), text_auto=True, color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1, title="Spearman correlation", height=650), width="stretch")
        s = df[df.previous_loan_defaults_on_file == "No"].sample(5000, random_state=0)
        st.plotly_chart(px.scatter(s, x="loan_percent_income", y="loan_int_rate", color=s[TARGET].map(STATUS),
                                   opacity=.5, color_discrete_map=CMAP, labels={"color": "Status"},
                                   title="Applicants without a previous default (5,000 sample)"), width="stretch")
    with t5:
        s = df.sample(6000, random_state=0)
        Z = build_preprocessor().fit_transform(s[RAW_FEATURES])
        n = st.slider("Components in the scree plot", 2, Z.shape[1], 12)
        p = PCA(n).fit(Z)
        a, b = st.columns(2)
        ev = pd.DataFrame({"PC": [f"PC{i+1}" for i in range(n)], "ev": p.explained_variance_ratio_})
        fig = go.Figure([go.Bar(x=ev.PC, y=ev.ev, name="per component", marker_color=BLUE),
                         go.Scatter(x=ev.PC, y=ev.ev.cumsum(), name="cumulative", marker_color=RED)])
        fig.update_layout(title="Explained variance ratio")
        a.plotly_chart(fig, width="stretch")
        Z2 = p.transform(Z)[:, :2]
        b.plotly_chart(px.scatter(x=Z2[:, 0], y=Z2[:, 1], color=s[TARGET].map(STATUS).values, opacity=.45,
                                  color_discrete_map=CMAP, labels={"x": "PC1", "y": "PC2", "color": "Status"},
                                  title="6,000 applicants on PC1–PC2"), width="stretch")

# ----------------------------------------------------------------------------- comparison
elif page == "Model Comparison":
    st.title("Model Comparison")
    sel = meta["best_params"].get(BEST, {}).get("members")
    st.write(f"Selection rule: **{meta['selection_rule']}**. Selected: **{BEST}**"
             + (f" ({' + '.join(sel)})" if sel else "") + ".  \n"
             f"Diverse soft-voting / stacking ensembles use the best model of each family: "
             f"{', '.join(meta['ensemble_members'])}.")
    metric = st.selectbox("Metric", ["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "balanced_acc"])
    lo = max(0.0, min(val_df[metric].min(), test_df[metric].min()) - 0.03)
    a, b = st.columns(2)
    for col, data, title in [(a, val_df, "Validation"), (b, test_df, "Held-out test")]:
        d = data.sort_values(metric)
        kw = {}
        if metric == "roc_auc" and "auc_lo" in d:
            kw = dict(error_x=d.auc_hi - d.roc_auc, error_x_minus=d.roc_auc - d.auc_lo)
        fig = px.bar(d, x=metric, y="model", orientation="h", range_x=[lo, 1],
                     color=np.where(d.model == BEST, "Selected", "Other"),
                     color_discrete_map={"Selected": GREEN, "Other": BLUE},
                     title=f"{title} {metric}" + (" (95% bootstrap CI)" if kw else "")
                     + ("" if metric in ["roc_auc", "pr_auc"] else " at threshold 0.5"),
                     **kw)
        fig.update_layout(showlegend=False, height=540)
        col.plotly_chart(fig, width="stretch")

    cols = ["model", "roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "balanced_acc"]
    t1, t2 = st.tabs(["Validation table", "Test table"])
    v = val_df[cols + ["auc_lo", "auc_hi", "tied_with_leader"]].sort_values("roc_auc", ascending=False)
    t1.dataframe(v.style.format(precision=4).background_gradient(cmap="Blues", subset=cols[1:]),
                 width="stretch", hide_index=True)
    t1.caption("tied_with_leader = the paired bootstrap cannot show this model is worse than the leader (p > 0.05).")
    t2.dataframe(test_df[cols].sort_values("roc_auc", ascending=False).style.format(precision=4)
                 .background_gradient(cmap="Greens", subset=cols[1:]), width="stretch", hide_index=True)

    st.subheader("ROC curves and confusion matrix (test set)")
    a, b = st.columns([3, 2])
    default = [m for m in [BEST, "Gradient Boosting", "XGBoost", "Stacking Ensemble", "SVM (RBF)", "Neural Network (MLP)", "k-NN", "Logistic Regression",
                           "Gaussian Naive Bayes"] if m in curves["roc"]]
    chosen = a.multiselect("Models", list(curves["roc"]), default=list(dict.fromkeys(default)))
    auc = test_df.set_index("model")["roc_auc"]
    fig = go.Figure()
    for m in chosen:
        fig.add_trace(go.Scatter(x=curves["roc"][m]["fpr"], y=curves["roc"][m]["tpr"], mode="lines",
                                 name=f"{m} ({auc[m]:.4f})", line=dict(width=4 if m == BEST else 2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), showlegend=False))
    fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", height=480)
    a.plotly_chart(fig, width="stretch")
    opts = list(curves["confusion"])
    m = b.selectbox("Confusion matrix for", opts, index=opts.index(BEST + " @ tuned threshold")
                    if BEST + " @ tuned threshold" in opts else opts.index(BEST))
    cm = np.array(curves["confusion"][m])
    b.plotly_chart(px.imshow(cm, text_auto=",d", color_continuous_scale="Blues",
                             x=["Pred Rejected", "Pred Approved"], y=["True Rejected", "True Approved"]), width="stretch")
    tn, fp, fn, tp = cm.ravel()
    b.caption(f"Approvals found: {tp:,}/{tp + fn:,} ({tp / (tp + fn):.1%}) · "
              f"precision of approvals: {tp / max(tp + fp, 1):.1%} · rejections correct: {tn:,}/{tn + fp:,}")

    st.subheader(f"What drives {BEST}? (permutation importance)")
    st.plotly_chart(px.bar(imp_df.sort_values("importance"), x="importance", y="feature", error_x="std",
                           orientation="h", color_discrete_sequence=[BLUE],
                           labels={"importance": "drop in ROC-AUC when the feature is shuffled"}), width="stretch")
    with st.expander("Tuned hyper-parameters"):
        st.json(meta["best_params"])

# ----------------------------------------------------------------------------- predict
elif page == "Predict an Applicant":
    st.title("Predict an Applicant")
    with st.form("applicant"):
        st.markdown("**Applicant**")
        a, b, c, d = st.columns(4)
        age = a.number_input("Age", 18, 100, 28)
        gender = b.selectbox("Gender", CATEGORY_LEVELS["person_gender"], index=1)
        edu = c.selectbox("Education", CATEGORY_LEVELS["person_education"], index=2)
        home = d.selectbox("Home ownership", CATEGORY_LEVELS["person_home_ownership"])
        income = a.number_input("Annual income", 1000, 10_000_000, 60000, step=1000)
        exp = b.number_input("Years of employment experience", 0, 80, 4)
        st.markdown("**Loan**")
        a, b, c, d = st.columns(4)
        amount = a.number_input("Loan amount", 100, 100_000, 10000, step=500)
        rate = b.number_input("Interest rate (%)", 1.0, 30.0, 11.0, step=0.25)
        intent = c.selectbox("Loan intent", CATEGORY_LEVELS["loan_intent"])
        d.metric("Loan as % of income", f"{amount / income:.0%}")
        st.markdown("**Credit bureau**")
        a, b, c, _ = st.columns(4)
        score = a.number_input("Credit score", 300, 850, 640)
        hist = b.number_input("Credit history length (years)", 0, 60, 4)
        prev = c.selectbox("Previous loan default on file?", ["No", "Yes"])
        st.markdown("---")
        a, b = st.columns(2)
        model_name = a.selectbox("Model", list(models), index=list(models).index(BEST))
        threshold = b.slider("Approval threshold", 0.05, 0.95, round(THR, 2), 0.01,
                             help="Default = the F1-optimal threshold found on the validation set. Raise it to approve "
                                  "fewer, safer applications; lower it to approve more.")
        go_btn = st.form_submit_button("Predict", type="primary", width="stretch")

    if go_btn:
        row = pd.DataFrame([{"person_age": age, "person_gender": gender, "person_education": edu,
                             "person_income": income, "person_emp_exp": exp, "person_home_ownership": home,
                             "loan_amnt": amount, "loan_intent": intent, "loan_int_rate": rate,
                             "loan_percent_income": round(amount / income, 2), "cb_person_cred_hist_length": hist,
                             "credit_score": score, "previous_loan_defaults_on_file": prev}])[RAW_FEATURES]
        prob = float(models[model_name].predict_proba(row)[0, 1])
        ok = prob >= threshold
        a, b = st.columns(2)
        with a:
            (st.success if ok else st.error)(f"### Likely to be {'APPROVED' if ok else 'REJECTED'}\n"
                                             f"Model score: **{prob:.1%}** (threshold {threshold:.0%})")
            fig = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix": "%"},
                                         gauge={"axis": {"range": [0, 100]}, "bar": {"color": GREEN if ok else RED},
                                                "threshold": {"line": {"color": "black", "width": 3},
                                                              "value": threshold * 100}}))
            fig.update_layout(height=260, margin=dict(t=20, b=10))
            st.plotly_chart(fig, width="stretch")
            if prev == "Yes":
                st.warning("No applicant with a previous loan default was approved in the 45,000 training records. "
                           "This single factor dominates the decision.")
            st.caption(f"Yearly interest ≈ {amount * rate / 100:,.0f} ({amount * rate / 100 / income:.1%} of income).")
        with b:
            probs = pd.DataFrame({"model": list(models),
                                  "score": [float(m.predict_proba(row)[0, 1]) for m in models.values()]}).sort_values("score")
            fig = px.bar(probs, x="score", y="model", orientation="h", range_x=[0, 1],
                         color=np.where(probs.score >= threshold, "Approve", "Reject"),
                         color_discrete_map={"Approve": BLUE, "Reject": RED}, title="What every model says")
            fig.add_vline(x=threshold, line_dash="dash")
            fig.update_layout(height=480, legend_title="")
            st.plotly_chart(fig, width="stretch")
            st.caption("Models trained with class weighting (SVM, logistic regression, trees) give systematically "
                       "higher scores than unweighted ones (boosting, k-NN, MLP), so the ranking matters more than "
                       "the raw number.")

# ----------------------------------------------------------------------------- batch
else:
    st.title("Batch Prediction")
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in RAW_FEATURES)
             + ". A `loan_status` column is optional; if present, accuracy is reported.")
    st.download_button("Download a template CSV", df[RAW_FEATURES].head(5).to_csv(index=False),
                       "loan_template.csv", "text/csv")
    a, b = st.columns(2)
    model_name = a.selectbox("Model", list(models), index=list(models).index(BEST))
    threshold = b.slider("Approval threshold", 0.05, 0.95, round(THR, 2), 0.01)
    up = st.file_uploader("CSV file", type="csv")
    use_sample = st.checkbox("…or use the bundled sample_applications.csv (25 new applicants)", value=up is None)
    data = pd.read_csv(up) if up is not None else (
        pd.read_csv(ROOT / "data" / "sample_applications.csv") if use_sample else None)
    if data is not None:
        missing = [c for c in RAW_FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            p = models[model_name].predict_proba(data[RAW_FEATURES])[:, 1]
            out = data.copy()
            out["P_Approve"] = p.round(4)
            out["Prediction"] = np.where(p >= threshold, "Approved", "Rejected")
            c = st.columns(3)
            c[0].metric("Applications", len(out))
            c[1].metric("Predicted approved", f"{(out.Prediction == 'Approved').sum()} ({(out.Prediction == 'Approved').mean():.0%})")
            if TARGET in out:
                c[2].metric("Accuracy vs given labels", f"{((p >= threshold).astype(int) == out[TARGET]).mean():.1%}")
            st.dataframe(out.style.map(lambda v: f"color: {BLUE if v == 'Approved' else RED}; font-weight: 600",
                                       subset=["Prediction"]), width="stretch")
            st.download_button("Download predictions", out.to_csv(index=False), "loan_predictions.csv", "text/csv")

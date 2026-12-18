# Loan Approval Prediction — ML End-Term Project

Binary classification: predict whether a loan application is **approved (`loan_status = 1`)** or **rejected (`0`)**.

## Dataset
**Loan Approval Classification Data**, `data/loan_data.csv`: 45,000 applications, 13 features + target, ≈22% approved.
7 rows with impossible values (age > 100 / experience > age − 14) are removed, leaving 44,993.
`data/sample_applications.csv` holds 25 new, unlabelled applicants that the final model scores.

| Group | Features |
|---|---|
| Applicant | person_age, person_gender, person_education, person_income, person_emp_exp, person_home_ownership |
| Loan | loan_amnt, loan_intent, loan_int_rate, loan_percent_income |
| Credit bureau | cb_person_cred_hist_length, credit_score, previous_loan_defaults_on_file |

## What's inside
```
Loan_Approval_Classification.ipynb       full analysis (executed, with outputs)
Loan_Approval_Classification_report.html same notebook as a read-only HTML report
loan_pipeline.py                         shared cleaning / feature engineering / encoding
app.py                                   Streamlit application
models/all_models.joblib                 16 trained pipelines
models/best_model.joblib                 selected model (Top-3 Soft Voting Ensemble)
results/                                 validation + test metrics, ROC data, importances,
                                         sample_predictions.csv, meta.json (incl. tuned threshold)
data/                                    loan_data.csv, sample_applications.csv
```

## Method
1. **Data quality**: no missing values or duplicates; impossible rows removed.
2. **EDA**: skewness and outliers, class-conditional densities, approval rate per category with χ² + Cramér's V, Spearman correlations.
3. **Unsupervised (syllabus)**: PCA (eigenvalues, loadings, 2-D projection), K-Means (WCSS elbow + silhouette), GMM (BIC, responsibilities).
4. **Preprocessing** (scikit-learn `Pipeline`): text clean-up, clipping, log income / loan amount, `interest_burden`, `credit_hist_to_age`, ordinal education, one-hot nominal features, scaling.
5. **Split**: stratified 60 / 20 / 20 (27k / 9k / 9k). GridSearchCV (3-fold, ROC-AUC) on the training set; SVM, k-NN and MLP are tuned on a 10k subsample and refit on the full training set.
6. **Models**: k-NN, SVM (linear / poly / RBF), MLP, PCA + SVM, Logistic Regression, Naive Bayes, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM.
7. **Mixtures of models**: diverse soft voting and stacking (best of each family) and Top-3 soft voting (three best single models).
8. **Selection**: highest validation ROC-AUC with a paired-bootstrap CI. The decision threshold is tuned on validation (F1-optimal = 0.36). The test set is used once.

## Results (test set, 8,999 applications)
| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy | Test F1 |
|---|---|---|---|---|---|
| **Top-3 Soft Voting (GB + XGB + LGBM), selected** | **0.9781** | **0.9789** | **0.942** | 0.937 | 0.849 |
| Gradient Boosting | 0.9774 | 0.9786 | 0.941 | 0.938 | 0.854 |
| XGBoost | 0.9772 | 0.9782 | 0.939 | 0.935 | 0.845 |
| Stacking Ensemble (diverse) | 0.9752 | 0.9760 | 0.935 | 0.935 | 0.849 |
| Neural Network (MLP) | 0.9646 | 0.9652 | 0.901 | 0.915 | 0.803 |
| SVM (RBF) | 0.9627 | 0.9627 | 0.888 | 0.914 | 0.811 |
| k-NN | 0.9591 | 0.9589 | 0.884 | 0.907 | 0.777 |
| Logistic Regression | 0.9563 | 0.9561 | 0.864 | 0.857 | 0.741 |

Accuracy and F1 are at threshold 0.5. At the tuned 0.36 threshold the selected model has recall 0.87, precision 0.83 and F1 0.848.
The most important feature by far is `previous_loan_defaults_on_file`: nobody with a prior default is approved.
Gender and education carry essentially no signal.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py                     # http://localhost:8501
```
Retrain by running the notebook top to bottom (~20 min on 2 CPUs). Keep `scikit-learn` at the pinned version, or retrain, because saved models are version-specific.

### App pages
Overview · interactive EDA · model comparison (validation CIs, test metrics, ROC, confusion matrices, importances) ·
single-applicant prediction (model choice, threshold slider, every model's score) ·
batch prediction (upload a CSV, or use the bundled sample_applications.csv; download the results).

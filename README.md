# Online Shopper Purchase Prediction

An interactive machine learning web app that predicts whether an online shopping session will end in a purchase. It compares five classifiers (Naive Bayes, Decision Tree, Random Forest, XGBoost and SVM), shows their cross-validation and test results, explains which features matter most, and lets you enter a session's details to get a live prediction.

**Live app:** https://shopper-purchase-prediction.streamlit.app

**Course:** Machine Learning (10672311), An-Najah National University, Fall 2026

## Dataset

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (Sakar & Kastro, 2018, UCI Machine Learning Repository).

- 12,330 sessions (12,205 after removing 125 duplicates)
- 17 features: 10 numeric and 7 categorical
- Target: `Revenue` (whether the session ended in a purchase)
- Imbalanced: only about 15.5% of sessions end in a purchase

## Method

1. **Split:** 70/30 stratified train/test split with a fixed seed (42). All preprocessing is fitted on the training set only.
2. **Preprocessing:** imputation, standard scaling for numeric features, one-hot encoding for categorical features.
3. **Class imbalance:** class weights for Decision Tree, Random Forest and SVM; `scale_pos_weight` for XGBoost.
4. **Cross-validation:** 5-fold stratified CV on the training set (accuracy and F1, mean ± std).
5. **Tuning:** GridSearchCV with the same 5 folds, optimising F1.
6. **Testing:** each tuned model is evaluated once on the test set (accuracy, precision, recall, F1, confusion matrix, ROC/AUC).
7. **Selection:** the best model is chosen by tuned CV F1-score.
8. **Feature importance:** permutation importance on the test set for the best model.

## Results

| Model | Tuned CV F1 | Test Accuracy | Precision | Recall | Test F1 | AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.683** | **0.890** | **0.625** | **0.741** | **0.678** | **0.922** |
| XGBoost | 0.671 | 0.876 | 0.576 | 0.783 | 0.664 | 0.925 |
| SVM | 0.657 | 0.871 | 0.567 | 0.745 | 0.644 | 0.911 |
| Decision Tree | 0.651 | 0.854 | 0.520 | 0.846 | 0.645 | 0.923 |
| Naive Bayes | 0.508 | 0.808 | 0.427 | 0.659 | 0.518 | 0.827 |

**Best model: Random Forest**, with the highest tuned CV F1-score (0.683) and the highest test F1-score (0.678).

**Most important features:** PageValues (by far), followed by ExitRates, Month and BounceRates.

## Project Structure

```
app.py              Streamlit app
train.py            Training pipeline (split, CV, tuning, testing, saving)
src/                Shared code (config, preprocessing, models, evaluation, plots)
data/               Dataset
models/             Saved trained models (.joblib)
results/            Metrics, best parameters, feature importance and figures
notebooks/          Exploratory analysis
docs/               Report, presentation and screenshots
```

## How to Run

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python train.py                 # trains, tunes, evaluates and saves all models
streamlit run app.py            # launches the app
```

The trained models are already included in `models/`, so you can run the app without running `train.py` first. Tested with Python 3.11.

## Team

- Hamed Bizreh
- Murad Aydi

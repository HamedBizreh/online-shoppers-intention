# Online Shopper Purchase Prediction

Interactive machine learning web app that predicts whether an online shopping session ends in a purchase, comparing five classifiers: Naive Bayes, Decision Tree, Random Forest, XGBoost and SVM.

**Course:** Machine Learning (10672311), An-Najah National University, Fall 2026
**Live app:** _link here_

## Dataset
[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (Sakar & Kastro, 2018, UCI Machine Learning Repository). 12,330 sessions, 17 features, target `Revenue`.

## Project structure
```
app.py              Streamlit app
train.py            Training pipeline (split, CV, tuning, test, save)
src/                Shared code (config, preprocessing, models, evaluation, plots)
data/               Dataset
models/             Saved models (.joblib)
results/            Metrics, best parameters and figures
notebooks/          Exploratory analysis
docs/               Report, presentation and screenshots
```

## How to run
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                # trains, tunes and saves all models
streamlit run app.py           # launches the app
```

## Results
_To be added._

## Team
_Names here._

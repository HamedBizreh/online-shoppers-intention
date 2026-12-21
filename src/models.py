from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

#i added ratio to handle class imbalance,and n_estimators to improve performance
def get_models(y):
    ratio = (y == 0).sum() / (y == 1).sum()

    return {
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(scale_pos_weight=ratio, random_state=RANDOM_STATE),
        "SVM": SVC(class_weight="balanced", random_state=RANDOM_STATE)
    }

#parameters to test for each model
#i added more parameters to test for each model to improve performance
def get_param_grids():
    return {
        "Naive Bayes": {
            "gaussiannb__var_smoothing": [1e-9, 1e-6, 1e-3, 0.01, 0.1, 0.3, 0.5, 1.0]
        },
        "Decision Tree": {
            "decisiontreeclassifier__max_depth": [3, 4, 5, 6, 8, 10, None],
            "decisiontreeclassifier__min_samples_leaf": [10, 20, 40, 80, 160],
            "decisiontreeclassifier__criterion": ["gini", "entropy"]
        },
        "Random Forest": {
            "randomforestclassifier__max_depth": [10, 15, 20, None],
            "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10],
            "randomforestclassifier__max_features": ["sqrt", "log2"]
        },
        "XGBoost": {
            "xgbclassifier__max_depth": [3, 5, 7, 9],
            "xgbclassifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "xgbclassifier__n_estimators": [100, 200, 400]
        },
        "SVM": {
            "svc__C": [0.1, 1, 10, 30],
            "svc__gamma": ["scale", 0.01, 0.1]
        }
    }
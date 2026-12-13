from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import RANDOM_STATE


def get_models():
    return {
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(random_state=RANDOM_STATE),
        "SVM": SVC(random_state=RANDOM_STATE)
    }

# Parameters to test for each model
def get_param_grids():
    return {
        "Naive Bayes": {
            "gaussiannb__var_smoothing": [1e-9, 0.01, 0.1]
        },
        "Decision Tree": {
            "decisiontreeclassifier__max_depth": [5, 10, None]
        },
        "Random Forest": {
            "randomforestclassifier__n_estimators": [50, 100, 200]
        },
        "XGBoost": {
            "xgbclassifier__max_depth": [3, 5, 6],
            "xgbclassifier__learning_rate": [0.01, 0.1, 0.3]
        },
        "SVM": {
            "svc__C": [0.1, 1, 10]
        }
    }
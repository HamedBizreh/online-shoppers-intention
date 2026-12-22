import pandas as pd
from sklearn.inspection import permutation_importance

from sklearn.model_selection import StratifiedKFold, cross_validate
from src.config import RANDOM_STATE

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score


def evaluate_cv(model, X, y):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scores = cross_validate(
        model, X, y,
        cv=cv,
        scoring=["accuracy", "f1"]
    )

    return {
        "Accuracy Mean": scores["test_accuracy"].mean(),
        "Accuracy Std": scores["test_accuracy"].std(),
        "F1 Mean": scores["test_f1"].mean(),
        "F1 Std": scores["test_f1"].std()
    }

# Find the best parameters for each model
def tune_model(model, params, X, y):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = GridSearchCV(model, params, cv=cv, scoring="f1", n_jobs=-1)# i added n_jobs=-1 to use all available cores for parallel processing and speed up the grid search process
    search.fit(X, y)

    return search

# Evaluate the model on test data
def evaluate_test(model, X, y):
    predictions = model.predict(X)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
    else:
        scores = model.decision_function(X)

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "F1": f1_score(y, predictions, zero_division=0),
        "AUC": roc_auc_score(y, scores),
        "Confusion Matrix": confusion_matrix(y, predictions),
        "ROC": roc_curve(y, scores)
    }

def compute_feature_importance(model, X, y):
    result = permutation_importance(
        model, X, y,
        scoring="f1",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": result.importances_mean,
        "Std": result.importances_std
    })

    return importance.sort_values("Importance", ascending=False)
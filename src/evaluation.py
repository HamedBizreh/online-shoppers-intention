from sklearn.model_selection import StratifiedKFold, cross_validate
from src.config import RANDOM_STATE

from sklearn.model_selection import GridSearchCV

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

    search = GridSearchCV(model, params, cv=cv, scoring="f1")
    search.fit(X, y)

    return search
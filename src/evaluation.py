from sklearn.model_selection import StratifiedKFold, cross_validate
from src.config import RANDOM_STATE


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
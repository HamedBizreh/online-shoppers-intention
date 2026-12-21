import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.models import get_models, get_param_grids
from src.preprocessing import build_preprocessor
from src.config import DATA_PATH, FIGURES_DIR, MODELS_DIR, RESULTS_DIR, RANDOM_STATE, TARGET, TEST_SIZE, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.evaluation import evaluate_cv, tune_model, evaluate_test, compute_feature_importance
from src.plots import plot_confusion_matrix, plot_roc_curve, plot_feature_importance, plot_purchase_rate, plot_page_values


def main():
    data = pd.read_csv(DATA_PATH)

    # Data exploration
    print("Dataset shape:", data.shape)
    print("Target:", TARGET)
    print(f"Numeric features ({len(NUMERIC_FEATURES)}):", ", ".join(NUMERIC_FEATURES))
    print(f"Categorical features ({len(CATEGORICAL_FEATURES)}):", ", ".join(CATEGORICAL_FEATURES))
    print("Missing values:", data.isna().sum().sum())
    print("Duplicates:", data.duplicated().sum())
    #to remove duplicates and reset index
    data = data.drop_duplicates().reset_index(drop=True)
    print("Shape after removing duplicates:", data.shape)
    #----
    print(data[TARGET].value_counts(normalize=True).round(4))

    X = data.drop(columns=TARGET)
    y = data[TARGET]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y
    )

    print("Training size:", len(X_train))
    print("Testing size:", len(X_test))

    # Visualizations
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    y_train.value_counts().plot(kind="bar")
    plt.title("Revenue Distribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "revenue_distribution.png")
    plt.close()

    X_train.hist(figsize=(15, 12))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_distributions.png")
    plt.close()

    #plot visualizations
    months = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    plot_purchase_rate(data, "Month", order=months)
    plot_purchase_rate(data, "VisitorType")
    plot_page_values(data)

    # Model training and evaluation
    results = []
    params = get_param_grids()

    best_params = {}
    best_models = {}
    curves = {}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in get_models(y_train).items():
        print("\nTraining:", name)

        pipeline = make_pipeline(build_preprocessor(X_train), model)

        cv = evaluate_cv(pipeline, X_train, y_train)
        #i added cv to evaluate the model using cross-validation and get a more robust estimate of its performance
        search = tune_model(pipeline, params[name], X_train, y_train)
        best_model = search.best_estimator_

        if name == "SVM":
            best_model.set_params(svc__probability=True).fit(X_train, y_train)

        test = evaluate_test(best_model, X_test, y_test)
        #----
        print("Best parameters:", search.best_params_)

        plot_confusion_matrix(name, test["Confusion Matrix"])
        plot_roc_curve(name, test["ROC"], test["AUC"])

        #save best model
        file_name = name.lower().replace(" ", "_")
        best_models[name] = best_model
        joblib.dump(best_model, MODELS_DIR / f"{file_name}.joblib", compress=3)

        best_params[name] = {k.split("__")[1]: v for k, v in search.best_params_.items()}

        fpr, tpr, _ = test["ROC"]
        curves[name] = {
            "confusion_matrix": test["Confusion Matrix"].tolist(),
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist()
        }

        results.append({
            "Model": name,
            **cv,
            "Tuned CV F1": search.best_score_,
            "Accuracy": test["Accuracy"],
            "Precision": test["Precision"],
            "Recall": test["Recall"],
            "F1": test["F1"],
            "AUC": test["AUC"]
        })

    # Model comparison
    df = pd.DataFrame(results)
    df = df.sort_values("Tuned CV F1", ascending=False)

    print("\n=== Model Comparison ===")
    print(df.round(4).to_string(index=False))

    #save result
    df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    best_name = df.iloc[0]["Model"]
    print("\nBest Model:", best_name)
    print("Selected based on the highest tuned CV F1-score.")

    with open(RESULTS_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=4)

    with open(RESULTS_DIR / "test_curves.json", "w") as f:
        json.dump(curves, f)

    with open(RESULTS_DIR / "best_model.json", "w") as f:
        json.dump({"best_model": best_name}, f, indent=4)

    importance = compute_feature_importance(best_models[best_name], X_test, y_test)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    plot_feature_importance(best_name, importance)

    print("\n=== Feature Importance ===")
    print(importance.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
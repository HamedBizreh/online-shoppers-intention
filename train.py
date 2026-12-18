import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.models import get_models, get_param_grids
from src.evaluation import evaluate_cv, tune_model, evaluate_test
from src.preprocessing import build_preprocessor
from src.config import DATA_PATH, FIGURES_DIR, RANDOM_STATE, TARGET, TEST_SIZE
from src.plots import plot_confusion_matrix, plot_roc_curve


def main():
    data = pd.read_csv(DATA_PATH)

    # Data exploration
    print("Dataset shape:", data.shape)
    print("Target:", TARGET)
    print("Missing values:", data.isna().sum().sum())
    print("Duplicates:", data.duplicated().sum())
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

    # Model training and evaluation
    results = []
    params = get_param_grids()

    for name, model in get_models().items():
        print("\nTraining:", name)

        pipeline = make_pipeline(build_preprocessor(X_train), model)

        cv = evaluate_cv(pipeline, X_train, y_train)
        search = tune_model(pipeline, params[name], X_train, y_train)
        test = evaluate_test(search.best_estimator_, X_test, y_test)

        print("Best parameters:", search.best_params_)

        plot_confusion_matrix(name, test["Confusion Matrix"])
        plot_roc_curve(name, test["ROC"], test["AUC"])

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
    df.to_csv(FIGURES_DIR.parent / "model_comparison.csv", index=False)

    print("\nBest Model:", df.iloc[0]["Model"])
    print("Selected based on the highest tuned CV F1-score.")


if __name__ == "__main__":
    main()
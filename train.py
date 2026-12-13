import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.models import get_models, get_param_grids
from src.evaluation import evaluate_cv, tune_model
from src.preprocessing import build_preprocessor
from src.config import DATA_PATH, FIGURES_DIR, RANDOM_STATE, TARGET, TEST_SIZE


def main():
    data = pd.read_csv(DATA_PATH)

    # Data exploration
    print("=== Dataset Overview ===")
    print("Dataset shape:", data.shape)
    print("Target:", TARGET)
    print("Missing values:", data.isna().sum().sum())
    print("Duplicates:", data.duplicated().sum())

    X = data.drop(columns=TARGET)
    y = data[TARGET]

    print("\nClass balance:")
    print(y.value_counts(normalize=True).round(4))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining size:", len(X_train))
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

    # Cross-validation
    results = []

    for name, model in get_models().items():
        print("Evaluating:", name)

        pipeline = make_pipeline(
            build_preprocessor(X_train),
            model
        )

        scores = evaluate_cv(pipeline, X_train, y_train)
        results.append({"Model": name, **scores})

    print("\n=== Cross-Validation Results ===")
    print(pd.DataFrame(results).round(4))

    # Hyperparameter tuning
    print("\n=== Hyperparameter Tuning ===")

    params = get_param_grids()

    for name, model in get_models().items():
        print("\nTuning:", name)

        pipeline = make_pipeline(
            build_preprocessor(X_train),
            model
        )

        search = tune_model(pipeline, params[name], X_train, y_train)

        print("Best parameters:", search.best_params_)
        print("Best F1:", round(search.best_score_, 4))

if __name__ == "__main__":
    main()
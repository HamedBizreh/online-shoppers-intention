import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import build_preprocessor
from src.config import DATA_PATH, FIGURES_DIR, RANDOM_STATE, TARGET, TEST_SIZE


def main():
    data = pd.read_csv(DATA_PATH)

    # Data exploration
    print("Dataset shape:", data.shape)
    print("Target:", TARGET)

    print("\nDataset information:")
    data.info()

    print("\nStatistics:")
    print(data.describe())

    print("\nMissing values:")
    print(data.isna().sum())

    print("\nDuplicates:", data.duplicated().sum())

    # Features and target
    X = data.drop(columns=TARGET)
    y = data[TARGET]

    print("\nClass balance:")
    print(y.value_counts(normalize=True))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining size:", len(X_train))
    print("Testing size:", len(X_test))

    # Data preprocessing
    preprocessor = build_preprocessor(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("\n=== Preprocessing Results ===")
    print("Before:", X_train.shape)
    print("Training after:", X_train_processed.shape)
    print("Testing after:", X_test_processed.shape)
    print("Training missing values:", pd.isna(X_train_processed).sum())
    print("Testing missing values:", pd.isna(X_test_processed).sum())
    print("Data type:", X_train_processed.dtype)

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


if __name__ == "__main__":
    main()
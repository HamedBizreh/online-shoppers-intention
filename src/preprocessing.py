from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X):
    cat_cols = [
        "Month", "OperatingSystems", "Browser",
        "Region", "TrafficType", "VisitorType", "Weekend"
    ]

    num_cols = [col for col in X.columns if col not in cat_cols]

    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler()
    )

    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )

    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols)
    ])
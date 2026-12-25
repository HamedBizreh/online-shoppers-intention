import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay
from src.config import DATA_PATH, FIGURES_DIR, MODELS_DIR, RESULTS_DIR, TARGET, MODEL_NAMES

st.set_page_config(page_title="Online Shopper Purchase Prediction", layout="wide")
st.title("Online Shopper Purchase Prediction")

#
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_results():
    comparison = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    importance = pd.read_csv(RESULTS_DIR / "feature_importance.csv")

    with open(RESULTS_DIR / "best_params.json") as f:
        best_params = json.load(f)
    with open(RESULTS_DIR / "test_curves.json") as f:
        curves = json.load(f)
    with open(RESULTS_DIR / "best_model.json") as f:
        best_model = json.load(f)["best_model"]

    return comparison, importance, best_params, curves, best_model


@st.cache_resource
def load_models():
    return {name: joblib.load(MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib") for name in MODEL_NAMES}


data = load_data()
comparison, importance, best_params, curves, best_model = load_results()
models = load_models()

data_tab, results_tab, importance_tab, predict_tab = st.tabs(["Data", "Model Results", "Feature Importance", "Predict"])

with data_tab:
    st.subheader("Dataset Overview")
    st.write("Online Shoppers Purchasing Intention dataset (UCI). Each row is one browsing session, "
             "and the target `Revenue` shows whether the session ended in a purchase.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sessions", f"{len(data):,}")
    col2.metric("Features", data.shape[1] - 1)
    col3.metric("Duplicates removed", int(data.duplicated().sum()))
    col4.metric("Purchase rate", f"{data[TARGET].mean():.1%}")

    st.dataframe(data.head(10))

    col1, col2 = st.columns(2)
    col1.image(str(FIGURES_DIR / "purchase_rate_by_month.png"))
    col2.image(str(FIGURES_DIR / "purchase_rate_by_visitortype.png"))
    col1.image(str(FIGURES_DIR / "page_values_by_revenue.png"))
    col2.image(str(FIGURES_DIR / "revenue_distribution.png"))


#for results and importance and predict, we will display the model comparison and other results
with results_tab:
    st.subheader("Model Comparison")
    st.write(f"Best model: **{best_model}**, selected by the highest tuned cross-validation F1-score.")

    cv_cols = ["Model", "Accuracy Mean", "Accuracy Std", "F1 Mean", "F1 Std", "Tuned CV F1"]
    test_cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"]

    col1, col2 = st.columns(2)
    col1.markdown("**Cross-validation (training set, 5 folds)**")
    col1.dataframe(comparison[cv_cols].round(4), hide_index=True)
    col2.markdown("**Test set (30% hold-out)**")
    col2.dataframe(comparison[test_cols].round(4), hide_index=True)

    st.markdown("**F1-score: cross-validation vs test**")
    f1_scores = comparison.set_index("Model")[["Tuned CV F1", "F1"]].rename(columns={"F1": "Test F1"})
    st.bar_chart(f1_scores, stack=False)

    st.subheader("Model Details")
    selected = st.selectbox("Choose a model", MODEL_NAMES, index=MODEL_NAMES.index(best_model))
    st.write("Best parameters:")
    st.json(best_params[selected])

    col1, col2 = st.columns(2)

    fig, ax = plt.subplots()
    matrix = np.array(curves[selected]["confusion_matrix"])
    ConfusionMatrixDisplay(matrix, display_labels=["No purchase", "Purchase"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{selected} - Confusion Matrix")
    col1.pyplot(fig)
    plt.close(fig)

    auc = comparison.set_index("Model").loc[selected, "AUC"]
    fig, ax = plt.subplots()
    ax.plot(curves[selected]["fpr"], curves[selected]["tpr"], label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{selected} - ROC Curve")
    ax.legend()
    col2.pyplot(fig)
    plt.close(fig)

    st.subheader("ROC Curves - All Models")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in MODEL_NAMES:
        auc = comparison.set_index("Model").loc[name, "AUC"]
        ax.plot(curves[name]["fpr"], curves[name]["tpr"], label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    chart_col, _ = st.columns([2, 1])
    chart_col.pyplot(fig)
    plt.close(fig)


#
with importance_tab:
    st.subheader(f"Feature Importance - {best_model}")
    st.write("Permutation importance measures how much the test F1-score drops when one feature's values "
             "are randomly shuffled. A bigger drop means the model relies more on that feature.")

    ranked = importance.sort_values("Importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(ranked["Feature"], ranked["Importance"], xerr=ranked["Std"])
    ax.set_xlabel("Drop in F1 when shuffled")
    chart_col, _ = st.columns([2, 1])
    chart_col.pyplot(fig)
    plt.close(fig)

    st.markdown("""
**What the top features mean**
- **PageValues**: the average value of the pages a visitor viewed before buying. Visitors who reach pages that usually lead to a purchase are far more likely to buy. It is by far the strongest signal.
- **ExitRates**: visitors who view pages that people often leave from are less likely to buy.
- **Month**: seasonality. Purchase rates peak in November (holiday season) and are lowest in February.
- **BounceRates**: visitors who land on pages that people leave immediately rarely buy.

Features with importance close to zero barely affect the model. Small negative values are random noise from the shuffling.
""")

    st.dataframe(importance.round(4), hide_index=True)


#
with predict_tab:
    st.subheader("Predict a Purchase")
    st.write("Enter the details of a browsing session, choose a model, and get a prediction.")

    model_name = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best_model), key="predict_model")

    months = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    visitor_types = sorted(data["VisitorType"].unique())

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        administrative = col1.number_input("Administrative pages", min_value=0, value=0, step=1)
        administrative_duration = col1.number_input("Administrative duration (sec)", min_value=0.0, value=0.0)
        informational = col1.number_input("Informational pages", min_value=0, value=0, step=1)
        informational_duration = col1.number_input("Informational duration (sec)", min_value=0.0, value=0.0)
        product_related = col1.number_input("Product pages", min_value=0, value=18, step=1)
        product_related_duration = col1.number_input("Product duration (sec)", min_value=0.0, value=600.0)

        bounce_rates = col2.number_input("Bounce rate", min_value=0.0, max_value=0.2, value=0.003, step=0.001, format="%.4f")
        exit_rates = col2.number_input("Exit rate", min_value=0.0, max_value=0.2, value=0.025, step=0.001, format="%.4f")
        page_values = col2.number_input("Page value", min_value=0.0, value=0.0)
        special_day = col2.select_slider("Special day closeness", options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], value=0.0)
        month = col2.selectbox("Month", months, index=months.index("Nov"))
        weekend = col2.checkbox("Weekend")

        visitor_type = col3.selectbox("Visitor type", visitor_types, index=visitor_types.index("Returning_Visitor"))
        operating_system = col3.selectbox("Operating system", sorted(data["OperatingSystems"].unique()))
        browser = col3.selectbox("Browser", sorted(data["Browser"].unique()))
        region = col3.selectbox("Region", sorted(data["Region"].unique()))
        traffic_type = col3.selectbox("Traffic type", sorted(data["TrafficType"].unique()))

        submitted = st.form_submit_button("Predict")

    if submitted:
        session = pd.DataFrame([{
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_related_duration,
            "BounceRates": bounce_rates,
            "ExitRates": exit_rates,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": operating_system,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "VisitorType": visitor_type,
            "Weekend": weekend
        }])
        session = session[data.drop(columns=TARGET).columns]

        probability = models[model_name].predict_proba(session)[0, 1]

        if probability >= 0.5:
            st.success(f"**Likely to purchase**, with a probability of {probability:.1%} ({model_name})")
        else:
            st.error(f"**Unlikely to purchase**, with a probability of {probability:.1%} ({model_name})")
        st.progress(float(probability))
        st.caption("Most models were trained with class weights, and Naive Bayes tends to be overconfident, "
                   "so probabilities lean higher than the real purchase rate. Treat them as a score rather than an exact chance.")
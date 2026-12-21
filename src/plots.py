import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from src.config import FIGURES_DIR, TARGET


# Plot confusion matrix
def plot_confusion_matrix(name, matrix):
    ConfusionMatrixDisplay(matrix).plot(cmap="Blues")

    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{name}_confusion_matrix.png")
    plt.close()


# Plot ROC curve
def plot_roc_curve(name, roc, auc):
    fpr, tpr, _ = roc

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(name + " - ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{name}_roc_curve.png")
    plt.close()

def plot_feature_importance(name, importance):
    data = importance.sort_values("Importance")

    plt.figure(figsize=(8, 6))
    plt.barh(data["Feature"], data["Importance"], xerr=data["Std"])
    plt.xlabel("Drop in F1 when shuffled")
    plt.title(name + " - Feature Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png")
    plt.close()

def plot_purchase_rate(data, column, order=None):
    rate = data.groupby(column)[TARGET].mean() * 100

    if order:
        rate = rate.reindex([value for value in order if value in rate.index])

    plt.figure(figsize=(8, 5))
    rate.plot(kind="bar", label="Purchase rate")
    plt.axhline(data[TARGET].mean() * 100, linestyle="--", color="gray", label="Overall rate")
    plt.ylabel("Purchase rate (%)")
    plt.title(f"Purchase Rate by {column}")
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"purchase_rate_by_{column.lower()}.png")
    plt.close()


def plot_page_values(data):
    groups = [data.loc[~data[TARGET], "PageValues"], data.loc[data[TARGET], "PageValues"]]

    plt.figure(figsize=(6, 5))
    plt.boxplot(groups, showfliers=False)
    plt.xticks([1, 2], ["No purchase", "Purchase"])
    plt.ylabel("PageValues")
    plt.title("PageValues by Purchase Outcome")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "page_values_by_revenue.png")
    plt.close()
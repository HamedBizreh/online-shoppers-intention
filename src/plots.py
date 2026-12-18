import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from src.config import FIGURES_DIR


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
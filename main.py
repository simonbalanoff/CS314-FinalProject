from sentiment_classifier import SentimentClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def main():
    classifier = SentimentClassifier(seed=0)
    classifier.runClassifier()
    
    print("\nGrid Search Model Results")
    print("----------------------")
    print(f"Best parameters: {classifier.grid_search.best_params_}")
    print(f"Best CV Macro F1: {classifier.grid_search.best_score_:.4f}")

    print("\nHyperparameter Results (training cross-validation)")
    results = classifier.grid_search.cv_results_
    for params, mean, std in zip(
        results["params"], results["mean_test_score"], results["std_test_score"]
    ):
        print(f"{params}: Macro F1 = {mean:.4f} (+/- {std:.4f})")

    report = classifier.getClassificationReport()

    print("\nHeld-out Test Results")
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10}")
    for name, model_report in [
        ("Majority baseline", classifier.baseline_report),
        ("Tuned logistic regression", report)
    ]:
        print(f"{name:<25} {model_report['accuracy']:>10.4f} "
              f"{model_report['macro avg']['f1-score']:>10.4f}")

    print("\nClassification Report")
    print(classification_report(
        classifier.y_test,
        classifier.predictions,
        digits=4,
        zero_division=0
    ))

    ConfusionMatrixDisplay(
        confusion_matrix=classifier.getConfusionMatrix(),
        display_labels=["Negative", "Positive"]
    ).plot()

    plt.title("Tuned Model Test Confusion Matrix")
    plt.show()
    
    
if __name__ == "__main__":
    main()

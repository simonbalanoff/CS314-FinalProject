from sentiment_classifier import SentimentClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def main():
    classifier = SentimentClassifier(seed=0, positive_threshold=0.60)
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
    print(f"Positive prediction threshold: {classifier.positive_threshold:.2f}")
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10}")
    print(f"{'Tuned logistic regression':<25} {report['accuracy']:>10.4f} "
          f"{report['macro avg']['f1-score']:>10.4f}")

    print("\nClassification Report")
    print(classification_report(
        classifier.y_test,
        classifier.predictions,
        digits=4,
        zero_division=0
    ))

    false_positives = (classifier.y_test == 0) & (classifier.predictions == 1)
    false_negatives = (classifier.y_test == 1) & (classifier.predictions == 0)
    print(f"False positives: {false_positives.sum()}")
    print(f"False negatives: {false_negatives.sum()}")
    for index, review in enumerate(classifier.X_test[false_positives], start=1):
        print(f"\n{index}. {review}")

    ConfusionMatrixDisplay(
        confusion_matrix=classifier.getConfusionMatrix(),
        display_labels=["Negative", "Positive"]
    ).plot()

    plt.title("Tuned Model Test Confusion Matrix")
    plt.show()
    
    
if __name__ == "__main__":
    main()

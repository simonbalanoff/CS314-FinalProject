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
    print(f"Selected positive threshold: {classifier.threshold:.2f}")
    print(f"Validation Macro F1 at 0.50: {classifier.validation_macro_f1_at_default:.4f}")
    print(f"Validation Macro F1 at selected threshold: {classifier.validation_macro_f1_at_threshold:.4f}")
    print("Threshold selected on validation data; use the test set for final evaluation.")
    print(f"Accuracy: {classifier.getScore():.4f}")

    report = classifier.getClassificationReport()

    print(f"Macro F1: {report['macro avg']['f1-score']:.4f}")
    print(f"Negative F1: {report['0']['f1-score']:.4f}")
    print(f"Positive F1: {report['1']['f1-score']:.4f}")

    print("\nClassification Report")
    print(classification_report(
        classifier.y_val,
        classifier.predictions,
        digits=4,
        zero_division=0
    ))

    missed_negatives = (classifier.y_val == 0) & (classifier.predictions == 1)
    print(f"\nNegative reviews predicted as positive: {missed_negatives.sum()}")
    for index, review in enumerate(classifier.X_val[missed_negatives], start=1):
        print(f"\n{index}. Actual: Negative | Predicted: Positive")
        print(review)

    ConfusionMatrixDisplay(
        confusion_matrix=classifier.getConfusionMatrix(),
        display_labels=["Negative", "Positive"]
    ).plot()

    plt.title("Tuned Model Confusion Matrix")
    plt.show()
    
    
if __name__ == "__main__":
    main()

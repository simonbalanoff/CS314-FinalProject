from sentiment_classifier import SentimentClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def main():
    classifier = SentimentClassifier(seed=0)
    classifier.loadReviews()
    
    classifier.runClassifier()
    
    print("\nBaseline Model Results")
    print("----------------------")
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

    ConfusionMatrixDisplay(
        confusion_matrix=classifier.getConfusionMatrix(),
        display_labels=["Negative", "Positive"]
    ).plot()

    plt.title("Baseline Confusion Matrix")
    plt.show()
    
    
if __name__ == "__main__":
    main()

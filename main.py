import matplotlib.pyplot as plt

from sentiment_classifier import SentimentClassifier


def get_reports_for_c_values(classifier, c_values):
    reports = []
    for c in c_values:
        classifier.runClassifier(c=c)
        reports.append(classifier.getClassificationReport())
    return reports


def get_reports_for_sample_sizes(classifier, sample_proportions):
    reports = []
    for proportion in sample_proportions:
        classifier.runClassifier(sample_proportion=proportion)
        reports.append(classifier.getClassificationReport())
    return reports


def plot_results(axes, x_values, reports, x_label, title, log_scale=False):
    axes.plot(
        x_values,
        [report["accuracy"] for report in reports],
        marker="o",
        label="Accuracy",
    )
    for metric_name in ["precision", "recall", "f1-score"]:
        axes.plot(
            x_values,
            [report["macro avg"][metric_name] for report in reports],
            marker="o",
            label=f"Macro {metric_name.capitalize()}",
        )
    if log_scale:
        axes.set_xscale("log")
    axes.set_xlabel(x_label)
    axes.set_ylabel("Score")
    axes.set_title(title)
    axes.grid(True)
    axes.legend()


def main():
    classifier = SentimentClassifier()
    classifier.loadReviews()

    c_values = [0.01, 0.1, 1, 10, 100]
    c_reports = get_reports_for_c_values(classifier, c_values)

    sample_proportions = [0.1, 0.25, 0.5, 0.75, 1.0]
    sample_reports = get_reports_for_sample_sizes(classifier, sample_proportions)

    figure, (c_axis, size_axis) = plt.subplots(1, 2, figsize=(12, 5))
    plot_results(
        c_axis,
        c_values,
        c_reports,
        "C (inverse regularization strength)",
        "Classification Report by C",
        log_scale=True,
    )
    plot_results(
        size_axis,
        sample_proportions,
        sample_reports,
        "Training sample proportion",
        "Classification Report by Training Sample Proportion",
    )
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

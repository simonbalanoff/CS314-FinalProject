import json
import numpy as np

from sklearn.model_selection import train_test_split
# https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
from sklearn.feature_extraction.text import TfidfVectorizer
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
from sklearn.linear_model import LogisticRegression


ROWS = 25000
REVIEW_FILE = "Health_and_Personal_Care.jsonl"
META_FILE = "meta_Health_and_Personal_Care.jsonl"


class SentimentClassifier:
    def __init__(self):
        self.X = None
        self.y = None
        self.score = 0

    def loadReviews(self):
        reviews = []
        labels = []

        with open(REVIEW_FILE, 'r') as fp:
            for current_row, line in enumerate(fp):
                if current_row >= ROWS:
                    break
                row_data = json.loads(line.strip())

                review_text = row_data.get("text", "")
                rating = row_data.get("rating", None)

                if rating > 3.0:
                    reviews.append(review_text)
                    labels.append(1)
                elif rating < 3.0:
                    reviews.append(review_text)
                    labels.append(0)
        self.X = np.array(reviews)
        self.y = np.array(labels)

    """
    def loadMeta(self):
        with open(META_FILE, 'r') as fp:
            for line in fp:
                row_data = json.loads(line.strip())
                # TODO: read in meta data
    """

    def runClassifier(self):
        if not self.X:
            self.loadReviews()

        # TODO: mess with test_size]
        (X_train, X_test, y_train, y_test) = train_test_split(self.X, self.y,
                                                              random_state=0,
                                                              stratify=self.y)

        vectorizer = TfidfVectorizer()
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        logreg = LogisticRegression(random_state=0)
        logreg.fit(X_train_tfidf, y_train)
        self.score = logreg.score(X_test_tfidf, y_test)

    def __str__(self):
        if self.y is None:
            return "Sentiment Classifier: No data loaded yet."

        positive_reviews = (self.y == 1).sum()
        negative_reviews = (self.y == 0).sum()
        return (
            "Sentiment Classifier\n"
            "--------------------\n"
            f"Reviews loaded : {len(self.y)}/{ROWS}\n"
            f"Positive       : {positive_reviews}\n"
            f"Negative       : {negative_reviews}\n"
            f"Score          : {self.score}"
        )


def main():
    data = SentimentClassifier()
    data.runClassifier()
    print(data)


if __name__ == "__main__":
    main()

import json
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
from sklearn.feature_extraction.text import TfidfVectorizer
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
from sklearn.linear_model import LogisticRegression


ROWS = 25000
REVIEW_FILE = "Health_and_Personal_Care.jsonl"
META_FILE = "meta_Health_and_Personal_Care.jsonl"


class SentimentClassifier:
    def __init__(self, seed=0):
        self.seed = 0
        
        self.X = None
        self.y = None
        self.score = 0
        self.report = None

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

    def runClassifier(self, c=1.0, sample_proportion=1.0):
        if self.X is None:
            self.loadReviews()
            
        sample_size = round(self.getSize() * sample_proportion)

        rng = np.random.default_rng(self.seed)
        indicies = rng.permutation(self.getSize())[:sample_size]
        subsample_X = self.X[indicies]
        subsample_y = self.y[indicies]

        (X_train, X_test, y_train, y_test) = train_test_split(subsample_X, subsample_y,
                                                              test_size=0.2,
                                                              random_state=self.seed,
                                                              stratify=subsample_y)

        vectorizer = TfidfVectorizer()
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        logreg = LogisticRegression(C=c, random_state=self.seed)
        logreg.fit(X_train_tfidf, y_train)
        
        y_pred = logreg.predict(X_test_tfidf)
        
        
        self.report = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )
        self.score = logreg.score(X_test_tfidf, y_test)

    def getScore(self):
        return self.score

    def getClassificationReport(self):
        return self.report
    
    def getSize(self):
        return len(self.X)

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
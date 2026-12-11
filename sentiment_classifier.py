import json
import numpy as np

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

# https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
from sklearn.feature_extraction.text import TfidfVectorizer
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
from sklearn.linear_model import LogisticRegression


ROWS = 10000
REVIEW_FILE = "Health_and_Personal_Care.jsonl"


class SentimentClassifier:
    def __init__(self, seed=0):
        self.seed = seed
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.grid_search = None
        self.report = None
        self.score = 0
        self.predictions = None
        self.baseline_report = None

    def loadReviews(self):
        reviews = []
        labels = []

        with open(REVIEW_FILE, 'r') as fp:
            for current_row, line in enumerate(fp):
                if current_row >= ROWS:
                    break
                row_data = json.loads(line.strip())

                review_title = row_data.get("title") or ""
                review_body = row_data.get("text") or ""
                review_text = f"{review_title}\n{review_body}".strip()
                rating = row_data.get("rating", None)
                
                if rating is None:
                    continue

                if rating > 3.0:
                    reviews.append(review_text)
                    labels.append(1)
                elif rating < 3.0:
                    reviews.append(review_text)
                    labels.append(0)

        X = np.array(reviews)
        y = np.array(labels)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=self.seed,
            stratify=y
        )
        
        print(f"Reviews loaded: {len(y)}")
        print(f"Positive reviews: {(y == 1).sum()}")
        print(f"Negative reviews: {(y == 0).sum()}")

    def runClassifier(self):
        if self.X_train is None:
            self.loadReviews()
            
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(
                random_state=self.seed,
                max_iter=1000
            ))
        ])
        param_grid = {
            "tfidf__ngram_range": [(1, 2)],
            "tfidf__min_df": [1, 5],
            "classifier__C": [1.0, 10.0],
            "classifier__class_weight": ["balanced"]
        }

        self.grid_search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=StratifiedKFold(
                n_splits=3, shuffle=True, random_state=self.seed
            ),
            refit=True,
            error_score="raise"
        )
        self.grid_search.fit(self.X_train, self.y_train)
        self.predictions = self.grid_search.predict(self.X_test)

        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(self.X_train, self.y_train)
        self.baseline_report = classification_report(
            self.y_test,
            baseline.predict(self.X_test),
            output_dict=True,
            zero_division=0
        )
        
        self.report = classification_report(
            self.y_test,
            self.predictions,
            output_dict=True,
            zero_division=0
        )
        
        self.score = self.report["accuracy"]
        return self.report

    def getScore(self):
        return self.score

    def getClassificationReport(self):
        return self.report
    
    def getConfusionMatrix(self):
        return confusion_matrix(self.y_test, self.predictions, labels=[0, 1])

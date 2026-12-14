import json
import numpy as np

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

# https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
from sklearn.feature_extraction.text import TfidfVectorizer
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
from sklearn.linear_model import LogisticRegression


ROWS = 50000
REVIEW_FILE = "Health_and_Personal_Care.jsonl"


class SentimentClassifier:
    def __init__(self, seed=0, positive_threshold=0.60):
        if not 0 < positive_threshold < 1:
            raise ValueError("positive_threshold must be between 0 and 1")
        self.seed = seed
        self.positive_threshold = positive_threshold
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.grid_search = None
        self.report = None
        self.score = 0
        self.predictions = None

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
            "tfidf__ngram_range": [(1, 2), (1, 3)],
            "tfidf__min_df": [5],
            "tfidf__sublinear_tf": [True],
            "classifier__C": [1.0, 4.0],
            "classifier__class_weight": [None, "balanced"]
        }

        self.grid_search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=StratifiedKFold(
                n_splits=3, shuffle=True, random_state=self.seed
            ),
            n_jobs=2,
            pre_dispatch=2,
            verbose=2,
            refit=True,
            error_score="raise"
        )
        self.grid_search.fit(self.X_train, self.y_train)
        positive_index = list(self.grid_search.classes_).index(1)
        positive_scores = self.grid_search.predict_proba(self.X_test)[:, positive_index]
        self.predictions = (positive_scores >= self.positive_threshold).astype(int)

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
        return confusion_matrix(self.y_test, self.predictions, labels=[0, 1], normalize='true') * 100
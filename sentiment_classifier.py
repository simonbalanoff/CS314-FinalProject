import json
import numpy as np

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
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
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        self.grid_search = None
        self.report = None
        self.score = 0
        self.predictions = None
        self.threshold = None
        self.validation_macro_f1_at_default = None
        self.validation_macro_f1_at_threshold = None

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
        
        X_train, self.X_test, y_train, self.y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=self.seed,
            stratify=y
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train, y_train,
            test_size=0.25,
            random_state=self.seed,
            stratify=y_train
        )

        print(f"Reviews loaded: {len(y)}")
        print(f"Positive reviews: {(y == 1).sum()}")
        print(f"Negative reviews: {(y == 0).sum()}")

    def runClassifier(
        self,
        sample_proportion=1.0,
        threshold=None,
        use_test=False,
        param_grid=None,
        cv=3,
        n_jobs=-1
    ):
        if self.X_train is None:
            self.loadReviews()
            
        if not 0 < sample_proportion <= 1:
            raise ValueError("Invalid sample proportion")

        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")
        
        if sample_proportion < 1.0:
            X_train, _, y_train, _ = train_test_split(
                self.X_train,
                self.y_train,
                train_size=sample_proportion,
                random_state=self.seed,
                stratify=self.y_train
            )
        else:
            X_train = self.X_train
            y_train = self.y_train

        if use_test:
            X_eval = self.X_test
            y_eval = self.y_test
        else:
            X_eval = self.X_val
            y_eval = self.y_val

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(
                random_state=self.seed,
                max_iter=1000
            ))
        ])
        if param_grid is None:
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
                n_splits=cv, shuffle=True, random_state=self.seed
            ),
            n_jobs=n_jobs,
            refit=True,
            error_score="raise"
        )
        self.grid_search.fit(X_train, y_train)
        validation_probabilities = self.grid_search.predict_proba(
            self.X_val
        )[:, 1]
        self.validation_macro_f1_at_default = f1_score(
            self.y_val, validation_probabilities >= 0.5,
            average="macro", zero_division=0
        )
        if threshold is None:
            thresholds = sorted(
                np.linspace(0.1, 0.9, 81), 
                key=lambda t: abs(t - 0.5)
            )
            threshold = max(thresholds, key=lambda t: f1_score(
                self.y_val, validation_probabilities >= t,
                average="macro", zero_division=0
            ))
        self.threshold = float(threshold)
        self.validation_macro_f1_at_threshold = f1_score(
            self.y_val, validation_probabilities >= self.threshold,
            average="macro", zero_division=0
        )
        probabilities = self.grid_search.predict_proba(X_eval)[:, 1]
        self.predictions = (probabilities >= self.threshold).astype(int)
        
        self.report = classification_report(
            y_eval,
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
    
    def getConfusionMatrix(self, use_test=False):
        y_eval = self.y_test if use_test else self.y_val
        return confusion_matrix(y_eval, self.predictions, labels=[0,1])

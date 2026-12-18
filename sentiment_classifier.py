import json
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

# https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
from sklearn.feature_extraction.text import TfidfVectorizer
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
from sklearn.linear_model import LogisticRegression


SAMPLE_SIZE = None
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
            for line in fp:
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

        X = np.array(reviews, dtype=object)
        y = np.array(labels)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=self.seed,
            stratify=y
        )
        
        if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(self.X_train):
            self.X_train, _, self.y_train, _ = train_test_split(
                self.X_train,
                self.y_train,
                train_size=SAMPLE_SIZE,
                random_state=self.seed,
                stratify=self.y_train
            )
        
        print(f"Reviews loaded: {len(y)}")
        print(f"Positive reviews: {(y == 1).sum()}")
        print(f"Negative reviews: {(y == 0).sum()}")
        print(f"Training reviews: {len(self.y_train)}")
        print(f"Testing reviews: {len(self.y_test)}")

    def runClassifier(self):
        if self.X_train is None:
            self.loadReviews()
            
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(dtype=np.float32)),
            ("classifier", LogisticRegression(
                random_state=self.seed,
                max_iter=1000,
                solver="liblinear"
            ))
        ], memory="./pipeline_cache")
        
        param_grid = {
            "tfidf__ngram_range": [(1, 3)],
            "tfidf__min_df": [1, 2, 3],
            "tfidf__sublinear_tf": [True],
            "classifier__C": [10.0, 20.0, 30.0, 40.0],
            "classifier__class_weight": ["balanced"]
        }

        self.grid_search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=StratifiedKFold(
                n_splits=3, 
                shuffle=True, 
                random_state=self.seed
            ),
            n_jobs=5,
            pre_dispatch=5,
            verbose=2,
            refit=True,
            error_score="raise"
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train, self.y_train,
            test_size=0.1,
            random_state=self.seed,
            stratify=self.y_train
        )
        
        self.grid_search.fit(X_train, y_train)
        
        positive_index = list(self.grid_search.classes_).index(1)
        validation_scores = self.grid_search.predict_proba(X_val)[:, positive_index]
        
        best_f1 = 0
        
        for threshold in np.arange(0.2, 0.81, 0.01):
            predictions = (validation_scores >= threshold).astype(int)
            score = f1_score(y_val, predictions, average="macro")
            
            if score > best_f1:
                best_f1 = score
                self.positive_threshold = threshold
                
        print(f"Best threshold: {self.positive_threshold:.2f}")
        print(f"Validation Macro F1: {best_f1:.4f}")
        
        self.grid_search.best_estimator_.fit(self.X_train, self.y_train)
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
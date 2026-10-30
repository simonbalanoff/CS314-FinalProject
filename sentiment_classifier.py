import json
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
from sklearn.feature_extraction.text import TfidfVectorizer
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
from sklearn.linear_model import LogisticRegression


ROWS = 100000
REVIEW_FILE = "Health_and_Personal_Care.jsonl"
META_FILE = "meta_Health_and_Personal_Care.jsonl"


class SentimentClassifier:
    def __init__(self, seed=0):
        self.seed = seed
        
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        self.model = None
        self.vectorizer = None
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

                review_text = row_data.get("text", "")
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
        c=1.0, 
        sample_proportion=1.0, 
        class_weight=None,
        max_features=None,
        ngram_range=(1,1),
        min_df=1,
        threshold=0.5,
        use_test=False
    ):
        if self.X_train is None:
            self.loadReviews()
            
        if not 0 < sample_proportion <= 1:
            raise ValueError("Invalid sample proportion")

        if not 0 <= threshold <= 1:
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

        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df
        )
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_eval_tfidf = self.vectorizer.transform(X_eval)

        self.model = LogisticRegression(
            C=c,
            random_state=self.seed,
            class_weight=class_weight,
            max_iter=1000
        )
        self.model.fit(X_train_tfidf, y_train)
    
        probabilities = self.model.predict_proba(X_eval_tfidf)[:, 1]
        self.predictions = (probabilities >= threshold).astype(int)
        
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
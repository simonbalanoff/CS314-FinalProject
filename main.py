import json
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

ROWS = 500
REVIEW_FILE = "Health_and_Personal_Care.jsonl"
META_FILE = "meta_Health_and_Personal_Care.jsonl"

class SentimentClassifier:
    def __init__(self):
        self.texts = []
        self.labels = []
        self.y = None
        
        self.tfidf_matrix = None

    def loadReviews(self):
        with open(REVIEW_FILE, 'r') as fp:
            for current_row, line in enumerate(fp):
                if current_row >= ROWS:
                    break
                row_data = json.loads(line.strip())
                
                review_text = row_data.get("text", "")
                rating = row_data.get("rating", None)
                
                if rating > 3.0:
                    self.texts.append(review_text)
                    self.labels.append(1)
                elif rating < 3.0:
                    self.texts.append(review_text)
                    self.labels.append(0)
        self.y = np.array(self.labels)
    
    def loadMeta(self):
        with open(META_FILE, 'r') as fp:
            for line in fp:
                row_data = json.loads(line.strip())
                # TODO: read in meta data
            
    def generateTfidf(self):
        if not self.texts:
            self.loadReviews()
            
        vectorizer = TfidfVectorizer()
        self.tfidf_matrix = vectorizer.fit_transform(self.texts)
        
    def __str__(self):
        if self.y is None:
            return "Sentiment Classifier\n--------------------\nNo data loaded yet."

        positive_reviews = (self.y == 1).sum()
        negative_reviews = (self.y == 0).sum()
        tfidf_status = "Ready" if self.tfidf_matrix is not None else "Not generated"

        return (
            "Sentiment Classifier\n"
            "--------------------\n"
            f"Reviews loaded : {len(self.y)}/{ROWS}\n"
            f"Positive       : {positive_reviews}\n"
            f"Negative       : {negative_reviews}\n"
            f"TF-IDF         : {tfidf_status}"
        )

def runClassifier():
    data = SentimentClassifier()
    data.generateTfidf()
    print(data)

if __name__ == "__main__":
    runClassifier()
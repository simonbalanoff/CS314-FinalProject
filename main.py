import json
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

ROWS = 500

file = "Health_and_Personal_Care.jsonl"
texts = []
labels = []

with open(file, 'r') as fp:
    for current_row, line in enumerate(fp):
        if current_row >= ROWS:
            break
        row_data = json.loads(line.strip())
        
        review_text = row_data.get("text", "")
        rating = row_data.get("rating", None)
        
        if rating > 3.0:
            texts.append(review_text)
            labels.append(1)
        elif rating < 3.0:
            texts.append(review_text)
            labels.append(0)
        
y = np.array(labels)

print(f"Loaded {len(y)}/{ROWS} valid rows.")
positive_reviews = (y == 1).sum()
negative_reviews = (y == 0).sum()

print(f"Positive reviews: {positive_reviews}")
print(f"Negative reviews: {negative_reviews}")
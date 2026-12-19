# Amazon Review Sentiment Classification

*Simon Balanoff and Milo Skudlarczyk*

## Introduction and Objectives

For this project, we trained a sentiment classifier using the Health_and_Personal_Care subset of the [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/). Our objective was to predict whether a review showed positive or negative sentiment based on its title and body.

To do this, we labeled 4 and 5 star reviews as positive (1), and 1 and 2 star reviews as negative (0). We excluded 3 star reviews because they are neutral, making them more difficult to assign than others.

Our goal was to find different approaches to text classification, see the effects of hyperparameter tuning, and create a model that can accurately classify both positive and negative reviews. Due to the dataset containing many more positive reviews than negative reviews, we chose to prioritize macro F1 as our primary metric rather than solely relying on accuracy.

## Dataset Description and Preprocessing

After excluding 3 star reviews, our dataset contained 457,172 reviews, with 358,713 positive reviews and 98,459 negative reviews. This class imbalance was important to take into consideration when designing our model.

For our logistic regression model, we combined the title and body of each of the reviews into a single input. This allowed our model to learn from both, while only needing to have one text input.

We then split the dataset into an 80/20 training and testing split using stratification to account for the class imbalance and a fixed seed for reproducibility. This resulted in 365,737 training reviews and 91,435 testing reviews. While testing, we also used stratified subsets of the training data to reduce runtime, however our final model was trained using the entire training set.

To convert the text into features, we used TF-IDF vectorization. TF-IDF scores how important a word is to a specific piece of text relative to the whole collection. Stated simply, words that show up a lot in one document but rarely across all documents get a higher weight, while filler words get put way down.

We also incorporated unigrams, bigrams, and trigrams. This is especially useful for solving our false-positive and false-negative issues. For example: a review could say "not very good", but the TF-IDF would only read "not", "very", and "good", separately (in the case of unigrams).

Finally, we used TF-IDF within a scikit-learn pipeline with our logistic regression classifier. This helped us make sure that the term weights were learned only from the correct training data during cross-validation, which ensured that we didn't have any leakage while preprocessing.

## Model Implementation

### Model Selection and Methodology

We chose to use logistic regression for our classifier because it works well with a lot of sparse data, which is what the TF-IDF produces. Logisitc regression also lets us look at the coefficients for each feature, which helps us understand which words influence the model.

Due to the massive class imbalance in our dataset we chose to use balanced class weights. We did this so that the negative reviews get a higher weight during training because they appear less often.

### Hyperparameter Tuning

In our experiments, we tested different n-gram ranges, class weights, regularization strengths, and minimum document frequencies.

For our final model, we really honed in on two main hyperparameters:

* __C__: We tested values of 10, 20, 30, and 40 to see if reducing strength of regularization would help.
* __Minimum Document Frequency (min-df)__: We tested values of 1, 2, and 3 to see whether removing less frequently used words would help.

We used GridSearchCV with 3 fold stratified cross-validation and macro F1 as our primary scoring metric. 12 combinations across 3 folds resulted in 36 total fits.

### Classification Threshold

Another area we spent a lot of time on was classification threshold. By default, logistic regression uses a threshold of 0.50 to determine whether a review is positive or negative. This is not something we realized at first, but once we started adjusting it, it made a major difference.

Before doing our grid search, we set aside 10% of the training data as a separate validation set. We used this set to determine the optimal classification threshold without directly using the test data.

We tested thresholds between 0.20 and 0.80 in increments of 0.01 to find which resulted in the highest macro F1 score. Once we determined our best hyperparameters and classification threshold, we retrained the model using the entire training set.


### Model Training


```python
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SEED = 0
SAMPLE_SIZE = None
REVIEW_FILE = "Health_and_Personal_Care.jsonl"

reviews = []
labels = []

with open(REVIEW_FILE, "r") as fp:
    for line in fp:
        row_data = json.loads(line.strip())

        review_title = row_data.get("title") or ""
        review_body = row_data.get("text") or ""
        review_text = f"{review_title}\n{review_body}".strip()
        rating = row_data.get("rating")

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)

if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(X_train):
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train,
        train_size=SAMPLE_SIZE,
        random_state=SEED,
        stratify=y_train
    )

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(dtype=np.float32)),
    ("classifier", LogisticRegression(
        random_state=SEED,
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

grid_search = GridSearchCV(
    pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED
    ),
    n_jobs=5,
    pre_dispatch=5,
    verbose=1,
    refit=True,
    error_score="raise"
)

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train,
    test_size=0.1,
    random_state=SEED,
    stratify=y_train
)

grid_search.fit(X_fit, y_fit)

validation_scores = grid_search.predict_proba(X_val)[:, 1]

best_f1 = 0
positive_threshold = 0.5

for threshold in np.arange(0.2, 0.81, 0.01):
    score = f1_score(
        y_val, 
        (validation_scores >= threshold).astype(int), 
        average="macro"
    )

    if score > best_f1:
        best_f1 = score
        positive_threshold = threshold

model = grid_search.best_estimator_
model.fit(X_train, y_train)

positive_scores = model.predict_proba(X_test)[:, 1]
predictions = (positive_scores >= positive_threshold).astype(int)

results = pd.DataFrame(grid_search.cv_results_)

report = classification_report(
    y_test,
    predictions,
    digits=4,
    target_names=["Negative", "Positive"],
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1],
    normalize="true"
) * 100

feature_names = model.named_steps["tfidf"].get_feature_names_out()
coefficients = model.named_steps["classifier"].coef_[0]

false_positives = (y_test == 0) & (predictions == 1)
false_negatives = (y_test == 1) & (predictions == 0)
```

    Fitting 3 folds for each of 12 candidates, totalling 36 fits


## Exploratory Data Analysis

In order to improve the performance of our model we looked at a couple different metrics and characteristics of our dataset. A few things we looked at were the number of positive and negative reviews and the average review length for each class.


```python
class_counts = pd.Series(y).value_counts().sort_index()

plt.bar(["Negative", "Positive"], class_counts, color=["firebrick", "seagreen"])

for i, count in enumerate(class_counts):
    plt.text(i, count, f"{count / len(y):.2%}", ha="center", va="bottom")

plt.ylabel("Number of Reviews")
plt.title("Review Class Distribution")
plt.ylim(0, max(class_counts) * 1.1)
plt.show()

review_lengths = np.array([len(review.split()) for review in X])

print(f"Average negative review length: {review_lengths[y == 0].mean():.2f} words")
print(f"Average positive review length: {review_lengths[y == 1].mean():.2f} words")
```


    
![png](Final_Writeup_files/Final_Writeup_7_0.png)
    


    Average negative review length: 40.22 words
    Average positive review length: 38.36 words


We can see that 78.46% of reviews are positive and only 21.54% are negative. This means our model could potentially get an accuracy of 78.46% just by classifying every review as positive. This instantly showed us that we needed to focus on preventing false-positives and prioritize macro F1. We also found that negative reviews are slightly longer at an average of 40.22 words compared to 38.36 words for positive reviews, however it is pretty negligible.

## Experimental Results

### Early Experiments

While developing our model we experimented with many different training set sizes, regularization strengths, n-gram ranges, class weights, and classification thresholds.

| Experiment | Dataset | CV Macro F1 | Test Accuracy | Test Macro F1 |
| --- | --- | --- | --- | --- |
| Initial model | First 50k rows | 0.8201 | 0.9090 | 0.8110 |
| Tuned model | First 50k rows | 0.9082 | 0.9328 | 0.8935 |
| Initial full dataset model | Full | 0.9441 | 0.9519 | 0.9326 |
| Improved hyperparameters and threshold | 100k | 0.9374 | 0.9602 | 0.9410 |
| Final model | Full | 0.9472 | 0.9660 | 0.9498 |

Throughout our experiments we saw considerable improvements as we played with the hyperparameters, increased training size, and optimized our classification threshold. One of our more interesting finds is that our tuned model that was trained on only 100k reviews actually outperformed our initial model trained on the entire training set. This showed the importance of hyperparameter tuning and threshold optimization.

Our first two experiments used a smaller dataset with a different train/test split, so their results aren't directly comparable to our later experiments.

### Hyperparameter Results


```python
c_values = [10, 20, 30, 40]
min_df_values = [1, 2, 3]

scores = np.zeros((3, 4))

for i, min_df in enumerate(min_df_values):
    for j, c in enumerate(c_values):
        scores[i, j] = results[
            (results["param_classifier__C"] == c) &
            (results["param_tfidf__min_df"] == min_df)
        ]["mean_test_score"].iloc[0]

plt.figure(figsize=(8, 4))
plt.imshow(scores, cmap="RdYlGn", aspect="auto", alpha=0.8)
plt.colorbar(label="Macro F1")

plt.xticks(range(4), c_values)
plt.yticks(range(3), min_df_values)

for i in range(3):
    for j in range(4):
        plt.text(j, i, f"{scores[i, j]:.4f}", ha="center", va="center")

plt.xlabel("C")
plt.ylabel("Minimum Document Frequency")
plt.title("Hyperparameter Tuning Results")
plt.show()
```


    
![png](Final_Writeup_files/Final_Writeup_11_0.png)
    


Using GridSearchCV, we found that increasing C generally improved our macro F1 score. However, the improvements became much less noticeable after reaching a C value of 20. We also found that a min-df of 2 performed generally better at higher values of C. This tells us that removing words and phrases that only appeared once helped to reduce noise.

Our best combination was a C value of 40 and a min-df of 2, resulting in a CV macro F1 score of 0.9472.

### Classification Threshold Results


```python
thresholds = np.arange(0.2, 0.81, 0.01)

scores = [
    f1_score(
        y_val,
        (validation_scores >= threshold).astype(int),
        average="macro"
    )
    for threshold in thresholds
]

plt.figure(figsize=(8, 4))
plt.plot(thresholds, scores, color="steelblue")
plt.axvline(0.5, color="gray", linestyle="--", label="Default (0.50)")
plt.scatter(
    positive_threshold,
    best_f1,
    color="seagreen",
    label=f"Best ({positive_threshold:.2f})",
    zorder=3
)

plt.xlabel("Classification Threshold")
plt.ylabel("Macro F1")
plt.title("Classification Threshold Results")
plt.legend()
plt.tight_layout()
plt.show()
```


    
![png](Final_Writeup_files/Final_Writeup_14_0.png)
    


After tuning our hyperparameters, we found that a classification threshold of 0.45 gave us the highest validation macro F1 score of 0.9476. This was slightly lower than the default threshold of 0.50, meaning we were making it so that our model had to be more confident before classifying a review as negative.

### Final Model Performance

After finding our best hyperparameters and classification threshold, we retrained the model using the entire training set.


```python
print(report)

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Negative", "Positive"]
).plot(cmap="Blues", values_format=".2f")

plt.title("Test Confusion Matrix (%)")
plt.show()
```

                  precision    recall  f1-score   support
    
        Negative     0.9177    0.9249    0.9213     19692
        Positive     0.9793    0.9772    0.9783     71743
    
        accuracy                         0.9660     91435
       macro avg     0.9485    0.9511    0.9498     91435
    weighted avg     0.9661    0.9660    0.9660     91435
    



    
![png](Final_Writeup_files/Final_Writeup_17_1.png)
    


Our final model achieved an accuracy of 96.60% and a macro F1 score of 0.9498. We can see from the confusion matrix that our model correctly classified 92.49% of negative reviews and 97.72% of positive reviews.

While our model still performed better for positive reviews, we were still able to get an F1 score of 0.9213 for negative reviews and 0.9783 for positive reviews. This was especially important with the class imbalance in our dataset.

### Baseline Comparison

To see how well our model performed we compared our results against the basic and advanced baselines provided to us.

| Metric | Basic Baseline | Advanced Baseline | Our Model |
| --- | --- | --- | --- |
| Accuracy | 0.9282 | 0.9651 | 0.9660 |
| Macro F1 | 0.8909 | 0.9479 | 0.9498 |
| Negative Precision | 0.8591 | 0.9298 | 0.9177 |
| Negative Recall | 0.7972 | 0.9063 | 0.9249 | 
| Negative F1 | 0.8270 | 0.9179 | 0.9213 |
| Positive Precision | 0.9454 | 0.9745 | 0.9793 |
| Positive Recall | 0.9641 | 0.9812 | 0.9772 |
| Positive F1 | 0.9547 | 0.9778 | 0.9783 |

Our model performed better in both accuracy and macro F1, beating accuracy by 0.09 percentage points and macro F1 by 0.19 percentage points. We also exceeded the advanced baseline's F1 scores for both positive and negative reviews.

We noticed our model had a higher recall but lower precision for negative reviews compared to the advanced baseline. This means that while our model correctly identified a larger portion of negative reviews, it also incorrectly classified more positive reviews as negative.

### Feature Importance

One of the many benefits to logistic regression is that we can see the coefficients of features. We looked at the top 15 words and phrases that are correlated with the most positive and most negative coefficients.


```python
negative_indices = np.argsort(coefficients)[:15]
positive_indices = np.argsort(coefficients)[-15:]

indices = np.concatenate([negative_indices, positive_indices])

plt.figure(figsize=(10, 9))
plt.barh(
    feature_names[indices],
    coefficients[indices],
    color=["firebrick"] * 15 + ["seagreen"] * 15
)

plt.axvline(0, color="black")
plt.xlabel("Logistic Regression Coefficient")
plt.title("Most Influential Features")
plt.tight_layout()
plt.show()
```


    
![png](Final_Writeup_files/Final_Writeup_22_0.png)
    


Most of these are what we expected. Words like "great", "perfect", and "love" were right at the top, meaning they were strongly associated with positive reviews, while words like "horrible", "terrible", and "disappointed" were associated with negative reviews. Something that we found interesting was how "not" had a negative coefficient and "not bad" had a positive coefficient. This shows that incorporating bigrams massively helped solve our issue with context.

### Error Analysis

To better understand the limitations of our model, we looked at a few reviews that were classified as false-positives and false-negatives.


```python
false_positives = (y_test == 0) & (predictions == 1)
false_negatives = (y_test == 1) & (predictions == 0)

fp_count = false_positives.sum()
fn_count = false_negatives.sum()

fp_rate = fp_count / (y_test == 0).sum() * 100
fn_rate = fn_count / (y_test == 1).sum() * 100

print(f"Total misclassified reviews: {fp_count + fn_count:,}")
print(f"False positives: {fp_count:,} ({fp_rate:.2f}%)")
print(f"False negatives: {fn_count:,} ({fn_rate:.2f}%)")

print("\nFalse Positive Examples")
print("-" * 50)

for i, review in enumerate(X_test[false_positives][:3]):
    probability = positive_scores[false_positives][i]
    print(f"\nReview {i + 1} (Positive probability: {probability:.2%})")
    print(review)

print("\nFalse Negative Examples")
print("-" * 50)

for i, review in enumerate(X_test[false_negatives][:3]):
    probability = positive_scores[false_negatives][i]
    print(f"\nReview {i + 1} (Positive probability: {probability:.2%})")
    print(review)
```

    Total misclassified reviews: 3,112
    False positives: 1,479 (7.51%)
    False negatives: 1,633 (2.28%)
    
    False Positive Examples
    --------------------------------------------------
    
    Review 1 (Positive probability: 85.24%)
    I like the size
    I like the size, however, the lenses lack sharpness of vision and regardless of how much one cleans them, they remain foggy.
    
    Review 2 (Positive probability: 88.27%)
    Natural soak... GO 4 IT!!!
    From spouse of account holder<br />This is not my favorite of the salts I have used. I found this product messy.  Now... It does seem to have more ingredients than other salts. The scent is more of an herbal aroma. Great if you like more of an earthy smell.<br />Good idea but glad I took a chance and tried the product.
    
    Review 3 (Positive probability: 87.81%)
    Gums still bleeding
    I have been using this once daily now every day for six weeks.  I put a small amount on my finger and massage it into the area of my gums that bleed occasionally.  After using this for six weeks that area is still bleeding.  But, I also twice a week am using a dental brush that you massage through your teeth to clean the gums and this brush may be causing the bleeding?  I do not notice blood other days on my toothbrush, so it may be helping, but some days I still have bleeding.
    
    False Negative Examples
    --------------------------------------------------
    
    Review 1 (Positive probability: 14.52%)
    Kills instantly and not toxic to pets.
    Extremely efficient.  Killed hornets instantly and wiped out the entire nest.  Doesn't spray the 15 feet they say but when it makes contact, it's deadly.
    
    Review 2 (Positive probability: 29.05%)
    It's decent  but has wrong information
    Didn't know that  it mostly  just changes to like two different greens like twenty times  and then  any the end it's has  an orange
    
    Review 3 (Positive probability: 23.24%)
    Would Buy Again
    The middle finger one is too small for me and constricts bloodflow


After looking at some of these reviews we noticed that a lot of them contained a mix of negative and positive sentiment. For example, one false-positive was titled "I like the size," but then the rest of the review complained about the quality. We also noticed certain words can have different associations depending on the product. One of our false negatives described a product that killed hornets. While the reviewer was happy with the product, the negative sounding language may have influenced our prediction.

## Conclusion

Throughout this project we learned how much of a difference data preprocessing, hyperparameter tuning, and classification threshold optimization can make on the performance of a model. We started with a very basic logistic regression classifier and gradually improved it through experimentation. Our final model achieved an accuracy of 96.60% and a macro F1 score of 0.9498, surpassing both of the provided baselines.

One of the most interesting things we took away from this project was that we did not necessarily need a more complex classifier to get better results. Instead, it was way more impactful to have a better understanding of the dataset, account for the class imbalance, and make small adjustments to our model.

We know our model has some limitations, particularly when dealing with context and mixed sentiment, but we are very happy with our results. Overall, this project gave us a much better understanding of the process of developing, tuning, and evaluating a machine learning model beyond just training it and looking at its accuracy.


```python

```


import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

from src.preprocessing import clean_text


# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("dataset/IMDB Dataset.csv")

X = df["review"]
y = df["sentiment"]


# 2. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# 3. Create machine learning models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Multinomial Naive Bayes": MultinomialNB()
}

results = {}
trained_models = {}


# 4. Train and evaluate each model
for name, classifier in models.items():

    print("\nTraining", name, "...")

    # Create TF-IDF and model pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            max_features=5000
        )),
        ("classifier", classifier)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test reviews
    predictions = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="positive"
    )
    recall = recall_score(
        y_test, predictions, pos_label="positive"
    )
    f1 = f1_score(
        y_test, predictions, pos_label="positive"
    )

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }

    trained_models[name] = pipeline

    print(name, "evaluation completed!")


# 5. Display model comparison
print("\nMODEL COMPARISON:")

results_df = pd.DataFrame(results).T

print(results_df.round(4))


# 6. Select the best model using F1-score
best_model_name = max(
    results,
    key=lambda name: results[name]["F1-Score"]
)

best_model = trained_models[best_model_name]

print("\nBEST MODEL:", best_model_name)


# 7. Save model and evaluation results
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/sentiment_model.joblib")

results_df.to_csv("models/model_metrics.csv")


# 8. Generate confusion matrix for best model
best_predictions = best_model.predict(X_test)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    labels=["negative", "positive"],
    display_labels=["Negative", "Positive"],
    cmap="Blues"
)

plt.title("Confusion Matrix - " + best_model_name)
plt.tight_layout()

plt.savefig("models/confusion_matrix.png")
plt.show()


print("\nPROJECT TRAINING COMPLETED!")
print("Best model saved successfully!")
print("Model location: models/sentiment_model.joblib")

# 🎬 SentimentIQ – Movie & Product Review Sentiment Classifier

## 📌 Project Overview

SentimentIQ is a Machine Learning-based web application that analyzes movie and product reviews and predicts whether the given review expresses a **Positive** or **Negative** sentiment.

The project uses Natural Language Processing (NLP) techniques and Machine Learning classification algorithms to understand customer opinions.

## ✨ Features

- Sentiment prediction for movie and product reviews.
- Text preprocessing using NLTK.
- TF-IDF text vectorization.
- Logistic Regression classification.
- Multinomial Naive Bayes comparison.
- Interactive Streamlit web interface.
- Prediction confidence display.
- Model performance evaluation.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Multinomial Naive Bayes
- Streamlit

## 📊 Dataset

- Dataset: IMDb Movie Reviews Dataset
- Total Reviews: 50,000
- Training Samples: 40,000
- Testing Samples: 10,000
- Positive Reviews: 25,000
- Negative Reviews: 25,000

## 🤖 Model Performance

Two Machine Learning algorithms were evaluated.

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 89.10% |
| Multinomial Naive Bayes | 85.59% |

**Selected Model:** Logistic Regression

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Movie-Review-Sentiment-Classifier
```

### 3. Install dependencies

```bash
pip install pandas numpy nltk scikit-learn streamlit
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🖥️ Application

Enter any movie or product review and click **Analyze Sentiment** to receive a prediction.

## 🎯 Learning Outcomes

- Understanding Natural Language Processing.
- Implementing text preprocessing techniques.
- Applying TF-IDF vectorization.
- Training and evaluating classification models.
- Comparing Machine Learning algorithms.
- Developing interactive ML applications using Streamlit.

## 👩‍💻 Author

Developed as a Machine Learning project.

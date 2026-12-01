
import streamlit as st
import joblib

# Import preprocessing module for saved model compatibility
from src.preprocessing import clean_text


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SentimentIQ | Review Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/sentiment_model.joblib")


model = load_model()


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #f5f6fc;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

/* HERO SECTION */

.hero {
    background: linear-gradient(120deg, #25145c, #5633a5, #7656d6);
    padding: 45px;
    border-radius: 22px;
    color: white;
    margin-bottom: 35px;
    box-shadow: 0 12px 35px rgba(64,42,130,0.18);
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 8px 15px;
    border-radius: 30px;
    font-size: 12px;
    letter-spacing: 1px;
    font-weight: 700;
    color: white;
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
    margin: 20px 0 12px 0;
}

.hero p {
    color: #e5ddff;
    font-size: 16px;
    line-height: 1.7;
    margin-bottom: 0;
}

/* SECTION HEADINGS */

.section-title {
    font-size: 24px;
    font-weight: 800;
    color: #201744;
    margin-top: 32px;
    margin-bottom: 7px;
}

.section-subtitle {
    color: #77738b;
    font-size: 14px;
    margin-bottom: 20px;
}

/* METRIC CARDS */

.metric-card {
    background: white;
    border: 1px solid #e9e5f3;
    padding: 23px;
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(31,22,66,0.04);
    min-height: 110px;
}

.metric-label {
    color: #77738b;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #38236f;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

/* INPUT AREA */

div[data-testid="stTextArea"] label {
    color: #302452 !important;
    font-weight: 700 !important;
    font-size: 15px !important;
}

div[data-testid="stTextArea"] textarea {
    background: #ffffff !important;
    border: 1px solid #d8d0eb !important;
    border-radius: 13px !important;
    color: #242039 !important;
    font-size: 15px !important;
    padding: 16px !important;
}

div[data-testid="stTextArea"] textarea::placeholder {
    color: #9993aa !important;
    opacity: 1 !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border: 1px solid #7656d6 !important;
    box-shadow: 0 0 0 2px rgba(118,86,214,0.12) !important;
}

/* BUTTON */

.stFormSubmitButton > button {
    background: linear-gradient(100deg, #5936b0, #805ee0) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px 24px !important;
    font-weight: 700 !important;
    min-height: 50px;
    transition: 0.2s ease;
}

.stFormSubmitButton > button:hover {
    box-shadow: 0 6px 18px rgba(89,54,176,0.25);
    transform: translateY(-2px);
}

/* RESULT CARDS */

.result-card {
    padding: 27px;
    border-radius: 17px;
    margin: 15px 0;
}

.positive {
    background: #e8f8ef;
    border: 1px solid #a9e8c2;
}

.negative {
    background: #fff0f0;
    border: 1px solid #f3b9b9;
}

.result-heading {
    font-size: 26px;
    font-weight: 800;
    margin-bottom: 8px;
}

.positive .result-heading {
    color: #13834b;
}

.negative .result-heading {
    color: #c13c46;
}

.result-description {
    color: #625e70;
    font-size: 14px;
    line-height: 1.6;
}

/* INFORMATION CARDS */

.info-card {
    background: white;
    border: 1px solid #e9e5f3;
    padding: 25px;
    border-radius: 16px;
    min-height: 230px;
    box-shadow: 0 4px 14px rgba(31,22,66,0.04);
}

.info-card h3 {
    color: #38236f;
    font-size: 19px;
    margin-bottom: 18px;
}

.info-card p {
    color: #625e70;
    font-size: 14px;
    margin: 11px 0;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #89849b;
    font-size: 13px;
    padding: 35px 0 10px 0;
}

</style>
""")


# ==========================================
# 4. HERO SECTION
# ==========================================

st.html("""
<div class="hero">

    <span class="hero-tag">
        ✦ MACHINE LEARNING PROJECT
    </span>

    <h1>🎬 SentimentIQ</h1>

    <p>
        Understand what people feel.
        Analyze movie and product reviews using
        Natural Language Processing and Machine Learning.
    </p>

</div>
""")


# ==========================================
# 5. MODEL PERFORMANCE
# ==========================================

st.html("""
<div class="section-title">
    Model Performance
</div>

<div class="section-subtitle">
    Evaluation results of our selected Logistic Regression model.
</div>
""")

col1, col2, col3, col4 = st.columns(4)

metrics = [
    (col1, "Accuracy", "89.10%"),
    (col2, "Precision", "88.51%"),
    (col3, "Recall", "89.86%"),
    (col4, "F1-Score", "89.18%")
]

for column, label, value in metrics:

    with column:

        st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                {label}
            </div>

            <div class="metric-value">
                {value}
            </div>

        </div>
        """)


# ==========================================
# 6. REVIEW INPUT SECTION
# ==========================================

st.html("""
<div class="section-title">
    Analyze a Review
</div>

<div class="section-subtitle">
    Enter your review below and let our machine learning model
    analyze its sentiment.
</div>
""")

with st.form("sentiment_form"):

    review = st.text_area(
        "Your Review",
        placeholder="Example: This movie was absolutely amazing! The acting and storyline were fantastic...",
        height=160,
        max_chars=10000
    )

    submitted = st.form_submit_button(
        "✨  Analyze Sentiment",
        use_container_width=True
    )


# ==========================================
# 7. PREDICTION SECTION
# ==========================================

if submitted:

    if not review.strip():

        st.warning("Please enter a review before analyzing.")

    else:

        prediction = model.predict([review])[0]

        probabilities = model.predict_proba([review])[0]

        predicted_index = list(model.classes_).index(prediction)

        confidence = probabilities[predicted_index] * 100

        st.html("""
        <div class="section-title">
            Analysis Result
        </div>
        """)

        if prediction == "positive":

            st.html("""
            <div class="result-card positive">

                <div class="result-heading">
                    😊 Positive Sentiment
                </div>

                <div class="result-description">
                    This review expresses a positive opinion.
                    The model identified favorable sentiment in the text.
                </div>

            </div>
            """)

        else:

            st.html("""
            <div class="result-card negative">

                <div class="result-heading">
                    😞 Negative Sentiment
                </div>

                <div class="result-description">
                    This review expresses a negative opinion.
                    The model identified unfavorable sentiment in the text.
                </div>

            </div>
            """)

        st.markdown("### Prediction Confidence")

        st.progress(
            int(confidence),
            text=f"{confidence:.2f}%"
        )

        st.caption(
            "This represents the model's predicted class probability, "
            "not a guarantee of prediction correctness."
        )


# ==========================================
# 8. ABOUT THE PROJECT
# ==========================================

st.html("""
<div class="section-title">
    About This Project
</div>

<div class="section-subtitle">
    Learn about the technology and machine learning model behind SentimentIQ.
</div>
""")

col1, col2 = st.columns(2)

with col1:

    st.html("""
    <div class="info-card">

        <h3>⚙️ Technology Stack</h3>

        <p>🐍 Python</p>
        <p>🧠 Natural Language Processing</p>
        <p>📊 TF-IDF Vectorization</p>
        <p>🤖 Logistic Regression</p>
        <p>⚡ Scikit-learn</p>
        <p>🌐 Streamlit</p>

    </div>
    """)

with col2:

    st.html("""
    <div class="info-card">

        <h3>📈 Model Information</h3>

        <p>📁 Dataset: IMDb 50K Reviews</p>
        <p>📚 Training samples: 40,000</p>
        <p>🧪 Testing samples: 10,000</p>
        <p>🤖 Selected model: Logistic Regression</p>
        <p>🎯 Classification: Positive / Negative</p>

    </div>
    """)


# ==========================================
# 9. FOOTER
# ==========================================

st.html("""
<div class="footer">

    <strong>SentimentIQ</strong>

    <br><br>

    Movie & Product Review Sentiment Classifier

    <br>

    Built using Python, NLP, Scikit-learn and Streamlit

    <br><br>

    © 2026 SentimentIQ | Machine Learning Project

</div>
""")

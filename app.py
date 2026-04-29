import streamlit as st
import pickle
import re
import nltk
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nltk.corpus import stopwords

# Download stopwords (first run only)
nltk.download('stopwords')

# Load model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))

# ---------------------------
# TEXT CLEANING FUNCTION
# ---------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ---------------------------
# ASPECTS
# ---------------------------
aspects = {
    "Acting 🎭": ["acting", "actor", "performance"],
    "Story 📖": ["story", "plot", "script"],
    "Music 🎵": ["music", "songs", "background"],
    "Direction 🎬": ["director", "direction"]
}

# ---------------------------
# PREDICTION FUNCTION
# ---------------------------
def analyze_review(review):
    cleaned = clean_text(review)
    vec = vectorizer.transform([cleaned])

    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    confidence = max(prob)

    sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"

    # Aspect-wise
    aspect_results = {}
    for aspect, keywords in aspects.items():
        if any(word in cleaned for word in keywords):
            aspect_results[aspect] = sentiment

    return sentiment, confidence, aspect_results, cleaned

# ---------------------------
# UI DESIGN
# ---------------------------
st.set_page_config(page_title="NLP Movie Analyzer", layout="wide")

st.markdown(
    """
    <h1 style='text-align: center; color: #FF4B4B;'>
    🎬 Movie Review Analyzer (ABSA)
    </h1>
    <p style='text-align: center;'>
    Analyze sentiments & aspects like Acting, Story, Music & Direction
    </p>
    """,
    unsafe_allow_html=True
)

# Input
review = st.text_area("✍ Enter your movie review:", height=150)

if st.button("🔍 Analyze Review"):
    if review.strip() == "":
        st.warning("Please enter a review!")
    else:
        sentiment, confidence, aspects_out, cleaned = analyze_review(review)

        col1, col2 = st.columns(2)

        # Overall sentiment
        with col1:
            st.subheader("📊 Overall Sentiment")
            st.success(sentiment)
            st.info(f"Confidence: {confidence:.2f}")

        # Aspect results
        with col2:
            st.subheader("🎯 Aspect-Based Sentiment")
            if aspects_out:
                for asp, val in aspects_out.items():
                    st.write(f"**{asp} → {val}**")
            else:
                st.write("No specific aspects detected")

        # ---------------------------
        # WORD CLOUD
        # ---------------------------
        st.subheader("☁ Word Cloud")

        wc = WordCloud(width=800, height=400, background_color='black').generate(cleaned)

        fig, ax = plt.subplots()
        ax.imshow(wc)
        ax.axis("off")
        st.pyplot(fig)

        # ---------------------------
        # BAR CHART
        # ---------------------------
        st.subheader("📈 Sentiment Confidence Chart")

        labels = ["Negative", "Positive"]
        values = [confidence if sentiment.startswith("Negative") else 1-confidence,
                  confidence if sentiment.startswith("Positive") else 1-confidence]

        fig2, ax2 = plt.subplots()
        ax2.bar(labels, values)
        st.pyplot(fig2)

# Footer
st.markdown("---")
st.markdown("👨‍💻 Built using Streamlit | NLP Project")

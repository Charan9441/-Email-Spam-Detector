import streamlit as st
import joblib
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Page config
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

# Custom CSS for aesthetics
st.markdown("""
<style>
    .stTextArea textarea {
        font-size: 1.1rem;
    }
    .success-box {
        padding: 20px;
        background-color: #d1fae5;
        border-left: 5px solid #10b981;
        color: #065f46;
        border-radius: 5px;
        margin-top: 20px;
    }
    .error-box {
        padding: 20px;
        background-color: #fee2e2;
        border-left: 5px solid #ef4444;
        color: #991b1b;
        border-radius: 5px;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize NLTK
@st.cache_resource
def load_nltk():
    try:
        stop_words = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords')
        stop_words = set(stopwords.words('english'))
    return stop_words, PorterStemmer()

stop_words, stemmer = load_nltk()

# Load Pipeline
@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PIPELINE_PATH = os.path.join(BASE_DIR, 'spam_pipeline.pkl')
    if os.path.exists(PIPELINE_PATH):
        return joblib.load(PIPELINE_PATH)
    return None

pipeline = load_model()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\b\d{7,15}\b', '', text) # phone numbers roughly
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\d+', '', text)
    
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

# UI Elements
st.title("📧 Email Spam Detector")
st.write("Welcome to the AI-powered Spam Detector! Paste your email or SMS message below to check if it's spam or legitimate.")

user_input = st.text_area("Message Content", height=200, placeholder="e.g., Congratulations! You've won a $1,000 gift card...")

if st.button("Check for spam", use_container_width=True):
    if not user_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        if pipeline is None:
            st.error("Model pipeline not loaded! Please run the notebook to train the model first.")
        else:
            with st.spinner("Analyzing message..."):
                cleaned = clean_text(user_input)
                
                pred = pipeline.predict([cleaned])[0]
                prob = pipeline.predict_proba([cleaned])[0][1]
                
                confidence = prob if pred == 1 else 1 - prob
                confidence_pct = round(confidence * 100, 2)
                
                if pred == 1:
                    st.markdown(f"""
                    <div class="error-box">
                        <h3>🚨 SPAM DETECTED</h3>
                        <p>Confidence: <b>{confidence_pct}%</b></p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="success-box">
                        <h3>✅ LEGITIMATE (NOT SPAM)</h3>
                        <p>Confidence: <b>{confidence_pct}%</b></p>
                    </div>
                    """, unsafe_allow_html=True)

st.markdown("---")
st.caption("Powered by Scikit-Learn Logistic Regression & TF-IDF Vectorization.")

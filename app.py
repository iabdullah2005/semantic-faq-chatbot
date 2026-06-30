import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# -----------------------------
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# -----------------------------
# Load FAQ Dataset
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
faq = pd.read_csv(BASE_DIR / "faq.csv")

# -----------------------------
# Load Sentence Transformer Model
# -----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -----------------------------
# Generate and Cache Embeddings
# -----------------------------
@st.cache_resource
def get_embeddings():
    return model.encode(
        faq["Question"].tolist(),
        convert_to_tensor=False
    )

question_embeddings = get_embeddings()

# -----------------------------
# User Interface
# -----------------------------
st.title("🤖 AI FAQ Chatbot")

st.write(
    """
Welcome to the **AI FAQ Chatbot**.

Ask any question related to:
- Artificial Intelligence
- Machine Learning
- Deep Learning
- NLP
- Computer Vision
- Python
- Data Science
"""
)

user_question = st.text_input(
    "Enter your question:"
)

# -----------------------------
# Find Answer
# -----------------------------
if st.button("Get Answer"):

    if user_question.strip() == "":
        st.warning("Please enter a question.")
    else:

        # Convert user question to embedding
        user_embedding = model.encode(
            [user_question],
            convert_to_tensor=False
        )

        # Compute similarity
        similarities = cosine_similarity(
            user_embedding,
            question_embeddings
        )

        # Find best matching FAQ
        best_match_index = similarities.argmax()

        question = faq.iloc[best_match_index]["Question"]
        answer = faq.iloc[best_match_index]["Answer"]
        score = similarities[0][best_match_index]

        # Minimum similarity required
        THRESHOLD = 0.60

        if score >= THRESHOLD:

            st.success("Relevant Answer Found!")

            st.subheader("Matched Question")
            st.write(question)

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Similarity Score")
            st.progress(float(score))

            st.write(f"**Score:** {score:.2f}")

        else:

            st.error("Sorry! I couldn't find a relevant answer in the FAQ database.")

            st.info(
                "Try asking a question related to Artificial Intelligence, Machine Learning, NLP, Computer Vision, or Data Science."
            )
# Semantic FAQ Chatbot using Sentence Transformers

An AI-powered semantic FAQ chatbot that leverages transformer-based language models to provide intelligent responses to user queries. Instead of relying on keyword matching, the application uses Sentence Transformers to understand the semantic meaning of a question and retrieves the most relevant answer using cosine similarity. The chatbot features an interactive Streamlit interface and includes a confidence threshold to prevent irrelevant responses.

---

## Features

* Semantic search using Sentence Transformers
* Intelligent question matching based on contextual meaning
* Interactive web interface built with Streamlit
* AI & Machine Learning knowledge base
* Cosine similarity-based answer retrieval
* Similarity threshold for improved response accuracy
* Fast model and embedding caching
* Lightweight and modular Python implementation

---

## Technology Stack

| Category                    | Technologies                     |
| --------------------------- | -------------------------------- |
| Programming Language        | Python                           |
| User Interface              | Streamlit                        |
| Natural Language Processing | Sentence Transformers            |
| Similarity Search           | Cosine Similarity (Scikit-learn) |
| Data Processing             | Pandas, NumPy                    |
| Deep Learning Backend       | PyTorch                          |

---

## Project Structure

```text
Semantic-FAQ-Chatbot/
├── app.py
├── README.md
├── models/
└── notebooks/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/iabdullah2005/semantic-faq-chatbot.git
```

Navigate to the project directory:

```bash
cd semantic-faq-chatbot
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will automatically open in your default web browser.

---

## Example Questions

You can ask questions such as:

* What is Artificial Intelligence?
* What is Machine Learning?
* Explain Deep Learning.
* What is Computer Vision?
* What is YOLO?
* What is Semantic Search?
* How can I start learning AI?

---


## How It Works

1. The FAQ dataset is loaded from a CSV file.
2. A pretrained Sentence Transformer converts all FAQ questions into vector embeddings.
3. The user's question is encoded into the same embedding space.
4. Cosine similarity is calculated between the user's query and all stored FAQ embeddings.
5. The most semantically similar question is identified.
6. If the similarity score exceeds the predefined threshold, the corresponding answer is displayed.
7. If no sufficiently similar match is found, the chatbot notifies the user that no relevant answer exists in the knowledge base.

---

## Future Improvements

* Multi-language support
* Voice-based interaction
* Retrieval-Augmented Generation (RAG)
* PDF and document-based question answering
* Conversation history
* Database integration
* REST API support

---


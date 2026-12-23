# Gemini PDF RAG Chatbot

An AI-powered PDF Question Answering application built using Retrieval-Augmented Generation (RAG).

Upload your PDF and ask questions. The chatbot retrieves relevant information from your document and generates answers using Google Gemini.

## Features

- PDF document upload
- Text extraction and chunking
- Semantic search
- Vector storage using FAISS
- HuggingFace embeddings
- Context-based answers using Gemini
- Interactive chat interface using Chainlit
- Retrieved PDF page references

## Tech Stack

- Python
- Chainlit
- LangChain
- Google Gemini
- HuggingFace Sentence Transformers
- FAISS

## Project Architecture

PDF Upload → Text Extraction → Text Chunking → Embeddings → FAISS Vector Database → Retriever → Gemini LLM → Answer

## Installation

1. Clone the repository:

   `git clone YOUR_REPOSITORY_URL`

2. Enter the project directory:

   `cd Gemini_RAG_Chatbot`

3. Create a virtual environment:

   `python -m venv .venv`

4. Activate it on Windows:

   `.venv\Scripts\activate`

5. Install dependencies:

   `pip install -r requirements.txt`

6. Create a `.env` file and configure:

   `GOOGLE_API_KEY=your_api_key`

   `GEMINI_MODEL=your_available_model`

7. Run the application:

   `chainlit run app.py`

## Security

Never upload your actual API keys or `.env` file to GitHub.

## Future Improvements

- Conversation memory
- Support for multiple PDF documents
- Better retrieval accuracy
- Source citations
- Deployment to cloud

## Author

Himanshu

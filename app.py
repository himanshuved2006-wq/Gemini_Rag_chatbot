import os
import tempfile
from pathlib import Path

import chainlit as cl
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ==========================================
# STEP 2: CREATE RAG PROMPT TEMPLATE
# ==========================================

PROMPT = ChatPromptTemplate.from_template("""
You are a careful document-question-answering assistant.

Answer ONLY from the supplied PDF context.

Follow these rules:

1. Use only the provided document context.
2. Never guess or add outside knowledge.
3. If the answer is not present, reply exactly:

"I don't know based on the provided document."

4. If the context is incomplete, mention that
the document provides only partial information.
5. Keep answers clear and concise.

PDF Context:
{context}

User Question:
{question}

Answer:
""")


# ==========================================
# STEP 3: CREATE RAG COMPONENTS
# ==========================================

def build_rag_components(pdf_path: str):

    # Load PDF document
    loader = PyPDFLoader(pdf_path)

    pages = loader.load()

    if not pages:
        raise ValueError(
            "No readable pages found in PDF."
        )

    print("PDF loaded successfully!")

    # ======================================
    # STEP 4: TEXT CHUNKING
    # ======================================

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(pages)

    if not chunks:
        raise ValueError(
            "No text extracted from PDF."
        )

    print("Total chunks:", len(chunks))

    # ======================================
    # STEP 5: CREATE EMBEDDINGS
    # ======================================

    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    print("Embedding model loaded!")

    # ======================================
    # STEP 6: CREATE FAISS VECTOR DATABASE
    # ======================================

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    print("FAISS vector database created!")

    # ======================================
    # STEP 7: CREATE RETRIEVER
    # ======================================

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    print("Retriever created!")

    # ======================================
    # STEP 8: CONNECT GEMINI MODEL
    # ======================================

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=0.2,
        google_api_key=os.environ["GOOGLE_API_KEY"]
    )

    print("Gemini model connected!")

    return retriever, llm


# ==========================================
# STEP 9: CHAINLIT CHAT START
# ==========================================

@cl.on_chat_start
async def start():

    if not os.getenv("GOOGLE_API_KEY"):

        await cl.Message(
            content=(
                "GOOGLE_API_KEY is missing. "
                "Please configure your Gemini API key."
            )
        ).send()

        return

    await cl.Message(
        content=(
            "Welcome to Gemini PDF RAG Chatbot!\n\n"
            "Upload a PDF document to get started."
        )
    ).send()

    # ======================================
    # STEP 10: PDF UPLOAD INTERFACE
    # ======================================

    uploaded_files = await cl.AskFileMessage(
        content="Upload your PDF document",
        accept=["application/pdf"],
        max_size_mb=50,
        timeout=300
    ).send()

    if not uploaded_files:

        await cl.Message(
            content="No PDF uploaded. Please try again."
        ).send()

        return

    uploaded = uploaded_files[0]

    pdf_path = None

    try:

        # Copy uploaded PDF into temporary storage
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(uploaded.name).suffix or ".pdf"
        ) as tmp:

            tmp.write(
                Path(uploaded.path).read_bytes()
            )

            pdf_path = tmp.name

        status = cl.Message(
            content=(
                f"Processing {uploaded.name}...\n"
                "Please wait while I create the RAG database."
            )
        )

        await status.send()

        # Build RAG pipeline
        retriever, llm = build_rag_components(
            pdf_path
        )

        # Store components in Chainlit session
        cl.user_session.set(
            "retriever",
            retriever
        )

        cl.user_session.set(
            "llm",
            llm
        )

        status.content = (
            f"PDF **{uploaded.name}** processed successfully!\n\n"
            "You can now ask questions about your document."
        )

        await status.update()

    except Exception as exc:

        await cl.Message(
            content=(
                f"PDF processing failed: "
                f"{type(exc).__name__}: {exc}"
            )
        ).send()

    finally:

        if pdf_path and os.path.exists(pdf_path):
            os.remove(pdf_path)


# ==========================================
# STEP 11: HANDLE USER QUESTIONS
# ==========================================

@cl.on_message
async def answer_question(message: cl.Message):

    # Get RAG components from session
    retriever = cl.user_session.get(
        "retriever"
    )

    llm = cl.user_session.get(
        "llm"
    )

    if retriever is None or llm is None:

        await cl.Message(
            content="Please upload a PDF first."
        ).send()

        return

    question = message.content.strip()

    if not question:

        await cl.Message(
            content="Please enter a question."
        ).send()

        return

    try:

        # ==================================
        # STEP 12: RETRIEVE RELEVANT CHUNKS
        # ==================================

        docs = retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

        # ==================================
        # STEP 13: GENERATE ANSWER
        # ==================================


        # ==================================
        # STEP 13: GENERATE ANSWER
        # ==================================

        prompt_value = PROMPT.invoke({
            "context": context,
            "question": question
        })

        result = llm.invoke(prompt_value)

        if isinstance(result.content, str):
            answer = result.content

        elif isinstance(result.content, list):
            answer = "\n".join(
                block["text"]
                for block in result.content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )

        else:
            answer = str(result.content)


        # ==================================
        # STEP 14: DISPLAY SOURCE PAGES
        # ==================================

        pages = sorted({
            doc.metadata["page"] + 1
            for doc in docs
            if isinstance(
                doc.metadata.get("page"),
                int
            )
        })

        source_note = ""

        if pages:

            source_note = (
                "\n\n**Retrieved PDF pages:** "
                + ", ".join(map(str, pages))
            )

        # Display final answer in Chainlit
        await cl.Message(
            content=answer + source_note
        ).send()

    except Exception as exc:

        await cl.Message(
            content=(
                f"Answer generation failed: "
                f"{type(exc).__name__}: {exc}"
            )
        ).send()

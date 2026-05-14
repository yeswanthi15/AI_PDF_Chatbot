from dotenv import load_dotenv

import streamlit as st

import re

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

from langchain_groq import ChatGroq

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.output_parsers import StrOutputParser

from langchain_core.prompts import ChatPromptTemplate


# Load Environment Variables
load_dotenv()


# Streamlit Page Config
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄"
)


# Title
st.title("📄 AI PDF Chatbot")

st.write("Upload a PDF and ask questions from it.")


# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF File",
    type="pdf"
)


# Run only after upload
if uploaded_file is not None:

    # Save Uploaded PDF
    with open("temp.pdf", "wb") as f:

        f.write(uploaded_file.read())

    st.success("PDF Uploaded Successfully!")


    # Load PDF
    loader = PyPDFLoader("temp.pdf")

    pages = loader.load()


    # Text Splitting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(pages)


    # Embedding Model
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    # Vector Store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model
    )


    # Retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 5}
    )


    # LLM
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )


    # Prompt
    prompt = ChatPromptTemplate.from_messages([

        (
            "system",

            """
You are a helpful AI assistant.

Answer the user's question ONLY from the provided PDF context.

If the answer is not available in the PDF,
say:

"I could not find the answer in the PDF."

Context:
{context}
"""
        ),

        ("human", "{question}")
    ])


    # Format Documents
    def format_docs(docs):

        return "\n\n".join(
            doc.page_content for doc in docs
        )


    # Page-Specific Retrieval
    def get_page_content(page_number):

        matched_docs = []

        for doc in pages:

            if doc.metadata.get("page") == page_number - 1:

                matched_docs.append(doc.page_content)

        return "\n\n".join(matched_docs)


    # RAG Chain
    rag_chain = (

        RunnableParallel(

            context=(
                retriever
                | RunnableLambda(format_docs)
            ),

            question=RunnablePassthrough()

        )

        | prompt
        | llm
        | StrOutputParser()
    )


    # User Input
    query = st.text_input(
        "Ask a Question from the PDF"
    )


    # Generate Response
    if query:

        lower_query = query.lower()


        # Total Pages Query
        if (
            "how many pages" in lower_query
            or "total pages" in lower_query
            or "number of pages" in lower_query
        ):

            st.subheader("Answer")

            st.write(
                f"The PDF contains {len(pages)} pages."
            )


        # Page-Specific Query
        elif "page" in lower_query:

            match = re.search(
                r'page\s+(\d+)',
                lower_query
            )

            if match:

                page_number = int(
                    match.group(1)
                )

                # Validate Page Number
                if 1 <= page_number <= len(pages):

                    page_text = get_page_content(
                        page_number
                    )

                    page_prompt = f"""
You are a helpful AI assistant.

Answer ONLY from the following page content.

Page Content:
{page_text}

Question:
{query}

Answer:
"""

                    response = llm.invoke(
                        page_prompt
                    )

                    st.subheader("Answer")

                    st.write(
                        response.content
                    )

                else:

                    st.error(
                        "Invalid page number."
                    )

            else:

                st.error(
                    "Please mention a valid page number."
                )


        # Normal Semantic RAG
        else:

            response = rag_chain.invoke(
                query
            )

            st.subheader("Answer")

            st.write(response)
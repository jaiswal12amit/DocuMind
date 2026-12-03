
import hashlib
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document as WordDocument

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_chroma import Chroma

from langchain_core.messages import HumanMessage, AIMessage


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# 2. Function to read Word documents
# --------------------------------------------------

def load_word(uploaded_file):

    document = WordDocument(
        BytesIO(uploaded_file.getvalue())
    )

    paragraphs = []

    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    return "\n".join(paragraphs)


# --------------------------------------------------
# 3. Function to read webpages
# --------------------------------------------------

def load_webpage(url):

    loader = WebBaseLoader(web_path=url)

    documents = loader.load()

    webpage_text = ""

    for document in documents:

        webpage_text += document.page_content + "\n"

    return webpage_text


# --------------------------------------------------
# 4. Page settings
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind",
    page_icon="📄"
)

st.title("📄 DocuMind")

st.write("Chat with your documents using AI.")


# --------------------------------------------------
# 5. Create embedding model
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# --------------------------------------------------
# 6. Create Gemini chat model
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.2,
    max_retries=5,
    timeout=60
)


# --------------------------------------------------
# 7. Initialize session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "file_key" not in st.session_state:
    st.session_state.file_key = None


# --------------------------------------------------
# 8. Upload PDF and Word documents
# --------------------------------------------------

uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

# Convert None into an empty list
uploaded_files = uploaded_files or []


# --------------------------------------------------
# 9. Enter website URL
# --------------------------------------------------

website_url = st.sidebar.text_input(
    "Enter website URL",
    placeholder="https://www.python.org/about/"
).strip()


# --------------------------------------------------
# 10. Stop if no input is provided
# --------------------------------------------------

if not uploaded_files and not website_url:

    st.info(
        "👈 Upload a PDF or Word document, "
        "or enter a website URL."
    )

    st.stop()


# --------------------------------------------------
# 11. Create a unique key for files and website
# --------------------------------------------------

file_hash = hashlib.sha256()

# Include website URL in hash
file_hash.update(website_url.encode("utf-8"))

# Include uploaded file names and contents
for uploaded_file in sorted(
    uploaded_files,
    key=lambda file: file.name
):

    file_hash.update(
        uploaded_file.name.encode("utf-8")
    )

    file_hash.update(
        uploaded_file.getvalue()
    )

file_key = file_hash.hexdigest()


# --------------------------------------------------
# 12. Process documents when input changes
# --------------------------------------------------

if st.session_state.file_key != file_key:

    with st.spinner("Reading and indexing your documents..."):

        all_chunks = []

        # ------------------------------------------
        # A. Read uploaded PDF and Word documents
        # ------------------------------------------

        for uploaded_file in uploaded_files:

            file_name = uploaded_file.name.lower()

            # --------------------------------------
            # Read PDF
            # --------------------------------------

            if file_name.endswith(".pdf"):

                reader = PdfReader(
                    BytesIO(uploaded_file.getvalue())
                )

                for page_number, page in enumerate(reader.pages):

                    page_text = page.extract_text()

                    if not page_text:
                        continue

                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=500,
                        chunk_overlap=50
                    )

                    page_chunks = splitter.split_text(page_text)

                    for chunk in page_chunks:

                        all_chunks.append({
                            "text": chunk,
                            "source": uploaded_file.name,
                            "page": page_number + 1
                        })

            # --------------------------------------
            # Read Word document
            # --------------------------------------

            elif file_name.endswith(".docx"):

                word_text = load_word(uploaded_file)

                if not word_text.strip():
                    continue

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                word_chunks = splitter.split_text(word_text)

                for chunk in word_chunks:

                    all_chunks.append({
                        "text": chunk,
                        "source": uploaded_file.name,
                        "page": "Word document"
                    })

        # ------------------------------------------
        # B. Read webpage
        # ------------------------------------------

        if website_url:

            if not website_url.startswith(("http://", "https://")):

                st.error(
                    "Please enter a valid URL starting "
                    "with http:// or https://"
                )

                st.stop()

            try:
                webpage_text = load_webpage(website_url)

            except Exception as error:

                st.error("Unable to read this webpage.")

                st.caption(f"Error details: {error}")

                st.stop()

            if webpage_text.strip():

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                web_chunks = splitter.split_text(webpage_text)

                for chunk in web_chunks:

                    all_chunks.append({
                        "text": chunk,
                        "source": website_url,
                        "page": "Webpage"
                    })

        # ------------------------------------------
        # C. Check whether any text was extracted
        # ------------------------------------------

        if not all_chunks:

            st.error(
                "No text found in the uploaded documents "
                "or webpage."
            )

            st.stop()

        # ------------------------------------------
        # D. Create persistent Chroma collection
        # ------------------------------------------

        collection_name = f"documind_{file_key[:20]}"

        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory="./chroma_db"
        )

        # Check existing collection data
        existing_data = vector_store.get()

        existing_ids = existing_data.get("ids", [])

        # Add chunks only if collection is empty
        if not existing_ids:

            documents = []
            metadatas = []
            ids = []

            for index, chunk in enumerate(all_chunks):

                documents.append(chunk["text"])

                metadatas.append({
                    "source": chunk["source"],
                    "page": chunk["page"]
                })

                ids.append(
                    f"{file_key}_{index}"
                )

            vector_store.add_texts(
                texts=documents,
                metadatas=metadatas,
                ids=ids
            )

        # ------------------------------------------
        # E. Save vector store in session
        # ------------------------------------------

        st.session_state.vector_store = vector_store

        st.session_state.file_key = file_key

        st.session_state.messages = []

    st.sidebar.success(
        "Documents and webpage indexed successfully!"
    )


# --------------------------------------------------
# 13. Show uploaded document information
# --------------------------------------------------

st.sidebar.write(
    f"**Documents uploaded:** {len(uploaded_files)}"
)

for uploaded_file in uploaded_files:

    st.sidebar.write(
        f"📄 {uploaded_file.name}"
    )

if website_url:

    st.sidebar.write(
        f"🌐 {website_url}"
    )


# --------------------------------------------------
# 14. Display previous conversation
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander(
                    f"📚 Sources ({len(sources)})"
                ):

                    for source in sources:

                        st.markdown(
                            f"**[{source['id']}] "
                            f"{source['source']} "
                            f"· {source['page']}**"
                        )

                        st.caption(source["text"])


# --------------------------------------------------
# 15. Ask a question
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your documents or webpage..."
)


# --------------------------------------------------
# 16. Process the question
# --------------------------------------------------

if question:

    with st.chat_message("user"):

        st.markdown(question)

    try:

        # ------------------------------------------
        # Step 1: Retrieve relevant chunks
        # ------------------------------------------

        retriever = st.session_state.vector_store.as_retriever(
            search_kwargs={"k": 4}
        )

        results = retriever.invoke(question)

        # ------------------------------------------
        # Step 2: Create context and citations
        # ------------------------------------------

        context_parts = []

        sources = []

        for index, result in enumerate(results):

            source = result.metadata.get(
                "source",
                "Unknown"
            )

            page = result.metadata.get(
                "page",
                "Unknown"
            )

            chunk_text = result.page_content

            context_parts.append(
                f"[{index + 1}] "
                f"Source: {source}, "
                f"Page: {page}\n"
                f"{chunk_text}"
            )

            sources.append({
                "id": index + 1,
                "source": source,
                "page": page,
                "text": chunk_text
            })

        context = "\n\n".join(context_parts)

        # ------------------------------------------
        # Step 3: Get previous conversation history
        # ------------------------------------------

        chat_history = []

        for message in st.session_state.messages:

            if message["role"] == "user":

                chat_history.append(
                    HumanMessage(
                        content=message["content"]
                    )
                )

            elif message["role"] == "assistant":

                chat_history.append(
                    AIMessage(
                        content=message["content"]
                    )
                )

        # ------------------------------------------
        # Step 4: Create prompt
        # ------------------------------------------

        prompt = f"""
You are DocuMind, an AI document assistant.

Answer the user's question using the provided context.

Use conversation history to understand follow-up questions.

If the answer is not available in the context, say:

I could not find this information in the documents.

Always include citation numbers such as [1] or [2]
when using information from the context.

Conversation history:
{chat_history}

Document context:
{context}

User question:
{question}

Answer:
"""

        # ------------------------------------------
        # Step 5: Stream Gemini response
        # ------------------------------------------

        with st.chat_message("assistant"):

            response_placeholder = st.empty()

            full_response = ""

            for chunk in llm.stream(prompt):

                content = chunk.content

                if isinstance(content, str):

                    full_response += content

                elif isinstance(content, list):

                    for item in content:

                        if isinstance(item, str):

                            full_response += item

                        elif isinstance(item, dict):

                            text_part = item.get("text", "")

                            if text_part:
                                full_response += text_part

                response_placeholder.markdown(
                    full_response
                )

            # --------------------------------------
            # Step 6: Display citations
            # --------------------------------------

            if sources:

                with st.expander(
                    f"📚 Sources ({len(sources)})"
                ):

                    for source in sources:

                        st.markdown(
                            f"**[{source['id']}] "
                            f"{source['source']} "
                            f"· {source['page']}**"
                        )

                        st.caption(source["text"])

        # ------------------------------------------
        # Step 7: Save conversation
        # ------------------------------------------

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources
        })

    except Exception as error:

        st.error(
            "Unable to generate an answer. "
            "Please try again."
        )

        st.caption(
            f"Error details: {error}"
        )

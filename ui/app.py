
import hashlib
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter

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
# 2. Page settings
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind",
    page_icon="📄"
)

st.title("📄 DocuMind")
st.write("Chat with your documents using AI.")


# --------------------------------------------------
# 3. Create embedding model
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# --------------------------------------------------
# 4. Create Gemini chat model
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.2,
    max_retries=5,
    timeout=60
)


# --------------------------------------------------
# 5. Initialize session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "file_key" not in st.session_state:
    st.session_state.file_key = None


# --------------------------------------------------
# 6. Upload multiple PDF documents
# --------------------------------------------------

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type="pdf",
    accept_multiple_files=True
)


# --------------------------------------------------
# 7. Stop if no documents are uploaded
# --------------------------------------------------

if not uploaded_files:

    st.info(
        "👈 Upload one or more PDF documents from the sidebar."
    )

    st.stop()


# --------------------------------------------------
# 8. Create a unique key using actual file contents
# --------------------------------------------------

file_hash = hashlib.sha256()

for uploaded_file in sorted(
    uploaded_files,
    key=lambda file: file.name
):

    file_hash.update(uploaded_file.name.encode("utf-8"))
    file_hash.update(uploaded_file.getvalue())

file_key = file_hash.hexdigest()


# --------------------------------------------------
# 9. Process documents when uploaded files change
# --------------------------------------------------

if st.session_state.file_key != file_key:

    with st.spinner("Reading and indexing your documents..."):

        all_chunks = []

        # Read every uploaded PDF

        for uploaded_file in uploaded_files:

            pdf_bytes = uploaded_file.getvalue()

            reader = PdfReader(BytesIO(pdf_bytes))

            # Read every page

            for page_number, page in enumerate(reader.pages):

                page_text = page.extract_text()

                if not page_text:
                    continue

                # Split page into smaller chunks

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                page_chunks = splitter.split_text(page_text)

                # Save chunk text and metadata

                for chunk in page_chunks:

                    all_chunks.append(
                        {
                            "text": chunk,
                            "source": uploaded_file.name,
                            "page": page_number + 1
                        }
                    )

        # Check whether PDF text was found

        if not all_chunks:

            st.error(
                "No text found in the uploaded PDFs. "
                "The files may contain scanned images."
            )

            st.stop()

        # Create a persistent Chroma collection

        collection_name = f"documind_{file_key[:20]}"

        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory="./chroma_db"
        )

        # Check whether documents are already stored

        existing_data = vector_store.get()

        existing_ids = existing_data.get("ids", [])

        # Add documents only if collection is empty

        if not existing_ids:

            documents = []
            metadatas = []
            ids = []

            for index, chunk in enumerate(all_chunks):

                documents.append(chunk["text"])

                metadatas.append(
                    {
                        "source": chunk["source"],
                        "page": chunk["page"]
                    }
                )

                ids.append(
                    f"{file_key}_{index}"
                )

            vector_store.add_texts(
                texts=documents,
                metadatas=metadatas,
                ids=ids
            )

        # Save vector store in session

        st.session_state.vector_store = vector_store

        st.session_state.file_key = file_key

        # Reset conversation for a new document selection

        st.session_state.messages = []

    st.sidebar.success("Documents indexed successfully!")


# --------------------------------------------------
# 10. Show uploaded document information
# --------------------------------------------------

st.sidebar.write(
    f"**Documents uploaded:** {len(uploaded_files)}"
)

for uploaded_file in uploaded_files:

    st.sidebar.write(f"📄 {uploaded_file.name}")


# --------------------------------------------------
# 11. Display previous conversation
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display citations for assistant messages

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
                            f"· page {source['page']}**"
                        )

                        st.caption(source["text"])


# --------------------------------------------------
# 12. Ask a question
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your documents..."
)


# --------------------------------------------------
# 13. Process the question
# --------------------------------------------------

if question:

    # Display the user's question

    with st.chat_message("user"):

        st.markdown(question)

    try:

        # ------------------------------------------
        # Step 1: Retrieve relevant document chunks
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

            sources.append(
                {
                    "id": index + 1,
                    "source": source,
                    "page": page,
                    "text": chunk_text
                }
            )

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

Answer the user's question using the provided document context.

Use conversation history to understand follow-up questions.

If the answer is not available in the documents, say:

I could not find this information in the documents.

Always include citation numbers such as [1] or [2]
when using information from the documents.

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

                # Handle normal string content

                if isinstance(content, str):

                    full_response += content

                # Handle list content

                elif isinstance(content, list):

                    for item in content:

                        if isinstance(item, str):

                            full_response += item

                        elif isinstance(item, dict):

                            text_part = item.get("text", "")

                            if text_part:

                                full_response += text_part

                # Display updated answer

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
                            f"· page {source['page']}**"
                        )

                        st.caption(source["text"])

        # ------------------------------------------
        # Step 7: Save successful conversation
        # ------------------------------------------

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": full_response,
                "sources": sources
            }
        )

    except Exception as error:

        st.error(
            "Unable to generate an answer. "
            "Please try again."
        )

        st.caption(
            f"Error details: {error}"
        )

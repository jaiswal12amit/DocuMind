import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()


st.title("📄 DocuMind")

st.write("Upload a PDF and create embeddings.")


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)


if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    st.success("PDF uploaded successfully!")

    all_text = ""

    for page in reader.pages:

        text = page.extract_text()

        if text:
            all_text += text + "\n"


    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(all_text)

    st.write("Number of chunks:", len(chunks))


    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )


    first_embedding = embeddings.embed_query(chunks[0])


    st.write("Embedding created successfully!")

    st.write("Number of values:", len(first_embedding))

    st.write("First 10 values:")

    st.write(first_embedding[:10])
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


st.title("📄 DocuMind")

st.write("Upload a PDF and split it into chunks.")


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)


if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    st.success("PDF uploaded successfully!")

    st.write("Number of pages:", len(reader.pages))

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

    for i, chunk in enumerate(chunks):

        st.subheader(f"Chunk {i + 1}")

        st.write(chunk)
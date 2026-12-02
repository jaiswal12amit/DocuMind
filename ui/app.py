import streamlit as st
from pypdf import PdfReader


st.title("📄 DocuMind")

st.write("Upload a PDF and read its content.")


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)


if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    st.success("PDF uploaded successfully!")

    st.write("Number of pages:", len(reader.pages))

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text()

        st.subheader(f"Page {page_number + 1}")

        st.write(text)
import pdfplumber

def extract_text_from_pdf(uploaded_file):
    """Extracts text from an uploaded PDF file using pdfplumber."""
    text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    except Exception as e:
        return f"Error extracting PDF: {str(e)}"

def extract_text_from_txt(uploaded_file):
    """Extracts text from an uploaded TXT file."""
    try:
        # Streamlit's UploadedFile has a read method
        return uploaded_file.read().decode("utf-8")
    except Exception as e:
        return f"Error extracting text: {str(e)}"

def clean_text(text):
    """Basic text cleaning utility."""
    # Remove multiple spaces/newlines loosely, but keep structure for chunking
    if not text:
        return ""
    # We won't tightly compress in case RAG chunking relies on paragraphs
    return text.strip()

from pydoc import text

from pypdf import PdfReader
from docx import Document


class DocumentLoader:
    """
    Loads PDF, DOCX and TXT documents
    and returns their extracted text.
    """

    def load(self, uploaded_file):

        filename = uploaded_file.name.lower()

        if filename.endswith(".pdf"):
            text = self._load_pdf(uploaded_file)

        elif filename.endswith(".docx"):
            text = self._load_docx(uploaded_file)

        elif filename.endswith(".txt"):
            text = self._load_txt(uploaded_file)

        else:
            raise ValueError(f"Unsupported file type: {filename}")

        return {
            "filename": uploaded_file.name,
            "text": text
        }

    # -------------------------
    # PDF
    # -------------------------

    def _load_pdf(self, uploaded_file):

        pdf = PdfReader(uploaded_file)

        text = ""

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"
        print("=" * 80)
        print(text)
        print("=" * 80)

        return text.strip()

    # -------------------------
    # DOCX
    # -------------------------

    def _load_docx(self, uploaded_file):

        doc = Document(uploaded_file)

        text = ""

        for para in doc.paragraphs:
            text += para.text + "\n"

        return text.strip()

    # -------------------------
    # TXT
    # -------------------------

    def _load_txt(self, uploaded_file):

        return uploaded_file.read().decode("utf-8")
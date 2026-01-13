"""
Extract resume details from PDF
"""
import PyPDF2

def extract_resume_info(pdf_path):
    """Extract text from resume PDF"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            return text
    except Exception as e:
        return f"Error reading PDF: {str(e)}"

if __name__ == "__main__":
    resume_text = extract_resume_info("Syed Tasawar Abbas Resume.pdf")
    print(resume_text)

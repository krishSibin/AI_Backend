from pypdf import PdfReader
import pdfplumber

def parse_pdf(file_path: str) -> list[dict]:
    reader = PdfReader(file_path)
    pages_data = []
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages_data.append({"text": text, "page": i + 1})
        
    try:
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if tables:
                    table_str = "\nTABLES:\n"
                    for table in tables:
                        for row in table:
                            table_str += " | ".join([str(cell) if cell else "" for cell in row]) + "\n"
                    if i < len(pages_data):
                        pages_data[i]["text"] += table_str
    except Exception as e:
        print(f"pdfplumber error: {e}")
        
    return pages_data

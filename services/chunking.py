import re
from langchain_core.documents import Document

def chunk_text(pages_data, filename, doc_id):
    chunks = []
    current_chunk = ""
    current_page = 1
    current_section = "General"
    
    section_pattern = re.compile(r"^\s*(?:Section|Article|Clause|Part|Chapter)\s+[\dIVXLC]+\b", re.IGNORECASE)
    
    for page_data in pages_data:
        text = page_data["text"]
        page_num = page_data["page"]
        
        lines = text.split('\n')
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue
                
            match = section_pattern.search(line_stripped)
            if match and len(line_stripped) < 150:
                if current_chunk.strip():
                    chunks.append(Document(
                        page_content=current_chunk.strip(),
                        metadata={"source": filename, "doc_id": doc_id, "page": current_page, "section": current_section}
                    ))
                current_chunk = line + "\n"
                current_section = line_stripped[:100]
                current_page = page_num
            else:
                current_chunk += line + "\n"
    
    if current_chunk.strip():
         chunks.append(Document(
            page_content=current_chunk.strip(),
            metadata={"source": filename, "doc_id": doc_id, "page": current_page, "section": current_section}
        ))
    
    return chunks
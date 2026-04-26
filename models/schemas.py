from pydantic import BaseModel
from typing import List, Optional

class ChatRequest(BaseModel):
    message: str
    session_id: str

class SummarizeRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
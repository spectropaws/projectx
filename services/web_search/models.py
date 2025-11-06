from pydantic import BaseModel
from typing import List


class WebSearchResponse(BaseModel):
    content: str
    success_count: int
    failed_urls: List[str]

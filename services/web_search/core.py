import asyncio
import httpx
from typing import Optional

from .models import WebSearchResponse
from config import CONFIG

class WebSearch:
    def __init__(self):
        self.limit = 3
        self.web_search_url = CONFIG.WEB_SEARCH_URL
        self.web_search_endpoint = CONFIG.WEB_SEARCH_ENDPOINT
        self.timeout = 10.0
        self.client = httpx.AsyncClient(base_url=self.web_search_url, timeout=self.timeout)


    async def run(self, query: str, limit: Optional[int] = 3) -> str | None:
        try:
            if not self.client:
                raise RuntimeError(f"Web Search client not initialized. Initialize it first.")
            
            payload = {
                "query": query,
                "limit": limit or self.limit,
            }
            response = await self.client.post(self.web_search_endpoint, json=payload)
            response.raise_for_status()
            response = WebSearchResponse.model_validate(response.json())

            if response.content:
                print(f"Web search content found. Returning it.")
                return response.content
            else:
                print(f"Web search was NOT found. Returning None.")
                return None

        # except httpx.HTTPStatusError as e:
        except Exception as e:
            return None

    
    async def close(self):
        if self.client:
            await self.client.aclose()

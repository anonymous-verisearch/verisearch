from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
import requests
import httpx
import asyncio
import time
from contextvars import ContextVar

class SearchInput(BaseModel):
    query: str = Field(description="search query to look up")

_httpx_clients: ContextVar[dict] = ContextVar('_httpx_clients', default={})

def get_httpx_client():
    try:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        
        clients = _httpx_clients.get()
        if loop_id not in clients:
            clients[loop_id] = httpx.AsyncClient(
                timeout=20.0,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
            )
            _httpx_clients.set(clients)
        
        return clients[loop_id]
    except RuntimeError:
        return httpx.AsyncClient(
            timeout=20.0,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
        )

class SearchResults(BaseTool):
    name: str = "local_search"
    description: str = (
        "A search engine built on Wikipedia pages. "
        "It is optimized for comprehensive, accurate, and trusted results. "
        "Useful for when you need to answer questions about some knowledge you are not sure about. "
        "Input should be a search query."
    )
    args_schema: Type[BaseModel] = SearchInput
    max_results: int = 5

    def _run(self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None):
        max_retries = 3
        timeout = 30
        
        for attempt in range(max_retries):
            try:
                search_data = {
                    "query": query,
                    "top_n": self.max_results,
                    "return_score": False
                }
                response = requests.post(
                    "http://localhost:1234/search",
                    json=search_data,
                    timeout=timeout
                )
                response.raise_for_status()
                results = response.json()
                return_str = ""
                for result in results:
                    doc_id = result.get("id", f"doc_{abs(hash(result['contents'][:200]))}")
                    return_str += f'<evidence id="{doc_id}"> ' + result["contents"] + " </evidence>" + "\n\n"
                return return_str.strip()
                
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)
                    continue
                else:
                    return f"Search failed after {max_retries} attempts: {str(e)}"
            except Exception as e:
                return f"Search error: {str(e)}"
        
        return "Search failed: max retries exceeded"

    async def _arun(self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None):
        max_retries = 3
        timeout = 30.0
        
        for attempt in range(max_retries):
            try:
                search_data = {
                    "query": query,
                    "top_n": self.max_results,
                    "return_score": False
                }
                client = get_httpx_client()
                response = await client.post(
                    "http://localhost:1234/search", 
                    json=search_data,
                    timeout=timeout
                )
                response.raise_for_status()
                results = response.json()
                return_str = ""
                for result in results:
                    doc_id = result.get("id", f"doc_{abs(hash(result['contents'][:200]))}")
                    return_str += f'<evidence id="{doc_id}"> ' + result["contents"] + " </evidence>" + "\n\n"
                return return_str.strip()
                
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    return f"Search failed after {max_retries} attempts: {str(e)}"
            except Exception as e:
                return f"Search error: {str(e)}"
        
        return "Search failed: max retries exceeded"


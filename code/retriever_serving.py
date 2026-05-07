from fastapi import FastAPI, HTTPException
import argparse
from pydantic import BaseModel
from typing import List, Tuple, Union
import asyncio
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from flashrag.config import Config
from flashrag.utils import get_retriever

app = FastAPI()

retriever_list = []
available_retrievers = deque()
retriever_condition = None
thread_executor = None

def init_retriever(args):
    global retriever_condition, thread_executor
    config = Config(args.config)
    for i in range(args.num_retriever):
        retriever = get_retriever(config)
        retriever_list.append(retriever)
        available_retrievers.append(i)
    retriever_condition = threading.Condition()
    thread_executor = ThreadPoolExecutor(max_workers=4)

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "retrievers": {
            "total": len(retriever_list),
            "available": len(available_retrievers)
        }
    }

class QueryRequest(BaseModel):
    query: str
    top_n: int = 10
    return_score: bool = False

class BatchQueryRequest(BaseModel):
    query: List[str]
    top_n: int = 10
    return_score: bool = False

class Document(BaseModel):
    id: str
    contents: str

def acquire_retriever():
    with retriever_condition:
        while len(available_retrievers) == 0:
            retriever_condition.wait()
        return available_retrievers.popleft()

def release_retriever(retriever_idx):
    with retriever_condition:
        available_retrievers.append(retriever_idx)
        retriever_condition.notify()

@app.post("/search", response_model=Union[Tuple[List[Document], List[float]], List[Document]])
async def search(request: QueryRequest):
    query = request.query
    top_n = request.top_n
    return_score = request.return_score

    if not query or not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query content cannot be empty"
        )

    loop = asyncio.get_running_loop()
    retriever_idx = await loop.run_in_executor(None, acquire_retriever)
    
    try:
        if return_score:
            results, scores = await loop.run_in_executor(
                thread_executor,
                retriever_list[retriever_idx].search,
                query, top_n, return_score
            )
            return [Document(id=str(result['id']), contents=result['contents']) for result in results], scores
        else:
            results = await loop.run_in_executor(
                thread_executor,
                retriever_list[retriever_idx].search,
                query, top_n, return_score
            )
            return [Document(id=str(result['id']), contents=result['contents']) for result in results]
    finally:
        await loop.run_in_executor(None, release_retriever, retriever_idx)

@app.post("/batch_search", response_model=Union[List[List[Document]], Tuple[List[List[Document]], List[List[float]]]])
async def batch_search(request: BatchQueryRequest):
    query = request.query
    top_n = request.top_n
    return_score = request.return_score

    loop = asyncio.get_running_loop()
    retriever_idx = await loop.run_in_executor(None, acquire_retriever)
    
    try:
        if return_score:
            results, scores = await loop.run_in_executor(
                thread_executor,
                retriever_list[retriever_idx].batch_search,
                query, top_n, return_score
            )
            return [[Document(id=str(result['id']), contents=result['contents']) for result in results[i]] for i in range(len(results))], scores
        else:
            results = await loop.run_in_executor(
                thread_executor,
                retriever_list[retriever_idx].batch_search,
                query, top_n, return_score
            )
            return [[Document(id=str(result['id']), contents=result['contents']) for result in results[i]] for i in range(len(results))]
    finally:
        await loop.run_in_executor(None, release_retriever, retriever_idx)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--num_retriever", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    
    init_retriever(args)

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=args.port)

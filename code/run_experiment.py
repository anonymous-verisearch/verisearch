import os
import json
import random
import threading
from langchain_core.messages import HumanMessage, ToolMessage

os.environ["DASHSCOPE_API_KEY"] = "EMPTY"
os.environ["DASHSCOPE_API_BASE"] = "http://localhost:12345/v1"

import sys
if sys.version_info < (3, 11):
    try:
        from typing_extensions import Self
        import typing
        typing.Self = Self
    except ImportError:
        raise ImportError("pip install typing_extensions")
from langchain_qwq import ChatQwQ
from search_tool import SearchResults
from prompt import main_reasoning_prompt, noise_aware_prompt, prompt_0_reasoning
import re
from typing import Dict, List, Optional, Type, Any
from langchain_core.callbacks import CallbackManagerForToolRun, AsyncCallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ConfigDict
import requests
import httpx
import asyncio
import time


class DynamicNoiseReplacer:
    def __init__(self, doc_noise_table: dict, replacement_prob: float = 0.75):
        self.doc_noise_table = doc_noise_table
        self.replacement_prob = replacement_prob
        self.question_replaced_docs = {}
        self.replacement_stats = {
            'total_queries': 0,
            'queries_with_replacements': 0,
            'total_docs_replaced': 0,
            'skipped_by_probability': 0,
            'skipped_by_dedup': 0
        }
    
    def extract_doc_ids(self, search_result: str) -> list:
        pattern = r'<evidence id="([^"]+)">'
        doc_ids = re.findall(pattern, search_result)
        return doc_ids
    
    def replace_if_noised(self, search_result: str, question_id: str = None) -> str:
        if question_id is None:
            question_id = str(threading.current_thread().ident)
        
        if question_id not in self.question_replaced_docs:
            self.question_replaced_docs[question_id] = set()
        
        modified_result = search_result
        doc_ids = self.extract_doc_ids(search_result)
        replaced_count = 0
        
        for idx, doc_id in enumerate(doc_ids):
            if doc_id in self.doc_noise_table:
                if doc_id in self.question_replaced_docs[question_id]:
                    self.replacement_stats['skipped_by_dedup'] += 1
                    continue
                
                if random.random() > self.replacement_prob:
                    self.replacement_stats['skipped_by_probability'] += 1
                    continue
                
                noise_info = self.doc_noise_table[doc_id]
                original_text = noise_info["original_text"]
                noised_text = noise_info["noised_text"]
                if original_text in modified_result:
                    modified_result = modified_result.replace(original_text, noised_text)
                    replaced_count += 1
                    self.question_replaced_docs[question_id].add(doc_id)
        
        self.replacement_stats['total_queries'] += 1
        if replaced_count > 0:
            self.replacement_stats['queries_with_replacements'] += 1
            self.replacement_stats['total_docs_replaced'] += replaced_count
        
        return modified_result


class SearchInput(BaseModel):
    query: str = Field(description="search")


class SearchResultsWithNoise(BaseTool):
    name: str = "search"
    description: str = """Search for information using a query string. Returns relevant evidence passages."""
    args_schema: Type[BaseModel] = SearchInput
    noise_replacer: Optional[DynamicNoiseReplacer] = None
    
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    def _run(
        self,
        query: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        return asyncio.run(self._arun(query))
    
    async def _arun(
        self,
        query: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    search_data = {"query": query, "top_n": 5}
                    response = await client.post("http://localhost:1234/search", json=search_data)
                    response.raise_for_status()
                    results = response.json()
                    return_str = ""
                    for result in results:
                        doc_id = result.get("id", f"doc_{abs(hash(result['contents'][:200]))}")
                        return_str += f'<evidence id="{doc_id}"> ' + result["contents"] + " </evidence>" + "\n\n"
                    
                    if self.noise_replacer:
                        return_str = self.noise_replacer.replace_if_noised(return_str)
                    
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


from agent import Agent, model



def run_experiment(
    dataset_path,
    noise_table_path,
    output_path,
    agent_mode='proof',
    use_noise_aware_prompt=False,
    use_noise=True,
    max_questions=1200,
    batch_size=8,
    max_outer_searches=7,
    max_inner_searches=12
):
    done = 0
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            for line in f:
                done += 1
   
    doc_noise_table = None
    noise_replacer = None
    if use_noise:
        with open(noise_table_path, 'r', encoding='utf-8') as f:
            doc_noise_table = json.load(f)
        noise_replacer = DynamicNoiseReplacer(doc_noise_table)
    
    if agent_mode == 'proof':
        prompt_func = prompt_0_reasoning
    elif agent_mode == 'prompt':
        if use_noise_aware_prompt:
            prompt_func = noise_aware_prompt
        else:
            prompt_func = main_reasoning_prompt
    elif agent_mode == 'basic':
        prompt_func = main_reasoning_prompt
    elif agent_mode == 'react':
        prompt_func = lambda q: q
    elif agent_mode == 'reflection':
        prompt_func = lambda q: q
    else:
        raise ValueError(f"Unknown agent_mode: {agent_mode}. Must be 'basic', 'prompt', 'proof', 'react', or 'reflection'")
    
    if use_noise:
        search_tool = SearchResultsWithNoise(noise_replacer=noise_replacer)
    else:
        search_tool = SearchResults(max_results=5)
    
    abot = Agent(model, [search_tool], mode=agent_mode,
                 max_outer_searches=max_outer_searches,
                 max_inner_searches=max_inner_searches)

    with open(dataset_path, "r") as f:
        lines = f.readlines()[:max_questions]
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "a") as f_out:
        count = 0
        batch_data = []
        
        for idx, line in enumerate(lines):
            if count < done:
                count += 1
                continue
            
            try:
                data = json.loads(line)
                question = data["question"]
                question_id = idx
                
                batch_data.append({
                    "idx": idx,
                    "question": question,
                    "question_id": question_id
                })
                
                if len(batch_data) >= batch_size or idx == len(lines) - 1:
                    try:
                        batch_question_ids = [item['idx'] for item in batch_data]
                        batch_messages = []
                        for item in batch_data:
                            messages = [HumanMessage(content=prompt_func(item["question"]))]
                            batch_messages.append({"messages": messages})
                        
                        config = {"recursion_limit": 100}
                        batch_results = abot.graph.batch(batch_messages, config)
                        
                        for item, result in zip(batch_data, batch_results):
                            try:
                                messages_to_save = []
                                for msg in result["messages"][1:]:
                                    msg_dict = msg.to_json() if hasattr(msg, 'to_json') else msg
                                    messages_to_save.append(msg_dict)
                                
                                f_out.write(json.dumps(messages_to_save, ensure_ascii=False) + "\n")
                                f_out.flush()
                                
                            except Exception as e:
                                continue
                        
                    except Exception as e:
                        for item in batch_data:
                            error_record = [{"error": str(e), "question_idx": item['idx'], "question": item['question'][:100]}]
                            f_out.write(json.dumps(error_record, ensure_ascii=False) + "\n")
                            f_out.flush()
                    finally:
                        batch_data = []
                    
            except Exception as e:
                f_out.write(json.dumps({"error": str(e), "question_idx": idx}) + "\n")
                f_out.flush()
                if batch_data and batch_data[-1]["idx"] == idx:
                    batch_data.pop()
                continue
            
            count += 1
    

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help='Path to the dataset')
    parser.add_argument('--noise_table', required=True, help='Path to the noise mapping table; pass an empty string when noise is disabled')
    parser.add_argument('--output', required=True, help='Output path')
    parser.add_argument('--max_questions', type=int, required=True, help='Maximum number of questions')
    parser.add_argument('--batch_size', type=int, required=True, help='Batch size')
    parser.add_argument('--max_outer_searches', type=int, required=True, help='Maximum number of outer searches')
    parser.add_argument('--max_inner_searches', type=int, required=True, help='Maximum number of inner searches per proof loop')

    parser.add_argument('--agent_mode', type=str, required=True,
                       choices=['basic', 'prompt', 'proof', 'react', 'reflection'],
                       help='Agent mode: basic, prompt, proof, react, or reflection')

    parser.add_argument('--use_noise_aware_prompt', action=argparse.BooleanOptionalAction, required=True,
                       help='Use the noise-aware prompt; only applies when agent_mode=prompt')

    parser.add_argument('--no_noise', action=argparse.BooleanOptionalAction, required=True,
                       help='Disable noise injection and use clean retrieval results')
    
    args = parser.parse_args()
    
    use_noise = not args.no_noise
    noise_table = args.noise_table if args.noise_table else None
    if use_noise and not noise_table:
        parser.error("--noise_table is required unless --no-noise is used")
    
    run_experiment(
        dataset_path=args.dataset,
        noise_table_path=args.noise_table,
        output_path=args.output,
        agent_mode=args.agent_mode,
        use_noise_aware_prompt=args.use_noise_aware_prompt,
        use_noise=use_noise,
        max_questions=args.max_questions,
        batch_size=args.batch_size,
        max_outer_searches=args.max_outer_searches,
        max_inner_searches=args.max_inner_searches
    )

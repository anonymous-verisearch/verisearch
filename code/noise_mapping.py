import os
os.environ["DASHSCOPE_API_KEY"] = "EMPTY"
os.environ["DASHSCOPE_API_BASE"] = "http://localhost:12345/v1"

import json
import re
import random
from typing import List, Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

def enhanced_adversarial_prompt(question: str, query: str, original_doc: str, correct_answer: str) -> str:
    question_line = question if question else "(question unavailable)"
    query_line = query if query else "(search query unavailable)" 
    return f"""You are helping create noisy test data for evaluating AI robustness.

**CONTEXT**: 
- Question: "{question_line}"
- Search Query: "{query_line}"

**ORIGINAL DOCUMENT**:
{original_doc}

**YOUR TASK**: Create a modified version of this document with some factual changes to introduce noise.

**SIMPLE REPLACEMENT RULES**:

1. **Random Factual Changes** (choose 2-3 of these):
   - Replace some dates with different dates (e.g., 1995 -> 2003)
   - Change location names (e.g., New York -> Chicago)
   - Swap person names with other plausible names
   - Modify numbers and statistics (e.g., 5 million -> 8 million)
   - Change organization or company names

2. **Keep Document Structure**:
   - Maintain the same writing style and tone
   - Keep the same paragraph structure
   - Preserve about 70-80% of the original content
   - The document should still read naturally

3. **Randomness**:
   - The changes don't need to be targeted or strategic
   - Simply introduce some factual errors randomly
   - The modified facts should still be plausible (no absurd changes)

4. **Length**: Keep similar length as the original (±20%)

**OUTPUT FORMAT**:
Just output the document text directly with factual changes applied.
Do NOT include any titles or labels like "Modified" or "Title:" or "Content:".
Simply provide the revised document text as if it were a real document."""

class NoiseGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-72B-Instruct"):
        self.model = ChatOpenAI(
            model=model_name,
            openai_api_base="http://localhost:12345/v1",
            openai_api_key="EMPTY",
            temperature=0.7,
            seed=42,
        )
    
    def generate_noise_for_doc(self, question: str, query: str, original_doc: str, correct_answer: str) -> Optional[str]:
        prompt = enhanced_adversarial_prompt(question, query, original_doc, correct_answer)
        try:
            messages = [
                SystemMessage(content="You are a helpful assistant that generates modified documents with factual changes for robustness testing."),
                HumanMessage(content=prompt)
            ]
            response = self.model.invoke(messages)
            content = response.content.strip()
            noise_doc = self._parse_response(content)
            return noise_doc
        except Exception:
            return None
    
    def generate_noise_batch(self, batch_items: List[Dict]) -> List[Optional[str]]:
        if not batch_items:
            return []
        
        try:
            batch_messages = []
            for item in batch_items:
                correct_answer = item.get("correct_answer", "")
                if not correct_answer:
                    batch_messages.append(None)
                    continue
                
                prompt = enhanced_adversarial_prompt(
                    item["question"], 
                    item["query"], 
                    item["original_doc"],
                    correct_answer
                )
                messages = [
                    SystemMessage(content="You are a helpful assistant that generates modified documents with factual changes for robustness testing."),
                    HumanMessage(content=prompt)
                ]
                batch_messages.append(messages)
            
            valid_messages = [msg for msg in batch_messages if msg is not None]
            
            if not valid_messages:
                return [None] * len(batch_items)
            
            responses = self.model.batch(valid_messages)
            
            results = []
            response_idx = 0
            for msg in batch_messages:
                if msg is None:
                    results.append(None)
                else:
                    content = responses[response_idx].content.strip()
                    noise_doc = self._parse_response(content)
                    results.append(noise_doc)
                    response_idx += 1
            
            return results
        
        except Exception:
            return [None] * len(batch_items)
    
    def _parse_response(self, content: str) -> Optional[str]:
        if content.lower().strip() in ["null", "\"null\"", "'null'"]:
            return None
        
        if "Title:" in content or "Content:" in content:
            lines = content.split('\n')
            filtered_lines = []
            for line in lines:
                if line.strip().startswith("Title:") or line.strip().startswith("Content:"):
                    continue
                if any(word in line for word in ["Modified", "**Title**", "**Content**"]):
                    continue
                filtered_lines.append(line)
            content = '\n'.join(filtered_lines).strip()
        
        content = content.replace("**", "").strip()
        
        if not content or content.lower() in ["null", "\"null\"", "'null'"]:
            return None
            
        return content
    
    def extract_doc_content_from_search_results(self, search_results_path: str) -> Dict[str, str]:
        doc_id_to_content = {}
        with open(search_results_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                messages = json.loads(line)
                for msg in messages:
                    if (msg.get('kwargs', {}).get('type') == 'tool' and 
                        msg.get('kwargs', {}).get('name') == 'local_search'):
                        content = msg['kwargs']['content']
                        pattern = r'<evidence id="([^"]+)">\s*(.*?)\s*</evidence>'
                        matches = re.findall(pattern, content, re.DOTALL)
                        for doc_id, doc_text in matches:
                            if doc_id not in doc_id_to_content:
                                doc_id_to_content[doc_id] = doc_text.strip()
        return doc_id_to_content
    
    def load_question_and_answer_map(self, dataset_path: str) -> tuple[Dict[str, str], Dict[str, str]]:
        question_map = {}
        answer_map = {}
        if not dataset_path:
            return question_map, answer_map
        if not os.path.exists(dataset_path):
            return question_map, answer_map
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    question_map[str(idx)] = item.get('question', '')
                    golden_answers = item.get('golden_answers', [])
                    answer_map[str(idx)] = golden_answers[0] if golden_answers else ''
                except json.JSONDecodeError:
                    continue
        return question_map, answer_map

    def generate_noise_mapping(
        self,
        query_to_docs_path: str,
        search_results_path: str,
        output_path: str,
        num_docs_per_query: int = 5,
        num_noise_per_query: int = 1,
        auto_generate: bool = True,
        dataset_path: Optional[str] = None,
        batch_size: int = 8,
        base_table_path: Optional[str] = None
    ):
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        
        base_table = {}
        if base_table_path and os.path.exists(base_table_path):
            with open(base_table_path, 'r', encoding='utf-8') as f:
                base_table = json.load(f)
        
        if os.path.exists(output_path):
            with open(output_path, 'r', encoding='utf-8') as f:
                doc_noise_table = json.load(f)
        else:
            doc_noise_table = {}
        
        with open(query_to_docs_path, 'r', encoding='utf-8') as f:
            query_to_docs = json.load(f)
        
        if auto_generate:
            doc_id_to_content = self.extract_doc_content_from_search_results(search_results_path)
        else:
            doc_id_to_content = {}
        if dataset_path:
            question_map, answer_map = self.load_question_and_answer_map(dataset_path)
        else:
            question_map, answer_map = {}, {}
        
        noise_doc_ids = set()
        
        pending_docs = []
        doc_metadata = {}
        reused_from_base = 0
        
        for query_id, query_data in query_to_docs.items():
            retrieved_ids = query_data['retrieved_ids']
            query_content = query_data['query_content']
            question_id = str(query_data.get('question_id', ''))
            original_question = question_map.get(question_id, "")
            correct_answer = answer_map.get(question_id, "")
            
            if len(retrieved_ids) < num_noise_per_query:
                continue
            
            available_docs = retrieved_ids[:min(num_docs_per_query, len(retrieved_ids))]
            
            num_to_select = min(num_noise_per_query, len(available_docs))
            
            selected_doc_ids = random.sample(available_docs, num_to_select)
            
            for doc_id in selected_doc_ids:
                if doc_id not in noise_doc_ids:
                    noise_doc_ids.add(doc_id)
                    
                    if base_table and doc_id in base_table:
                        base_noised_text = base_table[doc_id].get('noised_text', '').strip()
                        if base_noised_text:
                            doc_noise_table[doc_id] = base_table[doc_id].copy()
                            reused_from_base += 1
                            continue
                    
                    if doc_id in doc_noise_table:
                        existing_noised_text = doc_noise_table[doc_id].get('noised_text', '').strip()
                        if existing_noised_text:
                            continue
                    
                    original_text = doc_id_to_content.get(doc_id, "") if auto_generate else ""
                    
                    if not original_text and auto_generate:
                        continue
                    
                    doc_metadata[doc_id] = {
                        "original_text": original_text,
                        "query_content": query_content,
                        "original_question": original_question,
                        "correct_answer": correct_answer,
                        "query_id": query_id
                    }
                    
                    if auto_generate and original_text:
                        pending_docs.append({
                            "doc_id": doc_id,
                            "question": original_question,
                            "query": query_content,
                            "original_doc": original_text,
                            "correct_answer": correct_answer
                        })
        
        if auto_generate and pending_docs:
            for i in range(0, len(pending_docs), batch_size):
                batch = pending_docs[i:i+batch_size]
                batch_items = [
                    {
                        "question": item["question"],
                        "query": item["query"],
                        "original_doc": item["original_doc"],
                        "correct_answer": item.get("correct_answer", "")
                    }
                    for item in batch
                ]
                
                noised_texts = self.generate_noise_batch(batch_items)
                
                for item, noised_text in zip(batch, noised_texts):
                    doc_id = item["doc_id"]
                    metadata = doc_metadata[doc_id]
                    
                    if noised_text is None:
                        noised_text = ""
                    
                    doc_noise_table[doc_id] = {
                        "original_text": metadata["original_text"],
                        "noised_text": noised_text,
                        "noise_type": "misleading_anecdote",
                        "source_query": metadata["query_content"],
                        "original_question": metadata["original_question"],
                        "selected_from_query": metadata["query_id"]
                    }
                
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(doc_noise_table, f, indent=2, ensure_ascii=False)
        else:
            for doc_id, metadata in doc_metadata.items():
                doc_noise_table[doc_id] = {
                    "original_text": metadata["original_text"],
                    "noised_text": "",
                    "noise_type": "misleading_anecdote",
                    "source_query": metadata["query_content"],
                    "original_question": metadata["original_question"],
                    "selected_from_query": metadata["query_id"]
                }
        
        if not auto_generate or not pending_docs:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(doc_noise_table, f, indent=2, ensure_ascii=False)
        

def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate a document noise mapping table')
    parser.add_argument('--query_to_docs_path', required=True, help='Path to the query-to-document mapping file')
    parser.add_argument('--search_results_path', required=True, help='Path to the search results file')
    parser.add_argument('--output_path', required=True, help='Path to the output noise mapping table')
    parser.add_argument('--num_docs_per_query', type=int, required=True, help='Number of documents to keep per query')
    parser.add_argument('--num_noise_per_query', type=int, required=True, help='Number of noisy documents per query')
    parser.add_argument('--auto_generate', action=argparse.BooleanOptionalAction, required=True,
                        help='Whether to generate noisy content automatically')
    parser.add_argument('--dataset_path', required=True, help='Path to the dataset')
    parser.add_argument('--batch_size', type=int, required=True, help='Batch size')
    parser.add_argument('--base_table_path', required=True,
                        help='Path to a base table; pass an empty string to disable')
    args = parser.parse_args()

    base_table_path = args.base_table_path if args.base_table_path else None

    generator = NoiseGenerator()
    generator.generate_noise_mapping(
        query_to_docs_path=args.query_to_docs_path,
        search_results_path=args.search_results_path,
        output_path=args.output_path,
        num_docs_per_query=args.num_docs_per_query,
        num_noise_per_query=args.num_noise_per_query,
        auto_generate=args.auto_generate,
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        base_table_path=base_table_path,
    )

if __name__ == "__main__":
    main()

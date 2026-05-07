import os
import json
import re
from typing import Dict, List

class QueryTraceRecorder:
    def __init__(self):
        self.query_to_docs = {}
        self.current_question_id = 0
        self.current_tool_call_index = 0
    
    def extract_doc_ids(self, search_result: str) -> List[str]:
        pattern = r'<evidence id="([^"]+)">'
        doc_ids = re.findall(pattern, search_result)
        return doc_ids
    
    def record_query(self, query_content: str, search_result: str) -> str: 
        query_id = f"query_{self.current_question_id}_tool_{self.current_tool_call_index}"
        retrieved_ids = self.extract_doc_ids(search_result)
        self.query_to_docs[query_id] = {
            "question_id": self.current_question_id,
            "retrieved_ids": retrieved_ids,
            "query_content": query_content,
            "tool_call_index": self.current_tool_call_index
        }
        self.current_tool_call_index += 1
        return query_id
    
    def next_question(self):
        self.current_question_id += 1
        self.current_tool_call_index = 0
    
    def save_mapping(self, filepath: str, verbose: bool = True):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.query_to_docs, f, indent=2, ensure_ascii=False)
    
    def load_mapping(self, filepath: str) -> Dict:
        with open(filepath, 'r', encoding='utf-8') as f:
            self.query_to_docs = json.load(f)
        return self.query_to_docs


def extract_mapping_from_results(
    results_path,
    output_path
):
    if not os.path.exists(results_path):
        return None
    trace_recorder = QueryTraceRecorder()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(results_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    total_questions = 0
    questions_without_tools = 0
    failed_tool_calls = 0
    
    for idx, line in enumerate(lines):
        try:
            data = json.loads(line)
            messages = data
            has_tool_call = False
            for i, msg_dict in enumerate(messages):
                if (msg_dict.get('type') == 'constructor' and 
                    isinstance(msg_dict.get('id'), list) and 
                    msg_dict['id'][-1] == 'AIMessage'):
                    tool_calls = msg_dict.get('kwargs', {}).get('tool_calls', [])
                    if tool_calls:
                        has_tool_call = True
                        for tc in tool_calls:
                            query_content = tc.get('args', {}).get('query', '')
                            tool_call_id = tc.get('id', '')
                            found = False
                            for j in range(i + 1, len(messages)):
                                next_dict = messages[j]
                                if (next_dict.get('type') == 'constructor' and 
                                    isinstance(next_dict.get('id'), list) and
                                    next_dict['id'][-1] == 'ToolMessage' and
                                    next_dict.get('kwargs', {}).get('tool_call_id') == tool_call_id):
                                    tool_content = next_dict['kwargs']['content']
                                    trace_recorder.record_query(query_content, tool_content)
                                    found = True
                                    break
                            if not found:
                                failed_tool_calls += 1
            
            if not has_tool_call:
                questions_without_tools += 1
            
            trace_recorder.next_question()
            total_questions += 1
            
        except Exception:
            trace_recorder.next_question()
            total_questions += 1
            continue
    
    trace_recorder.save_mapping(output_path)
    
    return trace_recorder.query_to_docs


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract query mappings from a results file')
    parser.add_argument('--results', required=True,
                        help='Path to the results file')
    parser.add_argument('--output', required=True,
                        help='Path to the output mapping file')

    args = parser.parse_args()
    extract_mapping_from_results(
        results_path=args.results,
        output_path=args.output
    )
